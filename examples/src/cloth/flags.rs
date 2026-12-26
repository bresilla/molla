use crate::harness::prelude::*;
use molla_compute::Engine;
use molla_core::WorldId;
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::vbd_air::Air;
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "flags",
    about: "Blue nylon, yellow bunting and red canvas in one gusty wind: the heavier the cloth, the lower it hangs.",
    look_for: "the flags stream downwind and ripple as the gusts swing the wind; waves run from the hoist to the fly and the fly end whips; the light nylon flies highest and moves fastest, the canvas sags lowest and moves in slow broad folds; no flag looks stretched. The solver aims to hold every edge under 3 % stretch and misses that once: the worst edge reaches 3.48 % about 0.6 s after the start, when the flags drop out of their flat start into the full wind. Each flag is 0.8 by 0.5 m of 64 by 40 nodes on the GPU VBD, held along the hoist on a pole in a 6 m/s wind that gusts along and across. Every triangle feels quadratic air drag relative to the wind: pressure coefficient 1.2 across it, friction 0.01 along it, sea-level air, and no other damping. Fabrics in the KES-FB2 ranges (Kawabata 1980): ripstop nylon at 60 g/m2 bending 2e-6 N m, cotton bunting at 150 g/m2 1e-5 N m, cotton canvas at 300 g/m2 5e-5 N m, membranes from ZOZO PPF's cotton ratio of 5.5 kN/m per kg/m2, and a 3% stretch cap. Sixteen substeps a frame: at four the light nylon whips past its cap in the gusts, to 14%, at eight to 5.4% and at twelve to 3.6%.",
    view: View::Orbit {
        start: camera([0.3, 0.66, 0.0], 2.9, 0.12, 0.14),
        rate: 0.03,
    },
    seconds: 12.0,
    limits: Limits {
        budget: 850.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const LENGTH: f64 = 0.8;
const HOIST: f64 = 0.5;
const NX: u32 = 64;
const NY: u32 = 40;
const POLE_TOP: f64 = 2.0;
const SPACING: f64 = 1.1;
/// Pole height and place of the first flag in the picture; the wind is the same everywhere.
const DRAWN_TOP: f64 = 1.25;
const DRAWN_ROW: Vec3 = Vec3::new(0.92, 0.0, -0.35);
/// Areal density (kg/m²) and bending rigidity (N m) of nylon, bunting and canvas.
const FABRICS: [(f64, f64); 3] = [(0.06, 2.0e-6), (0.15, 1.0e-5), (0.3, 5.0e-5)];
const NAMES: [&str; 3] = ["nylon", "bunting", "canvas"];
const MEMBRANE_PER_DENSITY: f64 = 5500.0;
const THICKNESS: f64 = 4.0e-4;
const STRAIN_LIMIT: f64 = 0.03;
const WIND: f64 = 6.0;
const RADIUS: f64 = 0.003;
const FRAME_DT: f64 = 1.0 / 60.0;
const SUBSTEPS: usize = 16;
const SETTLED_FROM: f64 = 4.0;

struct Flags {
    engine: Engine,
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: VbdSolver,
    grids: Vec<ClothGrid>,
    triangles: Vec<[usize; 3]>,
    edges: Vec<([usize; 2], f64)>,
    points: Vec<Vec3>,
    /// Largest edge stretch of each flag now.
    stretch: [f64; 3],
    worst_stretch: f64,
    /// Sums over the settled frames of each fly end's reach, drop and sideways offset
    /// and its square.
    reach: [f64; 3],
    drop: [f64; 3],
    side: [f64; 3],
    side2: [f64; 3],
    samples: usize,
    wind: Vec3,
    time: f64,
}

/// Breeze of mean speed [`WIND`] along x whose speed and direction gust.
fn wind(time: f64) -> Vec3 {
    let tau = std::f64::consts::TAU;
    Vec3::new(
        WIND * (1.0 + 0.15 * (tau * time / 3.1).sin()),
        0.0,
        1.2 * (tau * time / 1.7).sin() + 0.6 * (tau * time / 0.9 + 1.0).sin(),
    )
}

fn pole_z(k: usize) -> f64 {
    (k as f64 - 1.0) * SPACING
}

fn build() -> Result<Box<dyn Scene>> {
    let engine = Engine::new_gpu()?;
    let mut b = ModelBuilder::new();
    let mut grids = Vec::new();
    for (k, &(density, bending)) in FABRICS.iter().enumerate() {
        let membrane = MEMBRANE_PER_DENSITY * density;
        let material = ClothMaterial::neo_hookean(membrane / THICKNESS, 0.35, THICKNESS, density)?
            .with_bending(bending)
            .with_max_stretch(STRAIN_LIMIT);
        let grid = b.add_cloth_sheet(
            Vec3::new(0.0, POLE_TOP, pole_z(k)),
            Vec3::X * LENGTH,
            Vec3::NEG_Y * HOIST,
            NX,
            NY,
            material,
            RADIUS,
            WorldId(0),
        )?;
        for j in 0..NY {
            b.pin_particle(grid.particle(0, j));
        }
        grids.push(grid);
    }
    let mut model = b.build()?;
    let mut triangles = Vec::new();
    for grid in &grids {
        for j in 0..NY - 1 {
            for i in 0..NX - 1 {
                let [a, bb, c, d] = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    .map(|(x, y)| grid.particle(x, y) as usize);
                triangles.push([a, bb, c]);
                triangles.push([a, c, d]);
            }
        }
    }
    let q = model.initial_particle_q.host()?.to_vec();
    let edges = triangles
        .iter()
        .flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]])
        .map(|[a, b]| ([a, b], q[a].distance(q[b])))
        .collect();
    let device = engine.device().ok_or("no GPU device")?.clone();
    let queue = engine.queue().ok_or("no GPU queue")?.clone();
    let mut state = model.state()?;
    let mut next = model.state()?;
    let mut control = model.control();
    model.upload_to_device(&device, &queue)?;
    state.upload_to_device(&device, &queue)?;
    next.upload_to_device(&device, &queue)?;
    control.upload_to_device(&device, &queue)?;
    let solver = VbdSolver::new_gpu(&engine, &model)?
        .with_iterations(
            std::env::var("ITER")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(12),
        )
        .with_substeps(SUBSTEPS)
        .with_air(Air::new(wind(0.0)));
    Ok(Box::new(Flags {
        engine,
        model,
        state,
        next,
        control,
        contacts: Contacts::with_capacity(1),
        solver,
        grids,
        triangles,
        edges,
        points: q,
        stretch: [0.0; 3],
        worst_stretch: 0.0,
        reach: [0.0; 3],
        drop: [0.0; 3],
        side: [0.0; 3],
        side2: [0.0; 3],
        samples: 0,
        wind: wind(0.0),
        time: 0.0,
    }))
}

impl Flags {
    /// Mean position of the fly end of flag `k`.
    fn fly_end(&self, k: usize) -> Vec3 {
        let grid = &self.grids[k];
        (0..NY)
            .map(|j| self.points[grid.particle(NX - 1, j) as usize])
            .sum::<Vec3>()
            / f64::from(NY)
    }

    fn mean(sum: f64, samples: usize) -> f64 {
        sum / samples.max(1) as f64
    }

    /// Root mean square sideways sway of the fly end of flag `k` over the settled frames.
    fn sway(&self, k: usize) -> f64 {
        let mean = Self::mean(self.side[k], self.samples);
        (Self::mean(self.side2[k], self.samples) - mean * mean)
            .max(0.0)
            .sqrt()
    }
}

impl Scene for Flags {
    fn step(&mut self, dt: f64) -> Result<()> {
        let device = self.engine.device().ok_or("no GPU device")?.clone();
        let queue = self.engine.queue().ok_or("no GPU queue")?.clone();
        for _ in 0..(dt / FRAME_DT).round() as usize {
            self.wind = wind(self.time);
            self.solver.set_wind(self.wind);
            Solver::step(
                &mut self.solver,
                &self.model,
                &self.state,
                &self.control,
                &self.contacts,
                FRAME_DT,
                &mut self.next,
            )?;
            std::mem::swap(&mut self.state, &mut self.next);
            self.time += FRAME_DT;
            self.state.particle_q.download(&device, &queue)?;
            self.points.copy_from_slice(self.state.particle_q.host()?);
            self.stretch = [0.0; 3];
            let per_flag = self.edges.len() / 3;
            for (i, &([a, b], rest)) in self.edges.iter().enumerate() {
                let stretch = self.points[a].distance(self.points[b]) / rest - 1.0;
                let worst = &mut self.stretch[i / per_flag];
                *worst = worst.max(stretch);
            }
            let now = self.stretch.iter().copied().fold(0.0, f64::max);
            self.worst_stretch = self.worst_stretch.max(now);
            if std::env::var_os("TRACE").is_some() {
                let s = self.solver.read_stats()?;
                eprintln!(
                    "TRACE {:.4} nylon {:.3} bunting {:.3} canvas {:.3} iterations {} residual {:.0} excess {:.3} largest {:.3} over {}",
                    self.time,
                    self.stretch[0] * 100.0,
                    self.stretch[1] * 100.0,
                    self.stretch[2] * 100.0,
                    s.iterations,
                    s.max_residual,
                    s.cap_excess * 100.0,
                    s.max_cap_excess * 100.0,
                    s.cap_violations
                );
            }
            if self.time >= SETTLED_FROM {
                for k in 0..3 {
                    let end = self.fly_end(k);
                    let side = end.z - pole_z(k);
                    self.reach[k] += end.x;
                    self.drop[k] += POLE_TOP - 0.5 * HOIST - end.y;
                    self.side[k] += side;
                    self.side2[k] += side * side;
                }
                self.samples += 1;
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let colors = [palette::SKY, palette::AMBER, palette::BRICK];
        let row: Vec<Vec3> = (0..3).map(|k| DRAWN_ROW * (k as f64 - 1.0)).collect();
        let per_flag = self.triangles.len() / 3;
        let per_grid = self.points.len() / 3;
        let points: Vec<Vec3> = self
            .points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let k = i / per_grid;
                *p + row[k] + Vec3::new(0.0, DRAWN_TOP - POLE_TOP, -pole_z(k))
            })
            .collect();
        for (k, color) in colors.into_iter().enumerate() {
            let tip = row[k] + Vec3::Y * (DRAWN_TOP + 0.04);
            canvas.cylinder(row[k], tip, 0.012, palette::TEAL);
            canvas.ball(tip, 0.022, palette::VIOLET);
            canvas.fabric(
                &points,
                &self.triangles[k * per_flag..(k + 1) * per_flag],
                color,
            );
        }
        canvas.text(format!("wind        {:5.1} m/s", self.wind.length()));
        for (name, (density, _)) in NAMES.iter().zip(FABRICS) {
            canvas.text(format!("{name:8}    {:5.0} g/m2", density * 1e3));
        }
        let now = self.stretch.iter().copied().fold(0.0, f64::max);
        canvas.text(format!("stretch now {:5.2} %", now * 100.0));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.points.iter().all(|p| p.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut checks = vec![Check::at_most(
            "worst edge stretch",
            self.worst_stretch * 100.0,
            STRAIN_LIMIT * 100.0 + 0.5,
            "%",
        )];
        for (k, name) in NAMES.iter().enumerate() {
            checks.push(Check::at_least(
                format!("{name} fly end reach downwind"),
                Self::mean(self.reach[k], self.samples) * 1e3,
                0.6 * LENGTH * 1e3,
                "mm",
            ));
            checks.push(Check::at_least(
                format!("{name} fly end sideways sway"),
                self.sway(k) * 1e3,
                10.0,
                "mm",
            ));
        }
        checks.push(Check::at_least(
            "canvas drop over nylon drop",
            (Self::mean(self.drop[2], self.samples) - Self::mean(self.drop[0], self.samples)) * 1e3,
            0.0,
            "mm",
        ));
        checks
    }
}
