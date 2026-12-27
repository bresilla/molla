use crate::harness::prelude::*;
use crate::harness::soft::{Fabric, edges, sheet_triangles};
use molla_core::WorldId;
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::barrier_contact::BarrierParams;
use molla_solvers::vbd_air::Air;
use molla_solvers::{BarrierSolver, Solver};

pub const SPEC: Spec = Spec {
    name: "flags",
    about: "Blue nylon, yellow bunting and red canvas in one gusty wind: the heavier the cloth, the lower it hangs.",
    look_for: "the flags stream downwind and ripple as the gusts swing the wind; broad folds run down from the upper corner at the pole and the fly end rolls and whips; the light nylon flies highest and moves fastest, the canvas sags lowest and moves in slow broad folds; no flag looks stretched. Each flag is 0.8 by 0.5 m of 36 by 24 nodes, held along its whole edge on a pole in a 6 m/s wind that gusts along and across, on the CPU barrier solver at 4 steps a frame, each on its own thread. The solver finds the motion of the whole sheet at once, so the cloth swings at its own pace even with stiff threads, and no stretch cap is needed. Every triangle feels quadratic air drag relative to the wind: pressure coefficient 1.2 across it, friction 0.01 along it, sea-level air, and no other damping; the air a real flag carries along is left out. Fabrics in the KES-FB2 ranges (Kawabata 1980): ripstop nylon at 60 g/m2 bending 2e-6 N m, cotton bunting at 150 g/m2 1e-5 N m, cotton canvas at 300 g/m2 5e-5 N m, with membranes of 22000 N/m per kg/m2: four times the cotton value of the ZOZO solver, and near the softer end of nine clothing fabrics measured by Petrak et al. (Materials 14, 2021, 6259). The darker hem, 1 cm wide with two more layers of the flag's cloth, and the white band at the pole, a 4.6 cm strip of the canvas sewn on, spread the load as on real flags; their sizes are assumed, not measured, and the band adds no bending stiffness. The flags start bent into a wave, without stretch, in the full wind.",
    view: View::Orbit {
        start: camera([0.3, 0.66, 0.0], 2.9, 0.12, 0.14),
        rate: 0.03,
    },
    seconds: 12.0,
    limits: Limits {
        budget: 14400.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const LENGTH: f64 = 0.8;
const HOIST: f64 = 0.5;
const NX: u32 = 36;
const NY: u32 = 24;
const HX: f64 = LENGTH / (NX - 1) as f64;
const HY: f64 = HOIST / (NY - 1) as f64;
const POLE_TOP: f64 = 1.25;
const ROW: Vec3 = Vec3::new(0.92, 0.0, -0.35);
/// Areal density (kg/m²) and bending rigidity (N m) of nylon, bunting and canvas.
const FABRICS: [(f64, f64); 3] = [(0.06, 2.0e-6), (0.15, 1.0e-5), (0.3, 5.0e-5)];
const NAMES: [&str; 3] = ["nylon", "bunting", "canvas"];
const MEMBRANE_PER_DENSITY: f64 = 22000.0;
const THICKNESS: f64 = 4.0e-4;
/// Width (m) of the hem on the three free edges: two more layers of the flag's cloth.
const HEM: f64 = 0.01;
/// Cells along the length that the canvas band at the pole covers, and its density (kg/m²).
const BAND_CELLS: u32 = 2;
const BAND_DENSITY: f64 = 0.3;
/// Largest turn (rad) and number of the waves the flags start bent into.
const START_TURN: f64 = 0.6;
const START_WAVES: f64 = 1.25;
const STRAIN_LIMIT: f64 = 0.03;
const WIND: f64 = 6.0;
const RADIUS: f64 = 0.003;
const FRAME_DT: f64 = 1.0 / 60.0;
const SUBSTEPS: usize = 4;
const SETTLED_FROM: f64 = 4.0;

struct Flag {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: BarrierSolver,
    grid: ClothGrid,
    edges: Vec<([usize; 2], f64)>,
    points: Vec<Vec3>,
    /// Largest edge stretch now and so far.
    stretch: f64,
    worst_stretch: f64,
    /// Sums over the settled frames of the fly end's reach, drop and sideways offset and its square.
    sums: [f64; 4],
}

struct Flags {
    flags: Vec<Flag>,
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

/// Sew the hem onto a flag: springs along the threads it covers. Returns the mass that hem and
/// band add to each node.
fn sew(b: &mut ModelBuilder, grid: &ClothGrid, density: f64) -> Vec<f64> {
    let hem = 2.0 * MEMBRANE_PER_DENSITY * density * HEM;
    let mut mass = vec![0.0; (NX * NY) as usize];
    let mut seam = |a: u32, c: u32, rest: f64| {
        b.add_distance_constraint(a, c, rest, rest / hem, 1.0e3);
        for n in [a, c] {
            mass[(n - grid.first) as usize] += density * HEM * rest;
        }
    };
    for j in [0, NY - 1] {
        for i in 1..NX {
            seam(grid.particle(i - 1, j), grid.particle(i, j), HX);
        }
    }
    for j in 1..NY {
        seam(grid.particle(NX - 1, j - 1), grid.particle(NX - 1, j), HY);
    }
    for j in 0..NY {
        for i in 0..=BAND_CELLS {
            let row = if j == 0 || j == NY - 1 { 0.5 } else { 1.0 };
            let column = if i == BAND_CELLS { 0.5 } else { 1.0 };
            mass[(j * NX + i) as usize] += BAND_DENSITY * HX * HY * row * column;
        }
    }
    mass
}

/// Stiffen the triangles under the band by a second layer of canvas.
fn line(model: &mut Model, grid: &ClothGrid, density: f64) -> Result<()> {
    let layers = 1.0 + BAND_DENSITY / density;
    let corners = model.membrane_indices.host()?.to_vec();
    for (t, corners) in corners.chunks_exact(3).enumerate() {
        if corners.iter().all(|n| (n - grid.first) % NX <= BAND_CELLS) {
            model.membrane_mu.host_mut()?[t] *= layers;
            model.membrane_lambda.host_mut()?[t] *= layers;
        }
    }
    Ok(())
}

impl Flag {
    fn new(density: f64, bending: f64) -> Result<Self> {
        let youngs = MEMBRANE_PER_DENSITY * density / THICKNESS;
        let material =
            ClothMaterial::neo_hookean(youngs, 0.35, THICKNESS, density)?.with_bending(bending);
        let mut b = ModelBuilder::new();
        let grid = b.add_cloth_sheet(
            Vec3::Y * POLE_TOP,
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
        let sewn = sew(&mut b, &grid, density);
        let mut model = b.build()?;
        line(&mut model, &grid, density)?;
        for (n, extra) in sewn.into_iter().enumerate() {
            let n = grid.first as usize + n;
            if model.particle_inv_mass.host()?[n] > 0.0 {
                let mass = model.particle_mass.host()?[n] + extra;
                model.particle_mass.host_mut()?[n] = mass;
                model.particle_inv_mass.host_mut()?[n] = 1.0 / mass;
            }
        }
        let rest = model.initial_particle_q.host()?.to_vec();
        let edges = edges(&sheet_triangles(&grid))
            .into_iter()
            .map(|[a, b]| ([a, b], rest[a].distance(rest[b])))
            .collect();
        let mut state = model.state()?;
        let points = state.particle_q.host_mut()?;
        let (mut x, mut z) = (0.0, 0.0);
        for i in 1..NX {
            let along = (f64::from(i) - 0.5) / f64::from(NX - 1);
            let turn = START_TURN * (std::f64::consts::TAU * START_WAVES * along).sin();
            (x, z) = (x + HX * turn.cos(), z + HX * turn.sin());
            for j in 0..NY {
                let p = &mut points[grid.particle(i, j) as usize];
                (p.x, p.z) = (x, z);
            }
        }
        let points = points.to_vec();
        let solver = BarrierSolver::new()
            .with_params(BarrierParams {
                dhat: RADIUS,
                newton_tol: 1.0e-2,
                cg_tol: 1.0e-3,
                ..BarrierParams::default()
            })
            .with_air(Air::new(wind(0.0)));
        Ok(Self {
            next: model.state()?,
            control: model.control(),
            contacts: Contacts::with_capacity(1),
            model,
            state,
            solver,
            grid,
            edges,
            points,
            stretch: 0.0,
            worst_stretch: 0.0,
            sums: [0.0; 4],
        })
    }

    fn step(&mut self, wind: Vec3) -> std::result::Result<(), String> {
        self.solver.air = Air::new(wind);
        for _ in 0..SUBSTEPS {
            self.solver
                .step(
                    &self.model,
                    &self.state,
                    &self.control,
                    &self.contacts,
                    FRAME_DT / SUBSTEPS as f64,
                    &mut self.next,
                )
                .map_err(|e| e.to_string())?;
            std::mem::swap(&mut self.state, &mut self.next);
        }
        let q = self.state.particle_q.host().map_err(|e| e.to_string())?;
        self.points.copy_from_slice(q);
        self.stretch = self
            .edges
            .iter()
            .map(|&([a, b], rest)| q[a].distance(q[b]) / rest - 1.0)
            .fold(0.0, f64::max);
        self.worst_stretch = self.worst_stretch.max(self.stretch);
        Ok(())
    }

    /// Mean position of the fly end.
    fn fly_end(&self) -> Vec3 {
        (0..NY)
            .map(|j| self.points[self.grid.particle(NX - 1, j) as usize])
            .sum::<Vec3>()
            / f64::from(NY)
    }

    fn record(&mut self) {
        let end = self.fly_end();
        let drop = POLE_TOP - 0.5 * HOIST - end.y;
        for (sum, value) in self
            .sums
            .iter_mut()
            .zip([end.x, drop, end.z, end.z * end.z])
        {
            *sum += value;
        }
    }

    /// Mean reach, mean drop and root mean square sway of the fly end over `samples` frames.
    fn means(&self, samples: usize) -> [f64; 3] {
        let [reach, drop, side, square] = self.sums.map(|s| s / samples.max(1) as f64);
        [reach, drop, (square - side * side).max(0.0).sqrt()]
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let flags = FABRICS
        .iter()
        .map(|&(density, bending)| Flag::new(density, bending))
        .collect::<Result<Vec<_>>>()?;
    Ok(Box::new(Flags {
        flags,
        samples: 0,
        wind: wind(0.0),
        time: 0.0,
    }))
}

impl Scene for Flags {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / FRAME_DT).round() as usize {
            let wind = wind(self.time);
            std::thread::scope(|scope| {
                let steps: Vec<_> = self
                    .flags
                    .iter_mut()
                    .map(|flag| scope.spawn(move || flag.step(wind)))
                    .collect();
                steps.into_iter().try_for_each(|step| {
                    step.join()
                        .unwrap_or_else(|_| Err("a flag's thread stopped".into()))
                })
            })?;
            self.wind = wind;
            self.time += FRAME_DT;
            if self.time >= SETTLED_FROM {
                self.flags.iter_mut().for_each(Flag::record);
                self.samples += 1;
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let colours = [palette::SKY, palette::AMBER, palette::BRICK];
        for (k, (flag, colour)) in self.flags.iter().zip(colours).enumerate() {
            let foot = ROW * (k as f64 - 1.0);
            let tip = foot + Vec3::Y * (POLE_TOP + 0.04);
            canvas.cylinder(foot, tip, 0.012, palette::TEAL);
            canvas.ball(tip, 0.022, palette::VIOLET);
            let points: Vec<Vec3> = flag.points.iter().map(|p| *p + foot).collect();
            let look = Fabric {
                refine: 3,
                thickness: 0.002,
                colour: &|u, v, _| {
                    let seam = ((1.0 - u) * LENGTH).min(v.min(1.0 - v) * HOIST);
                    if u * LENGTH < f64::from(BAND_CELLS) * HX {
                        Color32::from_rgb(240, 240, 236)
                    } else if seam < HEM {
                        colour.gamma_multiply(0.8)
                    } else {
                        colour
                    }
                },
            };
            canvas.cloth_grid(&flag.grid, &points, &look);
        }
        canvas.text(format!("wind        {:5.1} m/s", self.wind.length()));
        for (name, (density, _)) in NAMES.iter().zip(FABRICS) {
            canvas.text(format!("{name:8}    {:5.0} g/m2", density * 1e3));
        }
        let now = self.flags.iter().map(|f| f.stretch).fold(0.0, f64::max);
        canvas.text(format!("stretch now {:5.2} %", now * 100.0));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self
                .flags
                .iter()
                .flat_map(|f| &f.points)
                .all(|p| p.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let worst = self
            .flags
            .iter()
            .map(|f| f.worst_stretch)
            .fold(0.0, f64::max);
        let means: Vec<_> = self.flags.iter().map(|f| f.means(self.samples)).collect();
        let mut checks = vec![Check::at_most(
            "worst edge stretch",
            worst * 100.0,
            STRAIN_LIMIT * 100.0 + 0.5,
            "%",
        )];
        for (name, [reach, _, sway]) in NAMES.iter().zip(&means) {
            checks.push(Check::at_least(
                format!("{name} fly end reach downwind"),
                reach * 1e3,
                0.6 * LENGTH * 1e3,
                "mm",
            ));
            checks.push(Check::at_least(
                format!("{name} fly end sideways sway"),
                sway * 1e3,
                10.0,
                "mm",
            ));
        }
        checks.push(Check::at_least(
            "canvas drop over nylon drop",
            (means[2][1] - means[0][1]) * 1e3,
            0.0,
            "mm",
        ));
        checks
    }
}
