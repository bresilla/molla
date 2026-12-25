use crate::harness::prelude::*;
use molla_core::WorldId;
use molla_sim::{Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "cloth_snap",
    about: "Cloth patches launched up at 30, 60 and 90 m/s, one pulled up by springs that press it into the sheet with 1.6 MN, and a cloth strip launched crosswise at 90 m/s, toward pinned cloth 0.7 m away, at steps of 1/60 s. VBD pairs them through their reach, bounds every particle's travel by its clearance, solves vertex-triangle and edge-edge pairs with a log barrier below half the margin, and runs no CCD pass.",
    look_for: "each patch stops flat under the sheet, the pressed one microns under it, the crosswise strip stops under the pinned strip where only their edges meet; nothing passes through, and a start threaded through the sheet is refused at build.",
    view: View::Fixed(camera([0.9, 0.75, 0.0], 4.6, 0.45, -0.12)),
    seconds: 7.0,
    budget: BUDGET,
    gpu: false,
    build,
};

const SHEET_Y: f64 = 1.0;
const START_Y: f64 = 0.3;
const SNAP_Y: f64 = 2.2;
const REST: f64 = 0.5;
const PATCH: f64 = 0.3;
const PATCH_NODES: u32 = 4;
const SPRING: f64 = 500.0;
/// Spring stiffness that presses a patch's four corners into the sheet with 1.6 MN, 0.7 m past
/// rest.
const PRESSING: f64 = 1.6e6 / (4.0 * 0.7);
/// Centre x, launch speed (m/s), spring stiffness (N/m) and launch time (s) of each patch, then
/// of the strip.
const TETHERS: [(f64, f64, f64, f64); 5] = [
    (-1.05, 30.0, SPRING, 1.0),
    (-0.35, 60.0, SPRING, 2.0),
    (0.35, 90.0, SPRING, 3.0),
    (1.05, 0.0, PRESSING, 4.0),
    (2.4, 90.0, SPRING, 5.0),
];
const STRIP: usize = 4;
const MASS: f64 = 0.01;
const MARGIN: f64 = 0.01;
const FRAME_DT: f64 = 1.0 / 60.0;

/// Free cloth launched up at `snap_at`, when the anchors of its springs jump above the pinned
/// cloth.
struct Tether {
    first: u32,
    count: u32,
    corners: Vec<u32>,
    anchors: Vec<u32>,
    snap_at: f64,
    launch: f64,
    highest: f64,
    top: f64,
}

struct ClothSnap {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: VbdSolver,
    sheet: Vec<[usize; 3]>,
    patches: Vec<[usize; 3]>,
    strips: Vec<[usize; 3]>,
    tethers: Vec<Tether>,
    fixed_strip: u32,
    refusal: String,
    time: f64,
}

fn grid_triangles(first: u32, nx: u32, ny: u32, out: &mut Vec<[usize; 3]>) {
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let at = |x: u32, y: u32| (first + y * nx + x) as usize;
            let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            out.extend([[a, b, c], [a, c, d]]);
        }
    }
}

fn cloth(b: &mut ModelBuilder, origin: Vec3, u: Vec3, v: Vec3, nx: u32, ny: u32) -> u32 {
    b.add_cloth_grid(origin, u, v, nx, ny, MASS, 0.005, 1.0e-6, 0.05, WorldId(0))
        .0
}

/// Free `n`×`n` cloth grid at `origin` spanning `u` and `v`, its corners tied by tension-only
/// springs to anchors a rest length above them.
fn tether(b: &mut ModelBuilder, [origin, u, v]: [Vec3; 3], n: u32, k: usize) -> Result<Tether> {
    let (_, launch, stiffness, snap_at) = TETHERS[k];
    let first = cloth(b, origin, u, v, n, n);
    let corners = vec![first, first + n - 1, first + n * (n - 1), first + n * n - 1];
    let mut anchors = Vec::new();
    for (&c, at) in corners
        .iter()
        .zip([origin, origin + u, origin + v, origin + u + v])
    {
        let anchor = b.add_particle(at + Vec3::Y * REST, 0.0, 0.005, WorldId(0));
        b.add_tension_element(c, anchor, REST, stiffness)?;
        anchors.push(anchor);
    }
    Ok(Tether {
        first,
        count: n * n,
        corners,
        anchors,
        snap_at,
        launch,
        highest: f64::NEG_INFINITY,
        top: f64::NEG_INFINITY,
    })
}

/// Pinned sheet, the tethered patches under it and a crosswise strip pair beside it.
fn scene(threaded: bool) -> Result<(ModelBuilder, Vec<Tether>, u32)> {
    let mut b = ModelBuilder::new();
    let (nx, nz) = (13, 6);
    let sheet = cloth(
        &mut b,
        Vec3::new(-1.5, SHEET_Y, -0.6),
        Vec3::X * 3.0,
        Vec3::Z * 1.2,
        nx,
        nz,
    );
    for i in 0..nx * nz {
        b.pin_particle(sheet + i);
    }
    let mut tethers = Vec::new();
    for (k, &(x, ..)) in TETHERS[..STRIP].iter().enumerate() {
        let (origin, v) = if threaded && k == 0 {
            (
                Vec3::new(x - PATCH / 2.0, SHEET_Y - PATCH / 2.0, 0.05),
                Vec3::Y * PATCH,
            )
        } else {
            (
                Vec3::new(x - PATCH / 2.0, START_Y, -PATCH / 2.0),
                Vec3::Z * PATCH,
            )
        };
        let frame = [origin, Vec3::X * PATCH, v];
        tethers.push(tether(&mut b, frame, PATCH_NODES, k)?);
    }
    let x = TETHERS[STRIP].0;
    let fixed = cloth(
        &mut b,
        Vec3::new(x - 0.6, SHEET_Y, -0.005),
        Vec3::X * 1.2,
        Vec3::Z * 0.01,
        2,
        2,
    );
    for i in 0..4 {
        b.pin_particle(fixed + i);
    }
    let frame = [
        Vec3::new(x - 0.005, START_Y, -0.6),
        Vec3::X * 0.01,
        Vec3::Z * 1.2,
    ];
    tethers.push(tether(&mut b, frame, 2, STRIP)?);
    Ok((b, tethers, fixed))
}

fn build() -> Result<Box<dyn Scene>> {
    let refusal = match scene(true)?.0.build() {
        Ok(_) => String::new(),
        Err(e) => e.to_string(),
    };
    let (b, tethers, fixed_strip) = scene(false)?;
    let model = b.build()?;
    let (mut sheet, mut patches, mut strips) = (Vec::new(), Vec::new(), Vec::new());
    grid_triangles(0, 13, 6, &mut sheet);
    for t in &tethers[..STRIP] {
        grid_triangles(t.first, PATCH_NODES, PATCH_NODES, &mut patches);
    }
    grid_triangles(fixed_strip, 2, 2, &mut strips);
    grid_triangles(tethers[STRIP].first, 2, 2, &mut strips);
    Ok(Box::new(ClothSnap {
        state: model.state()?,
        next: model.state()?,
        control: model.control(),
        model,
        contacts: Contacts::with_capacity(1),
        solver: VbdSolver::new_cpu()
            .with_iterations(8)
            .with_contact_stiffness(1.0e5)
            .with_vt_contact_margin(MARGIN),
        sheet,
        patches,
        strips,
        tethers,
        fixed_strip,
        refusal,
        time: 0.0,
    }))
}

impl ClothSnap {
    fn points(&self) -> Vec<Vec3> {
        self.state
            .particle_q
            .host()
            .map(<[Vec3]>::to_vec)
            .unwrap_or_default()
    }

    /// Height of the free strip's long edges where they cross the pinned strip's.
    fn crossing(&self, q: &[Vec3]) -> f64 {
        let free = self.tethers[STRIP].first;
        let mut highest = f64::NEG_INFINITY;
        for side in 0..2 {
            let (p0, p1) = (q[(free + side) as usize], q[(free + 2 + side) as usize]);
            for z in [-0.005, 0.005] {
                let t = (z - p0.z) / (p1.z - p0.z);
                highest = highest.max(p0.y + (p1.y - p0.y) * t);
            }
        }
        highest
    }

    fn snap(&mut self) -> Result<()> {
        for t in &self.tethers {
            if self.time >= t.snap_at && self.time < t.snap_at + FRAME_DT {
                let q = self.state.particle_q.host_mut()?;
                for &a in &t.anchors {
                    q[a as usize].y = SNAP_Y;
                }
                let qd = self.state.particle_qd.host_mut()?;
                for v in &mut qd[t.first as usize..(t.first + t.count) as usize] {
                    v.y = t.launch;
                }
            }
        }
        Ok(())
    }
}

impl Scene for ClothSnap {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / FRAME_DT).round() as usize {
            self.snap()?;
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
            let q = self.state.particle_q.host()?;
            for k in 0..self.tethers.len() {
                let t = &self.tethers[k];
                let top = if k == STRIP {
                    self.crossing(q)
                } else {
                    let range = t.first as usize..(t.first + t.count) as usize;
                    range.map(|i| q[i].y).fold(f64::NEG_INFINITY, f64::max)
                };
                let t = &mut self.tethers[k];
                t.top = top;
                t.highest = t.highest.max(top);
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let q = self.points();
        canvas.surface(
            &q,
            &self.sheet,
            palette::mix(palette::STEEL, palette::TEAL, 0.35),
        );
        canvas.surface(
            &q,
            &self.patches,
            palette::mix(palette::LIME, palette::TEAL, 0.2),
        );
        canvas.surface(&q, &self.strips, palette::cycle(1));
        let free = self.tethers[STRIP].first as usize;
        for (a, b) in [
            (self.fixed_strip as usize, self.fixed_strip as usize + 1),
            (self.fixed_strip as usize + 2, self.fixed_strip as usize + 3),
            (free, free + 2),
            (free + 1, free + 3),
        ] {
            canvas.cylinder(q[a], q[b], 0.006, palette::cycle(1));
        }
        for t in &self.tethers {
            for (&c, &a) in t.corners.iter().zip(&t.anchors) {
                canvas.cylinder(q[c as usize], q[a as usize], 0.003, palette::STEEL);
            }
        }
        for (k, t) in self.tethers.iter().enumerate() {
            let name = match k {
                STRIP => format!("strip at {:3.0} m/s ", t.launch),
                _ if TETHERS[k].2 == PRESSING => "patch pressed 1.6 MN".to_string(),
                _ => format!("patch at {:3.0} m/s ", t.launch),
            };
            canvas.text(format!(
                "{name}  highest {:9.4} mm   now {:9.4} mm",
                (t.highest - SHEET_Y) * 1e3,
                (t.top - SHEET_Y) * 1e3
            ));
        }
        canvas.text(format!(
            "threaded start: {}",
            if self.refusal.is_empty() {
                "built"
            } else {
                "refused"
            }
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.state.particle_q.host()?.iter().all(|p| p.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut checks: Vec<Check> = self
            .tethers
            .iter()
            .enumerate()
            .map(|(k, t)| {
                let name = if k < STRIP { "patch" } else { "strip crossing" };
                Check::at_most(
                    format!("{name} {k} above the pinned cloth"),
                    (t.highest - SHEET_Y) * 1e3,
                    0.0,
                    "mm",
                )
            })
            .collect();
        checks.extend(self.tethers.iter().enumerate().map(|(k, t)| {
            Check::at_least(
                format!("tether {k} held in contact at the end"),
                (t.top - SHEET_Y) * 1e3,
                -MARGIN * 1e3,
                "mm",
            )
        }));
        checks.push(Check::at_least(
            "threaded start refused",
            if self.refusal.is_empty() { 0.0 } else { 1.0 },
            1.0,
            "",
        ));
        checks
    }
}
