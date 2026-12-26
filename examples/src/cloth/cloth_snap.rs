use crate::harness::prelude::*;
use crate::harness::soft::Fabric;
use molla_core::WorldId;
use molla_sim::{ClothGrid, ClothMeshId, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "cloth_snap",
    about: "Cloth shot up at a sheet at 90 m/s: the whole flight is one solver step, and it still stops under it.",
    look_for: "each patch flies up from its block and stops flat under the sheet; the flight is slowed 40 times. The patches fly at 30, 60 and 90 m/s, and a fourth is pulled up by springs that press it into the sheet with 1.6 MN. The solver steps are 1/60 s, so at 60 and 90 m/s a whole flight lies inside one step: between two solved steps a patch is drawn on a straight line at its launch speed. The checks count the steps of each flight and include a pair that is not drawn, a narrow strip that flies crosswise at a narrow pinned strip at 90 m/s. VBD pairs the cloths through their reach, bounds every particle's travel by its clearance, solves vertex-triangle and edge-edge pairs with a log barrier below half the margin, and runs no CCD pass. A start threaded through the sheet is refused at build.",
    view: View::Fixed(camera([-1.05, 0.66, 0.0], 2.2, 0.35, -0.12)),
    seconds: 10.0,
    limits: Limits::DEFAULT,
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
    (2.4, 90.0, SPRING, 3.0),
];
const STRIP: usize = 4;
/// Solver steps each patch needs from its launch to the sheet.
const FLIGHT: [usize; STRIP] = [2, 1, 1, 1];
const MASS: f64 = 0.01;
const MARGIN: f64 = 0.01;
const FRAME_DT: f64 = 1.0 / 60.0;
/// Solver steps drawn slowed down after each launch, and the video frames each of them lasts.
const SLOW_STEPS: usize = 2;
const SLOW_FRAMES: usize = 20;
const SHEET_NODES: (u32, u32) = (13, 6);
const SHEET_TONE: Color32 = palette::TEAL;
const FREE_TONE: Color32 = palette::CORAL;

/// Free cloth launched up at `snap_at`, when the anchors of its springs jump above the pinned
/// cloth.
struct Tether {
    first: u32,
    count: u32,
    /// Nodes per side of its square grid.
    side: u32,
    anchors: Vec<u32>,
    snap_at: f64,
    launch: f64,
    /// Solver steps since the launch, up to the first contact.
    steps: usize,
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
    tethers: Vec<Tether>,
    refusal: String,
    time: f64,
    /// Nodes before the last solver step.
    before: Vec<Vec3>,
    /// Video frame inside the last step while it is drawn slowed down.
    frame: Option<usize>,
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
    let corners = [first, first + n - 1, first + n * (n - 1), first + n * n - 1];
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
        side: n,
        anchors,
        snap_at,
        launch,
        steps: 0,
        highest: f64::NEG_INFINITY,
        top: f64::NEG_INFINITY,
    })
}

/// Pinned sheet, the tethered patches under it and a crosswise strip pair beside it.
fn scene(threaded: bool) -> Result<(ModelBuilder, Vec<Tether>)> {
    let mut b = ModelBuilder::new();
    let (nx, nz) = SHEET_NODES;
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
    Ok((b, tethers))
}

fn build() -> Result<Box<dyn Scene>> {
    let refusal = match scene(true)?.0.build() {
        Ok(_) => String::new(),
        Err(e) => e.to_string(),
    };
    let (b, tethers) = scene(false)?;
    let model = b.build()?;
    let state = model.state()?;
    Ok(Box::new(ClothSnap {
        before: state.particle_q.host()?.to_vec(),
        state,
        next: model.state()?,
        control: model.control(),
        model,
        contacts: Contacts::with_capacity(1),
        solver: VbdSolver::new_cpu()
            .with_iterations(8)
            .with_contact_stiffness(1.0e5)
            .with_vt_contact_margin(MARGIN),
        tethers,
        refusal,
        time: 0.0,
        frame: None,
    }))
}

/// Height of the free strip's long edges where they cross the pinned strip's.
fn crossing(q: &[Vec3], free: u32) -> f64 {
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

impl Tether {
    fn nodes(&self) -> std::ops::Range<usize> {
        self.first as usize..(self.first + self.count) as usize
    }

    /// Height of the highest point that meets the pinned cloth.
    fn reach(&self, q: &[Vec3], strip: bool) -> f64 {
        if strip {
            crossing(q, self.first)
        } else {
            q[self.nodes()]
                .iter()
                .map(|p| p.y)
                .fold(f64::NEG_INFINITY, f64::max)
        }
    }
}

impl ClothSnap {
    /// Launch the tethers due at the current time.
    fn snap(&mut self) -> Result<()> {
        for t in &self.tethers {
            if self.time >= t.snap_at && self.time < t.snap_at + FRAME_DT {
                let q = self.state.particle_q.host_mut()?;
                for &a in &t.anchors {
                    q[a as usize].y = SNAP_Y;
                }
                let qd = self.state.particle_qd.host_mut()?;
                for v in &mut qd[t.nodes()] {
                    v.y = t.launch;
                }
            }
        }
        Ok(())
    }

    /// One solver step.
    fn advance(&mut self) -> Result<()> {
        self.snap()?;
        self.before = self.state.particle_q.host()?.to_vec();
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
        let start = self.time;
        self.time += FRAME_DT;
        let q = self.state.particle_q.host()?;
        for (k, t) in self.tethers.iter_mut().enumerate() {
            if start >= t.snap_at && t.highest < SHEET_Y - MARGIN {
                t.steps += 1;
            }
            t.top = t.reach(q, k == STRIP);
            t.highest = t.highest.max(t.top);
        }
        Ok(())
    }

    /// Whether the next solver step is one of the slowed ones after a launch.
    fn slow(&self) -> bool {
        let window = SLOW_STEPS as f64 * FRAME_DT;
        self.tethers
            .iter()
            .any(|t| self.time >= t.snap_at && self.time < t.snap_at + window)
    }

    /// Nodes at the drawn moment. Inside a slowed step a launched cloth covers its way at its
    /// launch speed and then stays, everything else moves evenly.
    fn shown(&self) -> Vec<Vec3> {
        let Ok(after) = self.state.particle_q.host() else {
            return Vec::new();
        };
        let Some(frame) = self.frame else {
            return after.to_vec();
        };
        let share = (frame + 1) as f64 / SLOW_FRAMES as f64;
        let mut q: Vec<Vec3> = self
            .before
            .iter()
            .zip(after)
            .map(|(a, b)| a.lerp(*b, share))
            .collect();
        for t in &self.tethers {
            let rise = t
                .nodes()
                .map(|i| after[i].y - self.before[i].y)
                .sum::<f64>()
                / f64::from(t.count);
            let flown = t.launch * share * FRAME_DT;
            if t.launch > 0.0 && rise > 0.02 {
                for i in t.nodes() {
                    q[i] = self.before[i].lerp(after[i], (flown / rise).min(1.0));
                }
            }
        }
        q
    }

    /// Camera target x, gliding from each patch to the next after it lands.
    fn watch(&self) -> f64 {
        let mut x = TETHERS[0].0;
        for pair in TETHERS[..STRIP].windows(2) {
            let (from, to) = (pair[0].3 + 0.15, pair[1].3 - 0.1);
            let s = ((self.time - from) / (to - from)).clamp(0.0, 1.0);
            if self.time > from {
                x = pair[0].0 + (pair[1].0 - pair[0].0) * s * s * (3.0 - 2.0 * s);
            }
        }
        x
    }

    /// The patch launched last, or the first one before any launch.
    fn current(&self) -> usize {
        self.tethers[..STRIP]
            .iter()
            .rposition(|t| self.time > t.snap_at)
            .unwrap_or(0)
    }
}

/// Frame of round tubes along the rectangle from `a` to `b` at the sheet's height, on four legs.
fn stand(a: [f64; 2], b: [f64; 2], canvas: &mut Canvas) {
    let y = SHEET_Y + 0.01;
    let corners =
        [[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]].map(|[x, z]| Vec3::new(x, y, z));
    for i in 0..4 {
        canvas.capsule(corners[i], corners[(i + 1) % 4], 0.018, palette::AMBER);
        canvas.cylinder(corners[i].with_y(0.0), corners[i], 0.018, palette::AMBER);
    }
}

impl Scene for ClothSnap {
    fn step(&mut self, dt: f64) -> Result<()> {
        if let Some(frame) = self.frame.filter(|f| f + 1 < SLOW_FRAMES) {
            self.frame = Some(frame + 1);
            return Ok(());
        }
        self.frame = None;
        for _ in 0..(dt / FRAME_DT).round() as usize {
            let slow = self.slow();
            self.advance()?;
            if slow {
                self.frame = Some(0);
                break;
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::TABLE_TOP);
        canvas.focus = Some(Vec3::new(self.watch(), 0.66, 0.0));
        let q = self.shown();
        let grid = |first: u32, nx: u32, ny: u32| ClothGrid {
            mesh: ClothMeshId(0),
            first,
            nx,
            ny,
        };
        let cloth = |canvas: &mut Canvas, grid: ClothGrid, tone: Color32| {
            let look = Fabric {
                refine: 3,
                thickness: 0.003,
                colour: &|u, v, _| {
                    let hem = u.min(v).min(1.0 - u).min(1.0 - v) < 0.02;
                    if hem { palette::IVORY } else { tone }
                },
            };
            canvas.cloth_grid(&grid, &q, &look);
        };
        cloth(canvas, grid(0, SHEET_NODES.0, SHEET_NODES.1), SHEET_TONE);
        for t in &self.tethers[..STRIP] {
            cloth(canvas, grid(t.first, t.side, t.side), FREE_TONE);
        }
        stand([-1.52, -0.62], [1.52, 0.62], canvas);
        for (x, ..) in &TETHERS[..STRIP] {
            let half = Vec3::new(0.1, 0.14, 0.1);
            let at = Vec3::new(*x, half.y, 0.0);
            canvas.cuboid(Transform::from_translation(at), half, palette::VIOLET);
        }
        let k = self.current();
        let t = &self.tethers[k];
        let gap = 1e3 * (SHEET_Y - t.reach(&q, false));
        canvas.text(if TETHERS[k].2 == PRESSING {
            format!("patch {} of 4  pressed on with 1.6 MN", k + 1)
        } else {
            format!("patch {} of 4  shot up at {:.0} m/s", k + 1, t.launch)
        });
        canvas.text(format!("gap to the sheet  {gap:6.1} mm"));
        canvas.text(match (self.frame, FLIGHT[k]) {
            (None, _) => "real time".to_string(),
            (_, 1) => "slowed 40 times, solved in 1 step".to_string(),
            (_, n) => format!("slowed 40 times, solved in {n} steps"),
        });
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
        checks.extend(
            self.tethers
                .iter()
                .zip(FLIGHT)
                .enumerate()
                .map(|(k, (t, n))| {
                    Check::at_most(
                        format!("patch {k} steps off the {n} on screen"),
                        t.steps.abs_diff(n) as f64,
                        0.0,
                        "",
                    )
                }),
        );
        checks.push(Check::at_least(
            "threaded start refused",
            if self.refusal.is_empty() { 0.0 } else { 1.0 },
            1.0,
            "",
        ));
        checks
    }
}
