use crate::harness::prelude::*;
use molla_core::WorldId;
use molla_sim::{Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "cloth_snap",
    about: "Cloth patches shot at a pinned sheet at up to 90 m/s stop against it without passing through",
    look_for: "seen from under the sheet, each patch stops flat against it within one step; the video holds 1 s on that step, then pulls back to show in dashed violet the same step run with contact off, which the springs carry 2 to 3 m past the sheet; sheet cells glow amber to coral by how deep the cloth sits in the 10 mm contact margin, the pressed patch hottest; the crosswise strip stops under the pinned strip where only their edges meet, and a start threaded through the sheet is refused at build. The patches fly up at 30, 60 and 90 m/s, one pulled up by springs that press it into the sheet with 1.6 MN, and a strip flies crosswise at 90 m/s, toward pinned cloth 0.7 m away, at steps of 1/60 s. VBD pairs them through their reach, bounds every particle's travel by its clearance, solves vertex-triangle and edge-edge pairs with a log barrier below half the margin, and runs no CCD pass.",
    view: View::Fixed(camera([-1.05, SHEET_Y, 0.0], 1.2, 0.35, -0.85)),
    seconds: 12.0,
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
    (2.4, 90.0, SPRING, 5.0),
];
const STRIP: usize = 4;
const MASS: f64 = 0.01;
const MARGIN: f64 = 0.01;
const FRAME_DT: f64 = 1.0 / 60.0;
/// Video time held on the step in which a tether reaches the pinned cloth (s).
const HOLD: f64 = 1.0;
const SHEET_NODES: (u32, u32) = (13, 6);
const SHEET_TONE: Color32 = Color32::from_rgb(92, 150, 158);
const FREE_TONE: Color32 = Color32::from_rgb(131, 219, 119);
const GHOST: Color32 = Color32::from_rgb(150, 124, 222);
const SPRING_TONE: Color32 = Color32::from_rgb(70, 78, 92);

/// Free cloth launched up at `snap_at`, when the anchors of its springs jump above the pinned
/// cloth.
struct Tether {
    first: u32,
    count: u32,
    /// Nodes per side of its square grid.
    side: u32,
    corners: Vec<u32>,
    anchors: Vec<u32>,
    snap_at: f64,
    launch: f64,
    highest: f64,
    top: f64,
    touched: bool,
    /// Its nodes just before launch, and in the contact-free run when it first touched.
    launched_from: Vec<Vec3>,
    ghost: Vec<Vec3>,
}

/// The same model stepped with contact off.
struct Ghost {
    solver: VbdSolver,
    state: State,
    next: State,
}

struct ClothSnap {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: VbdSolver,
    ghost: Option<Ghost>,
    sheet: Vec<[usize; 3]>,
    patches: Vec<[usize; 3]>,
    strips: Vec<[usize; 3]>,
    tethers: Vec<Tether>,
    fixed_strip: u32,
    refusal: String,
    time: f64,
    /// Video frames left in the hold, its length, and the tether it shows.
    hold: usize,
    hold_frames: usize,
    shown: Option<usize>,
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
        side: n,
        corners,
        anchors,
        snap_at,
        launch,
        highest: f64::NEG_INFINITY,
        top: f64::NEG_INFINITY,
        touched: false,
        launched_from: Vec::new(),
        ghost: Vec::new(),
    })
}

/// Pinned sheet, the tethered patches under it and a crosswise strip pair beside it.
fn scene(threaded: bool) -> Result<(ModelBuilder, Vec<Tether>, u32)> {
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
    grid_triangles(0, SHEET_NODES.0, SHEET_NODES.1, &mut sheet);
    for t in &tethers[..STRIP] {
        grid_triangles(t.first, PATCH_NODES, PATCH_NODES, &mut patches);
    }
    grid_triangles(fixed_strip, 2, 2, &mut strips);
    grid_triangles(tethers[STRIP].first, 2, 2, &mut strips);
    let solver = || VbdSolver::new_cpu().with_iterations(8);
    Ok(Box::new(ClothSnap {
        state: model.state()?,
        next: model.state()?,
        ghost: Some(Ghost {
            solver: solver().with_contact_stiffness(0.0),
            state: model.state()?,
            next: model.state()?,
        }),
        control: model.control(),
        model,
        contacts: Contacts::with_capacity(1),
        solver: solver()
            .with_contact_stiffness(1.0e5)
            .with_vt_contact_margin(MARGIN),
        sheet,
        patches,
        strips,
        tethers,
        fixed_strip,
        refusal,
        time: 0.0,
        hold: 0,
        hold_frames: 0,
        shown: None,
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

    /// Launches the tethers due at the current time in `state`.
    fn snap(tethers: &[Tether], time: f64, state: &mut State) -> Result<()> {
        for t in tethers {
            if time >= t.snap_at && time < t.snap_at + FRAME_DT {
                let q = state.particle_q.host_mut()?;
                for &a in &t.anchors {
                    q[a as usize].y = SNAP_Y;
                }
                let qd = state.particle_qd.host_mut()?;
                for v in &mut qd[t.first as usize..(t.first + t.count) as usize] {
                    v.y = t.launch;
                }
            }
        }
        Ok(())
    }

    /// One step of both runs; returns the tether that first reached the pinned cloth in it.
    fn advance(&mut self) -> Result<Option<usize>> {
        let q = self.state.particle_q.host()?;
        for t in &mut self.tethers {
            if self.time >= t.snap_at && self.time < t.snap_at + FRAME_DT {
                t.launched_from = q[t.first as usize..(t.first + t.count) as usize].to_vec();
            }
        }
        Self::snap(&self.tethers, self.time, &mut self.state)?;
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
        if let Some(ghost) = &mut self.ghost {
            Self::snap(&self.tethers, self.time, &mut ghost.state)?;
            Solver::step(
                &mut ghost.solver,
                &self.model,
                &ghost.state,
                &self.control,
                &self.contacts,
                FRAME_DT,
                &mut ghost.next,
            )?;
            std::mem::swap(&mut ghost.state, &mut ghost.next);
        }
        self.time += FRAME_DT;
        let q = self.state.particle_q.host()?;
        let mut touched = None;
        for k in 0..self.tethers.len() {
            let t = &self.tethers[k];
            let range = t.first as usize..(t.first + t.count) as usize;
            let top = if k == STRIP {
                self.crossing(q)
            } else {
                range
                    .clone()
                    .map(|i| q[i].y)
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            let ghost = match &self.ghost {
                Some(ghost) => ghost.state.particle_q.host()?[range].to_vec(),
                None => Vec::new(),
            };
            let t = &mut self.tethers[k];
            t.top = top;
            t.highest = t.highest.max(top);
            if self.time > t.snap_at && !t.touched && top >= SHEET_Y - MARGIN {
                t.touched = true;
                t.ghost = ghost;
                touched = Some(k);
            }
        }
        if self.tethers.iter().all(|t| t.touched) {
            self.ghost = None;
        }
        Ok(touched)
    }

    /// Depth into the contact margin, as a fraction of it, of the free cloth nodes under each
    /// sheet triangle.
    fn activity(&self, q: &[Vec3]) -> Vec<f64> {
        let free: Vec<Vec3> = self
            .tethers
            .iter()
            .flat_map(|t| &q[t.first as usize..(t.first + t.count) as usize])
            .copied()
            .filter(|p| p.y <= SHEET_Y && p.y > SHEET_Y - MARGIN)
            .collect();
        self.sheet
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| q[i]);
                free.iter()
                    .filter(|p| {
                        let side = |u: Vec3, v: Vec3| {
                            (v.x - u.x) * (p.z - u.z) - (v.z - u.z) * (p.x - u.x)
                        };
                        let s = [side(a, b), side(b, c), side(c, a)];
                        s.iter().all(|&x| x >= 0.0) || s.iter().all(|&x| x <= 0.0)
                    })
                    .map(|p| 1.0 - (SHEET_Y - p.y) / MARGIN)
                    .fold(0.0, f64::max)
            })
            .collect()
    }

    /// Camera target x, gliding from each tether to the next after it lands.
    fn watch(&self) -> f64 {
        let mut x = TETHERS[0].0;
        for pair in TETHERS.windows(2) {
            let (from, to) = (pair[0].3 + 0.15, pair[1].3 - 0.35);
            let s = ((self.time - from) / (to - from)).clamp(0.0, 1.0);
            if self.time > from {
                x = pair[0].0 + (pair[1].0 - pair[0].0) * s * s * (3.0 - 2.0 * s);
            }
        }
        x
    }
}

/// Glow of a sheet cell at `activity`, amber at the edge of the margin to coral at contact.
fn heat(activity: f64) -> Color32 {
    palette::mix(palette::AMBER, palette::CORAL, activity)
}

/// Rows and columns of a `side`×`side` node grid.
fn grid_lines(points: &[Vec3], side: usize, radius: f64, color: Color32, canvas: &mut Canvas) {
    for i in 0..side {
        let row: Vec<Vec3> = (0..side).map(|j| points[i * side + j]).collect();
        let column: Vec<Vec3> = (0..side).map(|j| points[j * side + i]).collect();
        canvas.polyline(&row, radius, color);
        canvas.polyline(&column, radius, color);
    }
}

/// Dashes of `DASH` m every `2 DASH` m from `a` to `b`.
fn dashed(a: Vec3, b: Vec3, radius: f64, color: Color32, canvas: &mut Canvas) {
    const DASH: f64 = 0.05;
    let length = (b - a).length();
    let mut s = 0.0;
    while s < length {
        let end = (s + DASH).min(length);
        canvas.cylinder(
            a.lerp(b, s / length),
            a.lerp(b, end / length),
            radius,
            color,
        );
        s += 2.0 * DASH;
    }
}

impl Scene for ClothSnap {
    fn step(&mut self, dt: f64) -> Result<()> {
        if self.hold > 0 {
            self.hold -= 1;
            if self.hold == 0 {
                self.shown = None;
            }
            return Ok(());
        }
        for _ in 0..(dt / FRAME_DT).round() as usize {
            if let Some(k) = self.advance()? {
                self.shown = Some(k);
                self.hold = (HOLD / dt).round() as usize;
                self.hold_frames = self.hold;
                break;
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let q = self.points();
        let shown = self.shown.map(|k| &self.tethers[k]);
        let wide = shown.filter(|_| 2 * self.hold <= self.hold_frames);
        let scale = match wide {
            Some(t) => {
                let (low, high) = t
                    .launched_from
                    .iter()
                    .chain(&t.ghost)
                    .fold((SHEET_Y, SHEET_Y), |(lo, hi), p| (lo.min(p.y), hi.max(p.y)));
                let centre = 0.5 * (low + high);
                let distance = (high - low + 1.2) / 0.7;
                let pitch = ((0.6 - centre) / distance).clamp(-0.6, 0.0).asin();
                let x = TETHERS[self.shown.unwrap_or(0)].0;
                canvas.camera = Some(camera([x, centre, 0.0], distance, 0.35, pitch));
                distance / 1.2
            }
            None => {
                canvas.camera = Some(camera([self.watch(), SHEET_Y, 0.0], 1.2, 0.35, -0.85));
                1.0
            }
        };
        for (t, a) in self.sheet.iter().zip(self.activity(&q)) {
            if a > 0.0 {
                canvas.surface(&q, std::slice::from_ref(t), heat(a));
            }
        }
        let (nx, nz) = (SHEET_NODES.0 as usize, SHEET_NODES.1 as usize);
        for j in 0..nz {
            canvas.polyline(&q[j * nx..(j + 1) * nx], 0.0025 * scale, SHEET_TONE);
        }
        for i in 0..nx {
            let column: Vec<Vec3> = (0..nz).map(|j| q[j * nx + i]).collect();
            canvas.polyline(&column, 0.0025 * scale, SHEET_TONE);
        }
        canvas.fabric(&q, &self.patches, FREE_TONE);
        let crossing = self.tethers[STRIP].top;
        let fixed = if crossing <= SHEET_Y && crossing > SHEET_Y - MARGIN {
            heat(1.0 - (SHEET_Y - crossing) / MARGIN)
        } else {
            SHEET_TONE
        };
        let half = self.strips.len() / 2;
        canvas.fabric(&q, &self.strips[..half], fixed);
        canvas.fabric(&q, &self.strips[half..], FREE_TONE);
        let (pinned, free) = (
            self.fixed_strip as usize,
            self.tethers[STRIP].first as usize,
        );
        for (a, b, color) in [
            (pinned, pinned + 1, fixed),
            (pinned + 2, pinned + 3, fixed),
            (free, free + 2, FREE_TONE),
            (free + 1, free + 3, FREE_TONE),
        ] {
            canvas.cylinder(q[a], q[b], 0.006, color);
        }
        for t in &self.tethers {
            for (&c, &a) in t.corners.iter().zip(&t.anchors) {
                canvas.cylinder(q[c as usize], q[a as usize], 0.001 * scale, SPRING_TONE);
            }
        }
        if let Some(t) = shown {
            for &c in &t.corners {
                let i = (c - t.first) as usize;
                dashed(
                    t.launched_from[i],
                    t.ghost[i],
                    0.0025 * scale,
                    GHOST,
                    canvas,
                );
            }
            grid_lines(&t.ghost, t.side as usize, 0.003 * scale, GHOST, canvas);
        }
        let highest: Vec<String> = self
            .tethers
            .iter()
            .enumerate()
            .map(|(k, t)| {
                let name = match k {
                    STRIP => format!("strip {:.0} m/s", t.launch),
                    _ if TETHERS[k].2 == PRESSING => "pressed 1.6 MN".to_string(),
                    _ => format!("{:.0} m/s", t.launch),
                };
                format!("{name} {:.1}", (t.highest - SHEET_Y) * 1e3)
            })
            .collect();
        let half = highest.len().div_ceil(2);
        canvas.text(format!(
            "highest over the sheet, mm:  {}",
            highest[..half].join("   ")
        ));
        canvas.text(format!(
            "                             {}",
            highest[half..].join("   ")
        ));
        canvas.text(format!(
            "glow: cloth inside the 10 mm margin   threaded start {}   t = {:.3} s",
            if self.refusal.is_empty() {
                "built"
            } else {
                "refused"
            },
            self.time
        ));
        if let Some(t) = shown {
            let past = t
                .ghost
                .iter()
                .map(|p| p.y)
                .fold(f64::NEG_INFINITY, f64::max)
                - SHEET_Y;
            canvas.text("held 1 s on the step it stopped in");
            canvas.text(format!(
                "dashed violet: that step with contact off, {past:.2} m past the sheet"
            ));
        }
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
