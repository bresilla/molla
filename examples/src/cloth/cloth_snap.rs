use crate::harness::prelude::*;
use crate::harness::soft::{Fabric, edges, sheet_triangles};
use molla_core::{BodyId, WorldId};
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::barrier_contact::BarrierParams;
use molla_solvers::{BarrierSolver, Solver};

pub const SPEC: Spec = Spec {
    name: "cloth_snap",
    about: "Cloth patches shot up at 30, 60 and 90 m/s hit sheets held by their edges. Each sheet bulges, stops its patch and throws it back.",
    look_for: "all three patches start together; the fastest arrives first. Each sheet bulges like a sail, more at higher speed, and a ripple runs out to the frame and back. The patches come back down crumpled; the two faster ones land. Nothing passes through a sheet, and each patch arrives at the speed it was shot at. Slowed 160 times while the patches hit, then 30 times. The sheets are 0.8 m canvas of 300 g/m2 and 25 kN/m, held along their edges, 41 by 41 nodes. The patches are 0.3 m cotton of 150 g/m2 and 5 kN/m, 25 by 25 nodes. One barrier solve on the CPU moves each pair, 1920 steps a second, with no air. Two more pairs are checked and not drawn: a patch pressed on a fixed sheet with 1.6 MN, the weight of 160 tonnes and far beyond any real cloth, and a narrow strip shot crosswise at a fixed strip at 90 m/s. A start threaded through the sheet is refused.",
    view: View::Fixed(camera([0.0, 0.36, 0.0], 2.6, 0.25, 0.106)),
    seconds: 9.0,
    limits: Limits {
        budget: 7200.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const SHEET_Y: f64 = 0.45;
const START_Y: f64 = 0.015;
/// Speed (m/s) and place across the picture (m) of each drawn patch.
const SHOTS: [(f64, f64); 3] = [(30.0, -0.98), (60.0, 0.0), (90.0, 0.98)];
const NAMES: [&str; 5] = [
    "30 m/s patch",
    "60 m/s patch",
    "90 m/s patch",
    "pressed patch",
    "strip",
];
const SHEET: f64 = 0.8;
const SHEET_NODES: u32 = 41;
const PATCH: f64 = 0.3;
const PATCH_NODES: u32 = 25;
/// Areal density (kg/m²), membrane stiffness (N/m) and bending stiffness (N m).
const CANVAS: (f64, f64, f64) = (0.3, 2.5e4, 5.0e-5);
const COTTON: (f64, f64, f64) = (0.15, 5.0e3, 5.0e-6);
const THICKNESS: f64 = 4.0e-4;
/// Height (m) of the waves in a patch at the start.
const WAVE: f64 = 0.004;
/// Distance (m) at which cloth starts to push cloth away.
const REACH: f64 = 3.0e-3;
const STEP: f64 = 1.0 / 1920.0;
/// Force (N) spread over the pressed patch, reached after `PRESS_RAMP` (s) and held to
/// `PRESS_END` (s).
const PRESS: f64 = 1.6e6;
const PRESS_RAMP: f64 = 0.01;
const PRESS_END: f64 = 0.03;
/// Gap (m) between the pressed patch and its sheet at the start.
const PRESS_GAP: f64 = 0.01;
/// Rest before the launch (s), and the end of the slowest part of the film (s).
const LAUNCH: f64 = 0.003;
const NEAR_END: f64 = 0.043;
const SLOW_NEAR: f64 = 160.0;
const SLOW_FAR: f64 = 30.0;
/// Largest edge stretch (%) of a sheet and of a patch.
const STRETCH_LIMIT: f64 = 5.0;
const TIME_SLACK: f64 = 1.0e-9;

/// One free cloth under one held cloth, with their own solver.
struct Pair {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: BarrierSolver,
    held: ClothGrid,
    free: ClothGrid,
    threads: Vec<([usize; 2], f64)>,
    speed: f64,
    press: f64,
    solved: usize,
    /// Nodes before the last solver step.
    before: Vec<Vec3>,
    /// Mean speed up (m/s) of the free cloth when it last had no contact on its way up.
    arrival: Option<f64>,
    /// Largest height (m) of a node or an edge's middle of the free cloth over the held one, share
    /// of stretch of the held and the free cloth, and rise (m) of the held cloth's middle so far.
    above: f64,
    stretch: [f64; 2],
    bulge: f64,
}

fn fabric((density, stiffness, bending): (f64, f64, f64)) -> Result<ClothMaterial> {
    Ok(
        ClothMaterial::neo_hookean(stiffness / THICKNESS, 0.3, THICKNESS, density)?
            .with_bending(bending),
    )
}

/// The held and the free cloth: origin, sides and nodes along each.
struct Layout {
    held: ([Vec3; 3], u32, u32),
    free: ([Vec3; 3], u32, u32),
    /// Every node of the held cloth is fixed, not only its edges.
    fixed: bool,
}

/// Square of side `side` around the axis at height `y`.
fn square(side: f64, y: f64) -> [Vec3; 3] {
    let corner = Vec3::new(-side / 2.0, y, -side / 2.0);
    [corner, Vec3::X * side, Vec3::Z * side]
}

impl Pair {
    fn new(layout: &Layout, speed: f64, press: f64) -> Result<Self> {
        let mut b = ModelBuilder::new();
        b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)?;
        let mut sheet = |([origin, u, v], nx, ny): ([Vec3; 3], u32, u32), cloth| {
            b.add_cloth_sheet(origin, u, v, nx, ny, cloth, REACH, WorldId(0))
        };
        // A strip one cell wide has no inner edge to bend about.
        let cloth = |cloth: (f64, f64, f64), nx| {
            fabric((cloth.0, cloth.1, if nx > 2 { cloth.2 } else { 0.0 }))
        };
        let held = sheet(layout.held, cloth(CANVAS, layout.held.1)?)?;
        let free = sheet(layout.free, cloth(COTTON, layout.free.1)?)?;
        for j in 0..held.ny {
            for i in 0..held.nx {
                let rim = i == 0 || j == 0 || i == held.nx - 1 || j == held.ny - 1;
                if layout.fixed || rim {
                    b.pin_particle(held.particle(i, j));
                }
            }
        }
        let model = b.build()?;
        let mut state = model.state()?;
        let nodes = nodes(&free);
        if press == 0.0 && free.nx > 2 {
            for p in &mut state.particle_q.host_mut()?[nodes.clone()] {
                p.y += WAVE * (p.x * 25.0).sin() * (p.z * 17.0 + 1.0).cos();
            }
        }
        for v in &mut state.particle_qd.host_mut()?[nodes] {
            v.y = speed;
        }
        let q = model.state()?.particle_q.host()?.to_vec();
        let threads = [&held, &free]
            .into_iter()
            .flat_map(|grid| edges(&sheet_triangles(grid)))
            .map(|[a, b]| ([a, b], q[a].distance(q[b])))
            .collect();
        Ok(Self {
            before: state.particle_q.host()?.to_vec(),
            next: model.state()?,
            control: model.control(),
            contacts: Contacts::with_capacity(1),
            solver: BarrierSolver::new().with_params(BarrierParams {
                dhat: REACH,
                newton_tol: 1.0e-2,
                cg_tol: 1.0e-3,
                max_newton_iters: 300,
                ..BarrierParams::default()
            }),
            held,
            free,
            threads,
            speed,
            press,
            solved: 0,
            arrival: None,
            above: f64::NEG_INFINITY,
            stretch: [0.0; 2],
            bulge: 0.0,
            state,
            model,
        })
    }

    /// Solve up to `time` seconds after the launch.
    fn advance(&mut self, time: f64) -> Result<()> {
        while self.solved as f64 * STEP < time - TIME_SLACK {
            self.solve()?;
        }
        Ok(())
    }

    fn solve(&mut self) -> Result<()> {
        let nodes = nodes(&self.free);
        if self.press > 0.0 {
            let share = ((self.solved + 1) as f64 * STEP / PRESS_RAMP).min(1.0);
            let force = Vec3::Y * self.press * share / nodes.len() as f64;
            self.state.particle_f.host_mut()?[nodes.clone()].fill(force);
        }
        self.before = self.state.particle_q.host()?.to_vec();
        let mean = |v: &[Vec3]| v.iter().map(|v| v.y).sum::<f64>() / v.len() as f64;
        let coming = mean(&self.state.particle_qd.host()?[nodes.clone()]);
        Solver::step(
            &mut self.solver,
            &self.model,
            &self.state,
            &self.control,
            &self.contacts,
            STEP,
            &mut self.next,
        )?;
        std::mem::swap(&mut self.state, &mut self.next);
        self.solved += 1;
        let q = self.state.particle_q.host()?;
        let middles = self
            .threads
            .iter()
            .filter(|([a, _], _)| nodes.contains(a))
            .map(|&([a, b], _)| q[a].midpoint(q[b]));
        let over = q[nodes.clone()]
            .iter()
            .copied()
            .chain(middles)
            .filter_map(|p| Some(p.y - height(&self.held, q, p)?))
            .fold(f64::NEG_INFINITY, f64::max);
        self.above = self.above.max(over);
        if self.arrival.is_none() && over > -2.0 * REACH {
            self.arrival = Some(coming);
        }
        for &([a, b], rest) in &self.threads {
            let most = &mut self.stretch[usize::from(nodes.contains(&a))];
            *most = most.max(q[a].distance(q[b]) / rest - 1.0);
        }
        self.bulge = self.bulge.max(rise(&self.held, q));
        Ok(())
    }

    /// Nodes `time` seconds after the launch, moving evenly from one solved step to the next.
    fn shown(&self, time: f64) -> Vec<Vec3> {
        let Ok(after) = self.state.particle_q.host() else {
            return Vec::new();
        };
        let share = (1.0 - (self.solved as f64 - time / STEP)).clamp(0.0, 1.0);
        self.before
            .iter()
            .zip(after)
            .map(|(a, b)| a.lerp(*b, share))
            .collect()
    }
}

fn nodes(grid: &ClothGrid) -> std::ops::Range<usize> {
    grid.first as usize..(grid.first + grid.nx * grid.ny) as usize
}

/// Rise (m) of the middle of a held sheet above its frame.
fn rise(held: &ClothGrid, q: &[Vec3]) -> f64 {
    q[held.particle(held.nx / 2, held.ny / 2) as usize].y - q[held.first as usize].y
}

/// Height of the cloth `grid` straight above or below `p`, none outside its outline.
fn height(grid: &ClothGrid, q: &[Vec3], p: Vec3) -> Option<f64> {
    let node = |i, j| q[grid.particle(i, j) as usize];
    let near = |at: f64, first: f64, last: f64, n: u32| {
        let cell = ((at - first) / (last - first) * f64::from(n - 1)).floor() as i64;
        let most = i64::from(n) - 2;
        (cell - 2).clamp(0, most) as u32..=(cell + 2).clamp(0, most) as u32
    };
    let (a, b) = (node(0, 0), node(grid.nx - 1, grid.ny - 1));
    for j in near(p.z, a.z, b.z, grid.ny) {
        for i in near(p.x, a.x, b.x, grid.nx) {
            let [c00, c10, c01, c11] =
                [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(di, dj)| node(i + di, j + dj));
            for [a, b, c] in [[c00, c10, c11], [c00, c11, c01]] {
                let cross = |u: Vec3, v: Vec3| u.x * v.z - u.z * v.x;
                let area = cross(b - a, c - a);
                let (s, t) = (cross(p - a, c - a) / area, cross(b - a, p - a) / area);
                if s >= -1.0e-9 && t >= -1.0e-9 && s + t <= 1.0 + 1.0e-9 {
                    return Some(a.y + (b.y - a.y) * s + (c.y - a.y) * t);
                }
            }
        }
    }
    None
}

struct ClothSnap {
    /// The drawn pairs, then the pressed patch and the strip.
    pairs: Vec<Pair>,
    refused: bool,
    /// Moment drawn (s); the launch is at [`LAUNCH`].
    clock: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let sheet = (square(SHEET, SHEET_Y), SHEET_NODES, SHEET_NODES);
    let patch = |y| (square(PATCH, y), PATCH_NODES, PATCH_NODES);
    let mut pairs = Vec::new();
    for (speed, _) in SHOTS {
        let layout = Layout {
            held: sheet,
            free: patch(START_Y),
            fixed: false,
        };
        pairs.push(Pair::new(&layout, speed, 0.0)?);
    }
    let pressed = Layout {
        held: sheet,
        free: patch(SHEET_Y - PRESS_GAP),
        fixed: true,
    };
    pairs.push(Pair::new(&pressed, 0.0, PRESS)?);
    let (long, wide) = (1.2, 0.01);
    let strip = |u: Vec3, v: Vec3, y: f64| ([Vec3::Y * y - (u + v) / 2.0, u, v], 2, 2);
    let crossed = Layout {
        held: strip(Vec3::X * long, Vec3::Z * wide, SHEET_Y),
        free: strip(Vec3::X * wide, Vec3::Z * long, START_Y),
        fixed: true,
    };
    pairs.push(Pair::new(&crossed, SHOTS[2].0, 0.0)?);
    let upright = [
        Vec3::new(-PATCH / 2.0, SHEET_Y - PATCH / 2.0, 0.005),
        Vec3::X * PATCH,
        Vec3::Y * PATCH,
    ];
    let threaded = Layout {
        held: sheet,
        free: (upright, PATCH_NODES, PATCH_NODES),
        fixed: true,
    };
    let refused = Pair::new(&threaded, 0.0, 0.0).map_or(true, |mut pair| pair.solve().is_err());
    Ok(Box::new(ClothSnap {
        pairs,
        refused,
        clock: 0.0,
    }))
}

impl Scene for ClothSnap {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.clock += dt;
        let time = self.clock - LAUNCH;
        std::thread::scope(|scope| {
            let runs: Vec<_> = self
                .pairs
                .iter_mut()
                .map(|pair| {
                    let end = if pair.press > 0.0 { PRESS_END } else { time };
                    scope.spawn(move || pair.advance(time.min(end)).map_err(|e| e.to_string()))
                })
                .collect();
            runs.into_iter().try_for_each(|run| {
                run.join()
                    .unwrap_or_else(|_| Err("a pair's thread stopped".into()))
            })
        })?;
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        if self.clock < NEAR_END {
            SLOW_NEAR
        } else {
            SLOW_FAR
        }
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (pair, (speed, x)) in self.pairs.iter().zip(SHOTS) {
            let foot = Vec3::X * x;
            let q: Vec<Vec3> = pair
                .shown(self.clock - LAUNCH)
                .iter()
                .map(|p| *p + foot)
                .collect();
            for (grid, tone, hem) in [
                (&pair.held, palette::TEAL, 0.03),
                (&pair.free, palette::CORAL, 0.05),
            ] {
                let look = Fabric {
                    refine: 3,
                    thickness: 0.002,
                    colour: &|u, v, _| {
                        let rim = u.min(v).min(1.0 - u).min(1.0 - v) < hem;
                        if rim { palette::IVORY } else { tone }
                    },
                };
                canvas.cloth_grid(grid, &q, &look);
            }
            stand(foot, canvas);
            let pad = Vec3::new(0.19, 0.001, 0.19);
            let at = Transform::from_translation(foot + Vec3::Y * pad.y);
            canvas.cuboid(at, pad, palette::VIOLET);
            canvas.text(format!(
                "{speed:2.0} m/s   sheet pushed up {:3.0} mm at most",
                1e3 * pair.bulge
            ));
        }
        canvas.text(format!("slow motion, {:.0} times", self.slowdown()));
    }

    fn sample(&self) -> Result<Sample> {
        let mut finite = true;
        for pair in &self.pairs {
            finite &= pair.state.particle_q.host()?.iter().all(|p| p.is_finite());
        }
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut checks = Vec::new();
        for (pair, name) in self.pairs.iter().zip(NAMES) {
            checks.push(Check::at_most(
                format!("{name}: highest point over its sheet"),
                pair.above * 1e3,
                0.0,
                "mm",
            ));
            for (cloth, stretch) in ["its sheet", "the free cloth"].iter().zip(pair.stretch) {
                checks.push(Check::at_most(
                    format!("{name}: largest stretch of {cloth}"),
                    stretch * 100.0,
                    STRETCH_LIMIT,
                    "%",
                ));
            }
            if pair.speed > 0.0 {
                checks.push(Check::at_least(
                    format!("{name}: speed on arrival, share of the launch"),
                    pair.arrival.unwrap_or(0.0) / pair.speed * 100.0,
                    99.0,
                    "%",
                ));
            }
        }
        for (pair, name) in self.pairs.iter().zip(NAMES).take(SHOTS.len()) {
            checks.push(Check::at_least(
                format!("{name}: bulge of its sheet"),
                pair.bulge * 1e3,
                20.0,
                "mm",
            ));
        }
        checks.push(Check::at_least(
            "threaded start refused",
            f64::from(self.refused),
            1.0,
            "",
        ));
        checks
    }
}

/// Square frame of round tubes on four legs around `foot`.
fn stand(foot: Vec3, canvas: &mut Canvas) {
    let half = SHEET / 2.0 + 0.012;
    let corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
        .map(|(x, z)| foot + Vec3::new(x, SHEET_Y, z));
    for i in 0..4 {
        canvas.capsule(corners[i], corners[(i + 1) % 4], 0.012, palette::AMBER);
        canvas.cylinder(corners[i].with_y(0.0), corners[i], 0.012, palette::AMBER);
    }
}
