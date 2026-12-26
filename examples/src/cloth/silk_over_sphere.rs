use crate::harness::prelude::*;
use crate::harness::soft::{Fabric, crossings, edges, sheet_triangles};
use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::vbd_air::Air;
use molla_solvers::{Solver, VbdSolver};

fn tune(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

pub const SPEC: Spec = Spec {
    name: "silk_over_sphere",
    about: "Two sheets slide off two balls. Left: equally stiff in every direction. Right: silk as measured.",
    look_for: "both sheets weigh and bend the same and are let go the same way; the right one, which shears as easily as real silk, hangs closer to its ball and in finer folds, so its shadow is smaller.",
    view: View::Orbit {
        start: camera([0.0, 0.8, 0.2], 4.4, 0.12, 0.2),
        rate: 0.015,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

/// The JIS standard silk fabric. K. Nakajima and M. Miura, "Mechanical Behavior of Silk Fabric
/// with Different Fiber Diameters Using a Non-contact Laser Sensor", JARQ 47(2), 2013, table 6,
/// fabric E: W 5.825 mg/cm^2, T 0.164 mm, B 0.0419 gf cm^2/cm, G 0.11 gf/(cm deg), EM 3.17 %.
const AREAL: f64 = 0.05825;
const THICKNESS: f64 = 1.64e-4;
const BENDING: f64 = 4.11e-6;
const SHEAR: f64 = 6.18;
const SIDE: f64 = 1.8;
const NODES: u32 = 129;
/// Membrane stiffness and Poisson ratio of the sheet that is stiff in every direction (N/m).
const EVEN: (f64, f64) = (1500.0, 0.3);
/// Largest thread stretch.
const LIMIT: f64 = 0.03;
/// Thread stretch at which the solver's cap pulls.
const CAP: f64 = 0.025;
const RADIUS: f64 = 0.004;
const MARGIN: f64 = 0.006;
const BALLS: [Vec3; 2] = [Vec3::new(-1.15, 1.25, 0.0), Vec3::new(1.15, 1.25, 0.0)];
const BALL_RADIUS: f64 = 0.4;
const POST_RADIUS: f64 = 0.05;
const OFFSET: Vec3 = Vec3::new(0.06, 0.08, 0.3);
const DT: f64 = 1.0 / 60.0;

struct Silk {
    engine: Engine,
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: VbdSolver,
    points: Vec<Vec3>,
    sheets: Vec<Sheet>,
    time: f64,
    crossing_frames: usize,
}

struct Sheet {
    grid: ClothGrid,
    ball: Vec3,
    triangles: Vec<[usize; 3]>,
    edges: Vec<([usize; 2], f64)>,
    worst_strain: f64,
    deepest_ball: f64,
    shadow: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let engine = Engine::new_gpu()?;
    let nodes = tune("NODES", f64::from(NODES)) as u32;
    let mut b = ModelBuilder::new();
    let cap = tune("CAP", CAP);
    let sheet = |stiffness: f64, poisson: f64| -> Result<ClothMaterial> {
        let youngs = stiffness / THICKNESS;
        Ok(
            ClothMaterial::neo_hookean(youngs, poisson, THICKNESS, AREAL)?
                .with_bending(BENDING)
                .with_max_stretch(cap),
        )
    };
    let even = sheet(tune("ET", EVEN.0), EVEN.1)?;
    let silk = sheet(2.0 * SHEAR, 0.0)?;
    let mut grids = Vec::new();
    for (ball, material) in BALLS.into_iter().zip([even, silk]) {
        let grid = b.add_cloth_sheet(
            ball + OFFSET + Vec3::new(-SIDE / 2.0, BALL_RADIUS, -SIDE / 2.0),
            Vec3::X * SIDE,
            Vec3::Z * SIDE,
            nodes,
            nodes,
            material,
            tune("RADIUS", RADIUS),
            WorldId(0),
        )?;
        b.set_cloth_mesh_self_collision(grid.mesh.index(), tune("SELF", 1.0) > 0.0);
        grids.push(grid);
        let shape =
            b.add_shape_sphere(BodyId::NONE, BALL_RADIUS, Transform::from_translation(ball))?;
        b.set_shape_material(shape, tune("MU", 0.08), 0.0)?;
        let post = 0.5 * (ball.y - BALL_RADIUS);
        let foot = Vec3::new(ball.x, post, ball.z);
        b.add_shape_cylinder(
            BodyId::NONE,
            post,
            POST_RADIUS,
            Transform::from_translation(foot),
        )?;
    }
    let ground = b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)?;
    b.set_shape_material(ground, 0.4, 0.0)?;
    let mut model = b.build()?;
    if tune("BIAS", 0.0) == 0.0 {
        free_bias(&mut model, &grids[1])?;
    }
    let mut state = model.state()?;
    let mut sheets = Vec::new();
    for (grid, ball) in grids.into_iter().zip(BALLS) {
        let triangles = sheet_triangles(&grid);
        let rest = model.initial_particle_q.host()?;
        let edges = edges(&triangles)
            .into_iter()
            .map(|[a, b]| ([a, b], rest[a].distance(rest[b])))
            .collect();
        let first = grid.first as usize;
        for p in &mut state.particle_q.host_mut()?[first..first + (nodes * nodes) as usize] {
            let (x, z) = (p.x - ball.x, p.z);
            p.y += 0.01 * (5.0 * z + 2.0 * x).sin() + 0.006 * (9.0 * x - 3.0 * z).cos();
        }
        sheets.push(Sheet {
            grid,
            ball,
            triangles,
            edges,
            worst_strain: 0.0,
            deepest_ball: f64::INFINITY,
            shadow: 1.0,
        });
    }
    let points = state.particle_q.host()?.to_vec();
    let device = engine.device().ok_or("no GPU device")?.clone();
    let queue = engine.queue().ok_or("no GPU queue")?.clone();
    let mut next = model.state()?;
    let mut control = model.control();
    model.upload_to_device(&device, &queue)?;
    state.upload_to_device(&device, &queue)?;
    next.upload_to_device(&device, &queue)?;
    control.upload_to_device(&device, &queue)?;
    let solver = VbdSolver::new_gpu(&engine, &model)?
        .with_iterations(tune("ITER", 20.0) as usize)
        .with_substeps(tune("SUB", 4.0) as usize)
        .with_stretch_limit_sweeps(tune("SWEEP", 0.0) as usize)
        .with_air(Air::new(Vec3::ZERO))
        .with_contact_stiffness(tune("KC", 1.0e3))
        .with_vt_contact_margin(tune("MARGIN", MARGIN));
    Ok(Box::new(Silk {
        engine,
        model,
        state,
        next,
        control,
        contacts: Contacts::with_capacity(1),
        solver,
        points,
        sheets,
        time: 0.0,
        crossing_frames: 0,
    }))
}

/// Whether an edge runs along a warp or a weft thread.
fn along_thread(grid: &ClothGrid, [a, b]: [usize; 2]) -> bool {
    let step = a.abs_diff(b);
    step == 1 || step == grid.nx as usize
}

/// Lift the stretch cap of the edges across the threads of `grid`, so that it shears freely.
fn free_bias(model: &mut Model, grid: &ClothGrid) -> Result<()> {
    let nodes = grid.first as usize..(grid.first + grid.nx * grid.ny) as usize;
    let ends = model.stretch_limit_indices.host()?.to_vec();
    let caps = model.stretch_limit_max.host_mut()?;
    for (cap, e) in caps.iter_mut().zip(ends.chunks_exact(2)) {
        let e = [e[0] as usize, e[1] as usize];
        if nodes.contains(&e[0]) && !along_thread(grid, e) {
            *cap = 1.0e3;
        }
    }
    Ok(())
}

impl Sheet {
    /// Largest stretch along the threads, with its place in the sheet from 0 to 1 each way, and
    /// largest stretch across them.
    fn strains(&self, q: &[Vec3]) -> (f64, [f64; 2], f64) {
        let (mut thread, mut node, mut bias) = (0.0, 0, 0.0);
        for &([a, b], rest) in &self.edges {
            let strain = q[a].distance(q[b]) / rest - 1.0;
            if !along_thread(&self.grid, [a, b]) {
                bias = f64::max(bias, strain);
            } else if strain > thread {
                (thread, node) = (strain, a - self.grid.first as usize);
            }
        }
        let n = self.grid.nx as usize;
        let place = [node % n, node / n].map(|i| i as f64 / (n - 1) as f64);
        (thread, place, bias)
    }

    /// Smallest distance from the ball's surface to any triangle centre or node.
    fn ball_gap(&self, q: &[Vec3]) -> f64 {
        self.triangles
            .iter()
            .flat_map(|t| {
                let [a, b, c] = t.map(|i| q[i]);
                [a, b, c, (a + b + c) / 3.0]
            })
            .map(|p| (p - self.ball).length() - BALL_RADIUS)
            .fold(f64::INFINITY, f64::min)
    }

    /// Area the sheet covers seen from above, as a share of its own area.
    fn shadow(&self, q: &[Vec3]) -> f64 {
        const N: usize = 400;
        let cell = 2.0 * SIDE / N as f64;
        let mut covered = vec![false; N * N];
        let side = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
            (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        };
        for t in &self.triangles {
            let p = t.map(|i| {
                let d = q[i] - self.ball;
                [(d.x + SIDE) / cell, (d.z + SIDE) / cell]
            });
            let span = |k: usize| {
                let low = p.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min);
                let high = p.iter().map(|p| p[k]).fold(0.0, f64::max);
                low.max(0.0) as usize..(high as usize + 1).min(N)
            };
            for i in span(0) {
                for j in span(1) {
                    let c = [i as f64 + 0.5, j as f64 + 0.5];
                    let s = [
                        side(p[0], p[1], c),
                        side(p[1], p[2], c),
                        side(p[2], p[0], c),
                    ];
                    covered[i * N + j] |=
                        s.iter().all(|&s| s >= 0.0) || s.iter().all(|&s| s <= 0.0);
                }
            }
        }
        covered.iter().filter(|&&c| c).count() as f64 * cell * cell / (SIDE * SIDE)
    }
}

impl Scene for Silk {
    fn step(&mut self, dt: f64) -> Result<()> {
        let start = std::time::Instant::now();
        for _ in 0..(dt / DT).round() as usize {
            Solver::step(
                &mut self.solver,
                &self.model,
                &self.state,
                &self.control,
                &self.contacts,
                DT,
                &mut self.next,
            )?;
            std::mem::swap(&mut self.state, &mut self.next);
            self.time += DT;
        }
        let device = self.engine.device().ok_or("no GPU device")?.clone();
        let queue = self.engine.queue().ok_or("no GPU queue")?.clone();
        self.state.particle_q.download(&device, &queue)?;
        self.points = self.state.particle_q.host()?.to_vec();
        let solved = start.elapsed().as_secs_f64();
        let trace = std::env::var_os("TRACE").is_some();
        for sheet in &mut self.sheets {
            let (thread, place, bias) = sheet.strains(&self.points);
            let gap = sheet.ball_gap(&self.points);
            sheet.worst_strain = sheet.worst_strain.max(thread);
            sheet.deepest_ball = sheet.deepest_ball.min(gap);
            sheet.shadow = sheet.shadow(&self.points);
            if trace {
                eprintln!(
                    "t {:5.2} thread {thread:7.4} at {place:.2?} bias {bias:7.4} gap {gap:8.5} shadow {:.3}",
                    self.time, sheet.shadow
                );
            }
        }
        let crossed = crossings(&self.model, &self.points);
        self.crossing_frames += usize::from(crossed > 0);
        if trace {
            eprintln!(
                "t {:5.2} crossed {crossed} pairs {} residual {:.1} solve {solved:.2} s all {:.2} s",
                self.time,
                self.solver.last_soft_contact_count(),
                self.solver.read_stats()?.max_residual,
                start.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let coats = [
            (
                Color32::from_rgb(58, 92, 150),
                Color32::from_rgb(150, 178, 214),
            ),
            (
                Color32::from_rgb(188, 36, 62),
                Color32::from_rgb(236, 150, 128),
            ),
        ];
        for (sheet, (front, back)) in self.sheets.iter().zip(coats) {
            let ball = sheet.ball;
            let foot = Vec3::new(ball.x, 0.0, ball.z);
            canvas.ball(ball, BALL_RADIUS, palette::TEAL);
            canvas.cylinder(
                foot,
                ball - Vec3::Y * (BALL_RADIUS - 0.02),
                POST_RADIUS,
                palette::STEEL,
            );
            canvas.cylinder(foot, foot + Vec3::Y * 0.03, 0.22, palette::STEEL);
            let look = Fabric {
                refine: 2,
                thickness: 0.003,
                colour: &|u, v, outer| {
                    let hem = u.min(v).min(1.0 - u).min(1.0 - v) < 0.02;
                    match (outer, hem) {
                        (_, true) => palette::SAND,
                        (true, _) => front,
                        (false, _) => back,
                    }
                },
            };
            canvas.cloth_grid(&sheet.grid, &self.points, &look);
        }
        let row = |name: &str, f: &dyn Fn(&Sheet) -> f64, unit: &str| {
            let [a, b] = [0, 1].map(|k| f(&self.sheets[k]));
            format!("{name:<16} {a:5.1} {unit} {b:5.1} {unit}")
        };
        canvas.text("                 stiff    silk");
        canvas.text(row("shadow", &|s| 1e2 * s.shadow, "%"));
        canvas.text(row(
            "thread stretch",
            &|s| 1e2 * s.strains(&self.points).0,
            "%",
        ));
        canvas.text(row("largest so far", &|s| 1e2 * s.worst_strain, "%"));
    }

    fn sample(&self) -> Result<Sample> {
        let lowest = self
            .points
            .iter()
            .map(|p| p.y)
            .fold(f64::INFINITY, f64::min);
        Ok(Sample {
            finite: self.points.iter().all(|p| p.is_finite()),
            energy: None,
            clearance: Some(lowest),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let gap = self
            .sheets
            .iter()
            .map(|s| s.deepest_ball)
            .fold(f64::INFINITY, f64::min);
        vec![
            Check::at_most(
                "largest thread stretch of the silk",
                1e2 * self.sheets[1].worst_strain,
                1e2 * LIMIT,
                "%",
            ),
            Check::at_most(
                "largest thread stretch of the stiff sheet",
                1e2 * self.sheets[0].worst_strain,
                1e2 * LIMIT,
                "%",
            ),
            Check::at_least("smallest gap to a ball", 1e3 * gap, 0.0, "mm"),
            Check::at_most(
                "frames in which a sheet crosses itself or the other",
                self.crossing_frames as f64,
                0.0,
                "",
            ),
        ]
    }
}
