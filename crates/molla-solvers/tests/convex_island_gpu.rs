#![cfg(feature = "gpu")]
//! GPU island solve against the CPU convex constraint solver on the same problems.

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_geometry::CollisionPipeline;
use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::{BodyParams, ContactMaterial, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::Solver;
use molla_solvers::convex_constraints::{ConvexConstraintSolver, ConvexSolverConfig, FrictionCone};
use molla_solvers::convex_island_gpu::{
    ConvexIsland, ConvexIslandConfig, ConvexIslandSolver, ConvexWorldsConfig, GpuConvexBody,
    GpuConvexContact, IslandMethod, IslandStatus, ResidentConvexWorlds,
};

const G: Real = 9.81;

struct Sim {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    pipeline: CollisionPipeline,
    solver: ConvexConstraintSolver,
}

impl Sim {
    fn new(model: Model, cone: FrictionCone) -> Self {
        Self {
            state: model.state().unwrap(),
            next: model.state().unwrap(),
            control: model.control(),
            contacts: Contacts::with_capacity(1024),
            pipeline: CollisionPipeline::new(),
            solver: ConvexConstraintSolver::new(ConvexSolverConfig {
                cone,
                tolerance: 1.0e-12,
                ..ConvexSolverConfig::default()
            }),
            model,
        }
    }

    fn step(&mut self, dt: Real) {
        self.contacts.clear();
        self.pipeline
            .collide(&self.model, &self.state, &mut self.contacts)
            .unwrap();
        self.solver
            .step(
                &self.model,
                &self.state,
                &self.control,
                &self.contacts,
                dt,
                &mut self.next,
            )
            .unwrap();
        std::mem::swap(&mut self.state, &mut self.next);
    }
}

fn builder(gravity: Vec3) -> ModelBuilder {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), gravity);
    b.set_angular_damping(0.0);
    b
}

fn ground(b: &mut ModelBuilder, friction: Real) {
    let shape = b
        .add_shape_plane(BodyId::NONE, Vec3::Z, Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(shape, friction, 0.0).unwrap();
}

fn add_box(
    b: &mut ModelBuilder,
    center: Vec3,
    friction: Real,
    material: ContactMaterial,
) -> BodyId {
    let body = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(0.02 / 3.0)))
            .with_pose(Transform::from_translation(center)),
    );
    let shape = b
        .add_shape_box(body, Vec3::splat(0.1), Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(shape, friction, 0.0).unwrap();
    b.set_shape_contact_material(shape, material).unwrap();
    body
}

fn incline(cone: FrictionCone, material: ContactMaterial, theta: Real, mu: Real) -> Sim {
    let mut b = builder(Vec3::new(theta.sin(), 0.0, -theta.cos()) * G);
    ground(&mut b, mu);
    add_box(&mut b, Vec3::new(0.0, 0.0, 0.1), mu, material);
    Sim::new(b.build().unwrap(), cone)
}

fn spinning(cone: FrictionCone, material: ContactMaterial) -> Sim {
    let mut sim = incline(cone, material, 0.0, 0.8);
    sim.state.body_qd.host_mut().unwrap()[0].angular = Vec3::new(0.05, 0.0, 0.5);
    sim
}

/// A capsule lying along world y, pushed along its axis: a two-point patch.
fn lying_capsule(cone: FrictionCone, push: Real, mu: Real) -> Sim {
    let (half, radius): (Real, Real) = (0.2, 0.05);
    let across = (3.0 * radius * radius + 4.0 * half * half) / 12.0;
    let mut b = builder(Vec3::new(0.0, push * G, -G));
    ground(&mut b, mu);
    let body = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(Vec3::new(
                across,
                0.5 * radius * radius,
                across,
            )))
            .with_pose(Transform::from_translation(Vec3::new(
                0.0,
                0.0,
                radius - 1.0e-3,
            ))),
    );
    let shape = b
        .add_shape_capsule(body, half, radius, Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(shape, mu, 0.0).unwrap();
    Sim::new(b.build().unwrap(), cone)
}

/// `sim` after it kept a patch of `points` contacts in its last step.
fn patch(sim: Sim, points: u32) -> Sim {
    assert_eq!(sim.contacts.count, points, "contact patch size");
    sim
}

fn stacks(cone: FrictionCone, count: usize, columns: usize) -> Sim {
    let mut b = builder(Vec3::new(0.0, 0.0, -G));
    ground(&mut b, 0.8);
    for c in 0..columns {
        for i in 0..count {
            let at = Vec3::new(0.5 * c as Real, 0.0, 0.1 + 0.2 * i as Real);
            add_box(&mut b, at, 0.8, ContactMaterial::default());
        }
    }
    Sim::new(b.build().unwrap(), cone)
}

fn pyramid(cone: FrictionCone) -> Sim {
    let mut b = builder(Vec3::new(0.0, 0.0, -G));
    ground(&mut b, 0.8);
    for row in 0..10 {
        let n = 10 - row;
        for j in 0..n {
            let x = (j as Real - (n - 1) as Real * 0.5) * 0.22;
            let at = Vec3::new(x, 0.0, 0.1 + 0.2 * row as Real);
            add_box(&mut b, at, 0.8, ContactMaterial::default());
        }
    }
    Sim::new(b.build().unwrap(), cone)
}

fn linked_pair(cone: FrictionCone) -> Sim {
    let mut b = builder(Vec3::new(0.0, 0.0, -G));
    let m = ContactMaterial::default();
    let a = add_box(&mut b, Vec3::new(0.0, 0.0, 1.0), 0.0, m);
    let c = add_box(&mut b, Vec3::new(0.3, 0.0, 1.0), 0.0, m);
    b.add_equality_connect(a, c, Vec3::new(0.15, 0.0, 0.0), Vec3::new(-0.15, 0.0, 0.0));
    let mut sim = Sim::new(b.build().unwrap(), cone);
    sim.state.body_qd.host_mut().unwrap()[c.index()] =
        SpatialVector::new(Vec3::new(0.0, 1.0, 0.5), Vec3::new(2.0, 0.0, 1.0));
    sim
}

fn settle(mut sim: Sim, steps: usize, dt: Real) -> Sim {
    for _ in 0..steps {
        sim.step(dt);
    }
    sim
}

struct Gpu {
    engine: Engine,
    solver: ConvexIslandSolver,
}

impl Gpu {
    fn new() -> Self {
        let engine = Engine::new_gpu().unwrap();
        let solver = ConvexIslandSolver::new(engine.device().unwrap());
        Self { engine, solver }
    }

    /// Largest qacc gap to the CPU solution relative to max(1, |qacc|), and
    /// the wall time of the second of two identical solves.
    fn compare(
        &self,
        label: &str,
        sim: &Sim,
        config: &ConvexIslandConfig,
    ) -> (Real, f64, usize, u32) {
        let islands = ConvexIsland::from_solver(&sim.solver).unwrap();
        let (device, queue) = (self.engine.device().unwrap(), self.engine.queue().unwrap());
        self.solver.solve(device, queue, &islands, config).unwrap();
        let clock = std::time::Instant::now();
        let solutions = self.solver.solve(device, queue, &islands, config).unwrap();
        let seconds = clock.elapsed().as_secs_f64();
        let cpu = &sim.solver.solution().qacc;
        let size = cpu.iter().fold(1.0, |m: Real, v| m.max(v.abs()));
        let mut gpu = vec![Real::NAN; cpu.len()];
        for (island, solution) in islands.iter().zip(&solutions) {
            for (&d, &a) in island.dofs.iter().zip(&solution.qacc) {
                gpu[d as usize] = Real::from(a);
            }
        }
        let gap = cpu
            .iter()
            .zip(&gpu)
            .map(|(c, g)| (c - g).abs())
            .fold(0.0, Real::max);
        let s = &solutions[0];
        eprintln!(
            "{label}: islands {} nv {} nefc {} cones {} {:?} iterations {} ls {} fallback {} gradient {:e} rel gap {:e} solve {:.3} ms",
            islands.len(),
            islands[0].nv(),
            islands[0].nefc(),
            islands[0].cones.len(),
            s.method,
            s.iterations,
            s.line_search_evaluations,
            s.fallback_steps,
            s.gradient,
            gap / size,
            seconds * 1e3
        );
        let most = solutions.iter().map(|s| s.iterations).max().unwrap_or(0);
        for solution in &solutions {
            assert_eq!(solution.status, IslandStatus::Converged, "{label}");
        }
        (gap / size, seconds, islands.len(), most)
    }
}

#[test]
#[ignore = "requires GPU"]
fn gpu_island_solve_matches_cpu_solver() {
    let gpu = Gpu::new();
    let newton = ConvexIslandConfig::default();
    let cg = ConvexIslandConfig {
        newton_dof_limit: 0,
        iterations: 1000,
        tolerance: 1.0e-10,
        ..ConvexIslandConfig::default()
    };
    let rolling = ContactMaterial {
        cone_dim: molla_sim::ContactConeDim::Rolling6D,
        torsional_friction: 0.02,
        rolling_friction: 0.01,
        ..ContactMaterial::default()
    };
    for cone in [FrictionCone::Pyramidal, FrictionCone::Elliptic] {
        let scenes = [
            (
                "incline",
                settle(
                    incline(cone, ContactMaterial::default(), 0.3, 0.8),
                    250,
                    0.002,
                ),
            ),
            (
                "incline condim 6",
                settle(incline(cone, rolling, 0.3, 0.8), 250, 0.002),
            ),
            (
                "sliding incline",
                settle(
                    incline(cone, ContactMaterial::default(), 0.4, 0.3),
                    5,
                    0.002,
                ),
            ),
            (
                "spinning condim 6",
                settle(spinning(cone, rolling), 5, 0.002),
            ),
            (
                "sticking capsule",
                patch(settle(lying_capsule(cone, 0.3, 0.8), 50, 0.002), 2),
            ),
            (
                "sliding capsule",
                patch(settle(lying_capsule(cone, 0.5, 0.3), 5, 0.002), 2),
            ),
            (
                "three-box stack",
                patch(settle(stacks(cone, 3, 1), 250, 0.002), 12),
            ),
            ("stack", settle(stacks(cone, 10, 1), 250, 0.002)),
            ("linked", settle(linked_pair(cone), 20, 0.002)),
            ("four stacks", settle(stacks(cone, 4, 4), 250, 0.002)),
        ];
        for (label, sim) in &scenes {
            let label = format!("{label} {cone:?}");
            let (rel, _, count, most) = gpu.compare(&format!("{label} newton"), sim, &newton);
            assert!(rel < 1.0e-4, "{label} newton: relative gap {rel:e}");
            assert!(most <= 6, "{label} newton: {most} iterations");
            assert_eq!(
                count,
                if label.starts_with("four") { 4 } else { 1 },
                "{label}"
            );
            let (rel, ..) = gpu.compare(&format!("{label} cg"), sim, &cg);
            assert!(rel < 1.0e-3, "{label} cg: relative gap {rel:e}");
        }
    }
}

#[test]
#[ignore = "requires GPU"]
fn gpu_island_solve_handles_the_pyramid_as_one_island() {
    let gpu = Gpu::new();
    for cone in [FrictionCone::Pyramidal, FrictionCone::Elliptic] {
        let mut sim = settle(pyramid(cone), 99, 0.005);
        let clock = std::time::Instant::now();
        sim.step(0.005);
        let cpu_ms = clock.elapsed().as_secs_f64() * 1e3;
        let islands = ConvexIsland::from_solver(&sim.solver).unwrap();
        assert_eq!(islands.len(), 1);
        assert_eq!(islands[0].nv(), 330);
        eprintln!(
            "pyramid {cone:?}: CPU step {cpu_ms:.3} ms, CPU iterations {}",
            sim.solver.stats().iterations
        );
        let newton = ConvexIslandConfig::default();
        let (rel, _, _, most) = gpu.compare(&format!("pyramid {cone:?} newton"), &sim, &newton);
        assert!(
            rel < 1.0e-4,
            "pyramid {cone:?} newton: relative gap {rel:e}"
        );
        assert!(most <= 4, "pyramid {cone:?} newton: {most} iterations");
        let (device, queue) = (gpu.engine.device().unwrap(), gpu.engine.queue().unwrap());
        for copies in [1usize, 8, 32] {
            let batch: Vec<ConvexIsland> =
                std::iter::repeat_n(islands[0].clone(), copies).collect();
            gpu.solver.solve(device, queue, &batch, &newton).unwrap();
            let clock = std::time::Instant::now();
            gpu.solver.solve(device, queue, &batch, &newton).unwrap();
            eprintln!(
                "pyramid {cone:?} newton x{copies}: {:.3} ms per dispatch",
                clock.elapsed().as_secs_f64() * 1e3
            );
        }
        let cg = ConvexIslandConfig {
            newton_dof_limit: 0,
            iterations: 2000,
            tolerance: 1.0e-10,
            ..ConvexIslandConfig::default()
        };
        let (rel, ..) = gpu.compare(&format!("pyramid {cone:?} cg"), &sim, &cg);
        assert!(rel < 1.0e-3, "pyramid {cone:?} cg: relative gap {rel:e}");
    }
}

#[test]
#[ignore = "requires GPU"]
fn gpu_island_methods_are_chosen_by_dof_limit() {
    let gpu = Gpu::new();
    let sim = settle(stacks(FrictionCone::Pyramidal, 2, 1), 50, 0.002);
    let islands = ConvexIsland::from_solver(&sim.solver).unwrap();
    assert_eq!(islands[0].nv(), 12);
    let (device, queue) = (gpu.engine.device().unwrap(), gpu.engine.queue().unwrap());
    for (limit, method) in [(12, IslandMethod::Newton), (11, IslandMethod::Cg)] {
        let config = ConvexIslandConfig {
            newton_dof_limit: limit,
            ..ConvexIslandConfig::default()
        };
        let s = gpu.solver.solve(device, queue, &islands, &config).unwrap();
        assert_eq!(s[0].method, method);
    }
}

/// Device-built rows and solve of `sim`'s next step in `copies` identical
/// worlds; returns the largest qacc gap to the CPU relative to max(1, |qacc|).
fn device_gap(gpu: &Gpu, label: &str, sim: &mut Sim, cone: FrictionCone, copies: u32) -> Real {
    let dt = 0.002;
    sim.contacts.clear();
    sim.pipeline
        .collide(&sim.model, &sim.state, &mut sim.contacts)
        .unwrap();
    sim.solver
        .step(
            &sim.model,
            &sim.state,
            &sim.control,
            &sim.contacts,
            dt,
            &mut sim.next,
        )
        .unwrap();
    let nb = sim.model.body_count;
    let bodies: Vec<GpuConvexBody> = (0..nb)
        .map(|b| GpuConvexBody::from_state(&sim.model, &sim.state, b).unwrap())
        .collect();
    let contacts = GpuConvexContact::from_contacts(&sim.model, &sim.contacts, |i| {
        ((i as usize) < nb).then_some(i)
    })
    .unwrap();
    let g = sim.model.gravity.host().unwrap()[0];
    let config = ConvexWorldsConfig {
        worlds: copies,
        bodies_per_world: nb as u32,
        contacts_per_world: contacts.len().max(1) as u32,
        cone,
        gravity: [g.x as f32, g.y as f32, g.z as f32],
        impratio: 1.0,
        solve: ConvexIslandConfig::default(),
    };
    let (device, queue) = (gpu.engine.device().unwrap(), gpu.engine.queue().unwrap());
    let worlds = ResidentConvexWorlds::new(device, config).unwrap();
    let all_bodies: Vec<GpuConvexBody> = (0..copies).flat_map(|_| bodies.clone()).collect();
    let all_contacts: Vec<Vec<GpuConvexContact>> = (0..copies).map(|_| contacts.clone()).collect();
    worlds
        .write(queue, dt as f32, &all_bodies, &all_contacts)
        .unwrap();
    let mut solutions = Vec::new();
    let mut seconds = 0.0;
    for _ in 0..2 {
        let clock = std::time::Instant::now();
        let mut encoder = device.create_command_encoder(&Default::default());
        worlds.encode(&mut encoder);
        queue.submit([encoder.finish()]);
        solutions = worlds.read(device, queue).unwrap();
        seconds = clock.elapsed().as_secs_f64();
    }
    let cpu = &sim.solver.solution().qacc;
    let size = cpu.iter().fold(1.0, |m: Real, v| m.max(v.abs()));
    assert!(sim.solver.rows().nefc() > 0, "{label}: no contact rows");
    let mut worst: Real = 0.0;
    for s in &solutions {
        assert_eq!(s.status, IslandStatus::Converged, "{label}");
        assert_eq!(
            s.force.len(),
            sim.solver.rows().nefc(),
            "{label}: row count"
        );
        let gap = cpu
            .iter()
            .zip(&s.qacc)
            .map(|(c, g)| (c - Real::from(*g)).abs())
            .fold(0.0, Real::max);
        worst = worst.max(gap / size);
    }
    let s = &solutions[0];
    eprintln!(
        "{label} device rows x{copies}: nv {} nefc {} {:?} iterations {} gradient {:e} rel gap {:e} build+solve+read {:.3} ms",
        6 * nb,
        s.force.len(),
        s.method,
        s.iterations,
        s.gradient,
        worst,
        seconds * 1e3
    );
    worst
}

#[test]
#[ignore = "requires GPU"]
fn device_built_rows_match_cpu_solver() {
    let gpu = Gpu::new();
    let rolling = ContactMaterial {
        cone_dim: molla_sim::ContactConeDim::Rolling6D,
        torsional_friction: 0.02,
        rolling_friction: 0.01,
        ..ContactMaterial::default()
    };
    for cone in [FrictionCone::Pyramidal, FrictionCone::Elliptic] {
        let mut scenes = [
            (
                "incline",
                settle(
                    incline(cone, ContactMaterial::default(), 0.3, 0.8),
                    250,
                    0.002,
                ),
                1,
            ),
            (
                "incline condim 6",
                settle(incline(cone, rolling, 0.3, 0.8), 250, 0.002),
                1,
            ),
            (
                "sliding incline",
                settle(
                    incline(cone, ContactMaterial::default(), 0.4, 0.3),
                    5,
                    0.002,
                ),
                1,
            ),
            (
                "spinning condim 6",
                settle(spinning(cone, rolling), 5, 0.002),
                1,
            ),
            (
                "sticking capsule",
                patch(settle(lying_capsule(cone, 0.3, 0.8), 50, 0.002), 2),
                1,
            ),
            (
                "sliding capsule",
                patch(settle(lying_capsule(cone, 0.5, 0.3), 5, 0.002), 2),
                1,
            ),
            (
                "three-box stack",
                patch(settle(stacks(cone, 3, 1), 250, 0.002), 12),
                4,
            ),
            ("stack", settle(stacks(cone, 10, 1), 250, 0.002), 4),
            ("pyramid", settle(pyramid(cone), 100, 0.002), 8),
        ];
        for (label, sim, copies) in &mut scenes {
            let label = format!("{label} {cone:?}");
            let rel = device_gap(&gpu, &label, sim, cone, *copies);
            assert!(rel < 1.0e-4, "{label}: device rows relative gap {rel:e}");
        }
    }
}
