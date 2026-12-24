#![cfg(feature = "gpu")]
//! GPU island Newton against the CPU convex constraint solver on the same problems.

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_geometry::CollisionPipeline;
use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::{BodyParams, ContactMaterial, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::Solver;
use molla_solvers::convex_constraints::{ConvexConstraintSolver, ConvexSolverConfig};
use molla_solvers::convex_island_gpu::{
    ConvexIslandConfig, ConvexIslandSolver, DenseIsland, IslandStatus,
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
    fn new(model: Model) -> Self {
        Self {
            state: model.state().unwrap(),
            next: model.state().unwrap(),
            control: model.control(),
            contacts: Contacts::with_capacity(256),
            pipeline: CollisionPipeline::new(),
            solver: ConvexConstraintSolver::new(ConvexSolverConfig {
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

fn add_box(b: &mut ModelBuilder, center: Vec3, friction: Real) -> BodyId {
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
    b.set_shape_contact_material(shape, ContactMaterial::default())
        .unwrap();
    body
}

fn incline() -> Sim {
    let theta: Real = 0.3;
    let mut b = builder(Vec3::new(theta.sin(), 0.0, -theta.cos()) * G);
    ground(&mut b, 0.8);
    add_box(&mut b, Vec3::new(0.0, 0.0, 0.1), 0.8);
    Sim::new(b.build().unwrap())
}

fn stack(count: usize) -> Sim {
    let mut b = builder(Vec3::new(0.0, 0.0, -G));
    ground(&mut b, 0.8);
    for i in 0..count {
        add_box(&mut b, Vec3::new(0.0, 0.0, 0.1 + 0.2 * i as Real), 0.8);
    }
    Sim::new(b.build().unwrap())
}

fn linked_pair() -> Sim {
    let mut b = builder(Vec3::new(0.0, 0.0, -G));
    let a = add_box(&mut b, Vec3::new(0.0, 0.0, 1.0), 0.0);
    let c = add_box(&mut b, Vec3::new(0.3, 0.0, 1.0), 0.0);
    b.add_equality_connect(a, c, Vec3::new(0.15, 0.0, 0.0), Vec3::new(-0.15, 0.0, 0.0));
    let mut sim = Sim::new(b.build().unwrap());
    sim.state.body_qd.host_mut().unwrap()[c.index()] =
        SpatialVector::new(Vec3::new(0.0, 1.0, 0.5), Vec3::new(2.0, 0.0, 1.0));
    sim
}

#[test]
#[ignore = "requires GPU"]
fn gpu_island_newton_matches_cpu_solver() {
    let mut scenes = vec![
        ("incline", incline(), 250),
        ("stack", stack(10), 250),
        ("linked", linked_pair(), 20),
    ];
    let mut islands = Vec::new();
    for (_, sim, steps) in &mut scenes {
        for _ in 0..*steps {
            sim.step(0.002);
        }
        islands.push(DenseIsland::from_solver(&sim.solver).unwrap());
    }
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let solver = ConvexIslandSolver::new(device);
    let solutions = solver
        .solve(device, queue, &islands, &ConvexIslandConfig::default())
        .unwrap();
    for ((label, sim, _), (gpu, island)) in scenes.iter().zip(solutions.iter().zip(&islands)) {
        let cpu = &sim.solver.solution().qacc;
        let size = cpu.iter().fold(1.0, |m: Real, v| m.max(v.abs()));
        let gap = cpu
            .iter()
            .zip(&gpu.qacc)
            .map(|(c, g)| (c - Real::from(*g)).abs())
            .fold(0.0, Real::max);
        eprintln!(
            "{label}: nv {} nefc {} iterations {} status {:?} gradient {:e} qacc gap {gap:e} (scale {size:e})",
            island.nv(),
            island.nefc(),
            gpu.iterations,
            gpu.status,
            gpu.gradient
        );
        assert_eq!(gpu.status, IslandStatus::Converged, "{label}");
        assert!(
            gap < 1.0e-4 * size,
            "{label}: GPU qacc differs from CPU by {gap:e}"
        );
    }
}
