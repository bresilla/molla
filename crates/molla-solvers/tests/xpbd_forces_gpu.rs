//! Device twins of `xpbd_forces`: the same forces through the GPU XPBD
//! kernels, with several substeps in one step.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::WorldId;
use molla_geometry::CollisionPipeline;
use molla_math::{Real, SpatialInertia, SpatialVector, Vec3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder, State};
use molla_solvers::{Solver, XpbdSolver};

const MASS: Real = 2.0;
const FORCE: Vec3 = Vec3::new(4.0, 0.0, 0.0);
const STEP: Real = 0.1;
const SUBSTEPS: usize = 4;
const STEPS: usize = 10;

/// A free 2 kg body, and a free 2 kg particle at y = 1 when `particle`,
/// without gravity or damping.
fn model(particle: bool) -> Model {
    let mut b = ModelBuilder::new();
    b.set_angular_damping(0.0);
    b.set_linear_damping(0.0);
    b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia::sphere(MASS, 0.1)));
    if particle {
        b.add_particle(Vec3::Y, MASS, 0.05, WorldId(0));
    }
    let mut model = b.build().unwrap();
    model.gravity.host_mut().unwrap()[0] = Vec3::ZERO;
    model
}

/// Speed and distance along `FORCE` after `STEPS` steps from rest: the
/// symplectic Euler sums over every substep.
fn expected() -> (Real, Real) {
    let n = (STEPS * SUBSTEPS) as Real;
    let h = STEP / SUBSTEPS as Real;
    let a = FORCE.x / MASS;
    (a * h * n, a * h * h * n * (n + 1.0) / 2.0)
}

/// The final state after `STEPS` steps on the device, `push` setting and
/// uploading the force of each step's input state.
fn run(mut model: Model, push: impl Fn(&mut State, &wgpu::Queue)) -> State {
    let engine = Engine::new_gpu().expect("GPU adapter required (gated by #[ignore])");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();
    let mut a = model.state().unwrap();
    let mut b = model.state().unwrap();
    let mut control = model.control();
    let mut contacts = Contacts::with_capacity(1);
    a.upload_to_device(&device, &queue).unwrap();
    b.upload_to_device(&device, &queue).unwrap();
    control.upload_to_device(&device, &queue).unwrap();
    CollisionPipeline::new()
        .collide(&model, &a, &mut contacts)
        .unwrap();
    contacts.upload_to_device(&device, &queue).unwrap();
    let mut solver = XpbdSolver::new_gpu(&engine, model.body_count.max(1) as u32)
        .unwrap()
        .with_substeps(SUBSTEPS);
    for _ in 0..STEPS {
        push(&mut a, &queue);
        solver
            .step(&model, &a, &control, &contacts, STEP, &mut b)
            .unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    a.download_from_device(&device, &queue).unwrap();
    a.particle_q.download(&device, &queue).unwrap();
    a.particle_qd.download(&device, &queue).unwrap();
    a
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn a_constant_body_force_acts_in_every_substep_on_device() {
    let end = run(model(false), |s, queue| {
        s.body_f.host_mut().unwrap()[0] = SpatialVector::new(FORCE, Vec3::ZERO);
        s.body_f.upload(queue).unwrap();
    });
    let (v, x) = expected();
    let speed = end.body_qd.host().unwrap()[0].linear.x;
    let distance = end.body_q.host().unwrap()[0].position.x;
    assert!((speed - v).abs() <= 1e-5 * v, "speed {speed}, expected {v}");
    assert!(
        (distance - x).abs() <= 1e-5 * x,
        "distance {distance}, expected {x}"
    );
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn a_constant_particle_force_acts_in_every_substep_on_device() {
    let end = run(model(true), |s, queue| {
        s.particle_f.host_mut().unwrap()[0] = FORCE;
        s.particle_f.upload(queue).unwrap();
    });
    let (v, x) = expected();
    let speed = end.particle_qd.host().unwrap()[0].x;
    let distance = end.particle_q.host().unwrap()[0].x;
    assert!((speed - v).abs() <= 1e-5 * v, "speed {speed}, expected {v}");
    assert!(
        (distance - x).abs() <= 1e-5 * x,
        "distance {distance}, expected {x}"
    );
}
