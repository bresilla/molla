//! Applied forces under XPBD with several substeps in one step: every
//! substep feels the force of the step's input state.

use molla_core::WorldId;
use molla_math::{Real, SpatialInertia, SpatialVector, Vec3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder, State};
use molla_solvers::{Solver, XpbdSolver};

const MASS: Real = 2.0;
const FORCE: Vec3 = Vec3::new(4.0, 0.0, 0.0);
const STEP: Real = 0.1;
const SUBSTEPS: usize = 4;
const STEPS: usize = 10;

/// A free 2 kg body, or a free 2 kg particle at y = 1 when `particle`,
/// without gravity or damping.
fn model(particle: bool) -> Model {
    let mut b = ModelBuilder::new();
    b.set_angular_damping(0.0);
    b.set_linear_damping(0.0);
    if particle {
        b.add_particle(Vec3::Y, MASS, 0.05, WorldId(0));
    } else {
        b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia::sphere(MASS, 0.1)));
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

/// The final state after `STEPS` steps, `push` setting the force on each
/// step's input state.
fn run(model: &Model, push: impl Fn(&mut State)) -> State {
    let mut a = model.state().unwrap();
    let mut b = model.state().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(1);
    let mut solver = XpbdSolver::new_cpu().with_substeps(SUBSTEPS);
    for _ in 0..STEPS {
        push(&mut a);
        solver
            .step(model, &a, &control, &contacts, STEP, &mut b)
            .unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    a
}

#[test]
fn a_constant_body_force_acts_in_every_substep() {
    let end = run(&model(false), |s| {
        s.body_f.host_mut().unwrap()[0] = SpatialVector::new(FORCE, Vec3::ZERO);
    });
    let (v, x) = expected();
    let speed = end.body_qd.host().unwrap()[0].linear.x;
    let distance = end.body_q.host().unwrap()[0].position.x;
    assert!((speed - v).abs() <= 1e-9 * v, "speed {speed}, expected {v}");
    assert!(
        (distance - x).abs() <= 1e-9 * x,
        "distance {distance}, expected {x}"
    );
}

#[test]
fn a_constant_particle_force_acts_in_every_substep() {
    let end = run(&model(true), |s| {
        s.particle_f.host_mut().unwrap()[0] = FORCE;
    });
    let (v, x) = expected();
    let speed = end.particle_qd.host().unwrap()[0].x;
    let distance = end.particle_q.host().unwrap()[0].x;
    assert!((speed - v).abs() <= 1e-9 * v, "speed {speed}, expected {v}");
    assert!(
        (distance - x).abs() <= 1e-9 * x,
        "distance {distance}, expected {x}"
    );
}
