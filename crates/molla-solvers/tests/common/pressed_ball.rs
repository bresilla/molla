//! A ball pressed to the floor with three times its weight, on either
//! backend: every friction limit follows the push at the contact.

use molla_compute::Engine;
use molla_core::BodyId;
use molla_geometry::CollisionPipeline;
use molla_math::{GRAVITY, Mat3, Real, SpatialInertia, SpatialVector, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, ModelBuilder};
use molla_solvers::{Solver, XpbdSolver};

const RADIUS: Real = 0.1;
const DT: Real = 1.0 / 240.0;
/// Push of the floor on the 1 kg ball: its weight and the press.
const PUSH: Real = 4.0 * GRAVITY;

struct Ball {
    inertia: Real,
    /// Sliding, rolling and torsional friction.
    friction: [Real; 3],
    start: SpatialVector,
}

/// Velocity of the ball 0.1 s and 0.3 s after its start.
fn run(engine: Option<&Engine>, ball: &Ball) -> [SpatialVector; 2] {
    let mut b = ModelBuilder::new();
    b.set_angular_damping(0.0);
    b.set_linear_damping(0.0);
    b.set_default_friction(ball.friction[0]).unwrap();
    b.set_default_restitution(0.0).unwrap();
    let floor = b
        .add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia {
                mass: 1.0,
                com: Vec3::ZERO,
                inertia: Mat3::IDENTITY * ball.inertia,
            })
            .with_position(Vec3::Y * RADIUS),
    );
    let sphere = b
        .add_shape_sphere(body, RADIUS, Transform::IDENTITY)
        .unwrap();
    for shape in [floor, sphere] {
        b.set_shape_friction_modes(shape, ball.friction[1], ball.friction[2])
            .unwrap();
    }
    let mut model = b.build().unwrap();
    let gpu = engine.map(|e| (e.device().unwrap().clone(), e.queue().unwrap().clone()));
    let mut control = model.control();
    let mut solver = match engine {
        Some(engine) => XpbdSolver::new_gpu(engine, 1).unwrap(),
        None => XpbdSolver::new_cpu(),
    }
    .with_iterations(8);
    let (mut now, mut next) = (model.state().unwrap(), model.state().unwrap());
    if let Some((device, queue)) = &gpu {
        model.upload_to_device(device, queue).unwrap();
        control.upload_to_device(device, queue).unwrap();
        next.upload_to_device(device, queue).unwrap();
    }
    now.body_qd.host_mut().unwrap()[0] = ball.start;
    let mut contacts = Contacts::with_capacity(8);
    let mut pipeline = CollisionPipeline::new();
    pipeline.set_speculative_time(DT);
    let mut seen = Vec::new();
    for step in 1..=72 {
        now.body_f.host_mut().unwrap()[0] =
            SpatialVector::new(Vec3::Y * (GRAVITY - PUSH), Vec3::ZERO);
        pipeline.collide(&model, &now, &mut contacts).unwrap();
        if let Some((device, queue)) = &gpu {
            now.upload_to_device(device, queue).unwrap();
            contacts.upload_to_device(device, queue).unwrap();
        }
        solver
            .step(&model, &now, &control, &contacts, DT, &mut next)
            .unwrap();
        std::mem::swap(&mut now, &mut next);
        if let Some((device, queue)) = &gpu {
            now.download_from_device(device, queue).unwrap();
        }
        if step == 24 || step == 72 {
            seen.push(now.body_qd.host().unwrap()[0]);
        }
    }
    [seen[0], seen[1]]
}

fn near(what: &str, got: Real, expected: Real) {
    println!("{what}: {got:.5}, expected {expected:.5}");
    assert!(
        (got - expected).abs() < 0.01 * expected,
        "{what}: {got}, expected {expected}"
    );
}

/// A ball that cannot turn slows at `μ` times the push over its mass.
pub fn slides_against_the_push(engine: Option<&Engine>) {
    let ball = Ball {
        inertia: 1e9,
        friction: [0.2, 0.0, 0.0],
        start: SpatialVector::new(Vec3::X * 4.0, Vec3::ZERO),
    };
    let [a, b] = run(engine, &ball);
    near("deceleration", (a.linear.x - b.linear.x) / 0.2, 0.2 * PUSH);
}

/// Rolling and torsional friction brake a spin with their coefficient
/// times the push.
pub fn spins_against_the_push(engine: Option<&Engine>) {
    for (name, axis, friction) in [
        ("rolling", Vec3::Z, [0.0, 1e-3, 0.0]),
        ("torsional", Vec3::Y, [0.0, 0.0, 1e-3]),
    ] {
        let ball = Ball {
            inertia: 0.004,
            friction,
            start: SpatialVector::new(Vec3::ZERO, axis * 20.0),
        };
        let [a, b] = run(engine, &ball);
        let slowed = (a.angular - b.angular).dot(axis) / 0.2;
        near(name, slowed, 1e-3 * PUSH / ball.inertia);
    }
}
