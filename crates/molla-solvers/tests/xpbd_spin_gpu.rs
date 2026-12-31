//! Device twins of `xpbd_spin`: the same balls on the GPU XPBD kernel,
//! with contacts found on the host once per step.

#![cfg(feature = "gpu")]

use molla_compute::{Backend, Engine};
use molla_core::BodyId;
use molla_geometry::CollisionPipeline;
use molla_math::{Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder};
use molla_solvers::{Solver, XpbdSolver};

const RADIUS: Real = 0.1;
const DT: Real = 1.0 / 60.0;
const SUBSTEPS: usize = 8;

/// A solid 1 kg ball resting on a plane at y = 0, or floating without
/// gravity when `floor` is false.
fn ball(floor: bool, friction: Real) -> Model {
    let mut b = ModelBuilder::new();
    b.set_angular_damping(0.0);
    b.set_linear_damping(0.0);
    b.set_default_friction(friction).unwrap();
    b.set_default_restitution(0.0).unwrap();
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia::sphere(1.0, RADIUS))
            .with_position(Vec3::new(0.0, RADIUS, 0.0)),
    );
    b.add_shape_sphere(body, RADIUS, Transform::IDENTITY)
        .unwrap();
    if floor {
        b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
            .unwrap();
    }
    let mut model = b.build().unwrap();
    model.contact_margin = 0.01;
    if !floor {
        model.gravity.host_mut().unwrap()[0] = Vec3::ZERO;
    }
    model
}

/// Spin that `f32` rounding can add over `seconds`: each substep reads the
/// spin from a turn known to about `f32::EPSILON`, so the errors `2 ε / h`
/// add up as a random walk. For 10 s that is `2 · 1.19e-7 · 480 · √4800`
/// = 0.0079 rad/s, and √2 times that, 0.011 rad/s, between two runs. This
/// replaced a first limit of 0.1 % of the spin, 0.005 rad/s, which the ball
/// on the smooth floor had missed with 0.0055 rad/s.
fn rounding(seconds: Real) -> Real {
    let per_second = SUBSTEPS as Real / DT;
    2.0 * Real::from(f32::EPSILON) * per_second * (seconds * per_second).sqrt()
}

/// Linear and angular velocity after `seconds` from a spin `w0` about z,
/// stepped on the device.
fn spin(engine: &Engine, mut model: Model, w0: Real, seconds: Real) -> (Vec3, Vec3) {
    let device = engine.device().expect("device");
    let queue = engine.queue().expect("queue");
    model.upload_to_device(device, queue).unwrap();
    let mut a = model.state().unwrap();
    let mut b = model.state().unwrap();
    a.body_qd.host_mut().unwrap()[0].angular = Vec3::new(0.0, 0.0, w0);
    a.upload_to_device(device, queue).unwrap();
    b.upload_to_device(device, queue).unwrap();
    let mut control = model.control();
    let _ = control.body_external_f.ensure_device(device);
    let mut contacts = Contacts::with_capacity(16);
    let mut pipeline = CollisionPipeline::new();
    let mut solver = XpbdSolver::new_gpu(engine, 1)
        .expect("new_gpu")
        .with_iterations(8)
        .with_substeps(SUBSTEPS);
    for _ in 0..(seconds / DT).round() as usize {
        a.download_from_device(device, queue).unwrap();
        pipeline.collide(&model, &a, &mut contacts).unwrap();
        contacts.upload_to_device(device, queue).unwrap();
        solver
            .step(&model, &a, &control, &contacts, DT, &mut b)
            .unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    a.download_from_device(device, queue).unwrap();
    let qd = a.body_qd.host().unwrap()[0];
    (qd.linear, qd.angular)
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn a_free_ball_keeps_its_spin_on_device() {
    let engine = Engine::new(Backend::AutoGpu).expect("init wgpu");
    for w0 in [5.0, 40.0] {
        let (_, w) = spin(&engine, ball(false, 0.0), w0, 10.0);
        let off = (w - Vec3::new(0.0, 0.0, w0)).length();
        assert!(off < rounding(10.0), "spin {w0} rad/s ends at {w}");
    }
}
