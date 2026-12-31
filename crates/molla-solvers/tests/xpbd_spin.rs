//! Spinning balls under XPBD with the pour's step: 60 Hz, eight substeps
//! sharing one contact set, eight position iterations.

use molla_core::BodyId;
use molla_geometry::CollisionPipeline;
use molla_math::{Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder};
use molla_solvers::{Solver, XpbdSolver};

const RADIUS: Real = 0.1;
const DT: Real = 1.0 / 60.0;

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

/// Linear and angular velocity after `seconds` from a spin `w0` about z.
fn spin(model: &Model, w0: Real, seconds: Real) -> (Vec3, Vec3) {
    let mut a = model.state().unwrap();
    let mut b = model.state().unwrap();
    a.body_qd.host_mut().unwrap()[0].angular = Vec3::new(0.0, 0.0, w0);
    let control = model.control();
    let mut contacts = Contacts::with_capacity(16);
    let mut pipeline = CollisionPipeline::new();
    pipeline.set_speculative_time(DT);
    let mut solver = XpbdSolver::new_cpu().with_iterations(8).with_substeps(8);
    for _ in 0..(seconds / DT).round() as usize {
        pipeline.collide(model, &a, &mut contacts).unwrap();
        solver
            .step(model, &a, &control, &contacts, DT, &mut b)
            .unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    let qd = a.body_qd.host().unwrap()[0];
    (qd.linear, qd.angular)
}

#[test]
fn a_free_ball_keeps_its_spin() {
    for w0 in [5.0, 40.0] {
        let (_, w) = spin(&ball(false, 0.0), w0, 10.0);
        let off = (w - Vec3::new(0.0, 0.0, w0)).length();
        assert!(off < 1e-9 * w0, "spin {w0} rad/s ends at {w}");
    }
}
