//! Spinning balls under XPBD with the pour's step: 60 Hz, eight substeps
//! sharing one contact set, eight position iterations.

use molla_core::BodyId;
use molla_geometry::CollisionPipeline;
use molla_math::{Mat3, Quat, Real, SpatialInertia, Transform, Vec3};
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

/// A 1 kg capsule or cylinder of radius `RADIUS` and half-length 0.2,
/// lying on its side along z on a plane at y = 0, or floating without
/// gravity when `floor` is false.
fn lying(capsule: bool, floor: bool) -> Model {
    let (half, r) = (0.2, RADIUS);
    let across = (3.0 * r * r + 4.0 * half * half) / 12.0;
    let mut b = ModelBuilder::new();
    b.set_angular_damping(0.0);
    b.set_linear_damping(0.0);
    b.set_default_friction(0.0).unwrap();
    b.set_default_restitution(0.0).unwrap();
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia {
                mass: 1.0,
                com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::new(across, 0.5 * r * r, across)),
            })
            .with_pose(Transform::new(
                Vec3::new(0.0, r, 0.0),
                Quat::from_rotation_x(std::f64::consts::FRAC_PI_2),
            )),
    );
    if capsule {
        b.add_shape_capsule(body, half, r, Transform::IDENTITY)
            .unwrap();
    } else {
        b.add_shape_cylinder(body, half, r, Transform::IDENTITY)
            .unwrap();
    }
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

#[test]
fn a_ball_spinning_on_a_frictionless_floor_keeps_its_spin() {
    for w0 in [5.0, 40.0] {
        let (_, free) = spin(&ball(false, 0.0), w0, 10.0);
        let (v, w) = spin(&ball(true, 0.0), w0, 10.0);
        let off = (w - free).length();
        assert!(
            off < 1e-9 * w0,
            "spin {w0} rad/s ends at {w}, free at {free}"
        );
        assert!(
            v.x.abs() + v.z.abs() < 1e-9,
            "spin {w0} rad/s drifts at {v}"
        );
    }
}

#[test]
fn a_capsule_and_a_cylinder_spinning_about_their_axis_on_a_frictionless_floor_keep_it() {
    for capsule in [true, false] {
        let (_, free) = spin(&lying(capsule, false), 20.0, 10.0);
        let (_, w) = spin(&lying(capsule, true), 20.0, 10.0);
        let off = (w.z - free.z).abs();
        assert!(
            off < 1e-6 * 20.0,
            "capsule {capsule}: spin ends at {w}, free at {free}"
        );
    }
}

#[test]
fn a_ball_spinning_in_place_on_a_rough_floor_rolls_off_at_two_sevenths_of_its_spin() {
    for w0 in [5.0, 40.0] {
        let (v, w) = spin(&ball(true, 0.5), w0, 2.0);
        let roll = 2.0 / 7.0 * w0;
        let off = (w.z - roll).abs().max((v.x + roll * RADIUS).abs() / RADIUS);
        assert!(
            off < 1e-3 * roll,
            "spin {w0} rad/s ends at {v}, {w}; rolling is {roll} rad/s"
        );
    }
}

#[test]
fn a_ball_at_rest_on_a_rough_floor_stays_at_rest() {
    let (v, w) = spin(&ball(true, 0.5), 0.0, 10.0);
    assert!(v.x.abs() + v.z.abs() + w.length() < 1e-12, "{v} {w}");
}
