//! `EqualityType::Joint` rows in the rigid world: after every step the driven joint
//! satisfies `q = poly(q_driver)`, its rate the secant of `poly` over the last substep
//! (the tangent `poly'(q_driver) * qd_driver` for a linear coupling), under gravity, a PD
//! drive on the driver and floor contacts. The convex constraint solver holds the same
//! rows softly.

use molla_core::{BodyId, JointId};
use molla_geometry::CollisionPipeline;
use molla_math::{Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, JointTargetMode, Model, ModelBuilder, State, eval_fk};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{ConvexConstraintSolver, ConvexSolverConfig, Solver};

/// Substeps of a rigid world step.
const SUBSTEPS: Real = 8.0;

#[derive(Copy, Clone)]
enum Kind {
    Revolute,
    Prismatic,
}

fn poly(c: [Real; 5], x: Real) -> Real {
    c[0] + c[1] * x + c[2] * x * x + c[3] * x * x * x + c[4] * x * x * x * x
}

fn slope(c: [Real; 5], x: Real) -> Real {
    c[1] + 2.0 * c[2] * x + 3.0 * c[3] * x * x + 4.0 * c[4] * x * x * x
}

/// `poly(x - lag) - poly(x) + lag * poly'(x)`: the tangent at `x` over `lag` less the secant.
fn secant_rest(c: [Real; 5], x: Real, lag: Real) -> Real {
    let bend = 2.0 * c[2] + 6.0 * c[3] * x + 12.0 * c[4] * x * x;
    let jerk = 6.0 * c[3] + 24.0 * c[4] * x;
    bend / 2.0 * lag * lag - jerk / 6.0 * lag.powi(3) + c[4] * lag.powi(4)
}

fn add_joint(b: &mut ModelBuilder, kind: Kind, x: Real) -> JointId {
    let link = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia::sphere(1.0, 0.1))
            .with_position(Vec3::new(x, -0.5, 0.0)),
    );
    let parent = Transform::from_translation(Vec3::new(x, 0.0, 0.0));
    let child = Transform::from_translation(Vec3::new(0.0, 0.5, 0.0));
    match kind {
        Kind::Revolute => b.add_joint_revolute(BodyId::NONE, link, parent, child, Vec3::Z),
        Kind::Prismatic => b.add_joint_prismatic(BodyId::NONE, link, parent, child, Vec3::X),
    }
    .unwrap()
}

/// Two independent world-mounted joints coupled only by the equality row.
fn coupled_pair(kind: Kind, c: [Real; 5]) -> (Model, JointId, JointId) {
    let mut b = ModelBuilder::new();
    let driver = add_joint(&mut b, kind, -1.0);
    b.begin_articulation();
    let driven = add_joint(&mut b, kind, 1.0);
    b.add_equality_joint(driven, driver, c).unwrap();
    (b.build().unwrap(), driver, driven)
}

fn coordinates(model: &Model, state: &State, joint: JointId) -> (Real, Real) {
    let coord = model.joint_coord_offset.host().unwrap()[joint.index()] as usize;
    let dof = model.joint_dof_offset.host().unwrap()[joint.index()] as usize;
    (
        state.joint_q.host().unwrap()[coord],
        state.joint_qd.host().unwrap()[dof],
    )
}

/// The coupling holds at `state` after a rigid world step of `dt`: the gap to 1e-12, and the
/// driven rate against the secant of the last substep. A curved coupling closes each substep
/// end to its prediction tolerance relative to the scale `1 + |q| + |poly|`, which bounds the
/// secant rate error by twice that over the substep.
fn assert_coupled(
    model: &Model,
    state: &State,
    driver: JointId,
    driven: JointId,
    c: [Real; 5],
    dt: Real,
) {
    let h = dt / SUBSTEPS;
    let (q_driver, qd_driver) = coordinates(model, state, driver);
    let (q_driven, qd_driven) = coordinates(model, state, driven);
    let curved = c[2..].iter().any(|&c| c != 0.0);
    let scale = if curved {
        1.0 + q_driven.abs() + poly(c, q_driver).abs()
    } else {
        1.0
    };
    let rate_bound = if curved { 2e-12 / h } else { 1e-12 };
    let q_error = (q_driven - poly(c, q_driver)).abs() / scale;
    let rest = secant_rest(c, q_driver, h * qd_driver);
    let qd_error = (qd_driven - slope(c, q_driver) * qd_driver + rest / h).abs() / scale;
    assert!(
        q_error <= 1e-12 && qd_error <= rate_bound,
        "coupling broke: driver=({q_driver}, {qd_driver}) driven=({q_driven}, {qd_driven}) \
         q_error={q_error:e} qd_error={qd_error:e} over {rate_bound:e}"
    );
}

/// PD-drives the driver toward `target` for `steps` steps and checks the
/// coupling on every output state; returns the final driver coordinate.
fn drive_and_check(kind: Kind, c: [Real; 5], target: Real, steps: usize) -> Real {
    let (model, driver, driven) = coupled_pair(kind, c);
    let mut control = model.control();
    let dof = model.joint_dof_offset.host().unwrap()[driver.index()] as usize;
    control.joint_target_mode.host_mut().unwrap()[dof] = JointTargetMode::Position as u32;
    control.joint_target_pos.host_mut().unwrap()[dof] = target;
    control.joint_target_kp.host_mut().unwrap()[dof] = 80.0;
    control.joint_target_kd.host_mut().unwrap()[dof] = 4.0;
    let contacts = Contacts::with_capacity(0);
    let mut solver = RigidWorld::from_model(&model).unwrap();
    let mut a = model.state().unwrap();
    let mut b = model.state().unwrap();
    for _ in 0..steps {
        Solver::step(
            &mut solver,
            &model,
            &a,
            &control,
            &contacts,
            1.0 / 240.0,
            &mut b,
        )
        .unwrap();
        assert_coupled(&model, &b, driver, driven, c, 1.0 / 240.0);
        std::mem::swap(&mut a, &mut b);
    }
    coordinates(&model, &a, driver).0
}

#[test]
fn linear_identity_holds_every_step() {
    let q = drive_and_check(Kind::Revolute, [0.0, 1.0, 0.0, 0.0, 0.0], 0.6, 360);
    assert!(q > 0.3, "driver did not move: {q}");
}

#[test]
fn quadratic_tracks_parabola_every_step() {
    let q = drive_and_check(Kind::Revolute, [0.0, 0.0, 1.0, 0.0, 0.0], -0.5, 360);
    assert!(q < -0.25, "driver did not move: {q}");
}

#[test]
fn antiparallel_gripper_fingers_mirror_every_step() {
    let q = drive_and_check(Kind::Prismatic, [0.0, -1.0, 0.0, 0.0, 0.0], 0.03, 240);
    assert!(q > 0.015, "driver finger did not open: {q}");
}

#[test]
fn offset_coupling_holds_from_the_first_step() {
    let q = drive_and_check(Kind::Revolute, [0.1, 1.0, 0.0, 0.0, 0.0], 0.4, 120);
    assert!(q > 0.1, "driver did not move: {q}");
}

/// Two pendulums whose bobs scrape the floor at the bottom of the swing;
/// the driven one starts off the coupling, is placed on it by the first
/// step and is released by gravity together with the driver.
#[test]
fn coupling_survives_floor_contacts() {
    let c = [0.0, 1.0, 0.0, 0.0, 0.0];
    let (radius, length) = (0.08, 0.5);
    let pivot = length + radius - 0.005;
    let mut b = ModelBuilder::new();
    b.set_default_friction(0.6).unwrap();
    let mut joints = Vec::new();
    for x in [-0.6, 0.6] {
        if x > 0.0 {
            b.begin_articulation();
        }
        let bob = b.add_body(
            BodyParams::new()
                .with_spatial_inertia(SpatialInertia::sphere(1.0, radius))
                .with_position(Vec3::new(x, pivot - length, 0.0)),
        );
        b.add_shape_sphere(bob, radius, Transform::IDENTITY)
            .unwrap();
        let mount = Transform::from_translation(Vec3::new(x, pivot, 0.0));
        let child = Transform::from_translation(Vec3::new(0.0, length, 0.0));
        joints.push(
            b.add_joint_revolute(BodyId::NONE, bob, mount, child, Vec3::Z)
                .unwrap(),
        );
    }
    let (driver, driven) = (joints[0], joints[1]);
    b.add_equality_joint(driven, driver, c).unwrap();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();

    let mut s_a = model.state().unwrap();
    let mut s_b = model.state().unwrap();
    {
        let q = s_a.joint_q.host_mut().unwrap();
        q[driver.index()] = 0.6;
        q[driven.index()] = -0.25;
    }
    eval_fk(&model, &mut s_a).unwrap();
    let control = model.control();
    let mut contacts = Contacts::with_capacity(64);
    let mut pipeline = CollisionPipeline::new();
    let mut solver = RigidWorld::from_model(&model).unwrap();
    let none = Contacts::with_capacity(0);
    let (mut max_contacts, mut min_q) = (0_u32, Real::INFINITY);
    for _ in 0..240 {
        pipeline.collide(&model, &s_a, &mut contacts).unwrap();
        max_contacts = max_contacts.max(contacts.count);
        Solver::step(
            &mut solver,
            &model,
            &s_a,
            &control,
            &none,
            1.0 / 240.0,
            &mut s_b,
        )
        .unwrap();
        assert_coupled(&model, &s_b, driver, driven, c, 1.0 / 240.0);
        min_q = min_q.min(coordinates(&model, &s_b, driver).0);
        std::mem::swap(&mut s_a, &mut s_b);
    }
    assert!(
        max_contacts >= 2,
        "both bobs did not touch the floor: {max_contacts}"
    );
    let touch = ((pivot - radius) / length).acos();
    assert!(
        min_q < touch,
        "driver did not swing into the floor contact zone |q| < {touch}: {min_q}"
    );
}

/// The convex constraint solver holds an offset joint equality as a soft
/// row while a PD drive swings the driver.
#[test]
fn convex_solver_holds_a_joint_equality() {
    let c = [0.1, -0.5, 0.0, 0.0, 0.0];
    let (model, driver, driven) = coupled_pair(Kind::Revolute, c);
    let mut control = model.control();
    let dof = model.joint_dof_offset.host().unwrap()[driver.index()] as usize;
    control.joint_target_mode.host_mut().unwrap()[dof] = JointTargetMode::Position as u32;
    control.joint_target_pos.host_mut().unwrap()[dof] = 0.6;
    control.joint_target_kp.host_mut().unwrap()[dof] = 80.0;
    control.joint_target_kd.host_mut().unwrap()[dof] = 4.0;
    let contacts = Contacts::with_capacity(0);
    let mut solver = ConvexConstraintSolver::new(ConvexSolverConfig::default());
    let mut a = model.state().unwrap();
    let mut b = model.state().unwrap();
    let mut worst: Real = 0.0;
    for step in 0..480 {
        solver
            .step(&model, &a, &control, &contacts, 1.0 / 240.0, &mut b)
            .unwrap();
        std::mem::swap(&mut a, &mut b);
        if step >= 240 {
            let q_driver = coordinates(&model, &a, driver).0;
            let q_driven = coordinates(&model, &a, driven).0;
            worst = worst.max((q_driven - poly(c, q_driver)).abs());
        }
    }
    let q_driver = coordinates(&model, &a, driver).0;
    println!("convex joint equality: driver {q_driver}, worst error {worst:e}");
    assert!(q_driver > 0.3, "driver did not move: {q_driver}");
    assert!(worst < 2e-3, "joint equality drifted by {worst}");
}
