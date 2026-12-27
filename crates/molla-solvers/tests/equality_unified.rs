//! One equality table (Connect, Weld, Joint) read by the articulated engine and XPBD.

use molla_core::{BodyId, JointId, WorldId};
use molla_math::{Mat3, Quat, Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, EqualityType, Model, ModelBuilder};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{FeatherstoneSolver, Solver, XpbdSolver};

const DT: Real = 1.0 / 240.0;
const RIGID_SUBSTEPS: usize = 8;
const A: Vec3 = Vec3::new(0.0, 0.0, 0.0);
const D: Vec3 = Vec3::new(1.2, 0.0, 0.0);
const CRANK: Real = 0.4;
const COUPLER: Real = 1.0;
const ROCKER: Real = 0.8;
const STUB: Real = 0.2;
const STUB_DIRECTION: Vec3 = Vec3::new(0.6, 0.8, 0.0);

/// Pivot positions B and C of the four-bar for a crank angle.
fn pivots(crank_angle: Real) -> (Vec3, Vec3) {
    let b = A + Vec3::new(crank_angle.cos(), crank_angle.sin(), 0.0) * CRANK;
    let d = (D - b).length();
    let along = (COUPLER * COUPLER - ROCKER * ROCKER + d * d) / (2.0 * d);
    let height = (COUPLER * COUPLER - along * along).sqrt();
    let axis = (D - b) / d;
    let normal = Vec3::new(-axis.y, axis.x, 0.0);
    (b, b + axis * along + normal * height)
}

/// Slender rod from `start` to `end`, body frame at its middle with x along the rod.
fn rod(b: &mut ModelBuilder, start: Vec3, end: Vec3) -> (BodyId, Transform) {
    let delta = end - start;
    let length = delta.length();
    let mass = 0.5 * length;
    let pose = Transform::new(
        (start + end) * 0.5,
        Quat::from_rotation_z(delta.y.atan2(delta.x)),
    );
    let inertia = Mat3::from_diagonal(Vec3::new(
        1e-4 * mass,
        mass * length * length / 12.0,
        mass * length * length / 12.0,
    ));
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia {
                mass,
                com: Vec3::ZERO,
                inertia,
            })
            .with_pose(pose),
    );
    (body, pose)
}

/// Revolute frames about Z that coincide at the authored poses.
fn hinge(parent: Option<Transform>, child: Transform, pivot: Vec3) -> (Transform, Transform) {
    let frame = Transform::new(pivot, child.rotation);
    let xp = parent.map_or(frame, |p| p.inverse().compose(&frame));
    (xp, child.inverse().compose(&frame))
}

fn local(pose: Transform, point: Vec3) -> Vec3 {
    pose.inverse().transform_point(point)
}

struct FourBar {
    model: Model,
    crank: usize,
}

/// Stub hinged to the world at D, pointing off the rocker, welded to the rocker.
fn weld_stub(b: &mut ModelBuilder, rocker: BodyId, rocker_pose: Transform) -> (BodyId, Transform) {
    let tip = D + rocker_pose.rotation * STUB_DIRECTION * STUB;
    let (stub, stub_pose) = rod(b, D, tip);
    let relative = rocker_pose.rotation.conjugate() * stub_pose.rotation;
    b.add_equality_weld(
        rocker,
        stub,
        local(rocker_pose, D),
        local(stub_pose, D),
        relative,
    );
    (stub, stub_pose)
}

/// Four-bar as a revolute tree closed by one equality row (articulated engine).
fn tree_four_bar(weld: bool) -> FourBar {
    let (pb, pc) = pivots(1.0);
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -9.81, 0.0));
    b.begin_articulation();
    let (crank, crank_pose) = rod(&mut b, A, pb);
    let (coupler, coupler_pose) = rod(&mut b, pb, pc);
    let (rocker, rocker_pose) = rod(&mut b, D, pc);
    let (xp, xc) = hinge(None, crank_pose, A);
    b.add_joint_revolute(BodyId::NONE, crank, xp, xc, Vec3::Z)
        .unwrap();
    let (xp, xc) = hinge(Some(crank_pose), coupler_pose, pb);
    b.add_joint_revolute(crank, coupler, xp, xc, Vec3::Z)
        .unwrap();
    let (xp, xc) = hinge(Some(coupler_pose), rocker_pose, pc);
    b.add_joint_revolute(coupler, rocker, xp, xc, Vec3::Z)
        .unwrap();
    if weld {
        b.begin_articulation();
        let (stub, stub_pose) = weld_stub(&mut b, rocker, rocker_pose);
        let (xp, xc) = hinge(None, stub_pose, D);
        b.add_joint_revolute(BodyId::NONE, stub, xp, xc, Vec3::Z)
            .unwrap();
    } else {
        b.add_equality_connect(BodyId::NONE, rocker, D, local(rocker_pose, D));
    }
    FourBar {
        model: b.build().unwrap(),
        crank: crank.index(),
    }
}

/// The same four-bar from free bodies and equality rows only (XPBD).
fn maximal_four_bar() -> FourBar {
    let (pb, pc) = pivots(1.0);
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -9.81, 0.0));
    let (crank, crank_pose) = rod(&mut b, A, pb);
    let (coupler, coupler_pose) = rod(&mut b, pb, pc);
    let (rocker, rocker_pose) = rod(&mut b, D, pc);
    b.add_equality_connect(BodyId::NONE, crank, A, local(crank_pose, A));
    b.add_equality_connect(
        crank,
        coupler,
        local(crank_pose, pb),
        local(coupler_pose, pb),
    );
    b.add_equality_connect(
        coupler,
        rocker,
        local(coupler_pose, pc),
        local(rocker_pose, pc),
    );
    let (stub, stub_pose) = weld_stub(&mut b, rocker, rocker_pose);
    b.add_equality_connect(BodyId::NONE, stub, D, local(stub_pose, D));
    FourBar {
        model: b.build().unwrap(),
        crank: crank.index(),
    }
}

/// Largest anchor gap or Weld rotation error over the Model's enabled equality rows.
fn equality_drift(model: &Model, poses: &[Transform]) -> Real {
    let kind = model.equality_type.host().unwrap();
    let enabled = model.equality_enabled.host().unwrap();
    let body_a = model.equality_body_a.host().unwrap();
    let body_b = model.equality_body_b.host().unwrap();
    let anchor_a = model.equality_anchor_a.host().unwrap();
    let anchor_b = model.equality_anchor_b.host().unwrap();
    let relative = model.equality_relative_rotation.host().unwrap();
    let pose = |body: i32| usize::try_from(body).map_or(Transform::IDENTITY, |i| poses[i]);
    let mut worst: Real = 0.0;
    for row in (0..model.equality_count).filter(|&row| enabled[row] != 0) {
        let (a, b) = (pose(body_a[row]), pose(body_b[row]));
        let gap = a.transform_point(anchor_a[row]) - b.transform_point(anchor_b[row]);
        worst = worst.max(gap.length());
        match EqualityType::from_u32(kind[row]) {
            Some(EqualityType::Connect) => {}
            Some(EqualityType::Weld) => {
                let error = (a.rotation * relative[row]).conjugate() * b.rotation;
                worst = worst.max(2.0 * error.xyz().length().atan2(error.w.abs()));
            }
            other => panic!("row {row} is {other:?}, not Connect or Weld"),
        }
    }
    worst
}

fn run(bar: &FourBar, solver: &mut dyn Solver, seconds: Real) -> (Real, Real) {
    let mut s0 = bar.model.state().unwrap();
    let mut s1 = bar.model.state().unwrap();
    let control = bar.model.control();
    let contacts = Contacts::with_capacity(0);
    let start = s0.body_q.host().unwrap()[bar.crank].rotation;
    let mut drift: Real = 0.0;
    let mut swing: Real = 0.0;
    for _ in 0..(seconds / DT).round() as usize {
        solver
            .step(&bar.model, &s0, &control, &contacts, DT, &mut s1)
            .unwrap();
        std::mem::swap(&mut s0, &mut s1);
        let poses = s0.body_q.host().unwrap();
        drift = drift.max(equality_drift(&bar.model, poses));
        swing = swing.max(start.angle_between(poses[bar.crank].rotation));
    }
    (drift, swing)
}

#[test]
fn connect_closed_four_bar_holds_under_rigid_world() {
    let bar = tree_four_bar(false);
    let mut world = RigidWorld::from_model(&bar.model).unwrap();
    world.solver.substeps = RIGID_SUBSTEPS;
    let (drift, swing) = run(&bar, &mut world, 10.0);
    eprintln!("rigid world connect drift {drift:e} m, crank swing {swing} rad");
    assert!(swing > 0.2, "four-bar did not move: {swing}");
    assert!(
        drift < 1e-6,
        "connect drift {drift:e} m at {RIGID_SUBSTEPS} substeps (measured 4.2e-8)"
    );
}

#[test]
fn weld_closed_four_bar_holds_under_rigid_world() {
    let bar = tree_four_bar(true);
    let mut world = RigidWorld::from_model(&bar.model).unwrap();
    world.solver.substeps = RIGID_SUBSTEPS;
    let (drift, swing) = run(&bar, &mut world, 10.0);
    eprintln!("rigid world weld drift {drift:e}, crank swing {swing} rad");
    assert!(swing > 0.2, "four-bar did not move: {swing}");
    assert!(
        drift < 1e-6,
        "weld drift {drift:e} at {RIGID_SUBSTEPS} substeps (measured 4.2e-8)"
    );
}

#[test]
fn weld_closed_four_bar_holds_under_xpbd() {
    let bar = maximal_four_bar();
    assert_eq!(bar.model.equality_count, 5);
    let mut xpbd = XpbdSolver::new_cpu().with_substeps(24).with_iterations(64);
    let (drift, swing) = run(&bar, &mut xpbd, 10.0);
    eprintln!("xpbd weld drift {drift:e}, crank swing {swing} rad");
    assert!(swing > 0.2, "four-bar did not move: {swing}");
    assert!(drift < 1e-6, "weld drift {drift:e}");
}

/// Two hinged pendulums; the second follows `polycoef` of the first.
fn geared_pair(polycoef: [Real; 5]) -> (Model, usize, usize) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -9.81, 0.0));
    let mut joints = Vec::new();
    for x in [0.0, 2.0] {
        b.begin_articulation();
        let (link, pose) = rod(&mut b, Vec3::new(x, 0.0, 0.0), Vec3::new(x, -0.6, 0.0));
        let (xp, xc) = hinge(None, pose, Vec3::new(x, 0.0, 0.0));
        joints.push(
            b.add_joint_revolute(BodyId::NONE, link, xp, xc, Vec3::Z)
                .unwrap(),
        );
    }
    b.add_equality_joint(joints[1], joints[0], polycoef)
        .unwrap();
    let model = b.build().unwrap();
    let coord = |j: JointId| model.joint_coord_offset.host().unwrap()[j.index()] as usize;
    let (driver, driven) = (coord(joints[0]), coord(joints[1]));
    (model, driver, driven)
}

/// Largest coupling gap, and largest error of the driven rate against the last substep's
/// secant of the polynomial, over 1200 steps from a driver at 0.7 rad; a curved gear's
/// errors are taken over the scale its prediction tolerance is relative to.
fn gear_error(solver: &mut dyn Solver, polycoef: [Real; 5]) -> (Real, Real) {
    let (model, driver, driven) = geared_pair(polycoef);
    let c = polycoef;
    let poly = |q: Real| c.iter().rev().fold(0.0, |acc, &c| acc * q + c);
    let slope = |q: Real| c[1] + 2.0 * c[2] * q + 3.0 * c[3] * q * q + 4.0 * c[4] * q * q * q;
    let bend = |q: Real| 2.0 * c[2] + 6.0 * c[3] * q + 12.0 * c[4] * q * q;
    let jerk = |q: Real| 6.0 * c[3] + 24.0 * c[4] * q;
    let h = DT / RIGID_SUBSTEPS as Real;
    let mut s0 = model.state().unwrap();
    let mut s1 = model.state().unwrap();
    s0.joint_q.host_mut().unwrap()[driver] = 0.7;
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    let (mut gap, mut rate): (Real, Real) = (0.0, 0.0);
    let mut travel: Real = 0.0;
    for _ in 0..1200 {
        solver
            .step(&model, &s0, &control, &contacts, DT, &mut s1)
            .unwrap();
        std::mem::swap(&mut s0, &mut s1);
        let q = s0.joint_q.host().unwrap();
        let qd = s0.joint_qd.host().unwrap();
        let (x, lag) = (q[driver], h * qd[driver]);
        let scale = if c[2..].iter().all(|&c| c == 0.0) {
            1.0
        } else {
            1.0 + q[driven].abs() + poly(x).abs()
        };
        let rest = bend(x) / 2.0 * lag * lag - jerk(x) / 6.0 * lag.powi(3) + c[4] * lag.powi(4);
        gap = gap.max((q[driven] - poly(x)).abs() / scale);
        rate = rate.max((qd[driven] - slope(x) * qd[driver] + rest / h).abs() / scale);
        travel = travel.max((q[driver] - 0.7).abs());
    }
    assert!(travel > 0.5, "driver did not swing: {travel}");
    (gap, rate)
}

/// Plain Featherstone refuses a gear by name; the rigid world closes it each substep, the
/// driven rate being the secant the Euler step of its coordinate takes.
#[test]
fn joint_equality_gear_is_exact_under_the_rigid_world() {
    let h = DT / RIGID_SUBSTEPS as Real;
    for polycoef in [[0.0, -2.0, 0.0, 0.0, 0.0], [0.1, 0.5, 0.3, 0.0, 0.0]] {
        let (model, _, _) = geared_pair(polycoef);
        let mut s1 = model.state().unwrap();
        let err = FeatherstoneSolver::new_cpu()
            .step(
                &model,
                &model.state().unwrap(),
                &model.control(),
                &Contacts::with_capacity(0),
                DT,
                &mut s1,
            )
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("FeatherstoneSolver cannot integrate equality row 0 (Joint)"),
            "{err}"
        );
        let mut world = RigidWorld::from_model(&model).unwrap();
        let (gap, rate) = gear_error(&mut world, polycoef);
        eprintln!("rigid world gear gap {gap:e}, rate error {rate:e} for {polycoef:?}");
        // Each end of a substep closes to the prediction tolerance; a linear gear has no secant.
        let rate_bound = if polycoef[2..].iter().all(|&c| c == 0.0) {
            1e-12
        } else {
            2e-12 / h
        };
        assert!(
            gap <= 1e-12,
            "rigid world gear gap {gap:e} for {polycoef:?}"
        );
        assert!(
            rate <= rate_bound,
            "rigid world gear rate error {rate:e} over {rate_bound:e} for {polycoef:?}"
        );
    }
}
