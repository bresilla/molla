//! Two-way joint couplings in the rigid world: a gear pair, a clock, a differential and a cam
//! carry their reactions back to the driver and do no work, and a coupling set on a running
//! scene places its driven joint without a jolt.

use molla_core::{BodyId, JointId, WorldId};
use molla_math::{Mat3, Quat, Real, SpatialInertia, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{
    BodyDesc, ColliderDesc, ColliderGeometry, JointDesc, JointEquality, JointHandle, RigidScene,
};
use molla_sim::{
    BodyParams, ColliderMass, Contacts, Control, JointTargetMode, JointType, Model, ModelBuilder,
    State,
};
use molla_solvers::Solver;
use molla_solvers::rigid_world::RigidWorld;

const DT: Real = 1.0 / 240.0;
/// Substeps of a rigid world step.
const SUBSTEPS: Real = 8.0;
const G: Real = 9.81;

/// A body of `mass` centred on its own Z axis at `at`, with axial inertia `inertia`.
fn spinner(b: &mut ModelBuilder, at: Vec3, mass: Real, inertia: Real) -> BodyId {
    b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia {
                mass,
                com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::new(1.0, 1.0, inertia)),
            })
            .with_position(at),
    )
}

/// A Z hinge from `parent`, `BodyId::NONE` for the world, at `offset` in its frame.
fn hinge(b: &mut ModelBuilder, parent: BodyId, child: BodyId, offset: Vec3) -> JointId {
    b.add_joint_revolute(
        parent,
        child,
        Transform::from_translation(offset),
        Transform::IDENTITY,
        Vec3::Z,
    )
    .unwrap()
}

fn linear(ratio: Real) -> [Real; 5] {
    [0.0, ratio, 0.0, 0.0, 0.0]
}

fn dof(model: &Model, joint: JointId) -> usize {
    model.joint_dof_offset.host().unwrap()[joint.index()] as usize
}

/// Coordinate and rate of a one-dof joint.
fn at(model: &Model, state: &State, joint: JointId) -> (Real, Real) {
    let coordinate = model.joint_coord_offset.host().unwrap()[joint.index()] as usize;
    (
        state.joint_q.host().unwrap()[coordinate],
        state.joint_qd.host().unwrap()[dof(model, joint)],
    )
}

/// Kinetic energy of every body, from body poses and rates.
fn kinetic(model: &Model, state: &State) -> Real {
    let mass = model.body_mass.host().unwrap();
    let inertia = model.body_inertia.host().unwrap();
    let poses = state.body_q.host().unwrap();
    let rates = state.body_qd.host().unwrap();
    (0..model.body_count)
        .map(|b| {
            let w = poses[b].rotation.inverse() * rates[b].angular;
            0.5 * mass[b] * rates[b].linear.length_squared() + 0.5 * w.dot(inertia[b] * w)
        })
        .sum()
}

/// Steps `state` through `steps` rigid world steps of `dt`, calling `each` after every one.
fn run(
    model: &Model,
    control: &Control,
    state: &mut State,
    steps: usize,
    dt: Real,
    mut each: impl FnMut(&State),
) {
    let mut world = RigidWorld::from_model(model).unwrap();
    let none = Contacts::with_capacity(0);
    let mut next = state.clone_host().unwrap();
    for _ in 0..steps {
        Solver::step(&mut world, model, state, control, &none, dt, &mut next).unwrap();
        std::mem::swap(state, &mut next);
        each(state);
    }
}

/// Round-off of `count` sums of terms no larger than the result.
fn sums(count: Real) -> Real {
    4.0 * count * Real::EPSILON
}

const I1: Real = 0.5;
const I2: Real = 0.2;
const RATIO: Real = -3.0;
const TAU: Real = 2.0;

/// Two wheels on world hinges without gravity, the second turning `RATIO` times the first.
fn gear_pair() -> (Model, JointId, JointId) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let mut joints = Vec::new();
    for (x, inertia) in [(0.0, I1), (1.0, I2)] {
        b.begin_articulation();
        let at = Vec3::new(x, 0.0, 0.0);
        let body = spinner(&mut b, at, 1.0, inertia);
        joints.push(hinge(&mut b, BodyId::NONE, body, at));
    }
    b.add_equality_joint(joints[1], joints[0], linear(RATIO))
        .unwrap();
    (b.build().unwrap(), joints[0], joints[1])
}

/// A torque on either wheel accelerates the pair as one inertia `I1 + n² I2` seen from the
/// driver: `tau / (I1 + n² I2)` from the driver's side, `n tau / (I1 + n² I2)` from the
/// driven side. A coupling that leaves the driver without reaction gives `tau / I1` and 0.
#[test]
fn a_gear_pair_accelerates_as_one_inertia_from_either_side() {
    let (model, driver, driven) = gear_pair();
    let inertia = I1 + RATIO * RATIO * I2;
    let steps = 240;
    let time = steps as Real * DT;
    for (pushed, alpha) in [(driver, TAU / inertia), (driven, RATIO * TAU / inertia)] {
        let mut control = model.control();
        control.joint_force.host_mut().unwrap()[dof(&model, pushed)] = TAU;
        let mut state = model.state().unwrap();
        run(&model, &control, &mut state, steps, DT, |_| {});
        let (_, w1) = at(&model, &state, driver);
        let (_, w2) = at(&model, &state, driven);
        let expected = alpha * time;
        let error = (w1 - expected).abs() / expected.abs();
        let bound = sums(steps as Real * SUBSTEPS);
        eprintln!(
            "gear pair pushed at {pushed:?}: driver {w1}, expected {expected}, error {error:e}"
        );
        assert!(error <= bound, "driver rate error {error:e} over {bound:e}");
        assert!(
            (w2 - RATIO * w1).abs() <= 1e-12,
            "driven rate {w2} against {}",
            RATIO * w1
        );
    }
}

/// The kinetic energy of both wheels equals the work of a constant torque on either one,
/// less the half step the Euler update of the coordinate leads the rate by:
/// `T + tau h v / 2 = tau q` for the pushed joint, over a substep `h`. The rates carry the
/// round-off of `1 + |v|`, so the balance carries that of the work and of `I |v|`.
#[test]
fn b_a_gear_pair_turns_all_work_into_kinetic_energy() {
    let (model, driver, driven) = gear_pair();
    let h = DT / SUBSTEPS;
    let steps = 480;
    for (pushed, inertia) in [
        (driver, I1 + RATIO * RATIO * I2),
        (driven, I2 + I1 / (RATIO * RATIO)),
    ] {
        let mut control = model.control();
        control.joint_force.host_mut().unwrap()[dof(&model, pushed)] = TAU;
        let mut state = model.state().unwrap();
        let mut worst: Real = 0.0;
        let mut count = 0.0;
        run(&model, &control, &mut state, steps, DT, |state| {
            count += SUBSTEPS;
            let (q, v) = at(&model, state, pushed);
            let work = TAU * q;
            let balance = kinetic(&model, state) + 0.5 * TAU * h * v - work;
            worst = worst.max(balance.abs() / (work + inertia * v.abs()) / sums(count));
        });
        eprintln!("gear pair pushed at {pushed:?}: worst balance {worst} sums of round-off");
        assert!(
            worst <= 1.0,
            "power balance off by {worst} round-off bounds"
        );
    }
}

const DRUM: Real = 1.0;
const FLYWHEEL: Real = 1.0;
const SPOKE: Real = 5.0;
const WEIGHT: Real = 1.0;
const RADIUS: Real = 0.05;

/// A weight on a prismatic joint hanging from a drum of `RADIUS`, the drum geared to a
/// flywheel by `SPOKE`: the weight falls `RADIUS` per radian of the drum.
fn clock() -> (Model, JointId, JointId, JointId) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -G, 0.0));
    let drum = spinner(&mut b, Vec3::ZERO, 2.0, DRUM);
    let shaft = hinge(&mut b, BodyId::NONE, drum, Vec3::ZERO);
    b.begin_articulation();
    let at = Vec3::new(RADIUS, -0.5, 0.0);
    let weight = spinner(&mut b, at, WEIGHT, 0.01);
    let rope = b
        .add_joint_prismatic(
            BodyId::NONE,
            weight,
            Transform::from_translation(at),
            Transform::IDENTITY,
            Vec3::Y,
        )
        .unwrap();
    b.begin_articulation();
    let at = Vec3::new(2.0, 0.0, 0.0);
    let wheel = spinner(&mut b, at, 2.0, FLYWHEEL);
    let fly = hinge(&mut b, BodyId::NONE, wheel, at);
    b.add_equality_joint(rope, shaft, linear(-RADIUS)).unwrap();
    b.add_equality_joint(fly, shaft, linear(SPOKE)).unwrap();
    (b.build().unwrap(), shaft, rope, fly)
}

/// Over 1e5 substeps the falling weight's potential energy goes into the drum, the weight
/// and the flywheel with no work by the couplings: `T + m g y + F h v / 2` is the invariant
/// of the Euler step under the constant drum torque `F = m g r`, and holds to the round-off
/// of the sums; the weight stays on the drum.
#[test]
fn c_a_clock_keeps_its_energy_over_a_hundred_thousand_substeps() {
    let (model, shaft, rope, fly) = clock();
    let h = DT / SUBSTEPS;
    let force = WEIGHT * G * RADIUS;
    let inertia = DRUM + WEIGHT * RADIUS * RADIUS + SPOKE * SPOKE * FLYWHEEL;
    let control = model.control();
    let mut state = model.state().unwrap();
    let weight = 1;
    let invariant = |state: &State| {
        let (_, v) = at(&model, state, shaft);
        let y = state.body_q.host().unwrap()[weight].position.y;
        kinetic(&model, state) + WEIGHT * G * y + 0.5 * force * h * v
    };
    let start = invariant(&state);
    let steps = 12_500;
    let (mut drift, mut gap, mut count): (Real, Real, Real) = (0.0, 0.0, 0.0);
    run(&model, &control, &mut state, steps, DT, |state| {
        count += SUBSTEPS;
        let scale = start.abs() + kinetic(&model, state);
        drift = drift.max((invariant(state) - start).abs() / scale / sums(count));
        let (theta, _) = at(&model, state, shaft);
        let (fall, _) = at(&model, state, rope);
        let (turn, _) = at(&model, state, fly);
        gap = gap
            .max((fall + RADIUS * theta).abs())
            .max((turn - SPOKE * theta).abs() / SPOKE);
    });
    let (theta, w) = at(&model, &state, shaft);
    let expected = force / inertia * steps as Real * DT;
    let error = (w - expected).abs() / expected;
    eprintln!(
        "clock: drum {theta} rad at {w} rad/s, expected {expected}, error {error:e}, \
         drift {drift} round-off bounds, gap {gap:e}"
    );
    assert!(error <= sums(count), "drum rate error {error:e}");
    assert!(drift <= 1.0, "energy drifted {drift} round-off bounds");
    assert!(gap <= 1e-12 * (1.0 + theta.abs()), "coupling gap {gap:e}");
}

const CARRIER: Real = 0.4;
const SIDE_A: Real = 0.3;
const SIDE_B: Real = 0.1;
const SPIDER: Real = 0.02;
const MESH: Real = 1.5;

/// A carrier on a world hinge holding two side gears and a spider on hinges of its own,
/// all about one axis; each side turns `±MESH` times the spider against the carrier.
fn differential() -> (Model, [JointId; 4], [BodyId; 4]) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let carrier = spinner(&mut b, Vec3::ZERO, 1.0, CARRIER);
    let c = hinge(&mut b, BodyId::NONE, carrier, Vec3::ZERO);
    let mut bodies = [carrier; 4];
    let mut joints = [c; 4];
    for (k, (z, inertia)) in [(0.3, SIDE_A), (-0.3, SIDE_B), (0.0, SPIDER)]
        .into_iter()
        .enumerate()
    {
        let offset = Vec3::new(0.0, 0.0, z);
        bodies[k + 1] = spinner(&mut b, offset, 1.0, inertia);
        joints[k + 1] = hinge(&mut b, carrier, bodies[k + 1], offset);
    }
    b.add_equality_joint(joints[1], joints[3], linear(MESH))
        .unwrap();
    b.add_equality_joint(joints[2], joints[3], linear(-MESH))
        .unwrap();
    (b.build().unwrap(), joints, bodies)
}

/// A torque on the carrier: the sides' absolute rates average to the carrier's, and the
/// carrier and spider accelerate as the two coordinate mass matrix of the four bodies says,
/// so the side torques differ only by the spider's own `I_p α_p / k`. Each coupling leaves gaps
/// up to 64 round-offs of `1 + |q| + |poly|` and closes a larger one within a substep, which
/// bounds how far the side rates stray from the mean.
#[test]
fn d_a_differential_splits_the_carrier_torque_between_its_sides() {
    let (model, joints, bodies) = differential();
    let m11 = CARRIER + SPIDER + SIDE_A + SIDE_B;
    let m12 = SPIDER + MESH * (SIDE_A - SIDE_B);
    let m22 = SPIDER + MESH * MESH * (SIDE_A + SIDE_B);
    let det = m11 * m22 - m12 * m12;
    let (alpha_c, alpha_s) = (TAU * m22 / det, -TAU * m12 / det);
    let mut control = model.control();
    control.joint_force.host_mut().unwrap()[dof(&model, joints[0])] = TAU;
    let mut state = model.state().unwrap();
    let steps = 240;
    let mut mean: Real = 0.0;
    run(&model, &control, &mut state, steps, DT, |state| {
        let spin = |body: BodyId| state.body_qd.host().unwrap()[body.index()].angular.z;
        let (a, b, c) = (spin(bodies[1]), spin(bodies[2]), spin(bodies[0]));
        let scale: Real = joints[1..3]
            .iter()
            .map(|&side| 1.0 + 2.0 * at(&model, state, side).0.abs())
            .sum();
        let closing = 64.0 * Real::EPSILON * scale * SUBSTEPS / DT;
        mean = mean.max((a + b - 2.0 * c).abs() / closing);
    });
    let time = steps as Real * DT;
    let (_, w_c) = at(&model, &state, joints[0]);
    let (_, w_s) = at(&model, &state, joints[3]);
    let bound = sums(steps as Real * SUBSTEPS);
    let error_c = (w_c - alpha_c * time).abs() / (alpha_c * time).abs();
    let error_s = (w_s - alpha_s * time).abs() / (alpha_s * time).abs();
    let spin = |body: BodyId| state.body_qd.host().unwrap()[body.index()].angular.z / time;
    let torque_a = SIDE_A * spin(bodies[1]);
    let torque_b = SIDE_B * spin(bodies[2]);
    let spider = SPIDER * spin(bodies[3]) / MESH;
    eprintln!(
        "differential: carrier {alpha_c} rad/s², spider {alpha_s} rad/s², side torques \
         {torque_a} and {torque_b} N m of {TAU}, errors {error_c:e} {error_s:e}, side mean off by {mean} gap closures"
    );
    assert!(error_c <= bound, "carrier rate error {error_c:e}");
    assert!(error_s <= bound, "spider rate error {error_s:e}");
    assert!(
        mean <= 1.0,
        "side mean off the carrier by {mean} gap closures"
    );
    let split = torque_a - torque_b + spider;
    let scale = torque_a.abs() + torque_b.abs() + spider.abs();
    assert!(
        split.abs() <= bound * scale,
        "torque split off by {split:e}"
    );
}

/// A torque between two bodies of the differential leaves its angular momentum about the axis
/// at zero however the side gears turn, and a torque from the world on the carrier adds
/// `tau t`: the couplings push the bodies they join with opposite reactions.
#[test]
fn e_a_differential_keeps_its_angular_momentum_under_inner_torques() {
    let (model, joints, bodies) = differential();
    let inertias = [CARRIER, SIDE_A, SIDE_B, SPIDER];
    let steps = 240;
    let time = steps as Real * DT;
    for (k, &pushed) in joints.iter().enumerate() {
        let mut control = model.control();
        control.joint_force.host_mut().unwrap()[dof(&model, pushed)] = TAU;
        let mut state = model.state().unwrap();
        run(&model, &control, &mut state, steps, DT, |_| {});
        let momenta: Vec<_> = bodies
            .iter()
            .zip(inertias)
            .map(|(body, i)| i * state.body_qd.host().unwrap()[body.index()].angular.z)
            .collect();
        let expected = if k == 0 { TAU * time } else { 0.0 };
        let scale: Real = momenta.iter().map(|l| l.abs()).sum();
        let error = (momenta.iter().sum::<Real>() - expected).abs() / scale;
        eprintln!("differential pushed at joint {k}: momenta {momenta:?}, error {error:e}");
        assert!(
            scale > 0.1 * TAU * time,
            "the bodies barely turn: {momenta:?}"
        );
        assert!(
            error <= sums(steps as Real * SUBSTEPS),
            "angular momentum off by {error:e}"
        );
    }
}

/// A position drive on one wheel carries a load on the other through the gear: at rest the
/// spring holds `n` times the load on the driver's side, `1 / n` of it on the driven side.
#[test]
fn e_a_drive_on_either_wheel_carries_the_load_on_the_other() {
    let (model, driver, driven) = gear_pair();
    let stiffness = 1000.0;
    let steps = 1440;
    for (held, loaded, load) in [(driver, driven, RATIO * TAU), (driven, driver, TAU / RATIO)] {
        let mut control = model.control();
        let d = dof(&model, held);
        control.joint_target_mode.host_mut().unwrap()[d] = JointTargetMode::Position as u32;
        control.joint_target_kp.host_mut().unwrap()[d] = stiffness;
        control.joint_target_kd.host_mut().unwrap()[d] = 0.1 * stiffness;
        control.joint_force.host_mut().unwrap()[dof(&model, loaded)] = TAU;
        let mut state = model.state().unwrap();
        run(&model, &control, &mut state, steps, DT, |_| {});
        let (q, v) = at(&model, &state, held);
        let expected = load / stiffness;
        let error = (q - expected).abs() / expected.abs();
        eprintln!("drive on {held:?}: angle {q}, expected {expected}, error {error:e}, rate {v:e}");
        assert!(
            error <= sums(steps as Real * SUBSTEPS),
            "held angle off by {error:e}"
        );
    }
}

/// A ball on a slide strikes a stud on one wheel of the pair with restitution one half. The
/// wheel answers with the inertia of both: angular momentum about the hinge, the other
/// wheel's scaled by the gear, is kept, and the ball leaves at half its closing speed.
#[test]
fn e_an_impact_on_either_wheel_meets_the_inertia_of_both() {
    let (arm, radius, speed, bounce) = (0.5, 0.1, 1.0, 0.5);
    for (struck, inertia) in [(0, I1 + RATIO * RATIO * I2), (1, I2 + I1 / (RATIO * RATIO))] {
        let mut b = ModelBuilder::new();
        b.set_world_gravity(WorldId(0), Vec3::ZERO);
        b.set_default_friction(0.0).unwrap();
        b.set_default_restitution(bounce).unwrap();
        let mut wheels = Vec::new();
        for (k, inertia) in [I1, I2].into_iter().enumerate() {
            b.begin_articulation();
            let at = Vec3::new(3.0 * k as Real, 0.0, 0.0);
            let body = spinner(&mut b, at, 1.0, inertia);
            if k == struck {
                let stud = Transform::from_translation(Vec3::new(arm, 0.0, 0.0));
                b.add_shape_sphere(body, radius, stud).unwrap();
            }
            wheels.push(hinge(&mut b, BodyId::NONE, body, at));
        }
        b.begin_articulation();
        let at_ball = Vec3::new(3.0 * struck as Real + arm, -2.0 * radius - 0.05, 0.0);
        let ball = spinner(&mut b, at_ball, 1.0, 0.01);
        b.add_shape_sphere(ball, radius, Transform::IDENTITY)
            .unwrap();
        let slide = b
            .add_joint_prismatic(
                BodyId::NONE,
                ball,
                Transform::from_translation(at_ball),
                Transform::IDENTITY,
                Vec3::Y,
            )
            .unwrap();
        b.add_equality_joint(wheels[1], wheels[0], linear(RATIO))
            .unwrap();
        let model = b.build().unwrap();
        let mut state = model.state().unwrap();
        state.joint_qd.host_mut().unwrap()[dof(&model, slide)] = speed;
        run(&model, &model.control(), &mut state, 48, DT, |_| {});
        let mass = model.body_mass.host().unwrap()[ball.index()];
        let (_, v) = at(&model, &state, slide);
        let (_, w) = at(&model, &state, wheels[struck]);
        let expected = mass * arm * speed * (1.0 + bounce) / (mass * arm * arm + inertia);
        let momentum = mass * arm * v + inertia * w;
        eprintln!(
            "wheel {struck} struck: {w} rad/s, expected {expected}, ball {v} m/s, momentum \
             {momentum} of {}",
            mass * arm * speed
        );
        assert!((w - expected).abs() <= 1e-9 * expected, "wheel rate {w}");
        assert!(
            (momentum - mass * arm * speed).abs() <= 1e-9 * mass * arm * speed,
            "momentum {momentum}"
        );
        assert!(
            (arm * w - v - bounce * speed).abs() <= 1e-9 * speed,
            "ball leaves at {v}"
        );
    }
}

const CAM: Real = 0.05;
const FOLLOWER: Real = 0.5;
/// Follower lift `0.05 θ² + 0.02 θ⁴` m over the cam angle.
const PROFILE: [Real; 5] = [0.0, 0.0, 0.05, 0.0, 0.02];

/// A cam on a world hinge lifting a follower on a vertical prismatic joint by `PROFILE`,
/// beside a wheel on a hinge of its own, the last body.
fn cam() -> (Model, JointId, JointId) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, -G, 0.0));
    let shaft = spinner(&mut b, Vec3::ZERO, 1.0, CAM);
    let cam = hinge(&mut b, BodyId::NONE, shaft, Vec3::ZERO);
    b.begin_articulation();
    let at = Vec3::new(0.3, 0.2, 0.0);
    let follower = spinner(&mut b, at, FOLLOWER, 0.01);
    let lift = b
        .add_joint_prismatic(
            BodyId::NONE,
            follower,
            Transform::from_translation(at),
            Transform::IDENTITY,
            Vec3::Y,
        )
        .unwrap();
    b.add_equality_joint(lift, cam, PROFILE).unwrap();
    b.begin_articulation();
    let at = Vec3::new(5.0, 0.0, 0.0);
    let wheel = spinner(&mut b, at, 1.0, I1);
    hinge(&mut b, BodyId::NONE, wheel, at);
    (b.build().unwrap(), cam, lift)
}

/// Largest energy error, over the swing energy, of the cam swinging from 1 rad for 20 s
/// under the follower's weight with world steps of `dt`.
fn cam_energy_error(dt: Real) -> Real {
    let (model, cam, _) = cam();
    let control = model.control();
    let mut state = model.state().unwrap();
    let coordinate = model.joint_coord_offset.host().unwrap()[cam.index()] as usize;
    state.joint_q.host_mut().unwrap()[coordinate] = 1.0;
    let follower = 1;
    let energy = |state: &State| {
        kinetic(&model, state) + FOLLOWER * G * state.body_q.host().unwrap()[follower].position.y
    };
    let swing = FOLLOWER * G * (PROFILE[2] + PROFILE[4]);
    let mut start = None;
    let mut worst: Real = 0.0;
    let steps = (20.0 / dt).round() as usize;
    run(&model, &control, &mut state, steps, dt, |state| {
        let e = energy(state);
        let first = *start.get_or_insert(e);
        worst = worst.max((e - first).abs() / swing);
    });
    worst
}

/// A frictionless cam with a quartic profile keeps its energy over a long run to an error
/// of first order in the step: halving the step halves it.
#[test]
fn f_a_quartic_cam_keeps_its_energy_to_first_order_in_the_step() {
    let errors: Vec<_> = [2.0 * DT, DT, 0.5 * DT]
        .into_iter()
        .map(cam_energy_error)
        .collect();
    let orders: Vec<_> = errors.windows(2).map(|e| (e[0] / e[1]).log2()).collect();
    eprintln!("cam energy errors {errors:?}, orders {orders:?}");
    for order in orders {
        assert!((order - 1.0).abs() <= 0.2, "energy error of order {order}");
    }
}

fn pendulum(position: Vec3) -> BodyDesc {
    BodyDesc {
        params: BodyParams::new()
            .with_mass(1.0)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(0.01)))
            .with_position(position),
        ..BodyDesc::default()
    }
}

/// Pendulums of unit arm swinging about world Z hinges spaced along Z.
fn pendulums(count: usize) -> (RigidScene, Vec<JointHandle>) {
    let mut scene = RigidScene::new().unwrap();
    let mut joints = Vec::new();
    for k in 0..count {
        let pivot = Vec3::Z * 2.0 * k as Real;
        let body = scene.insert_body(pendulum(pivot + Vec3::X)).unwrap();
        joints.push(
            scene
                .insert_joint(JointDesc {
                    parent: None,
                    child: body,
                    kind: JointType::Revolute,
                    frame_parent: Transform::from_translation(pivot),
                    frame_child: Transform::from_translation(-Vec3::X),
                    axis: Vec3::Z,
                })
                .unwrap(),
        );
    }
    (scene, joints)
}

fn joint_at(scene: &RigidScene, joint: JointHandle) -> (Real, Real) {
    let j = scene.joint_index(joint).unwrap().index();
    let model = scene.model();
    let coordinate = model.joint_coord_offset.host().unwrap()[j] as usize;
    let rate = model.joint_dof_offset.host().unwrap()[j] as usize;
    (
        scene.state().joint_q.host().unwrap()[coordinate],
        scene.state().joint_qd.host().unwrap()[rate],
    )
}

fn gear(driver: JointHandle, c: [Real; 5]) -> Option<JointEquality> {
    Some(JointEquality {
        driver,
        polycoef: c,
    })
}

/// The driven joint sits exactly on `c` of the driver, rate included.
fn assert_placed(scene: &RigidScene, driver: JointHandle, driven: JointHandle, c: [Real; 5]) {
    let (x, v) = joint_at(scene, driver);
    let (q, w) = joint_at(scene, driven);
    assert_eq!((q, w), (c[0] + c[1] * x, c[1] * v), "driver at {x}, {v}");
}

/// The largest rate a step of `dt` gives either pendulum of a geared pair from rest: unit
/// masses on unit arms take at most `m g L (1 + |n|)` through the gear on the driver's
/// inertia `m L² + 0.01`, the driven `|n|` times that.
fn kick(ratio: Real, dt: Real) -> Real {
    dt * G * (1.0 + ratio.abs()) / 1.01 * ratio.abs().max(1.0)
}

/// Coupling two swinging pendulums, and changing the gear while they run, puts the driven
/// one on its driver at once, rate included; the next step adds no more rate than gravity
/// can, where closing the gap over the step would add the gap over the step.
#[test]
fn g_a_coupling_set_while_running_places_its_joint_without_a_jolt() {
    let (scene, joints) = pendulums(2);
    let mut world = RigidWorld::from_scene(scene).unwrap();
    let dt = 0.01;
    for _ in 0..30 {
        world.step(dt).unwrap();
    }
    for c in [[0.5, -2.0, 0.0, 0.0, 0.0], [-0.3, 1.5, 0.0, 0.0, 0.0]] {
        world
            .scene
            .set_joint_equality(joints[1], gear(joints[0], c))
            .unwrap();
        assert_placed(&world.scene, joints[0], joints[1], c);
        let before = [
            joint_at(&world.scene, joints[0]).1,
            joint_at(&world.scene, joints[1]).1,
        ];
        world.step(dt).unwrap();
        let after = [
            joint_at(&world.scene, joints[0]).1,
            joint_at(&world.scene, joints[1]).1,
        ];
        let bound = kick(c[1], dt);
        for (a, b) in before.iter().zip(after) {
            assert!(
                (b - a).abs() <= bound,
                "rate jumped from {a} to {b}, over {bound}"
            );
        }
        for _ in 0..20 {
            world.step(dt).unwrap();
        }
    }
}

/// A coupling driven by a coupled joint is placed after its driver, whichever was inserted or set
/// first, and both hold while the chain swings and after a write to all three rates.
#[test]
fn g_a_chain_of_couplings_is_placed_in_order_and_held() {
    for order in [[0, 1, 2], [2, 1, 0]] {
        let (scene, joints) = pendulums(3);
        let joints = order.map(|k| joints[k]);
        let mut world = RigidWorld::from_scene(scene).unwrap();
        for _ in 0..10 {
            world.step(0.01).unwrap();
        }
        let (first, second) = ([0.2, -1.0, 0.0, 0.0, 0.0], [0.1, 0.5, 0.0, 0.0, 0.0]);
        world
            .scene
            .set_joint_equality(joints[2], gear(joints[1], second))
            .unwrap();
        world
            .scene
            .set_joint_equality(joints[1], gear(joints[0], first))
            .unwrap();
        assert_placed(&world.scene, joints[0], joints[1], first);
        assert_placed(&world.scene, joints[1], joints[2], second);
        for _ in 0..200 {
            world.step(0.01).unwrap();
            let [x, y, z] = joints.map(|joint| joint_at(&world.scene, joint).0);
            assert!((y - first[0] - first[1] * x).abs() <= 1e-12, "{x} {y}");
            assert!((z - second[0] - second[1] * y).abs() <= 1e-12, "{y} {z}");
        }
        assert!(joint_at(&world.scene, joints[0]).0.abs() > 0.1);
        world
            .scene
            .set_generalized_velocities_with_wake(&[0.7, 0.3, -0.4], true)
            .unwrap();
        assert_placed(&world.scene, joints[0], joints[1], first);
        assert_placed(&world.scene, joints[1], joints[2], second);
    }
}

/// A coupling whose driver chain leads back to its driven joint is refused and leaves the
/// scene as it was.
#[test]
fn g_a_coupling_that_closes_a_cycle_is_refused() {
    let (mut scene, joints) = pendulums(3);
    let c = linear(1.0);
    scene
        .set_joint_equality(joints[1], gear(joints[0], c))
        .unwrap();
    scene
        .set_joint_equality(joints[2], gear(joints[1], c))
        .unwrap();
    let revision = scene.revision();
    for driver in [joints[1], joints[2]] {
        let err = scene
            .set_joint_equality(joints[0], gear(driver, c))
            .unwrap_err();
        assert!(err.to_string().contains("cycle"), "{err}");
    }
    assert_eq!(scene.joint_equality(joints[0]), None);
    assert_eq!(scene.revision(), revision);
}

/// When written rates or coordinates give both joints values that contradict the coupling,
/// the driver keeps its own and the driven joint is placed on it.
#[test]
fn g_when_both_joints_are_written_the_driver_wins() {
    let (mut scene, joints) = pendulums(2);
    let c = [0.0, -2.0, 0.0, 0.0, 0.0];
    scene
        .set_joint_equality(joints[1], gear(joints[0], c))
        .unwrap();
    scene
        .set_generalized_velocities_with_wake(&[1.5, 0.25], true)
        .unwrap();
    assert_placed(&scene, joints[0], joints[1], c);
    assert_eq!(joint_at(&scene, joints[0]).1, 1.5);
    let mut state = scene.state().clone_host().unwrap();
    state
        .joint_q
        .host_mut()
        .unwrap()
        .copy_from_slice(&[0.4, 1.0]);
    state
        .joint_qd
        .host_mut()
        .unwrap()
        .copy_from_slice(&[-0.5, 2.0]);
    let control = scene.model().control();
    scene.import_state(None, &state, &control).unwrap();
    assert_placed(&scene, joints[0], joints[1], c);
    assert_eq!(joint_at(&scene, joints[0]), (0.4, -0.5));
}

/// Writing the velocity of a wheel beside the cam before every step, and editing the wheel
/// halfway, leaves the cam's coupling alone: it swings as it does without the writes.
#[test]
fn g_writes_to_another_body_leave_a_held_coupling_alone() {
    let (model, shaft, lift) = cam();
    let mut ends = Vec::new();
    for writes in [false, true] {
        let mut world = RigidWorld::from_model(&model).unwrap();
        let [cam, lift, wheel] = [shaft.index(), lift.index(), 2].map(|j| {
            let joint = world.scene.joints().map(|(id, _)| id).nth(j).unwrap();
            assert_eq!(world.scene.joint_index(joint).unwrap().index(), j);
            joint
        });
        let beside = world.scene.joint(wheel).unwrap().child;
        let turned = world.scene.joint(cam).unwrap().child;
        world
            .scene
            .set_body_pose(turned, Transform::from_rotation(Quat::from_rotation_z(1.0)))
            .unwrap();
        for k in 0..480 {
            if writes {
                let spin = Vec3::Z * (1.0 + 0.01 * k as Real);
                world
                    .scene
                    .set_body_velocity(beside, SpatialVector::new(Vec3::ZERO, spin))
                    .unwrap();
            }
            if writes && k == 240 {
                let before = [cam, lift].map(|j| joint_at(&world.scene, j));
                world
                    .scene
                    .insert_collider(ColliderDesc {
                        parent: Some(beside),
                        mass: ColliderMass::Mass(0.0),
                        ..ColliderDesc::new(ColliderGeometry::Ball { radius: 0.1 })
                    })
                    .unwrap();
                assert_eq!([cam, lift].map(|j| joint_at(&world.scene, j)), before);
            }
            world.step(DT).unwrap();
        }
        ends.push([cam, lift].map(|j| joint_at(&world.scene, j)));
    }
    let (quiet, written) = (ends[0], ends[1]);
    eprintln!("cam alone {quiet:?}, beside a written wheel {written:?}");
    assert!(quiet[0].1.abs() > 1e-3, "the cam stands still");
    for (a, b) in quiet.iter().zip(written) {
        assert!((a.0 - b.0).abs() <= 1e-10, "{a:?} against {b:?}");
        assert!((a.1 - b.1).abs() <= 1e-9, "{a:?} against {b:?}");
    }
}
