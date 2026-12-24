//! Actuator constants against closed forms: `acc0`, the muscle force scale and length ranges.

use molla_core::{BodyId, JointId, WorldId};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::{
    BodyParams, FixedTendon, GeneralActuator, GeneralActuatorBank, Model, ModelBuilder,
    MuscleCurve, Transmission,
};
use molla_solvers::{
    LengthRangeMode, LengthRangeOptions, actuator_acc0, actuator_length_range,
    compile_actuator_constants, set_actuator_constants,
};

const MASS: Real = 2.0;
const INERTIA: [Real; 3] = [0.3, 0.5, 0.7];
const ARMATURE: Real = 0.1;
const OFFSET: Real = 0.4;

fn body(b: &mut ModelBuilder) -> BodyId {
    b.add_body(
        BodyParams::new()
            .with_mass(MASS)
            .with_inertia(Mat3::from_diagonal(Vec3::from_array(INERTIA))),
    )
}

/// Hinge about Y through the COM (with armature), hinge about Y at `OFFSET` from the COM,
/// and a slide along X, each in its own articulation.
fn joints() -> (ModelBuilder, [JointId; 3]) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -9.81));
    let at = |x: Real| Transform::from_translation(Vec3::new(x, 0.0, 0.0));
    b.begin_articulation();
    let hub = body(&mut b);
    let hinge = b
        .add_joint_revolute(BodyId::NONE, hub, at(0.0), Transform::IDENTITY, Vec3::Y)
        .unwrap();
    b.set_joint_armature(hinge, &[ARMATURE]).unwrap();
    b.begin_articulation();
    let bob = body(&mut b);
    let pivot = Transform::from_translation(Vec3::new(0.0, 0.0, OFFSET));
    let pendulum = b
        .add_joint_revolute(BodyId::NONE, bob, at(2.0), pivot, Vec3::Y)
        .unwrap();
    b.begin_articulation();
    let cart = body(&mut b);
    let slide = b
        .add_joint_prismatic(BodyId::NONE, cart, at(4.0), Transform::IDENTITY, Vec3::X)
        .unwrap();
    (b, [hinge, pendulum, slide])
}

fn limited(lower: [Real; 3], upper: [Real; 3]) -> (Model, [JointId; 3]) {
    let (mut b, j) = joints();
    for k in 0..3 {
        b.set_joint_limits(j[k], &[lower[k]], &[upper[k]]).unwrap();
    }
    (b.build().unwrap(), j)
}

fn motor(name: &str, joint: JointId, gear: Real) -> GeneralActuator {
    GeneralActuator::motor(name, Transmission::Joint(joint)).with_gear(gear)
}

fn close(a: Real, b: Real, tol: Real) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn acc0_matches_hinge_slide_and_tendon_closed_forms() {
    let (mut b, j) = joints();
    let tendon = b
        .add_fixed_tendon(FixedTendon::new(
            "t",
            vec![(j[0], 1.5), (j[2], -0.5)],
            WorldId(0),
        ))
        .unwrap();
    let model = b.build().unwrap();
    let hinge = INERTIA[1] + ARMATURE;
    let pendulum = INERTIA[1] + MASS * OFFSET * OFFSET;
    let acc0 = |a: GeneralActuator| actuator_acc0(&model, &a).unwrap();
    assert!(close(acc0(motor("h", j[0], 1.0)), 1.0 / hinge, 1e-12));
    assert!(close(acc0(motor("h", j[0], -3.0)), 3.0 / hinge, 1e-12));
    assert!(close(acc0(motor("p", j[1], 2.0)), 2.0 / pendulum, 1e-12));
    assert!(close(acc0(motor("s", j[2], 0.5)), 0.5 / MASS, 1e-12));
    let both = ((1.5 / hinge).powi(2) + (0.5 / MASS).powi(2)).sqrt();
    let tendon = GeneralActuator::motor("t", Transmission::Tendon(tendon)).with_gear(2.0);
    assert!(close(acc0(tendon), 2.0 * both, 1e-12));
}

#[test]
fn muscle_force_is_scale_over_acc0() {
    let (mut model, j) = limited([-1.0, -1.0, -0.2], [1.0, 1.0, 0.3]);
    let muscle = GeneralActuator::muscle(
        "m",
        Transmission::Joint(j[0]),
        MuscleCurve::default(),
        [0.0, 0.0],
    );
    let state = model.state().unwrap();
    let mut control = model.control();
    let mut cold = GeneralActuatorBank::new(vec![muscle.clone()]);
    assert!(
        cold.apply(&model, &state, &[1.0], 0.01, &mut control)
            .is_err()
    );

    let opt = LengthRangeOptions {
        use_limit: true,
        ..LengthRangeOptions::default()
    };
    let mut actuators = vec![muscle];
    set_actuator_constants(&mut model, &mut actuators, &opt).unwrap();
    let m = &mut actuators[0];
    let hinge = INERTIA[1] + ARMATURE;
    assert!(close(m.acc0, 1.0 / hinge, 1e-12));
    assert_eq!(m.length_range, [-1.0, 1.0]);
    let optimum = -1.0 + 0.25 * 2.0 / 0.3;
    m.activation = 1.0;
    let peak = 200.0 * hinge;
    assert!(close(m.force(0.0, optimum, 0.0, 0.01), -peak, 1e-9));
    let fixed = GeneralActuator::muscle(
        "f",
        Transmission::Joint(j[0]),
        MuscleCurve::with_force(30.0),
        [-1.0, 1.0],
    );
    let mut fixed = GeneralActuator {
        activation: 1.0,
        acc0: m.acc0,
        ..fixed
    };
    assert!(close(fixed.force(0.0, optimum, 0.0, 0.01), -30.0, 1e-9));
    fixed.acc0 = 0.0;
    assert!(close(fixed.force(0.0, optimum, 0.0, 0.01), -30.0, 1e-9));
}

#[test]
fn length_range_copies_limits_scaled_by_the_gear() {
    let (mut model, j) = limited([-0.5, -1.0, -0.2], [0.8, 1.0, 0.3]);
    let opt = LengthRangeOptions {
        use_limit: true,
        ..LengthRangeOptions::default()
    };
    let mut range = |a: GeneralActuator| actuator_length_range(&mut model, &a, &opt).unwrap();
    assert_eq!(range(motor("h", j[0], 2.0)), [-1.0, 1.6]);
    assert_eq!(range(motor("h", j[0], -2.0)), [-1.6, 1.0]);
    assert_eq!(range(motor("s", j[2], 1.0)), [-0.2, 0.3]);
}

#[test]
fn simulated_length_range_reaches_the_limits() {
    let (mut model, j) = limited([-0.5, -1.0, -0.2], [0.8, 1.0, 0.3]);
    let gravity = model.gravity.host().unwrap().to_vec();
    let opt = LengthRangeOptions::default();
    let mut range = |a: GeneralActuator| actuator_length_range(&mut model, &a, &opt).unwrap();
    let cases = [
        (motor("h", j[0], 2.0), [-1.0, 1.6]),
        (motor("p", j[1], -1.0), [-1.0, 1.0]),
        (motor("s", j[2], 1.0), [-0.2, 0.3]),
    ];
    for (a, want) in cases {
        let name = a.name.clone();
        let got = range(a);
        let tol = 1e-9;
        assert!(
            close(got[0], want[0], tol) && close(got[1], want[1], tol),
            "{name}: {got:?} vs {want:?}"
        );
    }
    assert_eq!(model.gravity.host().unwrap(), gravity.as_slice());
}

#[test]
fn simulated_tendon_range_puts_every_joint_on_a_limit() {
    let (mut b, j) = joints();
    b.set_joint_limits(j[0], &[-0.5], &[0.8]).unwrap();
    b.set_joint_limits(j[2], &[-0.2], &[0.3]).unwrap();
    let tendon = b
        .add_fixed_tendon(FixedTendon::new(
            "t",
            vec![(j[0], 1.5), (j[2], -0.5)],
            WorldId(0),
        ))
        .unwrap();
    let mut model = b.build().unwrap();
    let a = GeneralActuator::motor("t", Transmission::Tendon(tendon));
    let got = actuator_length_range(&mut model, &a, &LengthRangeOptions::default()).unwrap();
    let want = [1.5 * -0.5 - 0.5 * 0.3, 1.5 * 0.8 - 0.5 * -0.2];
    let tol = 1e-9;
    assert!(
        close(got[0], want[0], tol) && close(got[1], want[1], tol),
        "{got:?} vs {want:?}"
    );
}

#[test]
fn unlimited_slide_does_not_converge() {
    let (b, j) = joints();
    let mut model = b.build().unwrap();
    let opt = LengthRangeOptions::default();
    assert!(actuator_length_range(&mut model, &motor("s", j[2], 1.0), &opt).is_err());
    let opt = LengthRangeOptions {
        use_limit: true,
        ..opt
    };
    assert!(actuator_length_range(&mut model, &motor("s", j[2], 1.0), &opt).is_err());
    let bad = LengthRangeOptions {
        interval: 20.0,
        ..opt
    };
    assert!(actuator_length_range(&mut model, &motor("s", j[2], 1.0), &bad).is_err());
}

#[test]
fn compiled_constants_follow_the_mode() {
    let (mut b, j) = joints();
    for k in [0, 2] {
        b.set_joint_limits(j[k], &[-0.2], &[0.3]).unwrap();
    }
    let curve = MuscleCurve::default();
    b.add_actuator(GeneralActuator::muscle(
        "auto",
        Transmission::Joint(j[0]),
        curve,
        [0.0, 0.0],
    ))
    .unwrap();
    b.add_actuator(GeneralActuator::muscle(
        "kept",
        Transmission::Joint(j[2]),
        curve,
        [-0.1, 0.1],
    ))
    .unwrap();
    b.add_actuator(motor("motor", j[2], 1.0)).unwrap();
    let mut model = b.build().unwrap();
    let opt = LengthRangeOptions {
        use_limit: true,
        ..LengthRangeOptions::default()
    };
    compile_actuator_constants(&mut model, &opt).unwrap();
    let a = model.actuators();
    assert_eq!(a[0].length_range, [-0.2, 0.3]);
    assert_eq!(a[1].length_range, [-0.1, 0.1]);
    assert_eq!(a[2].length_range, [0.0, 0.0]);
    assert!(close(a[2].acc0, 1.0 / MASS, 1e-12));

    let all = LengthRangeOptions {
        mode: LengthRangeMode::All,
        use_existing: false,
        ..opt
    };
    compile_actuator_constants(&mut model, &all).unwrap();
    let a = model.actuators();
    assert_eq!(a[1].length_range, [-0.2, 0.3]);
    assert_eq!(a[2].length_range, [-0.2, 0.3]);
    let none = LengthRangeOptions {
        mode: LengthRangeMode::None,
        ..all
    };
    let mut fresh = vec![motor("m", j[0], 1.0)];
    set_actuator_constants(&mut model, &mut fresh, &none).unwrap();
    assert_eq!(fresh[0].length_range, [0.0, 0.0]);

    let state = model.state().unwrap();
    let mut control = model.control();
    let mut bank = GeneralActuatorBank::from_model(&model);
    bank.apply(&model, &state, &[1.0, 1.0, 1.0], 0.01, &mut control)
        .unwrap();
}

#[test]
fn push_follows_accel_decay_and_force_cap() {
    let (mut model, j) = limited([-0.5, -1.0, -0.2], [0.8, 1.0, 0.3]);
    let hinge = motor("h", j[0], 1.0);
    let quick = LengthRangeOptions {
        total_time: 1.0,
        interval: 0.2,
        ..LengthRangeOptions::default()
    };
    let mut run = |opt: LengthRangeOptions| actuator_length_range(&mut model, &hinge, &opt);
    assert_eq!(run(quick).unwrap(), [-0.5, 0.8]);
    let slow = [
        LengthRangeOptions {
            accel: 0.5,
            ..quick
        },
        LengthRangeOptions {
            time_constant: 0.01,
            ..quick
        },
        LengthRangeOptions {
            max_force: 0.05,
            ..quick
        },
    ];
    for opt in slow {
        assert!(run(opt).is_err(), "{opt:?} converged");
    }
}

#[test]
fn acc0_of_a_site_on_a_free_body_uses_the_world_inertia() {
    let mut b = ModelBuilder::new();
    let turn = Quat::from_rotation_x(std::f64::consts::FRAC_PI_2);
    let free = b.add_body(
        BodyParams::new()
            .with_mass(MASS)
            .with_inertia(Mat3::from_diagonal(Vec3::from_array(INERTIA)))
            .with_pose(Transform::new(Vec3::new(0.0, 0.0, 1.0), turn)),
    );
    let site = b
        .add_site(
            "s",
            free,
            Transform::from_translation(Vec3::new(0.0, 0.3, 0.0)),
        )
        .unwrap();
    let model = b.build().unwrap();
    let push = GeneralActuator::motor(
        "push",
        Transmission::Site {
            site,
            ref_site: None,
        },
    );
    let want = ((1.0 / MASS).powi(2) + (0.3 / INERTIA[2]).powi(2)).sqrt();
    let got = actuator_acc0(&model, &push).unwrap();
    assert!(close(got, want, 1e-12), "{got} vs {want}");
}

#[test]
fn acc0_of_a_double_pendulum_uses_the_coupled_mass_matrix() {
    let (a1, l1, a2) = (0.3, 0.8, 0.5);
    let (m1, m2) = (MASS, 1.5);
    let (i1, i2) = (INERTIA[1], 0.2);
    let mut b = ModelBuilder::new();
    b.begin_articulation();
    let link = |b: &mut ModelBuilder, m: Real, i: Real| {
        b.add_body(
            BodyParams::new()
                .with_mass(m)
                .with_inertia(Mat3::from_diagonal(Vec3::new(i, i, i))),
        )
    };
    let up = |z: Real| Transform::from_translation(Vec3::new(0.0, 0.0, z));
    let upper = link(&mut b, m1, i1);
    let shoulder = b
        .add_joint_revolute(BodyId::NONE, upper, Transform::IDENTITY, up(a1), Vec3::Y)
        .unwrap();
    let lower = link(&mut b, m2, i2);
    let elbow = b
        .add_joint_revolute(upper, lower, up(a1 - l1), up(a2), Vec3::Y)
        .unwrap();
    let model = b.build().unwrap();
    let m11 = i1 + m1 * a1 * a1 + i2 + m2 * (l1 + a2) * (l1 + a2);
    let m12 = i2 + m2 * (a2 * a2 + l1 * a2);
    let m22 = i2 + m2 * a2 * a2;
    let det = m11 * m22 - m12 * m12;
    let want = [
        (m22 * m22 + m12 * m12).sqrt() / det,
        (m12 * m12 + m11 * m11).sqrt() / det,
    ];
    for (joint, want) in [shoulder, elbow].into_iter().zip(want) {
        let got = actuator_acc0(&model, &motor("m", joint, 1.0)).unwrap();
        assert!(close(got, want, 1e-10), "{got} vs {want}");
    }
}

#[test]
fn push_runs_without_gravity_damping_or_effort_limits() {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -9.81));
    b.begin_articulation();
    let lift = body(&mut b);
    let slide = b
        .add_joint_prismatic(
            BodyId::NONE,
            lift,
            Transform::IDENTITY,
            Transform::IDENTITY,
            Vec3::Z,
        )
        .unwrap();
    b.set_joint_limits(slide, &[-0.3], &[0.3]).unwrap();
    b.set_joint_friction(slide, &[1000.0]).unwrap();
    b.set_joint_effort_limit(slide, &[0.01]).unwrap();
    let mut model = b.build().unwrap();
    let friction = model.joint_friction.host().unwrap().to_vec();
    let effort = model.joint_effort_limit.host().unwrap().to_vec();
    let opt = LengthRangeOptions {
        accel: 5.0,
        ..LengthRangeOptions::default()
    };
    let range = actuator_length_range(&mut model, &motor("lift", slide, 1.0), &opt).unwrap();
    assert!(
        close(range[0], -0.3, 1e-9) && close(range[1], 0.3, 1e-9),
        "{range:?}"
    );
    assert_eq!(model.joint_friction.host().unwrap(), friction.as_slice());
    assert_eq!(model.joint_effort_limit.host().unwrap(), effort.as_slice());
}

#[test]
fn length_range_rejects_zero_span_and_copies_tendon_limits() {
    let (mut b, j) = joints();
    let tendon = b
        .add_fixed_tendon(
            FixedTendon::new("t", vec![(j[0], 1.0), (j[2], 1.0)], WorldId(0))
                .with_limits(-0.4, 0.6),
        )
        .unwrap();
    let cup = b.add_body(BodyParams::new().with_mass(1.0));
    let mut model = b.build().unwrap();
    let opt = LengthRangeOptions {
        use_limit: true,
        ..LengthRangeOptions::default()
    };
    let pull = GeneralActuator::motor("t", Transmission::Tendon(tendon)).with_gear(-2.0);
    assert_eq!(
        actuator_length_range(&mut model, &pull, &opt).unwrap(),
        [-1.2, 0.8]
    );
    let suction = GeneralActuator::adhesion("cup", cup, 5.0, 1.0);
    assert!(actuator_length_range(&mut model, &suction, &opt).is_err());
    assert_eq!(actuator_acc0(&model, &suction).unwrap(), 0.0);
}

#[test]
fn scaled_muscles_need_a_scale_and_acc0() {
    let (mut b, j) = joints();
    let flat = MuscleCurve {
        scale: 0.0,
        ..MuscleCurve::default()
    };
    let muscle =
        |c: MuscleCurve| GeneralActuator::muscle("m", Transmission::Joint(j[0]), c, [-1.0, 1.0]);
    assert!(b.add_actuator(muscle(flat)).is_ok());
    assert!(b.build().is_err());
    let (b, _) = joints();
    let model = b.build().unwrap();
    let state = model.state().unwrap();
    let mut control = model.control();
    let mut bank = GeneralActuatorBank::new(vec![muscle(MuscleCurve::default())]);
    assert!(
        bank.apply(&model, &state, &[1.0], 0.01, &mut control)
            .is_err()
    );
    bank.actuators[0].acc0 = 2.0;
    assert!(
        bank.apply(&model, &state, &[1.0], 0.01, &mut control)
            .is_ok()
    );
}
