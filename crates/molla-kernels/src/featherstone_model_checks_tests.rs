use super::joint_shape_tests::{OPEN, articulations, chain};
use super::model_checks::{Compiled, ModelChecks};
use super::{JointShape, mixed_stop_capacity};
use molla_math::Real;
use molla_sim::{JointType, Model};

type Edit = fn(&mut Model);

/// A hinge and a six-dof joint with the given limits on its first turning axis.
fn hinge_and_d6(lower: Real, upper: Real) -> Model {
    let (mut low, mut high) = ([-OPEN; 6], [OPEN; 6]);
    (low[3], high[3]) = (lower, upper);
    chain(&[JointType::Revolute, JointType::D6], &[(1, &low, &high)])
}

/// DOF index of the limited axis of [`hinge_and_d6`].
const AXIS: usize = 4;

fn hinges() -> Model {
    chain(&[JointType::Revolute; 2], &[])
}

/// Passes `model` twice with a kernel built for it, then refuses it twice after `spoil`.
fn refused_after(name: &str, mut model: Model, spoil: Edit) {
    let kernel = Compiled {
        shape: JointShape::of(&model),
        mixed_stop_rows: mixed_stop_capacity(&model).unwrap(),
        external_bounds: false,
    };
    let mut checks = ModelChecks::default();
    for _ in 0..2 {
        checks.run(&model, kernel).unwrap();
    }
    spoil(&mut model);
    for _ in 0..2 {
        assert!(checks.run(&model, kernel).is_err(), "{name} passed");
    }
}

#[test]
fn a_change_of_every_array_is_checked_again() {
    refused_after("joint type", hinges(), |m| {
        m.joint_type.host_mut().unwrap()[1] = JointType::Free as u32;
    });
    refused_after("reversed joints", hinges(), |m| {
        m.joint_reversed.host_mut().unwrap()[1] = 2;
    });
    refused_after("joint compliance", hinges(), |m| {
        m.joint_compliance.host_mut().unwrap()[1].enabled = 1;
    });
    refused_after("dof offsets", hinges(), |m| {
        m.joint_dof_offset.host_mut().unwrap()[1] = 3;
    });
    refused_after("lower limits", hinge_and_d6(-1.0, 0.0), |m| {
        m.joint_limit_lower.host_mut().unwrap()[AXIS] = 0.0;
    });
    refused_after("upper limits", hinge_and_d6(-1.0, 0.0), |m| {
        m.joint_limit_upper.host_mut().unwrap()[AXIS] = -1.0;
    });
    refused_after("velocity limits", hinge_and_d6(-OPEN, OPEN), |m| {
        m.joint_velocity_limit.host_mut().unwrap()[1..7].fill(1.0);
    });
    let mut off = hinge_and_d6(0.0, 0.0);
    off.joint_enabled.host_mut().unwrap()[1] = 0;
    refused_after("enabled joints", off, |m| {
        m.joint_enabled.host_mut().unwrap()[1] = 1;
    });
    let mut attached = chain(&[JointType::D6], &[]);
    attached.joint_parent.host_mut().unwrap()[0] = 0;
    refused_after("parents", attached, |m| {
        m.joint_parent.host_mut().unwrap()[0] = -1;
    });
    let rooted = chain(&[JointType::D6, JointType::Revolute], &[]);
    refused_after("articulation starts", rooted, |m| {
        m.articulation_start.host_mut().unwrap()[1] = 1;
    });
}

#[test]
fn a_change_of_every_count_is_checked_again() {
    refused_after("joint count", hinges(), |m| m.joint_count += 1);
    refused_after("dof count", hinges(), |m| m.joint_dof_total += 1);
    let mut one = articulations(&[(&[JointType::D6], &[]), (&[JointType::Revolute], &[])]);
    one.articulation_count = 0;
    refused_after("articulation count", one, |m| m.articulation_count = 2);
}

#[test]
fn taking_the_joint_stops_back_is_checked_again() {
    let mut model = hinge_and_d6(-OPEN, OPEN);
    model.joint_velocity_limit.host_mut().unwrap()[1..7].fill(1.0);
    let mut kernel = Compiled {
        shape: JointShape::of(&model),
        mixed_stop_rows: 1,
        external_bounds: true,
    };
    let mut checks = ModelChecks::default();
    checks.run(&model, kernel).unwrap();
    kernel.external_bounds = false;
    assert!(checks.run(&model, kernel).is_err());
}

#[test]
fn another_model_is_checked_on_its_own() {
    let model = hinges();
    let kernel = Compiled {
        shape: JointShape::of(&model),
        mixed_stop_rows: 1,
        external_bounds: false,
    };
    let mut checks = ModelChecks::default();
    checks.run(&model, kernel).unwrap();
    let other = chain(&[JointType::Revolute, JointType::Free], &[]);
    assert!(checks.run(&other, kernel).is_err());
    checks.run(&model, kernel).unwrap();
}
