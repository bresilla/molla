use super::{
    FeatherstoneExecution, kernel_configuration, program_source, quaternion_joints, shape_key,
};
use molla_core::BodyId;
use molla_math::{Transform, Vec3};
use molla_sim::{BodyParams, JointType, Model, ModelBuilder};

fn chain(kinds: &[JointType]) -> Model {
    let mut builder = ModelBuilder::new();
    let mut parent = BodyId::NONE;
    for &kind in kinds {
        let body = builder.add_body(BodyParams::new());
        let (xp, xc) = (Transform::IDENTITY, Transform::from_translation(Vec3::Y));
        match kind {
            JointType::Revolute => builder.add_joint_revolute(parent, body, xp, xc, Vec3::Z),
            JointType::Prismatic => builder.add_joint_prismatic(parent, body, xp, xc, Vec3::X),
            JointType::Fixed => builder.add_joint_fixed(parent, body, xp, xc),
            JointType::Ball => builder.add_joint_ball(parent, body, xp, xc),
            JointType::D6 => builder.add_joint_d6(parent, body, xp, xc),
            JointType::Free => builder.add_joint_free(parent, body, xp, xc),
            JointType::Distance => builder.add_joint_distance(parent, body, xp, xc),
            _ => unreachable!(),
        }
        .unwrap();
        parent = body;
    }
    builder.build().unwrap()
}

fn with_one(kind: JointType, at: usize) -> Model {
    let mut kinds = vec![JointType::Revolute; 32];
    kinds[at] = kind;
    chain(&kinds)
}

#[test]
fn revolute_and_prismatic_chains_select_the_slim_module() {
    let mut kinds = vec![JointType::Revolute; 32];
    kinds[7] = JointType::Prismatic;
    kinds[9] = JointType::Fixed;
    for model in [chain(&[JointType::Revolute; 32]), chain(&kinds)] {
        assert!(!quaternion_joints(&model));
        let (offsets, rows) = kernel_configuration(&model);
        let source = program_source(
            super::articulation_scratch_capacity(&offsets),
            rows,
            false,
            false,
        );
        assert_eq!(
            source
                .matches("const QUATERNION_JOINTS: bool = false;")
                .count(),
            1
        );
        assert!(!source.contains("const QUATERNION_JOINTS: bool = true;"));
    }
}

#[test]
fn one_ball_d6_free_or_distance_joint_selects_the_full_module() {
    for (kind, at) in [
        (JointType::Ball, 15),
        (JointType::D6, 31),
        (JointType::Free, 0),
        (JointType::Distance, 20),
    ] {
        let model = with_one(kind, at);
        assert!(quaternion_joints(&model), "{kind:?}");
        let (offsets, rows) = kernel_configuration(&model);
        let source = program_source(
            super::articulation_scratch_capacity(&offsets),
            rows,
            true,
            true,
        );
        assert_eq!(
            source
                .matches("const QUATERNION_JOINTS: bool = true;")
                .count(),
            1
        );
    }
}

#[test]
fn program_cache_key_separates_slim_and_full_modules() {
    for execution in [
        FeatherstoneExecution::Generic,
        FeatherstoneExecution::ExperimentalJointTypes,
    ] {
        for joints in [1, 4, 32] {
            assert_ne!(
                shape_key(joints, 1, false, execution),
                shape_key(joints, 1, true, execution)
            );
            assert_ne!(
                shape_key(joints, 1, false, execution),
                shape_key(joints, 2, false, execution)
            );
        }
    }
    for (joints, execution) in [
        (33, FeatherstoneExecution::Generic),
        (4, FeatherstoneExecution::FlatScratch),
    ] {
        assert_eq!(
            shape_key(joints, 1, false, execution),
            shape_key(joints, 7, true, execution)
        );
    }
}
