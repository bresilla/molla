use super::*;
use molla_math::{Mat3, Vec3};
use molla_sim::runtime::{BodyDesc, JointBreakLimits, JointDesc};
use molla_sim::{JointType, MassProperties};

/// Every substep finishes on the device before the next dispatch, so each dispatch can read
/// the stop the break in the first substep has left.
#[test]
#[ignore = "requires GPU through make test-gpu"]
fn break_stop_read_before_the_next_substep_is_not_a_fault() {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(-Vec3::Y * 10.0).unwrap();
    let child = scene
        .insert_body(BodyDesc {
            additional_mass: Some(MassProperties {
                mass: 2.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY,
            }),
            ..Default::default()
        })
        .unwrap();
    let joint = scene
        .insert_joint(JointDesc {
            parent: None,
            child,
            kind: JointType::Fixed,
            axis: Vec3::Z,
            frame_parent: molla_math::Transform::IDENTITY,
            frame_child: molla_math::Transform::IDENTITY,
        })
        .unwrap();
    scene
        .set_joint_break_limits(
            joint,
            JointBreakLimits {
                force: Some(20.0),
                torque: None,
            },
        )
        .unwrap();
    let engine = Arc::new(Engine::new_gpu().unwrap());
    let mut world = RigidWorld::from_scene_gpu(scene, engine).unwrap();
    world.solver.substeps = 8;
    world.gpu.as_mut().unwrap().wait_after_substep = true;
    world.step(0.04).unwrap();
    assert!(world.scene.joint_broken(joint).unwrap());
    assert_eq!(world.joint_break_events()[0].sample.substep, 0);
    world.step(0.04).unwrap();
}
