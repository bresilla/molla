//! Soft loop joints on the GPU: edits between steps, force limits and unsolvable rows.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::joint_control::{JointAxes, JointAxis, JointMotor, JointSoftness};
use molla_sim::runtime::{BodyDesc, BodyHandle, JointDesc, JointHandle, RigidScene};
use molla_sim::{BodyParams, JointTargetMode, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use std::sync::Arc;

const STEP: Real = 1.0 / 60.0;

fn motor() -> JointMotor {
    JointMotor {
        mode: JointTargetMode::Position,
        target_position: 0.4,
        stiffness: 12.0,
        damping: 3.0,
        max_force: Real::INFINITY,
        ..Default::default()
    }
}

/// A 1 kg body on a slider, held by a soft loop joint with a motor along the same axis.
fn slider(motor: JointMotor) -> (RigidScene, BodyHandle, JointHandle) {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(Vec3::ZERO).unwrap();
    let body = scene
        .insert_body(BodyDesc {
            params: BodyParams::new(),
            additional_mass: Some(MassProperties {
                mass: 1.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY,
            }),
            ..Default::default()
        })
        .unwrap();
    let desc = |kind| JointDesc {
        parent: None,
        child: body,
        kind,
        axis: Vec3::X,
        frame_parent: Transform::IDENTITY,
        frame_child: Transform::IDENTITY,
    };
    scene.insert_joint(desc(JointType::Prismatic)).unwrap();
    let joint = scene
        .insert_loop_joint(
            desc(JointType::D6),
            JointSoftness {
                natural_frequency: 0.5,
                damping_ratio: 0.6,
            },
        )
        .unwrap();
    scene
        .set_joint_locked_axes(joint, JointAxes::NONE.with(JointAxis::LinX))
        .unwrap();
    scene
        .set_joint_motor(joint, JointAxis::LinX, motor)
        .unwrap();
    (scene, body, joint)
}

fn world(engine: &Arc<Engine>, scene: RigidScene) -> RigidWorld {
    let mut world = RigidWorld::from_scene_gpu(scene, engine.clone()).unwrap();
    world.solver.substeps = 1;
    world
}

/// An edit of a running world must act like the same edit made before the world was built.
fn edit_reaches_the_card(edit: impl Fn(&mut RigidScene, JointHandle)) {
    let engine = Arc::new(Engine::new_gpu().unwrap());
    let (scene, body, joint) = slider(motor());
    let mut live = world(&engine, scene);
    for _ in 0..5 {
        live.step(STEP).unwrap();
    }
    let mut unedited = world(&engine, live.scene.fork().unwrap());
    let mut scene = live.scene.fork().unwrap();
    edit(&mut scene, joint);
    let mut rebuilt = world(&engine, scene);
    edit(&mut live.scene, joint);
    for _ in 0..3 {
        for world in [&mut live, &mut unedited, &mut rebuilt] {
            world.step(STEP).unwrap();
        }
    }
    let rate = |world: &RigidWorld| world.scene.body_velocity(body).unwrap().linear.x;
    let (live, unedited, rebuilt) = (rate(&live), rate(&unedited), rate(&rebuilt));
    assert!(
        (rebuilt - unedited).abs() > 1e-3,
        "the edit has no effect: {rebuilt} and {unedited}"
    );
    assert!(
        (live - rebuilt).abs() < 1e-5,
        "running world {live}, rebuilt world {rebuilt}, without the edit {unedited}"
    );
}

#[test]
#[ignore = "requires GPU"]
fn a_softness_edit_reaches_the_card() {
    edit_reaches_the_card(|scene, joint| {
        let softness = JointSoftness {
            natural_frequency: 3.0,
            damping_ratio: 1.2,
        };
        scene.set_joint_softness(joint, Some(softness)).unwrap();
    });
}

#[test]
#[ignore = "requires GPU"]
fn a_motor_target_edit_reaches_the_card() {
    edit_reaches_the_card(|scene, joint| {
        let edited = JointMotor {
            target_position: -0.2,
            ..motor()
        };
        scene
            .set_joint_motor(joint, JointAxis::LinX, edited)
            .unwrap();
    });
}

/// A limit of zero switches the motor off, so no row stops at a bound in between.
#[test]
#[ignore = "requires GPU"]
fn a_motor_limit_edit_reaches_the_card() {
    edit_reaches_the_card(|scene, joint| {
        let edited = JointMotor {
            max_force: 0.0,
            ..motor()
        };
        scene
            .set_joint_motor(joint, JointAxis::LinX, edited)
            .unwrap();
    });
}

#[test]
#[ignore = "requires GPU"]
fn a_brake_edit_reaches_the_card() {
    edit_reaches_the_card(|scene, joint| {
        scene.set_joint_brake(joint, JointAxis::LinX, 8.0).unwrap();
    });
}
