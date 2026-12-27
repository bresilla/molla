//! Friction of contacts that share a group with a joint stop, or a scene with one.

#[path = "support/drag_arm.rs"]
mod drag_arm;

use drag_arm::{DragArm, body, collider, ground};
use molla_math::{Real, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{ColliderGeometry, JointDesc, RigidScene};
use molla_sim::{JointTargetMode, JointType};
use molla_solvers::rigid_world::RigidWorld;

const DT: Real = 1.0 / 240.0;

/// The ball's friction raises its own normal force. A friction limit taken once from a solve
/// without friction brakes 1.9 % too little beside the stop.
#[test]
fn friction_follows_the_load_it_adds_with_and_without_a_joint_stop() {
    for stopped in [false, true] {
        let arm = DragArm::new(stopped);
        let mut world = RigidWorld::from_scene(arm.scene.fork().unwrap()).unwrap();
        let error = arm.braking_error(&mut world, 240, DT);
        eprintln!("stopped {stopped}: off by {error:e}");
        assert!(error <= 1e-6, "stopped {stopped}: braking off by {error:e}");
        assert_eq!(world.row_stats().unsettled_caps, 0);
    }
}

/// A box that slides, turns and comes to rest, and an arm a motor swings round on the ground,
/// beside a hinged arm they never meet.
fn sliding_box(limits: Option<[Real; 2]>) -> Vec<u64> {
    let mut scene = RigidScene::new().unwrap();
    ground(&mut scene);
    let half_extents = Vec3::new(0.2, 0.1, 0.15);
    let slider = body(&mut scene, Vec3::Y * half_extents.y, 1.0);
    let shape = ColliderGeometry::Cuboid { half_extents };
    scene
        .insert_collider(collider(Some(slider), shape, Vec3::ZERO))
        .unwrap();
    let axle = Vec3::new(5.0, 0.0999, 0.0);
    let sweeper = body(&mut scene, axle + Vec3::X, 1.0);
    let ball = ColliderGeometry::Ball { radius: 0.1 };
    scene
        .insert_collider(collider(Some(sweeper), ball, Vec3::ZERO))
        .unwrap();
    let turn = scene
        .insert_joint(JointDesc {
            parent: None,
            child: sweeper,
            kind: JointType::Revolute,
            axis: Vec3::Y,
            frame_parent: Transform::from_translation(axle),
            frame_child: Transform::from_translation(-Vec3::X),
        })
        .unwrap();
    let motor = JointMotor {
        mode: JointTargetMode::Velocity,
        target_velocity: 1.0,
        damping: 50.0,
        ..Default::default()
    };
    scene.set_joint_motor(turn, JointAxis::AngX, motor).unwrap();
    let post = Vec3::new(0.0, 5.0, 5.0);
    let swing = body(&mut scene, post + Vec3::X * 0.5, 1.0);
    let hinge = scene
        .insert_joint(JointDesc {
            parent: None,
            child: swing,
            kind: JointType::Revolute,
            axis: Vec3::Z,
            frame_parent: Transform::from_translation(post),
            frame_child: Transform::from_translation(Vec3::X * -0.5),
        })
        .unwrap();
    scene
        .set_joint_limits(hinge, JointAxis::AngX, limits)
        .unwrap();
    let velocity = SpatialVector::new(Vec3::new(1.5, 0.0, 0.4), Vec3::Y * 3.0);
    scene.set_body_velocity(slider, velocity).unwrap();
    let mut world = RigidWorld::from_scene(scene).unwrap();
    let mut bits = Vec::new();
    for _ in 0..240 {
        world.step(DT).unwrap();
        for body in [slider, sweeper] {
            let pose = world.scene.body_pose(body).unwrap();
            let rate = world.scene.body_velocity(body).unwrap();
            for v in [pose.position, rate.linear, rate.angular] {
                bits.extend(v.to_array().map(Real::to_bits));
            }
            bits.extend(pose.rotation.to_array().map(Real::to_bits));
        }
        for pair in world.contact_pairs() {
            for point in pair.points {
                bits.extend(point.force_on_b.to_array().map(Real::to_bits));
            }
        }
    }
    bits
}

#[test]
fn a_joint_stop_elsewhere_leaves_loose_and_driven_bodies_bit_for_bit_alone() {
    let free = sliding_box(None);
    let limited = sliding_box(Some([-1.0, 1.0]));
    let first = free.iter().zip(&limited).position(|(a, b)| a != b);
    assert_eq!(free.len(), limited.len());
    assert_eq!(first, None, "first value that differs of {}", free.len());
}
