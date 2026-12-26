#![cfg(feature = "gpu")]
//! A ball striking a link on a world ball joint on the GPU, without gravity,
//! under the default contact material: no contact may raise the kinetic energy.

use molla_compute::Engine;
use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc, RigidScene,
};
use molla_sim::{BodyParams, ColliderMass, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use std::sync::Arc;

const DT: Real = 0.01;
const STEPS: usize = 100;
/// Relative error of a kinetic energy summed from f32 rates rounded to half
/// an ulp: each squared rate carries at most 2^-23, so a comparison of two
/// energies carries at most 2^-22.
const ROUNDING: Real = 1.0 / (1u64 << 22) as Real;

fn kinetic(world: &RigidWorld, body: BodyHandle) -> Real {
    let mass = world.scene.body_mass_properties(body).unwrap();
    let v = world.scene.body_velocity(body).unwrap();
    let r = Mat3::from_quat(world.scene.body_pose(body).unwrap().rotation);
    0.5 * mass.mass * v.linear.length_squared()
        + 0.5 * v.angular.dot(r * mass.inertia * r.transpose() * v.angular)
}

/// A 1 kg link with its bob 1 m below a world ball joint and a 1 kg ball
/// approaching the bob along the x-z diagonal at 2 m/s; `limited` bounds the
/// joint's z rotation to 0.3 rad.
fn strike(limited: bool, engine: Arc<Engine>) -> (RigidWorld, [BodyHandle; 2]) {
    let bob = Vec3::new(0.0, -1.0, 0.0);
    let direction = Vec3::new(1.0, 0.0, 1.0).normalize();
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(Vec3::ZERO).unwrap();
    let link = scene
        .insert_body(BodyDesc {
            params: BodyParams::new(),
            additional_mass: Some(MassProperties {
                mass: 1.0,
                local_com: bob,
                inertia: Mat3::from_diagonal(Vec3::new(0.01, 0.013, 0.007)),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut collider = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.1 });
    collider.parent = Some(link);
    collider.mass = ColliderMass::Mass(0.0);
    collider.pose = Transform::from_translation(bob);
    scene.insert_collider(collider).unwrap();
    let joint = scene
        .insert_joint(JointDesc {
            parent: None,
            child: link,
            kind: JointType::Ball,
            axis: Vec3::X,
            frame_parent: Transform::IDENTITY,
            frame_child: Transform::IDENTITY,
        })
        .unwrap();
    if limited {
        scene
            .set_joint_limits(joint, JointAxis::AngZ, Some([-0.3, 0.3]))
            .unwrap();
    }
    let shot = scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(bob - direction * 0.25),
            velocity: SpatialVector::new(direction * 2.0, Vec3::ZERO),
            additional_mass: Some(MassProperties {
                mass: 1.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY * 0.004,
            }),
            ..Default::default()
        })
        .unwrap();
    let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.1 });
    ball.parent = Some(shot);
    ball.mass = ColliderMass::Mass(0.0);
    scene.insert_collider(ball).unwrap();
    let mut world = RigidWorld::from_scene_gpu(scene, engine).unwrap();
    world.solver.substeps = 1;
    (world, [link, shot])
}

/// Kinetic energy before and after each contact: a run of steps ending with
/// the balls overlapping, through the first step that ends apart.
fn contacts(limited: bool, engine: Arc<Engine>) -> Vec<[Real; 2]> {
    let (mut world, bodies) = strike(limited, engine);
    let total = |world: &RigidWorld| bodies.iter().map(|&b| kinetic(world, b)).sum::<Real>();
    let gap = |world: &RigidWorld| {
        let bob = world.scene.body_pose(bodies[0]).unwrap();
        let shot = world.scene.body_pose(bodies[1]).unwrap().position;
        (shot - bob.transform_point(Vec3::new(0.0, -1.0, 0.0))).length() - 0.2
    };
    let mut events = Vec::new();
    let mut open = None;
    let mut before = total(&world);
    for _ in 0..STEPS {
        world.step(DT).unwrap();
        let after = total(&world);
        match (open, gap(&world) <= 0.0) {
            (None, true) => open = Some(before),
            (Some(start), false) => {
                events.push([start, after]);
                open = None;
            }
            _ => {}
        }
        before = after;
    }
    eprintln!("gpu limited {limited}: kinetic energy around contacts {events:?}");
    events
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn a_ball_striking_a_limited_link_never_gains_energy_on_gpu() {
    let events = contacts(true, Arc::new(Engine::new_gpu().unwrap()));
    assert!(events.len() >= 2, "{events:?}");
    for [before, after] in events {
        assert!(after <= before * (1.0 + ROUNDING), "{before} -> {after}");
    }
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn a_ball_striking_a_free_link_never_gains_energy_on_gpu() {
    let events = contacts(false, Arc::new(Engine::new_gpu().unwrap()));
    assert!(!events.is_empty(), "{events:?}");
    for [before, after] in events {
        assert!(after <= before * (1.0 + ROUNDING), "{before} -> {after}");
    }
}
