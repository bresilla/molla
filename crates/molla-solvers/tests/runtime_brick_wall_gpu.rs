#![cfg(feature = "gpu")]
//! The gallery brick wall on the GPU under the default contact material: the
//! standing wall may gain no more kinetic energy than gravity does work on it.

use molla_compute::Engine;
use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry};
use molla_sim::runtime::{JointDesc, RigidScene};
use molla_sim::{BodyParams, JointTargetMode, JointType, MassProperties};
use molla_solvers::rigid_world::{GpuContactCapacity, RigidWorld};
use std::sync::Arc;

const BRICK: Vec3 = Vec3::new(0.075, 0.075, 0.15);
const COLUMNS: usize = 8;
const LAYERS: usize = 7;
const BRICK_DENSITY: Real = 600.0;
const BALL_RADIUS: Real = 0.3;
const BALL_MASS: Real = 60.0;
const PIVOT: Vec3 = Vec3::new(-0.31, 4.0, 0.0);
const RELEASE_ANGLE: Real = 1.05;
/// Frame step of the gallery, split into eight steps of eight substeps.
const FRAME: Real = 1.0 / 30.0;
const SUBSTEPS: usize = 8;
const FRAMES: usize = 8;
/// Half an ulp of f32 relative to the value.
const HALF_ULP: Real = 1.0 / (1u64 << 24) as Real;

fn body(scene: &mut RigidScene, at: Vec3, mass: Real, inertia: Vec3) -> BodyHandle {
    scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(at)),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(inertia),
            }),
            ..Default::default()
        })
        .unwrap()
}

fn collider(scene: &mut RigidScene, parent: BodyHandle, geometry: ColliderGeometry, mu: Real) {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(parent);
    desc.friction = mu;
    scene.insert_collider(desc).unwrap();
}

/// The brick_wall gallery scene with its ball held at the release angle.
fn wall() -> (RigidScene, Vec<BodyHandle>) {
    let mut scene = RigidScene::new().unwrap();
    let ground = scene
        .insert_body(BodyDesc {
            kind: BodyKind::Fixed,
            params: BodyParams::new().with_pose(Transform::from_translation(-Vec3::Y * 0.5)),
            ..Default::default()
        })
        .unwrap();
    let slab = ColliderGeometry::Cuboid {
        half_extents: Vec3::new(60.0, 0.5, 60.0),
    };
    collider(&mut scene, ground, slab, 0.7);
    let mass = BRICK_DENSITY * 8.0 * BRICK.x * BRICK.y * BRICK.z;
    let s = BRICK * 2.0;
    let inertia = Vec3::new(
        s.y * s.y + s.z * s.z,
        s.x * s.x + s.z * s.z,
        s.x * s.x + s.y * s.y,
    ) * (mass / 12.0);
    let mut bricks = Vec::new();
    for layer in 0..LAYERS {
        let shift = if layer % 2 == 0 { 0.0 } else { 0.5 };
        let count = if layer % 2 == 0 { COLUMNS } else { COLUMNS - 1 };
        for i in 0..count {
            let z = (i as Real + shift - (COLUMNS - 1) as Real * 0.5) * (2.0 * BRICK.z + 0.004);
            let at = Vec3::new(BRICK.x, BRICK.y + layer as Real * 2.0 * BRICK.y, z);
            let b = body(&mut scene, at, mass, inertia);
            let geometry = ColliderGeometry::Cuboid {
                half_extents: BRICK,
            };
            collider(&mut scene, b, geometry, 0.7);
            bricks.push(b);
        }
    }
    let length = PIVOT.y - (LAYERS as Real * BRICK.y);
    let at = PIVOT + Vec3::new(-RELEASE_ANGLE.sin(), -RELEASE_ANGLE.cos(), 0.0) * length;
    let ball = body(
        &mut scene,
        at,
        BALL_MASS,
        Vec3::splat(0.4 * BALL_MASS * BALL_RADIUS * BALL_RADIUS),
    );
    let geometry = ColliderGeometry::Ball {
        radius: BALL_RADIUS,
    };
    collider(&mut scene, ball, geometry, 0.4);
    let anchor = Transform::from_translation(PIVOT);
    let swing = scene
        .insert_joint(JointDesc {
            parent: None,
            child: ball,
            kind: JointType::Revolute,
            frame_parent: anchor,
            frame_child: Transform::from_translation(at).inverse().compose(&anchor),
            axis: Vec3::Z,
        })
        .unwrap();
    scene
        .set_joint_motor(
            swing,
            JointAxis::AngX,
            JointMotor {
                mode: JointTargetMode::Position,
                target_position: 0.0,
                stiffness: 2.0e5,
                damping: 2.0e4,
                ..Default::default()
            },
        )
        .unwrap();
    (scene, bricks)
}

#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn the_standing_brick_wall_gains_no_energy_beyond_gravity_work_on_gpu() {
    let engine = Arc::new(Engine::new_gpu().unwrap());
    let (scene, bricks) = wall();
    let capacity = GpuContactCapacity {
        pairs: 512,
        contacts_per_island: 512,
    };
    let mut world =
        RigidWorld::from_scene_gpu_with_contact_capacity(scene, engine, capacity).unwrap();
    world.solver.substeps = SUBSTEPS;
    let gravity = world.scene.gravity();
    let start: Vec<_> = bricks
        .iter()
        .map(|&b| world.scene.body_world_com(b).unwrap())
        .collect();
    let mut peak_speed = 0.0_f64;
    let mut peak_drift = 0.0_f64;
    let clock = std::time::Instant::now();
    for frame in 0..FRAMES {
        for _ in 0..SUBSTEPS {
            world.step(FRAME / SUBSTEPS as Real).unwrap();
        }
        let mut kinetic = 0.0;
        let mut work = 0.0;
        let mut rounding = 0.0;
        for (&b, &origin) in bricks.iter().zip(&start) {
            let mass = world.scene.body_mass_properties(b).unwrap();
            let v = world.scene.body_velocity(b).unwrap();
            let pose = world.scene.body_pose(b).unwrap();
            let r = Mat3::from_quat(pose.rotation);
            let com = world.scene.body_world_com(b).unwrap();
            kinetic += 0.5 * mass.mass * v.linear.length_squared()
                + 0.5 * v.angular.dot(r * mass.inertia * r.transpose() * v.angular);
            work += mass.mass * gravity.dot(com - origin);
            rounding +=
                mass.mass * gravity.length() * (com.abs() + origin.abs()).length() * HALF_ULP;
            peak_speed = peak_speed.max(v.linear.length());
            peak_drift = peak_drift.max((com - origin).length());
        }
        let bound = work + rounding + kinetic * 2.0 * HALF_ULP;
        assert!(
            kinetic <= bound,
            "frame {frame}: kinetic {kinetic} J > gravity work {bound} J"
        );
    }
    eprintln!(
        "gpu brick wall: {:.3} s standing, peak brick speed {peak_speed:e} m/s, peak drift {:e} mm, wall {:.1} s",
        FRAMES as Real * FRAME,
        peak_drift * 1e3,
        clock.elapsed().as_secs_f64()
    );
    eprintln!(
        "gpu brick wall friction polish: {:?}",
        world.gpu_friction_polish().unwrap().unwrap()
    );
}
