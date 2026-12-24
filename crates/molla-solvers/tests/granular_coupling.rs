#![cfg(feature = "gpu")]
//! Rigid-world bodies on a `molla-granular` sand bed through `GranularCoupling`:
//! a resting box carries its weight, and a cart with four motor-driven wheels on
//! revolute joints drives across the bed.
//!
//! Run with `make test-granular-coupling`.

use molla_granular::{ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId};
use molla_math::{Mat3, Quat, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{BodyDesc, BodyHandle, JointDesc};
use molla_sim::{BodyParams, JointTargetMode, JointType, MassProperties};
use molla_solvers::granular_coupling::{GranularCoupling, GranularLink};
use molla_solvers::rigid_world::RigidWorld;

const FRAME: f64 = 1.0 / 60.0;
const EXCHANGES: u32 = 8;
const CELL: f64 = 0.005;

/// Settled sand bed `depth` deep over `[0, size.x] x [0, size.z]`, and its top grain height.
fn bed(
    engine: &molla_compute::Engine,
    size: [f32; 3],
    depth: f32,
    cell: f32,
) -> (GranularWorld, f64) {
    let mut cfg = GranularConfig::new([0.0; 3], size);
    cfg.cell_size = cell;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 20;
    let mut sand = GranularWorld::new(engine, cfg, GranularMaterial::dry_sand()).unwrap();
    sand.spawn_box(
        [0.0; 3],
        [size[0], depth, size[2]],
        MaterialId(0),
        0,
        [0.0; 3],
    )
    .unwrap();
    for _ in 0..18 {
        sand.step(FRAME as f32).unwrap();
    }
    let mut tops: Vec<f32> = sand
        .read_positions()
        .unwrap()
        .iter()
        .map(|p| p[1])
        .collect();
    tops.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let n = tops.len() / 100;
    let surface = tops[..n].iter().sum::<f32>() / n as f32;
    (sand, f64::from(surface))
}

fn body(rigid: &mut RigidWorld, at: Vec3, mass: f64, inertia: Vec3) -> BodyHandle {
    rigid
        .scene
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

fn box_inertia(mass: f64, half: Vec3) -> Vec3 {
    let s = half * half * 4.0;
    Vec3::new(s.y + s.z, s.x + s.z, s.x + s.y) * (mass / 12.0)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn resting_rigid_box_carries_its_weight() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let (mut sand, surface) = bed(&engine, [0.3, 0.25, 0.3], 0.05, CELL as f32);
    let mut rigid = RigidWorld::new().unwrap();
    let half = Vec3::new(0.05, 0.025, 0.05);
    let mass = 2000.0 * 8.0 * half.x * half.y * half.z;
    let at = Vec3::new(0.15, surface + half.y + 0.002, 0.15);
    let id = body(&mut rigid, at, mass, box_inertia(mass, half));
    let shape = ColliderShape::Box {
        half_extents: [half.x as f32, half.y as f32, half.z as f32],
    };
    let link = GranularLink::new(id, shape).with_friction(0.5);
    let mut coupling = GranularCoupling::new(&rigid, &mut sand, vec![link], EXCHANGES).unwrap();
    let weight = mass * 9.81;
    let (mut load, mut heights) = (0.0, Vec::new());
    for frame in 0..60 {
        coupling.step(&mut rigid, &mut sand, FRAME).unwrap();
        if frame >= 40 {
            load += coupling.load(0).unwrap().force.y / 20.0;
            heights.push(rigid.scene.body_pose(id).unwrap().position.y);
        }
    }
    let velocity = rigid.scene.body_velocity(id).unwrap().linear;
    let swing = heights.iter().fold(f64::MIN, |a, &b| a.max(b))
        - heights.iter().fold(f64::MAX, |a, &b| a.min(b));
    let sinkage = surface - (heights[heights.len() - 1] - half.y);
    println!(
        "box {mass:.3} kg, weight {weight:.3} N: sand load {load:.3} N ({:+.2}%), sinkage {:.2} mm, swing {:.3} mm, speed {:.2e} m/s",
        100.0 * (load / weight - 1.0),
        1e3 * sinkage,
        1e3 * swing,
        velocity.length()
    );
    assert!(
        (load / weight - 1.0).abs() < 0.03,
        "sand carries {load} N of {weight} N"
    );
    assert!(swing < 5e-4, "box swings {swing} m");
    assert!(velocity.length() < 5e-3, "box still moves at {velocity}");
    assert!(sinkage.abs() < 0.5 * CELL, "box sank {sinkage} m");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn motor_driven_cart_drives_across_sand() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let (mut sand, surface) = bed(&engine, [0.7, 0.25, 0.3], 0.04, 0.006);
    let mut rigid = RigidWorld::new().unwrap();
    let (radius, half_width, wheel_mass) = (0.05, 0.0125, 0.25);
    let axle = surface + radius + 0.002;
    let chassis_half = Vec3::new(0.1, 0.015, 0.06);
    let chassis_mass = 2.0;
    let start = Vec3::new(0.15, axle, 0.15);
    let chassis = body(
        &mut rigid,
        start,
        chassis_mass,
        box_inertia(chassis_mass, chassis_half),
    );
    let side = wheel_mass * (3.0 * radius * radius + 4.0 * half_width * half_width) / 12.0;
    let wheel_inertia = Vec3::new(side, side, 0.5 * wheel_mass * radius * radius);
    let speed = 3.0;
    let upright = Transform::from_rotation(Quat::from_rotation_x(std::f64::consts::FRAC_PI_2));
    let mut links = Vec::new();
    for (dx, dz) in [
        (-0.07, -0.075),
        (-0.07, 0.075),
        (0.07, -0.075),
        (0.07, 0.075),
    ] {
        let at = start + Vec3::new(dx, 0.0, dz);
        let wheel = body(&mut rigid, at, wheel_mass, wheel_inertia);
        let anchor = Transform::from_translation(at);
        let joint = rigid
            .scene
            .insert_joint(JointDesc {
                parent: Some(chassis),
                child: wheel,
                kind: JointType::Revolute,
                frame_parent: Transform::from_translation(start)
                    .inverse()
                    .compose(&anchor),
                frame_child: Transform::IDENTITY,
                axis: Vec3::Z,
            })
            .unwrap();
        rigid
            .scene
            .set_joint_motor(
                joint,
                JointAxis::AngX,
                JointMotor {
                    mode: JointTargetMode::Velocity,
                    target_velocity: -speed,
                    damping: 20.0,
                    max_force: 5.0,
                    ..Default::default()
                },
            )
            .unwrap();
        let shape = ColliderShape::Cylinder {
            radius: radius as f32,
            half_height: half_width as f32,
        };
        links.push(
            GranularLink::new(wheel, shape)
                .with_local(upright)
                .with_friction(0.6),
        );
    }
    let mut coupling = GranularCoupling::new(&rigid, &mut sand, links, EXCHANGES).unwrap();
    let weight = (chassis_mass + 4.0 * wheel_mass) * 9.81;
    let frames = 90;
    let mut load = 0.0;
    for frame in 0..frames {
        coupling.step(&mut rigid, &mut sand, FRAME).unwrap();
        if frame >= frames - 30 {
            let total: f64 = (0..4).map(|i| coupling.load(i).unwrap().force.y).sum();
            load += total / 30.0;
        }
    }
    let pose = rigid.scene.body_pose(chassis).unwrap();
    let travel = pose.position.x - start.x;
    let ideal = speed * radius * frames as f64 * FRAME;
    let tilt = (pose.rotation * Vec3::Y)
        .angle_between(Vec3::Y)
        .to_degrees();
    let sinkage = surface - (pose.position.y - radius);
    println!(
        "cart {:.2} kg: travel {:.1} mm of {:.1} mm unslipped (slip {:.2}), sand load {load:.2} N of {weight:.2} N, sinkage {:.1} mm, tilt {tilt:.2} deg",
        chassis_mass + 4.0 * wheel_mass,
        1e3 * travel,
        1e3 * ideal,
        1.0 - travel / ideal,
        1e3 * sinkage
    );
    assert!(
        (load / weight - 1.0).abs() < 0.05,
        "sand carries {load} N of {weight} N"
    );
    assert!(
        travel > 0.3 * ideal && travel < ideal,
        "cart travelled {travel} m"
    );
    assert!(tilt < 10.0, "cart tilted {tilt} deg");
    assert!(
        sinkage > 0.0 && sinkage < 0.5 * radius,
        "wheels sank {sinkage} m"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn off_centre_foot_tips_the_body_over_its_centre_of_mass() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let (mut sand, surface) = bed(&engine, [0.3, 0.25, 0.3], 0.05, CELL as f32);
    let mut rigid = RigidWorld::new().unwrap();
    let (foot, offset) = (Vec3::new(0.02, 0.025, 0.05), Vec3::new(0.03, 0.0, 0.0));
    let mass = 1.0;
    let at = Vec3::new(0.15, surface + foot.y + 0.002, 0.15);
    let id = body(
        &mut rigid,
        at,
        mass,
        box_inertia(mass, Vec3::new(0.05, 0.025, 0.05)),
    );
    let shape = ColliderShape::Box {
        half_extents: [foot.x as f32, foot.y as f32, foot.z as f32],
    };
    let link = GranularLink::new(id, shape)
        .with_local(Transform::from_translation(offset))
        .with_friction(0.5);
    let mut coupling = GranularCoupling::new(&rigid, &mut sand, vec![link], EXCHANGES).unwrap();
    let mut torque = 0.0;
    for _ in 0..6 {
        coupling.step(&mut rigid, &mut sand, FRAME).unwrap();
        torque += coupling.load(0).unwrap().torque.z / 6.0;
    }
    let pose = rigid.scene.body_pose(id).unwrap();
    let side = pose.rotation * Vec3::X;
    let roll = side.y.atan2(side.x).to_degrees();
    println!(
        "foot {:.0} mm off the centre of mass: roll {roll:+.1} deg, mean torque {:+.3} N m about z, centre drop {:.1} mm",
        1e3 * offset.x,
        torque,
        1e3 * (at.y - pose.position.y)
    );
    assert!(
        roll > 5.0,
        "body rolled {roll} deg towards its centre of mass"
    );
    assert!(torque > 0.0, "mean sand torque about z is {torque}");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn swung_paddle_drag_opposes_its_motion() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let (mut sand, surface) = bed(&engine, [0.3, 0.25, 0.3], 0.05, CELL as f32);
    let mut rigid = RigidWorld::new().unwrap();
    let (paddle, arm) = (Vec3::new(0.01, 0.015, 0.03), Vec3::new(0.07, 0.0, 0.0));
    let at = Vec3::new(0.15, surface - 0.022, 0.15);
    let id = body(&mut rigid, at, 0.5, Vec3::splat(2e-3));
    let joint = rigid
        .scene
        .insert_joint(JointDesc {
            parent: None,
            child: id,
            kind: JointType::Revolute,
            frame_parent: Transform::from_translation(at),
            frame_child: Transform::IDENTITY,
            axis: Vec3::Y,
        })
        .unwrap();
    let spin = 3.0;
    rigid
        .scene
        .set_joint_motor(
            joint,
            JointAxis::AngX,
            JointMotor {
                mode: JointTargetMode::Velocity,
                target_velocity: spin,
                damping: 50.0,
                max_force: 50.0,
                ..Default::default()
            },
        )
        .unwrap();
    let shape = ColliderShape::Box {
        half_extents: [paddle.x as f32, paddle.y as f32, paddle.z as f32],
    };
    let link = GranularLink::new(id, shape)
        .with_local(Transform::from_translation(arm))
        .with_friction(0.5);
    let mut coupling = GranularCoupling::new(&rigid, &mut sand, vec![link], EXCHANGES).unwrap();
    let (mut along, mut across, mut omega) = (0.0, 0.0, 0.0);
    for frame in 0..30 {
        coupling.step(&mut rigid, &mut sand, FRAME).unwrap();
        if frame >= 10 {
            let pose = rigid.scene.body_pose(id).unwrap();
            let w = rigid.scene.body_velocity(id).unwrap().angular;
            let lever = pose.rotation * arm;
            let heading = w.cross(lever).normalize();
            let force = coupling.load(0).unwrap().force;
            along += force.dot(heading) / 20.0;
            across += (force - heading * force.dot(heading)).length() / 20.0;
            omega += w.y / 20.0;
        }
    }
    println!(
        "paddle at {:.0} mm swung at {omega:.2} rad/s: drag {along:+.3} N along its motion, {across:.3} N across",
        1e3 * arm.x
    );
    assert!(omega > 0.5 * spin, "paddle turns at {omega} rad/s");
    assert!(
        along < -0.2,
        "sand drag along the paddle motion is {along} N"
    );
}
