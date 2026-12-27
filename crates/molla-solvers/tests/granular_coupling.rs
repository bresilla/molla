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

/// Wheel with its axle along z and `sprung` kilograms on a spring above it.
fn loaded_wheel(rigid: &mut RigidWorld, at: Vec3, wheel: f64, sprung: f64) -> BodyHandle {
    let (r, half) = (WHEEL.0, WHEEL.1);
    let side = wheel * (3.0 * r * r + 4.0 * half * half) / 12.0;
    let hub = body(rigid, at, wheel, Vec3::new(side, side, 0.5 * wheel * r * r));
    if sprung == 0.0 {
        return hub;
    }
    let up = Vec3::Y * 0.1;
    let top = body(rigid, at + up, sprung, Vec3::splat(sprung * 1e-2));
    let slide = rigid
        .scene
        .insert_joint(JointDesc {
            parent: Some(hub),
            child: top,
            kind: JointType::Prismatic,
            frame_parent: Transform::from_translation(up),
            frame_child: Transform::IDENTITY,
            axis: Vec3::Y,
        })
        .unwrap();
    let stiffness = sprung * 60.0_f64.powi(2);
    rigid
        .scene
        .set_joint_motor(
            slide,
            JointAxis::LinX,
            JointMotor {
                mode: JointTargetMode::Position,
                stiffness,
                damping: 1.2 * (stiffness * sprung).sqrt(),
                ..Default::default()
            },
        )
        .unwrap();
    hub
}

/// Radius and half width of the loaded wheel (m).
const WHEEL: (f64, f64) = (0.05, 0.03);

fn wheel_link(hub: BodyHandle) -> GranularLink {
    let upright = Transform::from_rotation(Quat::from_rotation_x(std::f64::consts::FRAC_PI_2));
    let shape = ColliderShape::Cylinder {
        radius: WHEEL.0 as f32,
        half_height: WHEEL.1 as f32,
    };
    GranularLink::new(hub, shape)
        .with_local(upright)
        .with_friction(0.5)
}

/// Mean load (N), sinkage (m) and mean speed of the grains under a wheel at rest that carries
/// `sprung` kilograms.
fn rest_under_load(engine: &molla_compute::Engine, wheel: f64, sprung: f64) -> [f64; 3] {
    let (mut sand, surface) = bed(engine, [0.3, 0.25, 0.3], 0.08, CELL as f32);
    let mut rigid = RigidWorld::new().unwrap();
    let at = Vec3::new(0.15, surface + WHEEL.0, 0.15);
    let hub = loaded_wheel(&mut rigid, at, wheel, sprung);
    rigid
        .scene
        .insert_joint(JointDesc {
            parent: None,
            child: hub,
            kind: JointType::Prismatic,
            frame_parent: Transform::from_translation(at),
            frame_child: Transform::IDENTITY,
            axis: Vec3::Y,
        })
        .unwrap();
    let links = vec![wheel_link(hub)];
    let mut coupling = GranularCoupling::new(&rigid, &mut sand, links, EXCHANGES).unwrap();
    let (mut load, mut speed) = (0.0, 0.0);
    for frame in 0..90 {
        coupling.step(&mut rigid, &mut sand, FRAME).unwrap();
        if frame < 70 {
            continue;
        }
        load += coupling.load(0).unwrap().force.y / 20.0;
        let hub = rigid.scene.body_pose(hub).unwrap().position;
        let near: Vec<f64> = sand
            .read_particles()
            .unwrap()
            .iter()
            .filter(|g| {
                let p = Vec3::from(g.position.map(f64::from));
                (p - hub).with_z(0.0).length() < 1.4 * WHEEL.0 && (p.z - hub.z).abs() < WHEEL.1
            })
            .map(|g| Vec3::from(g.velocity.map(f64::from)).length())
            .collect();
        speed += near.iter().sum::<f64>() / near.len() as f64 / 20.0;
    }
    let depth = surface - (rigid.scene.body_pose(hub).unwrap().position.y - WHEEL.0);
    [load, depth, speed]
}

#[test]
#[ignore = "needs a GPU adapter"]
fn light_wheel_carries_a_sprung_load_like_one_heavy_body() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let (wheel, sprung) = (0.2, 7.8);
    let one = rest_under_load(&engine, wheel + sprung, 0.0);
    let two = rest_under_load(&engine, wheel, sprung);
    let weight = (wheel + sprung) * 9.81;
    for (name, r) in [("one body", one), ("wheel and load", two)] {
        println!(
            "{name}: load {:.2} of {weight:.2} N, sinkage {:.2} mm, grains under it move at {:.2} mm/s",
            r[0],
            1e3 * r[1],
            1e3 * r[2]
        );
    }
    assert!(
        (two[0] / weight - 1.0).abs() < 0.03,
        "sand carries {}",
        two[0]
    );
    assert!(
        (two[1] - one[1]).abs() < 0.25 * CELL,
        "sinkage {} against {}",
        two[1],
        one[1]
    );
    assert!(two[2] < 2e-3, "grains shake at {} m/s", two[2]);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn spinning_wheel_and_sand_keep_their_momentum() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let mut cfg = GranularConfig::new([0.0; 3], [0.6, 0.5, 0.3]);
    cfg.cell_size = CELL as f32;
    cfg.gravity = [0.0; 3];
    let material = GranularMaterial::damp_sand();
    let grain = f64::from(material.density * cfg.particle_volume());
    let mut sand = GranularWorld::new(&engine, cfg, material).unwrap();
    sand.spawn_box(
        [0.15, 0.1, 0.05],
        [0.45, 0.2, 0.25],
        MaterialId(0),
        0,
        [0.0; 3],
    )
    .unwrap();
    let mut rigid = RigidWorld::new().unwrap();
    rigid.scene.set_gravity(Vec3::ZERO).unwrap();
    let at = Vec3::new(0.3, 0.255, 0.15);
    let hub = loaded_wheel(&mut rigid, at, 0.3, 0.0);
    let load = body(&mut rigid, at, 2.0, Vec3::splat(5e-3));
    rigid
        .scene
        .insert_joint(JointDesc {
            parent: Some(load),
            child: hub,
            kind: JointType::Revolute,
            frame_parent: Transform::IDENTITY,
            frame_child: Transform::IDENTITY,
            axis: Vec3::Z,
        })
        .unwrap();
    let bodies = [load, hub];
    let start = Vec3::new(0.4, -0.8, 0.1);
    for &id in &bodies {
        let spin = if id == hub {
            Vec3::Z * -30.0
        } else {
            Vec3::ZERO
        };
        rigid
            .scene
            .set_body_velocity(id, molla_math::SpatialVector::new(start, spin))
            .unwrap();
    }
    let links = vec![wheel_link(hub)];
    let mut coupling = GranularCoupling::new(&rigid, &mut sand, links, EXCHANGES).unwrap();
    let momentum = |rigid: &RigidWorld, sand: &GranularWorld| {
        let cars: Vec3 = bodies
            .iter()
            .map(|&id| {
                let mass = rigid.scene.body_mass_properties(id).unwrap().mass;
                rigid.scene.body_velocity(id).unwrap().linear * mass
            })
            .sum();
        let grains: Vec3 = sand
            .read_particles()
            .unwrap()
            .iter()
            .map(|g| Vec3::from(g.velocity.map(f64::from)))
            .sum();
        (cars, grains * grain)
    };
    let (before, _) = momentum(&rigid, &sand);
    for _ in 0..12 {
        coupling.step(&mut rigid, &mut sand, FRAME).unwrap();
    }
    let (cars, grains) = momentum(&rigid, &sand);
    let lost = before - cars;
    println!(
        "wheel and load lost {lost:.5} N s, sand gained {grains:.5} N s, difference {:.2e} N s",
        (lost - grains).length()
    );
    assert!(
        lost.length() > 0.2 * before.length(),
        "only {lost} was passed on"
    );
    assert!(
        (lost - grains).length() < 2e-3 * lost.length(),
        "{lost} lost, {grains} gained"
    );
}

/// A wheel that spins about its axle over a block of damp sand without gravity.
fn spinning_rig(engine: &molla_compute::Engine) -> (GranularWorld, RigidWorld, BodyHandle) {
    let mut cfg = GranularConfig::new([0.0; 3], [0.6, 0.5, 0.3]);
    cfg.cell_size = CELL as f32;
    cfg.gravity = [0.0; 3];
    let mut sand = GranularWorld::new(engine, cfg, GranularMaterial::damp_sand()).unwrap();
    let (low, high) = ([0.15, 0.1, 0.05], [0.45, 0.2, 0.25]);
    sand.spawn_box(low, high, MaterialId(0), 0, [0.0; 3])
        .unwrap();
    let mut rigid = RigidWorld::new().unwrap();
    rigid.scene.set_gravity(Vec3::ZERO).unwrap();
    let hub = loaded_wheel(&mut rigid, Vec3::new(0.3, 0.252, 0.15), 0.3, 0.0);
    let turn = molla_math::SpatialVector::new(Vec3::Y * -0.5, Vec3::Z * -30.0);
    rigid.scene.set_body_velocity(hub, turn).unwrap();
    (sand, rigid, hub)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn a_drive_that_answers_the_grains_keeps_the_wheel_turning() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let (mut sand, mut rigid, hub) = spinning_rig(&engine);
    let links = vec![wheel_link(hub)];
    let mut coupling = GranularCoupling::new(&rigid, &mut sand, links, EXCHANGES).unwrap();
    let axle = rigid.scene.body_index(hub).unwrap().index();
    let (mut answered, mut asked) = (0.0, 0.0);
    for _ in 0..8 {
        coupling
            .step_with(&mut rigid, &mut sand, FRAME, |world, h| {
                for _ in 0..3 {
                    world.step_with_forces(
                        h / 3.0,
                        |_, _| false,
                        |_, _, h, wrenches| {
                            answered += h * wrenches[axle].angular.z;
                            wrenches[axle].angular.z = 0.0;
                            Ok(())
                        },
                    )?;
                }
                Ok(())
            })
            .unwrap();
        asked += FRAME * coupling.load(0).unwrap().torque.z;
    }
    let spin = rigid.scene.body_velocity(hub).unwrap().angular.z;
    println!(
        "the grains put {asked:.6} N m s on the axle, the drive felt {answered:.6}; spin {spin:.4}"
    );
    assert!(asked.abs() > 1e-3, "the wheel never touched the sand");
    assert!((answered / asked - 1.0).abs() < 1e-6);
    assert!((spin + 30.0).abs() < 1e-3);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn stepping_the_world_oneself_gives_the_same_motion() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let run = |own: bool| {
        let (mut sand, mut rigid, hub) = spinning_rig(&engine);
        let links = vec![wheel_link(hub)];
        let mut coupling = GranularCoupling::new(&rigid, &mut sand, links, EXCHANGES).unwrap();
        for _ in 0..4 {
            if own {
                coupling.step_with(&mut rigid, &mut sand, FRAME, |world, h| world.step(h))
            } else {
                coupling.step(&mut rigid, &mut sand, FRAME)
            }
            .unwrap();
        }
        rigid.scene.body_velocity(hub).unwrap()
    };
    // The card adds in changing order, so even two equal runs differ in their last digits.
    let (plain, again, own) = (run(false), run(false), run(true));
    let from = |b: molla_math::SpatialVector| {
        [plain.linear - b.linear, plain.angular - b.angular].map(|v| v.length())
    };
    let (repeat, apart) = (from(again), from(own));
    println!("the same run again: {repeat:?} m/s and rad/s apart, the other one: {apart:?}");
    assert!(
        apart[0] < 3e-6 && apart[1] < 3e-5,
        "{plain:?} against {own:?}"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn a_drive_that_loses_time_is_refused() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let (mut sand, mut rigid, hub) = spinning_rig(&engine);
    let links = vec![wheel_link(hub)];
    let mut coupling = GranularCoupling::new(&rigid, &mut sand, links, 1).unwrap();
    let short = coupling.step_with(&mut rigid, &mut sand, 1e-3, |world, h| world.step(0.5 * h));
    let reason = short.unwrap_err().to_string();
    assert!(
        reason.contains("0.0005") && reason.contains("0.001"),
        "{reason}"
    );
}
