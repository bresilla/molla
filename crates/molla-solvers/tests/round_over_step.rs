//! Round bodies rolling up one step and down another, on the processor and on the card.
#![cfg(feature = "gpu")]

use molla_math::{Quat, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, RigidScene};
use molla_sim::{BodyParams, ColliderMass, ContactMaterial};
use molla_solvers::rigid_world::RigidWorld;
use std::f64::consts::FRAC_PI_2;

#[path = "support/hardware_engine.rs"]
mod hardware_engine;

/// Farthest the card may lie from the processor in height (m) and in speed (m/s), 1 % of the start.
const HEIGHT: f64 = 1e-3;
const SPEED: f64 = 0.012;
/// Farthest the way and the energy after the run may lie from the processor's.
const END: f64 = 0.01;

/// Name, geometry and radius.
fn bodies() -> [(&'static str, ColliderGeometry, f64); 4] {
    [
        (
            "wheel",
            ColliderGeometry::Cylinder {
                half_height: 0.05,
                radius: 0.2,
            },
            0.2,
        ),
        (
            "roll",
            ColliderGeometry::Cylinder {
                half_height: 0.4,
                radius: 0.08,
            },
            0.08,
        ),
        (
            "capsule",
            ColliderGeometry::Capsule {
                half_height: 0.3,
                radius: 0.08,
            },
            0.08,
        ),
        ("ball", ColliderGeometry::Ball { radius: 0.08 }, 0.08),
    ]
}

/// One lane per body and per angle out of parallel: a plateau that ends in a step of a fifth of the
/// radius, up or down.
fn scene(up: bool, extra: f64) -> (RigidScene, Vec<(String, BodyHandle)>) {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(-Vec3::Y * 9.81).unwrap();
    let material = ContactMaterial {
        stiffness: 1e5,
        damping: 300.0,
        ..Default::default()
    };
    let mut found = Vec::new();
    let mut lane = 0.0;
    for (name, geometry, radius) in bodies() {
        for turn in [0.0, 1e-3, 1e-2, 0.1] {
            let offset = Vec3::Z * (3.0 * lane);
            lane += 1.0;
            let drop = 0.2 * radius;
            let heights = if up { [0.0, drop] } else { [drop, 0.0] };
            for (x, height) in [(-2.0, heights[0]), (2.0, heights[1])] {
                let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
                    half_extents: Vec3::new(2.0, 0.25, 1.4),
                });
                ground.pose =
                    Transform::from_translation(offset + Vec3::new(x, height - 0.25, 0.0));
                ground.contact_material = material;
                scene.insert_collider(ground).unwrap();
            }
            let yaw = Quat::from_rotation_y(turn + extra);
            let pose = Transform::new(
                offset + Vec3::new(-0.3 - radius, heights[0] + radius, 0.0),
                yaw * Quat::from_rotation_x(FRAC_PI_2),
            );
            let body = scene
                .insert_body(BodyDesc {
                    params: BodyParams::new().with_pose(pose),
                    ..Default::default()
                })
                .unwrap();
            let mut shell = ColliderDesc::new(geometry.clone());
            shell.parent = Some(body);
            shell.mass = ColliderMass::Mass(5.0);
            shell.contact_material = material;
            scene.insert_collider(shell).unwrap();
            let speed = 1.2;
            let way = yaw * Vec3::X;
            let velocity = SpatialVector::new(way * speed, yaw * Vec3::Z * (-speed / radius));
            scene.set_body_velocity(body, velocity).unwrap();
            found.push((format!("{name} turned {turn}"), body));
        }
    }
    (scene, found)
}

/// Height, speed, place along the way, energy per mass and mean load in weights of every body
/// for each frame of two seconds. The energy takes every body as a cylinder of its radius and half length.
fn run(mut world: RigidWorld, bodies: &[(String, BodyHandle)]) -> Vec<Vec<[f64; 5]>> {
    world.solver.substeps = 8;
    let sizes: Vec<_> = (self::bodies().iter())
        .map(|b| match b.1 {
            ColliderGeometry::Cylinder {
                half_height,
                radius,
            }
            | ColliderGeometry::Capsule {
                half_height,
                radius,
            } => (radius, half_height),
            ColliderGeometry::Ball { radius } => (radius, radius),
            _ => unreachable!(),
        })
        .collect();
    let mut rows = Vec::new();
    let mut before: Vec<_> = (bodies.iter())
        .map(|b| world.scene.body_velocity(b.1).unwrap().linear)
        .collect();
    for frame in 0..240 {
        if let Err(error) = world.step(1.0 / 120.0) {
            println!("stopped at frame {frame}: {error}");
            break;
        }
        rows.push(
            (bodies.iter().enumerate())
                .map(|(k, b)| {
                    let (radius, half) = sizes[k / 4];
                    let pose = world.scene.body_pose(b.1).unwrap();
                    let v = world.scene.body_velocity(b.1).unwrap();
                    let spin = pose.rotation.inverse() * v.angular;
                    let across = spin.x * spin.x + spin.z * spin.z;
                    let turning = radius * radius * spin.y * spin.y / 4.0
                        + (radius * radius / 4.0 + half * half / 3.0) * across / 2.0;
                    let energy = 0.5 * v.linear.length_squared() + turning + 9.81 * pose.position.y;
                    let gained = (v.linear - before[k]) * 120.0 + Vec3::Y * 9.81;
                    before[k] = v.linear;
                    let load = gained.length() / 9.81;
                    [
                        pose.position.y,
                        v.linear.length(),
                        pose.position.x,
                        energy,
                        load,
                    ]
                })
                .collect(),
        );
    }
    rows
}

/// Way and energy after two seconds are the processor's; height and speed on the way are printed.
#[test]
#[ignore = "requires GPU; run via make test-gpu"]
fn round_bodies_over_a_step_end_as_on_the_processor() {
    let wrong = over_the_step(false);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
#[ignore = "known gap: impact solve on the card shares the blow differently"]
fn round_bodies_over_a_step_move_as_on_the_processor() {
    let wrong = over_the_step(true);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The lanes that leave the processor's run: by way and energy at the end, and with `strict` by
/// height and speed at any moment, or where turning the processor's run by 1e-6 rad already
/// changes those, by twice the change at the end.
fn over_the_step(strict: bool) -> Vec<String> {
    let mut wrong = Vec::new();
    for up in [true, false] {
        let (first, bodies) = scene(up, 0.0);
        let host = run(RigidWorld::from_scene(first).unwrap(), &bodies);
        let near = run(RigidWorld::from_scene(scene(up, 1e-6).0).unwrap(), &bodies);
        let card = run(
            RigidWorld::from_scene_gpu(scene(up, 0.0).0, hardware_engine::engine()).unwrap(),
            &bodies,
        );
        let way = if up { "up" } else { "down" };
        assert_eq!(card.len(), host.len(), "{way}");
        for (k, (name, _)) in bodies.iter().enumerate() {
            let most = |other: &[Vec<[f64; 5]>]| {
                [0, 1].map(|c| {
                    (host.iter().zip(other))
                        .map(|(p, q)| (p[k][c] - q[k][c]).abs())
                        .fold(0.0, f64::max)
                })
            };
            let ends = |other: &[Vec<[f64; 5]>]| {
                let (p, q) = (host.last().unwrap()[k], other.last().unwrap()[k]);
                let travelled = p[2] - host[0][k][2];
                [(q[2] - p[2]) / travelled, (q[3] - p[3]) / p[3]].map(f64::abs)
            };
            let (off, scatter) = (most(&card), most(&near));
            let (end, end_scatter) = (ends(&card), ends(&near));
            // Impacts: frames in which either side carries more than three times its weight.
            let hit = |f: usize| host[f][k][4] > 3.0 || card[f][k][4] > 3.0;
            let impacts = (0..host.len()).filter(|&f| hit(f)).count();
            let quiet = (0..host.len())
                .filter(|&f| !(f.saturating_sub(2)..(f + 3).min(host.len())).any(hit))
                .map(|f| (host[f][k][1] - card[f][k][1]).abs())
                .fold(0.0, f64::max);
            println!(
                "{way} {name}: {impacts} frames of impact, speed off outside two frames of them {:.2} mm/s",
                1e3 * quiet
            );
            let chaotic = scatter[0] > HEIGHT || scatter[1] > SPEED;
            let good = if !strict {
                (0..2).all(|c| end[c] <= END)
            } else if chaotic {
                (0..2).all(|c| end[c] <= (2.0 * end_scatter[c]).max(END))
            } else {
                off[0] <= HEIGHT && off[1] <= SPEED
            };
            let line = format!(
                "{way} {name}: height {:.3} mm, speed {:.2} mm/s, end way {:.2} %, energy {:.2} %; processor turned by 1e-6 rad {:.3} mm, {:.2} mm/s, {:.2} %, {:.2} %{}",
                1e3 * off[0],
                1e3 * off[1],
                1e2 * end[0],
                1e2 * end[1],
                1e3 * scatter[0],
                1e3 * scatter[1],
                1e2 * end_scatter[0],
                1e2 * end_scatter[1],
                if chaotic { ", chaotic" } else { "" }
            );
            println!("{line}{}", if good { "" } else { " WRONG" });
            if !good {
                wrong.push(line);
            }
        }
    }
    wrong
}
