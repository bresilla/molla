//! Static and dynamic friction on a slope: what holds stays put, what slides keeps sliding.

use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, RigidScene};
use molla_sim::{BodyParams, ColliderMass, ContactMaterial, FrictionCoefficients, MassProperties};
use molla_solvers::rigid_world::RigidWorld;

const GRAVITY: f64 = 10.0;
const SLOPE: f64 = 0.3;
const DYNAMIC: f64 = 0.2;
const SECONDS: usize = 10;

/// Name, static friction and the speed down the slope at the start, `None` for a block that has to hold.
type Case = (&'static str, f64, Option<f64>);

/// The slope needs a friction of tan 0.3 = 0.309: one block holds just above that, one lets go just
/// below, and one is pushed and slides on although its static friction would hold it at rest.
const CASES: [Case; 3] = [
    ("holds", 0.35, None),
    ("lets go", 0.25, Some(0.0)),
    ("pushed", 0.6, Some(0.003)),
];

struct Block {
    name: &'static str,
    body: BodyHandle,
    start: Vec3,
    slides_from: Option<f64>,
}

fn downhill() -> Vec3 {
    Quat::from_rotation_z(SLOPE) * -Vec3::X
}

fn slope(cases: &[Case]) -> (RigidScene, Vec<Block>) {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(-Vec3::Y * GRAVITY).unwrap();
    let rotation = Quat::from_rotation_z(SLOPE);
    let normal = rotation * Vec3::Y;
    let (mass, stiffness) = (1.0, 5e4);
    let mut blocks = Vec::new();
    for (index, &(name, mu_static, slides_from)) in cases.iter().enumerate() {
        let material = ContactMaterial {
            stiffness,
            damping: 150.0,
            friction: Some(FrictionCoefficients {
                mu_static,
                mu_dynamic: DYNAMIC,
            }),
            ..Default::default()
        };
        let offset = Vec3::Z * (4.0 * index as f64);
        // At rest friction acts 0.5 m below the centre, so the downhill pads carry more and sink
        // deeper: the block starts in that pose, or it would rock and break loose.
        let sink = mass * GRAVITY * SLOPE.cos() / (4.0 * stiffness);
        let shift = mass * GRAVITY * SLOPE.sin() * 0.5 / 0.4;
        let tilt = shift / (2.0 * stiffness) / 0.8;
        let resting = Quat::from_rotation_z(SLOPE + tilt);
        let start = offset + normal * (0.5 - sink);
        let body = scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_pose(Transform::new(start, resting)),
                additional_mass: Some(MassProperties {
                    mass,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::IDENTITY * (mass / 6.0),
                }),
                ..Default::default()
            })
            .unwrap();
        for x in [-0.4, 0.4] {
            for z in [-0.4, 0.4] {
                let mut pad = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.1 });
                pad.parent = Some(body);
                pad.mass = ColliderMass::Mass(0.0);
                pad.pose = Transform::from_translation(Vec3::new(x, -0.4, z));
                pad.contact_material = material;
                scene.insert_collider(pad).unwrap();
            }
        }
        let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::new(70.0, 0.1, 1.5),
        });
        ground.pose = Transform::new(offset - normal * 0.1, rotation);
        ground.contact_material = material;
        scene.insert_collider(ground).unwrap();
        if let Some(speed) = slides_from {
            let velocity = SpatialVector::new(downhill() * speed, Vec3::ZERO);
            scene.set_body_velocity(body, velocity).unwrap();
        }
        blocks.push(Block {
            name,
            body,
            start,
            slides_from,
        });
    }
    (scene, blocks)
}

/// Steps the slope for ten seconds. A held block moves by under 1 mm and is at rest after the first
/// second; a sliding one gains `g (sin a - mu_dynamic cos a)` within 1 % in every second.
fn check(hz: usize, make_world: impl FnOnce(RigidScene) -> RigidWorld) {
    let (scene, blocks) = slope(&CASES);
    let mut world = make_world(scene);
    world.solver.substeps = 8;
    let expected = GRAVITY * (SLOPE.sin() - DYNAMIC * SLOPE.cos());
    let mut before: Vec<f64> = blocks
        .iter()
        .map(|b| b.slides_from.unwrap_or(0.0))
        .collect();
    for frame in 1..=SECONDS * hz {
        world
            .step(1.0 / hz as f64)
            .unwrap_or_else(|error| panic!("hz={hz} frame={frame}: {error}"));
        for (block, before) in blocks.iter().zip(&mut before) {
            let place = format!("{} hz={hz} frame={frame}", block.name);
            let pose = world.scene.body_pose(block.body).unwrap();
            let speed = world
                .scene
                .body_velocity(block.body)
                .unwrap()
                .linear
                .dot(downhill());
            if block.slides_from.is_none() {
                let way = (pose.position - block.start).dot(downhill());
                assert!(way.abs() < 1e-3, "{place} moved {way}");
                assert!(frame <= hz || speed.abs() < 1e-4, "{place} speed {speed}");
            } else if frame % hz == 0 {
                let gained = speed - *before;
                assert!(
                    (gained / expected - 1.0).abs() < 0.01,
                    "{place} gained {gained} m/s in a second, expected {expected}"
                );
                *before = speed;
            }
        }
    }
}

#[test]
fn blocks_hold_and_slide_at_60_hz() {
    check(60, |scene| RigidWorld::from_scene(scene).unwrap());
}

#[test]
fn blocks_hold_and_slide_at_120_hz() {
    check(120, |scene| RigidWorld::from_scene(scene).unwrap());
}

#[test]
fn blocks_hold_and_slide_at_240_hz() {
    check(240, |scene| RigidWorld::from_scene(scene).unwrap());
}

#[cfg(feature = "gpu")]
#[path = "support/hardware_engine.rs"]
mod hardware_engine;

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires GPU"]
fn blocks_hold_and_slide_at_60_hz_on_the_gpu() {
    check(60, |scene| {
        RigidWorld::from_scene_gpu(scene, hardware_engine::engine()).unwrap()
    });
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires GPU"]
fn blocks_hold_and_slide_at_120_hz_on_the_gpu() {
    check(120, |scene| {
        RigidWorld::from_scene_gpu(scene, hardware_engine::engine()).unwrap()
    });
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires GPU"]
fn blocks_hold_and_slide_at_240_hz_on_the_gpu() {
    check(240, |scene| {
        RigidWorld::from_scene_gpu(scene, hardware_engine::engine()).unwrap()
    });
}
