#![cfg(feature = "gpu")]
//! Wheels on the ground: the device world against the CPU world.

use molla_compute::Engine;
use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry, JointDesc, RigidScene,
};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::rigid_world::{GpuContactCapacity, RigidWorld};
use std::sync::Arc;

const DT: Real = 1.0 / 240.0;
const GRAVITY: Real = 9.81;
/// Stiffness of the default contact material (N/m).
const STIFFNESS: Real = 1e5;

struct Vehicle {
    mass: Real,
    half: Vec3,
    radius: Real,
    wheel: Real,
}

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

fn collider(scene: &mut RigidScene, parent: BodyHandle, geometry: ColliderGeometry) {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(parent);
    desc.friction = 0.8;
    scene.insert_collider(desc).unwrap();
}

/// A box on four ball wheels with hinges, touching the ground at depth zero.
fn vehicle(v: &Vehicle) -> (RigidScene, Vec<BodyHandle>) {
    let mut scene = RigidScene::new().unwrap();
    let ground = scene
        .insert_body(BodyDesc {
            kind: BodyKind::Fixed,
            params: BodyParams::new().with_pose(Transform::from_translation(-Vec3::Y * 0.5)),
            ..Default::default()
        })
        .unwrap();
    let slab = Vec3::new(60.0, 0.5, 60.0);
    collider(
        &mut scene,
        ground,
        ColliderGeometry::Cuboid { half_extents: slab },
    );
    let h = v.half;
    let at = Vec3::new(0.0, v.radius + 0.5 * h.y, 0.0);
    let squares = Vec3::new(
        h.y * h.y + h.z * h.z,
        h.x * h.x + h.z * h.z,
        h.x * h.x + h.y * h.y,
    );
    let chassis = body(&mut scene, at, v.mass, squares * (v.mass / 3.0));
    let mut wheels = Vec::new();
    for (x, z) in [(-0.7, -1.0), (-0.7, 1.0), (0.7, -1.0), (0.7, 1.0)] {
        let hub = Vec3::new(x * h.x, v.radius, z * (h.z + 0.15));
        let inertia = Vec3::splat(0.4 * v.wheel * v.radius * v.radius);
        let wheel = body(&mut scene, hub, v.wheel, inertia);
        collider(
            &mut scene,
            wheel,
            ColliderGeometry::Ball { radius: v.radius },
        );
        scene
            .insert_joint(JointDesc {
                parent: Some(chassis),
                child: wheel,
                kind: JointType::Revolute,
                frame_parent: Transform::from_translation(hub - at),
                frame_child: Transform::IDENTITY,
                axis: Vec3::Z,
            })
            .unwrap();
        wheels.push(wheel);
    }
    (scene, wheels)
}

fn follow(v: &Vehicle, engine: &Arc<Engine>, steps: usize) {
    let (scene, wheels) = vehicle(v);
    let mut host = RigidWorld::from_scene(scene).unwrap();
    let (scene, _) = vehicle(v);
    let capacity = GpuContactCapacity {
        pairs: 16,
        contacts_per_island: 16,
    };
    let mut device =
        RigidWorld::from_scene_gpu_with_contact_capacity(scene, engine.clone(), capacity).unwrap();
    let load = (v.mass + 4.0 * v.wheel) * GRAVITY / 4.0;
    let sink = load / STIFFNESS;
    let (mut mean, mut worst) = (0.0, 0.0_f64);
    for step in 1..=steps {
        host.step(DT).unwrap();
        device
            .step(DT)
            .unwrap_or_else(|e| panic!("{} kg, step {step}: {e}", v.mass));
        for &wheel in &wheels {
            let height = |w: &RigidWorld| w.scene.body_pose(wheel).unwrap().position.y;
            worst = worst.max((height(&host) - height(&device)).abs());
            mean += (v.radius - height(&device)) / (4 * steps) as Real;
        }
        if step == 1 {
            let largest = device
                .solver
                .contact_forces()
                .iter()
                .map(|c| c.normal_force)
                .fold(0.0, Real::max);
            assert!(
                largest < 0.1 * load,
                "{} kg: first contact pushes with {largest} N, a wheel carries {load} N",
                v.mass
            );
        }
    }
    println!(
        "{} kg: load {load:.1} N, sink by hand {:.4} mm, mean {:.4} mm, largest gap to the CPU {:.3e} m",
        v.mass,
        sink * 1e3,
        mean * 1e3,
        worst
    );
    assert!(worst < 1e-4, "{} kg: {worst} m from the CPU", v.mass);
    assert!(
        (mean - sink).abs() < 0.1 * sink,
        "{} kg: mean sink {mean}",
        v.mass
    );
}

#[test]
#[ignore = "requires GPU"]
fn car_sinks_into_its_wheel_contacts_like_on_the_cpu() {
    let engine = Arc::new(Engine::new_gpu().unwrap());
    let car = Vehicle {
        mass: 900.0,
        half: Vec3::new(1.6, 0.3, 0.6),
        radius: 0.32,
        wheel: 20.0,
    };
    follow(&car, &engine, 240);
}

#[test]
#[ignore = "requires GPU"]
fn tractor_sinks_into_its_wheel_contacts_like_on_the_cpu() {
    let engine = Arc::new(Engine::new_gpu().unwrap());
    let tractor = Vehicle {
        mass: 3500.0,
        half: Vec3::new(1.5, 0.5, 0.6),
        radius: 0.75,
        wheel: 160.0,
    };
    follow(&tractor, &engine, 240);
}
