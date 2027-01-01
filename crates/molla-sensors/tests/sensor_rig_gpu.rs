//! CPU twins against the GPU IMU, frame-transform and contact sensors on identical states.
//! `#[ignore]` because they need a wgpu adapter; `make test-sensor-rig-gpu` runs them.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sensors::{
    ContactMatch, ContactSensor, FrameRef, FrameTarget, FrameTransformSensor, ImuMount, ImuSensor,
    Mount, PhysicsFrame, SensorKind, SensorRig, contacts_from_samples, summarize_contacts,
};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc, ColliderGeometry};
use molla_sim::{BodyParams, MassProperties, Model, ModelBuilder, State};
use molla_solvers::devices::WorldReadout;
use molla_solvers::rigid_world::RigidWorld;

const TOLERANCE: Real = 1e-5;

fn gpu() -> Engine {
    Engine::new_gpu().expect("GPU adapter required (gated by #[ignore])")
}

fn upload(engine: &Engine, model: &mut Model, state: &mut State) {
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    model.upload_to_device(&device, &queue).unwrap();
    state.upload_to_device(&device, &queue).unwrap();
}

/// Two bodies with off-origin centres of mass.
fn two_bodies() -> (Model, [BodyId; 2]) {
    let mut b = ModelBuilder::new();
    let inertia = Mat3::from_diagonal(Vec3::new(0.2, 0.3, 0.4));
    let a = b.add_body(
        BodyParams::new()
            .with_mass(2.0)
            .with_inertia(inertia)
            .with_com(Vec3::new(0.05, 0.0, 0.02)),
    );
    let c = b.add_body(
        BodyParams::new()
            .with_mass(1.0)
            .with_inertia(inertia)
            .with_com(Vec3::new(-0.03, 0.04, 0.0)),
    );
    (b.build().unwrap(), [a, c])
}

/// Smooth prescribed motion of body `k` at time `t`: origin pose and COM velocity.
fn motion(k: usize, t: Real) -> (Transform, SpatialVector) {
    let s = 1.0 + 0.3 * k as Real;
    let position = Vec3::new(
        0.3 * (1.3 * s * t).sin(),
        1.0 + 0.2 * (0.9 * t).cos(),
        0.1 * t + k as Real,
    );
    let rotation =
        Quat::from_rotation_z(0.7 * s * t) * Quat::from_rotation_x(0.4 * (1.1 * t).sin());
    let linear = Vec3::new(0.39 * s * (1.3 * s * t).cos(), -0.18 * (0.9 * t).sin(), 0.1);
    let angular = Vec3::new(0.44 * (1.1 * t).cos(), 0.2 * s * (0.6 * t).sin(), 0.7 * s);
    (
        Transform::new(position, rotation),
        SpatialVector::new(linear, angular),
    )
}

fn pose_state(model: &Model, state: &mut State, t: Real) {
    for k in 0..model.body_count {
        let (pose, velocity) = motion(k, t);
        state.body_q.host_mut().unwrap()[k] = pose;
        state.body_qd.host_mut().unwrap()[k] = velocity;
    }
}

fn worst(pairs: impl IntoIterator<Item = (Vec3, Vec3)>) -> Real {
    pairs
        .into_iter()
        .map(|(a, b)| (a - b).length())
        .fold(0.0, Real::max)
}

#[test]
#[ignore = "needs a wgpu adapter"]
fn imu_matches_the_cpu_accelerometer_and_gyro() {
    let engine = gpu();
    let (mut model, bodies) = two_bodies();
    let mut state = model.state().unwrap();
    upload(&engine, &mut model, &mut state);
    let mounts = [
        ImuMount {
            body: bodies[0],
            local_pose: Transform::new(Vec3::new(0.1, 0.05, 0.0), Quat::from_rotation_x(0.3)),
        },
        ImuMount {
            body: bodies[1],
            local_pose: Transform::new(Vec3::new(-0.2, 0.0, 0.15), Quat::from_rotation_y(-0.8)),
        },
    ];
    let mut imu = ImuSensor::new(&engine, &model, &mounts).unwrap();
    let mut rig = SensorRig::new(&model, 0).unwrap();
    let ids: Vec<_> = mounts
        .iter()
        .map(|m| {
            let mount = Mount::new(m.body, m.local_pose);
            (
                rig.add(&model, SensorKind::Accelerometer(mount)).unwrap(),
                rig.add(&model, SensorKind::Gyro(mount)).unwrap(),
            )
        })
        .collect();
    let dt = 0.02;
    let (mut accel, mut gyro, mut compared) = (0.0, 0.0, 0);
    for step in 0..120 {
        let t = step as Real * dt;
        pose_state(&model, &mut state, t);
        upload(&engine, &mut model, &mut state);
        rig.evaluate(PhysicsFrame::new(&model, &state, t)).unwrap();
        let gpu = imu.update(&engine, &model, &state, dt).unwrap();
        if step == 0 {
            assert!(gpu.is_empty(), "GPU IMU primes on its first sample");
            continue;
        }
        accel = Real::max(
            accel,
            worst(
                ids.iter()
                    .zip(&gpu)
                    .map(|(id, r)| (rig.read_vec3(id.0), r.accelerometer)),
            ),
        );
        gyro = Real::max(
            gyro,
            worst(
                ids.iter()
                    .zip(&gpu)
                    .map(|(id, r)| (rig.read_vec3(id.1), r.gyroscope)),
            ),
        );
        compared += 1;
    }
    eprintln!("imu parity over {compared} samples: accelerometer {accel:e}, gyro {gyro:e}");
    assert!(accel < TOLERANCE, "accelerometer differs by {accel:e}");
    assert!(gyro < TOLERANCE, "gyro differs by {gyro:e}");
    assert!(
        rig.read_vec3(ids[0].0).length() > 5.0,
        "gravity is in the reading"
    );
}

#[test]
#[ignore = "needs a wgpu adapter"]
fn frame_transforms_match_the_cpu_frame_sensors() {
    let engine = gpu();
    let (mut model, bodies) = two_bodies();
    let mut state = model.state().unwrap();
    upload(&engine, &mut model, &mut state);
    let reference = FrameTarget {
        body: bodies[1],
        local_pose: Transform::new(Vec3::new(0.0, 0.1, -0.2), Quat::from_rotation_y(0.5)),
    };
    let targets = [
        FrameTarget {
            body: bodies[0],
            local_pose: Transform::new(Vec3::new(0.3, 0.0, 0.1), Quat::from_rotation_z(1.1)),
        },
        FrameTarget {
            body: bodies[1],
            local_pose: Transform::IDENTITY,
        },
    ];
    let mut sensor = FrameTransformSensor::new(&engine, &model, Some(reference), &targets).unwrap();
    let mut rig = SensorRig::new(&model, 0).unwrap();
    let frame = |t: FrameTarget| FrameRef::Mount(Mount::new(t.body, t.local_pose));
    let r = Some(frame(reference));
    let ids: Vec<_> = targets
        .iter()
        .map(|&t| {
            let obj = frame(t);
            [
                rig.add(
                    &model,
                    SensorKind::FramePos {
                        obj,
                        reference: None,
                    },
                )
                .unwrap(),
                rig.add(
                    &model,
                    SensorKind::FrameQuat {
                        obj,
                        reference: None,
                    },
                )
                .unwrap(),
                rig.add(&model, SensorKind::FramePos { obj, reference: r })
                    .unwrap(),
                rig.add(&model, SensorKind::FrameQuat { obj, reference: r })
                    .unwrap(),
            ]
        })
        .collect();
    let mut position: Real = 0.0;
    let mut rotation: Real = 0.0;
    for step in 0..60 {
        let t = step as Real * 0.05;
        pose_state(&model, &mut state, t);
        upload(&engine, &mut model, &mut state);
        rig.evaluate(PhysicsFrame::new(&model, &state, t)).unwrap();
        let gpu = sensor.update(&engine, &state).unwrap();
        let readings = &gpu[gpu.len() - targets.len()..];
        for (id, reading) in ids.iter().zip(readings) {
            position = position
                .max((rig.read_vec3(id[0]) - reading.world.position).length())
                .max((rig.read_vec3(id[2]) - reading.relative.position).length());
            for (q, gpu_q) in [
                (id[1], reading.world.rotation),
                (id[3], reading.relative.rotation),
            ] {
                rotation = rotation.max(1.0 - rig.read_quat(q).dot(gpu_q).abs());
            }
        }
    }
    eprintln!("frame parity: position {position:e}, rotation 1-|dot| {rotation:e}");
    assert!(position < TOLERANCE, "positions differ by {position:e}");
    assert!(rotation < TOLERANCE, "rotations differ by {rotation:e}");
}

#[test]
#[ignore = "needs a wgpu adapter"]
fn contact_sensor_matches_its_cpu_twin_and_touch() {
    let engine = gpu();
    let mut world = RigidWorld::new().unwrap();
    let floor = world
        .scene
        .insert_body(BodyDesc {
            kind: BodyKind::Fixed,
            params: molla_sim::BodyParams::new()
                .with_pose(Transform::from_translation(Vec3::new(0.0, -0.5, 0.0))),
            ..Default::default()
        })
        .unwrap();
    let mut slab = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(10.0, 0.5, 10.0),
    });
    slab.parent = Some(floor);
    world.scene.insert_collider(slab).unwrap();
    let mut boxes = Vec::new();
    for (i, x) in [-1.0, 0.0, 1.2].into_iter().enumerate() {
        for level in 0..=usize::from(i == 2) {
            let half = 0.15;
            let mass = 1.0 + (i + level) as Real;
            let b = world
                .scene
                .insert_body(BodyDesc {
                    params: molla_sim::BodyParams::new().with_pose(Transform::from_translation(
                        Vec3::new(x, half + 2.0 * half * level as Real, 0.0),
                    )),
                    additional_mass: Some(MassProperties {
                        mass,
                        local_com: Vec3::ZERO,
                        inertia: Mat3::from_diagonal(Vec3::splat(mass * half * half * 2.0 / 3.0)),
                    }),
                    ..Default::default()
                })
                .unwrap();
            let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
                half_extents: Vec3::splat(half),
            });
            desc.parent = Some(b);
            world.scene.insert_collider(desc).unwrap();
            boxes.push(b);
        }
    }
    let mut readout = WorldReadout::new();
    let dt = 1.0 / 240.0;
    for _ in 0..120 {
        world.step(dt).unwrap();
        readout.capture(&world, dt).unwrap();
    }
    let model = world.scene.model();
    let mut rig = SensorRig::new(model, 0).unwrap();
    let ids: Vec<_> = boxes
        .iter()
        .map(|&b| {
            let b = world.scene.body_index(b).unwrap();
            (
                b,
                rig.add(
                    model,
                    SensorKind::Touch {
                        body: b,
                        zone: None,
                    },
                )
                .unwrap(),
                rig.add(
                    model,
                    SensorKind::ContactForce {
                        sensing: ContactMatch::Body(b),
                        counterpart: ContactMatch::Any,
                    },
                )
                .unwrap(),
            )
        })
        .collect();
    rig.evaluate(readout.frame(&world)).unwrap();
    let samples = readout.contacts();
    assert!(
        samples.len() >= 4 * boxes.len(),
        "every box rests on four corners: {}",
        samples.len()
    );
    let (mut contacts, forces) = contacts_from_samples(model.body_count, samples).unwrap();
    let cpu = summarize_contacts(model.body_count, &contacts, Some(&forces)).unwrap();
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    contacts.upload_to_device(&device, &queue).unwrap();
    let mut sensor = ContactSensor::new(&engine, model).unwrap();
    sensor.set_forces(&engine, &forces).unwrap();
    let gpu = sensor.update(&engine, &contacts).unwrap();
    let scaled = |a: Real, b: Real| (a - b).abs() / a.abs().max(1.0);
    let scaled3 = |a: Vec3, b: Vec3| (a - b).length() / a.length().max(1.0);
    let mut diff: Real = 0.0;
    for (c, g) in cpu.iter().zip(&gpu) {
        assert_eq!(c.count, g.count);
        diff = diff
            .max(scaled(c.max_depth, g.max_depth))
            .max(scaled3(c.normal_sum, g.normal_sum))
            .max(scaled3(c.centroid, g.centroid))
            .max(scaled3(c.force, g.force))
            .max(scaled(c.normal_force, g.normal_force));
    }
    eprintln!("contact parity over {} bodies: {diff:e}", cpu.len());
    assert!(diff < TOLERANCE, "GPU contact summary differs by {diff:e}");
    let mut weight = 0.0;
    for &(b, touch, entry) in &ids {
        let summary = cpu[b.index()];
        assert!((rig.read(touch)[0] - summary.normal_force).abs() < 1e-9);
        let total = rig.read(entry);
        assert!((Vec3::new(total[0], total[1], total[2]) - summary.force).length() < 1e-9);
        weight += summary.normal_force;
        assert!(summary.normal_force > 0.0);
    }
    assert!(weight > 9.0, "the boxes press on something: {weight}");
    sensor.clear_forces();
    let bare = sensor.update(&engine, &contacts).unwrap();
    assert!(
        bare.iter()
            .all(|r| r.force == Vec3::ZERO && r.normal_force == 0.0)
    );
    assert!(sensor.set_forces(&engine, &forces[..1]).is_ok());
    assert!(
        sensor.update(&engine, &contacts).is_err(),
        "force count must match contacts"
    );
}
