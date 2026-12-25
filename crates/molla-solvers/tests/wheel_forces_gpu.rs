#![cfg(feature = "gpu")]

use std::sync::Arc;
use std::time::Instant;

use molla_compute::Engine;
use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, ColliderHandle, JointDesc, JointHandle,
    RigidScene,
};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::wheel_forces::{FrictionGrid, WheelDesc};
use molla_vehicle::{BrushTire, MagicFormula, MfCoefficients, TireModel};

const DT: Real = 1.0 / 60.0;
const SUBSTEPS: usize = 8;
const RADIUS: Real = 0.3;
const CHASSIS: Real = 1200.0;
const WHEEL: Real = 20.0;
const HUB_DROP: Real = 0.25;
const HALF_BASE: Real = 1.3;
const HALF_TRACK: Real = 0.8;
const LOAD: Real = (CHASSIS + 4.0 * WHEEL) * 9.81 / 4.0;
const STIFFNESS: Real = 150_000.0;
const SLOPE: Real = 10.0;
/// Height of the slope ground where the slope cars stand.
const SLOPE_TOP: Real = 6.0;
const SETTLE: Real = 0.5;
const RUN: Real = 2.5;
/// Contact half length of the brush tyre at `LOAD` (m).
const HALF_LENGTH: Real = 0.07;
/// Forward force on each rear wheel body of the pushed car (N).
const PUSH: Real = 500.0;

#[derive(Clone, Copy, PartialEq)]
enum Tyre {
    Brush,
    Mf,
}

/// What a car does after the settle.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    /// Locked wheels from `speed`.
    Skid,
    /// Rolling free from `speed`.
    Coast,
    /// Locked wheels from rest on the slope.
    Parked,
    /// Rolling free from rest down the slope.
    Rolling,
    /// Rolling from `speed` with [`PUSH`] on its rear wheel bodies.
    Pushed,
}

#[derive(Clone, Copy)]
struct CarSpec {
    at: Vec3,
    /// Downhill tilt of the car about Z (rad).
    tilt: Real,
    steer: Real,
    tyre: Tyre,
    role: Role,
    speed: Real,
}

struct Car {
    spec: CarSpec,
    chassis: BodyHandle,
    wheels: Vec<(BodyHandle, JointHandle, Real)>,
}

fn tyre(kind: Tyre) -> Arc<dyn TireModel> {
    match kind {
        Tyre::Brush => Arc::new(BrushTire::from_slip_stiffness(
            RADIUS,
            LOAD,
            HALF_LENGTH,
            10.0,
            8.0,
            1.0,
        )),
        Tyre::Mf => Arc::new(MagicFormula::new(
            MfCoefficients::car_205_60r15().scaled(RADIUS, LOAD),
        )),
    }
}

fn body(scene: &mut RigidScene, pose: Transform, mass: Real, inertia: Vec3) -> BodyHandle {
    scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(inertia),
            }),
            ..Default::default()
        })
        .unwrap()
}

/// A four-wheel car standing at `spec.at`, tilted by `spec.tilt`, whose front
/// wheels are toed in by `spec.steer` on fixed hinges.
fn insert_car(scene: &mut RigidScene, spec: CarSpec) -> (Car, Vec<WheelDesc>) {
    let frame = Transform {
        position: spec.at,
        rotation: Quat::from_rotation_z(-spec.tilt),
    };
    let sag = LOAD / STIFFNESS;
    let com = Vec3::Y * (RADIUS - sag + HUB_DROP);
    let chassis = body(
        scene,
        frame.compose(&Transform::from_translation(com)),
        CHASSIS,
        Vec3::new(400.0, 1500.0, 1300.0),
    );
    let mut wheels = Vec::new();
    let mut descs = Vec::new();
    for (along, side) in [(1.0, -1.0), (1.0, 1.0), (-1.0, -1.0), (-1.0, 1.0)] {
        let offset = Vec3::new(along * HALF_BASE, -HUB_DROP, side * HALF_TRACK);
        let steer = if along > 0.0 { spec.steer } else { 0.0 };
        let turn = Quat::from_rotation_y(steer);
        let hinge = Transform {
            position: offset,
            rotation: turn,
        };
        let wheel = body(
            scene,
            frame.compose(&Transform::from_translation(com).compose(&hinge)),
            WHEEL,
            Vec3::new(0.6, 0.6, 1.0),
        );
        let joint = scene
            .insert_joint(JointDesc {
                parent: Some(chassis),
                child: wheel,
                kind: JointType::Revolute,
                frame_parent: hinge,
                frame_child: Transform::IDENTITY,
                axis: -Vec3::Z,
            })
            .unwrap();
        wheels.push((wheel, joint, steer));
        descs.push(WheelDesc {
            body: wheel,
            spin_joint: joint,
            heading_body: chassis,
            local_heading: turn * Vec3::X,
            local_hub: Vec3::ZERO,
            spin_sign: 1.0,
            radius: RADIUS,
            normal_stiffness: STIFFNESS,
            normal_damping: 5000.0,
            tire: tyre(spec.tyre),
        });
    }
    (
        Car {
            spec,
            chassis,
            wheels,
        },
        descs,
    )
}

fn cuboid(scene: &mut RigidScene, half: Vec3, pose: Transform) -> ColliderHandle {
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    ground.pose = pose;
    ground.friction = 1.0;
    scene.insert_collider(ground).unwrap()
}

/// Friction lanes across the flat ground's local X, which runs along world -Z:
/// 0.5 under the lane at world z = 24 and 1.0 elsewhere.
fn grid() -> FrictionGrid {
    FrictionGrid {
        origin: [-400.0, -400.0],
        cell_size: [4.0, 800.0],
        cols: 200,
        rows: 1,
        values: (0..200)
            .map(|i| if (93..=94).contains(&i) { 0.5 } else { 1.0 })
            .collect(),
    }
}

fn slope_at(x: Real, z: Real) -> Vec3 {
    let t = SLOPE.to_radians();
    Vec3::new(x * t.cos(), SLOPE_TOP - x * t.sin(), z)
}

/// The cars, in lanes along +X: a locked skid and a coast-down on flat ground,
/// a fixed-steer car, a locked skid on the 0.5 friction lane, and a parked and a
/// free car on the 10 degree slope.
fn specs() -> Vec<CarSpec> {
    let flat = |z: Real, tyre, role, speed, steer| CarSpec {
        at: Vec3::new(0.0, 0.0, z),
        tilt: 0.0,
        steer,
        tyre,
        role,
        speed,
    };
    let slope = |x: Real, z: Real, role| CarSpec {
        at: slope_at(x, z),
        tilt: SLOPE.to_radians(),
        steer: 0.0,
        tyre: Tyre::Brush,
        role,
        speed: 0.0,
    };
    vec![
        flat(0.0, Tyre::Brush, Role::Skid, 15.0, 0.0),
        flat(8.0, Tyre::Mf, Role::Coast, 20.0, 0.0),
        flat(16.0, Tyre::Mf, Role::Coast, 10.0, 4.0_f64.to_radians()),
        flat(24.0, Tyre::Brush, Role::Skid, 15.0, 0.0),
        slope(0.0, -27.0, Role::Parked),
        slope(-20.0, -33.0, Role::Rolling),
        flat(32.0, Tyre::Brush, Role::Pushed, 5.0, 0.0),
    ]
}

fn world(specs: &[CarSpec], gpu: Option<Arc<Engine>>, substeps: usize) -> (RigidWorld, Vec<Car>) {
    let mut scene = RigidScene::new().unwrap();
    let flat = cuboid(
        &mut scene,
        Vec3::new(400.0, 0.1, 400.0),
        Transform {
            position: -Vec3::Y * 0.1,
            rotation: Quat::from_rotation_y(std::f64::consts::FRAC_PI_2),
        },
    );
    let tilt = Quat::from_rotation_z(-SLOPE.to_radians());
    let slope = cuboid(
        &mut scene,
        Vec3::new(40.0, 0.1, 8.0),
        Transform {
            position: slope_at(0.0, -30.0) + tilt * (-Vec3::Y * 0.1),
            rotation: tilt,
        },
    );
    let mut cars = Vec::new();
    let mut descs = Vec::new();
    for &spec in specs {
        let (car, d) = insert_car(&mut scene, spec);
        cars.push(car);
        descs.extend(d);
    }
    let mut world = match gpu {
        Some(engine) => RigidWorld::from_scene_gpu(scene, engine).unwrap(),
        None => RigidWorld::from_scene(scene).unwrap(),
    };
    world.solver.substeps = substeps;
    world
        .wheels
        .register_ground(&world.scene, flat, Some(grid()))
        .unwrap();
    world
        .wheels
        .register_ground(&world.scene, slope, None)
        .unwrap();
    for d in descs {
        world.wheels.insert(&world.scene, d).unwrap();
    }
    (world, cars)
}

/// Locks the wheels: a velocity brake, or with `hold` a stiff position hold.
fn lock(world: &mut RigidWorld, car: &Car, hold: bool) {
    let motor = if hold {
        JointMotor {
            mode: JointTargetMode::Position,
            stiffness: 1.0e7,
            damping: 1.0e5,
            max_force: 1.0e4,
            ..Default::default()
        }
    } else {
        JointMotor {
            mode: JointTargetMode::Velocity,
            damping: 1.0e5,
            max_force: 5000.0,
            ..Default::default()
        }
    };
    for &(_, joint, _) in &car.wheels {
        world
            .scene
            .set_joint_motor(joint, JointAxis::AngX, motor)
            .unwrap();
    }
}

/// Sets the car moving at `speed` along +X, wheels rolling or locked.
fn launch(world: &mut RigidWorld, car: &Car, speed: Real, rolling: bool) {
    let v = Vec3::X * speed;
    world
        .scene
        .set_body_velocity(car.chassis, SpatialVector::new(v, Vec3::ZERO))
        .unwrap();
    for &(wheel, _, steer) in &car.wheels {
        let turn = Quat::from_rotation_y(steer);
        let spin = if rolling {
            (turn * Vec3::X).dot(v) / RADIUS
        } else {
            0.0
        };
        world
            .scene
            .set_body_velocity(wheel, SpatialVector::new(v, turn * -Vec3::Z * spin))
            .unwrap();
    }
}

/// Chassis speed along its heading, position and yaw of every car.
fn probe(world: &RigidWorld, cars: &[Car]) -> Vec<(Real, Vec3, Real)> {
    cars.iter()
        .map(|car| {
            let pose = world.scene.body_pose(car.chassis).unwrap();
            let heading = pose.rotation * Vec3::X;
            let v = world.scene.body_velocity(car.chassis).unwrap().linear;
            (
                v.dot(heading),
                pose.position,
                heading.z.atan2(heading.x).to_degrees(),
            )
        })
        .collect()
}

/// Probes at the launch and at 0.3, 0.5, 1.2 and 2.5 s after it, then the poses
/// of every body at the end.
struct Trace {
    probes: Vec<Vec<(Real, Vec3, Real)>>,
    poses: Vec<Transform>,
    seconds: Real,
}

const MARKS: [Real; 5] = [0.0, 0.3, 0.5, 1.2, RUN];

/// Applies [`PUSH`] along +X at the centre of each rear wheel of pushed cars.
fn push(world: &mut RigidWorld, cars: &[Car]) {
    for car in cars.iter().filter(|c| c.spec.role == Role::Pushed) {
        for &(wheel, _, _) in &car.wheels[2..] {
            let i = world.scene.body_index(wheel).unwrap().index();
            world.scene.state_mut().body_f.host_mut().unwrap()[i] =
                SpatialVector::new(Vec3::X * PUSH, Vec3::ZERO);
        }
    }
}

fn drive(world: &mut RigidWorld, cars: &[Car]) -> Trace {
    let start = Instant::now();
    let frames = |s: Real| (s / DT).round() as usize;
    for car in cars.iter().filter(|c| c.spec.role == Role::Parked) {
        lock(world, car, true);
    }
    for _ in 0..frames(SETTLE) {
        world.step(DT).unwrap();
    }
    for car in cars {
        match car.spec.role {
            Role::Skid => {
                lock(world, car, false);
                launch(world, car, car.spec.speed, false);
            }
            Role::Coast | Role::Pushed => launch(world, car, car.spec.speed, true),
            Role::Parked | Role::Rolling => {}
        }
    }
    let mut probes = vec![probe(world, cars)];
    let mut done = 0;
    for &mark in &MARKS[1..] {
        for _ in done..frames(mark) {
            push(world, cars);
            world.step(DT).unwrap();
        }
        done = frames(mark);
        probes.push(probe(world, cars));
    }
    let poses = world.scene.state().body_q.host().unwrap().to_vec();
    Trace {
        probes,
        poses,
        seconds: start.elapsed().as_secs_f64(),
    }
}

impl Trace {
    fn speed(&self, mark: usize, car: usize) -> Real {
        self.probes[mark][car].0
    }

    fn position(&self, mark: usize, car: usize) -> Vec3 {
        self.probes[mark][car].1
    }

    fn yaw(&self, mark: usize, car: usize) -> Real {
        self.probes[mark][car].2
    }

    /// Deceleration between two marks over g.
    fn decel(&self, car: usize, from: usize, to: usize) -> Real {
        (self.speed(from, car) - self.speed(to, car)) / (MARKS[to] - MARKS[from]) / 9.81
    }
}

/// Mean contact displacement `a |kappa|` of a car's held tyres and their mean
/// load.
fn held_slip(world: &RigidWorld, car: &Car) -> (Real, Real) {
    let samples = world.wheels.samples(&world.scene);
    let mine: Vec<_> = samples
        .iter()
        .filter(|s| car.wheels.iter().any(|w| w.0 == s.wheel))
        .collect();
    let n = mine.len() as Real;
    let kappa = mine.iter().map(|s| s.output.slip_ratio.abs()).sum::<Real>() / n;
    let fz = mine.iter().map(|s| s.output.fz).sum::<Real>() / n;
    (HALF_LENGTH * (fz / LOAD).sqrt() * kappa, fz)
}

/// Bound on the parked car's position gap between the device pass and the
/// f64 host law: the contact displacement times the relative f32 load error,
/// four round-offs of the hub coordinates through the normal stiffness, plus
/// one f32 step of each coordinate of the chassis position.
fn parity_bound(world: &RigidWorld, car: &Car) -> Real {
    let u = f32::EPSILON as Real / 2.0;
    let step = |x: Real| {
        if x == 0.0 {
            0.0
        } else {
            2.0_f64.powi(x.abs().log2().floor() as i32) * 2.0 * u
        }
    };
    let (shift, fz) = held_slip(world, car);
    let reach = car
        .wheels
        .iter()
        .map(|w| {
            world
                .scene
                .body_pose(w.0)
                .unwrap()
                .position
                .abs()
                .max_element()
        })
        .fold(0.0, Real::max);
    let law = shift * 4.0 * u * reach * STIFFNESS / fz;
    let p = world.scene.body_pose(car.chassis).unwrap().position;
    law + Vec3::new(step(p.x), step(p.y), step(p.z)).length()
}

fn timed<T>(label: &str, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let out = f();
    println!("{label}: {:.2} s", start.elapsed().as_secs_f64());
    out
}

#[test]
#[ignore = "requires GPU adapter"]
fn device_wheels_match_closed_forms_and_the_cpu_deterministically() {
    let specs = specs();
    let (mut cpu, cars) = world(&specs, None, SUBSTEPS);
    let host = timed("cpu run", || drive(&mut cpu, &cars));
    for (car, at) in [(0, 0.0), (3, 0.0), (1, 0.0), (5, 0.5)] {
        let mark = MARKS.iter().position(|&m| m == at).unwrap_or(0);
        println!(
            "cpu car {car}: speed {:.4} -> {:.4}, a/g 0.3-1.2 s {:.5}",
            host.speed(mark, car),
            host.speed(4, car),
            host.decel(car, 1, 3)
        );
    }
    println!(
        "cpu slope: parked drift {:.2e} m, rolling a {:.5} m/s2, corner yaw {:.4} deg, pushed a {:.5} m/s2",
        (host.position(4, 4) - host.position(2, 4)).length(),
        -host.decel(5, 2, 4) * 9.81,
        host.yaw(4, 2) - host.yaw(0, 2),
        -host.decel(6, 2, 4) * 9.81
    );
    let engine = timed("engine", || {
        Arc::new(Engine::new_gpu().expect("GPU adapter"))
    });
    let (mut gpu, _) = timed("device world", || {
        world(&specs, Some(engine.clone()), SUBSTEPS)
    });
    let (mut again, _) = timed("second device world", || {
        world(&specs, Some(engine.clone()), SUBSTEPS)
    });
    let device = timed("device run", || drive(&mut gpu, &cars));
    let repeat = timed("second device run", || drive(&mut again, &cars));
    println!(
        "frame ms over {} frames: cpu {:.2} device {:.2}",
        ((SETTLE + RUN) / DT).round(),
        1000.0 * host.seconds * DT / (SETTLE + RUN),
        1000.0 * device.seconds * DT / (SETTLE + RUN)
    );

    // Locked skids: mu g on full and on the half-friction lane.
    for (car, mu) in [(0, 1.0), (3, 0.5)] {
        let [c, d] = [&host, &device].map(|t| t.decel(car, 1, 3));
        println!("skid mu {mu}: a/g cpu {c:.5} device {d:.5}");
        assert!((d / mu - 1.0).abs() < 0.01, "device a/(mu g) {}", d / mu);
        assert!((d / c - 1.0).abs() < 0.002, "device vs cpu {d} {c}");
    }
    let samples = gpu.wheels.samples(&gpu.scene);
    assert_eq!(samples.len(), 4 * specs.len() * SUBSTEPS);
    for s in samples.iter().filter(|s| s.dt > 0.0 && s.output.fz > 0.0) {
        assert!((s.dt - DT / SUBSTEPS as Real).abs() < 1e-12);
    }

    // MF coast-down and fixed-steer cornering against the CPU twin.
    let lost = [&host, &device].map(|t| t.speed(0, 1) - t.speed(4, 1));
    let gap = (host.position(4, 1) - device.position(4, 1)).length();
    println!(
        "coast: lost cpu {:.5} device {:.5} m/s, gap {gap:.2e} m",
        lost[0], lost[1]
    );
    assert!(lost[0] > 0.05, "rolling resistance slows the car: {lost:?}");
    assert!((lost[1] / lost[0] - 1.0).abs() < 0.01, "coast {lost:?}");
    assert!(gap < 0.01, "coast gap {gap}");
    let turned = [&host, &device].map(|t| t.yaw(4, 2) - t.yaw(0, 2));
    let gap = (host.position(4, 2) - device.position(4, 2)).length();
    println!(
        "corner: yaw cpu {:.4} device {:.4} deg, gap {gap:.2e} m",
        turned[0], turned[1]
    );
    assert!(turned[0].abs() > 20.0, "the car turns: {turned:?}");
    assert!((turned[1] / turned[0] - 1.0).abs() < 0.01, "yaw {turned:?}");
    assert!(gap < 0.02, "corner gap {gap}");

    // Slope: the parked car holds, the free car rolls at g sin(theta) over the
    // rolling mass.
    let drift = [&host, &device].map(|t| (t.position(4, 4) - t.position(2, 4)).length());
    let rolled = [&host, &device].map(|t| -t.decel(5, 2, 4) * 9.81);
    let spin = 4.0 / (RADIUS * (RADIUS - LOAD / STIFFNESS / 3.0));
    let total = CHASSIS + 4.0 * WHEEL;
    let expected = 9.81 * SLOPE.to_radians().sin() * total / (total + spin);
    println!(
        "slope: parked drift cpu {:.2e} device {:.2e} m, rolling a / closed form cpu {:.5} device {:.5}",
        drift[0],
        drift[1],
        rolled[0] / expected,
        rolled[1] / expected
    );
    let shift = held_slip(&cpu, &cars[4]).0;
    assert!(
        drift[0] < shift,
        "cpu parked car slides {} over {shift}",
        drift[0]
    );
    assert!(
        (rolled[1] / expected - 1.0).abs() < 0.01,
        "device rolling {rolled:?}"
    );
    assert!(
        (rolled[1] / rolled[0] - 1.0).abs() < 0.002,
        "device vs cpu {rolled:?}"
    );

    // Parked car against the f64 host law on the same GPU runtime, both
    // evaluating every substep of 1/240 s.
    let parked = [specs[4]];
    let [(mut on, cars), (mut off, _)] = [true, false].map(|device| {
        let (mut w, cars) = world(&parked, Some(engine.clone()), 4);
        w.wheels.set_device(device);
        (w, cars)
    });
    let held = [drive(&mut on, &cars), drive(&mut off, &cars)];
    let bound = parity_bound(&off, &cars[0]);
    let gap = (2..MARKS.len())
        .map(|m| (held[0].position(m, 0) - held[1].position(m, 0)).length())
        .fold(0.0, Real::max);
    let creep = held
        .each_ref()
        .map(|t| (t.position(4, 0) - t.position(3, 0)).length());
    println!(
        "parked on the GPU runtime: device vs host law gap {gap:.2e} m (bound {bound:.2e}), creep 1.2-2.5 s device {:.2e} host law {:.2e} m",
        creep[0], creep[1]
    );
    assert!(gap <= bound, "parked device vs host law {gap} over {bound}");

    // Pushed car: the applied wheel forces survive the device pass.
    let pushed = [&host, &device].map(|t| -t.decel(6, 2, 4) * 9.81);
    let expected = 2.0 * PUSH / (total + spin);
    println!(
        "pushed: a / closed form cpu {:.5} device {:.5}",
        pushed[0] / expected,
        pushed[1] / expected
    );
    assert!(
        (pushed[1] / expected - 1.0).abs() < 0.01,
        "device pushed {pushed:?}"
    );
    assert!(
        (pushed[1] / pushed[0] - 1.0).abs() < 0.002,
        "device vs cpu {pushed:?}"
    );

    // Run to run, the device is bitwise deterministic.
    assert_eq!(device.poses.len(), repeat.poses.len());
    for (a, b) in device.poses.iter().zip(&repeat.poses) {
        assert_eq!(a.position.to_array(), b.position.to_array());
        assert_eq!(a.rotation.to_array(), b.rotation.to_array());
    }

    // A device frame is one segment: its state uploads once, the host wheel
    // path uploads once per segment of at most 1/240 s.
    gpu.step(DT).unwrap();
    again.wheels.set_device(false);
    again.step(DT).unwrap();
    let uploads = [&gpu, &again].map(|w| w.gpu_diagnostics().unwrap().last_state_upload_bytes);
    println!(
        "state upload bytes per frame: device {} host {}",
        uploads[0], uploads[1]
    );
    assert_eq!(uploads[1], 4 * uploads[0]);

    // Frame times of the device pass and the host wheel path on one world.
    let frames = 30;
    let mut ms = [0.0; 2];
    for (i, device) in [true, false].into_iter().enumerate() {
        gpu.wheels.set_device(device);
        let start = Instant::now();
        for _ in 0..frames {
            gpu.step(DT).unwrap();
        }
        ms[i] = 1000.0 * start.elapsed().as_secs_f64() / frames as Real;
    }
    println!(
        "frame ms with {} wheels: device {:.2} host {:.2}",
        4 * specs.len(),
        ms[0],
        ms[1]
    );
}
