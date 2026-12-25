//! GPU strands coupled to rigid bodies, step for step against the CPU coupling, plus the
//! physical checks of the CPU tests on the GPU result. Run with `make test-strands-rigid-gpu`.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_geometry::convex_cut::ConvexCell;
use molla_math::{Mat3, Quat, Transform, Vec3};
use molla_sim::MassProperties;
use molla_sim::runtime::{BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry};
use molla_solvers::coupling::{self, StrandRigid, box_cell};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::strands::{
    BodyPin, Bond, BondMaterial, Fiber, GpuStrands, Pin, RigidCoupling, RigidProxy, StepConfig,
    StrandModel, step_coupled, step_cpu,
};

const DT: f64 = 1.0 / 240.0;
const G: f64 = 9.81;

fn engine() -> Engine {
    Engine::new_gpu().expect("GPU adapter required")
}

fn rope_material() -> BondMaterial {
    BondMaterial {
        translation: Vec3::splat(1e-8),
        rotation: Vec3::splat(0.05),
        force_limit: Vec3::splat(1e7),
        torque_limit: Vec3::splat(1e7),
        damage_rate: 0.0,
        damping: 2.0,
    }
}

/// Rope of prism fibers between `start` and `start + count * length` along `axis`.
fn rope(start: Vec3, axis: Vec3, count: usize, length: f64, material: BondMaterial) -> StrandModel {
    let along = Quat::from_rotation_arc(Vec3::Z, axis);
    let fibers: Vec<_> = (0..count)
        .map(|i| {
            Fiber::new(
                i as u64,
                ConvexCell::prism(0.012, length, 8).unwrap(),
                1100.0,
                Transform::new(start + axis * length * (i as f64 + 0.5), along),
            )
            .unwrap()
        })
        .collect();
    let bonds = (1..count)
        .map(|i| {
            let joint = start + axis * length * i as f64;
            let anchors = [
                fibers[i - 1].rest.inverse_transform_point(joint),
                fibers[i].rest.inverse_transform_point(joint),
            ];
            Bond::new(i as u64, [&fibers[i - 1], &fibers[i]], anchors, material).unwrap()
        })
        .collect();
    StrandModel::new(fibers, bonds).unwrap()
}

fn rope_mass(model: &StrandModel) -> f64 {
    model.fibers().iter().map(|f| f.mass.mass).sum()
}

fn still_air() -> StepConfig {
    StepConfig {
        dt: DT,
        iterations: 24,
        air_damping: 0.0,
        ground_height: None,
        ..StepConfig::default()
    }
}

fn free_body(world: &mut RigidWorld, pose: Transform, mass: f64, half: Vec3) -> BodyHandle {
    let s = half * 2.0;
    let inertia = Vec3::new(
        s.y * s.y + s.z * s.z,
        s.x * s.x + s.z * s.z,
        s.x * s.x + s.y * s.y,
    ) * (mass / 12.0);
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: molla_sim::BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(inertia),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    desc.parent = Some(body);
    desc.friction = 0.8;
    world.scene.insert_collider(desc).unwrap();
    body
}

/// Largest distance between matching fiber centres of two models.
fn fiber_gap(a: &StrandModel, b: &StrandModel) -> f64 {
    a.fibers()
        .iter()
        .zip(b.fibers())
        .map(|(x, y)| x.center().distance(y.center()))
        .fold(0.0, f64::max)
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-strands-rigid-gpu`"]
fn pin_on_a_moving_body_pulls_like_the_cpu_and_the_rope_inertia() {
    let engine = engine();
    let top = Vec3::new(0.0, 2.0, 0.0);
    let mut cpu = rope(top - Vec3::Y * 0.6, Vec3::Y, 6, 0.1, rope_material());
    let mass = rope_mass(&cpu);
    let mut gpu = GpuStrands::new(&engine, cpu.clone()).unwrap();
    let (amplitude, omega) = (0.05, std::f64::consts::TAU * 1.5);
    let at = |t: f64| {
        RigidProxy::kinematic(
            Transform::from_translation(top + Vec3::Y * amplitude * (omega * t).sin()),
            Vec3::Y * amplitude * omega * (omega * t).cos(),
            Vec3::ZERO,
            Vec::new(),
        )
    };
    let pin = BodyPin::at(&cpu.fibers()[5], 0, &at(0.0), top, 1e-8, None);
    let (mut worst, mut gap): (f64, f64) = (0.0, 0.0);
    for step in 1..=480 {
        let t = step as f64 * DT;
        let coupling = || RigidCoupling {
            bodies: vec![at(t)],
            pins: vec![pin],
            contact_margin: 0.0,
        };
        let (mut a, mut b) = (coupling(), coupling());
        let expected = step_coupled(&mut cpu, still_air(), &mut a).unwrap();
        let report = gpu.step_coupled(&engine, still_air(), &mut b).unwrap();
        gap = gap.max((report.pins[0].force - expected.pins[0].force).length() / (mass * G));
        if t > 0.5 {
            let accel = -amplitude * omega * omega * (omega * t).sin();
            worst = worst.max((report.pins[0].force.y + mass * (G + accel)).abs() / (mass * G));
        }
    }
    let fibers = fiber_gap(&cpu, &gpu.snapshot(&engine).unwrap());
    println!(
        "moving pin: GPU pin force error {:.4}% of the rope weight, CPU-GPU pin gap {:.2e} of \
         the weight, fiber gap {fibers:.2e} m",
        worst * 100.0,
        gap
    );
    assert!(worst < 0.02, "GPU pin force error {:.3}%", worst * 100.0);
    assert!(
        gap < 1e-2,
        "GPU pin force is {gap:.2e} of the rope weight off the CPU"
    );
    assert!(fibers < 1e-4, "GPU rope is {fibers:.2e} m off the CPU rope");
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-strands-rigid-gpu`"]
fn rope_and_dynamic_body_accelerate_together_like_the_cpu() {
    let engine = engine();
    let (body_mass, lift) = (2.0, 30.0);
    let half = Vec3::new(0.1, 0.05, 0.1);
    let top = Vec3::new(0.0, 2.0, 0.0);
    let world = || {
        let mut world = RigidWorld::new().unwrap();
        let body = free_body(
            &mut world,
            Transform::from_translation(top + Vec3::Y * half.y),
            body_mass,
            half,
        );
        coupling::add_wrench(&mut world, body, Vec3::Y * lift, Vec3::ZERO).unwrap();
        (world, body)
    };
    let (mut cpu_world, body) = world();
    let (mut gpu_world, _) = world();
    let mut cpu = rope(top - Vec3::Y * 0.6, Vec3::Y, 6, 0.1, rope_material());
    let mass = rope_mass(&cpu);
    let mut gpu = GpuStrands::new(&engine, cpu.clone()).unwrap();
    let proxy = coupling::strand_proxy(&cpu_world, body).unwrap();
    let coupled = StrandRigid {
        bodies: vec![body],
        pins: vec![BodyPin::at(&cpu.fibers()[5], 0, &proxy, top, 1e-8, None)],
        contact_margin: 0.0,
        static_colliders: false,
    };
    let total = body_mass + mass;
    let accel = lift / total - G;
    let (mut gap, mut pull_gap): (f64, f64) = (0.0, 0.0);
    let mut samples = Vec::new();
    for step in 1..=360 {
        let expected = coupled.step(&mut cpu_world, &mut cpu, still_air()).unwrap();
        let report = coupled
            .step_gpu(&mut gpu_world, &mut gpu, &engine, still_air())
            .unwrap();
        let v = |world: &RigidWorld| coupling::body_state(world, body).unwrap().linear_velocity;
        gap = gap.max((v(&gpu_world) - v(&cpu_world)).length());
        pull_gap =
            pull_gap.max((report.pins[0].force - expected.pins[0].force).length() / (mass * G));
        if step > 120 {
            samples.push((step as f64 * DT, v(&gpu_world).y, report.pins[0].force.y));
        }
    }
    let (t0, v0, _) = samples[0];
    let (t1, v1, _) = *samples.last().unwrap();
    let measured = (v1 - v0) / (t1 - t0);
    let pull = samples.iter().map(|s| s.2).sum::<f64>() / samples.len() as f64;
    let expected = -mass * lift / total;
    println!(
        "two-way on the GPU: body accel {measured:.4} vs {accel:.4} m/s^2, pin {pull:.5} vs \
         {expected:.5} N; CPU-GPU body velocity gap {gap:.2e} m/s, pin gap {pull_gap:.2e} of the weight"
    );
    assert!(
        (measured - accel).abs() < 0.01 * (accel + G),
        "body acceleration {measured:.4}"
    );
    assert!(
        (pull - expected).abs() < 0.01 * expected.abs(),
        "mean pin force {pull:.5}"
    );
    assert!(gap < 1e-3, "GPU body is {gap:.2e} m/s off the CPU body");
    assert!(
        pull_gap < 1e-2,
        "GPU pin force is {pull_gap:.2e} of the rope weight off the CPU"
    );
}

const PLANKS: usize = 16;
const PITCH: f64 = 0.25;
const SPAN: f64 = 3.6;
const DECK_Y: f64 = 2.5;
const PLANK_HALF: Vec3 = Vec3::new(PITCH * 0.5, 0.01, 0.3);
const PLANK_DENSITY: f64 = 150.0;
const BOX_MASS: f64 = 5.0;
const BOX_HALF: Vec3 = Vec3::new(0.2, 0.1, 0.2);

/// Plank bridge pinned between two fixed decks, released from a V.
fn bridge() -> StrandModel {
    let half_span = SPAN * 0.5;
    let length = PLANKS as f64 * PITCH;
    let drop = ((length * 0.5).powi(2) - half_span.powi(2)).sqrt();
    let left = Vec3::new(-half_span, DECK_Y, 0.0);
    let right = Vec3::new(half_span, DECK_Y, 0.0);
    let bottom = Vec3::new(0.0, DECK_Y - drop, 0.0);
    let points: Vec<Vec3> = (0..=PLANKS)
        .map(|k| {
            let t = k as f64 / PLANKS as f64;
            if t <= 0.5 {
                left.lerp(bottom, 2.0 * t)
            } else {
                bottom.lerp(right, 2.0 * t - 1.0)
            }
        })
        .collect();
    let plank = box_cell(PLANK_HALF).unwrap();
    let deck = box_cell(Vec3::new(0.5, PLANK_HALF.y, PLANK_HALF.z)).unwrap();
    let decks = [left - Vec3::X * 0.5, right + Vec3::X * 0.5];
    let mut fibers = Vec::new();
    for (i, center) in decks.iter().enumerate() {
        let pose = Transform::from_translation(*center);
        let mut fiber = Fiber::new(i as u64, deck.clone(), PLANK_DENSITY, pose).unwrap();
        fiber.pin = Some(Pin {
            local_point: Vec3::ZERO,
            pose,
        });
        fibers.push(fiber);
    }
    for k in 0..PLANKS {
        let d = points[k + 1] - points[k];
        let pose = Transform::new(
            (points[k] + points[k + 1]) * 0.5,
            Quat::from_rotation_arc(Vec3::X, d.normalize()),
        );
        fibers.push(Fiber::new(2 + k as u64, plank.clone(), PLANK_DENSITY, pose).unwrap());
    }
    let material = BondMaterial {
        translation: Vec3::splat(1e-8),
        rotation: Vec3::new(1e-4, 1e-4, 1.0),
        force_limit: Vec3::splat(1e7),
        torque_limit: Vec3::splat(1e7),
        damage_rate: 0.0,
        damping: 1.5,
    };
    let chain: Vec<usize> = std::iter::once(0)
        .chain(2..2 + PLANKS)
        .chain(std::iter::once(1))
        .collect();
    let bonds = chain
        .windows(2)
        .enumerate()
        .map(|(n, pair)| {
            let (a, b) = (&fibers[pair[0]], &fibers[pair[1]]);
            let joint = points[n];
            let anchors = [
                a.rest.inverse_transform_point(joint),
                b.rest.inverse_transform_point(joint),
            ];
            Bond::new(n as u64, [a, b], anchors, material).unwrap()
        })
        .collect();
    StrandModel::new(fibers, bonds).unwrap()
}

/// Sag of an inextensible catenary of length `length` and weight `w` per metre between level
/// supports `span` apart, carrying the point load `load` at mid-span.
fn loaded_catenary_sag(span: f64, length: f64, w: f64, load: f64) -> f64 {
    let shape = |a: f64| {
        let u0 = (load / (2.0 * a * w)).asinh();
        (u0, span / (2.0 * a) + u0)
    };
    let (mut lo, mut hi) = (1e-6 * span, 1e6 * span);
    for _ in 0..300 {
        let a = (lo * hi).sqrt();
        let (u0, u1) = shape(a);
        if a * (u1.sinh() - u0.sinh()) > 0.5 * length {
            lo = a;
        } else {
            hi = a;
        }
    }
    let a = (lo * hi).sqrt();
    let (u0, u1) = shape(a);
    a * (u1.cosh() - u0.cosh())
}

fn lowest_hinge(model: &StrandModel) -> f64 {
    model
        .bonds()
        .iter()
        .map(|b| {
            let fiber = model.fiber(b.fibers[0]).unwrap();
            fiber.motion.pose.transform_point(b.anchors[0]).y
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-strands-rigid-gpu`"]
fn plank_bridge_carries_a_box_like_the_cpu() {
    let engine = engine();
    let config = StepConfig {
        dt: DT,
        iterations: 32,
        air_damping: 1.0,
        ground_height: None,
        ..StepConfig::default()
    };
    let mut cpu = bridge();
    for _ in 0..480 {
        step_cpu(&mut cpu, config).unwrap();
    }
    let mut gpu = GpuStrands::new(&engine, cpu.clone()).unwrap();
    let start = Vec3::new(0.0, lowest_hinge(&cpu) + BOX_HALF.y + 0.1, 0.0);
    let world = || {
        let mut world = RigidWorld::new().unwrap();
        let body = free_body(
            &mut world,
            Transform::from_translation(start),
            BOX_MASS,
            BOX_HALF,
        );
        (world, body)
    };
    let (mut cpu_world, body) = world();
    let (mut gpu_world, _) = world();
    let coupled = StrandRigid {
        bodies: vec![body],
        pins: Vec::new(),
        contact_margin: 0.005,
        static_colliders: false,
    };
    let steps = 2400;
    let (mut gap, mut first_contact, mut miscounted) = (0.0_f64, None, 0);
    let mut support = Vec::new();
    for step in 0..steps {
        let expected = coupled.step(&mut cpu_world, &mut cpu, config).unwrap();
        let report = coupled
            .step_gpu(&mut gpu_world, &mut gpu, &engine, config)
            .unwrap();
        let com = |world: &RigidWorld| coupling::body_state(world, body).unwrap().com();
        gap = gap.max(com(&gpu_world).distance(com(&cpu_world)));
        if report.contacts != expected.contacts {
            miscounted += 1;
        }
        if first_contact.is_none() && report.contacts > 0 {
            first_contact = Some((step, report.contacts, expected.contacts));
        }
        if step >= steps - 240 {
            support.push(report.bodies[0].linear_impulse.y / DT);
        }
    }
    let model = gpu.snapshot(&engine).unwrap();
    let fibers = fiber_gap(&cpu, &model);
    let planks: f64 = model.fibers()[2..].iter().map(|f| f.mass.mass).sum();
    let length = PLANKS as f64 * PITCH;
    let expected = loaded_catenary_sag(SPAN, length, planks * G / length, BOX_MASS * G);
    let sag = DECK_Y - lowest_hinge(&model);
    let held = support.iter().sum::<f64>() / support.len() as f64;
    let speed = coupling::body_state(&gpu_world, body)
        .unwrap()
        .linear_velocity
        .length();
    println!(
        "GPU bridge: sag {sag:.4} m vs loaded catenary {expected:.4} m ({:+.2}%), box held \
         {held:.3} of {:.3} N, box speed {speed:.4} m/s; CPU-GPU box gap {:.3} mm, plank gap \
         {:.3} mm, first contact (step, GPU, CPU) {first_contact:?}, {miscounted} of {steps} \
         steps with other contact counts",
        100.0 * (sag / expected - 1.0),
        BOX_MASS * G,
        gap * 1e3,
        fibers * 1e3
    );
    assert!(
        (sag / expected - 1.0).abs() < 0.05,
        "GPU sag {sag:.4} m vs {expected:.4} m"
    );
    assert!(
        (held / (BOX_MASS * G) - 1.0).abs() < 0.02,
        "GPU bridge holds {held:.3} N"
    );
    assert!(speed < 0.05, "box still moves at {speed} m/s");
    assert!(gap < 1e-3, "GPU box is {:.3} mm off the CPU box", gap * 1e3);
    assert!(
        fibers < 1e-3,
        "GPU planks are {:.3} mm off the CPU planks",
        fibers * 1e3
    );
}

fn fixed(world: &mut RigidWorld, pose: Transform, geometry: ColliderGeometry) {
    let body = world
        .scene
        .insert_body(BodyDesc {
            kind: BodyKind::Fixed,
            params: molla_sim::BodyParams::new().with_pose(pose),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(body);
    desc.friction = 0.6;
    world.scene.insert_collider(desc).unwrap();
}

/// Two overlapping balls whose groove holds the rope, and their radius.
const BALLS: [Vec3; 2] = [Vec3::new(-0.25, 0.12, -0.07), Vec3::new(-0.25, 0.12, 0.07)];
const BALL_RADIUS: f64 = 0.1;
const CAPSULE: (Vec3, f64, f64) = (Vec3::new(0.25, 0.08, 0.0), 0.2, 0.06);

/// Static balls, a capsule along Z and the plane y = 0.
fn obstacles() -> RigidWorld {
    let mut world = RigidWorld::new().unwrap();
    for centre in BALLS {
        fixed(
            &mut world,
            Transform::from_translation(centre),
            ColliderGeometry::Ball {
                radius: BALL_RADIUS,
            },
        );
    }
    fixed(
        &mut world,
        Transform::new(
            CAPSULE.0,
            Quat::from_rotation_x(std::f64::consts::FRAC_PI_2),
        ),
        ColliderGeometry::Capsule {
            half_height: CAPSULE.1,
            radius: CAPSULE.2,
        },
    );
    let mut plane = ColliderDesc::new(ColliderGeometry::Plane { normal: Vec3::Y });
    plane.friction = 0.8;
    world.scene.insert_collider(plane).unwrap();
    world
}

/// Deepest vertex of `model` inside a ball, the capsule or below the plane.
fn deepest(model: &StrandModel) -> f64 {
    let mut deepest: f64 = 0.0;
    for fiber in model.fibers() {
        for v in fiber.shape.vertices() {
            let p = fiber.motion.pose.transform_point(*v);
            let along = (p.z - CAPSULE.0.z).clamp(-CAPSULE.1, CAPSULE.1);
            let axis = Vec3::new(CAPSULE.0.x, CAPSULE.0.y, CAPSULE.0.z + along);
            deepest = BALLS
                .iter()
                .map(|c| BALL_RADIUS - p.distance(*c))
                .fold(deepest, f64::max)
                .max(CAPSULE.2 - p.distance(axis))
                .max(-p.y);
        }
    }
    deepest
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-strands-rigid-gpu`"]
fn rope_on_balls_a_capsule_and_a_plane_rests_like_the_cpu() {
    let engine = engine();
    let mut cpu = rope(
        Vec3::new(-0.72, 0.35, 0.0),
        Vec3::X,
        24,
        0.06,
        BondMaterial {
            rotation: Vec3::splat(20.0),
            ..rope_material()
        },
    );
    let mut gpu = GpuStrands::new(&engine, cpu.clone()).unwrap();
    let (mut cpu_world, mut gpu_world) = (obstacles(), obstacles());
    let coupled = StrandRigid {
        bodies: Vec::new(),
        pins: Vec::new(),
        contact_margin: 0.005,
        static_colliders: true,
    };
    let config = StepConfig {
        air_damping: 0.5,
        ..still_air()
    };
    let (mut gap, mut sink, mut miscounted) = (0.0_f64, 0.0_f64, 0);
    let mut contacts = 0;
    for step in 0..480 {
        let expected = coupled.step(&mut cpu_world, &mut cpu, config).unwrap();
        let report = coupled
            .step_gpu(&mut gpu_world, &mut gpu, &engine, config)
            .unwrap();
        if report.contacts != expected.contacts {
            miscounted += 1;
        }
        contacts = report.contacts;
        if step % 24 == 23 {
            let model = gpu.snapshot(&engine).unwrap();
            gap = gap.max(fiber_gap(&cpu, &model));
            sink = sink.max(deepest(&model));
        }
    }
    let model = gpu.snapshot(&engine).unwrap();
    let speed = model
        .fibers()
        .iter()
        .map(|f| f.motion.linear_velocity.length())
        .fold(0.0, f64::max);
    let on_ball = model
        .fibers()
        .iter()
        .map(|f| f.center().y)
        .fold(0.0, f64::max);
    let reach = BALL_RADIUS + 0.012;
    let groove = BALLS[0].y + (reach * reach - BALLS[0].z * BALLS[0].z).sqrt();
    println!(
        "GPU drape: deepest {:.3} mm, highest fiber {on_ball:.4} m (groove {groove:.4} m), speed {speed:.2e} m/s, \
         {contacts} contacts; CPU-GPU fiber gap {:.3} mm, {miscounted} of 480 steps with other \
         contact counts",
        sink * 1e3,
        gap * 1e3
    );
    assert!(
        sink < 3e-3,
        "GPU rope sinks {:.2} mm into an obstacle",
        sink * 1e3
    );
    assert!(
        (on_ball - groove).abs() < 0.01,
        "the rope does not rest in the groove at {groove:.4} m: highest fiber at {on_ball:.4} m"
    );
    assert!(speed < 0.05, "GPU rope still moves at {speed} m/s");
    assert!(
        gap < 1e-3,
        "GPU rope is {:.3} mm off the CPU rope",
        gap * 1e3
    );
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-strands-rigid-gpu`"]
fn welded_pin_turns_the_rope_with_a_spinning_body_like_the_cpu() {
    let engine = engine();
    let (body_mass, half) = (2.0, Vec3::new(0.1, 0.05, 0.1));
    let top = Vec3::new(0.0, 2.0, 0.0);
    let mut cpu = rope(top - Vec3::Y * 0.6, Vec3::Y, 6, 0.1, rope_material());
    let mass = rope_mass(&cpu);
    let world = || {
        let mut world = RigidWorld::new().unwrap();
        let body = free_body(
            &mut world,
            Transform::from_translation(top + Vec3::Y * half.y),
            body_mass,
            half,
        );
        let weight = Vec3::Y * (body_mass + mass) * G;
        coupling::add_wrench(&mut world, body, weight, Vec3::ZERO).unwrap();
        coupling::apply_impulse(&mut world, body, Vec3::ZERO, Vec3::Y * 0.04).unwrap();
        (world, body)
    };
    let (mut cpu_world, body) = world();
    let (mut gpu_world, _) = world();
    let mut gpu = GpuStrands::new(&engine, cpu.clone()).unwrap();
    let proxy = coupling::strand_proxy(&cpu_world, body).unwrap();
    let weld = Some(Vec3::splat(1e-6));
    let pin = BodyPin::at(&cpu.fibers()[5], 0, &proxy, top, 1e-8, weld);
    let coupled = StrandRigid {
        bodies: vec![body],
        pins: vec![pin],
        contact_margin: 0.0,
        static_colliders: false,
    };
    let (mut spin_gap, mut torque_gap, mut torque) = (0.0_f64, 0.0_f64, 0.0_f64);
    for _ in 0..240 {
        let expected = coupled.step(&mut cpu_world, &mut cpu, still_air()).unwrap();
        let report = coupled
            .step_gpu(&mut gpu_world, &mut gpu, &engine, still_air())
            .unwrap();
        let w = |world: &RigidWorld| coupling::body_state(world, body).unwrap().angular_velocity;
        spin_gap = spin_gap.max((w(&gpu_world) - w(&cpu_world)).length());
        torque_gap = torque_gap.max((report.pins[0].torque - expected.pins[0].torque).length());
        torque = torque.max(expected.pins[0].torque.length());
    }
    let model = gpu.snapshot(&engine).unwrap();
    let state = coupling::body_state(&gpu_world, body).unwrap();
    let relative = model.fibers()[5].motion.pose.rotation.conjugate() * state.pose.rotation;
    let twist = relative.angle_between(pin.rest_rotation);
    println!(
        "weld on the GPU: top fiber {twist:.2e} rad off the body, body spin {:.4} rad/s, peak \
         weld torque {torque:.4} N m; CPU-GPU spin gap {spin_gap:.2e} rad/s, torque gap \
         {torque_gap:.2e} N m",
        state.angular_velocity.y
    );
    assert!(torque > 1e-3, "the weld carries no torque");
    assert!(twist < 0.01, "the top fiber turns {twist} rad off the body");
    assert!(
        spin_gap < 1e-3,
        "GPU spin is {spin_gap:.2e} rad/s off the CPU"
    );
    assert!(
        torque_gap < 0.02 * torque,
        "GPU weld torque is {torque_gap:.2e} N m off the CPU"
    );
}
