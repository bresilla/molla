//! The wheel kernel alone against the host wheel law, on fixed wheel states.

use super::*;
use crate::rigid_world::RigidWorld;
use crate::wheel_forces::{FrictionGrid, WheelDesc};
use molla_math::{Mat3, Quat, Transform};
use molla_sim::runtime::{BodyDesc, ColliderDesc, JointDesc};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_vehicle::{BrushTire, MagicFormula, MfCoefficients, TireModel};

const RADIUS: Real = 0.3;
const LOAD: Real = 3000.0;
const STIFFNESS: Real = 150_000.0;
const FLAT_YAW: Real = 0.5;
const SLOPE_AT: Vec3 = Vec3::new(25.0, 0.0, 0.0);
const SLOPE: Real = 0.18;
const SUBSTEPS: usize = 2;
/// Unit round-off of f32.
const ROUND_OFF: Real = f32::EPSILON as Real / 2.0;
/// Largest coordinate of the bench (m), the far edge of the slope.
const REACH: Real = 31.0;
/// Bound on every scaled gap: four round-offs of the largest coordinate in the
/// penetration, through the normal stiffness, over the load.
const BOUND: Real = 4.0 * ROUND_OFF * REACH * STIFFNESS / LOAD;
/// Bound on the relaxed slips: the force bound through the smallest slip
/// stiffness per load of the bench's tyres.
const SLIP_BOUND: Real = BOUND / 8.0;
const BASE: SpatialVector = SpatialVector {
    linear: Vec3::new(10.0, -20.0, 30.0),
    angular: Vec3::new(1.0, 2.0, -3.0),
};

#[derive(Clone, Copy)]
enum Tyre {
    Brush,
    Mf,
}

/// One wheel on its own chassis, placed `sink` into the ground at `at`.
#[derive(Clone, Copy)]
struct Case {
    at: [Real; 2],
    slope: bool,
    yaw: Real,
    camber: Real,
    tyre: Tyre,
    /// Hub velocity along the heading, across it and into the ground (m/s).
    velocity: [Real; 3],
    /// Spin over free rolling, minus one.
    slip: Real,
    sink: Real,
    transient: [Real; 2],
    spin_sign: Real,
    inertia: Real,
}

const CASE: Case = Case {
    at: [0.0, 0.0],
    slope: false,
    yaw: 0.0,
    camber: 0.0,
    tyre: Tyre::Brush,
    velocity: [0.0; 3],
    slip: 0.0,
    sink: 0.02,
    transient: [0.0; 2],
    spin_sign: 1.0,
    inertia: 1.0,
};

/// Driving, cornering with camber, braking on MF, creeping, parked on the
/// slope, a light wheel, a wheel off every ground, one above the ground, a
/// locked wheel creeping on a built-up braking slip, a lightly loaded locked
/// wheel, one reversing, held brush and MF wheels creeping backwards, and brush
/// and MF wheels rolling on held slips at half the standstill weight.
fn cases() -> Vec<Case> {
    vec![
        Case {
            at: [3.0, 2.0],
            yaw: 0.4,
            velocity: [12.0, 0.0, 0.0],
            slip: 0.05,
            transient: [0.01, 0.0],
            ..CASE
        },
        Case {
            at: [-4.0, 3.0],
            yaw: -0.3,
            camber: 0.05,
            velocity: [8.0, 0.7, 0.05],
            sink: 0.03,
            transient: [0.0, 0.05],
            spin_sign: -1.0,
            ..CASE
        },
        Case {
            at: [1.0, -5.0],
            yaw: 1.2,
            tyre: Tyre::Mf,
            velocity: [15.0, -0.8, -0.1],
            slip: -0.1,
            sink: 0.025,
            transient: [-0.05, -0.02],
            ..CASE
        },
        Case {
            at: [-6.0, -2.0],
            velocity: [0.15, 0.04, 0.0],
            slip: 0.3,
            transient: [0.02, 0.01],
            ..CASE
        },
        Case {
            at: [0.5, 1.0],
            slope: true,
            tyre: Tyre::Mf,
            velocity: [0.004, -0.002, 0.0],
            slip: -1.5,
            transient: [0.004, -0.003],
            ..CASE
        },
        Case {
            at: [6.0, -6.0],
            yaw: -1.0,
            velocity: [5.0, 0.3, 0.0],
            slip: 0.02,
            sink: 0.01,
            inertia: 0.1,
            ..CASE
        },
        Case {
            at: [0.0, 40.0],
            velocity: [3.0, 0.0, 0.0],
            transient: [0.1, 0.1],
            ..CASE
        },
        Case {
            at: [2.0, 7.0],
            velocity: [3.0, 0.0, 0.0],
            sink: -0.05,
            transient: [0.1, 0.1],
            ..CASE
        },
        Case {
            at: [-2.0, -7.0],
            velocity: [0.2, 0.0, 0.0],
            slip: -1.0,
            transient: [-0.2, 0.0],
            ..CASE
        },
        Case {
            at: [7.0, 3.0],
            velocity: [0.25, 0.1, 0.0],
            slip: -1.0,
            sink: 0.004,
            transient: [-0.3, -0.2],
            ..CASE
        },
        Case {
            at: [-7.0, 5.0],
            tyre: Tyre::Mf,
            velocity: [-6.0, 0.5, 0.0],
            transient: [0.0, -0.03],
            ..CASE
        },
        Case {
            at: [2.0, -3.0],
            velocity: [-0.003, 0.002, 0.0],
            slip: -1.0,
            transient: [-0.0188, 0.01],
            ..CASE
        },
        Case {
            at: [-3.0, -4.0],
            tyre: Tyre::Mf,
            velocity: [-0.02, -0.01, 0.0],
            slip: -1.0,
            transient: [0.02, -0.01],
            ..CASE
        },
        Case {
            at: [4.0, -8.0],
            velocity: [0.25, 0.0, 0.0],
            transient: [-0.05, 0.0],
            ..CASE
        },
        Case {
            at: [-5.0, 5.0],
            tyre: Tyre::Mf,
            velocity: [-0.25, 0.0, 0.0],
            sink: 0.03,
            transient: [0.03, 0.0],
            ..CASE
        },
    ]
}

fn tyre(kind: Tyre) -> Arc<dyn TireModel> {
    match kind {
        Tyre::Brush => Arc::new(BrushTire::from_slip_stiffness(
            RADIUS, LOAD, 0.07, 10.0, 8.0, 1.0,
        )),
        Tyre::Mf => Arc::new(MagicFormula::new(
            MfCoefficients::car_205_60r15().scaled(RADIUS, LOAD),
        )),
    }
}

/// Friction by 2 m cell of the flat ground's local XZ, varied from cell to cell.
fn grid() -> FrictionGrid {
    FrictionGrid {
        origin: [-10.0, -10.0],
        cell_size: [2.0, 2.0],
        cols: 10,
        rows: 10,
        values: (0..100)
            .map(|i| 0.5 + 0.1 * ((i * 7 + i / 10 * 3) % 8) as Real)
            .collect(),
    }
}

fn slope_rotation() -> Quat {
    Quat::from_rotation_z(-SLOPE)
}

fn body(world: &mut RigidWorld, pose: Transform, mass: Real, inertia: Vec3) -> BodyHandle {
    world
        .scene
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

fn ground(world: &mut RigidWorld, half: Vec3, pose: Transform, friction: Real) -> ColliderHandle {
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    desc.pose = pose;
    desc.friction = friction;
    world.scene.insert_collider(desc).unwrap()
}

/// A world of `cases`, each wheel posed and moving, with `BASE` on every body.
fn bench(cases: &[Case]) -> (RigidWorld, Vec<BodyHandle>) {
    let mut world = RigidWorld::new().unwrap();
    let flat = ground(
        &mut world,
        Vec3::new(10.0, 0.1, 10.0),
        Transform {
            position: -Vec3::Y * 0.1,
            rotation: Quat::from_rotation_y(FLAT_YAW),
        },
        0.8,
    );
    world
        .wheels
        .register_ground(&world.scene, flat, Some(grid()))
        .unwrap();
    let slope = ground(
        &mut world,
        Vec3::new(5.0, 0.1, 5.0),
        Transform {
            position: SLOPE_AT,
            rotation: slope_rotation(),
        },
        0.9,
    );
    world
        .wheels
        .register_ground(&world.scene, slope, None)
        .unwrap();
    let mut wheels = Vec::new();
    for case in cases {
        let (tilt, surface) = if case.slope {
            let n = slope_rotation() * Vec3::Y;
            let along = slope_rotation() * Vec3::new(case.at[0], 0.0, case.at[1]);
            (slope_rotation(), SLOPE_AT + n * 0.1 + along)
        } else {
            (Quat::IDENTITY, Vec3::new(case.at[0], 0.0, case.at[1]))
        };
        let n = tilt * Vec3::Y;
        let rotation = tilt * Quat::from_rotation_y(case.yaw) * Quat::from_rotation_x(case.camber);
        let hub = surface + n * (RADIUS - case.sink);
        let chassis = body(
            &mut world,
            Transform {
                position: hub + n * 0.4,
                rotation,
            },
            300.0,
            Vec3::new(100.0, 150.0, 120.0),
        );
        let wheel = body(
            &mut world,
            Transform {
                position: hub,
                rotation,
            },
            20.0,
            Vec3::new(0.6, 0.6, case.inertia),
        );
        let joint = world
            .scene
            .insert_joint(JointDesc {
                parent: Some(chassis),
                child: wheel,
                kind: JointType::Revolute,
                frame_parent: Transform::from_translation(rotation.inverse() * (-n * 0.4)),
                frame_child: Transform::IDENTITY,
                axis: -Vec3::Z * case.spin_sign,
            })
            .unwrap();
        let [along, across, into] = case.velocity;
        let v = rotation * Vec3::new(along, 0.0, across) - n * into;
        let spin = along * (1.0 + case.slip) / RADIUS;
        let state = SpatialVector::new(v, rotation * -Vec3::Z * spin);
        world.scene.set_body_velocity(wheel, state).unwrap();
        world
            .scene
            .set_body_velocity(chassis, SpatialVector::new(v, Vec3::ZERO))
            .unwrap();
        world
            .wheels
            .insert(
                &world.scene,
                WheelDesc {
                    body: wheel,
                    spin_joint: joint,
                    heading_body: chassis,
                    local_heading: Vec3::X,
                    local_hub: Vec3::ZERO,
                    spin_sign: case.spin_sign,
                    radius: RADIUS,
                    normal_stiffness: STIFFNESS,
                    normal_damping: 3000.0,
                    tire: tyre(case.tyre),
                },
            )
            .unwrap();
        wheels.push(wheel);
    }
    for f in world.scene.state_mut().body_f.host_mut().unwrap() {
        *f = BASE;
    }
    world.wheels.prepare(&world.scene).unwrap();
    (world, wheels)
}

fn start(world: &RigidWorld, wheels: &[BodyHandle], cases: &[Case]) -> WheelStep {
    let mut step = world.wheels.begin_step();
    for (&wheel, case) in wheels.iter().zip(cases) {
        let [kappa, tan_alpha] = case.transient;
        step.transients
            .insert(wheel, TireTransient { kappa, tan_alpha });
    }
    step
}

/// Largest gap of `gpu` from `cpu` over `scale`, kept with its label.
#[derive(Default)]
struct Gap {
    worst: Real,
    at: String,
}

impl Gap {
    fn add(&mut self, label: &str, cpu: Vec3, gpu: Vec3, scale: Real) {
        let gap = (gpu - cpu).abs().max_element() / scale;
        if gap > self.worst || gap.is_nan() {
            self.worst = gap;
            self.at = format!("{label}: cpu {cpu:?} gpu {gpu:?}");
        }
    }
}

/// Body wrenches after each substep and the frame's samples and slips, from
/// the host law and from the kernel, for substeps of `dt`.
fn compare(engine: &Engine, cases: &[Case], dt: Real) -> [Gap; 3] {
    let (mut world, wheels) = bench(cases);
    let mut cpu_step = start(&world, &wheels, cases);
    let mut cpu_forces = Vec::new();
    for _ in 0..SUBSTEPS {
        let mut forces = world.scene.state().body_f.host().unwrap().to_vec();
        let mut response = ArticulatedResponse::new(world.scene.model(), world.scene.state());
        world
            .wheels
            .apply(
                &world.scene,
                &mut response,
                dt,
                &mut forces,
                &mut cpu_step,
                |_, _| false,
            )
            .unwrap();
        cpu_forces.push(forces);
    }

    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut gpu_step = start(&world, &wheels, cases);
    world
        .wheels
        .begin_device_frame(
            engine,
            &world.scene,
            world.scene.state(),
            &gpu_step,
            SUBSTEPS,
            dt,
        )
        .unwrap();
    world
        .scene
        .state_mut()
        .upload_to_device(device, queue)
        .unwrap();
    let mut gaps: [Gap; 3] = Default::default();
    for (substep, expected) in cpu_forces.iter().enumerate() {
        world
            .wheels
            .dispatch_device(engine, world.scene.state(), substep)
            .unwrap();
        let state = world.scene.state_mut();
        state.body_f.download(device, queue).unwrap();
        for (i, (cpu, gpu)) in expected
            .iter()
            .zip(state.body_f.host().unwrap())
            .enumerate()
        {
            let label = format!("substep {substep} body {i}");
            gaps[0].add(&label, cpu.linear, gpu.linear, LOAD);
            gaps[0].add(&label, cpu.angular, gpu.angular, LOAD * RADIUS);
        }
    }
    world
        .wheels
        .end_device_frame(engine, &mut gpu_step, SUBSTEPS)
        .unwrap();

    assert_eq!(gpu_step.samples.len(), cpu_step.samples.len());
    for (k, (cpu, gpu)) in cpu_step.samples.iter().zip(&gpu_step.samples).enumerate() {
        assert_eq!(
            (gpu.wheel, gpu.ground),
            (cpu.wheel, cpu.ground),
            "sample {k}"
        );
        assert_eq!(gpu.output.in_contact, cpu.output.in_contact, "sample {k}");
        assert_eq!(gpu.dt, dt);
        let (c, g) = (&cpu.output, &gpu.output);
        let label = format!("sample {k}");
        gaps[1].add(&label, c.force, g.force, LOAD);
        gaps[1].add(&label, c.contact_point, g.contact_point, RADIUS);
        gaps[1].add(&label, cpu.ground_point, gpu.ground_point, RADIUS);
        gaps[1].add(&label, c.normal, g.normal, 1.0);
        gaps[1].add(&label, c.axle, g.axle, 1.0);
        let scalars = |s: &WheelSample| {
            let o = &s.output;
            [
                Vec3::new(
                    o.fz / LOAD,
                    o.aligning_moment / LOAD,
                    o.rolling_moment / LOAD,
                ),
                Vec3::new(o.slip_ratio, o.slip_angle, o.camber),
                Vec3::new(o.speed, s.friction, 0.0),
            ]
        };
        for (c, g) in scalars(cpu).into_iter().zip(scalars(gpu)) {
            gaps[1].add(&label, c, g, 1.0);
        }
    }
    for wheel in &wheels {
        let pick = |step: &WheelStep| {
            step.transients
                .get(wheel)
                .map(|t| Vec3::new(t.kappa, t.tan_alpha, 0.0))
                .unwrap_or_default()
        };
        gaps[2].add("slips", pick(&cpu_step), pick(&gpu_step), 1.0);
    }
    gaps
}

#[test]
#[ignore = "requires GPU; run via make test-vehicles-gpu"]
fn kernel_matches_the_host_wheel_law() {
    let engine = Engine::new_gpu().unwrap();
    let cases = cases();
    for dt in [1.0 / 480.0, 1.0 / 60.0] {
        let gaps = compare(&engine, &cases, dt);
        let names = [
            ("wrenches", BOUND),
            ("samples", BOUND),
            ("slips", SLIP_BOUND),
        ];
        for ((name, bound), gap) in names.into_iter().zip(&gaps) {
            println!("dt {dt:.5}: {name} worst {:.3e} at {}", gap.worst, gap.at);
            assert!(
                gap.worst <= bound,
                "{name} at dt {dt}: {:.3e} over {bound:.3e} at {}",
                gap.worst,
                gap.at
            );
        }
    }
}
