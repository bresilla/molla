#![cfg(feature = "gpu")]

use std::sync::Arc;

use molla_compute::Engine;
use molla_math::{Mat3, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointBreakLimits, JointDesc, JointHandle,
    RigidScene,
};
use molla_sim::{BodyParams, Heightfield, JointType, MassProperties};
use molla_solvers::devices::{MotorCommand, MotorLimits, MotorSpec};
use molla_solvers::pressure_tire::PressureTireConfig;
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::track_forces::TrackDesc;
use molla_solvers::wheel_forces::WheelDesc;
use molla_vehicle::BrushTire;
use molla_vehicle::real_tire::RealTireParams;
use molla_vehicle::track::{TrackMaterial, TrackMotor};

fn gpu_engine() -> Arc<Engine> {
    Arc::new(Engine::new_gpu().expect("GPU adapter required"))
}

fn wheel_scene(
    constrained: bool,
    with_break_limit: Option<f64>,
    use_cuboid_ground: bool,
) -> (
    RigidScene,
    BodyHandle,
    BodyHandle,
    JointHandle,
    molla_sim::runtime::ColliderHandle,
) {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(Vec3::ZERO).unwrap();
    let mut make_body = |mass| {
        scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_pose(Transform::from_translation(Vec3::Y * 0.49)),
                additional_mass: Some(MassProperties {
                    mass,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::IDENTITY,
                }),
                ..Default::default()
            })
            .unwrap()
    };
    let chassis = make_body(100.0);
    let wheel = make_body(10.0);
    if constrained {
        scene
            .insert_joint(JointDesc {
                parent: None,
                child: chassis,
                kind: JointType::Prismatic,
                frame_parent: Transform::from_translation(Vec3::Y * 0.49),
                frame_child: Transform::IDENTITY,
                axis: Vec3::X,
            })
            .unwrap();
    }
    let spin = scene
        .insert_joint(JointDesc {
            parent: Some(chassis),
            child: wheel,
            kind: JointType::Revolute,
            frame_parent: Transform::IDENTITY,
            frame_child: Transform::IDENTITY,
            axis: -Vec3::Z,
        })
        .unwrap();
    if let Some(limit) = with_break_limit {
        scene
            .set_joint_break_limits(
                spin,
                JointBreakLimits {
                    force: Some(limit),
                    torque: None,
                },
            )
            .unwrap();
    }
    let mut collider = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.5 });
    collider.parent = Some(wheel);
    scene.insert_collider(collider).unwrap();
    let ground = if use_cuboid_ground {
        let mut g = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::new(20.0, 0.1, 20.0),
        });
        g.pose = Transform::from_translation(-Vec3::Y * 0.1);
        g.friction = 0.8;
        scene.insert_collider(g).unwrap()
    } else {
        scene
            .insert_collider(ColliderDesc::new(ColliderGeometry::Heightfield(
                Heightfield::from_scaled(2, 3, vec![0.0; 6], Vec3::new(20.0, 1.0, 10.0)).unwrap(),
            )))
            .unwrap()
    };
    (scene, chassis, wheel, spin, ground)
}

fn wheel_desc(chassis: BodyHandle, wheel: BodyHandle, spin: JointHandle) -> WheelDesc {
    WheelDesc {
        body: wheel,
        spin_joint: spin,
        heading_body: chassis,
        local_heading: Vec3::X,
        local_hub: Vec3::ZERO,
        spin_sign: 1.0,
        radius: 0.5,
        normal_stiffness: 100_000.0,
        normal_damping: 0.0,
        tire: Arc::new(BrushTire::from_slip_stiffness(
            0.5, 1000.0, 0.05, 1.0, 1.0, 1.0,
        )),
    }
}

fn track_scene(
    ground: bool,
    friction: f64,
) -> (RigidScene, BodyHandle, [BodyHandle; 2], Vec<TrackDesc>) {
    let mut scene = RigidScene::new().unwrap();
    scene
        .set_gravity(if ground { -Vec3::Y * 9.81 } else { Vec3::ZERO })
        .unwrap();
    if ground {
        let mut g = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::new(20.0, 0.1, 20.0),
        });
        g.pose = Transform::from_translation(-Vec3::Y * 0.1);
        g.friction = friction;
        scene.insert_collider(g).unwrap();
    }
    let chassis = scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(Vec3::Y * 0.2)),
            additional_mass: Some(MassProperties {
                mass: 734.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(120.0)),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut descs = Vec::new();
    let rotors = [-1.0, 1.0].map(|side| {
        let mut belt = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::new(0.09, 0.06, 0.54),
        });
        belt.parent = Some(chassis);
        belt.pose = Transform::from_translation(Vec3::new(side * 0.41, -0.08, 0.0));
        belt.friction = 0.0;
        let contact = scene.insert_collider(belt).unwrap();
        let offset = Vec3::new(side * 0.41, 0.28, -0.40);
        let rotor = scene
            .insert_body(BodyDesc {
                params: BodyParams::new()
                    .with_pose(Transform::from_translation(Vec3::Y * 0.2 + offset)),
                additional_mass: Some(MassProperties {
                    mass: 8.0,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(Vec3::splat(0.3)),
                }),
                ..Default::default()
            })
            .unwrap();
        let joint = scene
            .insert_joint(JointDesc {
                parent: Some(chassis),
                child: rotor,
                kind: JointType::Revolute,
                frame_parent: Transform::from_translation(offset),
                frame_child: Transform::IDENTITY,
                axis: Vec3::X,
            })
            .unwrap();
        descs.push(TrackDesc {
            carrier: chassis,
            sprocket: rotor,
            spin_joint: joint,
            contact_colliders: vec![contact],
            local_axle: Vec3::X,
            local_forward: Vec3::Z,
            pitch_radius: 0.111,
            material: TrackMaterial::default(),
            motor: TrackMotor::default(),
        });
        rotor
    });
    (scene, chassis, rotors, descs)
}

#[test]
#[ignore = "requires GPU adapter"]
fn gpu_wheel_forces_match_cpu_with_heightfield_exclusion_and_traction() {
    let engine = gpu_engine();
    let (scene_cpu, chassis_c, wheel_c, spin_c, ground_c) = wheel_scene(true, None, false);
    let (scene_gpu, chassis_g, wheel_g, spin_g, ground_g) = wheel_scene(true, None, false);

    let mut cpu = RigidWorld::from_scene(scene_cpu).unwrap();
    let mut gpu = RigidWorld::from_scene_gpu(scene_gpu, engine).unwrap();

    cpu.wheels
        .register_ground(&cpu.scene, ground_c, None)
        .unwrap();
    cpu.wheels
        .insert(&cpu.scene, wheel_desc(chassis_c, wheel_c, spin_c))
        .unwrap();
    gpu.wheels
        .register_ground(&gpu.scene, ground_g, None)
        .unwrap();
    gpu.wheels
        .insert(&gpu.scene, wheel_desc(chassis_g, wheel_g, spin_g))
        .unwrap();

    // Give both wheels an identical initial spin rate directly in generalized coordinates.
    let dof_c = cpu.scene.model().joint_dof_offset.host().unwrap()
        [cpu.scene.joint_index(spin_c).unwrap().index()] as usize;
    let dof_g = gpu.scene.model().joint_dof_offset.host().unwrap()
        [gpu.scene.joint_index(spin_g).unwrap().index()] as usize;
    cpu.scene.state_mut().joint_qd.host_mut().unwrap()[dof_c] = 10.0;
    gpu.scene.state_mut().joint_qd.host_mut().unwrap()[dof_g] = 10.0;

    cpu.solver.substeps = 4;
    gpu.solver.substeps = 4;

    for _ in 0..30 {
        cpu.step(1.0 / 120.0).unwrap();
        gpu.step(1.0 / 120.0).unwrap();
    }

    // No double contact between wheel ball collider and heightfield ground on GPU.
    assert!(
        gpu.contact_pairs().is_empty(),
        "GPU wheel must exclude terrain contact"
    );
    assert_eq!(gpu.wheels.samples(&gpu.scene).len(), 4);

    let cpu_pos = cpu.scene.body_pose(chassis_c).unwrap().position;
    let gpu_pos = gpu.scene.body_pose(chassis_g).unwrap().position;
    let cpu_vel = cpu.scene.body_velocity(chassis_c).unwrap().linear;
    let gpu_vel = gpu.scene.body_velocity(chassis_g).unwrap().linear;
    assert!(
        gpu_pos.x > 0.03,
        "GPU wheel should propel chassis forward: {gpu_pos:?}"
    );
    assert!(
        (cpu_pos - gpu_pos).length() < 1e-3,
        "wheel chassis pose mismatch: cpu={cpu_pos:?} gpu={gpu_pos:?}"
    );
    assert!(
        (cpu_vel - gpu_vel).length() < 5e-3,
        "wheel chassis vel mismatch: cpu={cpu_vel:?} gpu={gpu_vel:?}"
    );
    let cpu_fz = cpu.wheels.samples(&cpu.scene)[0].output.fz;
    let gpu_fz = gpu.wheels.samples(&gpu.scene)[0].output.fz;
    assert!(
        (cpu_fz - gpu_fz).abs() < 1.0,
        "wheel normal force mismatch: cpu={cpu_fz} gpu={gpu_fz}"
    );

    // Ensure GPU body_f on host was never dirtied by transient wheel wrenches.
    assert!(
        gpu.scene
            .state()
            .body_f
            .host()
            .unwrap()
            .iter()
            .all(|f| *f == SpatialVector::ZERO)
    );
}

#[test]
#[ignore = "requires GPU adapter"]
fn gpu_wheel_pressure_tire_and_motor_device_and_breakage() {
    let engine = gpu_engine();
    let (scene, chassis, wheel, spin, ground) = wheel_scene(true, Some(150.0), true);
    let mut gpu = RigidWorld::from_scene_gpu(scene, engine).unwrap();
    gpu.wheels
        .register_ground(&gpu.scene, ground, None)
        .unwrap();
    gpu.wheels
        .insert(&gpu.scene, wheel_desc(chassis, wheel, spin))
        .unwrap();
    gpu.wheels
        .configure_pressure_tire(
            wheel,
            PressureTireConfig {
                tire: RealTireParams {
                    radius: 0.5,
                    ..Default::default()
                },
                min_pressure_pa: 80_000.0,
                max_pressure_pa: 350_000.0,
                pressure_rate_pa_s: 50_000.0,
                supported_mass: 110.0,
                damping_ratio: 0.7,
                hysteresis_fraction: 0.05,
            },
        )
        .unwrap();
    gpu.wheels
        .set_pressures(&gpu.scene, &[(wheel, 250_000.0)])
        .unwrap();

    // Attach a motor device to the wheel spin joint to verify devices + wheels + breakage together.
    gpu.devices
        .motors
        .insert(
            &gpu.scene,
            spin,
            MotorSpec {
                limits: MotorLimits::default(),
                max_force: 200.0,
            },
        )
        .unwrap();
    gpu.devices
        .motors
        .command(spin, MotorCommand::Velocity(8.0))
        .unwrap();

    gpu.solver.substeps = 4;
    gpu.step(1.0 / 60.0).unwrap();

    // Normal load (~1000 N) exceeds the 150 N break limit on the spin joint -> breaks mid-frame.
    assert!(
        gpu.scene.joint_broken(spin).unwrap(),
        "spin joint should break cleanly under tyre load on GPU"
    );
    assert!(!gpu.joint_break_events().is_empty());

    // Rollback check: invalid dt must leave scene and wheel state untouched.
    let pose_before = gpu.scene.body_pose(chassis).unwrap();
    assert!(gpu.step(-0.01).is_err());
    assert_eq!(gpu.scene.body_pose(chassis).unwrap(), pose_before);
}

#[test]
#[ignore = "requires GPU adapter"]
fn gpu_track_forces_match_cpu_propulsion_and_pivot() {
    let engine = gpu_engine();
    let (scene_cpu, chassis_c, rotors_c, descs_c) = track_scene(true, 0.85);
    let (scene_gpu, chassis_g, rotors_g, descs_g) = track_scene(true, 0.85);

    let mut cpu = RigidWorld::from_scene(scene_cpu).unwrap();
    let mut gpu = RigidWorld::from_scene_gpu(scene_gpu, engine.clone()).unwrap();

    for desc in descs_c {
        cpu.tracks.insert(&cpu.scene, desc).unwrap();
    }
    for desc in descs_g {
        gpu.tracks.insert(&gpu.scene, desc).unwrap();
    }

    // Settle onto ground first.
    cpu.solver.substeps = 4;
    gpu.solver.substeps = 4;
    for _ in 0..40 {
        cpu.step(1.0 / 120.0).unwrap();
        gpu.step(1.0 / 120.0).unwrap();
    }

    let start_cpu = cpu.scene.body_pose(chassis_c).unwrap().position;
    let start_gpu = gpu.scene.body_pose(chassis_g).unwrap().position;

    for r in rotors_c {
        cpu.tracks.set_speed(r, 0.4).unwrap();
    }
    for r in rotors_g {
        gpu.tracks.set_speed(r, 0.4).unwrap();
    }

    for _ in 0..120 {
        cpu.step(1.0 / 120.0).unwrap();
        gpu.step(1.0 / 120.0).unwrap();
    }

    let delta_cpu = cpu.scene.body_pose(chassis_c).unwrap().position - start_cpu;
    let delta_gpu = gpu.scene.body_pose(chassis_g).unwrap().position - start_gpu;
    assert!(
        delta_gpu.z > 0.15,
        "GPU tracks should propel vehicle forward: {delta_gpu:?}, sample={:?}",
        gpu.tracks.sample(&gpu.scene, rotors_g[0])
    );
    assert!(
        (delta_cpu - delta_gpu).length() < 0.05,
        "track displacement mismatch: cpu={delta_cpu:?} gpu={delta_gpu:?}"
    );
    assert!(
        delta_gpu.x.abs() < 0.05 && delta_gpu.y.abs() < 0.05,
        "{delta_gpu:?}"
    );

    // Verify opposed tracks pivot in place on GPU.
    gpu.tracks.set_speed(rotors_g[0], 0.4).unwrap();
    gpu.tracks.set_speed(rotors_g[1], -0.4).unwrap();
    for _ in 0..120 {
        gpu.step(1.0 / 120.0).unwrap();
    }
    let vel = gpu.scene.body_velocity(chassis_g).unwrap();
    assert!(
        vel.angular.y.abs() > 0.03,
        "GPU opposed tracks should yaw: {vel:?}"
    );

    // Verify rollback on invalid dt preserves track samples and chassis state.
    let sample_before = gpu.tracks.sample(&gpu.scene, rotors_g[0]).unwrap();
    assert!(gpu.step(0.0).is_err());
    let sample_after = gpu.tracks.sample(&gpu.scene, rotors_g[0]).unwrap();
    assert_eq!(sample_after.travel, sample_before.travel);
}

#[test]
#[ignore = "requires GPU adapter"]
fn gpu_track_contacts_carry_only_the_track_law() {
    let (scene, _, _, descs) = track_scene(true, 0.85);
    let mut gpu = RigidWorld::from_scene_gpu(scene, gpu_engine()).unwrap();
    let belts: Vec<_> = descs
        .iter()
        .flat_map(|d| d.contact_colliders.clone())
        .collect();
    let sinkage = descs[0].material.sinkage;
    for desc in descs {
        gpu.tracks.insert(&gpu.scene, desc).unwrap();
    }
    gpu.solver.substeps = 4;
    let dt = 1.0 / 120.0;
    for _ in 0..240 {
        gpu.step(dt).unwrap();
    }
    let weight = 9.81
        * gpu
            .scene
            .bodies()
            .map(|(id, _)| gpu.scene.body_mass_properties(id).unwrap().mass)
            .sum::<f64>();
    let points: Vec<_> = gpu
        .contact_pairs()
        .into_iter()
        .filter(|pair| pair.colliders.iter().any(|c| belts.contains(c)))
        .flat_map(|pair| pair.points)
        .collect();
    assert!(!points.is_empty());
    assert!(
        points.iter().all(|p| p.law_owned && p.acted),
        "belt readings must come from the track law: {points:?}"
    );
    let load = points
        .iter()
        .map(|p| p.normal_force * p.sample_dt)
        .sum::<f64>()
        / dt;
    let depth = points.iter().map(|p| p.penetration).sum::<f64>() / points.len() as f64;
    eprintln!("track law carries {load} N of {weight} N at depth {depth} of {sinkage}");
    assert!((load / weight - 1.0).abs() < 1e-3, "{load} N of {weight} N");
    assert!((depth / sinkage - 1.0).abs() < 1e-3, "{depth} of {sinkage}");
}
