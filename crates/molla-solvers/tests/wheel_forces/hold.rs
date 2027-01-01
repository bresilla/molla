use std::sync::Arc;

use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc, JointHandle, RigidScene,
};
use molla_sim::{BodyParams, JointTargetMode, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::wheel_forces::WheelDesc;
use molla_vehicle::BrushTire;

const DT: Real = 1.0 / 60.0;
const SUBSTEPS: usize = 8;
const RADIUS: Real = 0.3;
const CHASSIS: Real = 1200.0;
const WHEEL: Real = 20.0;
const TOTAL: Real = CHASSIS + 4.0 * WHEEL;
const STIFFNESS: Real = 150_000.0;
const SLOPE: Real = 10.0;
const HOLD: Real = 1.0e7;
const HOLD_DAMPING: Real = 1.0e5;
const SPIN_INERTIA: Real = 1.0;
const ROLL_INERTIA: Real = 400.0;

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

/// A four-wheel car on a 10 degree slope whose wheel hinges are held at zero
/// by stiff position drives.
fn parked() -> (RigidWorld, BodyHandle, Vec<JointHandle>) {
    parked_in(|scene| RigidWorld::from_scene(scene).unwrap())
}

fn parked_in(
    world: impl FnOnce(RigidScene) -> RigidWorld,
) -> (RigidWorld, BodyHandle, Vec<JointHandle>) {
    let mut scene = RigidScene::new().unwrap();
    let tilt = Quat::from_rotation_z(-SLOPE.to_radians());
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(20.0, 0.1, 8.0),
    });
    ground.pose = Transform {
        position: tilt * (-Vec3::Y * 0.1),
        rotation: tilt,
    };
    ground.friction = 1.0;
    let ground = scene.insert_collider(ground).unwrap();
    let load = TOTAL * 9.81 / 4.0;
    let frame = Transform {
        position: Vec3::ZERO,
        rotation: tilt,
    };
    let com = Vec3::Y * (RADIUS - load / STIFFNESS + 0.25);
    let chassis = body(
        &mut scene,
        frame.compose(&Transform::from_translation(com)),
        CHASSIS,
        Vec3::new(ROLL_INERTIA, 1500.0, 1300.0),
    );
    let mut hinges = Vec::new();
    let mut descs = Vec::new();
    for (along, side) in [(1.0, -1.0), (1.0, 1.0), (-1.0, -1.0), (-1.0, 1.0)] {
        let offset = Vec3::new(along * 1.3, -0.25, side * 0.8);
        let wheel = body(
            &mut scene,
            frame.compose(&Transform::from_translation(com + offset)),
            WHEEL,
            Vec3::new(0.6, 0.6, SPIN_INERTIA),
        );
        let joint = scene
            .insert_joint(JointDesc {
                parent: Some(chassis),
                child: wheel,
                kind: JointType::Revolute,
                frame_parent: Transform::from_translation(offset),
                frame_child: Transform::IDENTITY,
                axis: -Vec3::Z,
            })
            .unwrap();
        hinges.push(joint);
        descs.push(WheelDesc {
            body: wheel,
            spin_joint: joint,
            heading_body: chassis,
            local_heading: Vec3::X,
            local_hub: Vec3::ZERO,
            spin_sign: 1.0,
            radius: RADIUS,
            normal_stiffness: STIFFNESS,
            normal_damping: 5000.0,
            tire: Arc::new(BrushTire::from_slip_stiffness(
                RADIUS, load, 0.07, 10.0, 8.0, 1.0,
            )),
        });
    }
    let mut world = world(scene);
    world.solver.substeps = SUBSTEPS;
    world
        .wheels
        .register_ground(&world.scene, ground, None)
        .unwrap();
    for desc in descs {
        world.wheels.insert(&world.scene, desc).unwrap();
    }
    for &joint in &hinges {
        world
            .scene
            .set_joint_motor(
                joint,
                JointAxis::AngX,
                JointMotor {
                    mode: JointTargetMode::Position,
                    stiffness: HOLD,
                    damping: HOLD_DAMPING,
                    max_force: 1.0e4,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    (world, chassis, hinges)
}

/// Angle and rate of a hinge.
fn hinge(world: &RigidWorld, joint: JointHandle) -> (Real, Real) {
    let model = world.scene.model();
    let j = world.scene.joint_index(joint).unwrap().index();
    let coord = model.joint_coord_offset.host().unwrap()[j] as usize;
    let dof = model.joint_dof_offset.host().unwrap()[j] as usize;
    let state = world.scene.state();
    (
        state.joint_q.host().unwrap()[coord],
        state.joint_qd.host().unwrap()[dof],
    )
}

fn run(world: &mut RigidWorld, seconds: Real) {
    for _ in 0..(seconds / DT).round() as usize {
        world.step(DT).unwrap();
    }
}

#[test]
fn held_wheels_carry_the_slope_load_through_their_drives() {
    let (mut world, chassis, hinges) = parked();
    run(&mut world, 6.0);
    let downhill = Vec3::new(SLOPE.to_radians().cos(), -SLOPE.to_radians().sin(), 0.0);
    let before = world
        .scene
        .body_velocity(chassis)
        .unwrap()
        .linear
        .dot(downhill);
    run(&mut world, DT);
    let after = world
        .scene
        .body_velocity(chassis)
        .unwrap()
        .linear
        .dot(downhill);
    let start = world.scene.body_pose(chassis).unwrap().position;
    let hinges: Vec<_> = hinges.iter().map(|&j| hinge(&world, j)).collect();

    // Static balance: k q = R F per wheel and the tyres carry M g sin(theta), plus the drive's
    // (c + k h) qd and the car's M dv/dt. Each drive solves (1/g + h W) tau = target - v - h a
    // in rates of size h W sum|tau|: g times 11 roundings, the 4x4 Cholesky's gamma(13) and the
    // update's gamma(8). Tyres, chassis and test sums round at gamma(32) of 2 M g.
    let load = TOTAL * 9.81 * SLOPE.to_radians().sin();
    let carried = (HOLD * hinges.iter().map(|h| h.0).sum::<Real>() / RADIUS).abs();
    let h = DT / SUBSTEPS as Real;
    let gain = HOLD_DAMPING + HOLD * h;
    let rates = gain * hinges.iter().map(|h| h.1.abs()).sum::<Real>() / RADIUS;
    let inertia = TOTAL * (after - before).abs() / DT;
    let u = 0.5 * Real::EPSILON;
    let gamma = |n: Real| n * u / (1.0 - n * u);
    let torques = HOLD * hinges.iter().map(|h| h.0.abs()).sum::<Real>();
    let response = h * (1.0 / SPIN_INERTIA + 1.0 / ROLL_INERTIA) + 1.0 / gain;
    let law = 4.0 * gain * response * torques * (11.0 * u + gamma(13.0) + 2.0 * gamma(8.0));
    let bound = rates + inertia + law / RADIUS + gamma(32.0) * 2.0 * TOTAL * 9.81;
    println!(
        "hold: carried {carried:.9} N, M g sin {load:.9} N, gap {:.3e} N, bound {bound:.3e} N (rates {rates:.2e}, inertia {inertia:.2e}, drive law {:.2e})",
        carried - load,
        law / RADIUS
    );
    assert!(
        (carried - load).abs() <= bound,
        "drives carry {carried} N of {load} N, bound {bound}"
    );

    // Creep once settled: no more than the rounding of the position updates.
    run(&mut world, 1.5);
    let end = world.scene.body_pose(chassis).unwrap().position;
    let updates = (1.5 / DT).round() * SUBSTEPS as Real;
    let half_ulp = |x: Real| 0.5 * Real::EPSILON * x.abs().max(Real::MIN_POSITIVE);
    let bound = updates * Vec3::new(half_ulp(end.x), half_ulp(end.y), half_ulp(end.z)).length();
    let creep = (end - start).length();
    println!("hold: creep {creep:.3e} m over 1.5 s, bound {bound:.3e} m");
    assert!(creep <= bound, "crept {creep} m, bound {bound}");
}

/// Largest relative wheel spin and the chassis speed after every frame.
#[cfg(feature = "gpu")]
fn parked_trace(
    world: &mut RigidWorld,
    chassis: BodyHandle,
    hinges: &[JointHandle],
) -> Vec<(Real, Real)> {
    (0..180)
        .map(|_| {
            world.step(DT).unwrap();
            let spin = hinges
                .iter()
                .map(|&j| hinge(world, j).1.abs())
                .fold(0.0, Real::max);
            let speed = world.scene.body_velocity(chassis).unwrap().linear.length();
            (spin, speed)
        })
        .collect()
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a hardware GPU"]
fn held_wheels_stand_on_the_gpu_as_on_the_cpu() {
    let engine = Arc::new(molla_compute::Engine::new_gpu().unwrap());
    println!("adapter={:?}", engine.adapter_info().unwrap());
    let (mut world, chassis, hinges) = parked();
    let cpu = parked_trace(&mut world, chassis, &hinges);
    let (mut world, chassis, hinges) =
        parked_in(|scene| RigidWorld::from_scene_gpu(scene, engine.clone()).unwrap());
    let gpu = parked_trace(&mut world, chassis, &hinges);
    for frame in [0, 1, 2, 3, 4, 9, 29, 59, 119, 179] {
        println!(
            "frame {:3}: spin cpu {:.3e} gpu {:.3e} rad/s, chassis cpu {:.3e} gpu {:.3e} m/s",
            frame + 1,
            cpu[frame].0,
            gpu[frame].0,
            cpu[frame].1,
            gpu[frame].1
        );
    }
    let load = TOTAL * 9.81 * SLOPE.to_radians().sin();
    // Spin of a wheel that takes its share of the slope load for one substep without its drive.
    let loose = load * RADIUS / 4.0 * DT / SUBSTEPS as Real / SPIN_INERTIA;
    for (frame, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
        assert!(
            (c.0 - g.0).abs() <= 1e-2 * loose,
            "frame {}: spin cpu {} gpu {}, loose wheel {loose}",
            frame + 1,
            c.0,
            g.0
        );
    }
}
