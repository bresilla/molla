//! Drives and brakes of two coaxial shafts that a loop joint makes one keep their limits.

use molla_math::{Mat3, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{BodyDesc, BodyHandle, JointDesc, JointHandle, RigidScene};
use molla_sim::{BodyParams, JointTargetMode, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;

const INERTIA: f64 = 0.02;
const SPEED: f64 = 6.0;
const GAIN: f64 = 5000.0;
const LIMIT: f64 = 60.0;
const DT: f64 = 1.0 / 960.0;

struct Shafts {
    world: RigidWorld,
    bodies: [BodyHandle; 2],
    joints: [JointHandle; 2],
}

impl Shafts {
    fn new(make: impl Fn(RigidScene) -> RigidWorld, closure: JointType) -> Self {
        Self::with_inertia(make, closure, INERTIA)
    }

    fn with_inertia(
        make: impl Fn(RigidScene) -> RigidWorld,
        closure: JointType,
        inertia: f64,
    ) -> Self {
        let mut scene = RigidScene::new().unwrap();
        scene.set_gravity(Vec3::ZERO).unwrap();
        let bodies = [0.0, 1.0].map(|z| {
            scene
                .insert_body(BodyDesc {
                    params: BodyParams::new()
                        .with_pose(Transform::from_translation(Vec3::new(0.0, 0.0, z))),
                    additional_mass: Some(MassProperties {
                        mass: 2.0,
                        local_com: Vec3::ZERO,
                        inertia: Mat3::IDENTITY * inertia,
                    }),
                    ..Default::default()
                })
                .unwrap()
        });
        let at = |z: f64| Transform::from_translation(Vec3::new(0.0, 0.0, z));
        let joints = [0, 1].map(|i| {
            scene
                .insert_joint(JointDesc {
                    parent: None,
                    child: bodies[i],
                    kind: JointType::Revolute,
                    axis: Vec3::Z,
                    frame_parent: at(i as f64),
                    frame_child: Transform::IDENTITY,
                })
                .unwrap()
        });
        scene
            .insert_rigid_loop_joint(JointDesc {
                parent: Some(bodies[0]),
                child: bodies[1],
                kind: closure,
                axis: Vec3::X,
                frame_parent: at(0.5),
                frame_child: at(-0.5),
            })
            .unwrap();
        Self {
            world: make(scene),
            bodies,
            joints,
        }
    }

    fn drive(&mut self, i: usize, target_velocity: f64, max_force: f64) {
        let motor = JointMotor {
            mode: JointTargetMode::Velocity,
            target_velocity,
            damping: GAIN,
            max_force,
            ..Default::default()
        };
        self.world
            .scene
            .set_joint_motor(self.joints[i], JointAxis::AngX, motor)
            .unwrap();
    }

    fn effort(&self, i: usize) -> f64 {
        let joint = self.world.scene.joint_index(self.joints[i]).unwrap();
        let dof = self.world.scene.model().joint_dof_offset.host().unwrap()[joint.index()];
        self.world.solver.joint_efforts()[dof as usize].drive
    }

    fn speed(&self, i: usize) -> f64 {
        let velocity = self.world.scene.body_velocity(self.bodies[i]).unwrap();
        velocity.angular.z
    }
}

const CLOSURES: [JointType; 2] = [JointType::Fixed, JointType::Revolute];

fn cpu(scene: RigidScene) -> RigidWorld {
    RigidWorld::from_scene(scene).unwrap()
}

/// A drive at rest slips at its limit under a motor without one.
fn slips(make: impl Fn(RigidScene) -> RigidWorld, tolerance: f64) {
    for closure in CLOSURES {
        let mut shafts = Shafts::new(&make, closure);
        shafts.drive(0, SPEED, f64::INFINITY);
        shafts.drive(1, 0.0, LIMIT);
        for step in 1..=100 {
            shafts.world.step(DT).unwrap();
            for i in [0, 1] {
                let off = shafts.speed(i) - (SPEED - LIMIT / GAIN);
                assert!(
                    off.abs() < tolerance * SPEED,
                    "{closure:?} shaft {i} step {step}: {off}"
                );
            }
        }
    }
}

/// Speed the shafts settle below that of the slipping drive's law, for each substep count and inertia.
fn settled_lag(make: impl Fn(RigidScene) -> RigidWorld) -> Vec<(usize, f64, f64)> {
    let mut lags = Vec::new();
    for substeps in [8, 16] {
        for inertia in [INERTIA, 2.0 * INERTIA] {
            let mut shafts = Shafts::with_inertia(&make, JointType::Fixed, inertia);
            shafts.world.solver.substeps = substeps;
            shafts.drive(0, SPEED, f64::INFINITY);
            shafts.drive(1, 0.0, LIMIT);
            for _ in 0..100 {
                shafts.world.step(DT).unwrap();
            }
            lags.push((substeps, inertia, SPEED - LIMIT / GAIN - shafts.speed(0)));
        }
    }
    lags
}

/// A motor at its limit speeds both shafts up evenly and then holds its speed.
fn speeds_up(make: impl Fn(RigidScene) -> RigidWorld, tolerance: f64) {
    for closure in CLOSURES {
        let mut shafts = Shafts::new(&make, closure);
        shafts.drive(0, SPEED, LIMIT);
        for step in 1..=40 {
            shafts.world.step(DT).unwrap();
            let time = f64::from(step) * DT;
            let speed = (LIMIT * time / (2.0 * INERTIA)).min(SPEED);
            for i in [0, 1] {
                let off = shafts.speed(i) - speed;
                assert!(
                    off.abs() < tolerance * SPEED,
                    "{closure:?} shaft {i} step {step}: {off}"
                );
            }
        }
    }
}

#[test]
fn cpu_slipping_drive_leaves_a_stronger_motor_its_speed() {
    slips(cpu, 1e-6);
}

#[test]
fn cpu_slipping_drive_leaves_no_lag() {
    for (substeps, inertia, lag) in settled_lag(cpu) {
        assert!(lag.abs() < 1e-6 * SPEED, "{substeps} {inertia}: {lag}");
    }
}

#[test]
fn cpu_limited_motor_speeds_both_shafts_up_and_does_not_overshoot() {
    speeds_up(cpu, 1e-3);
}

#[test]
fn cpu_slipping_drive_reports_its_limit() {
    for closure in CLOSURES {
        let mut shafts = Shafts::new(cpu, closure);
        shafts.drive(0, SPEED, f64::INFINITY);
        shafts.drive(1, 0.0, LIMIT);
        for step in 0..200 {
            shafts.world.step(DT).unwrap();
            let [motor, slipping] = [0, 1].map(|i| shafts.effort(i));
            let past = slipping.abs() - LIMIT;
            assert!(past <= 1e-9 * LIMIT, "{closure:?} step {step}: {slipping}");
            if step >= 100 {
                assert!((slipping + LIMIT).abs() < 1e-6, "{closure:?}: {slipping}");
                assert!((motor - LIMIT).abs() < 1e-6, "{closure:?}: {motor}");
            }
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "known gap: GPU loop solve holds drives as fixed torques, 0.4164 rad/s off after a step"]
fn gpu_slipping_drive_leaves_a_stronger_motor_its_speed() {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    slips(
        |scene| RigidWorld::from_scene_gpu(scene, engine.clone()).unwrap(),
        1e-4,
    );
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "known gap: GPU loop solve holds drives as fixed torques, 0.0459 rad/s off after 4 steps"]
fn gpu_limited_motor_speeds_both_shafts_up_and_does_not_overshoot() {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    speeds_up(
        |scene| RigidWorld::from_scene_gpu(scene, engine.clone()).unwrap(),
        1e-3,
    );
}

/// Known gap: with fixed torques the shafts settle `LIMIT h / inertia` behind the law, 0.3906,
/// 0.1953, 0.1953 and 0.0977 rad/s. This test fails when the gap closes; then the two tests above
/// pass and take its place.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a hardware GPU"]
fn known_gap_gpu_slipping_drive_leaves_a_lag() {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    for (substeps, inertia, lag) in
        settled_lag(|scene| RigidWorld::from_scene_gpu(scene, engine.clone()).unwrap())
    {
        let gap = LIMIT * DT / substeps as f64 / inertia;
        println!("substeps {substeps} inertia {inertia}: lag {lag:.5} gap {gap:.5}");
        assert!(
            (lag - gap).abs() < 1e-2 * gap,
            "no longer the known gap: {substeps} substeps, {inertia} kg m^2: {lag} for {gap}"
        );
    }
}
