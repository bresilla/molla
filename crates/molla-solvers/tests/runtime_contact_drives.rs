//! Joint drives and brakes answer backward-Euler contact rows inside the same
//! step: a slider pressed into the ground by its own contact meets the coupled
//! law, a capped drive stays at its cap when the contact pushes past it and
//! comes back inside it when the contact helps, and a contact the drive lifts
//! off leaves the step as if it were absent under either integrator, through
//! the runtime world's contact solve, its common solve under joint limits, and
//! the model solver's own.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor, MotorModel};
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry, JointDesc, JointHandle};
use molla_sim::{
    BodyParams, ColliderMass, ContactMaterial, Contacts, FrictionCoefficients, JointTargetMode,
    JointType, MassProperties, ModelBuilder,
};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{FeatherstoneSolver, Integrator, Solver};

const MASS: f64 = 2.0;
const DEPTH: f64 = 1e-3;
const STIFFNESS: f64 = 1e5;
const DAMPING: f64 = 100.0;
const KP: f64 = 1e3;
const KD: f64 = 50.0;
const H: f64 = 1.0 / 240.0;

/// A ball on a vertical slider to the world, sunk `depth` into the ground at
/// rest, driven toward `target` by a position drive of `cap` against a `brake`,
/// within wide joint limits when `limited`.
fn slider(
    cap: f64,
    brake: f64,
    target: f64,
    depth: f64,
    limited: bool,
) -> (RigidWorld, JointHandle) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    world.solver.substeps = 1;
    let material = ContactMaterial {
        stiffness: STIFFNESS,
        damping: DAMPING,
        friction: Some(FrictionCoefficients::uniform(0.0)),
        ..Default::default()
    };
    let start = Vec3::Y * (0.5 - depth);
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(start),
            additional_mass: Some(MassProperties {
                mass: MASS,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY * MASS,
            }),
            ..Default::default()
        })
        .unwrap();
    let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.5 });
    ball.parent = Some(body);
    ball.mass = ColliderMass::Mass(0.0);
    ball.contact_material = material;
    world.scene.insert_collider(ball).unwrap();
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(2.0, 0.1, 2.0),
    });
    ground.pose = Transform::from_translation(-Vec3::Y * 0.1);
    ground.contact_material = material;
    world.scene.insert_collider(ground).unwrap();
    let joint = world
        .scene
        .insert_joint(JointDesc {
            parent: None,
            child: body,
            kind: JointType::Prismatic,
            axis: Vec3::Y,
            frame_parent: Transform::from_translation(start),
            frame_child: Transform::IDENTITY,
        })
        .unwrap();
    world
        .scene
        .set_joint_motor(
            joint,
            JointAxis::LinX,
            JointMotor {
                mode: JointTargetMode::Position,
                model: MotorModel::Force,
                target_position: target,
                stiffness: KP,
                damping: KD,
                max_force: cap,
                ..Default::default()
            },
        )
        .unwrap();
    if brake > 0.0 {
        world
            .scene
            .set_joint_brake(joint, JointAxis::LinX, brake)
            .unwrap();
    }
    if limited {
        world
            .scene
            .set_joint_limits(joint, JointAxis::LinX, Some([-1.0, 1.0]))
            .unwrap();
    }
    (world, joint)
}

/// Rate, drive and brake after one step, and the contact's normal impulse.
fn first_step(world: &mut RigidWorld, joint: JointHandle) -> (f64, f64, f64, f64) {
    world.step(H).unwrap();
    let j = world.scene.joint_index(joint).unwrap().index();
    let dof = world.scene.model().joint_dof_offset.host().unwrap()[j] as usize;
    let rate = world.scene.state().joint_qd.host().unwrap()[dof];
    let effort = world.solver.joint_efforts()[dof];
    let impulse = world
        .contact_pairs()
        .iter()
        .flat_map(|pair| &pair.points)
        .map(|point| point.normal_impulse)
        .sum();
    (rate, effort.drive, effort.brake, impulse)
}

#[test]
fn drives_and_brakes_answer_the_contact_in_the_same_step() {
    for (limited, brake) in [(false, 0.0), (false, 30.0), (true, 0.0), (true, 30.0)] {
        let (mut world, joint) = slider(1e6, brake, 0.0, DEPTH, limited);
        let (rate, drive, braking, impulse) = first_step(&mut world, joint);
        let gain = KD + H * KP;
        let spring = STIFFNESS * H + DAMPING;
        let law = H * STIFFNESS * DEPTH / (MASS + H * (gain + brake + spring));
        eprintln!("limited={limited} brake={brake} rate {rate:e} law {law:e} drive {drive:e}");
        assert!((rate - law).abs() <= 1e-12 * law, "rate {rate} law {law}");
        assert!((drive + gain * law).abs() <= 1e-9, "drive {drive}");
        assert!((braking + brake * law).abs() <= 1e-9, "brake {braking}");
        let pressure = H * (STIFFNESS * (DEPTH - H * law) - DAMPING * law);
        assert!((impulse - pressure).abs() <= 1e-12, "impulse {impulse}");
    }
}

#[test]
fn a_drive_pushed_past_its_cap_by_a_contact_stays_at_the_cap() {
    let cap = 2.0;
    for limited in [false, true] {
        let (mut world, joint) = slider(cap, 0.0, 0.0, DEPTH, limited);
        let (rate, drive, _, _) = first_step(&mut world, joint);
        let spring = STIFFNESS * H + DAMPING;
        let law = H * (STIFFNESS * DEPTH - cap) / (MASS + H * spring);
        eprintln!("limited={limited} capped rate {rate:e} law {law:e} drive {drive:e}");
        assert!((rate - law).abs() <= 1e-12 * law, "rate {rate} law {law}");
        assert!((drive + cap).abs() <= 1e-12, "drive {drive} past cap {cap}");
    }
}

#[test]
fn a_contact_that_helps_a_capped_drive_brings_it_back_inside_its_cap() {
    let (cap, target) = (16.0, 0.02);
    for limited in [false, true] {
        let (mut world, joint) = slider(cap, 0.0, target, DEPTH, limited);
        let (rate, drive, _, impulse) = first_step(&mut world, joint);
        let gain = KD + H * KP;
        assert!(
            KP * target - gain * H * cap / MASS > cap,
            "free drive not capped"
        );
        let spring = STIFFNESS * H + DAMPING;
        let law = H * (STIFFNESS * DEPTH + KP * target) / (MASS + H * (spring + gain));
        let torque = KP * target - gain * law;
        eprintln!("limited={limited} helped rate {rate:e} law {law:e} drive {drive:e}");
        assert!(
            torque.abs() < cap && impulse > 0.0,
            "torque {torque} impulse {impulse}"
        );
        assert!((rate - law).abs() <= 1e-12 * law, "rate {rate} law {law}");
        assert!(
            (drive - torque).abs() <= 1e-12 * torque,
            "drive {drive} law {torque}"
        );
    }
}

#[test]
fn a_contact_the_drive_lifts_off_leaves_the_step_unchanged() {
    for limited in [false, true] {
        for integrator in [Integrator::Euler, Integrator::Rk4] {
            let lift = |depth: f64| {
                let (mut world, joint) = slider(1e6, 30.0, 0.5, depth, limited);
                world.solver.integrator = integrator;
                first_step(&mut world, joint)
            };
            let (rate, drive, brake, impulse) = lift(DEPTH);
            let (alone, driving, braking, _) = lift(-1.0);
            eprintln!(
                "limited={limited} {integrator:?} rate {rate:e} alone {alone:e} drive {drive:e} {driving:e}"
            );
            assert!(rate > 0.0 && impulse.abs() <= 1e-12, "impulse {impulse}");
            assert!(
                (rate - alone).abs() <= 1e-12 * alone,
                "rate {rate} alone {alone}"
            );
            assert!(
                (drive - driving).abs() <= 1e-12 * driving.abs(),
                "drive {drive}"
            );
            assert!(
                (brake - braking).abs() <= 1e-12 * braking.abs(),
                "brake {brake}"
            );
        }
    }
}

/// Rate, drive and brake after one model-solver step of the slider with stable
/// feedback drives, and the contact's normal force.
fn model_step(cap: f64, brake: f64) -> (f64, f64, f64, f64) {
    let mut builder = ModelBuilder::new();
    builder.set_world_gravity(WorldId(0), Vec3::ZERO);
    let body = builder.add_body(
        BodyParams::new()
            .with_mass(MASS)
            .with_inertia(Mat3::IDENTITY * MASS),
    );
    builder
        .add_joint_prismatic(
            BodyId::NONE,
            body,
            Transform::IDENTITY,
            Transform::IDENTITY,
            Vec3::Y,
        )
        .unwrap();
    let shape = builder
        .add_shape_sphere(body, 0.5, Transform::IDENTITY)
        .unwrap();
    builder
        .set_shape_contact_material(
            shape,
            ContactMaterial {
                stiffness: STIFFNESS,
                damping: DAMPING,
                friction: None,
                ..Default::default()
            },
        )
        .unwrap();
    let model = builder.build().unwrap();
    let mut control = model.control();
    control.joint_target_mode.host_mut().unwrap()[0] = JointTargetMode::Position as u32;
    control.joint_target_kp.host_mut().unwrap()[0] = KP;
    control.joint_target_kd.host_mut().unwrap()[0] = KD;
    control.joint_motor_max_force.host_mut().unwrap()[0] = cap;
    control.joint_damping.host_mut().unwrap()[0] = brake;
    let mut contacts = Contacts::with_capacity(1);
    contacts.count = 1;
    contacts.a_index.host_mut().unwrap()[0] = u32::MAX;
    contacts.b_index.host_mut().unwrap()[0] = body.0;
    contacts.b_shape.host_mut().unwrap()[0] = shape.0;
    contacts.normal.host_mut().unwrap()[0] = Vec3::Y;
    contacts.depth.host_mut().unwrap()[0] = DEPTH;
    let input = model.state().unwrap();
    let mut output = model.state().unwrap();
    let mut solver = FeatherstoneSolver::new_cpu().with_stable_motor_feedback(true);
    solver
        .step(&model, &input, &control, &contacts, H, &mut output)
        .unwrap();
    let effort = solver.joint_efforts()[0];
    (
        output.joint_qd.host().unwrap()[0],
        effort.drive,
        effort.brake,
        solver.contact_forces()[0].normal_force,
    )
}

#[test]
fn the_model_solver_couples_drives_and_brakes_into_its_contacts() {
    let spring = STIFFNESS * H + DAMPING;
    let gain = KD + H * KP;
    for brake in [0.0, 30.0] {
        let (rate, drive, braking, force) = model_step(1e6, brake);
        let law = H * STIFFNESS * DEPTH / (MASS + H * (gain + brake + spring));
        eprintln!("model brake={brake} rate {rate:e} law {law:e} drive {drive:e}");
        assert!((rate - law).abs() <= 1e-12 * law, "rate {rate} law {law}");
        assert!((drive + gain * law).abs() <= 1e-9, "drive {drive}");
        assert!((braking + brake * law).abs() <= 1e-9, "brake {braking}");
        let pressure = STIFFNESS * (DEPTH - H * law) - DAMPING * law;
        assert!((force - pressure).abs() <= 1e-9, "force {force}");
    }
    let cap = 2.0;
    let (rate, drive, _, _) = model_step(cap, 0.0);
    let law = H * (STIFFNESS * DEPTH - cap) / (MASS + H * spring);
    eprintln!("model capped rate {rate:e} law {law:e} drive {drive:e}");
    assert!((rate - law).abs() <= 1e-12 * law, "rate {rate} law {law}");
    assert!((drive + cap).abs() <= 1e-12, "drive {drive} past cap {cap}");
}

/// Known gap: the device keeps drives and brakes at the force they hold before the contact acts, so
/// the slider leaves the ground 5.43, 8.44, 2.04 and 1.92 % faster than the laws of the tests above:
/// a held drive, a held drive with a brake, a drive the contact pushes past its cap, and one it
/// brings back inside. This test fails when the gap closes; then hold the device to `law`.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a hardware GPU"]
fn known_gap_gpu_drives_keep_their_force_through_a_contact() {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    println!("adapter={:?}", engine.adapter_info().unwrap());
    let (gain, spring) = (KD + H * KP, STIFFNESS * H + DAMPING);
    let mut moved = Vec::new();
    for limited in [false, true] {
        for (name, cap, brake, target, force, held) in [
            ("held", 1e6, 0.0, 0.0, 0.0, gain),
            ("held and braked", 1e6, 30.0, 0.0, 0.0, gain + 30.0),
            ("pushed past its cap", 2.0, 0.0, 0.0, -2.0, 0.0),
            (
                "brought back inside its cap",
                16.0,
                0.0,
                0.02,
                KP * 0.02,
                gain,
            ),
        ] {
            let law = H * (STIFFNESS * DEPTH + force) / (MASS + H * (spring + held));
            let free = (KP * target / (1.0 + H * gain / MASS)).min(cap);
            let fixed = H * (STIFFNESS * DEPTH + free) / (MASS + H * spring);
            let (world, joint) = slider(cap, brake, target, DEPTH, limited);
            let mut world = RigidWorld::from_scene_gpu(world.scene, engine.clone()).unwrap();
            world.solver.substeps = 1;
            world.step(H).unwrap();
            let j = world.scene.joint_index(joint).unwrap().index();
            let dof = world.scene.model().joint_dof_offset.host().unwrap()[j] as usize;
            let rate = world.scene.state().joint_qd.host().unwrap()[dof];
            println!("limited={limited} {name}: rate {rate:.7e} law {law:.7e} fixed {fixed:.7e}");
            if (rate - fixed).abs() > 1e-4 * fixed {
                moved.push(format!("limited={limited} {name}: {rate:.7e}"));
            }
        }
    }
    assert!(moved.is_empty(), "no longer the known gap: {moved:#?}");
}
