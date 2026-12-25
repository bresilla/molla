//! Joint drives and brakes answer backward-Euler contact rows inside the same
//! step: a slider pressed into the ground by its own contact meets the coupled
//! law, and a capped drive stays at its cap when the contact pushes past it,
//! through the runtime world's deferred solve and the model solver's own.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor, MotorModel};
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry, JointDesc, JointHandle};
use molla_sim::{
    BodyParams, ColliderMass, ContactMaterial, Contacts, FrictionCoefficients, JointTargetMode,
    JointType, MassProperties, ModelBuilder,
};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{FeatherstoneSolver, Solver};

const MASS: f64 = 2.0;
const DEPTH: f64 = 1e-3;
const STIFFNESS: f64 = 1e5;
const DAMPING: f64 = 100.0;
const KP: f64 = 1e3;
const KD: f64 = 50.0;
const H: f64 = 1.0 / 240.0;

/// A ball on a vertical slider to the world, sunk `DEPTH` into the ground at
/// rest, held at its start by a position drive of `cap` and a `brake`.
fn slider(cap: f64, brake: f64) -> (RigidWorld, JointHandle) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    world.solver.substeps = 1;
    let material = ContactMaterial {
        stiffness: STIFFNESS,
        damping: DAMPING,
        friction: Some(FrictionCoefficients::uniform(0.0)),
        ..Default::default()
    };
    let start = Vec3::Y * (0.5 - DEPTH);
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
                target_position: 0.0,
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
    for brake in [0.0, 30.0] {
        let (mut world, joint) = slider(1e6, brake);
        let (rate, drive, braking, impulse) = first_step(&mut world, joint);
        let gain = KD + H * KP;
        let spring = STIFFNESS * H + DAMPING;
        let law = H * STIFFNESS * DEPTH / (MASS + H * (gain + brake + spring));
        eprintln!("brake={brake} rate {rate:e} law {law:e} drive {drive:e} brake {braking:e}");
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
    let (mut world, joint) = slider(cap, 0.0);
    let (rate, drive, _, _) = first_step(&mut world, joint);
    let spring = STIFFNESS * H + DAMPING;
    let law = H * (STIFFNESS * DEPTH - cap) / (MASS + H * spring);
    eprintln!("capped rate {rate:e} law {law:e} drive {drive:e}");
    assert!((rate - law).abs() <= 1e-12 * law, "rate {rate} law {law}");
    assert!((drive + cap).abs() <= 1e-12, "drive {drive} past cap {cap}");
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
