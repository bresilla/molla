//! A drive and a brake on one DOF share its effort limit: the joint solve and
//! a contact solve keep their sum inside it with the drive inside its own box,
//! both falling short alike when the sum is bound; and a landing writes the
//! impulse its drive and brake answer the impact with into their efforts.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor, MotorModel};
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry, JointDesc};
use molla_sim::{
    BodyParams, ColliderMass, ContactMaterial, Contacts, FrictionCoefficients, JointTargetMode,
    JointType, MassProperties, ModelBuilder,
};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{FeatherstoneSolver, Solver};

const MASS: f64 = 2.0;
const H: f64 = 1.0 / 240.0;
const STIFFNESS: f64 = 1e5;
const DAMPING: f64 = 100.0;
const DEPTH: f64 = 1e-3;
const BRAKE: f64 = 5.0;

/// A velocity drive of `gain` toward `target`, capped at `cap`.
#[derive(Clone, Copy, Debug)]
struct Drive {
    gain: f64,
    target: f64,
    cap: f64,
}

/// Drive and brake torques at the end rate `v` under the effort `limit`: the
/// drive keeps its law inside its box; with the sum bound both laws fall short
/// alike and the drive stays inside its box.
fn torques(v: f64, drive: Drive, brake: f64, limit: f64) -> (f64, f64) {
    let reach = drive.cap.min(limit);
    let (law, braking) = (drive.gain * (drive.target - v), -brake * v);
    let held = law.clamp(-reach, reach);
    if (held + braking).abs() <= limit {
        return (held, braking);
    }
    let bound = limit.copysign(held + braking);
    let shortfall = (law + braking - bound) / (drive.gain + brake);
    let driving = (law - drive.gain * shortfall).clamp(-reach, reach);
    (driving, bound - driving)
}

/// Normal force of the contact `depth` deep at the end rate `v`.
fn pressure(v: f64, depth: Option<f64>) -> f64 {
    depth.map_or(0.0, |depth| {
        (STIFFNESS * (depth - H * v) - DAMPING * v).max(0.0)
    })
}

/// End rate of `m·(v − v₀) = h·(drive + brake + pressure)`, by bisection.
fn end_rate(rate: f64, drive: Drive, brake: f64, limit: f64, depth: Option<f64>) -> f64 {
    let residual = |v: f64| {
        let (driving, braking) = torques(v, drive, brake, limit);
        MASS * (v - rate) - H * (driving + braking + pressure(v, depth))
    };
    let (mut low, mut high) = (rate - 1e3, rate + 1e3);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if residual(middle) > 0.0 {
            high = middle;
        } else {
            low = middle;
        }
    }
    0.5 * (low + high)
}

/// One model-solver step of a vertical slider from `rate` under `drive`,
/// `brake` and the effort `limit`, on a contact `depth` deep if any: end rate,
/// drive and brake.
fn model_step(
    rate: f64,
    drive: Drive,
    brake: f64,
    limit: f64,
    depth: Option<f64>,
) -> (f64, f64, f64) {
    let mut builder = ModelBuilder::new();
    builder.set_world_gravity(WorldId(0), Vec3::ZERO);
    let body = builder.add_body(
        BodyParams::new()
            .with_mass(MASS)
            .with_inertia(Mat3::IDENTITY * MASS),
    );
    let joint = builder
        .add_joint_prismatic(
            BodyId::NONE,
            body,
            Transform::IDENTITY,
            Transform::IDENTITY,
            Vec3::Y,
        )
        .unwrap();
    builder.set_joint_effort_limit(joint, &[limit]).unwrap();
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
    control.joint_target_mode.host_mut().unwrap()[0] = JointTargetMode::Velocity as u32;
    control.joint_target_kd.host_mut().unwrap()[0] = drive.gain;
    control.joint_target_vel.host_mut().unwrap()[0] = drive.target;
    control.joint_motor_max_force.host_mut().unwrap()[0] = drive.cap;
    control.joint_damping.host_mut().unwrap()[0] = brake;
    let mut contacts = Contacts::with_capacity(1);
    if let Some(depth) = depth {
        contacts.count = 1;
        contacts.a_index.host_mut().unwrap()[0] = u32::MAX;
        contacts.b_index.host_mut().unwrap()[0] = body.0;
        contacts.b_shape.host_mut().unwrap()[0] = shape.0;
        contacts.normal.host_mut().unwrap()[0] = Vec3::Y;
        contacts.depth.host_mut().unwrap()[0] = depth;
    }
    let mut input = model.state().unwrap();
    input.joint_qd.host_mut().unwrap()[0] = rate;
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
    )
}

/// The step's rate, drive and brake against the oracle's, and the sum
/// against the effort limit.
fn check(case: &str, rate: f64, drive: Drive, brake: f64, limit: f64, depth: Option<f64>) {
    let (end, driving, braking) = model_step(rate, drive, brake, limit, depth);
    let expected = end_rate(rate, drive, brake, limit, depth);
    let (law, braked) = torques(expected, drive, brake, limit);
    eprintln!(
        "{case}: rate {end:e} ({expected:e}) drive {driving:e} ({law:e}) brake {braking:e} ({braked:e})"
    );
    assert!(
        (end - expected).abs() <= 1e-12 * expected.abs().max(1.0),
        "{case}: rate {end} expected {expected}"
    );
    assert!(
        (driving - law).abs() <= 1e-9 * law.abs().max(1.0),
        "{case}: drive {driving} expected {law}"
    );
    assert!(
        (braking - braked).abs() <= 1e-9 * braked.abs().max(1.0),
        "{case}: brake {braking} expected {braked}"
    );
    assert!(
        (driving + braking).abs() <= limit * (1.0 + 1e-12),
        "{case}: drive {driving} and brake {braking} past the limit {limit}"
    );
}

#[test]
fn the_joint_solve_keeps_drive_and_brake_inside_the_effort_limit() {
    let free = |cap| Drive {
        gain: 6.0,
        target: -1.0,
        cap,
    };
    // Sum bound with the drive inside its box, drive capped inside the sum,
    // both bound, and no limit at all.
    for (case, cap, limit) in [
        ("sum", 1e6, 20.0),
        ("cap", 5.0, 20.0),
        ("both", 15.0, 18.0),
        ("free", 1e6, f64::INFINITY),
    ] {
        check(case, 2.0, free(cap), BRAKE, limit, None);
    }
}

#[test]
fn a_contact_solve_keeps_drive_and_brake_inside_the_effort_limit() {
    let still = |cap| Drive {
        gain: 50.0,
        target: 0.0,
        cap,
    };
    // The contact lifts the slider from rest against drive and brake: sum
    // bound, drive capped inside the sum, and no limit.
    for (case, cap, limit) in [
        ("sum", 1e6, 4.0),
        ("cap", 2.0, 6.0),
        ("free", 1e6, f64::INFINITY),
    ] {
        check(case, 0.0, still(cap), 30.0, limit, Some(DEPTH));
    }
    // A slider driven into the ground with its sum bound before the contact.
    let lifting = Drive {
        gain: 6.0,
        target: 1.0,
        cap: 1e6,
    };
    check("bound", -2.0, lifting, BRAKE, 20.0, Some(DEPTH));
    // A drive capped before the contact that the contact brings back inside its box.
    for (case, limit) in [
        ("unpinned free", f64::INFINITY),
        ("unpinned", 200.0),
        ("unpinned sum", 50.0),
    ] {
        check(case, -2.0, still(60.0), 30.0, limit, Some(DEPTH));
    }
}

/// One runtime step of a ball on a vertical slider landing at 1 m/s under a
/// velocity drive toward `target` of `cap` and a brake: start and end rate, drive,
/// brake and the contact's impulse.
fn landing(target: f64, cap: f64, brake: f64) -> (f64, f64, f64, f64, f64) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    world.solver.substeps = 1;
    let material = ContactMaterial {
        stiffness: STIFFNESS,
        damping: DAMPING,
        friction: Some(FrictionCoefficients::uniform(0.0)),
        ..Default::default()
    };
    let start = Vec3::Y * (0.5 - 1e-4);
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
                mode: JointTargetMode::Velocity,
                model: MotorModel::Force,
                target_velocity: target,
                damping: 50.0,
                max_force: cap,
                ..Default::default()
            },
        )
        .unwrap();
    world
        .scene
        .set_joint_brake(joint, JointAxis::LinX, brake)
        .unwrap();
    world
        .scene
        .set_generalized_velocities_with_wake(&[-1.0], true)
        .unwrap();
    let j = world.scene.joint_index(joint).unwrap().index();
    let dof = world.scene.model().joint_dof_offset.host().unwrap()[j] as usize;
    let rate = world.scene.state().joint_qd.host().unwrap()[dof];
    world.step(H).unwrap();
    let end = world.scene.state().joint_qd.host().unwrap()[dof];
    let effort = world.solver.joint_efforts()[dof];
    let impulse = world
        .contact_pairs()
        .iter()
        .flat_map(|pair| &pair.points)
        .map(|point| point.normal_impulse)
        .sum();
    (rate, end, effort.drive, effort.brake, impulse)
}

#[test]
fn a_landing_writes_its_drive_and_brake_impulses_into_their_efforts() {
    // A drive pressing the ball down, the same capped and crossing its cap,
    // and a capped drive whose law stays past its cap through the landing.
    for (target, cap) in [(-0.5, 1e6), (-0.5, 5.0), (0.5, 5.0)] {
        let case = format!("target {target} cap {cap}");
        let (rate, end, drive, brake, impulse) = landing(target, cap, 30.0);
        let law = (50.0 * (target - end)).clamp(-cap, cap);
        eprintln!(
            "{case}: rate {rate} -> {end:e} drive {drive:e} ({law:e}) brake {brake:e} impulse {impulse:e}"
        );
        assert!(
            rate == -1.0 && impulse > 0.5 * MASS,
            "{case}: no impact {impulse}"
        );
        // The efforts carry the step's momentum with the contact's impulse.
        let momentum = MASS * (end - rate) - H * (drive + brake) - impulse;
        assert!(
            momentum.abs() <= 1e-9,
            "{case}: momentum off by {momentum:e}"
        );
        assert!(
            (drive - law).abs() <= 1e-9 * law.abs().max(1.0),
            "{case}: drive {drive} law {law}"
        );
        assert!((brake + 30.0 * end).abs() <= 1e-9, "{case}: brake {brake}");
    }
}
