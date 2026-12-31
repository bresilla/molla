//! A motor between two masses answers the blow on one of them in the same step: a leg that lands,
//! and a leg whose upper mass meets its joint stop. The masses move along one line without gravity,
//! so the speeds follow from `m dv = impulses` with the motor's law at the new rate.

use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{
    BodyDesc, ColliderDesc, ColliderGeometry, JointDesc, JointHandle, RigidScene,
};
use molla_sim::{
    BodyParams, ColliderMass, ContactMaterial, FrictionCoefficients, JointTargetMode, JointType,
    MassProperties,
};
use molla_solvers::rigid_world::RigidWorld;

const UPPER: Real = 10.0;
const FOOT: Real = 1.0;
const RADIUS: Real = 0.1;
const LEG: Real = 0.5;
const SPEED: Real = 4.0;
const KP: Real = 4000.0;
const KD: Real = 100.0;

/// The leg falls at `SPEED` with its motor at rest on its target. The foot touches the ground, or
/// the upper mass stands at its lower stop far above it.
fn leg(limit: Real, stop: bool) -> RigidScene {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(Vec3::ZERO).unwrap();
    let foot_height = if stop { 5.0 } else { RADIUS };
    let material = ContactMaterial {
        stiffness: 1.0e5,
        damping: 200.0,
        friction: Some(FrictionCoefficients::uniform(0.0)),
        ..Default::default()
    };
    let mut body = |mass: Real, height: Real| {
        scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_position(Vec3::Y * height),
                additional_mass: Some(MassProperties {
                    mass,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::IDENTITY * (0.01 * mass),
                }),
                ..Default::default()
            })
            .unwrap()
    };
    let upper = body(UPPER, foot_height + LEG);
    let foot = body(FOOT, foot_height);
    let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius: RADIUS });
    ball.parent = Some(foot);
    ball.mass = ColliderMass::Mass(0.0);
    ball.contact_material = material;
    scene.insert_collider(ball).unwrap();
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(2.0, 0.1, 2.0),
    });
    ground.pose = Transform::from_translation(-Vec3::Y * 0.1);
    ground.contact_material = material;
    scene.insert_collider(ground).unwrap();
    let mut slide = |parent, child, at: Vec3| -> JointHandle {
        scene
            .insert_joint(JointDesc {
                parent,
                child,
                kind: JointType::Prismatic,
                axis: Vec3::Y,
                frame_parent: Transform::from_translation(at),
                frame_child: Transform::IDENTITY,
            })
            .unwrap()
    };
    let rail = slide(None, upper, Vec3::Y * (foot_height + LEG));
    let knee = slide(Some(upper), foot, Vec3::Y * -LEG);
    if stop {
        scene
            .set_joint_limits(rail, JointAxis::LinX, Some([0.0, 10.0]))
            .unwrap();
    }
    let motor = JointMotor {
        mode: JointTargetMode::Position,
        stiffness: KP,
        damping: KD,
        max_force: limit,
        ..Default::default()
    };
    scene.set_joint_motor(knee, JointAxis::LinX, motor).unwrap();
    let mut rates = vec![0.0; scene.model().joint_dof_total];
    let joint = scene.joint_index(rail).unwrap().index();
    rates[scene.model().joint_dof_offset.host().unwrap()[joint] as usize] = -SPEED;
    scene
        .set_generalized_velocities_with_wake(&rates, true)
        .unwrap();
    scene
}

/// Speeds of the upper mass and of the foot after one step of `dt`.
fn step(mut world: RigidWorld, dt: Real) -> [Real; 2] {
    world.solver.substeps = 1;
    world.step(dt).unwrap();
    let speeds = world.scene.state().body_qd.host().unwrap();
    [speeds[0].linear.y, speeds[1].linear.y]
}

/// Change of speed the motor gives `mass` when the other mass changes by `SPEED`.
fn dragged(mass: Real, limit: Real, dt: Real) -> Real {
    let gain = dt * (KD + dt * KP);
    (gain * SPEED / (mass + gain)).min(dt * limit / mass)
}

/// The step length, the motor's limit and whether the upper mass meets its stop.
const CASES: [(Real, Real, bool); 5] = [
    (1.0 / 240.0, 1.0e9, false),
    (1.0 / 1920.0, 1.0e9, false),
    (1.0 / 240.0, 100.0, false),
    (1.0 / 240.0, 1.0e9, true),
    (1.0 / 240.0, 100.0, true),
];

/// The speeds after the step, and those of a motor that keeps the torque it had before the blow.
fn laws(dt: Real, limit: Real, stop: bool) -> [[Real; 2]; 2] {
    if stop {
        [[0.0, dragged(FOOT, limit, dt) - SPEED], [0.0, -SPEED]]
    } else {
        [[dragged(UPPER, limit, dt) - SPEED, 0.0], [-SPEED, 0.0]]
    }
}

#[test]
fn a_held_motor_passes_a_blow_on_within_the_step() {
    for (dt, limit, stop) in CASES {
        let speeds = step(RigidWorld::from_scene(leg(limit, stop)).unwrap(), dt);
        let law = laws(dt, limit, stop)[0];
        println!("dt {dt:.3e} limit {limit:.0e} stop {stop}: {speeds:?} law {law:?}");
        for (speed, law) in speeds.iter().zip(law) {
            assert!((speed - law).abs() <= 1e-6 * SPEED, "{speeds:?} {law}");
        }
    }
}

/// Known gap: the device keeps the motor's torque through impacts and joint stops. The upper mass
/// loses 0 instead of 0.1854, 0.0212 and 0.0417 m/s, the foot 0 instead of 1.3084 and 0.4167 m/s.
/// This test fails when the gap closes; then hold the device to the first law.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a hardware GPU"]
fn known_gap_gpu_motor_keeps_its_torque_through_a_blow() {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    println!("adapter={:?}", engine.adapter_info().unwrap());
    let mut moved = Vec::new();
    for (dt, limit, stop) in CASES {
        let world = RigidWorld::from_scene_gpu(leg(limit, stop), engine.clone()).unwrap();
        let speeds = step(world, dt);
        let [law, fixed] = laws(dt, limit, stop);
        println!(
            "dt {dt:.3e} limit {limit:.0e} stop {stop}: {speeds:?} law {law:?} fixed torque {fixed:?}"
        );
        if speeds
            .iter()
            .zip(fixed)
            .any(|(speed, fixed)| (speed - fixed).abs() > 1e-4 * SPEED)
        {
            moved.push(format!(
                "dt {dt:.3e} limit {limit:.0e} stop {stop}: {speeds:?}"
            ));
        }
    }
    assert!(moved.is_empty(), "no longer the known gap: {moved:#?}");
}
