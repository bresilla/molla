//! Chains with more degrees of freedom than the small joint solvers take.
use glam::EulerRot;
use molla_math::{Mat3, Transform, Vec3};
use molla_sim::joint_control::{JointAxes, JointAxis, JointMotor};
use molla_sim::runtime::{BodyDesc, BodyHandle, JointDesc, JointHandle, RigidScene};
use molla_sim::{BodyParams, JointTargetMode, JointType, MassProperties};

pub const LINK: f64 = 0.25;
pub const BOUND: f64 = 0.3;

fn link(scene: &mut RigidScene, i: usize, mass: f64) -> BodyHandle {
    let centre = Vec3::new((i as f64 + 0.5) * LINK, 0.0, 0.0);
    scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(centre)),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::new(2e-3, 6e-3, 6e-3) * mass),
            }),
            ..Default::default()
        })
        .unwrap()
}

fn join(
    scene: &mut RigidScene,
    parent: Option<BodyHandle>,
    child: BodyHandle,
    kind: JointType,
) -> JointHandle {
    let half = Vec3::X * 0.5 * LINK;
    scene
        .insert_joint(JointDesc {
            parent,
            child,
            kind,
            axis: Vec3::Z,
            frame_parent: Transform::from_translation(if parent.is_some() {
                half
            } else {
                Vec3::ZERO
            }),
            frame_child: Transform::from_translation(-half),
        })
        .unwrap()
}

/// A hanging chain whose joints turn about three axes, each within [`BOUND`]; the first turns
/// about two only, so the angle limits are solved together.
pub fn limited(links: usize) -> (RigidScene, Vec<BodyHandle>) {
    let mut scene = RigidScene::new().unwrap();
    let mut bodies = Vec::new();
    for i in 0..links {
        let body = link(&mut scene, i, 1.0 - 0.02 * i as f64);
        let joint = join(&mut scene, bodies.last().copied(), body, JointType::D6);
        let locks = match i {
            0 => JointAxes::LIN.with(JointAxis::AngX),
            _ => JointAxes::LIN,
        };
        scene.set_joint_locked_axes(joint, locks).unwrap();
        for axis in [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ] {
            if !locks.contains(axis) {
                let limits = Some([-BOUND, BOUND]);
                scene.set_joint_limits(joint, axis, limits).unwrap();
            }
        }
        bodies.push(body);
    }
    scene.set_gravity(Vec3::new(1.0, -9.81, 2.5)).unwrap();
    (scene, bodies)
}

/// Largest angle by which a joint of [`limited`] is past its limit.
pub fn past_limit(scene: &RigidScene, bodies: &[BodyHandle]) -> f64 {
    let turn = |i: usize| scene.body_pose(bodies[i]).unwrap().rotation;
    (1..bodies.len())
        .map(|i| {
            let (x, y, z) = (turn(i - 1).inverse() * turn(i)).to_euler(EulerRot::XYZ);
            x.abs().max(y.abs()).max(z.abs()) - BOUND
        })
        .fold(0.0, f64::max)
}

/// A chain of hinges in free space; `driven` of them have a speed motor of the given stiffness.
pub fn driven(links: usize, driven: usize, stiffness: f64) -> (RigidScene, Vec<BodyHandle>) {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(Vec3::ZERO).unwrap();
    let mut bodies = Vec::new();
    for i in 0..links {
        let body = link(&mut scene, i, 1.0 + 0.5 * (i % 3) as f64);
        let joint = join(
            &mut scene,
            bodies.last().copied(),
            body,
            JointType::Revolute,
        );
        if i < driven {
            let motor = JointMotor {
                mode: JointTargetMode::Velocity,
                target_velocity: speed(i),
                damping: stiffness,
                ..Default::default()
            };
            (scene.set_joint_motor(joint, JointAxis::AngX, motor)).unwrap();
        }
        bodies.push(body);
    }
    (scene, bodies)
}

/// Speed the motor of hinge `i` in [`driven`] aims for, in rad/s.
pub fn speed(i: usize) -> f64 {
    [0.5, -0.3, 0.2, -0.6, 0.4][i % 5]
}

/// Largest difference between the speed of a driven hinge and its goal.
pub fn speed_error(scene: &RigidScene, bodies: &[BodyHandle], driven: usize) -> f64 {
    let rate = |i: usize| scene.body_velocity(bodies[i]).unwrap().angular.z;
    (0..driven)
        .map(|i| (rate(i) - if i == 0 { 0.0 } else { rate(i - 1) } - speed(i)).abs())
        .fold(0.0, f64::max)
}

/// Largest speed of a joint of [`limited`], in rad/s.
pub fn joint_speed(scene: &RigidScene, bodies: &[BodyHandle]) -> f64 {
    let rate = |i: usize| scene.body_velocity(bodies[i]).unwrap().angular;
    (1..bodies.len())
        .map(|i| (rate(i) - rate(i - 1)).length())
        .fold(0.0, f64::max)
}
