//! Contacts under the Runge-Kutta integrator, against motions with exact answers.

use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::Integrator;
use molla_solvers::rigid_world::RigidWorld;

const G: f64 = 9.81;
const RADIUS: f64 = 0.05;

fn world(integrator: Integrator) -> RigidWorld {
    let mut world = RigidWorld::new().unwrap();
    world.solver.integrator = integrator;
    world.solver.substeps = 1;
    world
}

/// A floor with its top through the origin, `turn` from level.
fn add_floor(world: &mut RigidWorld, turn: Quat, friction: f64) {
    let mut floor = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(20.0, 0.5, 20.0),
    });
    floor.pose = Transform::new(turn * Vec3::Y * -0.5, turn);
    floor.friction = friction;
    floor.restitution = 0.0;
    world.scene.insert_collider(floor).unwrap();
}

/// A unit mass with principal moments `inertia` and the shape `geometry`.
fn add_body(
    world: &mut RigidWorld,
    pose: Transform,
    inertia: Vec3,
    geometry: ColliderGeometry,
    friction: f64,
) -> BodyHandle {
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass: 1.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(inertia),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut shape = ColliderDesc::new(geometry);
    shape.parent = Some(body);
    shape.friction = friction;
    shape.restitution = 0.0;
    world.scene.insert_collider(shape).unwrap();
    body
}

const ARM: f64 = 0.5;
const MOMENT: f64 = 0.002;
const TILT: f64 = 0.6;
const START: f64 = 1.2;
const SPEED: f64 = 2.0;

struct Swing {
    /// Angle of the rod in the plane after every step (rad).
    angles: Vec<f64>,
    /// Largest spin about the rod (rad/s).
    spin: f64,
    /// Largest distance from the plane (m).
    depth: f64,
}

/// One second of a rod on a ball joint whose ball end slides on a frictionless tilted plane
/// through the joint. Without `plane`, gravity acts along the plane only, and the motion is the
/// same.
fn swing(integrator: Integrator, hz: usize, plane: bool) -> Swing {
    let mut world = world(integrator);
    let turn = Quat::from_rotation_z(TILT);
    let normal = turn * Vec3::Y;
    let down = turn * Vec3::NEG_X;
    let side = normal.cross(down);
    let start = (down * START.cos() + side * START.sin()) * ARM;
    let lift = normal * RADIUS;
    if plane {
        add_floor(&mut world, turn, 0.0);
    } else {
        world.scene.set_gravity(down * (G * TILT.sin())).unwrap();
    }
    let ball = add_body(
        &mut world,
        Transform::from_translation(start + lift),
        Vec3::splat(MOMENT),
        ColliderGeometry::Ball { radius: RADIUS },
        0.0,
    );
    world
        .scene
        .insert_joint(JointDesc {
            parent: None,
            child: ball,
            kind: JointType::Ball,
            frame_parent: Transform::from_translation(lift),
            frame_child: Transform::from_translation(-start),
            axis: normal,
        })
        .unwrap();
    let rate = normal * SPEED;
    world
        .scene
        .set_body_velocity(ball, SpatialVector::new(rate.cross(start), rate))
        .unwrap();
    let (mut spin, mut depth) = (0.0_f64, 0.0_f64);
    let angles = (0..hz)
        .map(|_| {
            world.step(1.0 / hz as f64).unwrap();
            let rod = world.scene.body_pose(ball).unwrap().position - lift;
            let turning = world.scene.body_velocity(ball).unwrap().angular;
            spin = spin.max(turning.dot(rod.normalize()).abs());
            depth = depth.max(rod.dot(normal).abs());
            rod.dot(side).atan2(rod.dot(down))
        })
        .collect();
    Swing {
        angles,
        spin,
        depth,
    }
}

/// The normal force of a frictionless plane does no work and turns the ball about no axis.
#[test]
fn rod_sliding_on_a_plane_swings_as_without_it() {
    for hz in [120, 240, 480, 960] {
        let sliding = swing(Integrator::Rk4, hz, true);
        let free = swing(Integrator::Rk4, hz, false);
        let apart = sliding
            .angles
            .iter()
            .zip(&free.angles)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let Swing { spin, depth, .. } = sliding;
        println!("rk4 {hz} Hz: {apart:e} rad apart, spin {spin:e} rad/s, depth {depth:e} m");
        assert!(apart < 1e-6, "{hz} Hz: {apart:e} rad apart");
        assert!(spin < 1e-6, "{hz} Hz: {spin:e} rad/s");
        assert!(depth < 1e-4, "{hz} Hz: {depth:e} m");
    }
}

/// Change of speed over one second of a round body rolling on a level floor.
fn rolled(integrator: Integrator, geometry: ColliderGeometry, hz: usize) -> (f64, f64) {
    let mut world = world(integrator);
    add_floor(&mut world, Quat::IDENTITY, 1.0);
    // The shape's axis lies across the motion.
    let pose = Transform::new(Vec3::Y * RADIUS, Quat::from_rotation_arc(Vec3::Y, Vec3::Z));
    let moment = 0.5 * RADIUS * RADIUS;
    let body = add_body(&mut world, pose, Vec3::splat(moment), geometry, 1.0);
    let speed = 1.0;
    let rolling = SpatialVector::new(Vec3::X * speed, Vec3::NEG_Z * (speed / RADIUS));
    world.scene.set_body_velocity(body, rolling).unwrap();
    for _ in 0..hz {
        world.step(1.0 / hz as f64).unwrap();
    }
    let end = world.scene.body_velocity(body).unwrap();
    (end.linear.x - speed, end.angular.z + speed / RADIUS)
}

#[test]
fn round_bodies_keep_rolling_at_their_speed() {
    let half_height = 0.1;
    for (name, geometry) in [
        ("ball", ColliderGeometry::Ball { radius: RADIUS }),
        (
            "capsule",
            ColliderGeometry::Capsule {
                half_height,
                radius: RADIUS,
            },
        ),
        (
            "cylinder",
            ColliderGeometry::Cylinder {
                half_height,
                radius: RADIUS,
            },
        ),
    ] {
        let euler = rolled(Integrator::Euler, geometry.clone(), 120);
        let (linear, angular) = rolled(Integrator::Rk4, geometry, 120);
        println!("{name}: euler {euler:?}, rk4 {linear:e} m/s {angular:e} rad/s");
        assert!(linear.abs() < 1e-3, "{name}: {linear:e} m/s");
        assert!(angular.abs() < 1e-3 / RADIUS, "{name}: {angular:e} rad/s");
    }
}
