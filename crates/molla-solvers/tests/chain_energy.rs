//! Energy of a free-swinging chain of rods on alternating hinge axes, released
//! straight and at rest.

use molla_math::{Mat3, Quat, Transform, Vec3};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{BodyDesc, BodyHandle, JointDesc};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::Integrator;
use molla_solvers::rigid_world::RigidWorld;

const PITCH: f64 = 0.12;
const RADIUS: f64 = 0.025;
const MASS: f64 = 0.2;
const PIVOT: Vec3 = Vec3::new(-1.4, 4.3, -0.6);

/// `count` rods hinged end to end from a fixed pivot, about world Z and X in turn.
fn chain(count: usize, limit: Option<f64>) -> (RigidWorld, Vec<BodyHandle>) {
    let mut world = RigidWorld::new().unwrap();
    let along = Vec3::new(1.0, 0.0, 0.6).normalize();
    let rotation = Quat::from_rotation_arc(Vec3::Y, along);
    let across = MASS * PITCH * PITCH / 12.0;
    let inertia = Vec3::new(across, 0.5 * MASS * RADIUS * RADIUS, across);
    let mut links: Vec<BodyHandle> = Vec::new();
    for i in 0..count {
        let centre = PIVOT + along * ((i as f64 + 0.5) * PITCH);
        let link = world
            .scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_pose(Transform::new(centre, rotation)),
                additional_mass: Some(MassProperties {
                    mass: MASS,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(inertia),
                }),
                ..Default::default()
            })
            .unwrap();
        let anchor = Transform::from_translation(centre - along * (0.5 * PITCH));
        let parent = links.last().copied();
        let frame = |body: Option<BodyHandle>| match body {
            Some(body) => world
                .scene
                .body_pose(body)
                .unwrap()
                .inverse()
                .compose(&anchor),
            None => anchor,
        };
        let joint = JointDesc {
            parent,
            child: link,
            kind: JointType::Revolute,
            frame_parent: frame(parent),
            frame_child: frame(Some(link)),
            axis: if i % 2 == 0 { Vec3::Z } else { Vec3::X },
        };
        let joint = world.scene.insert_joint(joint).unwrap();
        if let Some(limit) = limit {
            world
                .scene
                .set_joint_limits(joint, JointAxis::AngX, Some([-limit, limit]))
                .unwrap();
        }
        links.push(link);
    }
    (world, links)
}

fn energy(world: &RigidWorld, links: &[BodyHandle]) -> f64 {
    let scene = &world.scene;
    links
        .iter()
        .map(|&link| {
            let mass = scene.body_mass_properties(link).unwrap();
            let velocity = scene.body_velocity(link).unwrap();
            let turn = Mat3::from_quat(scene.body_pose(link).unwrap().rotation);
            let spin = turn.transpose() * velocity.angular;
            0.5 * mass.mass * velocity.linear.length_squared() + 0.5 * spin.dot(mass.inertia * spin)
                - mass.mass
                    * scene
                        .gravity()
                        .dot(scene.body_world_com(link).unwrap() - PIVOT)
        })
        .sum()
}

/// Energy extremes of a run over its scale, `m g` of the chain times its length.
#[derive(Debug, Default)]
struct Extremes {
    /// Most energy above the start.
    gain: f64,
    /// Most energy below the start.
    loss: f64,
    /// Largest rise from any earlier energy.
    rise: f64,
}

fn swing(world: &mut RigidWorld, links: &[BodyHandle], hz: f64, seconds: f64) -> Extremes {
    let start = energy(world, links);
    let count = links.len() as f64;
    let scale = count * MASS * world.scene.gravity().length() * count * PITCH;
    let mut extremes = Extremes::default();
    for step in 0..(seconds * hz).round() as usize {
        world
            .step(1.0 / hz)
            .unwrap_or_else(|error| panic!("step {step} at {hz} Hz: {error}"));
        let change = (energy(world, links) - start) / scale;
        assert!(change.is_finite(), "step {step} at {hz} Hz: {change}");
        extremes.gain = extremes.gain.max(change);
        extremes.loss = extremes.loss.max(-change);
        extremes.rise = extremes.rise.max(change + extremes.loss);
    }
    extremes
}

#[test]
fn rk4_stops_never_add_energy() {
    let long = [120.0, 240.0].map(|hz| (32, hz, 4.0));
    let short = [120.0, 240.0, 480.0].map(|hz| (8, hz, 3.0));
    for (count, hz, seconds) in long.into_iter().chain(short) {
        let (mut world, links) = chain(count, Some(0.45));
        world.solver.integrator = Integrator::Rk4;
        let extremes = swing(&mut world, &links, hz, seconds);
        println!("rk4 limits, {count} rods, {hz} Hz: {extremes:?}");
        assert!(extremes.gain < 1e-9, "{count} rods, {hz} Hz: {extremes:?}");
    }
}
