//! A frictionless ball that meets the floor under RK4.

use molla_math::{Mat3, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry};
use molla_sim::{BodyParams, ColliderMass, MassProperties};
use molla_solvers::{Integrator, rigid_world::RigidWorld};

const DT: f64 = 1.0 / 240.0;
const RADIUS: f64 = 0.05;

/// Spin and upward speed of the ball after it meets the floor at `down` and 5 m/s across.
fn bounce(substeps: usize, restitution: f64, down: f64) -> (f64, f64) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    world.solver.integrator = Integrator::Rk4;
    world.solver.substeps = substeps;
    let ball = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(Vec3::Y * (RADIUS + down * 0.0213)),
            velocity: SpatialVector::new(Vec3::new(5.0, -down, 0.0), Vec3::ZERO),
            additional_mass: Some(MassProperties {
                mass: 1.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY * 0.001,
            }),
            ..Default::default()
        })
        .unwrap();
    let floor = ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 0.1, 5.0),
    };
    for (parent, at, geometry) in [
        (
            Some(ball),
            Vec3::ZERO,
            ColliderGeometry::Ball { radius: RADIUS },
        ),
        (None, Vec3::NEG_Y * 0.1, floor),
    ] {
        let mut skin = ColliderDesc::new(geometry);
        skin.parent = parent;
        skin.pose = Transform::from_translation(at);
        skin.mass = ColliderMass::Mass(0.0);
        skin.friction = 0.0;
        skin.restitution = restitution;
        world.scene.insert_collider(skin).unwrap();
    }
    for _ in 0..12 {
        world.step(DT).unwrap();
    }
    let velocity = world.scene.body_velocity(ball).unwrap();
    (velocity.angular.length(), velocity.linear.y)
}

#[test]
fn a_hit_returns_the_restitution_without_spin() {
    for substeps in [1, 8] {
        for restitution in [0.0, 0.5, 1.0] {
            let (spin, up) = bounce(substeps, restitution, 5.0);
            assert!(
                (up - 5.0 * restitution).abs() < 1e-9 && spin < 1e-9,
                "{substeps} substeps, e={restitution}: {up} m/s, {spin} rad/s"
            );
        }
    }
}

#[test]
fn a_soft_touch_while_sliding_fast_gives_no_spin() {
    for substeps in [1, 8] {
        let (spin, up) = bounce(substeps, 0.0, 0.15);
        assert!(
            up > -0.015 && spin < 1e-9,
            "{substeps} substeps: {up} m/s, {spin} rad/s"
        );
    }
}
