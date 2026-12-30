//! Solvers in a wind that varies from place to place: each part feels the air where it is.

use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle};
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::devices::{AIR_DENSITY, DragSpec, MotorLimits, PropellerSpec};
use molla_solvers::rigid_world::RigidWorld;
use molla_wind::{Gust, GustShape, Wind, WindSpec};

/// Eddies and a gust far larger than what stands in them; the gust reaches x = 40 m at 0.1 s.
fn wind() -> Wind {
    Wind::new(WindSpec {
        eddy_length: 60.0,
        gusts: vec![Gust {
            shape: GustShape::Pulse,
            wind: Vec3::X * 4.0,
            velocity: Vec3::X * 10.0,
            arrival: -3.9,
            length: 8.0,
            height: 20.0,
        }],
        ..WindSpec::new(Vec3::X * 6.0, Vec3::Y)
    })
    .unwrap()
}

/// A body too heavy to move.
fn heavy(world: &mut RigidWorld, position: Vec3) -> BodyHandle {
    world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(position)),
            additional_mass: Some(MassProperties {
                mass: 1e12,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(1e12)),
            }),
            ..Default::default()
        })
        .unwrap()
}

#[test]
fn drag_and_rotors_feel_the_air_where_they_are() {
    const DT: Real = 1.0 / 120.0;
    let wind = wind();
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    world.devices.aero.set_wind(wind.clone()).unwrap();
    let arm = Vec3::new(3.0, 1.0, -2.0);
    let area = Vec3::new(0.5, 0.8, 0.3);
    let places = [Vec3::new(40.0, 3.0, 0.0), Vec3::new(-15.0, 8.0, 12.0)];
    let parts = places.map(|place| {
        let body = heavy(&mut world, place);
        let drag = DragSpec {
            body,
            frame: Transform::from_translation(arm),
            area,
            density: AIR_DENSITY,
        };
        let rotor = PropellerSpec {
            body,
            frame: Transform::new(-arm, Quat::IDENTITY),
            thrust: [1.0e-5, 2.0e-4],
            torque: [0.0, 0.0],
            limits: MotorLimits {
                max_velocity: 1200.0,
                ..Default::default()
            },
            max_torque: 1.0,
            air: None,
        };
        let drag = world.devices.aero.insert(&world.scene, drag).unwrap();
        let rotor = world
            .devices
            .propellers
            .insert(&world.scene, rotor)
            .unwrap();
        world.devices.propellers.set_speed(rotor, 1000.0).unwrap();
        (drag, rotor)
    });
    for step in 0..120 {
        world.step(DT).unwrap();
        let time = Real::from(step) * DT;
        for (place, (drag, rotor)) in places.iter().zip(parts) {
            let air = wind.at(*place + arm, time);
            let expected = 0.5 * AIR_DENSITY * area * air.abs() * air;
            let force = world.devices.aero.reading(drag).unwrap().force;
            assert!(
                (force - expected).length() < 1e-6 * expected.length(),
                "step {step}: drag {force} for {expected}"
            );
            let rotor = world.devices.propellers.reading(rotor).unwrap();
            let expected =
                (1.0e-5 * rotor.omega + 2.0e-4 * wind.at(*place - arm, time).x) * rotor.omega.abs();
            assert!(
                (rotor.thrust - expected).abs() < 1e-6 * expected.abs().max(1.0),
                "step {step}: thrust {} for {expected}",
                rotor.thrust
            );
        }
    }
}
