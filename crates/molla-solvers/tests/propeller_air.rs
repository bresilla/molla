//! The measured law of a propeller and the measured loads of a rotor in moving air on one body.

use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::runtime::BodyDesc;
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::devices::{MotorLimits, PropellerReading, PropellerSpec, RotorAir};
use molla_solvers::rigid_world::RigidWorld;
use molla_wind::propeller::{Coefficients, Propeller};
use std::f64::consts::FRAC_PI_2;

const DIAMETER: Real = 0.4826;
const SPEED: Real = 300.0;

fn measured() -> Propeller {
    Propeller::new(Coefficients::PITCH_12_OF_19, DIAMETER, 1.225)
}

/// One step of a propeller on a heavy body at rest, its shaft up, that turns at `speed` in `wind`;
/// nothing if the world refuses it.
fn step(
    law: Propeller,
    air: Option<RotorAir>,
    speed: Real,
    wind: Vec3,
) -> Option<PropellerReading> {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(Vec3::Y * 5.0)),
            additional_mass: Some(MassProperties {
                mass: 1e6,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(1e6)),
            }),
            ..Default::default()
        })
        .unwrap();
    let spec = PropellerSpec {
        body,
        frame: Transform::from_rotation(Quat::from_rotation_z(FRAC_PI_2)),
        thrust: law.thrust,
        torque: law.torque,
        limits: MotorLimits {
            max_velocity: 1000.0,
            ..Default::default()
        },
        max_torque: Real::INFINITY,
        air,
    };
    let propeller = world.devices.propellers.insert(&world.scene, spec).ok()?;
    world
        .devices
        .propellers
        .set_speed(propeller, speed)
        .unwrap();
    world.devices.aero.set_wind(wind).unwrap();
    world.step(1e-3).unwrap();
    world.devices.propellers.reading(propeller)
}

fn close(found: Real, wanted: Real, scale: Real) {
    assert!(
        (found - wanted).abs() < 1e-6 * scale.abs(),
        "{found}, not {wanted}"
    );
}

#[test]
fn in_still_air_both_give_the_measured_law() {
    let air = Some(RotorAir::sun_2020(0.5 * DIAMETER));
    for speed in [SPEED, -SPEED] {
        let [thrust, torque] = measured().loads(speed, 0.0);
        for (law, air) in [(measured(), None), (measured().standing(), air)] {
            let r = step(law, air, speed, Vec3::ZERO).unwrap();
            close(r.thrust, thrust, thrust);
            close(r.torque, torque, torque);
            assert!(r.air_force.length() < 1e-6);
        }
    }
    // By hand from the coefficients.
    let [thrust, torque] = measured().loads(SPEED, 0.0);
    close(thrust, 14.724291159569747, thrust);
    close(torque, 0.464246327234371, torque);
}

#[test]
fn without_air_loads_wind_from_ahead_takes_thrust_by_the_law() {
    // Wind of 8 m/s down onto a propeller that pushes up: it advances with 8 m/s. By hand.
    let r = step(measured(), None, SPEED, Vec3::NEG_Y * 8.0).unwrap();
    close(r.advance, 8.0, 8.0);
    close(r.thrust, 11.479292073611754, r.thrust);
    close(r.torque, 0.49171551238802647, r.torque);
    // Wind from the side does nothing to this law.
    let side = step(measured(), None, SPEED, Vec3::X * 8.0).unwrap();
    close(side.world_force.x, 0.0, side.thrust);
    close(side.thrust, 14.724291159569747, side.thrust);
}

#[test]
fn air_loads_act_on_top_of_the_measured_law() {
    // Wind, then thrust, torque and force in the rotor's plane from Sun's coefficients by a second
    // program.
    let air = Some(RotorAir::sun_2020(0.5 * DIAMETER));
    for (wind, thrust, torque, [x, z]) in [
        (
            Vec3::X * 8.0,
            14.40335768829635,
            0.5020713566832254,
            [2.5441557373103794, -1.4713307436367413],
        ),
        (
            Vec3::new(6.0, -5.0, 0.0),
            11.457786492464505,
            0.3990140942105227,
            [1.9081168029827846, -1.1034980577275562],
        ),
    ] {
        let r = step(measured().standing(), air, SPEED, wind).unwrap();
        println!("{wind}: {r:?}");
        close(r.thrust, thrust, thrust);
        close(r.torque, torque, torque);
        close(r.world_force.x, x, thrust);
        close(r.world_force.y, thrust, thrust);
        close(r.world_force.z, z, thrust);
    }
}

#[test]
fn the_loss_at_speed_cannot_count_twice() {
    let air = Some(RotorAir::sun_2020(0.5 * DIAMETER));
    assert!(step(measured(), air, SPEED, Vec3::ZERO).is_none());
    assert!(step(measured().standing(), air, SPEED, Vec3::ZERO).is_some());
}
