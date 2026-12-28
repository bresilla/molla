//! Air loads on a vehicle: in an even wind they are the measured coefficients again, and a gust
//! that comes from ahead reaches the front axle first.

use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle};
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::devices::{AIR_DENSITY, DOCTON_1996, VehicleAirId, VehicleAirSpec};
use molla_solvers::rigid_world::RigidWorld;
use molla_wind::{Gust, GustShape, Wind, WindSpec};

const AREA: Real = 2.8;
const WHEELBASE: Real = 2.745;
const MASS: Real = 1e9;

/// A body too heavy to be moved by air that drives along +X, with +Y left and +Z up.
fn vehicle(speed: Real) -> (RigidWorld, BodyHandle, VehicleAirId) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(Vec3::Z * 0.7)),
            additional_mass: Some(MassProperties {
                mass: MASS,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(MASS)),
            }),
            ..Default::default()
        })
        .unwrap();
    let motion = SpatialVector::new(Vec3::X * speed, Vec3::ZERO);
    world.scene.set_body_velocity(body, motion).unwrap();
    let spec = VehicleAirSpec {
        body,
        frame: Transform::from_translation(Vec3::NEG_Z * 0.7),
        area: AREA,
        wheelbase: WHEELBASE,
        height: 1.0,
        density: AIR_DENSITY,
        rows: DOCTON_1996.to_vec(),
    };
    let air = world
        .devices
        .vehicle_airs
        .insert(&world.scene, spec)
        .unwrap();
    (world, body, air)
}

#[test]
fn an_even_wind_gives_the_measured_coefficients_from_both_sides() {
    const SPEED: Real = 30.0;
    for row in DOCTON_1996 {
        for from_left in [1.0, -1.0] {
            // Resultant air speed SPEED at the yaw angle of the row.
            let (sin, cos) = row.yaw.sin_cos();
            let (mut world, body, air) = vehicle(20.0);
            let wind = Vec3::new(20.0 - SPEED * cos, -SPEED * sin * from_left, 0.0);
            world.devices.aero.set_wind(wind).unwrap();
            let before = world.scene.body_velocity(body).unwrap();
            world.step(0.01).unwrap();
            let after = world.scene.body_velocity(body).unwrap();
            let reading = world.devices.vehicle_airs.reading(air).unwrap();
            assert!(!reading.beyond || row.yaw == DOCTON_1996[7].yaw);
            let q = 0.5 * AIR_DENSITY * AREA * SPEED * SPEED;
            let (f, m) = (reading.force / q, reading.moment / (q * WHEELBASE));
            let expected = [
                (-f.x, row.drag),
                (-f.y * from_left, row.side),
                (f.z, row.lift[0] + row.lift[1]),
                (m.x * from_left, row.roll),
                (-m.y, 0.5 * (row.lift[0] - row.lift[1])),
                (-m.z * from_left, row.side * row.centre),
            ];
            for (i, (found, table)) in expected.into_iter().enumerate() {
                assert!(
                    (found - table).abs() < 1e-3,
                    "yaw {:.0} deg, load {i}: {found} for {table}",
                    row.yaw.to_degrees()
                );
            }
            let push = (after.linear - before.linear) * (MASS / 0.01);
            assert!(
                (push - reading.force).length() < 1.0,
                "{push} for {}",
                reading.force
            );
        }
    }
}

#[test]
fn a_gust_from_ahead_and_aside_turns_the_vehicle_before_it_pushes_all_of_it() {
    // A front 0.1 m deep that travels at 10 m/s against a vehicle at rest: it is at the front
    // axle at 1 s and at the rear one a wheelbase later.
    let arrival = 1.0 + 0.5 * WHEELBASE / 10.0;
    let gust = |wind: Vec3| Gust {
        shape: GustShape::Front,
        wind,
        velocity: wind.normalize() * 10.0,
        arrival,
        length: 0.1,
        height: 50.0,
    };
    let wind = Wind::new(WindSpec {
        turbulence: 0.0,
        roughness: 0.0,
        gusts: vec![gust(Vec3::new(-10.0, -5.0, 0.0).normalize() * 12.0)],
        ..WindSpec::new(Vec3::ZERO, Vec3::Z)
    })
    .unwrap();
    let (mut world, _, air) = vehicle(0.0);
    world.devices.aero.set_wind(wind).unwrap();
    let mut reached: [Option<Real>; 2] = [None; 2];
    let mut largest_turn: (Real, Real) = (0.0, 0.0);
    for step in 0..2000 {
        let time = Real::from(step) * 1e-3;
        world.step(1e-3).unwrap();
        let reading = world.devices.vehicle_airs.reading(air).unwrap();
        for (first, speed) in reached.iter_mut().zip(reading.airspeed) {
            if speed.length() > 6.0 {
                first.get_or_insert(time);
            }
        }
        if -reading.moment.z > largest_turn.1 {
            largest_turn = (time, -reading.moment.z);
        }
    }
    let [front, rear] = reached.map(Option::unwrap);
    let end = world.devices.vehicle_airs.reading(air).unwrap();
    // Distance between the axles along the way of the gust.
    let way = WHEELBASE * 10.0 / Vec3::new(10.0, 5.0, 0.0).length();
    println!(
        "front {front} s, rear {rear} s; turning moment {:.0} N m at {} s, {:.0} N m after",
        largest_turn.1, largest_turn.0, -end.moment.z
    );
    assert!((rear - front - way / 10.0).abs() < 0.003, "{front} {rear}");
    assert!(largest_turn.0 >= front && largest_turn.0 <= rear);
    assert!(largest_turn.1 > 2.0 * -end.moment.z);
}

#[test]
fn bad_tables_are_refused() {
    let (mut world, body, _) = vehicle(0.0);
    let good = VehicleAirSpec {
        body,
        frame: Transform::IDENTITY,
        area: AREA,
        wheelbase: WHEELBASE,
        height: 1.0,
        density: AIR_DENSITY,
        rows: DOCTON_1996.to_vec(),
    };
    let mut twice = good.clone();
    twice.rows[3].yaw = twice.rows[2].yaw;
    let empty = VehicleAirSpec {
        rows: Vec::new(),
        ..good.clone()
    };
    let flat = VehicleAirSpec { area: 0.0, ..good };
    for bad in [twice, empty, flat] {
        let devices = &mut world.devices.vehicle_airs;
        assert!(devices.insert(&world.scene, bad).is_err());
    }
}
