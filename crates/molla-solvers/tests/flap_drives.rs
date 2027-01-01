//! The motor, gear and crank that beat wings: free speed, stroke and where the energy goes.

use std::f64::consts::TAU;

use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, JointDesc};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::devices::{FlapDriveId, FlapDriveSpec};
use molla_solvers::rigid_world::RigidWorld;

const DT: Real = 1.0 / 240.0;
const MASS: Real = 0.01;
const REACH: Real = 0.3;
/// Inertia of a wing about its hinge (kg m^2).
const INERTIA: Real = MASS * REACH * REACH / 3.0;

fn spec() -> FlapDriveSpec {
    FlapDriveSpec {
        hinges: Vec::new(),
        amplitude: 0.6,
        offset: 0.1,
        stiffness: 20.0,
        damping: 0.01,
        voltage: 11.0,
        resistance: 0.12,
        max_current: 20.0,
        torque_constant: 0.005,
        idle_current: 0.6,
        rotor_inertia: 1.2e-6,
        gear: 60.0,
        gear_efficiency: 0.8,
    }
}

/// Two wings without air on a body held by the world.
fn wings(mut spec: FlapDriveSpec) -> (RigidWorld, [BodyHandle; 2], FlapDriveId) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    world.solver.substeps = 16;
    let bodies = [1.0, -1.0].map(|side| {
        let across = MASS * REACH * REACH / 12.0;
        let wing = world
            .scene
            .insert_body(BodyDesc {
                params: BodyParams::new(),
                additional_mass: Some(MassProperties {
                    mass: MASS,
                    local_com: Vec3::Z * 0.5 * REACH * side,
                    inertia: Mat3::from_diagonal(Vec3::new(across, across, 1e-6)),
                }),
                ..Default::default()
            })
            .unwrap();
        let hinge = JointDesc {
            parent: None,
            child: wing,
            kind: JointType::Revolute,
            frame_parent: Transform::IDENTITY,
            frame_child: Transform::IDENTITY,
            axis: Vec3::NEG_X * side,
        };
        spec.hinges.push(world.scene.insert_joint(hinge).unwrap());
        wing
    });
    let drive = world
        .devices
        .flap_drives
        .insert(&world.scene, spec)
        .unwrap();
    (world, bodies, drive)
}

/// Lift of a wing tip as an angle (rad).
fn angle(world: &RigidWorld, wing: BodyHandle, side: Real) -> Real {
    let tip = world.scene.body_pose(wing).unwrap().rotation * (Vec3::Z * side);
    tip.y.asin()
}

#[test]
fn a_motor_without_wings_runs_at_the_speed_its_voltage_allows() {
    let spec = spec();
    let mut world = RigidWorld::new().unwrap();
    let free = (spec.voltage * 0.5 - spec.resistance * spec.idle_current / spec.gear_efficiency)
        / (spec.torque_constant * spec.gear);
    let drive = world
        .devices
        .flap_drives
        .insert(&world.scene, spec)
        .unwrap();
    world.devices.flap_drives.set_throttle(drive, 0.5).unwrap();
    for _ in 0..480 {
        world.step(DT).unwrap();
    }
    let speed = world.devices.flap_drives.reading(drive).unwrap().speed;
    assert!((speed / free - 1.0).abs() < 0.01, "{speed} {free}");
}

#[test]
fn light_wings_follow_the_crank() {
    let (mut world, bodies, drive) = wings(spec());
    world.devices.flap_drives.set_throttle(drive, 0.3).unwrap();
    let mut ends = [Real::INFINITY, Real::NEG_INFINITY];
    for step in 0..960 {
        world.step(DT).unwrap();
        let [right, left] = [(0, 1.0), (1, -1.0)].map(|(k, s)| angle(&world, bodies[k], s));
        assert!(
            (right - left).abs() < 1e-9,
            "the wings differ: {right} {left}"
        );
        if step > 240 {
            ends = [ends[0].min(right), ends[1].max(right)];
        }
    }
    let speed = world.devices.flap_drives.reading(drive).unwrap().speed;
    assert!(speed > TAU, "{speed}");
    // The spring gives way by the ratio of beat to natural frequency.
    let more = 1.0 / (1.0 - speed * speed * INERTIA / spec().stiffness);
    assert!(
        (ends[0] - (0.1 - 0.6 * more)).abs() < 0.03,
        "{ends:?} {more}"
    );
    assert!(
        (ends[1] - (0.1 + 0.6 * more)).abs() < 0.03,
        "{ends:?} {more}"
    );
}

#[test]
fn wings_get_no_more_energy_than_the_battery_gives() {
    let spec = spec();
    let (mut world, bodies, drive) = wings(spec.clone());
    world.devices.flap_drives.set_throttle(drive, 0.8).unwrap();
    let rotor = spec.rotor_inertia * spec.gear * spec.gear;
    let mut given = 0.0;
    for _ in 0..720 {
        world.step(DT).unwrap();
        let reading = world.devices.flap_drives.reading(drive).unwrap();
        given += reading.electric_power * DT;
        let mut held = 0.5 * rotor * reading.speed * reading.speed;
        let asked = spec.offset + spec.amplitude * reading.angle.sin();
        for (wing, side) in bodies.into_iter().zip([1.0, -1.0]) {
            let spin = world.scene.body_velocity(wing).unwrap().angular.length();
            let off = asked - angle(&world, wing, side);
            held += 0.5 * INERTIA * spin * spin + 0.5 * spec.stiffness * off * off;
        }
        // The springs begin stretched by the middle of the stroke.
        let start = spec.stiffness * spec.offset * spec.offset;
        assert!(held <= given + start + 1e-3, "{held} {given}");
    }
}
