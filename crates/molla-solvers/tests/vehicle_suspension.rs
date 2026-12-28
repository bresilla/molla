//! Whole cars on real suspensions, made by `Vehicle::build`, against hand formulas.

use std::sync::Arc;

use molla_math::{Real, Transform, Vec3};
use molla_sim::runtime::{ColliderDesc, ColliderGeometry};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::suspension::{
    AntiRollBar, Arm, Coil, DoubleWishbone, RackSpec, Steer, TrailingArm, WheelBody,
};
use molla_solvers::vehicle::{
    Axle, AxleKind, AxleSteer, DriveSide, Ride, Tyre, Vehicle, VehicleInput, VehicleSpec,
};
use molla_vehicle::{
    BrushTire, Clutch, Coupling, DiffNode, Differential, Driveline, Engine, Gear, Gearbox,
    TorqueCurve,
};

const G: Real = 9.81;
const STEP: Real = 1.0 / 240.0;
const MASS: Real = 1200.0;
const RADIUS: Real = 0.3;
/// Height of the centre of mass above the wheel centres at rest (m).
const RISE: Real = 0.25;
const FRONT: Real = 1.2;
const REAR: Real = -1.4;
const TYRE_RATE: Real = 250_000.0;

const NO_COIL: Coil = Coil {
    rate: 0.0,
    free_length: 0.0,
    bump: 0.0,
    rebound: 0.0,
    lengths: [0.0, f64::INFINITY],
    stop_rate: 0.0,
    stop_damping: 0.0,
};
const WHEEL: WheelBody = WheelBody {
    centre: Vec3::new(0.0, 0.0, 0.8),
    radius: RADIUS,
    width: 0.2,
    mass: 18.0,
    camber: 0.0,
    toe: 0.0,
    friction: None,
};
const PIVOT: Vec3 = Vec3::new(0.45, 0.05, 0.46);

fn arm(pivot: [Real; 2], joint: [Real; 2], mass: Real) -> Arm {
    Arm {
        pivot: Vec3::new(0.0, pivot[1], pivot[0]),
        axis: Vec3::X,
        span: 0.34,
        joint: Vec3::new(0.0, joint[1], joint[0]),
        mass,
    }
}

fn axle(kind: AxleKind, x: Real, steer: AxleSteer, drive: DriveSide) -> Axle {
    let mut tyre = BrushTire::from_slip_stiffness(RADIUS, 3000.0, 0.08, 15.0, 10.0, 1.0);
    tyre.rolling_resistance = 0.0;
    Axle {
        kind,
        middle: Vec3::new(x, -RISE, 0.0),
        ride: Ride {
            frequency: 1.4,
            damping_ratio: 0.4,
            travel: [0.09, 0.09],
        },
        share: None,
        steer,
        bar: None,
        tyre: Tyre {
            model: Arc::new(tyre),
            stiffness: TYRE_RATE,
            damping: 2000.0,
        },
        drive,
        brake_torque: 2500.0,
        handbrake_torque: 0.0,
    }
}

/// Car with a steered front axle on wishbones and a driven rear axle on trailing arms.
fn car(drive: DriveSide) -> VehicleSpec {
    let front = DoubleWishbone {
        lower: arm([0.27, -0.12], [0.68, -0.12], 4.0),
        upper: arm([0.4, 0.14], [0.66, 0.16], 2.5),
        toe_link: [Vec3::new(-0.13, -0.1, 0.27), Vec3::new(-0.13, -0.1, 0.68)],
        spring_body: Vec3::new(0.0, 0.42, 0.4),
        spring_arm: Vec3::new(0.0, -0.1, 0.53),
        coil: NO_COIL,
        steer: Steer::Fixed,
        upright_mass: 6.0,
        wheel: WHEEL,
    };
    let rear = TrailingArm {
        arm: Arm {
            pivot: PIVOT,
            axis: Vec3::Z,
            span: 0.3,
            joint: Vec3::new(0.0, 0.0, 0.66),
            mass: 9.0,
        },
        spring_body: Vec3::new(0.12, 0.42, 0.52),
        spring_arm: Vec3::new(0.12, 0.0, 0.52),
        coil: NO_COIL,
        wheel: WHEEL,
    };
    let rack = AxleSteer::Rack {
        size: RackSpec {
            centre: Vec3::new(-0.13, -0.1, 0.0),
            length: 0.54,
            mass: 3.0,
            stiffness: 2e6,
            damping: 2e4,
            max_force: 2e4,
        },
        reach: 0.06,
    };
    VehicleSpec {
        chassis_mass: MASS,
        chassis_half: Vec3::new(1.9, 0.3, 0.7),
        axles: vec![
            axle(AxleKind::DoubleWishbone(front), FRONT, rack, drive),
            axle(AxleKind::TrailingArm(rear), REAR, AxleSteer::None, drive),
        ],
        max_steer: 0.4,
    }
}

fn world(spec: &VehicleSpec) -> (RigidWorld, Vehicle) {
    let mut world = RigidWorld::new().unwrap();
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(2000.0, 0.5, 2000.0),
    });
    ground.pose = Transform::from_translation(Vec3::new(0.0, -0.5, 0.0));
    ground.friction = 1.0;
    let ground = world.scene.insert_collider(ground).unwrap();
    world
        .wheels
        .register_ground(&world.scene, ground, None)
        .unwrap();
    let sink = 0.25 * (MASS + 100.0) * G / TYRE_RATE;
    let pose = Transform::from_translation(Vec3::Y * (RADIUS + RISE - sink));
    let car = Vehicle::build(&mut world, spec, pose).unwrap();
    (world, car)
}

fn driveline() -> Driveline {
    Driveline {
        engine: Engine {
            curve: TorqueCurve::new(vec![[0.0, 60.0], [900.0, 60.0]]).unwrap(),
            inertia: 0.2,
            idle: 90.0,
            redline: 900.0,
            drag: 0.0,
        }
        .into(),
        coupling: Coupling::Clutch(Clutch {
            stiffness: 60.0,
            capacity: 600.0,
            engage: [100.0, 180.0],
        }),
        gearbox: Gearbox {
            forward: vec![2.5],
            reverse: 2.5,
            final_drive: 4.0,
            efficiency: 1.0,
            shift_up: 880.0,
            shift_down: 100.0,
            shift_time: 0.4,
        },
        diff: DiffNode::axle(Differential::Open, 2, 3),
        pto: None,
    }
}

fn drive(world: &mut RigidWorld, car: &mut Vehicle, input: VehicleInput, seconds: Real) {
    for _ in 0..(seconds / STEP).round() as usize {
        car.step(world, input, STEP).unwrap();
    }
}

/// Mean travel of both wheels of an axle.
fn travel(world: &RigidWorld, car: &Vehicle, axle: usize) -> Real {
    let corners = &car.axles()[axle].corners;
    let travel = |i: usize| corners[i].reading(world).unwrap().travel;
    0.5 * (travel(0) + travel(1))
}

fn speed(world: &RigidWorld, car: &Vehicle) -> Vec3 {
    let chassis = car.chassis().unwrap();
    world.scene.body_velocity(chassis).unwrap().linear
}

#[test]
fn a_car_stands_level_at_its_rest_height() {
    let (mut world, mut car) = world(&car(DriveSide::HalfShafts));
    drive(&mut world, &mut car, VehicleInput::default(), 3.0);
    for axle in car.axles() {
        for corner in &axle.corners {
            let r = corner.reading(&world).unwrap();
            // The arms' own weight presses the springs by a little over 1 mm.
            assert!(r.travel.abs() < 3e-3, "travel {}", r.travel);
            assert!(r.gap < 1e-6, "gap {}", r.gap);
        }
    }
    let pose = world.scene.body_pose(car.chassis().unwrap()).unwrap();
    assert!((pose.rotation * Vec3::X).y.abs() < 2e-3);
    assert!(speed(&world, &car).length() < 1e-3);
}

/// Slow turns follow the bicycle model with the angle asked from the rack.
#[test]
fn a_rack_turns_the_car_on_the_bicycle_circle() {
    let (mut world, car) = world(&car(DriveSide::HalfShafts));
    let mut car = car
        .with_driveline(driveline(), Gear::Forward(1), false)
        .unwrap();
    let steer = 0.25;
    let input = |throttle| VehicleInput {
        throttle,
        steer,
        ..Default::default()
    };
    drive(&mut world, &mut car, input(0.5), 1.5);
    drive(&mut world, &mut car, input(0.0), 1.5);
    let chassis = car.chassis().unwrap();
    let twist = world.scene.body_velocity(chassis).unwrap();
    let heading = world.scene.body_pose(chassis).unwrap().rotation * Vec3::X;
    let curvature = twist.angular.y / twist.linear.dot(heading);
    let expected = steer.tan() / (FRONT - REAR);
    let lateral = twist.linear.dot(heading) * twist.angular.y;
    println!("curvature {curvature} vs {expected}, lateral {lateral} m/s2");
    assert!(lateral.abs() < 1.5, "slow turn");
    assert!((curvature / expected - 1.0).abs() < 0.03);
}

/// Rear squat of a launch: the load moved to the rear axle, less what the arm
/// carries. Half shafts push the arm at the wheel centre, hub motors at the ground.
#[test]
fn half_shafts_and_hub_motors_squat_by_the_side_view_formula() {
    let mut seen = Vec::new();
    for side in [DriveSide::HalfShafts, DriveSide::Hub] {
        let spec = car(side);
        let (mut world, car) = world(&spec);
        let mut car = car
            .with_driveline(driveline(), Gear::Forward(1), false)
            .unwrap();
        drive(&mut world, &mut car, VehicleInput::default(), 2.0);
        let rest = travel(&world, &car, 1);
        let full = VehicleInput {
            throttle: 1.0,
            ..Default::default()
        };
        drive(&mut world, &mut car, full, 3.0);
        let before = speed(&world, &car).x;
        drive(&mut world, &mut car, full, 0.5);
        let gain = (speed(&world, &car).x - before) / 0.5;
        let squat = travel(&world, &car, 1) - rest;
        // Unsprung masses with the height of their centres of mass over the ground.
        let height = RADIUS + RISE - 0.012;
        let wheels = 4.0 * WHEEL.mass;
        let arms = 2.0 * 9.0 + 2.0 * 12.5 + 3.0;
        let moved = (MASS * height + (wheels + arms) * RADIUS) * gain / (FRONT - REAR);
        let spinning = 0.5 * WHEEL.mass * 2.0;
        let push = (MASS + wheels + arms + spinning) * gain;
        // The pivot stands higher over the wheel centre by what the wheel dropped.
        let above = PIVOT.y - squat;
        let point = match side {
            DriveSide::HalfShafts => above,
            DriveSide::Hub => above + RADIUS,
        };
        let held = (push * point - 2.0 * WHEEL.mass * gain * above) / PIVOT.x;
        let rate = 2.0 * spec.axles[1].ride.rates(spec.wheel_load(1).unwrap()).rate;
        let expected = (moved - held) / rate;
        println!("{side:?}: gain {gain}, squat {squat} vs {expected}");
        assert!(gain > 0.8, "launch");
        assert!((squat - expected).abs() < 1e-3);
        seen.push(squat);
    }
    assert!(seen[0] - seen[1] > 0.015, "both drives differ");
}

/// A bar moves load between the axles but leaves the ride alone, and lowers the lean.
#[test]
fn an_anti_roll_bar_lowers_the_lean_in_a_bend() {
    let lean = |bar: Option<AntiRollBar>| {
        let mut spec = car(DriveSide::HalfShafts);
        spec.axles[0].bar = bar;
        let (mut world, car) = world(&spec);
        let mut car = car
            .with_driveline(driveline(), Gear::Forward(1), false)
            .unwrap();
        let straight = VehicleInput {
            throttle: 1.0,
            ..Default::default()
        };
        drive(&mut world, &mut car, straight, 4.0);
        let bend = VehicleInput {
            steer: 0.1,
            ..Default::default()
        };
        drive(&mut world, &mut car, bend, 2.0);
        let chassis = car.chassis().unwrap();
        let pose = world.scene.body_pose(chassis).unwrap();
        let twist = world.scene.body_velocity(chassis).unwrap();
        let lateral = twist.linear.dot(pose.rotation * Vec3::X) * twist.angular.y;
        (pose.rotation * Vec3::Z).y.asin() / lateral
    };
    let bar = AntiRollBar {
        bend: Vec3::new(0.3, -0.02, 0.36),
        lever: Vec3::new(0.05, -0.02, 0.5),
        foot: Vec3::new(0.05, -0.11, 0.5),
        stiffness: 3000.0,
        damping: 10.0,
        mass: 4.0,
    };
    let (free, held) = (lean(None), lean(Some(bar)));
    println!("lean per lateral acceleration: {free} without, {held} with a bar");
    assert!(free.abs() > 1e-3);
    assert!(held / free < 0.9 && held / free > 0.3);
}
