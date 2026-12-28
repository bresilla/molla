//! A drone in wind against the flights of a 0.51 kg quadrotor in a wind tunnel: Sun, Quadrotor
//! Fault Tolerant Flight Control and Aerodynamic Model Identification, TU Delft 2020, table 3.1
//! and figure 3.9.

use molla_math::{Real, Vec3};
use molla_solvers::airflow::{Quadrotor, QuadrotorConfig};
use molla_solvers::devices::{CopterCommand, CopterLimits};

const DT: Real = 1.0 / 480.0;

/// Sun's drone with its constants of hover and the drag areas of his frame along each axis.
fn drone() -> Quadrotor {
    let config = QuadrotorConfig {
        mass: 0.51,
        arm: 0.1,
        rotor_radius: 0.075,
        thrust_coefficient: 1.8996e-6,
        torque_coefficient: 2.073e-8,
        maximum_speed: 1300.0,
        motor_acceleration: 20_000.0,
        drag_area: Vec3::new(0.0024, 0.0044, 0.0815),
        flight_limits: CopterLimits {
            max_tilt: 0.8,
            attitude_frequency: 30.0,
            ..CopterLimits::default()
        },
    };
    Quadrotor::new(Vec3::Y * 10.0, config).unwrap()
}

/// Nose down angle (deg) and mean rotor speed (rad/s) of the drone holding its place in `wind`.
fn hover(wind: Real) -> (Real, Real) {
    let mut drone = drone();
    let target = Vec3::Y * 10.0;
    for _ in 0..(12.0 / DT) as usize {
        drone.hold(target, 5.0).unwrap();
        drone.step(DT, Vec3::NEG_X * wind).unwrap();
    }
    assert!(
        drone.velocity().unwrap().length() < 0.02,
        "still moving in {wind} m/s"
    );
    let pitch = {
        let devices = &drone.world.devices;
        devices.copters.reading(drone.controller).unwrap().pitch
    };
    let speeds = drone.propellers.map(|p| {
        drone
            .world
            .devices
            .propellers
            .reading(p)
            .unwrap()
            .omega
            .abs()
    });
    (pitch.to_degrees(), speeds.iter().sum::<Real>() / 4.0)
}

#[test]
fn a_drone_leans_into_the_wind_as_measured() {
    // Air speed, lean and its scatter, mean speed of the front and back rotors; read from the
    // picture of figure 3.9.
    let measured = [
        (4.0, 8.3, 1.1, 800.0),
        (6.0, 11.0, 1.2, 790.0),
        (8.0, 14.2, 1.7, 777.0),
        (10.0, 17.1, 1.6, 775.0),
        (12.0, 20.8, 1.5, 845.0),
        (14.0, 25.0, 1.4, 943.0),
    ];
    let mut wrong = Vec::new();
    for (wind, lean, scatter, speed) in measured {
        let (angle, omega) = hover(wind);
        println!(
            "{wind} m/s: leans {angle:.1} deg, measured {lean} +- {scatter}; \
             rotors {omega:.0} rad/s, measured {speed:.0}"
        );
        if (angle - lean).abs() > 2.0 * scatter || (omega / speed - 1.0).abs() > 0.1 {
            wrong.push(wind);
        }
    }
    assert!(wrong.is_empty(), "off at {wrong:?} m/s");
}

#[test]
fn a_drone_without_control_is_carried_off_by_the_wind() {
    let mut drone = drone();
    let level = CopterCommand::Attitude {
        roll: 0.0,
        pitch: 0.0,
        yaw_rate: 0.0,
        climb: 0.0,
    };
    let copter = drone.controller;
    for _ in 0..(1.0 / DT) as usize {
        drone.world.devices.copters.command(copter, level).unwrap();
        drone.step(DT, Vec3::X * 5.0).unwrap();
    }
    let speed = drone.velocity().unwrap();
    println!("level for 1 s in 5 m/s: {speed}");
    assert!(speed.x > 0.5 && speed.x < 5.0, "{speed}");
}

/// Largest lean (deg) of the 8 kg drone in a gust that takes the wind at it from 7 to 14 m/s in
/// 2.3 s; with `place` it returns to its place, without it only stops itself.
fn lean_in_a_gust(place: bool) -> Real {
    let start = Vec3::Y * 2.5;
    let config = QuadrotorConfig {
        flight_limits: CopterLimits {
            max_speed: 6.0,
            attitude_frequency: 9.0,
            ..CopterLimits::default()
        },
        ..QuadrotorConfig::default()
    };
    let mut drone = Quadrotor::new(start, config).unwrap();
    let mut most: Real = 0.0;
    for step in 0..(12.0 / DT) as usize {
        let part = ((step as Real * DT - 6.0) / 2.33).clamp(0.0, 1.0);
        let gust = 0.5 - 0.5 * (std::f64::consts::TAU * part).cos();
        if place {
            drone.hold(start, 3.0).unwrap();
        } else {
            drone.command_velocity(Vec3::ZERO, 0.0).unwrap();
        }
        drone.step(DT, Vec3::X * (6.9 + 7.5 * gust)).unwrap();
        let up = drone.pose().unwrap().rotation * Vec3::Z;
        most = most.max(up.y.clamp(-1.0, 1.0).acos().to_degrees());
    }
    most
}

#[test]
fn holding_the_place_costs_a_drone_extra_lean_in_a_short_gust() {
    // Balance of forces at rest in 14.4 m/s.
    const AT_REST: Real = 12.5;
    let (place, free) = (lean_in_a_gust(true), lean_in_a_gust(false));
    println!(
        "largest lean: {place:.1} deg back to its place, {free:.1} without, {AT_REST} at rest"
    );
    assert!(place > free);
    assert!((free - AT_REST).abs() < 1.5, "{free}");
}

/// Lowest height (m) and those after 8 s and 16 s of the small drone in 5 m/s wind under
/// `command`, from 10 m in still air.
fn heights_in_wind(command: CopterCommand) -> [Real; 3] {
    let mut drone = drone();
    let mut heights = [Real::INFINITY, 0.0, 0.0];
    for half in 1..3 {
        for _ in 0..(8.0 / DT) as usize {
            let copter = drone.controller;
            drone
                .world
                .devices
                .copters
                .command(copter, command)
                .unwrap();
            drone.step(DT, Vec3::X * 5.0).unwrap();
            heights[half] = drone.pose().unwrap().position.y;
            heights[0] = heights[0].min(heights[half]);
        }
    }
    heights
}

#[test]
fn only_the_mode_that_holds_the_height_keeps_it_in_wind() {
    // Hand calculation: the wind over the drone fades as exp(-t / 3.2 s) and the lift with it;
    // the estimate of that, 0.5 s late, leaves the drone this much (m) too high after 8 s.
    const LAG: Real = 0.023;
    let [roll, pitch, yaw_rate] = [0.0; 3];
    let [_, level, _] = heights_in_wind(CopterCommand::Attitude {
        roll,
        pitch,
        yaw_rate,
        climb: 0.0,
    });
    let [lowest, early, late] = heights_in_wind(CopterCommand::AttitudeHeight {
        roll,
        pitch,
        yaw_rate,
        height: 10.0,
    });
    println!(
        "height from 10 m: level {level:.2} m after 8 s; with height {early:.4} m after 8 s, \
         {late:.4} m after 16 s, lowest {lowest:.3} m"
    );
    assert!(level < 9.0, "{level}");
    assert!(lowest > 9.7, "{lowest}");
    assert!((early - 10.0 - LAG).abs() < 0.005, "{early}");
    assert!((late - 10.0).abs() < 0.02, "{late}");
}
