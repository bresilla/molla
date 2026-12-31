//! The 60 kW motor and its inverter against measurements of the real one.
//!
//! Measured: Burress et al., "Evaluation of the 2010 Toyota Prius Hybrid Synergy Drive System",
//! ORNL/TM-2010/253, figures 3.6, 3.7, 3.11 and 3.12, read from the drawing. Finite elements:
//! Zhu et al. 2020, doi 10.1049/iet-epa.2019.0837, table 2. The limits are guards: they were set
//! after the results were known.

use molla_electric::*;

const SUPPLY: f64 = 650.0;
/// Temperature of the windings during the efficiency tests, assumed, K.
const WINDINGS: f64 = 373.15;

/// Largest shaft torque at 650 V, N m, over the speed in rpm.
const REACH: [[f64; 2]; 8] = [
    [2991.0, 190.2],
    [3995.0, 144.4],
    [4997.0, 106.9],
    [5999.0, 80.1],
    [7987.0, 52.7],
    [9993.0, 40.1],
    [11997.0, 30.4],
    [13002.0, 25.3],
];

/// Speed in rpm, then pairs of torque in N m and motor efficiency in percent.
const EFFICIENCY: [(f64, &[[f64; 2]]); 7] = [
    (
        1000.0,
        &[
            [10.0, 87.8],
            [40.0, 91.2],
            [80.0, 88.9],
            [130.0, 83.3],
            [160.0, 80.2],
            [190.0, 72.3],
        ],
    ),
    (
        2000.0,
        &[
            [10.0, 88.3],
            [40.0, 93.4],
            [80.0, 93.1],
            [130.0, 90.3],
            [160.0, 87.3],
            [190.0, 82.8],
        ],
    ),
    (
        3000.0,
        &[
            [10.0, 88.3],
            [40.0, 94.4],
            [80.0, 94.9],
            [130.0, 93.1],
            [160.0, 91.3],
        ],
    ),
    (
        4000.0,
        &[[10.0, 89.4], [40.0, 95.2], [80.0, 95.6], [130.0, 93.7]],
    ),
    (6000.0, &[[10.0, 87.7], [40.0, 96.0], [60.0, 96.3]]),
    (8000.0, &[[10.0, 88.2], [40.0, 95.1]]),
    (12000.0, &[[10.0, 87.7]]),
];

/// Shaft torque and loss in the motor, W, for a torque of the field at a speed.
fn running(motor: &Motor, flux: [f64; 2], speed: f64) -> [f64; 2] {
    let i = motor.flux.current(flux);
    let copper = 1.5 * motor.resistance_at(WINDINGS) * (i[0] * i[0] + i[1] * i[1]);
    let [iron, drag] = motor.losses(flux, speed);
    [
        motor.torque(flux) - iron - drag,
        copper + (iron + drag) * speed,
    ]
}

/// Flux linkage that gives this torque on the shaft.
fn flux_for(motor: &Motor, aim: &Aim, torque: f64, speed: f64) -> [f64; 2] {
    let mut field = torque;
    let r = motor.resistance_at(WINDINGS);
    let mut flux = [0.0; 2];
    for _ in 0..8 {
        flux = aim.flux(motor, field, speed, Inverter::reach(SUPPLY), r);
        field += torque - running(motor, flux, speed)[0];
    }
    flux
}

#[test]
fn the_magnets_give_the_measured_voltage() {
    // 518.1 V between a phase and the middle at 13995 rpm.
    let motor = Motor::traction_60kw();
    let electrical = Motor::from_rpm(13995.4) * 4.0;
    let volts = motor.flux.magnets * electrical / 2.0_f64.sqrt();
    assert!((volts / 518.1 - 1.0).abs() < 1e-3, "{volts}");
}

#[test]
fn torque_at_standstill_follows_the_measured_one() {
    let motor = Motor::traction_60kw();
    for (current, measured, guard) in [
        (25.0, 23.1, 0.15),
        (50.0, 53.7, 0.15),
        (75.0, 80.8, 0.10),
        (100.0, 107.2, 0.10),
        (150.0, 153.5, 0.10),
        (200.0, 187.8, 0.10),
        (250.0, 213.6, 0.10),
    ] {
        let torque = (90..180)
            .map(|deg| {
                let (s, c) = f64::from(deg).to_radians().sin_cos();
                motor.torque(motor.flux.flux([current * c, current * s]))
            })
            .fold(0.0, f64::max);
        let off = torque / measured - 1.0;
        println!(
            "{current} A: {torque:.1} N m, measured {measured}, {:+.1} %",
            100.0 * off
        );
        assert!(off.abs() < guard);
    }
}

#[test]
fn torque_agrees_with_finite_elements_of_the_same_motor() {
    let motor = Motor::traction_60kw();
    for [d, q, want] in [
        [-149.8, 132.5, 219.3],
        [-64.9, 76.04, 113.9],
        [-149.8, 76.04, 162.8],
        [-18.62, 35.4, 39.3],
        [-75.25, 15.9, 30.0],
        [-98.6, 99.45, 159.9],
        [-36.24, 53.47, 70.0],
        [-53.25, 37.75, 59.9],
        [-75.25, 25.0, 46.8],
    ] {
        let torque = motor.torque(motor.flux.flux([d, q]));
        let off = torque / want - 1.0;
        println!(
            "{d} A, {q} A: {torque:.1} N m, finite elements {want}, {:+.1} %",
            100.0 * off
        );
        assert!(off.abs() < 0.17);
    }
}

#[test]
fn the_voltage_limits_the_torque_as_measured() {
    let motor = Motor::traction_60kw();
    let aim = Aim::new(&motor);
    let r = motor.resistance_at(WINDINGS);
    for [rpm, measured] in REACH {
        let speed = Motor::from_rpm(rpm);
        let flux = aim.flux(&motor, 1e3, speed, Inverter::reach(SUPPLY), r);
        let torque = running(&motor, flux, speed)[0];
        let off = torque / measured - 1.0;
        println!(
            "{rpm} rpm: {torque:.1} N m, measured {measured}, {:+.1} %",
            100.0 * off
        );
        assert!(off.abs() < if rpm < 6500.0 { 0.06 } else { 0.36 });
    }
}

#[test]
fn the_motor_loses_as_much_as_measured() {
    let motor = Motor::traction_60kw();
    let aim = Aim::new(&motor);
    let mut gaps = Vec::new();
    for (rpm, points) in EFFICIENCY {
        let speed = Motor::from_rpm(rpm);
        for [torque, measured] in points {
            let flux = flux_for(&motor, &aim, *torque, speed);
            let [shaft, loss] = running(&motor, flux, speed);
            assert!((shaft / torque - 1.0).abs() < 1e-3, "{shaft} {torque}");
            let efficiency = 100.0 * shaft * speed / (shaft * speed + loss);
            println!("{rpm} rpm, {torque} N m: {efficiency:.1} %, measured {measured}");
            gaps.push(efficiency - measured);
        }
    }
    let rms = (gaps.iter().map(|g| g * g).sum::<f64>() / gaps.len() as f64).sqrt();
    let worst = gaps.iter().fold(0.0, |m: f64, g| m.max(g.abs()));
    println!(
        "{} points: {rms:.2} points rms, worst {worst:.1}",
        gaps.len()
    );
    assert!(rms < 2.0 && worst < 6.0);
}

#[test]
fn the_inverter_loses_as_much_as_measured() {
    let (motor, inverter) = (Motor::traction_60kw(), Inverter::traction_60kw());
    let aim = Aim::new(&motor);
    let mut gaps = Vec::new();
    for (rpm, torque, measured) in [
        (1000.0, 40.0, 90.2),
        (1000.0, 100.0, 92.4),
        (1000.0, 160.0, 93.0),
        (2000.0, 40.0, 94.4),
        (2000.0, 100.0, 95.6),
        (2000.0, 160.0, 95.6),
        (3000.0, 40.0, 96.0),
        (3000.0, 100.0, 97.0),
        (3000.0, 160.0, 97.3),
    ] {
        let speed = Motor::from_rpm(rpm);
        let flux = flux_for(&motor, &aim, torque, speed);
        let i = motor.flux.current(flux);
        let input = torque * speed + running(&motor, flux, speed)[1];
        let lost: f64 = inverter.losses(SUPPLY, i[0].hypot(i[1])).iter().sum();
        let efficiency = 100.0 * input / (input + lost);
        println!("{rpm} rpm, {torque} N m: {efficiency:.1} %, measured {measured}");
        gaps.push((efficiency - measured).abs());
    }
    assert!(gaps.iter().all(|g| *g < 1.2), "{gaps:?}");
}
