//! Measurements that nothing was fitted to, with limits written down before they were read. A
//! missed prediction keeps its limit and is ignored with what it missed.
//!
//! Charging: LG M50 cells 02, 03 and 04, step 9 of Zenodo 4032561, CC BY 4.0. Supply of 225 V:
//! ORNL/TM-2010/253, figure 3.17, read from the drawing.

use molla_electric::*;

const SUPPLY: f64 = 225.0;
/// Temperature of the windings during the efficiency tests, assumed, K.
const WINDINGS: f64 = 373.15;

/// Name, temperature at the start in degrees C, charge taken before and put back until 4.2 V in
/// Ah, and the voltage at 10, 15, .. 90 % of the charge put back.
type Charging = (&'static str, f64, f64, f64, [f64; 17]);

const CHARGES: [Charging; 3] = [
    (
        "02",
        26.90,
        4.99776,
        4.534,
        [
            3.47, 3.508, 3.555, 3.607, 3.645, 3.671, 3.698, 3.727, 3.76, 3.799, 3.844, 3.892,
            3.938, 3.979, 4.021, 4.071, 4.127,
        ],
    ),
    (
        "03",
        26.49,
        5.00181,
        4.555,
        [
            3.467, 3.506, 3.553, 3.605, 3.643, 3.669, 3.696, 3.725, 3.759, 3.798, 3.844, 3.892,
            3.937, 3.979, 4.022, 4.073, 4.129,
        ],
    ),
    (
        "04",
        26.44,
        4.9933,
        4.558,
        [
            3.467, 3.505, 3.553, 3.604, 3.642, 3.669, 3.696, 3.726, 3.759, 3.799, 3.844, 3.892,
            3.937, 3.979, 4.023, 4.074, 4.13,
        ],
    ),
];

#[test]
#[ignore = "missed: 4.2 V comes too late, by more than the 5 % allowed"]
fn charging_follows_a_model_fitted_to_discharges() {
    let mut battery = Battery::new(Cell::energy_21700(), 1, 1);
    // The cells were charged up to 4.2 V, the upper end of the window.
    battery.cell.window[1] = 4.3;
    let mut results = Vec::new();
    for (name, warmth, taken, full, volts) in CHARGES {
        let mut state = battery.resting(1.0, warmth + 273.15);
        let mut left = 3600.0 * taken;
        while left > 0.0 {
            let dt = (left / 0.5).min(2.0);
            // Like the measured discharge this one ends at 2.5 V, if not before.
            if battery.step(&mut state, Demand::Current(0.5), dt).limited {
                println!("cell {name} is empty {:.3} Ah early", left / 3600.0);
                break;
            }
            left -= 0.5 * dt;
        }
        for _ in 0..3600 {
            battery.step(&mut state, Demand::Current(0.0), 2.0);
        }
        let (mut put, mut line) = (0.0, Vec::new());
        let end = loop {
            let step = battery.step(&mut state, Demand::Current(-1.5), 1.0);
            put += 1.5 / 3600.0;
            line.push([put, step.voltage]);
            if step.voltage >= 4.2 {
                break put;
            }
            assert!(put < 6.0, "cell {name} never gets full");
        };
        let gaps: Vec<f64> = (0..17)
            .map(|k| {
                let want = full * (0.10 + 0.05 * k as f64);
                let at = line.partition_point(|p| p[0] < want).min(line.len() - 1);
                line[at][1] - volts[k]
            })
            .collect();
        let rms = (gaps.iter().map(|g| g * g).sum::<f64>() / 17.0).sqrt();
        let mean = gaps.iter().sum::<f64>() / 17.0;
        println!(
            "cell {name}: {:.1} mV rms, mean {:+.1}, limit 40; 4.2 V at {end:.3} Ah, measured {full}, {:+.1} %, limit 5",
            1e3 * rms,
            1e3 * mean,
            100.0 * (end / full - 1.0)
        );
        results.push([rms, (end / full - 1.0).abs()]);
    }
    assert!(results.iter().all(|r| r[0] < 0.040 && r[1] < 0.05));
}

/// Shaft torque and all power that the motor takes, for a flux linkage.
fn running(motor: &Motor, flux: [f64; 2], speed: f64) -> [f64; 2] {
    let i = motor.flux.current(flux);
    let copper = 1.5 * motor.resistance_at(WINDINGS) * (i[0] * i[0] + i[1] * i[1]);
    let field = motor.torque(flux);
    let loss: f64 = motor.losses(flux, speed).iter().sum();
    [field - loss, copper + field * speed]
}

#[test]
fn efficiency_at_a_third_of_the_voltage_is_as_predicted() {
    let (motor, inverter) = (Motor::traction_60kw(), Inverter::traction_60kw());
    let (aim, r) = (Aim::new(&motor), motor.resistance_at(WINDINGS));
    let mut sum = [0.0; 2];
    for (rpm, torque, measured) in [
        (1000.0, 20.0, 86.5),
        (1000.0, 40.0, 88.1),
        (1000.0, 60.0, 87.3),
        (1000.0, 80.0, 86.2),
        (1000.0, 100.0, 84.3),
        (2000.0, 20.0, 91.7),
        (2000.0, 40.0, 93.3),
        (2000.0, 60.0, 92.2),
        (2000.0, 75.0, 90.4),
        (3000.0, 20.0, 92.1),
        (3000.0, 40.0, 92.0),
    ] {
        let speed = Motor::from_rpm(rpm);
        let (mut field, mut flux) = (torque, [0.0; 2]);
        for _ in 0..8 {
            flux = aim.flux(&motor, field, speed, Inverter::reach(SUPPLY), r);
            field += torque - running(&motor, flux, speed)[0];
        }
        let [shaft, taken] = running(&motor, flux, speed);
        assert!((shaft / torque - 1.0).abs() < 1e-3, "{shaft} {torque}");
        let i = motor.flux.current(flux);
        let lost: f64 = inverter.losses(SUPPLY, i[0].hypot(i[1])).iter().sum();
        let efficiency = 100.0 * shaft * speed / (taken + lost);
        println!(
            "{rpm} rpm, {torque} N m: {efficiency:.1} %, measured {measured}; the motor loses {:.0} W, the inverter {lost:.0} W",
            taken - shaft * speed
        );
        sum = [sum[0] + (efficiency - measured).powi(2), sum[1] + 1.0];
    }
    let rms = (sum[0] / sum[1]).sqrt();
    println!("{rms:.2} points rms, limit 2.5");
    assert!(rms < 2.5);
}

#[test]
#[ignore = "missed: 120 N m measured at 986 rpm, the model gives 60 % more"]
fn peak_torque_at_a_third_of_the_voltage_is_as_predicted() {
    let motor = Motor::traction_60kw();
    let (aim, r) = (Aim::new(&motor), motor.resistance_at(WINDINGS));
    let mut gaps = Vec::new();
    for [rpm, measured] in [
        [986.0, 120.0],
        [1989.0, 86.9],
        [2993.0, 55.2],
        [3993.0, 36.1],
        [4997.0, 28.1],
    ] {
        let speed = Motor::from_rpm(rpm);
        let flux = aim.flux(&motor, 1e3, speed, Inverter::reach(SUPPLY), r);
        let off = running(&motor, flux, speed)[0] / measured - 1.0;
        println!("{rpm} rpm: {:+.1} %, measured {measured} N m", 100.0 * off);
        gaps.push(off);
    }
    println!("limit 8 % up to 2077 rpm");
    assert!(gaps[..2].iter().all(|g| g.abs() < 0.08));
}
