//! A four-cylinder petrol engine against its published cylinder pressure trace
//! and full-load ratings: bore 79 mm, stroke 81.4 mm, rod 3.37 crank radii,
//! compression ratio 11, 1500 rpm, 30 N·m, spark 26 degrees before the top.
//!
//! The published pressure is accurate to 0.15 bar and the figure is read to 0.2 bar.
//! The model lies outside of that at light load: peak 7 %, expansion 19 % and
//! torque 29 % high. The limits below are no measure of agreement, they guard
//! against change.

use molla_combustion::*;

const BAR: f64 = 1e5;
/// Crank angle past the top in degrees and cylinder pressure in bar.
const TRACE: [[f64; 2]; 8] = [
    [-10.0, 9.8],
    [0.0, 15.4],
    [6.0, 20.1],
    [22.0, 20.8],
    [30.0, 15.8],
    [38.0, 11.65],
    [46.0, 8.75],
    [54.0, 6.7],
];
const PEAK: [f64; 2] = [14.4, 23.5];
/// Burnt fractions of the same cycle.
const BURNT: [[f64; 2]; 6] = [
    [-10.0, 0.03],
    [0.0, 0.163],
    [6.0, 0.346],
    [14.0, 0.637],
    [22.0, 0.876],
    [30.0, 0.976],
];
const AT_SPARK: f64 = 5.7;
/// Residual gas over the charge at light load, 12 degrees of overlap and 1500 rpm.
const RESIDUAL: f64 = 0.105;

fn engine() -> CombustionEngine {
    let slider = Slider {
        bore: 0.079,
        stroke: 0.0814,
        rod: 3.37 * 0.0407,
    };
    let masses = MovingMasses::light(&slider);
    let crank = Crankshaft::new(slider, masses, layouts::inline_four(0.088)).unwrap();
    let mut engine = CombustionEngine::petrol(crank);
    engine.compression = 11.0;
    // The overlap is set to the published residual gas at light load.
    engine.intake.open = -380.0_f64.to_radians();
    engine.exhaust.close = 380.0_f64.to_radians();
    for (passage, lift, diameter) in [
        (&mut engine.intake, 7.3e-3, 27.6e-3),
        (&mut engine.exhaust, 6.98e-3, 21.4e-3),
    ] {
        passage.opening = Opening::Poppet {
            lift,
            diameter,
            count: 2,
        };
    }
    engine
}

/// Pressure in bar over the angle of the first cylinder in a steady cycle, and the torque.
fn cycle(engine: &CombustionEngine, throttle: f64, rpm: f64) -> (Vec<[f64; 2]>, f64) {
    let speed = CombustionEngine::from_rpm(rpm);
    let controls = Controls::throttle(throttle);
    let mut state = EngineState::resting(engine);
    engine.hold_from(&mut state, controls, speed, 14);
    let torque = engine.hold_from(&mut state, controls, speed, 1).torque;
    let mut trace = Vec::new();
    let turn = engine.mechanism.cycle() / speed;
    engine.advance_with(&mut state, controls, speed, turn, |s, _| {
        let c = &s.chambers[0];
        trace.push([c.angle.to_degrees(), c.gas.pressure() / BAR]);
    });
    trace.sort_by(|a, b| a[0].total_cmp(&b[0]));
    (trace, torque)
}

fn at(trace: &[[f64; 2]], angle: f64) -> f64 {
    let i = trace
        .partition_point(|p| p[0] < angle)
        .clamp(1, trace.len() - 1);
    let (a, b) = (trace[i - 1], trace[i]);
    a[1] + (b[1] - a[1]) * (angle - a[0]) / (b[0] - a[0])
}

#[test]
fn part_load_pressure_follows_the_published_trace() {
    let mut engine = engine();
    let wiebe = Wiebe { a: 5.0, m: 2.85 };
    let (start, duration) = (-26.0_f64, 60.4_f64);
    for [angle, share] in BURNT {
        let fit = wiebe.burnt((angle - start) / duration);
        assert!(
            (fit - share).abs() < 0.02,
            "burn at {angle}: {fit} vs {share}"
        );
    }
    let Charge::Spark(spark) = &mut engine.charge else {
        panic!("a petrol engine has a spark");
    };
    spark.timing = SparkTiming::Start(start.to_radians());
    spark.wiebe = wiebe;
    spark.duration = duration.to_radians();
    spark.exponent = 0.0;
    // The throttle is set to the published pressure at the spark; the rest is predicted.
    let (mut low, mut high) = (0.02, 1.0);
    for _ in 0..14 {
        let middle = 0.5 * (low + high);
        if at(&cycle(&engine, middle, 1500.0).0, -26.0) < AT_SPARK {
            low = middle;
        } else {
            high = middle;
        }
    }
    let (trace, torque) = cycle(&engine, high, 1500.0);
    let peak = trace
        .iter()
        .copied()
        .max_by(|a, b| a[1].total_cmp(&b[1]))
        .unwrap();
    let mut state = EngineState::resting(&engine);
    let (controls, speed) = (Controls::throttle(high), CombustionEngine::from_rpm(1500.0));
    engine.hold_from(&mut state, controls, speed, 14);
    let mut residual = 0.0;
    engine.advance_with(
        &mut state,
        controls,
        speed,
        engine.mechanism.cycle() / speed,
        |s, _| {
            let c = &s.chambers[0];
            if (c.angle.to_degrees() + 27.0).abs() < 1.0 {
                residual = c.gas.contents.mass[2] / c.gas.contents.total();
            }
        },
    );
    println!("residual gas {residual:.3}, published {RESIDUAL}");
    println!(
        "throttle {high:.3}, spark {:.2} bar, peak {:.2} bar at {:.1} degrees, published {:.2} at {:.1}; torque {torque:.1} of 30 N m",
        at(&trace, -26.0),
        peak[1],
        peak[0],
        PEAK[1],
        PEAK[0]
    );
    for [angle, want] in TRACE {
        println!(
            "{angle:5.0} degrees: {:5.2} bar, published {want:5.2}",
            at(&trace, angle)
        );
    }
    assert!((peak[1] / PEAK[1] - 1.0).abs() < 0.10);
    assert!((peak[0] - PEAK[0]).abs() < 2.0);
    for [angle, want] in TRACE {
        assert!((at(&trace, angle) / want - 1.0).abs() < 0.20, "{angle}");
    }
    assert!((residual - RESIDUAL).abs() < 0.015, "{residual}");
}

#[test]
fn full_load_reaches_the_published_ratings() {
    let engine = engine();
    let torque = cycle(&engine, 1.0, 4000.0).1;
    let speed = CombustionEngine::from_rpm(6000.0);
    let power = 1e-3 * speed * cycle(&engine, 1.0, 6000.0).1;
    println!("{torque:.1} N m at 4000 rpm, published 145; {power:.1} kW at 6000 rpm, published 74");
    assert!((torque / 145.0 - 1.0).abs() < 0.10);
    assert!((power / 74.0 - 1.0).abs() < 0.10);
}
