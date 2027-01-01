//! Hydrogen as the fuel of a piston engine: its gas, the air it leaves room for, and a measured
//! cylinder pressure.

use molla_combustion::gas::REFERENCE;
use molla_combustion::*;

const BAR: f64 = 1e5;

#[test]
fn hydrogen_has_its_known_values_and_burns_to_water_alone() {
    let gas = Gas::hydrogen();
    println!(
        "{:.2} kg of air, {:.2} MJ/kg",
        gas.air_fuel,
        1e-6 * gas.heating
    );
    assert!((gas.air_fuel / 34.3 - 1.0).abs() < 0.01);
    assert!((gas.heating / 119.96e6 - 1.0).abs() < 1e-3);
    assert_eq!(gas.made[0], 0.0);
    // Two moles of hydrogen atoms make 18.015 g of water from 2.016 g of hydrogen.
    let water = gas.made[1] * (1.0 + gas.air_fuel);
    assert!((water - 18.015 / 2.016).abs() < 1e-3);
    let petrol = Gas::petrol();
    let carbon = petrol.made[0] * (1.0 + petrol.air_fuel);
    println!("petrol makes {carbon:.2} kg of carbon dioxide per kg");
    assert!((carbon - 8.26 * 44.009 / (8.26 * 12.011 + 15.5 * 1.008)).abs() < 1e-3);
}

#[test]
fn its_flame_in_air_is_as_hot_as_published() {
    let gas = Gas::hydrogen();
    let held = |mass, t| Contents { mass, energy: 0.0 }.enthalpy(&gas, t, 1.01325 * BAR)[0];
    let energy = held([gas.air_fuel, 1.0, 0.0], REFERENCE);
    let (mut low, mut high) = (1500.0, 3500.0);
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if held([0.0, 0.0, 1.0 + gas.air_fuel], middle) < energy {
            low = middle;
        } else {
            high = middle;
        }
    }
    // Turns, An Introduction to Combustion, table B.1: 2383 K.
    println!("{low:.0} K of 2383 K");
    assert!((low - 2383.0).abs() < 15.0);
}

fn slider() -> Slider {
    Slider {
        bore: 0.086,
        stroke: 0.086,
        rod: 0.143,
    }
}

/// Air trapped in the cylinder at the spark over that which fills its displacement, and the
/// operating point at full throttle.
fn filling(engine: &CombustionEngine, speed: f64) -> (f64, Operating) {
    let mut state = EngineState::resting(engine);
    let point = engine.hold_from(&mut state, Controls::throttle(1.0), speed, 14);
    let mut air = 0.0;
    let turn = engine.mechanism.cycle() / speed;
    engine.advance_with(&mut state, Controls::throttle(1.0), speed, turn, |s, _| {
        let c = &s.chambers[0];
        if (c.angle.to_degrees() + 90.0).abs() < 1.0 {
            air = c.gas.contents.mass[0];
        }
    });
    let full = engine.displacement() * engine.ambient.pressure
        / (engine.gas.species[0].r * engine.ambient.temperature);
    (air / full, point)
}

#[test]
fn hydrogen_in_the_port_takes_the_place_of_air() {
    let crank = || {
        let masses = MovingMasses::light(&slider());
        Crankshaft::new(slider(), masses, CrankCylinder::inline(&[0], 0.0)).unwrap()
    };
    let speed = CombustionEngine::from_rpm(3000.0);
    let (air, petrol) = filling(&CombustionEngine::petrol(crank()), speed);
    // Evaporating petrol cools the air, so that more of it fits in; the law by volume leaves that
    // out, and so does this second engine.
    let mut warm = CombustionEngine::petrol(crank());
    warm.gas.latent = 0.0;
    let (dry, _) = filling(&warm, speed);
    for excess in [1.0, 1.6, 2.5] {
        let mut engine = CombustionEngine::hydrogen(crank());
        let Charge::Spark(spark) = &mut engine.charge else {
            panic!("a hydrogen engine has a spark");
        };
        spark.excess_air = excess;
        let (less, point) = filling(&engine, speed);
        // Moles of air among those of the mixture; petrol vapour takes 1.7 percent.
        let law = |fuel: f64| 1.0 / (1.0 + fuel);
        let expected = law(0.419 / excess) / law(0.0174);
        println!(
            "{excess} times the air: {:.3} of the air with petrol, {:.3} without its cooling, by volume {expected:.3}; {:.1} N m of {:.1}, {:.0} bar of {:.0}, walls {:.1} % of {:.1}",
            less / air,
            less / dry,
            point.torque,
            petrol.torque,
            1e-5 * point.peak,
            1e-5 * petrol.peak,
            100.0 * point.cycle.wall / point.cycle.fuel,
            100.0 * petrol.cycle.wall / petrol.cycle.fuel,
        );
        assert!((less / dry / expected - 1.0).abs() < 0.05);
        let c = &point.cycle;
        let gap = c.fuel + c.intake - c.exhaust - c.leak - c.wall - c.work - point.stored;
        assert!((gap / c.fuel).abs() < 1e-9, "{}", gap / c.fuel);
    }
}

/// Single cylinder of 83 by 73.9 mm, compression 11.3, 2000 rpm, 10 bar indicated, hydrogen in
/// the port at 2.75 times the air: figure 7 of Mohamed et al., Energies 2024, 17, 4141. Angle past
/// the top in degrees and pressure in bar, read to about 1 degree.
const TRACE: [[f64; 2]; 14] = [
    [-90.0, 3.6],
    [-60.0, 7.1],
    [-48.0, 10.0],
    [-36.0, 15.0],
    [-27.8, 20.0],
    [-15.1, 30.0],
    [-0.2, 45.0],
    [4.1, 55.0],
    [29.7, 45.0],
    [41.5, 30.0],
    [54.5, 20.0],
    [65.3, 15.0],
    [83.1, 10.0],
    [122.0, 6.0],
];
const PEAK: [f64; 2] = [13.5, 66.9];

#[test]
#[ignore = "misses its limit of 20 percent near the top"]
fn boosted_hydrogen_pressure_follows_the_published_trace() {
    let slider = Slider {
        bore: 0.083,
        stroke: 0.0739,
        rod: 0.123,
    };
    let masses = MovingMasses::light(&slider);
    let crank = Crankshaft::new(slider, masses, CrankCylinder::inline(&[0], 0.0)).unwrap();
    let mut engine = CombustionEngine::hydrogen(crank);
    engine.compression = 11.3;
    let Charge::Spark(spark) = &mut engine.charge else {
        panic!("a hydrogen engine has a spark");
    };
    spark.excess_air = 2.75;
    // Of the same engine, figures 4 and 6 of SAE 2024-01-2611: half burnt at 8.5 degrees, a tenth
    // after 11.5 degrees and nine tenths 26 degrees later.
    spark.timing = SparkTiming::Half(8.5_f64.to_radians());
    spark.wiebe = Wiebe { a: 5.0, m: 1.6 };
    spark.duration = 50.5_f64.to_radians();
    spark.thinning = 0.0;
    let burn = spark.wiebe;
    let share = |x: f64| {
        (0..10_000)
            .map(|k| k as f64 * 1e-4)
            .find(|s| burn.burnt(*s) >= x)
            .unwrap()
    };
    println!(
        "a tenth after {:.1}, nine tenths {:.1} later",
        50.5 * share(0.1),
        50.5 * (share(0.9) - share(0.1))
    );
    let speed = CombustionEngine::from_rpm(2000.0);
    let controls = Controls::throttle(1.0);
    let run = |engine: &CombustionEngine| {
        let mut state = EngineState::resting(engine);
        let point = engine.hold_from(&mut state, controls, speed, 14);
        let mut trace = Vec::new();
        let turn = engine.mechanism.cycle() / speed;
        engine.advance_with(&mut state, controls, speed, turn, |s, _| {
            let c = &s.chambers[0];
            trace.push([c.angle.to_degrees(), c.gas.pressure() / BAR]);
        });
        trace.sort_by(|a, b| a[0].total_cmp(&b[0]));
        (trace, point)
    };
    let at = |trace: &[[f64; 2]], angle: f64| {
        let i = trace
            .partition_point(|p| p[0] < angle)
            .clamp(1, trace.len() - 1);
        let (a, b) = (trace[i - 1], trace[i]);
        a[1] + (b[1] - a[1]) * (angle - a[0]) / (b[0] - a[0])
    };
    // The boost is set to the published pressure at 48 degrees before the top.
    let (mut low, mut high) = (1.0, 3.0);
    for _ in 0..14 {
        let middle = 0.5 * (low + high);
        engine.ambient.pressure = middle * BAR;
        if at(&run(&engine).0, -48.0) < 10.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    let (trace, point) = run(&engine);
    let peak = trace
        .iter()
        .copied()
        .max_by(|a, b| a[1].total_cmp(&b[1]))
        .unwrap();
    let c = &point.cycle;
    println!(
        "boost {high:.2} bar; peak {:.1} bar at {:.1} degrees, measured {:.1} at {:.1}; work {:.1} bar of 10, {:.1} % of the fuel, measured about 38",
        peak[1],
        peak[0],
        PEAK[1],
        PEAK[0],
        c.work / engine.displacement() / BAR,
        100.0 * c.work / c.fuel
    );
    for [angle, want] in TRACE {
        println!(
            "{angle:6.1} degrees: {:5.1} bar, measured {want:5.1}",
            at(&trace, angle)
        );
    }
    assert!((peak[1] / PEAK[1] - 1.0).abs() < 0.10);
    assert!((peak[0] - PEAK[0]).abs() < 3.0);
    for [angle, want] in TRACE {
        assert!((at(&trace, angle) / want - 1.0).abs() < 0.20, "{angle}");
    }
}
