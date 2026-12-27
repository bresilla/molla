//! Full-load torque and fuel use of whole engines against published ranges.

use molla_combustion::*;

fn petrol() -> CombustionEngine {
    let slider = Slider {
        bore: 0.086,
        stroke: 0.086,
        rod: 0.143,
    };
    let cylinders = CrankCylinder::inline(&[0, 2, 3, 1], 0.096);
    let crank = Crankshaft::new(slider, MovingMasses::light(&slider), cylinders).unwrap();
    CombustionEngine::petrol(crank)
}

fn diesel() -> CombustionEngine {
    let slider = Slider {
        bore: 0.105,
        stroke: 0.125,
        rod: 0.205,
    };
    let cylinders = CrankCylinder::inline(&[0, 2, 3, 1], 0.125);
    let crank = Crankshaft::new(slider, MovingMasses::heavy(&slider), cylinders).unwrap();
    CombustionEngine::diesel(crank)
}

fn rotary() -> CombustionEngine {
    CombustionEngine::rotary(Rotary {
        eccentricity: 0.01542,
        radius: 0.10704,
        width: 0.07711,
        rotors: 1,
        mass: 4.5,
        inertia: 0.019,
    })
}

/// Brake mean effective pressure in bar and fuel use in g/kWh at full load.
fn full_load(name: &str, engine: &CombustionEngine, rpms: &[f64]) -> Vec<[f64; 2]> {
    engine.validate().unwrap();
    let run = |rpm: &f64| {
        let o = engine.hold(
            Controls::throttle(1.0),
            CombustionEngine::from_rpm(*rpm),
            12,
        );
        let pressure = engine.mean_pressure(o.torque) * 1e-5;
        let shares = [o.cycle.wall, o.cycle.exhaust - o.cycle.intake, o.cycle.work];
        println!(
            "{name} {rpm} rpm: {:.0} N m, {pressure:.2} bar, {:.0} g/kWh, peak {:.0} bar, walls, exhaust, work {:.3?} of the fuel",
            o.torque,
            o.consumption(),
            o.peak * 1e-5,
            shares.map(|e| e / o.cycle.fuel),
        );
        [pressure, o.consumption()]
    };
    rpms.iter().map(run).collect()
}

fn best(points: &[[f64; 2]]) -> [f64; 2] {
    let pressure = points.iter().map(|p| p[0]).fold(0.0, f64::max);
    [
        pressure,
        points.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
    ]
}

#[test]
fn petrol_engine_lies_in_the_published_range() {
    let points = full_load("petrol", &petrol(), &[1500.0, 2500.0, 4000.0, 6000.0]);
    let [pressure, fuel] = best(&points);
    assert!((8.5..13.0).contains(&pressure), "{pressure}");
    assert!((243.0..304.0).contains(&fuel), "{fuel}");
    assert!(points[3][0] < 0.92 * pressure && points[3][1] > 1.05 * fuel);
}

#[test]
fn diesel_engine_lies_in_the_published_range() {
    let points = full_load("diesel", &diesel(), &[1000.0, 1600.0, 2200.0]);
    for [pressure, fuel] in points {
        assert!((7.0..9.0).contains(&pressure), "{pressure}");
        assert!((200.0..250.0).contains(&fuel), "{fuel}");
    }
}

#[test]
fn rotary_engine_lies_near_the_published_fuel_use() {
    let points = full_load("rotary", &rotary(), &[3000.0, 4500.0, 6500.0]);
    let [pressure, fuel] = best(&points);
    assert!((7.0..10.5).contains(&pressure), "{pressure}");
    assert!((240.0..300.0).contains(&fuel), "{fuel}");
    assert!(points[0][1] > points[2][1]);
}

#[test]
fn closing_the_throttle_costs_torque_and_efficiency() {
    let engine = petrol();
    let speed = CombustionEngine::from_rpm(2500.0);
    let [open, half] = [1.0, 0.15].map(|t| engine.hold(Controls::throttle(t), speed, 14));
    println!(
        "full {:.0} N m, {:.0} g/kWh; part {:.0} N m, {:.0} g/kWh",
        open.torque,
        open.consumption(),
        half.torque,
        half.consumption()
    );
    assert!(half.torque < 0.8 * open.torque && half.torque > 0.0);
    assert!(half.consumption() > 1.05 * open.consumption());
    let motored = engine.hold(Controls::MOTORED, speed, 6);
    assert!(motored.torque < 0.0 && motored.cycle.work < 0.0);
}

#[test]
fn dissociation_lowers_the_peak_temperature_of_a_full_load_cycle() {
    let run = |frozen: bool| {
        let mut engine = petrol();
        if frozen {
            engine.gas.dissociation = None;
        }
        let speed = CombustionEngine::from_rpm(2500.0);
        let mut state = EngineState::resting(&engine);
        engine.hold_from(&mut state, Controls::throttle(1.0), speed, 10);
        let mut hot = 0.0_f64;
        let cycle = engine.mechanism.cycle() / speed;
        engine.advance_with(&mut state, Controls::throttle(1.0), speed, cycle, |s, _| {
            hot = hot.max(s.chambers[0].gas.temperature());
        });
        hot
    };
    let [real, frozen] = [run(false), run(true)];
    println!("peak {real:.0} K, frozen composition {frozen:.0} K");
    assert!((40.0..200.0).contains(&(frozen - real)));
}

#[test]
fn engines_idle_near_their_idle_speed_and_run_down_without_fuel() {
    for (name, engine) in [
        ("petrol", petrol()),
        ("diesel", diesel()),
        ("rotary", rotary()),
    ] {
        let mut state = EngineState::resting(&engine);
        let mut speed = 1.5 * engine.idle;
        let dt = 1e-3;
        let (mut mean, mut range) = (0.0, [f64::INFINITY, 0.0_f64]);
        for k in 0..10_000 {
            let step = engine.advance(&mut state, Controls::throttle(0.0), speed, dt);
            speed = (speed + dt * step.torque / step.inertia).max(0.0);
            if k >= 8000 {
                mean += speed / 2000.0;
                range = [range[0].min(speed), range[1].max(speed)];
            }
        }
        println!(
            "{name} idles at {mean:.0} of {:.0} rad/s, between {range:.0?}",
            engine.idle
        );
        assert!(
            (0.8..1.25).contains(&(mean / engine.idle)),
            "{name}: {mean}"
        );
        for _ in 0..10_000 {
            let step = engine.advance(&mut state, Controls::MOTORED, speed, dt);
            speed = (speed + dt * step.torque / step.inertia).max(0.0);
        }
        assert!(speed < 1.0, "{name} still turns at {speed}");
    }
}
