//! Mass, energy and work of running engines, counted in independent ways.

use molla_combustion::*;
use std::f64::consts::TAU;

fn single(gas_oil: bool) -> CombustionEngine {
    let cylinder = CrankCylinder::inline(&[0], 0.0);
    if gas_oil {
        let slider = Slider {
            bore: 0.105,
            stroke: 0.125,
            rod: 0.205,
        };
        let masses = MovingMasses::heavy(&slider);
        CombustionEngine::diesel(Crankshaft::new(slider, masses, cylinder).unwrap())
    } else {
        let slider = Slider {
            bore: 0.086,
            stroke: 0.086,
            rod: 0.143,
        };
        let masses = MovingMasses::light(&slider);
        CombustionEngine::petrol(Crankshaft::new(slider, masses, cylinder).unwrap())
    }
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

fn engines() -> [(&'static str, CombustionEngine, f64); 3] {
    [
        ("petrol", single(false), 2500.0),
        ("diesel", single(true), 1600.0),
        ("rotary", rotary(), 5000.0),
    ]
}

fn waving() -> [(&'static str, CombustionEngine, f64); 3] {
    engines().map(|(name, engine, rpm)| (name, engine.with_waves(Waves::default()), rpm))
}

#[test]
fn energy_and_mass_of_a_cycle_add_up() {
    for (name, engine, rpm) in engines().into_iter().chain(waving()) {
        engine.validate().unwrap();
        let speed = CombustionEngine::from_rpm(rpm);
        let mut state = EngineState::resting(&engine);
        engine.hold_from(&mut state, Controls::throttle(1.0), speed, 14);
        let (stored, held) = (state.stored(), state.held());
        let o = engine.hold_from(&mut state, Controls::throttle(1.0), speed, 1);
        let c = o.cycle;
        let used = c.work + c.wall + c.pipe_wall + (c.exhaust - c.intake) + c.leak;
        let mass = c.intake_mass + c.fuel_mass - c.exhaust_mass - c.leak_mass;
        println!(
            "{name}: fuel {:.1} J = work {:.1} + wall {:.1} + exhaust {:.1} + leak {:.1}, off by {:.1e}; mass off by {:.1e}",
            c.fuel,
            c.work,
            c.wall,
            c.exhaust - c.intake,
            c.leak,
            used / c.fuel - 1.0,
            mass / c.intake_mass
        );
        // A repeating cycle stores nothing, so the closure needs no correction.
        assert!((used / c.fuel - 1.0).abs() < 1e-3, "{name}");
        assert!((mass / c.intake_mass).abs() < 1e-3, "{name}");
        let kept = c.fuel - used - (state.stored() - stored);
        assert!((kept / c.fuel).abs() < 1e-9, "{name}: {kept}");
        assert!((mass - (state.held() - held)).abs() < 1e-9 * c.intake_mass);
        let shaft = o.torque * engine.mechanism.cycle();
        assert!(
            (shaft + c.friction - c.work).abs() < 1e-3 * c.work,
            "{name}"
        );
        for share in [c.wall / c.fuel, (c.exhaust - c.intake) / c.fuel] {
            assert!((0.1..0.6).contains(&share), "{name}: {share}");
        }
    }
}

#[test]
fn indicated_work_is_the_area_of_the_loop_and_the_torque_over_the_turn() {
    for (name, engine, rpm) in engines() {
        let speed = CombustionEngine::from_rpm(rpm);
        let mut state = EngineState::resting(&engine);
        let cycle = engine.mechanism.cycle();
        engine.hold_from(&mut state, Controls::throttle(1.0), speed, 10);
        let n = state.chambers.len();
        let mut loops = vec![Vec::new(); n];
        let mut torque = 0.0;
        let before = state.tally;
        let atmosphere = engine.ambient.pressure;
        engine.advance_with(
            &mut state,
            Controls::throttle(1.0),
            speed,
            cycle / speed,
            |s, h| {
                for (i, points) in loops.iter_mut().enumerate() {
                    let p = s.chambers[i].gas.pressure();
                    points.push([s.chambers[i].gas.size, p]);
                    torque += (p - atmosphere) * engine.mechanism.swept(i, s.angle)[1] * speed * h;
                }
            },
        );
        let area: f64 = loops
            .iter()
            .flat_map(|l| (0..l.len()).map(|k| (l[k], l[(k + 1) % l.len()])))
            .map(|(a, b)| 0.5 * (a[1] + b[1]) * (b[0] - a[0]))
            .sum();
        let work = (state.tally - before).work;
        println!(
            "{name}: work {work:.2} J, loop area {area:.2} J, torque over the turn {torque:.2} J"
        );
        assert!((area / work - 1.0).abs() < 1e-3, "{name}");
        assert!((torque / work - 1.0).abs() < 1e-3, "{name}");
    }
}

#[test]
fn halving_the_step_changes_the_cycle_by_less_than_a_thousandth() {
    for (name, mut engine, rpm) in engines() {
        let speed = CombustionEngine::from_rpm(rpm);
        let mut run = |degrees: f64| {
            engine.resolution = degrees.to_radians();
            let o = engine.hold(Controls::throttle(1.0), speed, 10);
            [o.cycle.work, o.peak, o.cycle.fuel_mass]
        };
        let [coarse, middle, fine] = [0.5, 0.25, 0.125].map(&mut run);
        for k in 0..3 {
            let steps = [coarse[k] / fine[k] - 1.0, middle[k] / fine[k] - 1.0];
            println!(
                "{name} quantity {k}: {:.1e} at 0.5, {:.1e} at 0.25 degrees",
                steps[0], steps[1]
            );
            assert!(
                steps[0].abs() < 3e-3 && steps[1].abs() < 1.5e-3,
                "{name} {k}: {steps:?}"
            );
        }
    }
}

#[test]
fn governor_adds_fuel_under_load_until_the_engine_stalls() {
    let slider = Slider {
        bore: 0.105,
        stroke: 0.125,
        rod: 0.205,
    };
    let masses = MovingMasses::heavy(&slider);
    let crank = Crankshaft::new(slider, masses, layouts::inline_four(0.12)).unwrap();
    let engine = CombustionEngine::diesel(crank);
    let run = |load: f64| {
        let mut state = EngineState::resting(&engine);
        let mut speed = CombustionEngine::from_rpm(2200.0);
        let (dt, mut mean, mut fuel) = (1e-3, 0.0, 0.0);
        const STEPS: usize = 8000;
        for k in 0..STEPS {
            let step = engine.advance(&mut state, Controls::throttle(1.0), speed, dt);
            speed = (speed + dt * (step.torque - load) / step.inertia).max(0.0);
            if k == STEPS - 2000 {
                fuel = state.tally.fuel_mass;
            }
            if k >= STEPS - 2000 {
                mean += speed / 2000.0;
            }
        }
        (mean * 60.0 / TAU, state.tally.fuel_mass - fuel)
    };
    let points = [40.0, 120.0, 200.0, 420.0].map(run);
    println!("speed and fuel under rising load: {points:.3?}");
    for pair in points[..3].windows(2) {
        assert!(pair[1].0 < pair[0].0 && pair[1].1 > pair[0].1);
        assert!(pair[1].0 > 2150.0);
    }
    assert_eq!(points[3].0, 0.0);
}

#[test]
fn a_free_crank_gains_the_work_of_the_gas_as_it_turns() {
    let mut engine = single(false);
    engine.friction = Friction::NONE;
    engine.flywheel = 0.01;
    let mut state = EngineState::at(&engine, 0.5);
    let mut speed = 150.0;
    let kinetic = |angle: f64, speed: f64| 0.5 * engine.inertia(angle) * speed * speed;
    let (mut range, dt) = (0.0_f64, 5e-6);
    let start = kinetic(state.angle, speed);
    let size = state.chambers[0].gas.size;
    for _ in 0..12_000 {
        let step = engine.advance(&mut state, Controls::MOTORED, speed, dt);
        speed += dt * step.torque / step.inertia;
        let outside = engine.ambient.pressure * (state.chambers[0].gas.size - size);
        let gained = kinetic(state.angle, speed) - start;
        range = range.max((gained - (state.tally.work - outside)).abs());
    }
    println!("free crank: {start:.2} J, off by {range:.1e} J at most");
    assert!(range < 5e-3 * start, "{range}");
}

#[test]
fn an_engine_called_rarely_runs_like_one_called_often() {
    for (name, engine, rpm) in engines() {
        let from = CombustionEngine::from_rpm(rpm);
        let brake = 0.6 * engine.hold(Controls::throttle(1.0), from, 12).torque / (from * from);
        let extra = 0.05;
        let run = |rate: usize| {
            let mut state = EngineState::resting(&engine);
            let start = state.angle;
            let mut speed = from;
            let taken = std::cell::Cell::new([0.0, 0.0]);
            for _ in 0..rate {
                let load = |w: f64| {
                    let [power, calls] = taken.get();
                    taken.set([power + brake * w * w * w, calls + 1.0]);
                    brake * w * w
                };
                let dt = 1.0 / rate as f64;
                engine.drive(
                    &mut state,
                    Controls::throttle(1.0),
                    &mut speed,
                    load,
                    extra,
                    dt,
                );
            }
            let kinetic = |angle: f64, w: f64| 0.5 * (engine.inertia(angle) + extra) * w * w;
            let gained = kinetic(state.angle, speed) - kinetic(start, from);
            // The internal steps are nearly equal, so the load took its mean power for a second.
            let [power, calls] = taken.get();
            let used = state.tally.work - state.tally.friction - power / calls;
            (speed, gained, used, state.tally.work)
        };
        let (often, rarely) = (run(1000), run(60));
        println!("{name}: {often:.3?} {rarely:.3?}");
        assert!((rarely.0 / often.0 - 1.0).abs() < 1e-3, "{name}");
        for (_, gained, used, work) in [often, rarely] {
            assert!(
                (gained - used).abs() < 0.01 * work,
                "{name}: {gained} {used}"
            );
        }
    }
}
