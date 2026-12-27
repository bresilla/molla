//! Driveline turned by an engine that is simulated from its combustion.

use super::*;
use molla_combustion::{CombustionEngine, Crankshaft, MovingMasses, Slider, layouts};

fn diesel() -> CombustionEngine {
    let slider = Slider {
        bore: 0.105,
        stroke: 0.125,
        rod: 0.205,
    };
    let cylinders = layouts::inline_four(0.12);
    let crank = Crankshaft::new(slider, MovingMasses::heavy(&slider), cylinders).unwrap();
    CombustionEngine::diesel(crank)
}

fn tractor(engine: impl Into<EngineModel>) -> Driveline {
    Driveline {
        engine: engine.into(),
        pto: Some(Pto {
            ratio: 4.0,
            efficiency: 0.95,
            stiffness: 300.0,
            capacity: 900.0,
        }),
        ..driveline(DiffNode::axle(Differential::Open, 0, 1))
    }
}

/// Runs a PTO shaft under a steady load torque; returns the mean crank speed
/// and crank torque of the last second and the shaft speed.
fn under_load(line: &Driveline, load: Real, seconds: Real) -> [Real; 3] {
    let mut state = DrivelineState::idling(&line.engine, Gear::Neutral, false);
    let (dt, inertia) = (1e-3, 3.0);
    let (mut speed, mut sums) = (0.0, [0.0; 2]);
    let steps = (seconds / dt) as usize;
    for k in 0..steps {
        let ready = ((k as Real * dt - 1.0) / 2.0).clamp(0.0, 1.0);
        let shaft = WheelShaft {
            speed,
            inertia,
            load: -load * (speed / 5.0).min(1.0),
        };
        let pto = PtoDrive {
            engagement: ready,
            shaft,
        };
        let wheels = [WheelShaft {
            inertia: 1.0,
            ..Default::default()
        }; 2];
        line.step(&mut state, 1.0, &wheels, Some(pto), dt, &mut [0.0; 2]);
        speed += dt * (state.pto_torque + shaft.load) / inertia;
        if k + 1000 >= steps {
            sums[0] += state.engine_speed / 1000.0;
            sums[1] += state.engine_torque / 1000.0;
        }
    }
    [sums[0], sums[1], speed]
}

#[test]
fn simulated_engine_carries_a_pto_load_at_the_geared_torque() {
    let line = tractor(diesel());
    line.validate(2).unwrap();
    let load = 600.0;
    let [speed, torque, shaft] = under_load(&line, load, 8.0);
    let want = load / (4.0 * 0.95);
    println!(
        "diesel on the PTO: crank {speed:.2} rad/s, {torque:.2} N m, geared load {want:.2} N m, shaft {shaft:.2} rad/s"
    );
    assert!((torque / want - 1.0).abs() < 0.02, "{torque} vs {want}");
    assert!(speed > 0.95 * line.engine.redline() * 2200.0 / 2700.0);
    assert!((4.0 * shaft / speed - 1.0).abs() < 0.02);
}

#[test]
fn simulated_engine_stalls_under_too_much_load_where_a_lighter_one_runs() {
    let line = tractor(diesel());
    let [light, ..] = under_load(&line, 900.0, 8.0);
    let [heavy, ..] = under_load(&line, 1900.0, 8.0);
    println!("crank speed under 900 N m {light:.1}, under 1900 N m {heavy:.1} rad/s");
    assert!(light > 200.0);
    assert_eq!(heavy, 0.0);
}

/// Torque curve measured on the simulated engine.
#[test]
fn a_curve_taken_from_the_cylinders_drives_the_same_load_at_the_same_speed() {
    let engine = diesel();
    let points = (0..12)
        .map(|k| {
            let speed = 90.0 + 14.0 * k as Real;
            let controls = molla_combustion::Controls::throttle(1.0);
            [speed, engine.hold(controls, speed, 10).torque]
        })
        .collect();
    let table = Engine {
        curve: TorqueCurve::new(points).unwrap(),
        inertia: engine.inertia(0.7),
        idle: engine.idle,
        redline: 1e4,
        drag: 0.3,
    };
    let load = 850.0;
    let [cylinders, ..] = under_load(&tractor(engine), load, 10.0);
    let [curve, ..] = under_load(&tractor(table), load, 10.0);
    println!("crank speed with cylinders {cylinders:.2}, with their curve {curve:.2} rad/s");
    assert!((cylinders / curve - 1.0).abs() < 0.01);
}
