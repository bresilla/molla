use super::*;
use crate::shaft_line::{ShaftLine, ShaftStage, StageKind};

fn engine(peak: Real) -> Engine {
    Engine {
        curve: TorqueCurve::new(vec![
            [0.0, 0.4 * peak],
            [150.0, 0.9 * peak],
            [350.0, peak],
            [600.0, 0.8 * peak],
        ])
        .unwrap(),
        inertia: 0.2,
        idle: 80.0,
        redline: 650.0,
        drag: 0.1,
    }
}

fn curve(line: &Driveline) -> &Engine {
    line.engine.curve().unwrap()
}

fn curve_mut(line: &mut Driveline) -> &mut Engine {
    match &mut line.engine {
        EngineModel::Curve(engine) => engine,
        #[cfg(feature = "combustion")]
        EngineModel::Cylinders(_) => panic!("not a torque curve"),
        #[cfg(feature = "electric")]
        EngineModel::Electric(_) | EngineModel::Machine(_) => panic!("not a torque curve"),
    }
}

fn gearbox() -> Gearbox {
    Gearbox {
        forward: vec![3.5, 2.1, 1.4, 1.0, 0.8],
        reverse: 3.2,
        final_drive: 4.0,
        efficiency: 0.95,
        shift_up: 520.0,
        shift_down: 200.0,
        shift_time: 0.4,
    }
}

fn driveline(diff: DiffNode) -> Driveline {
    Driveline {
        engine: engine(250.0).into(),
        coupling: Coupling::Clutch(Clutch {
            stiffness: 50.0,
            capacity: 400.0,
            engage: [90.0, 160.0],
        }),
        gearbox: gearbox(),
        diff,
        pto: None,
    }
}

fn shaft(speed: Real, inertia: Real, load: Real) -> WheelShaft {
    WheelShaft {
        speed,
        inertia,
        load,
    }
}

/// Explicit step of free wheel shafts under drive torques plus their loads.
fn advance(wheels: &[WheelShaft], torques: &[Real], dt: Real) -> Vec<Real> {
    wheels
        .iter()
        .zip(torques)
        .map(|(w, t)| w.speed + dt * (t + w.load) / w.inertia)
        .collect()
}

#[test]
fn torque_curve_interpolates_and_holds_its_ends() {
    let curve = TorqueCurve::new(vec![[100.0, 50.0], [200.0, 150.0], [300.0, 90.0]]).unwrap();
    assert_eq!(curve.torque(0.0), 50.0);
    assert_eq!(curve.torque(150.0), 100.0);
    assert!((curve.torque(275.0) - 105.0).abs() < 1e-12);
    assert_eq!(curve.torque(900.0), 90.0);
    assert_eq!(curve.peak(), 150.0);
    assert!(TorqueCurve::new(vec![[100.0, 1.0], [100.0, 2.0]]).is_err());
    assert!(TorqueCurve::new(Vec::new()).is_err());
}

#[test]
fn idle_governor_holds_a_declutched_engine_near_idle() {
    let line = driveline(DiffNode::axle(Differential::Open, 0, 1));
    let wheels = [shaft(0.0, 1.0, 0.0); 2];
    for start in [20.0, 400.0] {
        let mut state = DrivelineState::idling(&line.engine, Gear::Neutral, false);
        state.engine_speed = start;
        let mut torques = [0.0; 2];
        for _ in 0..10_000 {
            line.step(&mut state, 0.0, &wheels, None, 1e-3, &mut torques);
        }
        assert_eq!(torques, [0.0, 0.0]);
        let idle = curve(&line).idle;
        assert!(
            (state.engine_speed - idle).abs() < 0.1 * idle,
            "from {start} rad/s the engine settled at {}",
            state.engine_speed
        );
    }
}

#[test]
fn loaded_engine_at_full_throttle_settles_on_the_governor_droop() {
    let engine = engine(300.0);
    let load = 150.0;
    let (mut speed, dt) = (engine.idle, 1e-3);
    let mut torques = Vec::new();
    for _ in 0..20_000 {
        let torque = engine.torque(speed, 1.0);
        speed += dt * (torque - load) / engine.inertia;
        torques.push(torque);
    }
    let tail = &torques[torques.len() - 500..];
    assert!(
        tail.iter().all(|t| (t - load).abs() < 0.01 * load),
        "torque chatters between {:?} and {:?}",
        tail.iter().copied().fold(Real::INFINITY, Real::min),
        tail.iter().copied().fold(0.0, Real::max)
    );
    assert!(
        speed > 0.95 * engine.redline && speed < engine.redline,
        "settled at {speed}"
    );
}

#[test]
fn open_differential_splits_torque_evenly_whatever_the_wheel_speeds() {
    let node = DiffNode::axle(Differential::Open, 0, 1);
    let wheels = [shaft(3.0, 1.2, -40.0), shaft(30.0, 0.4, 0.0)];
    let mut out = [0.0; 2];
    node.distribute(200.0, &wheels, 1e-2, &mut out);
    assert_eq!(out, [100.0, 100.0]);
}

#[test]
fn locked_differential_ends_the_step_with_equal_output_speeds() {
    let node = DiffNode::axle(Differential::Locked, 0, 1);
    let wheels = [shaft(10.0, 1.2, -300.0), shaft(14.0, 0.8, -5.0)];
    for dt in [1e-3, 1e-2, 5e-2] {
        let mut out = [0.0; 2];
        node.distribute(400.0, &wheels, dt, &mut out);
        assert!((out[0] + out[1] - 400.0).abs() < 1e-9);
        let next = advance(&wheels, &out, dt);
        assert!((next[0] - next[1]).abs() < 1e-9, "dt {dt}: {next:?}");
    }
}

#[test]
fn limited_slip_holds_the_torque_bias_ratio_when_one_wheel_spins() {
    let bias = 3.0;
    let node = DiffNode::axle(Differential::LimitedSlip { preload: 0.0, bias }, 0, 1);
    let wheels = [shaft(5.0, 1.0, -500.0), shaft(40.0, 1.0, 0.0)];
    let mut out = [0.0; 2];
    node.distribute(400.0, &wheels, 1e-3, &mut out);
    assert!((out[0] + out[1] - 400.0).abs() < 1e-9);
    assert!((out[0] / out[1] - bias).abs() < 1e-9, "{out:?}");

    let preload = 60.0;
    let node = DiffNode::axle(Differential::LimitedSlip { preload, bias: 1.0 }, 0, 1);
    let mut out = [0.0; 2];
    node.distribute(400.0, &wheels, 1e-3, &mut out);
    assert!((out[0] - out[1] - preload).abs() < 1e-9, "{out:?}");

    let matched = [shaft(5.0, 1.0, -10.0), shaft(5.0, 1.0, -10.0)];
    let mut out = [0.0; 2];
    node.distribute(400.0, &matched, 1e-3, &mut out);
    assert!((out[0] - out[1]).abs() < 1e-9, "{out:?}");
}

#[test]
fn a_lock_fed_with_the_loads_of_the_last_step_keeps_a_held_and_a_free_wheel_together() {
    let (dt, inertia, held) = (1e-3, 0.012, 3.0);
    let run = |kind| {
        let node = DiffNode::axle(kind, 0, 1);
        let (mut speeds, mut loads) = ([held, held], [0.0; 2]);
        for _ in 0..100 {
            let wheels = [0, 1].map(|k| shaft(speeds[k], inertia, loads[k]));
            let mut out = [0.0; 2];
            node.distribute(8.0, &wheels, dt, &mut out);
            assert!((out[0] + out[1] - 8.0).abs() < 1e-9);
            // The ground holds the speed of the first wheel, the second hangs in the air.
            loads = [-out[0], 0.0];
            speeds[1] += dt * out[1] / inertia;
        }
        speeds[1] - speeds[0]
    };
    assert!(run(Differential::Locked).abs() < 1e-6);
    let bias = 4.0;
    let held_by_preload = Differential::LimitedSlip { preload: 4.0, bias };
    assert!(run(held_by_preload).abs() < 1e-6);
    let slips = Differential::LimitedSlip { preload: 0.0, bias };
    assert!(run(slips) > 10.0 && run(Differential::Open) > 10.0);
}

#[test]
fn centre_differential_share_reaches_each_axle() {
    let front = DiffNode::axle(Differential::Open, 0, 1);
    let rear = DiffNode::axle(Differential::Open, 2, 3);
    let mut centre = DiffNode::new(
        Differential::Open,
        Output::Diff(Box::new(front)),
        Output::Diff(Box::new(rear)),
    );
    centre.share = 0.4;
    let wheels = [shaft(1.0, 1.0, 0.0); 4];
    let mut out = [0.0; 4];
    centre.distribute(1000.0, &wheels, 1e-3, &mut out);
    for (got, want) in out.iter().zip([200.0, 200.0, 300.0, 300.0]) {
        assert!((got - want).abs() < 1e-9, "{out:?}");
    }
    let mut repeated = centre.clone();
    repeated.b = Output::Wheel(0);
    assert!(repeated.validate(4).is_err());
    assert!(centre.validate(4).is_ok());
    assert!(centre.validate(3).is_err());
}

#[test]
fn stiff_clutch_locks_up_without_overshoot_at_large_steps() {
    let mut line = driveline(DiffNode::axle(Differential::Locked, 0, 1));
    curve_mut(&mut line).curve = TorqueCurve::new(vec![[0.0, 0.0]]).unwrap();
    curve_mut(&mut line).drag = 0.0;
    curve_mut(&mut line).idle = 1e-3;
    curve_mut(&mut line).redline = 1e4;
    line.coupling = Coupling::Clutch(Clutch {
        stiffness: 1e9,
        capacity: 1e9,
        engage: [-2.0, -1.0],
    });
    line.gearbox.efficiency = 1.0;
    let dt = 0.05;
    let mut state = DrivelineState::idling(&line.engine, Gear::Forward(1), false);
    state.engine_speed = 300.0;
    let mut wheels = [shaft(0.0, 1.5, 0.0); 2];
    let ratio = line.gearbox.ratio(Gear::Forward(1));
    let carrier_inertia = 3.0;
    let momentum = curve(&line).inertia * state.engine_speed;
    let locked = momentum / (curve(&line).inertia * ratio + carrier_inertia / ratio);
    for _ in 0..20 {
        let mut torques = [0.0; 2];
        line.step(&mut state, 0.0, &wheels, None, dt, &mut torques);
        let next = advance(&wheels, &torques, dt);
        for (w, v) in wheels.iter_mut().zip(next) {
            w.speed = v;
        }
        assert!(state.engine_speed - ratio * wheels[0].speed > -1e-6 * state.engine_speed);
    }
    assert!(
        (wheels[0].speed - locked).abs() < 1e-6 * locked,
        "{:?}",
        wheels
    );
    assert!((state.engine_speed - ratio * locked).abs() < 1e-6 * state.engine_speed);
}

#[test]
fn full_throttle_launch_shifts_up_through_every_gear_once() {
    let mass = 1200.0;
    let radius = 0.3;
    let line = driveline(DiffNode::axle(Differential::Open, 0, 1));
    let mut state = DrivelineState::idling(&line.engine, Gear::Forward(1), true);
    let dt = 2e-3;
    let mut speed: Real = 0.0;
    let mut gears = vec![1];
    let mut peak_engine: Real = 0.0;
    for _ in 0..(60.0 / dt) as usize {
        let spin = speed / radius;
        let wheels = [shaft(spin, 0.5 * mass * radius * radius, 0.0); 2];
        let mut torques = [0.0; 2];
        line.step(&mut state, 1.0, &wheels, None, dt, &mut torques);
        speed += dt * (torques[0] + torques[1]) / radius / mass;
        peak_engine = peak_engine.max(state.engine_speed);
        if let Gear::Forward(n) = state.gear
            && n != *gears.last().unwrap()
        {
            gears.push(n);
        }
    }
    assert_eq!(gears, vec![1, 2, 3, 4, 5], "shift sequence");
    assert!(speed > 40.0, "top speed {speed}");
    assert!(
        peak_engine < curve(&line).redline * 1.02,
        "engine {peak_engine}"
    );
}

#[test]
fn abs_releases_a_locking_wheel_and_reapplies_a_rolling_one() {
    let abs = Abs::default();
    let mut pressure = 1.0;
    abs.modulate(&mut pressure, -0.5, 20.0, 0.01);
    assert!((pressure - (1.0 - abs.release_rate * 0.01)).abs() < 1e-12);
    for _ in 0..100 {
        abs.modulate(&mut pressure, -0.5, 20.0, 0.01);
    }
    assert_eq!(pressure, 0.0);
    abs.modulate(&mut pressure, -0.05, 20.0, 0.01);
    assert!((pressure - abs.apply_rate * 0.01).abs() < 1e-12);
    abs.modulate(&mut pressure, -0.9, 0.5, 0.01);
    assert_eq!(pressure, 1.0);
}

#[test]
fn ackermann_wheels_share_one_turn_centre_on_the_rear_axle() {
    let (wheelbase, half_track) = (2.6, 0.8);
    for steer in [0.05, 0.3, -0.4] {
        let radius = wheelbase / Real::tan(steer);
        for lateral in [half_track, -half_track] {
            let angle = ackermann(steer, wheelbase, wheelbase, lateral);
            assert!(
                (angle.tan() - wheelbase / (radius - lateral)).abs() < 1e-12,
                "steer {steer} lateral {lateral}"
            );
            assert!((angle + ackermann(-steer, wheelbase, wheelbase, -lateral)).abs() < 1e-12);
        }
        let inner = ackermann(steer.abs(), wheelbase, wheelbase, half_track);
        let outer = ackermann(steer.abs(), wheelbase, wheelbase, -half_track);
        assert!(inner > steer.abs() && outer < steer.abs());
        assert_eq!(ackermann(steer, wheelbase, 0.0, half_track), 0.0);
    }
    assert_eq!(ackermann(0.0, wheelbase, wheelbase, half_track), 0.0);
}

#[test]
fn automatic_shifts_wait_the_shift_time_between_gears() {
    let line = driveline(DiffNode::axle(Differential::Open, 0, 1));
    let mut state = DrivelineState::idling(&line.engine, Gear::Forward(1), true);
    let wheels = [shaft(400.0, 50.0, 0.0); 2];
    let dt = 0.01;
    for _ in 0..100 {
        let mut torques = [0.0; 2];
        line.step(&mut state, 0.0, &wheels, None, dt, &mut torques);
    }
    assert_eq!(state.gear, Gear::Forward(3));
}

fn converter(lockup: Option<Clutch>) -> TorqueConverter {
    TorqueConverter {
        impeller: TorqueCurve::new(vec![
            [0.0, 4.7e-3],
            [0.6, 4.5e-3],
            [0.85, 3.0e-3],
            [1.0, 0.0],
            [1.1, -6.0e-3],
        ])
        .unwrap(),
        torque_ratio: TorqueCurve::new(vec![[0.0, 2.0], [0.85, 1.0], [1.2, 1.0]]).unwrap(),
        lockup,
    }
}

fn automatic(lockup: Option<Clutch>) -> Driveline {
    Driveline {
        coupling: Coupling::Converter(converter(lockup)),
        ..driveline(DiffNode::axle(Differential::Open, 0, 1))
    }
}

/// Root of a function that changes sign once over `[lo, hi]`.
fn bisect(mut lo: Real, mut hi: Real, f: impl Fn(Real) -> Real) -> Real {
    let rising = f(hi) > f(lo);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if (f(mid) > 0.0) == rising {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Steady torque of a lock-up clutch at engine speed `e` and turbine speed `t`.
fn locked(c: &TorqueConverter, e: Real, t: Real) -> Real {
    c.lockup.map_or(0.0, |l| {
        let n = l.engagement(t);
        (n * l.stiffness * (e - t)).clamp(-n * l.capacity, n * l.capacity)
    })
}

/// Steady engine and wheel speed of a two-wheel axle against a road load of
/// `drag` times wheel speed per wheel, at full throttle, with the crank also
/// loaded by `pto` times its speed.
fn cruise(line: &Driveline, gear: Gear, drag: Real, pto: Real) -> [Real; 2] {
    let Coupling::Converter(c) = &line.coupling else {
        unreachable!()
    };
    let (ratio, eta) = (line.gearbox.ratio(gear), line.gearbox.efficiency);
    let engine = |w: Real| {
        let t = ratio * w;
        bisect(100.0, 640.0, |e| {
            curve(line).torque(e, 1.0) - c.torques(e, t)[0] - locked(c, e, t) - pto * e
        })
    };
    let w = bisect(1.0, 640.0 / ratio, |w| {
        let (e, t) = (engine(w), ratio * w);
        ratio * eta * (c.torques(e, t)[1] + locked(c, e, t)) - 2.0 * drag * w
    });
    [engine(w), w]
}

/// Couplings of every kind on the gears of [`gearbox`].
fn couplings() -> Vec<Driveline> {
    let clutch = driveline(DiffNode::axle(Differential::Open, 0, 1));
    let mut powershift = clutch.clone();
    if let Coupling::Clutch(clutch) = &clutch.coupling {
        powershift.coupling = Coupling::Powershift(Powershift {
            clutch: *clutch,
            hold: 0.8,
            swap: 0.1,
            patience: 1.0,
        });
    }
    vec![clutch, powershift, automatic(None), hydrostatic(hydro())]
}

#[test]
fn gears_never_give_more_power_than_they_take() {
    for line in couplings() {
        let mut seen = [0, 0];
        let gear = Gear::Forward(2);
        let ratio = line.gearbox.ratio(gear);
        for (throttle, stroke) in [(0.0, 0.7), (0.3, -0.7), (1.0, 0.7)] {
            for crank in [170.0, 250.0, 400.0] {
                for k in -80..=160 {
                    // Input speeds around standstill, 0.5 and 1.9 rad/s among them, around the speed of the crank and far from both.
                    let turning = if k < 80 {
                        0.05 * Real::from(k)
                    } else {
                        crank + 0.5 * Real::from(k - 120)
                    };
                    let spin = turning / ratio;
                    let wheels = [shaft(spin, 1e9, 0.0); 2];
                    let mut state = DrivelineState::idling(&line.engine, gear, false);
                    state.engine_speed = crank;
                    state.stroke = stroke;
                    let mut torques = [0.0; 2];
                    let dt = 1e-4;
                    line.step(&mut state, throttle, &wheels, None, dt, &mut torques);
                    let given = state.clutch_torque * state.engine_speed;
                    let out = spin * (torques[0] + torques[1]);
                    assert!(
                        out <= given + 1e-6 * given.abs() + 1e-6,
                        "crank {crank}, input {turning}: {given} W in, {out} W out"
                    );
                    seen[usize::from(out < 0.0)] += 1;
                }
            }
        }
        assert!(
            seen.iter().all(|n| *n > 100),
            "{:?}: {seen:?}",
            line.coupling
        );
    }
}

#[test]
fn both_gears_lose_power_while_two_clutches_pull() {
    let mut line = driveline(DiffNode::axle(Differential::Open, 0, 1));
    let clutch = Clutch {
        stiffness: 400.0,
        capacity: 900.0,
        engage: [90.0, 130.0],
    };
    line.coupling = Coupling::Powershift(Powershift {
        clutch,
        hold: 0.7,
        swap: 0.1,
        patience: 1.0,
    });
    let gear = Gear::Forward(2);
    let old = line.gearbox.ratio(Gear::Forward(3));
    let ratios = [line.gearbox.ratio(gear), old];
    let spin = 200.0 / old;
    let wheels = [shaft(spin, 1e9, 0.0); 2];
    let (dt, mut opposed) = (1e-4, 0);
    for swapped in [0.05, 0.2, 0.5, 0.8] {
        // From the speed of the old gear to beyond that of the new one.
        for k in 1..30 {
            let mut state = DrivelineState::idling(&line.engine, gear, false);
            state.engine_speed = 200.0 + 5.0 * Real::from(k);
            let change = Change {
                ratio: old,
                held: 300.0,
                waited: 0.0,
                swapped,
            };
            state.change = Some(change);
            let mut engine = state.engine.clone();
            let speed = state.engine_speed;
            let drive = line.engine.advance(&mut engine, speed, 1.0, dt);
            let crank = Crank {
                speed,
                inertia: drive.inertia,
                torque: drive.torque,
            };
            let carrier = line.diff.branch(&wheels);
            let paths = line.overlap(&clutch, &change, crank, ratios[0], carrier, dt);
            let (mut lost, mut passed) = (0.0, 0.0);
            for ([taken, output], ratio) in paths.into_iter().zip(ratios) {
                let (into, out) = (taken * ratio * carrier.speed, output * carrier.speed);
                assert!(into - out >= 0.049 * into.abs(), "{into} W in, {out} W out");
                (lost, passed) = (lost + into - out, passed + out);
            }
            opposed += usize::from(paths[0][0] < 0.0 && paths[1][0] > 0.0);
            // The wheels get what both gears pass on, after the loss of each.
            let mut torques = [0.0; 2];
            line.step(&mut state, 1.0, &wheels, None, dt, &mut torques);
            let out = spin * (torques[0] + torques[1]);
            assert!((out - passed).abs() < 1e-9 * (lost + passed.abs()));
        }
    }
    assert!(opposed > 20, "{opposed}");
}

#[test]
fn losses_of_the_gears_pass_smoothly_through_standstill() {
    let gearbox = gearbox();
    let mut last: Option<Real> = None;
    for k in -4000..=4000 {
        let speed = 1e-3 * Real::from(k);
        for torque in [-300.0, -1e-6, 1e-6, 300.0] {
            let factor = gearbox.passing(torque, speed);
            assert!(torque * speed * (factor - 1.0) <= 0.0);
        }
        let factor = gearbox.passing(300.0, speed);
        assert!(last.is_none_or(|l| (factor - l).abs() < 1e-3));
        last = Some(factor);
    }
    // In the fade a part of the loss is left, and never a gain.
    for speed in [0.5, 1.9] {
        let (ahead, back) = (
            gearbox.passing(300.0, speed),
            gearbox.passing(-300.0, speed),
        );
        assert!(ahead < 1.0 && ahead > gearbox.efficiency, "{ahead}");
        assert!(back > 1.0 && back < 1.0 / gearbox.efficiency, "{back}");
        assert_eq!(
            [ahead, back],
            [-1.0, 1.0].map(|t| gearbox.passing(t, -speed))
        );
    }
    assert_eq!(gearbox.passing(300.0, 50.0), 0.95);
    assert!((gearbox.passing(-300.0, 50.0) * 0.95 - 1.0).abs() < 1e-12);
}

#[test]
fn a_load_held_at_standstill_does_not_rattle() {
    let line = automatic(None);
    let gear = Gear::Forward(1);
    let mut state = DrivelineState::idling(&line.engine, gear, false);
    let dt = 1e-3;
    let held = |state: &mut DrivelineState, wheels: &[WheelShaft]| {
        let mut torques = [0.0; 2];
        line.step(state, 1.0, wheels, None, dt, &mut torques);
        torques
    };
    let still = [shaft(0.0, 1e12, 0.0); 2];
    let mut torque = 0.0;
    for _ in 0..4000 {
        torque = held(&mut state, &still)[0];
    }
    // A load just between what the gears pass on in both directions.
    let geared = torque / line.gearbox.passing(1.0, 0.0);
    let mut wheels = [shaft(0.0, 2.0, -geared); 2];
    let (mut last, mut jump) = (torque, 0.0_f64);
    for k in 0..4000 {
        let torques = held(&mut state, &wheels);
        let speeds = advance(&wheels, &torques, dt);
        for (wheel, speed) in wheels.iter_mut().zip(speeds) {
            wheel.speed = speed;
        }
        if k > 0 {
            jump = jump.max((torques[0] - last).abs());
        }
        last = torques[0];
    }
    assert!(jump < 1e-3 * geared, "jumps by {jump} of {geared} N m");
    assert!(wheels[0].speed.abs() < 0.1);
}

#[test]
fn held_converter_stalls_where_the_engine_meets_the_impeller() {
    let line = automatic(None);
    let mut state = DrivelineState::idling(&line.engine, Gear::Forward(1), false);
    let wheels = [shaft(0.0, 1e12, 0.0); 2];
    let mut torques = [0.0; 2];
    for _ in 0..4000 {
        torques = [0.0; 2];
        line.step(&mut state, 1.0, &wheels, None, 1e-3, &mut torques);
    }
    let c0 = 4.7e-3;
    let stall = bisect(100.0, 640.0, |e| curve(&line).torque(e, 1.0) - c0 * e * e);
    // Gears that stand still lose nothing.
    let want = line.gearbox.ratio(Gear::Forward(1)) * 2.0 * c0 * stall * stall;
    let drive = torques[0] + torques[1];
    eprintln!(
        "stall: engine {} vs {stall}, drive {drive} vs {want}",
        state.engine_speed
    );
    assert!(
        (state.engine_speed / stall - 1.0).abs() < 1e-9,
        "{} vs {stall}",
        state.engine_speed
    );
    assert!(
        (drive / want - 1.0).abs() < 1e-9,
        "stall drive {drive} vs {want}"
    );
    assert!((state.clutch_torque / (c0 * stall * stall) - 1.0).abs() < 1e-9);
}

#[test]
fn converter_drives_to_the_balance_of_pump_turbine_and_road_load() {
    let drag = 17.0;
    let lockup = |capacity: Real, engage: [Real; 2]| {
        Some(Clutch {
            stiffness: 50.0,
            capacity,
            engage,
        })
    };
    for lockup in [
        None,
        lockup(600.0, [150.0, 260.0]),
        lockup(100.0, [150.0, 200.0]),
    ] {
        let line = automatic(lockup);
        let gear = Gear::Forward(3);
        let mut state = DrivelineState::idling(&line.engine, gear, false);
        let mut wheels = [shaft(0.0, 1.0, 0.0); 2];
        for _ in 0..20_000 {
            let mut torques = [0.0; 2];
            line.step(&mut state, 1.0, &wheels, None, 1e-3, &mut torques);
            let speeds = advance(&wheels, &torques, 1e-3);
            wheels = [0, 1].map(|i| shaft(speeds[i], 1.0, -drag * speeds[i]));
        }
        let [engine, wheel] = cruise(&line, gear, drag, 0.0);
        let Coupling::Converter(c) = &line.coupling else {
            unreachable!()
        };
        let turbine = line.gearbox.ratio(gear) * wheels[0].speed;
        let lock = locked(c, state.engine_speed, turbine);
        eprintln!(
            "cruise: engine {} vs {engine}, wheel {} vs {wheel}, speed ratio {}, lock-up {lock}",
            state.engine_speed,
            wheels[0].speed,
            turbine / state.engine_speed
        );
        assert!(
            (state.engine_speed / engine - 1.0).abs() < 1e-6
                && (wheels[0].speed / wheel - 1.0).abs() < 1e-6,
            "engine {} vs {engine}, wheel {} vs {wheel}",
            state.engine_speed,
            wheels[0].speed
        );
    }
}

#[test]
fn overrunning_turbine_brakes_a_closed_throttle_engine() {
    let slipping = Clutch {
        stiffness: 50.0,
        capacity: 20.0,
        engage: [0.0, 1.0],
    };
    for lockup in [None, Some(slipping)] {
        let line = automatic(lockup);
        let gear = Gear::Forward(2);
        let turbine = 300.0;
        let wheel = turbine / line.gearbox.ratio(gear);
        let mut state = DrivelineState::idling(&line.engine, gear, false);
        state.engine_speed = turbine;
        let wheels = [shaft(wheel, 1e12, 0.0); 2];
        let mut torques = [0.0; 2];
        for _ in 0..4000 {
            torques = [0.0; 2];
            line.step(&mut state, 0.0, &wheels, None, 1e-3, &mut torques);
        }
        let Coupling::Converter(c) = &line.coupling else {
            unreachable!()
        };
        let engine = bisect(200.0, 299.9, |e| {
            curve(&line).torque(e, 0.0) - c.torques(e, turbine)[0] - locked(c, e, turbine)
        });
        let lock = locked(c, engine, turbine);
        // The wheels drive, so they also carry the losses of the gears.
        let want = line.gearbox.ratio(gear) / line.gearbox.efficiency
            * (c.torques(engine, turbine)[1] + lock);
        let drive = torques[0] + torques[1];
        eprintln!(
            "overrun: engine {} vs {engine}, drive {drive} vs {want}, lock-up {lock}",
            state.engine_speed
        );
        assert!(
            (state.engine_speed / engine - 1.0).abs() < 1e-9,
            "{} vs {engine}",
            state.engine_speed
        );
        assert!(
            drive < 0.0 && state.clutch_torque < 0.0,
            "no engine braking: {torques:?}"
        );
        assert!((drive / want - 1.0).abs() < 1e-9, "drive {drive} vs {want}");
    }
}
#[test]
fn converter_tables_and_lockup_are_validated() {
    let mut line = automatic(None);
    assert!(line.validate(2).is_ok());
    line.coupling = Coupling::Converter(TorqueConverter {
        torque_ratio: TorqueCurve::new(vec![[0.0, -1.0]]).unwrap(),
        ..converter(None)
    });
    assert!(line.validate(2).is_err());
    line.coupling = Coupling::Converter(converter(Some(Clutch {
        stiffness: 50.0,
        capacity: 0.0,
        engage: [150.0, 200.0],
    })));
    assert!(line.validate(2).is_err());
    assert_eq!(converter(None).torques(0.0, 100.0), [0.0, 0.0]);
    assert_eq!(converter(None).torques(-1.0, 0.0), [0.0, 0.0]);
}

#[test]
fn converter_step_misses_its_end_speed_torques_at_second_order() {
    let lock = Clutch {
        stiffness: 2.0,
        capacity: 1e4,
        engage: [0.0, 1.0],
    };
    let spinning = PtoDrive {
        engagement: 0.05,
        shaft: shaft(85.0, 50.0, -100.0),
    };
    for (lockup, pto) in [(None, None), (Some(lock), None), (None, Some(spinning))] {
        let line = with_pto(automatic(lockup), pto_spec());
        let gear = Gear::Forward(1);
        let ratio = line.gearbox.ratio(gear);
        let Coupling::Converter(c) = &line.coupling else {
            unreachable!()
        };
        let wheels = [shaft(5.0, 50.0, -50.0); 2];
        let start = c.torques(300.0, ratio * 5.0);
        let miss = |dt: Real| {
            let mut state = DrivelineState::idling(&line.engine, gear, false);
            state.engine_speed = 300.0;
            let mut torques = [0.0; 2];
            line.step(&mut state, 1.0, &wheels, pto, dt, &mut torques);
            let speeds = advance(&wheels, &torques, dt);
            let (e, t) = (state.engine_speed, ratio * speeds[0]);
            let held = lockup.map_or(0.0, |l| l.stiffness * (e - t));
            let end = c.torques(e, t);
            let input = (torques[0] + torques[1]) / (ratio * 0.95);
            [
                (state.clutch_torque - end[0] - held).abs() / (end[0] - start[0]).abs(),
                (input - end[1] - held).abs() / (end[1] - start[1]).abs(),
            ]
        };
        let (long, short) = (miss(0.004), miss(0.002));
        eprintln!(
            "converter step, lock {}, pto {}: miss at 4 ms {long:?}, at 2 ms {short:?}",
            lockup.is_some(),
            pto.is_some()
        );
        for i in 0..2 {
            assert!(
                long[i] < 0.03 && short[i] < 0.53 * long[i],
                "{long:?} then {short:?}"
            );
        }
    }
}

#[test]
fn neutral_leaves_the_crank_free_of_either_coupling() {
    for line in [
        automatic(None),
        driveline(DiffNode::axle(Differential::Open, 0, 1)),
    ] {
        let mut state = DrivelineState::idling(&line.engine, Gear::Neutral, false);
        state.engine_speed = 300.0;
        let wheels = [shaft(0.0, 1.0, 0.0); 2];
        let mut torques = [0.0; 2];
        let crank = curve(&line).torque(300.0, 1.0);
        line.step(&mut state, 1.0, &wheels, None, 1e-3, &mut torques);
        assert_eq!((state.clutch_torque, torques), (0.0, [0.0; 2]));
        assert_eq!(
            state.engine_speed,
            300.0 + 1e-3 * crank / curve(&line).inertia
        );
    }
}

fn pto_spec() -> Pto {
    Pto {
        ratio: 3.5,
        efficiency: 0.96,
        stiffness: 40.0,
        capacity: 300.0,
    }
}

/// Steady crank torque per unit crank speed of a locked PTO clutch driving
/// the load `-c w` on its shaft.
fn pto_gain(p: &Pto, c: Real) -> Real {
    1.0 / (1.0 / p.stiffness + p.ratio * p.ratio * p.efficiency / c)
}

/// Runs `line` at full throttle for 20 s with a 2 kg·m² PTO shaft under the
/// load `-c w`, each wheel under `-drag w`; returns the PTO shaft speed.
fn spin_pto(
    line: &Driveline,
    state: &mut DrivelineState,
    wheels: &mut [WheelShaft],
    drag: Real,
    engagement: Real,
    c: Real,
) -> Real {
    let dt = 1e-3;
    let mut pto = shaft(0.0, 2.0, 0.0);
    for _ in 0..20_000 {
        pto.load = -c * pto.speed;
        for w in wheels.iter_mut() {
            w.load = -drag * w.speed;
        }
        let mut torques = vec![0.0; wheels.len()];
        let drive = PtoDrive {
            engagement,
            shaft: pto,
        };
        line.step(state, 1.0, wheels, Some(drive), dt, &mut torques);
        pto.speed += dt * (state.pto_torque + pto.load) / pto.inertia;
        let speeds = advance(wheels, &torques, dt);
        for (w, s) in wheels.iter_mut().zip(speeds) {
            w.speed = s;
        }
    }
    pto.speed
}

fn with_pto(line: Driveline, p: Pto) -> Driveline {
    Driveline {
        pto: Some(p),
        ..line
    }
}

#[test]
fn pto_droops_the_engine_to_the_balance_with_its_load() {
    let (p, c) = (pto_spec(), 8.0);
    let line = with_pto(driveline(DiffNode::axle(Differential::Open, 0, 1)), p);
    let mut state = DrivelineState::idling(&line.engine, Gear::Neutral, false);
    let mut wheels = [shaft(0.0, 1.0, 0.0); 2];
    let speed = spin_pto(&line, &mut state, &mut wheels, 0.0, 1.0, c);
    let g = pto_gain(&p, c);
    let engine = bisect(100.0, 600.0, |e| curve(&line).torque(e, 1.0) - g * e);
    let torque = p.ratio * p.efficiency * g * engine;
    eprintln!(
        "pto droop: engine {} vs {engine}, shaft torque {} vs {torque}, shaft {speed}",
        state.engine_speed, state.pto_torque
    );
    assert!((state.engine_speed / engine - 1.0).abs() < 1e-9);
    assert!((state.pto_torque / torque - 1.0).abs() < 1e-9);
    assert!((speed / (torque / c) - 1.0).abs() < 1e-9);
}

#[test]
fn slipping_pto_clutch_carries_its_engaged_capacity() {
    let (p, c) = (
        Pto {
            capacity: 150.0,
            ..pto_spec()
        },
        200.0,
    );
    let line = with_pto(driveline(DiffNode::axle(Differential::Open, 0, 1)), p);
    for engagement in [1.0, 0.5] {
        let mut state = DrivelineState::idling(&line.engine, Gear::Neutral, false);
        let mut wheels = [shaft(0.0, 1.0, 0.0); 2];
        let speed = spin_pto(&line, &mut state, &mut wheels, 0.0, engagement, c);
        let held = engagement * p.capacity;
        let engine = bisect(350.0, 650.0, |e| curve(&line).torque(e, 1.0) - held);
        let torque = p.ratio * p.efficiency * held;
        eprintln!(
            "pto slip at {engagement}: engine {} vs {engine}, shaft torque {} vs {torque}",
            state.engine_speed, state.pto_torque
        );
        assert!((state.engine_speed / engine - 1.0).abs() < 1e-9);
        assert!((state.pto_torque / torque - 1.0).abs() < 1e-12);
        assert!((speed / (torque / c) - 1.0).abs() < 1e-9);
    }
}

#[test]
fn pto_and_wheels_share_the_crank_through_either_coupling() {
    let (p, c, drag) = (pto_spec(), 8.0, 20.0);
    let gear = Gear::Forward(1);
    let line = with_pto(driveline(DiffNode::axle(Differential::Open, 0, 1)), p);
    let mut state = DrivelineState::idling(&line.engine, gear, false);
    let mut wheels = [shaft(0.0, 1.0, 0.0); 2];
    spin_pto(&line, &mut state, &mut wheels, drag, 1.0, c);
    let (ratio, eta) = (line.gearbox.ratio(gear), line.gearbox.efficiency);
    let main = 1.0 / (1.0 / 50.0 + ratio * ratio * eta / (2.0 * drag));
    let g = pto_gain(&p, c);
    let engine = bisect(160.0, 600.0, |e| {
        curve(&line).torque(e, 1.0) - (main + g) * e
    });
    let wheel = ratio * eta * main * engine / (2.0 * drag);
    eprintln!(
        "pto with clutch: engine {} vs {engine}, wheel {} vs {wheel}, shaft torque {}",
        state.engine_speed, wheels[0].speed, state.pto_torque
    );
    assert!((state.engine_speed / engine - 1.0).abs() < 1e-9);
    assert!((wheels[0].speed / wheel - 1.0).abs() < 1e-9);
    assert!((state.pto_torque / (p.ratio * p.efficiency * g * engine) - 1.0).abs() < 1e-9);

    let slipping = Pto {
        capacity: 150.0,
        ..p
    };
    let line = with_pto(
        driveline(DiffNode::axle(Differential::Open, 0, 1)),
        slipping,
    );
    let mut state = DrivelineState::idling(&line.engine, gear, false);
    let mut wheels = [shaft(0.0, 1.0, 0.0); 2];
    spin_pto(&line, &mut state, &mut wheels, drag, 1.0, 200.0);
    let engine = bisect(160.0, 600.0, |e| {
        curve(&line).torque(e, 1.0) - slipping.capacity - main * e
    });
    let wheel = ratio * eta * main * engine / (2.0 * drag);
    eprintln!(
        "slipping pto with clutch: engine {} vs {engine}, wheel {} vs {wheel}",
        state.engine_speed, wheels[0].speed
    );
    assert!((state.engine_speed / engine - 1.0).abs() < 1e-9);
    assert!((wheels[0].speed / wheel - 1.0).abs() < 1e-9);

    let (c, drag) = (2.0, 17.0);
    let line = with_pto(automatic(None), p);
    let gear = Gear::Forward(3);
    let mut state = DrivelineState::idling(&line.engine, gear, false);
    let mut wheels = [shaft(0.0, 1.0, 0.0); 2];
    spin_pto(&line, &mut state, &mut wheels, drag, 1.0, c);
    let [engine, wheel] = cruise(&line, gear, drag, pto_gain(&p, c));
    eprintln!(
        "pto with converter: engine {} vs {engine}, wheel {} vs {wheel}",
        state.engine_speed, wheels[0].speed
    );
    assert!((state.engine_speed / engine - 1.0).abs() < 1e-6);
    assert!((wheels[0].speed / wheel - 1.0).abs() < 1e-6);
}

#[test]
fn pto_step_is_the_backward_euler_step_of_crank_and_shaft() {
    let p = pto_spec();
    let line = with_pto(driveline(DiffNode::axle(Differential::Open, 0, 1)), p);
    let wheels = [shaft(0.0, 1.0, 0.0); 2];
    let (dt, je, jp, load) = (0.01, curve(&line).inertia, 2.0, -40.0);
    let cases = [
        (1.0, 300.0, 85.0),
        (0.4, 250.0, 70.0),
        (1.0, 150.0, 80.0),
        (0.5, 400.0, 20.0),
        (1.5, 300.0, 84.0),
    ];
    for (engagement, start, spin) in cases {
        let mut state = DrivelineState::idling(&line.engine, Gear::Neutral, false);
        state.engine_speed = start;
        let drive = PtoDrive {
            engagement,
            shaft: shaft(spin, jp, load),
        };
        let crank = curve(&line).torque(start, 1.0);
        line.step(&mut state, 1.0, &wheels, Some(drive), dt, &mut [0.0; 2]);
        let engagement = engagement.min(1.0);
        let (k, r) = (engagement * p.stiffness, p.ratio);
        let eta = p.efficiency.powf((start - r * spin).signum());
        let a = [
            [je + dt * k, -dt * k * r],
            [-dt * r * eta * k, jp + dt * r * r * eta * k],
        ];
        let b = [
            dt * (crank - k * (start - r * spin)),
            dt * (r * eta * k * (start - r * spin) + load),
        ];
        let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        let de = (b[0] * a[1][1] - a[0][1] * b[1]) / det;
        let dp = (a[0][0] * b[1] - a[1][0] * b[0]) / det;
        let mut clutch = k * (start + de - r * (spin + dp));
        let mut end = start + de;
        let cap = engagement * p.capacity;
        if clutch.abs() > cap {
            clutch = cap.copysign(clutch);
            end = start + dt * (crank - clutch) / je;
        }
        eprintln!(
            "pto step from {start}: engine {} vs {end}, clutch {clutch}",
            state.engine_speed
        );
        assert!((state.engine_speed - end).abs() < 1e-9 * start);
        assert!((state.pto_torque - r * eta * clutch).abs() < 1e-9 * clutch.abs());
    }
}

#[test]
fn pto_holds_without_loss_and_loses_in_both_directions() {
    let p = pto_spec();
    let line = with_pto(driveline(DiffNode::axle(Differential::Open, 0, 1)), p);
    let wheels = [shaft(0.0, 1.0, 0.0); 2];
    let turn = |spin: Real, slip: Real| {
        let mut state = DrivelineState::idling(&line.engine, Gear::Neutral, false);
        state.engine_speed = p.ratio * spin + slip;
        let before = state.engine_speed;
        let drive = PtoDrive {
            engagement: 1.0,
            shaft: shaft(spin, 1e9, 0.0),
        };
        let (dt, crank) = (1e-6, curve(&line).torque(before, 1.0));
        let je = curve(&line).inertia;
        line.step(&mut state, 1.0, &wheels, Some(drive), dt, &mut [0.0; 2]);
        let taken = crank - je * (state.engine_speed - before) / dt;
        state.pto_torque / (p.ratio * taken)
    };
    for (spin, slip, share) in [
        (60.0, 5.0, p.efficiency),
        (60.0, -5.0, 1.0 / p.efficiency),
        (0.0, 5.0, 1.0),
    ] {
        let got = turn(spin, slip);
        assert!((got - share).abs() < 1e-6, "{got} for {share}");
    }
}

#[test]
fn pto_clutch_and_shaft_line_are_solved_as_one() {
    let stage = |kind, stiffness| ShaftStage {
        kind,
        efficiency: 0.97,
        inertia: 0.05,
        stiffness,
        damping: 5.0,
    };
    let shafts = ShaftLine::new(vec![
        stage(StageKind::Gear { ratio: 1.35 }, 1e6),
        stage(StageKind::Chain { ratio: 1.8 }, 2e4),
    ])
    .unwrap();
    let p = Pto {
        stiffness: 4000.0,
        capacity: 5000.0,
        ..pto_spec()
    };
    let line = with_pto(driveline(DiffNode::axle(Differential::Open, 0, 1)), p);
    let wheels = [shaft(0.0, 1.0, 0.0); 2];
    let mut state = DrivelineState::idling(&line.engine, Gear::Neutral, false);
    let mut turning = shafts.turning(state.engine_speed / p.ratio);
    let mut tool = shaft(turning[1].speed[1], 6.0, 0.0);
    let dt = 1.0 / 240.0;
    for _ in 0..240 * 20 {
        tool.load = -30.0 * tool.speed;
        let drive = PtoDrive {
            engagement: 1.0,
            shaft: shafts.as_shaft(&turning, &tool, dt),
        };
        line.step(&mut state, 1.0, &wheels, Some(drive), dt, &mut [0.0; 2]);
        let torque = shafts.step(&mut turning, state.pto_torque, &tool, dt);
        tool.speed += dt * (torque + tool.load) / tool.inertia;
        assert!(state.engine_speed.is_finite() && tool.speed.abs() < 1e3);
    }
    let whole = p.ratio * 1.35 * 1.8;
    let share = p.efficiency * 0.97 * 0.97;
    let gain = 1.0 / (1.0 / p.stiffness + whole * whole * share / 30.0);
    let engine = bisect(100.0, 600.0, |e| curve(&line).torque(e, 1.0) - gain * e);
    assert!((state.engine_speed / engine - 1.0).abs() < 1e-6);
    assert!((tool.speed / (whole * share * gain * engine / 30.0) - 1.0).abs() < 1e-6);
}

#[test]
fn idle_pto_leaves_the_engine_alone_and_bad_ptos_are_refused() {
    let plain = driveline(DiffNode::axle(Differential::Open, 0, 1));
    let line = with_pto(plain.clone(), pto_spec());
    let wheels = [shaft(5.0, 1.0, -3.0); 2];
    let drive = PtoDrive {
        engagement: 0.0,
        shaft: shaft(20.0, 2.0, -10.0),
    };
    let mut a = DrivelineState::idling(&line.engine, Gear::Forward(2), false);
    let mut b = a.clone();
    let (mut ta, mut tb) = ([0.0; 2], [0.0; 2]);
    for _ in 0..50 {
        line.step(&mut a, 0.6, &wheels, Some(drive), 1e-3, &mut ta);
        plain.step(&mut b, 0.6, &wheels, Some(drive), 1e-3, &mut tb);
    }
    assert_eq!((&a, ta), (&b, tb));
    assert_eq!(a.pto_torque, 0.0);
    assert!(line.validate(2).is_ok());
    for bad in [
        Pto {
            ratio: 0.0,
            ..pto_spec()
        },
        Pto {
            efficiency: 1.2,
            ..pto_spec()
        },
        Pto {
            stiffness: 0.0,
            ..pto_spec()
        },
        Pto {
            capacity: -1.0,
            ..pto_spec()
        },
    ] {
        assert!(with_pto(plain.clone(), bad).validate(2).is_err());
    }
}

fn hydro() -> Hydrostatic {
    Hydrostatic {
        pump: 28e-6 / std::f64::consts::TAU,
        motor: 28e-6 / std::f64::consts::TAU,
        leakage: 2.9e-12,
        compliance: 3.3e-13,
        relief: 3.5e7,
    }
}

fn hydrostatic(h: Hydrostatic) -> Driveline {
    Driveline {
        coupling: Coupling::Hydrostatic(h),
        ..driveline(DiffNode::axle(Differential::Open, 0, 1))
    }
}

#[test]
fn hydrostatic_loop_pressure_rises_at_its_leakage_time_constant() {
    let h = hydro();
    let mut line = hydrostatic(h);
    curve_mut(&mut line).inertia = 1e12;
    let mut state = DrivelineState::idling(&line.engine, Gear::Forward(1), false);
    state.engine_speed = 100.0;
    state.stroke = 0.1;
    let wheels = [shaft(0.0, 1e12, 0.0); 2];
    let dt = 1e-3;
    let settled = 0.1 * h.pump * 100.0 / h.leakage;
    let keep = h.compliance / (h.compliance + dt * h.leakage);
    for k in 1..=300 {
        line.step(&mut state, 1.0, &wheels, None, dt, &mut [0.0; 2]);
        let want = settled * (1.0 - keep.powi(k));
        assert!(
            (state.pressure / want - 1.0).abs() < 1e-9,
            "step {k}: {} vs {want}",
            state.pressure
        );
    }
    assert!(state.pressure > 0.9 * settled && settled < h.relief);
}

#[test]
fn held_hydrostatic_drive_takes_the_relief_torque() {
    let h = hydro();
    let line = hydrostatic(h);
    let gear = Gear::Forward(1);
    let mut state = DrivelineState::idling(&line.engine, gear, false);
    state.stroke = 1.0;
    let wheels = [shaft(0.0, 1e12, 0.0); 2];
    let mut torques = [0.0; 2];
    for _ in 0..10_000 {
        torques = [0.0; 2];
        line.step(&mut state, 1.0, &wheels, None, 1e-3, &mut torques);
    }
    let engine = bisect(350.0, 650.0, |e| {
        curve(&line).torque(e, 1.0) - h.pump * h.relief
    });
    // Gears that stand still lose nothing.
    let want = line.gearbox.ratio(gear) * h.motor * h.relief;
    let drive = torques[0] + torques[1];
    eprintln!(
        "hydrostatic stall: engine {} vs {engine}, drive {drive} vs {want}, pressure {}",
        state.engine_speed, state.pressure
    );
    assert_eq!(state.pressure, h.relief);
    assert!((state.engine_speed / engine - 1.0).abs() < 1e-9);
    assert!((drive / want - 1.0).abs() < 1e-12);
}

#[test]
fn hydrostatic_drives_to_the_balance_of_pump_motor_leakage_and_road_load() {
    let (h, drag, gear) = (hydro(), 20.0, Gear::Forward(1));
    for (stroke, pto) in [(0.6, None), (-0.6, None), (0.6, Some(pto_spec()))] {
        let mut line = hydrostatic(h);
        line.pto = pto;
        let mut state = DrivelineState::idling(&line.engine, gear, false);
        state.stroke = stroke;
        let mut wheels = [shaft(0.0, 1.0, 0.0); 2];
        let engagement = if pto.is_some() { 1.0 } else { 0.0 };
        spin_pto(&line, &mut state, &mut wheels, drag, engagement, 8.0);
        let (ratio, eta) = (line.gearbox.ratio(gear), line.gearbox.efficiency);
        let (pump, motor) = (stroke * h.pump, ratio * h.motor);
        let loop_gain = 1.0 / (h.leakage + eta * motor * motor / (2.0 * drag));
        let shaft_gain = pto.map_or(0.0, |p| pto_gain(&p, 8.0));
        let engine = bisect(100.0, 650.0, |e| {
            curve(&line).torque(e, 1.0) - (pump * pump * loop_gain + shaft_gain) * e
        });
        let pressure = pump * engine * loop_gain;
        let wheel = eta * motor * pressure / (2.0 * drag);
        eprintln!(
            "hydrostatic cruise at {stroke}: engine {} vs {engine}, wheel {} vs {wheel}, pressure {} vs {pressure}",
            state.engine_speed, wheels[0].speed, state.pressure
        );
        assert!((state.engine_speed / engine - 1.0).abs() < 1e-9);
        assert!((wheels[0].speed / wheel - 1.0).abs() < 1e-9);
        assert!((state.pressure / pressure - 1.0).abs() < 1e-9);
    }
}

#[test]
fn hydrostatic_is_validated_clamps_its_stroke_and_idles_in_neutral() {
    let line = hydrostatic(hydro());
    assert!(line.validate(2).is_ok());
    for bad in [
        Hydrostatic {
            pump: 0.0,
            ..hydro()
        },
        Hydrostatic {
            motor: -1.0,
            ..hydro()
        },
        Hydrostatic {
            leakage: -1e-12,
            ..hydro()
        },
        Hydrostatic {
            compliance: 0.0,
            ..hydro()
        },
        Hydrostatic {
            relief: Real::NAN,
            ..hydro()
        },
    ] {
        assert!(hydrostatic(bad).validate(2).is_err());
    }
    let wheels = [shaft(3.0, 1.0, -2.0); 2];
    let run = |gear: Gear, stroke: Real| {
        let mut state = DrivelineState::idling(&line.engine, gear, false);
        state.stroke = stroke;
        state.pressure = 1e6;
        let mut torques = [0.0; 2];
        for _ in 0..20 {
            line.step(&mut state, 0.7, &wheels, None, 1e-3, &mut torques);
        }
        (state.engine_speed, state.pressure, torques)
    };
    assert_eq!(run(Gear::Forward(1), 1.5), run(Gear::Forward(1), 1.0));
    assert_eq!(run(Gear::Forward(1), -2.0), run(Gear::Forward(1), -1.0));
    let (_, pressure, torques) = run(Gear::Neutral, 1.0);
    assert_eq!((pressure, torques), (0.0, [0.0; 2]));
}

#[cfg(feature = "electric")]
#[path = "electric_tests.rs"]
mod electric;

#[cfg(feature = "combustion")]
#[path = "combustion_tests.rs"]
mod combustion;

/// A heavy vehicle at full engine torque changes down against a load that would stop it at once.
/// Returns the lowest and the last road speed over the speed before, and the energy lost since
/// the change over the work of the engine.
fn change_down(coupling: Coupling, open: Real) -> [Real; 3] {
    let mut line = driveline(DiffNode::axle(Differential::Locked, 0, 1));
    line.engine = Engine {
        curve: TorqueCurve::new(vec![[0.0, 290.0], [400.0, 290.0]]).unwrap(),
        inertia: 1.0,
        idle: 80.0,
        redline: 400.0,
        drag: 0.0,
    }
    .into();
    line.coupling = coupling;
    line.gearbox.forward = vec![6.0, 5.0];
    line.gearbox.final_drive = 18.0;
    line.gearbox.efficiency = 1.0;
    let mut state = DrivelineState::idling(&line.engine, Gear::Forward(2), false);
    state.engine_speed = 180.0;
    let (inertia, load) = (1800.0, -0.5 * 270.0 * 90.0);
    let mut wheels = [shaft(2.0, inertia, load); 2];
    let dt = 1.0 / 960.0;
    let run = |state: &mut DrivelineState, wheels: &mut [WheelShaft; 2]| {
        let mut torques = [0.0; 2];
        line.step(state, 1.0, wheels, None, dt, &mut torques);
        let speeds = advance(&wheels[..], &torques, dt);
        for (w, speed) in wheels.iter_mut().zip(speeds) {
            w.speed = speed;
        }
    };
    for _ in 0..200 {
        run(&mut state, &mut wheels);
    }
    let before = wheels[0].speed;
    let stored = |s: &DrivelineState, w: &[WheelShaft; 2]| {
        0.5 * s.engine_speed.powi(2) + inertia * w[0].speed.powi(2)
    };
    let (mut lowest, mut lost, mut work) = (before, stored(&state, &wheels), 0.0);
    for i in 0..1920 {
        let away = (i as Real) * dt < open;
        state.gear = if away {
            Gear::Neutral
        } else {
            Gear::Forward(1)
        };
        let was = state.engine_speed;
        run(&mut state, &mut wheels);
        let turned = 0.5 * (was + state.engine_speed) * dt;
        work += state.engine_torque * turned;
        lost += state.engine_torque * turned + 2.0 * load * wheels[0].speed * dt;
        lowest = lowest.min(wheels[0].speed);
    }
    lost -= stored(&state, &wheels);
    [lowest / before, wheels[0].speed / before, lost / work]
}

#[test]
fn powershift_keeps_a_loaded_vehicle_moving_through_a_change_down() {
    let clutch = Clutch {
        stiffness: 400.0,
        capacity: 900.0,
        engage: [90.0, 130.0],
    };
    let shifted = change_down(
        Coupling::Powershift(Powershift {
            clutch,
            hold: 0.7,
            swap: 0.1,
            patience: 1.0,
        }),
        0.0,
    );
    let dry = change_down(Coupling::Clutch(clutch), 0.5);
    println!("powershift {shifted:?}, clutch open for half a second {dry:?}");
    assert!(shifted[0] > 0.6, "{shifted:?}");
    assert!(dry[0] < 0.0, "{dry:?}");
    assert!((0.0..0.2).contains(&shifted[2]), "{shifted:?}");
}

#[test]
fn powershift_drives_like_a_clutch_between_changes() {
    let clutch = Clutch {
        stiffness: 400.0,
        capacity: 900.0,
        engage: [90.0, 130.0],
    };
    let mut line = driveline(DiffNode::axle(Differential::Open, 0, 1));
    let run = |line: &Driveline| {
        let mut state = DrivelineState::idling(&line.engine, Gear::Forward(1), false);
        let mut wheels = [shaft(0.0, 60.0, -200.0); 2];
        for _ in 0..500 {
            let mut torques = [0.0; 2];
            line.step(&mut state, 0.8, &wheels, None, 2e-3, &mut torques);
            let speeds = advance(&wheels, &torques, 2e-3);
            wheels[0].speed = speeds[0];
            wheels[1].speed = speeds[1];
        }
        (state.engine_speed, wheels[0].speed)
    };
    line.coupling = Coupling::Clutch(clutch);
    let plain = run(&line);
    line.coupling = Coupling::Powershift(Powershift {
        clutch,
        hold: 0.7,
        swap: 0.1,
        patience: 1.0,
    });
    assert_eq!(plain, run(&line));
}

#[test]
fn geared_axle_turns_faster_and_passes_the_power_on() {
    const FASTER: Real = 1.3;
    let axle = |l, r| Box::new(DiffNode::axle(Differential::Locked, l, r));
    let diff = DiffNode::new(
        Differential::Locked,
        Output::Geared(FASTER, axle(0, 1)),
        Output::Diff(axle(2, 3)),
    );
    let mut wheels = [
        shaft(6.5, 3.0, -40.0),
        shaft(6.5, 3.0, -40.0),
        shaft(5.0, 5.0, -90.0),
        shaft(5.0, 5.0, -90.0),
    ];
    let dt = 1e-3;
    for _ in 0..200 {
        let carrier = diff.branch(&wheels);
        let mut torques = [0.0; 4];
        diff.distribute(500.0, &wheels, dt, &mut torques);
        let given: Real = wheels.iter().zip(torques).map(|(w, t)| w.speed * t).sum();
        assert!((given / (500.0 * carrier.speed) - 1.0).abs() < 1e-9);
        let speeds = advance(&wheels, &torques, dt);
        for (w, speed) in wheels.iter_mut().zip(speeds) {
            w.speed = speed;
        }
        assert!((wheels[0].speed / wheels[2].speed / FASTER - 1.0).abs() < 1e-9);
    }
    // Torque less loads, over the inertia seen by the carrier.
    let rate = (500.0 - 80.0 * FASTER - 180.0) / (6.0 * FASTER * FASTER + 10.0);
    assert!((wheels[2].speed - 5.0 - 0.2 * rate).abs() < 1e-9);
}
