use super::*;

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
        engine: engine(250.0),
        clutch: Clutch {
            stiffness: 50.0,
            capacity: 400.0,
            engage: [90.0, 160.0],
        },
        gearbox: gearbox(),
        diff,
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
            line.step(&mut state, 0.0, &wheels, 1e-3, &mut torques);
        }
        assert_eq!(torques, [0.0, 0.0]);
        let idle = line.engine.idle;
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
    line.engine.curve = TorqueCurve::new(vec![[0.0, 0.0]]).unwrap();
    line.engine.drag = 0.0;
    line.engine.idle = 1e-3;
    line.engine.redline = 1e4;
    line.clutch = Clutch {
        stiffness: 1e9,
        capacity: 1e9,
        engage: [-2.0, -1.0],
    };
    line.gearbox.efficiency = 1.0;
    let dt = 0.05;
    let mut state = DrivelineState::idling(&line.engine, Gear::Forward(1), false);
    state.engine_speed = 300.0;
    let mut wheels = [shaft(0.0, 1.5, 0.0); 2];
    let ratio = line.gearbox.ratio(Gear::Forward(1));
    let carrier_inertia = 3.0;
    let momentum = line.engine.inertia * state.engine_speed;
    let locked = momentum / (line.engine.inertia * ratio + carrier_inertia / ratio);
    for _ in 0..20 {
        let mut torques = [0.0; 2];
        line.step(&mut state, 0.0, &wheels, dt, &mut torques);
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
        line.step(&mut state, 1.0, &wheels, dt, &mut torques);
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
        peak_engine < line.engine.redline * 1.02,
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
        line.step(&mut state, 0.0, &wheels, dt, &mut torques);
    }
    assert_eq!(state.gear, Gear::Forward(3));
}
