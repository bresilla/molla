//! Driveline turned by an electric motor with its battery, in both directions.

use super::*;
use molla_electric::{Battery, Cell, ElectricDrive, Inverter, Line, Machine, Motor};

fn car() -> Driveline {
    let battery = Battery::new(Cell::energy_21700(), 160, 1);
    let drive = ElectricDrive::new(battery, Inverter::traction_60kw(), Motor::traction_60kw());
    Driveline {
        engine: drive.unwrap().into(),
        coupling: Coupling::Clutch(Clutch {
            stiffness: 200.0,
            capacity: 1000.0,
            engage: [-2.0, -1.0],
        }),
        gearbox: Gearbox {
            forward: vec![8.0],
            reverse: 8.0,
            final_drive: 1.0,
            efficiency: 0.96,
            shift_up: 2000.0,
            shift_down: 1.0,
            shift_time: 1.0,
        },
        ..driveline(DiffNode::axle(Differential::Open, 0, 1))
    }
}

/// Work since the start, J: at the crank, taken by the coupling at both its sides, and at the
/// wheels.
#[derive(Default, Debug)]
struct Work {
    motor: Real,
    crank: Real,
    input: Real,
    wheels: Real,
}

/// Drives a flywheel in place of the car up and brakes it by the motor.
fn up_and_down(line: &Driveline, throttle: impl Fn(Real) -> Real, seconds: Real) -> (Work, Real) {
    let mut state = DrivelineState::idling(&line.engine, Gear::Forward(1), false);
    let dt = 1.0 / 960.0;
    let mut work = Work::default();
    let mut speed = 0.0;
    let mut fastest: Real = 0.0;
    for k in 0..(seconds / dt) as usize {
        let wheel = WheelShaft {
            speed,
            inertia: 6.0,
            load: 0.0,
        };
        let mut torques = [0.0; 2];
        let was = state.engine_speed;
        line.step(
            &mut state,
            throttle(k as Real * dt),
            &[wheel; 2],
            None,
            dt,
            &mut torques,
        );
        let next = speed + dt * torques[0] / wheel.inertia;
        let (crank, wheels) = (0.5 * (was + state.engine_speed), 0.5 * (speed + next));
        work.motor += dt * state.engine_torque * crank;
        work.crank += dt * state.clutch_torque * crank;
        work.input += dt * state.clutch_torque * line.gearbox.ratio(state.gear) * wheels;
        work.wheels += dt * 2.0 * torques[0] * wheels;
        speed = next;
        fastest = fastest.max(speed);
    }
    let kept = 6.0 * speed * speed;
    assert!(
        (work.wheels - kept).abs() < 1e-6 * fastest.powi(2),
        "{work:?} {kept}"
    );
    (work, fastest)
}

#[test]
fn gears_lose_energy_when_driving_and_when_braking() {
    let line = car();
    line.validate(2).unwrap();
    let (up, fastest) = up_and_down(&line, |_| 0.05, 3.0);
    println!("up {up:?}, {fastest:.1} rad/s");
    assert!((up.wheels / up.input - 0.96).abs() < 1e-3);
    let (both, _) = up_and_down(&line, |t| if t < 3.0 { 0.05 } else { -0.05 }, 5.0);
    let back = [up.wheels - both.wheels, up.input - both.input];
    println!("back at the wheels and at the coupling {back:?}");
    assert!(back[0] > 1000.0);
    assert!((back[1] / back[0] - 0.96).abs() < 2e-3);
}

#[test]
fn braking_by_the_motor_charges_the_battery_of_a_driveline() {
    let line = car();
    let mut state = DrivelineState::idling(&line.engine, Gear::Forward(1), false);
    let wheels = [shaft(50.0, 1e4, 0.0); 2];
    state.engine_speed = 400.0;
    let mut torques = [0.0; 2];
    let charge = |state: &DrivelineState| {
        let cells = &state.engine.electric().unwrap().battery.cells;
        cells.iter().map(|c| c.charge).sum::<Real>()
    };
    let before = charge(&state);
    for _ in 0..500 {
        torques = [0.0; 2];
        line.step(&mut state, -0.05, &wheels, None, 1e-3, &mut torques);
    }
    println!("wheel torque {:.1} N m", torques[0]);
    assert!(torques[0] < -10.0);
    assert!(charge(&state) > before);
}

#[test]
fn a_motor_starts_from_rest_and_runs_backwards() {
    let line = car();
    let mut state = DrivelineState::idling(&line.engine, Gear::Forward(1), false);
    let mut speed = -5.0;
    let mut lowest: Real = 0.0;
    for _ in 0..2000 {
        let mut torques = [0.0; 2];
        line.step(
            &mut state,
            0.05,
            &[shaft(speed, 6.0, 0.0); 2],
            None,
            1e-3,
            &mut torques,
        );
        speed += 1e-3 * torques[0] / 6.0;
        lowest = lowest.min(state.engine_speed);
    }
    assert!(lowest < -30.0, "{lowest}");
    assert!((state.engine_speed / (8.0 * speed) - 1.0).abs() < 0.05 && speed > 1.0);
}

/// A source of 10 kW, a battery and the motor of a driveline on one line.
#[test]
fn a_motor_on_a_shared_line_draws_what_the_line_books() {
    let shared = Line::new(Battery::new(Cell::energy_21700(), 160, 14)).unwrap();
    let mut grid = shared.resting(0.6, 298.15);
    let motor = Machine::new(Inverter::traction_60kw(), Motor::traction_60kw()).unwrap();
    let vehicle = Driveline {
        engine: motor.into(),
        ..car()
    };
    vehicle.validate(2).unwrap();
    let mut state = DrivelineState::idling(&vehicle.engine, Gear::Forward(1), false);
    let (dt, source) = (1.0 / 240.0, 1e4);
    let (mut speed, mut drawn) = (0.0, 0.0);
    let mut backwards: Real = 0.0;
    let mut booked = [0.0; 2];
    for k in 0..960 {
        let supply = shared.supply(&grid, -source, dt);
        state.engine.machine_mut().unwrap().supply = supply;
        let pedal = if k < 480 { 0.4 } else { -0.4 };
        let wheel = WheelShaft {
            speed,
            inertia: 6.0,
            load: 0.0,
        };
        let mut torques = [0.0; 2];
        vehicle.step(&mut state, pedal, &[wheel; 2], None, dt, &mut torques);
        speed += dt * torques[0] / wheel.inertia;
        let tally = state.engine.machine().unwrap().machine.tally;
        let power = (tally.supplied - drawn) / dt;
        drawn = tally.supplied;
        backwards = backwards.min(power);
        let step = shared.step(&mut grid, &[source], &[power], dt);
        let gap = step.sources + step.battery.power + step.missing - step.refused - power;
        assert!(gap.abs() < 1e-6, "{gap}");
        booked[0] += dt * step.missing;
        booked[1] += dt * step.refused;
    }
    let work = state.engine.machine().unwrap().machine.tally;
    println!("drawn {drawn:.1} J, strongest braking {backwards:.0} W, {work:?}, {booked:?}");
    assert!(backwards < -5e3, "{backwards}");
    assert!((grid.tally.loads - drawn).abs() < 1e-6 * drawn.abs());
    // What the motor drew went to the shaft, into its field or is one of its losses.
    let end = state.engine.machine().unwrap().machine.flux;
    let motor = &vehicle.engine.machine().unwrap().motor;
    let field = motor.field_energy(end) - motor.field_energy([motor.flux.magnets, 0.0]);
    let spent = work.driven - work.regained + work.inverter + work.copper + work.iron + work.drag;
    assert!(
        (spent + field - drawn).abs() < 1e-6 * drawn,
        "{spent} {field} {drawn}"
    );
    assert!(booked[0] < 1.0 && booked[1] < 1.0, "{booked:?}");
}
