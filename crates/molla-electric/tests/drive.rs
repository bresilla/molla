//! Energy of the whole drive in both directions, and the choice of its currents.

use molla_electric::*;

fn drive() -> ElectricDrive {
    let battery = Battery::new(Cell::energy_21700(), 160, 1).scattered(0.005, 0.02, 3);
    ElectricDrive::new(battery, Inverter::traction_60kw(), Motor::traction_60kw()).unwrap()
}

/// Everything that left the stores since the start, less everything that came back, J.
fn spent(state: &DriveState) -> f64 {
    let t = state.tally;
    t.driven - t.regained + t.inverter + t.copper + t.iron + t.drag + state.battery.tally.heat
}

#[test]
fn energy_adds_up_from_the_cells_to_the_shaft_and_back() {
    let drive = drive();
    let mut state = drive.resting(0.7, 298.15);
    let start = drive.stored(&state);
    let (mut speed, load) = (0.0_f64, 1.5);
    let dt = 1.0 / 480.0;
    for k in 0..(60.0 / dt) as usize {
        let pedal = (0.35 * dt * k as f64).sin();
        let step = drive.advance(&mut state, pedal, speed, dt);
        speed = (speed + dt * step.torque / load).max(0.0);
    }
    let (t, used) = (state.tally, start - drive.stored(&state));
    println!(
        "{t:?}\nbattery {:?}\nused {used:.3} J, spent {:.3} J",
        state.battery.tally,
        spent(&state)
    );
    assert!(t.driven > 1e5 && t.regained > 1e4 && state.battery.tally.taken > 1e4);
    assert!((used - spent(&state)).abs() < 1e-8 * t.driven);
    let b = state.battery.tally;
    assert!((t.supplied - b.given + b.taken).abs() < 1e-8 * b.given);
}

#[test]
fn a_brake_by_the_motor_fills_the_battery() {
    let drive = drive();
    let mut state = drive.resting(0.5, 298.15);
    let before = drive.battery.fraction(&state.battery);
    let energy = drive.stored(&state);
    let mut shaft = 0.0;
    for _ in 0..2000 {
        let step = drive.advance(&mut state, -0.03, Motor::from_rpm(4000.0), 1e-3);
        assert!(step.torque < 0.0);
        shaft -= step.torque * Motor::from_rpm(4000.0) * 1e-3;
    }
    let gained = drive.stored(&state) - energy;
    println!("shaft gave {shaft:.0} J, stores took {gained:.0} J");
    assert!(drive.battery.fraction(&state.battery) > before);
    assert!(gained > 0.6 * shaft && gained < shaft);
}

#[test]
fn the_link_voltage_stays_with_the_battery_at_full_load() {
    let drive = drive();
    let mut state = drive.resting(0.5, 298.15);
    // From full drive to full braking the voltage of the pack jumps by its resistance times the
    // change of its current, and the capacitor follows a step later.
    let [out, into] = drive.battery.cell.currents;
    let [quick, lag, _] = drive.battery.cell.resistances(&state.battery.cells[0]);
    let jump = 160.0 * (quick + lag) * (out + into);
    let mut worst = [0.0_f64; 2];
    for k in 0..4000 {
        let pedal = if k / 500 % 2 == 0 { 1.0 } else { -1.0 };
        drive.advance(&mut state, pedal, Motor::from_rpm(3500.0), 1e-3);
        let pack: f64 = state.battery.groups.iter().sum();
        let settled = usize::from(k % 500 >= 25);
        worst[settled] = worst[settled].max((state.link - pack).abs());
    }
    println!("worst gap {worst:.2?} V at a change and after it, jump of the pack {jump:.1} V");
    assert!(worst[0] < jump, "{worst:?}");
    // After five times the refill time 0.7 % of the jump is left.
    assert!(worst[1] < 0.01 * jump, "{worst:?}");
    // One string of cells gives 7.5 A at most: the battery decides, not the motor.
    let power = state.tally.driven / 2.0;
    println!("mean power on the shaft {power:.0} W");
    assert!(power < 7.5 * 680.0);
}

#[test]
fn the_currents_are_the_smallest_that_give_the_torque() {
    let motor = Motor::traction_60kw();
    let aim = Aim::new(&motor);
    let r = motor.resistance_at(373.15);
    let size = |v: [f64; 2]| v[0].hypot(v[1]);
    for (torque, rpm) in [
        (40.0, 1000.0),
        (150.0, 2000.0),
        (90.0, 5000.0),
        (-60.0, 6000.0),
        (20.0, 9000.0),
        (0.0, 12000.0),
    ] {
        let (speed, reach) = (Motor::from_rpm(rpm), Inverter::reach(650.0));
        let electrical = speed * motor.pairs as f64;
        let flux = aim.flux(&motor, torque, speed, reach, r);
        let chosen = size(motor.flux.current(flux));
        let made = motor.torque(flux);
        assert!((made - torque).abs() < 0.3, "{made} for {torque}");
        assert!(size(motor.voltage(flux, electrical, r)) < 1.0005 * reach);
        // Every other pair of currents with this torque within the voltage is larger.
        let mut least = f64::INFINITY;
        for k in 0..2000 {
            let along = -160.0 + 0.08 * k as f64;
            let (mut low, mut high) = (0.0, 250.0);
            for _ in 0..50 {
                let middle = 0.5 * (low + high);
                let flux = motor.flux.flux([along, middle]);
                if motor.torque(flux) < torque.abs() {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            let current = [along, high * torque.signum()];
            let flux = motor.flux.flux(current);
            if high < 249.0 && size(motor.voltage(flux, electrical, r)) <= reach {
                least = least.min(size(current));
            }
        }
        println!("{torque} N m at {rpm} rpm: {chosen:.2} A, by search {least:.2} A");
        assert!(chosen < 1.006 * least + 0.1 && chosen > 0.994 * least - 0.1);
    }
}

#[test]
fn a_short_step_and_a_long_one_agree() {
    let drive = drive();
    let run = |dt: f64| {
        let mut state = drive.resting(0.7, 298.15);
        let (mut speed, mut time) = (0.0, 0.0);
        while time < 8.0 {
            let step = drive.advance(&mut state, 0.02 + 0.01 * (time * 3.0_f64).sin(), speed, dt);
            speed += dt * step.torque / 0.1;
            time += dt;
        }
        (speed, state.tally.supplied)
    };
    let (fine, coarse) = (run(2e-4), run(1.0 / 240.0));
    println!("{fine:?} {coarse:?}");
    assert!((fine.0 / coarse.0 - 1.0).abs() < 0.01);
    assert!((fine.1 / coarse.1 - 1.0).abs() < 0.02);
}

#[test]
fn motor_and_friction_brakes_share_the_whole_braking_torque() {
    let mut drive = drive();
    // Enough cells side by side to take all that the motor can give.
    drive.battery = Battery::new(Cell::energy_21700(), 160, 14);
    let mut shares = Vec::new();
    for fraction in [0.3, 0.8, 1.0] {
        for speed in [-150.0, 5.0, 60.0, 250.0, 500.0] {
            for wanted in [20.0, 90.0, 400.0] {
                let mut state = drive.resting(fraction, 298.15);
                let mut braked = [0.0; 2];
                // The flux and the voltage of the link settle first.
                for _ in 0..60 {
                    let split = drive.split_braking(&state, speed, wanted);
                    let step = drive.advance(&mut state, split.pedal, speed, 1e-3);
                    braked = [-step.torque * speed.signum(), split.rest];
                }
                let sum = braked[0] + braked[1];
                assert!(
                    (sum / wanted - 1.0).abs() < 0.04,
                    "{fraction} full, {speed} rad/s, {wanted} N m: {braked:?}"
                );
                assert!(braked[1] >= 0.0);
                shares.push((fraction, speed, wanted, braked[0] / wanted));
            }
        }
    }
    let share = |fraction: f64, speed: f64, wanted: f64| {
        let same = |s: &&(f64, f64, f64, f64)| (s.0, s.1, s.2) == (fraction, speed, wanted);
        shares.iter().find(same).unwrap().3
    };
    // The motor does it all where it can, half of it at most beyond its strength, and nearly
    // nothing for a full battery.
    assert!(share(0.8, 250.0, 90.0) > 0.96);
    assert!(share(0.8, 250.0, 400.0) < 0.6);
    assert!(share(1.0, 250.0, 90.0) < 0.2);
}

#[test]
fn the_flux_follows_a_pedal_with_the_time_of_the_controller() {
    let mut drive = drive();
    drive.battery = Battery::new(Cell::energy_21700(), 160, 14);
    let mut state = drive.resting(0.7, 298.15);
    let start = state.flux[1];
    drive.advance(&mut state, 0.3, 50.0, drive.response);
    let early = state.flux[1] - start;
    drive.advance(&mut state, 0.3, 50.0, 0.1);
    let share = early / (state.flux[1] - start);
    println!("after {} s {share:.3} of the way", drive.response);
    // 1 - 1/e, and the aim moves by a few percent while the voltage of the battery settles.
    assert!((share - 0.632).abs() < 0.03, "{share}");
}

#[test]
fn a_sudden_pedal_counts_the_same_in_one_long_step() {
    // A caller at 30 Hz: the step is far longer than the flux needs to follow.
    let mut drive = drive();
    drive.battery = Battery::new(Cell::energy_21700(), 160, 14);
    let mean = |steps: usize| {
        let mut state = drive.resting(0.7, 298.15);
        let dt = 1.0 / 30.0 / steps as f64;
        let torque: f64 = (0..steps)
            .map(|_| drive.advance(&mut state, 0.5, 200.0, dt).torque)
            .sum();
        torque / steps as f64
    };
    let (fine, coarse) = (mean(1000), mean(1));
    println!("mean torque {fine:.3} N m in 1000 steps, {coarse:.3} N m in one");
    // One step without smaller ones inside would miss a tenth.
    assert!((coarse / fine - 1.0).abs() < 0.01);
}
