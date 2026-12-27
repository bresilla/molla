use molla_electric::{
    Battery, Cell, ElectricDrive, Inverter, Line, Machine, MachineState, Motor, Supply,
};

fn line(parallel: usize) -> Line {
    Line::new(Battery::new(Cell::energy_21700(), 160, parallel)).unwrap()
}

fn machine() -> Machine {
    Machine::new(Inverter::traction_60kw(), Motor::traction_60kw()).unwrap()
}

/// Losses and shaft work of a machine less the energy it drew and kept in its field, J.
fn open_books(machine: &Machine, state: &MachineState) -> f64 {
    let t = state.tally;
    let field = |flux| machine.motor.field_energy(flux);
    let kept = field(state.flux) - field(machine.resting(298.15).flux);
    t.driven - t.regained + t.inverter + t.copper + t.iron + t.drag + kept - t.supplied
}

#[test]
fn a_generator_and_a_motor_share_a_battery_and_every_joule_is_booked() {
    let (line, machine) = (line(4), machine());
    let mut state = line.resting(0.5, 298.15);
    let start = line.battery.stored(&state.battery);
    let mut both = [machine.resting(298.15), machine.resting(298.15)];
    let (dt, source) = (1.0 / 240.0, 3.0e3);
    let (mut held, mut returned, mut last) = (0.0, 0.0, 480);
    for i in 0..960 {
        // In the second half the generator stands still.
        let turning = if i < 480 { 190.0 } else { 0.0 };
        let mut drawn = -source;
        let mut powers = [0.0; 2];
        for (k, (pedal, speed)) in [(-0.2, turning), (0.15, 150.0)].into_iter().enumerate() {
            let supply = line.supply(&state, drawn, dt);
            powers[k] = machine
                .advance(&mut both[k], supply, pedal, speed, dt)
                .power;
            drawn += powers[k];
        }
        let step = line.step(&mut state, &[source], &powers, dt);
        let sum = step.sources + step.battery.power + step.missing - step.refused;
        assert!((sum - step.loads).abs() < 1e-6 * source);
        assert!(step.missing.max(step.refused) < 1e-6 * source, "{step:?}");
        // Once stopped, the generator can give back only what its field held.
        if i < 480 {
            assert!(powers[0] < 0.0, "{i}: the generator feeds the line");
            held = machine.motor.field_energy(both[0].flux);
        } else if powers[0] < 0.0 {
            returned -= powers[0] * dt;
            last = i;
        }
    }
    println!("field {held:.3} J, returned {returned:.3} J, last at step {last}");
    assert!(
        returned <= held && last < 720,
        "{returned} of {held} J, {last}"
    );
    let tally = state.tally;
    let gone = start - line.battery.stored(&state.battery);
    let heat = state.battery.tally.heat;
    // The cells keep a little in their lags, which count as heat only later.
    let off = (gone - heat - tally.battery).abs() / tally.sources;
    println!("battery {:.1} J, off {off:.2e}", tally.battery);
    assert!(off < 1e-6);
    for one in &both {
        let off = open_books(&machine, one).abs() / one.tally.supplied.abs();
        assert!(off < 1e-9, "{off:.2e}");
    }
}

#[test]
fn an_empty_battery_leaves_power_missing_and_a_full_one_refuses_it() {
    let line = line(1);
    let dt = 0.01;
    let mut empty = line.resting(0.0, 298.15);
    let step = line.step(&mut empty, &[1.0e3], &[5.0e3], dt);
    assert!(
        (step.missing - 4.0e3).abs() < 1.0 && step.refused == 0.0,
        "{step:?}"
    );
    let mut full = line.resting(1.0, 298.15);
    let step = line.step(&mut full, &[5.0e3], &[1.0e3], dt);
    assert!(
        (step.refused - 4.0e3).abs() < 1.0 && step.missing == 0.0,
        "{step:?}"
    );
}

#[test]
fn a_machine_asked_through_the_line_stays_inside_what_the_battery_can_do() {
    let (line, machine) = (line(1), machine());
    let mut state = line.resting(0.5, 298.15);
    let mut motor = machine.resting(298.15);
    let (dt, other) = (1.0 / 240.0, 4.0e3);
    for i in 0..480 {
        let supply = line.supply(&state, other, dt);
        let power = machine.advance(&mut motor, supply, 1.0, 300.0, dt).power;
        let step = line.step(&mut state, &[], &[other, power], dt);
        // While the current builds up the losses run ahead of the torque.
        if i > 10 {
            assert!(step.missing < 0.01 * step.loads, "{i}: {step:?}");
        }
    }
}

#[test]
fn a_machine_does_what_the_drive_with_its_own_battery_does() {
    let machine = machine();
    let battery = Battery::new(Cell::energy_21700(), 160, 14);
    let drive = ElectricDrive::new(battery, machine.inverter, machine.motor).unwrap();
    let mut own = drive.resting(0.6, 298.15);
    let mut alone = machine.resting(298.15);
    for pedal in [0.4, -0.4] {
        let (mut left, mut right) = (0.0, 0.0);
        for _ in 0..100 {
            let supply = Supply {
                voltage: own.link,
                power: drive.battery.limits(&own.battery, 1e-3).power,
            };
            right += machine
                .advance(&mut alone, supply, pedal, 250.0, 1e-3)
                .torque;
            left += drive.advance(&mut own, pedal, 250.0, 1e-3).torque;
        }
        assert!((left / right - 1.0).abs() < 1e-3, "{left} {right}");
    }
}
