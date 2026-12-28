//! A run that is saved, restored and carried on is the same to the last bit as one that goes on.

use molla_electric::*;

const DT: f64 = 1.0 / 300.0;
const STEPS: usize = 1500;

fn battery(series: usize, parallel: usize) -> Battery {
    Battery::new(Cell::energy_21700(), series, parallel).scattered(0.005, 0.02, 3)
}

fn drive(series: usize, parallel: usize) -> ElectricDrive {
    let battery = battery(series, parallel);
    ElectricDrive::new(battery, Inverter::traction_60kw(), Motor::traction_60kw()).unwrap()
}

/// Pedal and speed of a shaft that is driven and braked in turn.
fn way(i: usize) -> (f64, f64) {
    let t = i as f64 * DT;
    ((2.1 * t).sin(), 150.0 + 140.0 * (0.9 * t).sin())
}

#[test]
fn a_restored_drive_goes_on_bit_for_bit() {
    let drive = drive(80, 2);
    let mut state = drive.resting(0.6, 298.15);
    let mut saved = Vec::new();
    let mut torques = Vec::new();
    for i in 0..STEPS {
        if i % 300 == 17 {
            saved.push((i, state.clone()));
        }
        let (pedal, speed) = way(i);
        let torque = drive.advance(&mut state, pedal, speed, DT).torque;
        torques.push(torque.to_bits());
    }
    assert_eq!(saved.len(), 5);
    let end = state;
    for (from, kept) in saved {
        // The states themselves: a value that neither side of the saving knows is missed otherwise.
        let mut state = drive.restore(&kept.save()).unwrap();
        assert_eq!(state, kept, "saved at {from}");
        for (i, torque) in torques.iter().enumerate().skip(from) {
            let (pedal, speed) = way(i);
            let found = drive.advance(&mut state, pedal, speed, DT).torque;
            assert_eq!(found.to_bits(), *torque, "saved at {from}, step {i}");
        }
        assert_eq!(state, end, "saved at {from}");
    }
}

#[test]
fn a_restored_line_and_machine_go_on_bit_for_bit() {
    let line = Line::new(battery(160, 2)).unwrap();
    let machine = Machine::new(Inverter::traction_60kw(), Motor::traction_60kw()).unwrap();
    let run =
        |line_state: &mut LineState, own: &mut MachineState, steps: std::ops::Range<usize>| {
            for i in steps {
                let (pedal, speed) = way(i);
                let supply = line.supply(line_state, -2.0e3, DT);
                let power = machine.advance(own, supply, 0.3 * pedal, speed, DT).power;
                line.step(line_state, &[2.0e3], &[power], DT);
            }
        };
    let (mut state, mut own) = (line.resting(0.6, 298.15), machine.resting(298.15));
    run(&mut state, &mut own, 0..600);
    let kept = (state.clone(), own);
    run(&mut state, &mut own, 600..STEPS);
    let mut again = line.restore(&kept.0.save()).unwrap();
    let mut its = machine.restore(&kept.1.save()).unwrap();
    assert_eq!((again.clone(), its), kept);
    run(&mut again, &mut its, 600..STEPS);
    assert_eq!((again, its), (state, own));
}

#[test]
fn a_battery_comes_back_and_a_state_that_does_not_fit_is_refused() {
    let own = battery(4, 2);
    let mut state = own.resting(0.8, 298.15);
    for _ in 0..100 {
        own.step(&mut state, Demand::Power(40.0), DT);
    }
    let bytes = state.save();
    assert_eq!(own.restore(&bytes).unwrap(), state);
    // Other numbers of cells, the same number in other groups, and too few or too many bytes.
    for other in [battery(4, 1), battery(5, 2), battery(2, 4), battery(8, 1)] {
        assert!(other.restore(&bytes).is_err());
    }
    assert!(own.restore(&bytes[..bytes.len() - 1]).is_err());
    let longer = [bytes.as_slice(), &[0]].concat();
    assert!(own.restore(&longer).is_err());
    let drive = drive(80, 2);
    let bytes = drive.resting(0.5, 298.15).save();
    assert!(drive.restore(&bytes).is_ok());
    assert!(self::drive(80, 1).restore(&bytes).is_err());
}
