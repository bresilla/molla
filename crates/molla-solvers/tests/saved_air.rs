//! Air that is saved, restored and carried on is the same to the last bit as air that goes on.

use molla_math::Vec3;
use molla_solvers::airflow::{AirConfig, AirForces, AirState, Grid, RotorDisk};

fn air(cells: [usize; 3]) -> (AirState, AirForces) {
    let grid = Grid::new(cells, 0.1, Vec3::ZERO).unwrap();
    let mut config = AirConfig::new(grid);
    config.gust_strength = 0.3;
    config.turbulence_strength = 0.2;
    (AirState::new(config).unwrap(), AirForces::new(grid))
}

/// Every other call gathers forces, the next one also moves the air, as a fan does that steps
/// slower than its bodies. The background wind changes on the way.
fn run(state: &mut AirState, forces: &mut AirForces, steps: std::ops::Range<usize>) {
    for i in steps {
        let disk = RotorDisk {
            center: Vec3::new(0.6, 0.6, 0.6),
            axis: -Vec3::X,
            radius: 0.25,
            thrust: 2.0 + (0.1 * i as f64).sin(),
            air_torque: -0.05,
        };
        forces.add_rotor(disk).unwrap();
        if i == 30 {
            state.set_background(Vec3::new(0.5, 0.0, 0.2), 0.4).unwrap();
        }
        if i % 2 == 1 {
            state.step(0.01, forces).unwrap();
            forces.clear();
        }
    }
}

#[test]
fn restored_air_goes_on_bit_for_bit() {
    // Saved with forces gathered, right after a change of the wind, and after a step.
    for at in [11, 31, 40] {
        let (mut state, mut forces) = air([16, 12, 12]);
        run(&mut state, &mut forces, 0..at);
        let saved = (state.save(), forces.save());
        let kept = format!("{state:?} {forces:?}");
        run(&mut state, &mut forces, at..80);
        let (mut again, mut its) = air([16, 12, 12]);
        again.restore(&saved.0).unwrap();
        its.restore(&saved.1).unwrap();
        assert_eq!((again.save(), its.save()), saved);
        // All of the states themselves: a value that neither side of the saving knows is missed otherwise.
        assert!(format!("{again:?} {its:?}") == kept, "saved at {at}");
        run(&mut again, &mut its, at..80);
        assert_eq!(again.save(), state.save(), "saved at {at}");
        assert!(
            format!("{again:?} {its:?}") == format!("{state:?} {forces:?}"),
            "saved at {at}"
        );
        let place = Vec3::new(0.9, 0.55, 0.62);
        let speeds = [&again, &state].map(|air| air.velocity_at(place).unwrap());
        assert!(speeds[0].length() > 0.1);
        assert_eq!(speeds[0], speeds[1]);
    }
}

#[test]
fn air_of_another_size_is_refused() {
    let (state, forces) = air([16, 12, 12]);
    let (mut other, mut its) = air([16, 12, 11]);
    assert!(other.restore(&state.save()).is_err());
    assert!(its.restore(&forces.save()).is_err());
    let (mut same, _) = air([16, 12, 12]);
    let bytes = state.save();
    assert!(same.restore(&bytes[..bytes.len() - 8]).is_err());
    assert!(same.restore(&bytes).is_ok());
}
