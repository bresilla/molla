//! A stack and a battery serve a changing load together.

use molla_fuelcell::*;

#[test]
fn the_stack_serves_the_mean_and_the_battery_the_peaks() {
    let stack = Stack::road(370);
    let split = Split::road(370);
    split.validate().unwrap();
    // A battery of 1.6 kWh without losses that takes and gives up to 80 kW.
    let whole = 1.6 * 3.6e6;
    let limits = [-80e3, 80e3];
    let mut charge = 0.6;
    let mut state = SplitState::default();
    let mut cells = stack.start(335.0);
    let dt = 0.05;
    let (mut asked, mut fastest) = (0.0_f64, 0.0_f64);
    let mut most = [0.0_f64; 2];
    let mut sums = [0.0; 3];
    for k in 0..2400 {
        // A minute: pull hard, cruise, brake, stand.
        let load = match (f64::from(k) * dt) % 60.0 {
            t if t < 8.0 => 75e3,
            t if t < 38.0 => 14e3,
            t if t < 45.0 => -45e3,
            _ => 1e3,
        };
        let power = split.ask(&mut state, load, charge, limits, dt);
        fastest = fastest.max((power - asked).abs() / dt);
        asked = power;
        let current = stack.demand(&cells, power);
        let net = stack.advance(&mut cells, current, dt);
        let s = split.share(load, net, limits);
        assert!((s.stack + s.battery + s.missing - s.refused - load).abs() < 1e-6);
        assert_eq!(
            (s.missing, s.refused),
            (0.0, 0.0),
            "second {}",
            f64::from(k) * dt
        );
        charge -= s.battery * dt / whole;
        most = [most[0].max(s.stack), most[1].max(s.battery)];
        sums = [
            sums[0] + load * dt,
            sums[1] + s.stack * dt,
            sums[2] + s.battery * dt,
        ];
    }
    println!(
        "charge {charge:.3}; most from the stack {:.1} kW, from the battery {:.1} kW; load {:.0} kJ, stack {:.0} kJ",
        1e-3 * most[0],
        1e-3 * most[1],
        1e-3 * sums[0],
        1e-3 * sums[1]
    );
    assert!(fastest <= split.rate * (1.0 + 1e-9));
    // The hydrogen, not the battery, pays for the trip.
    assert!((charge - 0.6).abs() < 0.15);
    // The stack stays below the highest load by half, the battery fills the gap.
    assert!(most[0] < 0.5 * 75e3 && most[1] > 0.5 * 75e3);
    assert!((sums[0] - sums[1] - sums[2]).abs() < 1e-3);
}

#[test]
fn an_empty_battery_leaves_the_load_to_the_stack_and_a_full_one_to_the_brakes() {
    let split = Split::road(370);
    let mut state = SplitState::default();
    let none = [-60e3, 0.0];
    for _ in 0..2000 {
        split.ask(&mut state, 50e3, 0.6, none, 0.01);
    }
    assert!(state.stack >= 50e3 - 1.0, "{}", state.stack);
    let s = split.share(70e3, 50e3, none);
    assert_eq!((s.missing, s.battery), (20e3, 0.0));
    let full = [0.0, 60e3];
    let s = split.share(-30e3, 2e3, full);
    assert_eq!((s.battery, s.refused), (0.0, 32e3));
}
