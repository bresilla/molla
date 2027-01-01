//! Books of charge and energy of a pack, its limits, and the way cells share a load.

use molla_electric::*;

const WARM: f64 = 298.15;

fn pack(series: usize, parallel: usize) -> Battery {
    let mut battery = Battery::new(Cell::energy_21700(), series, parallel).scattered(0.02, 0.05, 7);
    battery.cooling.neighbours = 0.3;
    battery.validate().unwrap();
    battery
}

/// Power that swings between discharging and charging, W for each cell.
fn swinging(t: f64) -> f64 {
    8.0 + 14.0 * (0.021 * t).sin() - 9.0 * (0.13 * t).cos()
}

#[test]
fn charge_and_energy_of_every_cell_add_up() {
    let battery = pack(6, 4);
    let mut state = battery.resting(0.7, WARM);
    let start = state.clone();
    let (mut through, mut carried) = (0.0, vec![0.0; battery.count()]);
    let dt = 0.25;
    for k in 0..6000 {
        let demand = Demand::Power(24.0 * swinging(dt * k as f64));
        let step = battery.step(&mut state, demand, dt);
        assert!((step.power - 24.0 * swinging(dt * k as f64)).abs() < 1e-6 || step.limited);
        through += step.current * dt;
        for (sum, current) in carried.iter_mut().zip(&state.currents) {
            *sum += current * dt;
        }
        for group in state.currents.chunks(4) {
            assert!((group.iter().sum::<f64>() - step.current).abs() < 1e-9);
        }
    }
    let charge = |s: &BatteryState| s.cells.iter().map(|c| c.charge).sum::<f64>();
    let gone = charge(&start) - charge(&state);
    println!("charge gone {gone:.6} C, carried {:.6} C", 6.0 * through);
    assert!((gone - 6.0 * through).abs() < 1e-9 * charge(&start));
    for ((a, b), sum) in start.cells.iter().zip(&state.cells).zip(&carried) {
        assert!((a.charge - b.charge - sum).abs() < 1e-9 * a.charge);
    }
    let t = state.tally;
    let used = battery.stored(&start) - battery.stored(&state);
    println!("{t:?}");
    assert!((used / t.chemical - 1.0).abs() < 1e-10);
    assert!((t.chemical - t.given + t.taken - t.heat).abs() < 1e-9 * t.given);
    let warmth: f64 = (state.cells.iter())
        .map(|c| battery.cell.heat_capacity * (c.temperature - WARM))
        .sum();
    assert!((warmth - t.heat + t.cooled).abs() < 1e-9 * t.heat);
    assert!(t.taken > 0.0 && t.heat > 0.0 && t.cooled > 0.0);
}

#[test]
fn the_length_of_a_step_does_not_matter() {
    let battery = pack(3, 2);
    let run = |dt: f64| {
        let mut state = battery.resting(0.8, WARM);
        for _ in 0..(1200.0 / dt) as usize {
            battery.step(&mut state, Demand::Current(9.0), dt);
        }
        let voltage: f64 = state.groups.iter().sum();
        (voltage, battery.temperatures(&state)[2], state.tally.heat)
    };
    let (fine, coarse) = (run(0.1), run(10.0));
    println!("0.1 s {fine:?}, 10 s {coarse:?}");
    assert!((fine.0 / coarse.0 - 1.0).abs() < 1e-3);
    assert!((fine.1 - coarse.1).abs() < 0.05);
    assert!((fine.2 / coarse.2 - 1.0).abs() < 5e-3);
}

#[test]
fn a_long_step_books_the_heat_of_lags_that_still_grow() {
    // 20 s after rest the quick lag has settled and the slow one has hardly begun.
    let battery = Battery::new(Cell::energy_21700(), 1, 1);
    let heat = |dt: f64| {
        let mut state = battery.resting(0.8, WARM);
        for _ in 0..(20.0 / dt) as usize {
            battery.step(&mut state, Demand::Current(5.0), dt);
        }
        state.tally.heat
    };
    let (fine, coarse) = (heat(0.05), heat(10.0));
    println!("heat in steps of 0.05 s {fine:.4} J, of 10 s {coarse:.4} J");
    assert!((coarse / fine - 1.0).abs() < 5e-3);
}

#[test]
fn no_cell_leaves_its_limits() {
    let battery = pack(5, 3);
    let [low, high] = battery.cell.window;
    let [out, into] = battery.cell.currents;
    for sign in [1.0, -1.0] {
        let mut state = battery.resting(0.5, WARM);
        let mut hit = [false; 2];
        for _ in 0..12000 {
            let before = battery.limits(&state, 1.0);
            let step = battery.step(&mut state, Demand::Power(sign * 1e5), 1.0);
            let end = before.power[if sign > 0.0 { 1 } else { 0 }];
            assert!(step.limited && (step.power - end).abs() < 0.02 * end.abs() + 0.5);
            for i in state.currents.iter() {
                assert!(*i < out * 1.001 && *i > -into * 1.001, "{i}");
            }
            for i in 0..battery.count() {
                let left = battery.cell_fraction(&state, i);
                assert!((-1e-4..1.0001).contains(&left), "{left}");
            }
            for v in &state.groups {
                assert!(*v > low - 0.003 && *v < high + 0.003, "{v}");
            }
            hit[0] |= state
                .currents
                .iter()
                .any(|i| i.abs() > 0.98 * out.min(into));
            hit[1] |= state
                .groups
                .iter()
                .any(|v| *v < low + 0.005 || *v > high - 0.005);
        }
        assert_eq!(hit, [true; 2]);
        let left = battery.fraction(&state);
        println!("after {sign}: {left:.3}");
        assert!(if sign > 0.0 { left < 0.06 } else { left > 0.95 });
    }
}

#[test]
fn cells_stay_between_empty_and_full_however_hard_they_are_driven() {
    // 1000 A and 100 kW are far beyond what 15 cells can do.
    for warmth in [263.15, WARM, 313.15] {
        for demand in [
            Demand::Current(1e3),
            Demand::Current(-1e3),
            Demand::Power(1e5),
            Demand::Power(-1e5),
        ] {
            for dt in [0.1, 5.0] {
                let battery = pack(5, 3);
                let mut state = battery.resting(0.5, warmth);
                let mut ends = [1.0_f64, 0.0_f64];
                for _ in 0..(20_000.0 / dt) as usize {
                    battery.step(&mut state, demand, dt);
                    for i in 0..battery.count() {
                        let left = battery.cell_fraction(&state, i);
                        ends = [ends[0].min(left), ends[1].max(left)];
                    }
                }
                let hard = format!("at {warmth} K, {demand:?}, steps of {dt} s");
                println!(
                    "{warmth} K, {demand:?}, {dt} s: from {:.5} to {:.5}",
                    ends[0], ends[1]
                );
                assert!(ends[0] > -1e-4 && ends[1] < 1.0001, "{hard}");
                let given = matches!(demand, Demand::Current(v) | Demand::Power(v) if v > 0.0);
                assert!(if given { ends[0] < 0.1 } else { ends[1] > 0.9 }, "{hard}");
            }
        }
    }
}

#[test]
fn hot_cells_give_less_and_then_nothing() {
    let battery = Battery::new(Cell::energy_21700(), 4, 2);
    let most = |t: f64| battery.limits(&battery.resting(0.6, t), 0.1).current;
    let [from, to] = battery.derating;
    let full = 2.0 * battery.cell.currents[0];
    assert!((most(from)[1] - full).abs() < 1e-6 * full);
    assert!((most(0.5 * (from + to))[1] - 0.5 * full).abs() < 1e-6 * full);
    assert_eq!(most(to + 1.0), [0.0, 0.0]);
}

#[test]
fn a_weak_cell_takes_less_current_and_its_neighbours_more() {
    let mut battery = Battery::new(Cell::energy_21700(), 2, 4);
    battery.marks = vec![Mark::EQUAL; 8];
    battery.marks[1].resistance = 2.0;
    let mut state = battery.resting(0.6, WARM);
    battery.step(&mut state, Demand::Current(20.0), 1e-3);
    let i = &state.currents;
    // Half the conductance of a neighbour: a seventh of the current instead of a quarter.
    println!("{i:?}");
    assert!((i[1] - 20.0 / 7.0).abs() < 1e-3 && (i[0] - 40.0 / 7.0).abs() < 1e-3);
    assert!((i[5] - 5.0).abs() < 1e-3);
    // In a group of one the weak cell carries everything and gets hotter.
    let mut row = Battery::new(Cell::energy_21700(), 4, 1);
    row.marks = vec![Mark::EQUAL; 4];
    row.marks[2].resistance = 2.0;
    let mut state = row.resting(0.8, WARM);
    for _ in 0..600 {
        row.step(&mut state, Demand::Current(6.0), 1.0);
    }
    let rise = |i: usize| state.cells[i].temperature - WARM;
    println!("rise {:.2} K, weak {:.2} K", rise(0), rise(2));
    // The warmth lowers the resistance of the hot cell, so a little less than twice the heat.
    assert!(rise(2) > 1.7 * rise(0) && rise(2) < 2.0 * rise(0));
}

#[test]
fn a_warm_cell_cools_along_an_exponential() {
    let mut battery = Battery::new(Cell::energy_21700(), 1, 1);
    battery.cooling.coolant = 0.5;
    let mut state = battery.resting(0.5, 320.0);
    state.coolant = 290.0;
    for _ in 0..400 {
        battery.step(&mut state, Demand::Current(0.0), 0.5);
    }
    let want = 290.0 + 30.0 * (-200.0 * 0.5 / battery.cell.heat_capacity).exp();
    assert!((state.cells[0].temperature - want).abs() < 0.03);
}
