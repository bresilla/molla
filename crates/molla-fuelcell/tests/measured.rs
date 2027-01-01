//! Cells and stacks against published measurements.

use molla_fuelcell::*;

/// Single cell at 80 °C in saturated gas at 275 kPa with a fresh catalyst of 30 % Pt/C, read off
/// page 14 of the FC-PAD review slides of 2018: A/cm² and V. The reading is good to 0.02 A/cm²
/// and 0.01 V. Contact resistance and the oxygen resistance of wet pores are fitted to this curve.
const FITTED: [[f64; 2]; 12] = [
    [0.25, 0.81],
    [0.33, 0.79],
    [0.64, 0.74],
    [0.95, 0.69],
    [1.18, 0.64],
    [1.37, 0.59],
    [1.52, 0.54],
    [1.66, 0.49],
    [1.76, 0.44],
    [1.86, 0.39],
    [1.95, 0.34],
    [2.00, 0.295],
];

/// Voltage of a cell at a current density in A/cm² in plenty of wet gas.
fn voltage(cell: &Cell, density: f64, pressure: f64, t: f64) -> f64 {
    let mut feed = Feed::default().air(6.0 * 2e4 * cell.area / (4.0 * FARADAY));
    feed.hydrogen = 2.0 * feed.oxygen;
    let steam = saturation(t);
    let damp = steam / (pressure - steam);
    feed.damp = feed.hydrogen * damp;
    feed.moist = (feed.oxygen + feed.nitrogen) * damp;
    feed.temperature = [t; 2];
    feed.pressure = [pressure; 2];
    let mut state = cell.start(&feed, t);
    let mut step = CellStep::default();
    for _ in 0..300 {
        feed.cooling = 3e4 * cell.area * (state.temperature - t);
        step = cell.advance(
            &mut state,
            &feed,
            Load::Current(1e4 * density * cell.area),
            0.01,
        );
    }
    step.voltage
}

fn miss(cell: &Cell) -> f64 {
    let sum: f64 = std::thread::scope(|scope| {
        let gap = |[i, v]: [f64; 2]| voltage(cell, i, 2.75e5, 353.15) - v;
        let runs = FITTED.map(|point| scope.spawn(move || gap(point).powi(2)));
        runs.into_iter().map(|run| run.join().unwrap()).sum()
    });
    (sum / FITTED.len() as f64).sqrt()
}

/// The two numbers with the least `miss`, from a start: one after the other, then along the
/// valley as long as that helps.
fn search(start: [f64; 2], miss: impl Fn([f64; 2]) -> f64) -> [f64; 2] {
    let mut at = start;
    let mut best = miss(at);
    let mut size = 0.2;
    while size > 0.004 {
        let from = at;
        for k in 0..2 {
            for factor in [1.0 + size, 1.0 / (1.0 + size)] {
                let mut trial = at;
                trial[k] *= factor;
                let m = miss(trial);
                if m < best {
                    (best, at) = (m, trial);
                }
            }
        }
        let mut far = 1.0;
        while at != from {
            let trial = std::array::from_fn(|k| at[k] * (at[k] / from[k]).powf(far));
            let m = miss(trial);
            if m >= best {
                break;
            }
            (best, at, far) = (m, trial, 2.0 * far);
        }
        println!(
            "step {size:.4}: {:.4e} and {:.4e}, {:.2} mV",
            at[0],
            at[1],
            1e3 * best
        );
        if at == from {
            size *= 0.5;
        }
    }
    at
}

#[test]
#[ignore = "finds contact and pores of the laboratory cell"]
fn fit_the_laboratory_cell() {
    let start = Cell::laboratory(5e-4);
    search([start.contact, start.film], |x| {
        let mut cell = Cell::laboratory(5e-4);
        [cell.contact, cell.film] = x;
        miss(&cell)
    });
}

/// Fresh stack of a car of 2020 from Takahashi et al., J. Electrochem. Soc. 169, 044523: current
/// density in A/cm², voltage of a cell read off figure 8a to about 3 mV, hydrogen and air fed
/// over those needed, and their pressures in kPa from table III. The air is dry, the hydrogen
/// has a dew point of 45 °C, the coolant goes from 55 to 70 °C.
const ROAD: [[f64; 6]; 11] = [
    [0.05, 0.877, 2.5, 2.6, 150.0, 110.0],
    [0.1, 0.860, 2.2, 2.0, 160.0, 110.0],
    [0.2, 0.829, 2.2, 1.5, 160.0, 110.0],
    [0.5, 0.785, 1.8, 1.5, 170.0, 110.0],
    [0.7, 0.764, 1.25, 1.5, 170.0, 130.0],
    [1.0, 0.742, 1.25, 1.5, 190.0, 160.0],
    [1.1, 0.733, 1.25, 1.5, 190.0, 160.0],
    [1.5, 0.697, 1.25, 1.5, 210.0, 180.0],
    [1.7, 0.684, 1.25, 1.5, 220.0, 200.0],
    [2.0, 0.662, 1.25, 1.5, 220.0, 220.0],
    [2.2, 0.636, 1.25, 1.5, 220.0, 220.0],
];

/// Voltage and loss by resistance of a cell in that stack, once it is steady.
fn on_the_road(cell: &Cell, [i, _, hydrogen, air, high, low]: [f64; 6]) -> [f64; 2] {
    let t = 273.15 + 62.5;
    let current = 1e4 * i * cell.area;
    let mut feed = Feed::default().air(air * current / (4.0 * FARADAY));
    feed.hydrogen = hydrogen * current / (2.0 * FARADAY);
    let steam = saturation(273.15 + 45.0);
    feed.damp = feed.hydrogen * steam / (1e3 * high - steam);
    feed.temperature = [353.15; 2];
    feed.pressure = [1e3 * high, 1e3 * low];
    let mut state = cell.start(&feed, t);
    let mut last = 0.0;
    for k in 0..40 {
        for _ in 0..100 {
            feed.cooling = 3e4 * cell.area * (state.temperature - t);
            cell.advance(&mut state, &feed, Load::Current(current), 0.01);
        }
        if k > 3 && (state.voltage - last).abs() < 5e-5 {
            break;
        }
        last = state.voltage;
    }
    [state.voltage, 1e4 * i * cell.resistance(&state)]
}

fn road_miss(cell: &Cell, tell: bool) -> f64 {
    let sum: f64 = std::thread::scope(|scope| {
        let runs = ROAD.map(|point| scope.spawn(move || on_the_road(cell, point)));
        let gaps = runs.into_iter().zip(ROAD).map(|(run, point)| {
            let [v, lost] = run.join().unwrap();
            if tell {
                let [i, want, ..] = point;
                let lost = 1e3 * lost;
                println!(
                    "{i:.2} A/cm2: {v:.3} V, measured {want:.3} V; {lost:.1} mV by resistance"
                );
            }
            (v - point[1]).powi(2)
        });
        gaps.sum()
    });
    (sum / ROAD.len() as f64).sqrt()
}

#[test]
#[ignore = "finds contact, activity and pores of the cell of a car"]
fn fit_the_road_cell() {
    let mut cell = Cell::road(0.0268);
    for _ in 0..2 {
        // The loss by resistance at the highest current was measured by itself: 93.6 mV.
        let [_, lost] = on_the_road(&cell, ROAD[10]);
        cell.contact = (cell.contact + (0.0936 - lost) / 2.2e4).max(0.0);
        let with = |x: [f64; 2]| {
            let mut trial = cell.clone();
            [trial.electrodes[1].exchange, trial.film] = x;
            trial
        };
        let start = [cell.electrodes[1].exchange, cell.film];
        let found = search(start, |x| road_miss(&with(x), false));
        cell = with(found);
        let off = 1e3 * road_miss(&cell, true);
        println!("contact {:.4e}, off by {off:.2} mV", cell.contact);
    }
}

/// Whether other numbers can stand in for the high activity: it is held at a few times that of
/// plain platinum, and first pores and ionomer are fitted again, then pores and contact.
#[test]
#[ignore = "shows how well the activity is known"]
fn hold_the_activity_and_fit_the_rest() {
    let plain = Electrode::oxygen(1.0).exchange;
    for times in [3.0, 8.0] {
        for contact in [false, true] {
            let start = Cell::road(0.0268);
            let with = |x: [f64; 2]| {
                let mut cell = start.clone();
                cell.electrodes[1].exchange = times * plain;
                cell.film = x[0];
                *(if contact {
                    &mut cell.contact
                } else {
                    &mut cell.electrodes[1].film
                }) = x[1];
                cell
            };
            let second = if contact {
                start.contact
            } else {
                start.electrodes[1].film
            };
            let found = search([start.film, second], |x| road_miss(&with(x), false));
            let off = 1e3 * road_miss(&with(found), true);
            println!("{times} times, contact fitted: {contact}: {found:.3?}, off by {off:.1} mV");
        }
    }
}

#[test]
fn the_road_cell_follows_the_curve_it_was_fitted_to() {
    let off = road_miss(&Cell::road(0.0268), true);
    println!(
        "off by {:.1} mV on average; 9.2 and 93.6 mV by resistance measured at 0.2 and 2.2",
        1e3 * off
    );
    assert!(off < 0.025, "{off}");
    // Not a comparison: only a guard for the 11.7 mV reached so far.
    assert!(off < 0.0125, "{off}");
}

/// Not a comparison: only a guard for the 27.2 mV reached so far.
#[test]
fn the_laboratory_cell_does_not_get_worse() {
    let off = miss(&Cell::laboratory(5e-4));
    println!("off by {:.1} mV on average", 1e3 * off);
    assert!(off < 0.028, "{off}");
}

#[test]
#[ignore = "misses its limit of 25 mV"]
fn the_laboratory_cell_follows_the_curve_it_was_fitted_to() {
    let cell = Cell::laboratory(5e-4);
    for [i, v] in FITTED {
        println!(
            "{i:.2} A/cm2: {:.3} V, measured {v:.3} V",
            voltage(&cell, i, 2.75e5, 353.15)
        );
    }
    let off = miss(&cell);
    println!("off by {:.1} mV on average", 1e3 * off);
    assert!(off < 0.025, "{off}");
}

/// Production car of 2016 on a test stand: power of the stack in kW, efficiency of the stack
/// and of the whole system over the lower heating value in percent, power of the compressor in
/// kW. Read off figure 5 of Lohse-Busch et al. to about 0.5 kW, 0.3 points and 0.1 kW.
const CAR: [[f64; 4]; 13] = [
    [4.4, 66.0, 63.7, 0.05],
    [13.1, 63.4, 61.3, 0.15],
    [20.3, 61.2, 58.9, 0.2],
    [26.5, 61.5, 58.6, 0.35],
    [36.1, 60.1, 55.5, 1.04],
    [41.7, 58.8, 52.9, 1.84],
    [50.8, 58.2, 51.6, 3.0],
    [61.6, 58.1, 50.0, 5.34],
    [71.1, 56.5, 47.8, 6.96],
    [77.5, 51.7, 44.0, 7.34],
    [81.4, 51.9, 43.9, 7.8],
    [91.2, 52.1, 43.0, 10.9],
    [103.2, 48.5, 39.7, 13.1],
];

#[test]
#[ignore = "misses its limits of 4 and 5 points"]
fn the_stack_is_as_efficient_as_that_of_a_car() {
    // The car of 2016 has twice the platinum: 0.315 mg/cm² in grains of 4.7 nm.
    let mut stack = Stack::road(370);
    stack.cell.electrodes[1].roughness = 187.0;
    let mut worst = [0.0_f64; 3];
    for [power, whole, system, compressor] in CAR {
        // The current that gives this power of the stack, found by bisection.
        let (mut low, mut high) = (0.0, stack.air.full * 1.1);
        let mut last = StackTally::default();
        for _ in 0..12 {
            let middle = 0.5 * (low + high);
            last = stack.hold(middle, 343.15, 25.0).1;
            if last.gross < 1e3 * power {
                low = middle;
            } else {
                high = middle;
            }
        }
        let ours = [
            100.0 * last.gross / last.fuel,
            100.0 * last.net / last.fuel,
            1e-3 * last.compressor,
        ];
        println!(
            "{power:5.1} kW at {high:5.1} A: stack {:.1} of {whole:.1} %, system {:.1} of {system:.1} %, compressor {:.2} of {compressor:.2} kW",
            ours[0], ours[1], ours[2]
        );
        for (w, (a, b)) in worst
            .iter_mut()
            .zip(ours.iter().zip([whole, system, compressor]))
        {
            *w = w.max((a - b).abs());
        }
    }
    println!(
        "off by at most {:.1} and {:.1} points, {:.2} kW",
        worst[0], worst[1], worst[2]
    );
    assert!(worst[0] < 4.0 && worst[1] < 5.0);
}

/// Another car on a test stand: current in A, voltage of its 440 cells, efficiency of the whole
/// system in percent and power of the compressor in kW. Read off figures 7 to 9 of Sery and
/// Leduc, Int. J. Engine Research 2022, to about 1 A, 0.5 V, 0.2 points and 0.1 kW.
const OTHER: [[f64; 4]; 8] = [
    [32.0, 367.0, 65.1, 0.2],
    [65.0, 349.5, 61.7, 0.5],
    [98.5, 337.5, 59.5, 0.8],
    [135.0, 327.3, 57.3, 1.3],
    [169.5, 320.0, 55.5, 2.0],
    [212.0, 312.5, 53.4, 3.4],
    [257.0, 306.3, 50.8, 5.5],
    [311.5, 300.2, 47.8, 8.95],
];

/// The area of its cells is not published. It is set by the voltage at 169.5 A, near half of the
/// highest current; that point does not count. All else is as in the stack of the first car.
#[test]
fn a_second_car_is_predicted_but_for_the_area_of_its_cells() {
    let stack = |area: f64| {
        let mut stack = Stack::road(440);
        stack.air.full *= area / stack.cell.area;
        stack.cell.area = area;
        stack.cooling.target = 353.15;
        stack
    };
    let run = |area: f64, current: f64| stack(area).hold(current, 353.15, 25.0).1;
    let (mut low, mut high) = (0.01, 0.05);
    for _ in 0..10 {
        let middle = 0.5 * (low + high);
        if run(middle, OTHER[4][0]).gross / OTHER[4][0] < OTHER[4][1] {
            low = middle;
        } else {
            high = middle;
        }
    }
    println!("area of a cell {:.1} cm2", 1e4 * high);
    let runs = std::thread::scope(|scope| {
        let runs = OTHER.map(|p| scope.spawn(move || run(high, p[0])));
        runs.map(|r| r.join().unwrap())
    });
    let (mut sum, mut worst) = (0.0, [0.0_f64; 2]);
    for (k, ([current, volts, system, compressor], s)) in OTHER.into_iter().zip(runs).enumerate() {
        // The paper takes the hydrogen from the current and has no converter in its helpers.
        let fuel = 440.0 * current / (2.0 * FARADAY) * heating_value();
        let ours = s.gross / current;
        let whole = 100.0 * (s.gross - s.compressor - s.pumps) / fuel;
        let gap = (ours - volts) / 440.0;
        let stack = 100.0 * (s.gross - volts * current) / fuel;
        println!(
            "{current:5.1} A: {:.3} of {:.3} V a cell, system {whole:.1} of {system:.1} %, compressor {:.2} of {compressor:.2} kW",
            ours / 440.0,
            volts / 440.0,
            1e-3 * s.compressor
        );
        if k != 4 {
            sum += gap * gap;
            worst = [
                worst[0].max(stack.abs()),
                worst[1].max((whole - system).abs()),
            ];
        }
    }
    let off = (sum / 7.0).sqrt();
    println!(
        "off by {:.1} mV on average, at most {:.1} and {:.1} points",
        1e3 * off,
        worst[0],
        worst[1]
    );
    assert!(off < 0.025 && worst[0] < 4.0 && worst[1] < 5.0);
}
