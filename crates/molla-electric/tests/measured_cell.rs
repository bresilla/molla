//! Discharges of three real cells against the simulated one.
//!
//! Measured: LG M50 cells 02, 03 and 04 of "Experimental data for Development of Experimental
//! Techniques for Parameterization of Multi-scale Lithium-ion Battery Models", Zenodo 4032561,
//! CC BY 4.0, thinned to 21 points each. The cell is fitted to cell 02 at 0.5, 2.5 and 5 A. The
//! limits are guards: they were set after the results were known.

use molla_electric::*;

/// Charge taken at the points, Ah.
const TAKEN: [f64; 21] = [
    0.05, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0,
    4.25, 4.5, 4.75, 4.85,
];

struct Run {
    cell: &'static str,
    current: f64,
    /// Temperature of the chamber and highest of the cell, degrees C.
    chamber: f64,
    hottest: f64,
    volts: [f64; 21],
    /// Largest root mean square gap over the first 4.75 Ah, V.
    guard: f64,
}

#[allow(clippy::approx_constant)]
const RUNS: [Run; 8] = [
    Run {
        cell: "02",
        current: 2.5,
        chamber: 26.75,
        hottest: 34.4,
        volts: [
            4.045, 3.991, 3.961, 3.926, 3.871, 3.815, 3.768, 3.721, 3.669, 3.613, 3.561, 3.518,
            3.481, 3.447, 3.411, 3.371, 3.319, 3.25, 3.12, 2.888, 2.729,
        ],
        guard: 0.012,
    },
    Run {
        cell: "02",
        current: 5.0,
        chamber: 26.75,
        hottest: 43.6,
        volts: [
            3.947, 3.887, 3.856, 3.822, 3.771, 3.715, 3.665, 3.615, 3.562, 3.505, 3.453, 3.41,
            3.375, 3.341, 3.306, 3.265, 3.215, 3.147, 3.031, 2.829, 2.702,
        ],
        guard: 0.012,
    },
    Run {
        cell: "02",
        current: 7.5,
        chamber: 26.75,
        hottest: 54.7,
        volts: [
            3.853, 3.79, 3.76, 3.726, 3.677, 3.621, 3.57, 3.52, 3.467, 3.412, 3.363, 3.322, 3.287,
            3.254, 3.219, 3.179, 3.131, 3.066, 2.956, 2.772, 2.657,
        ],
        guard: 0.012,
    },
    Run {
        cell: "03",
        current: 2.5,
        chamber: 26.4,
        hottest: 33.2,
        volts: [
            4.049, 3.995, 3.965, 3.93, 3.875, 3.818, 3.771, 3.725, 3.673, 3.616, 3.564, 3.521,
            3.484, 3.45, 3.414, 3.374, 3.322, 3.253, 3.125, 2.889, 2.726,
        ],
        guard: 0.025,
    },
    Run {
        cell: "03",
        current: 7.5,
        chamber: 26.4,
        hottest: 52.3,
        volts: [
            3.864, 3.802, 3.771, 3.737, 3.688, 3.633, 3.581, 3.531, 3.478, 3.424, 3.374, 3.333,
            3.298, 3.264, 3.229, 3.189, 3.141, 3.077, 2.969, 2.786, 2.675,
        ],
        guard: 0.025,
    },
    Run {
        cell: "04",
        current: 0.5,
        chamber: 26.4,
        hottest: 28.4,
        volts: [
            4.133, 4.082, 4.058, 4.029, 3.974, 3.918, 3.871, 3.822, 3.764, 3.709, 3.661, 3.623,
            3.592, 3.562, 3.524, 3.469, 3.414, 3.357, 3.227, 3.034, 2.928,
        ],
        guard: 0.025,
    },
    Run {
        cell: "04",
        current: 5.0,
        chamber: 26.4,
        hottest: 45.6,
        volts: [
            3.955, 3.895, 3.864, 3.83, 3.779, 3.723, 3.673, 3.623, 3.57, 3.514, 3.462, 3.419,
            3.383, 3.35, 3.315, 3.275, 3.224, 3.156, 3.039, 2.839, 2.712,
        ],
        guard: 0.025,
    },
    Run {
        cell: "04",
        current: 7.5,
        chamber: 26.4,
        hottest: 58.1,
        volts: [
            3.866, 3.803, 3.773, 3.738, 3.689, 3.634, 3.583, 3.532, 3.479, 3.426, 3.376, 3.335,
            3.3, 3.267, 3.232, 3.192, 3.144, 3.079, 2.968, 2.783, 2.666,
        ],
        guard: 0.025,
    },
];

/// Highest gap between the simulated and the measured highest temperature, K.
const WARMTH: f64 = 5.0;

#[test]
fn the_cell_follows_measured_discharges() {
    let mut battery = Battery::new(Cell::energy_21700(), 1, 1);
    battery.derating = [350.0, 360.0];
    let mut worst = Vec::new();
    for run in &RUNS {
        let mut state = battery.resting(1.0, run.chamber + 273.15);
        let (mut time, mut hottest, mut gaps) = (0.0, 0.0_f64, Vec::new());
        for (taken, volts) in TAKEN.iter().zip(run.volts) {
            let end = 3600.0 * taken / run.current;
            let steps = (end - time).ceil();
            let mut step = BatteryStep::default();
            for _ in 0..steps as usize {
                let dt = (end - time) / steps;
                step = battery.step(&mut state, Demand::Current(run.current), dt);
                hottest = hottest.max(state.cells[0].temperature - 273.15);
            }
            time = end;
            gaps.push(step.voltage - volts);
        }
        let early = &gaps[..20];
        let rms = (early.iter().map(|g| g * g).sum::<f64>() / early.len() as f64).sqrt();
        println!(
            "cell {} at {} A: {:.1} mV rms, {:.0} mV at the end, hottest {hottest:.1} C, measured {:.1} C",
            run.cell,
            run.current,
            1e3 * rms,
            1e3 * gaps[20],
            run.hottest
        );
        if rms > run.guard || (hottest - run.hottest).abs() > WARMTH {
            worst.push((run.cell, run.current));
        }
    }
    assert!(worst.is_empty(), "{worst:?}");
}
