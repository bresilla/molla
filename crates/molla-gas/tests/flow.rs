//! Flows with a known course: a decaying vortex and the cavity under a moving lid.

use molla_gas::{GasBox, GasConfig, Grid, Side};
use molla_math::{Real, Vec3};
use std::f64::consts::PI;

const FLAT: [Side; 2] = [Side::Slip; 2];

fn vortex(p: Vec3) -> Vec3 {
    let (sx, cx) = (PI * p.x).sin_cos();
    let (sy, cy) = (PI * p.y).sin_cos();
    Vec3::new(sx * cy, -cx * sy, 0.0)
}

/// Energy over the exact one, and mean velocity error, once the exact energy has halved.
fn decay(n: usize) -> (Real, Real) {
    let h = 1.0 / n as Real;
    let viscosity = 0.01;
    let mut gas = GasBox::new(GasConfig {
        sides: [FLAT; 3],
        density: 1.0,
        viscosity,
        tolerance: 1e-9,
        ..GasConfig::new(Grid::new([n, n, 1], h, Vec3::ZERO).unwrap())
    })
    .unwrap();
    gas.set_velocity(vortex).unwrap();
    let begin = gas.diagnostics().energy;
    let end = (2.0_f64).ln() / (4.0 * PI * PI * viscosity);
    let longest = (0.5 * h).min(0.08 * h * h / viscosity);
    let steps = (end / longest).ceil() as usize;
    for _ in 0..steps {
        gas.step(end / steps as Real).unwrap();
    }
    let grid = gas.config().grid;
    let mut sum = 0.0;
    for y in 0..n {
        for x in 0..n {
            let p = grid.cell_position([x, y, 0]);
            sum += (gas.velocity_at(p) - vortex(p) * 0.5_f64.sqrt()).length_squared();
        }
    }
    (
        gas.diagnostics().energy / (0.5 * begin),
        (sum / (n * n) as Real).sqrt(),
    )
}

#[test]
fn taylor_green_vortex_decays_at_the_exact_rate() {
    let results = [32, 64, 128].map(|n| {
        let (energy, error) = decay(n);
        println!("{n}: energy over exact {energy:.5}, velocity error {error:.3e}");
        (energy, error)
    });
    assert!((results[1].0 - 1.0).abs() <= 0.02);
    for pair in results.windows(2) {
        let order = (pair[0].1 / pair[1].1).log2();
        println!("order {order:.2}");
        assert!(order >= 1.5);
    }
}

/// Velocity along the lid on the middle line, from Table I of Ghia, Ghia and Shin (1982):
/// height, then Reynolds numbers 100, 400 and 1000.
const GHIA: [[Real; 4]; 15] = [
    [0.9766, 0.84123, 0.75837, 0.65928],
    [0.9688, 0.78871, 0.68439, 0.57492],
    [0.9609, 0.73722, 0.61756, 0.51117],
    [0.9531, 0.68717, 0.55892, 0.46604],
    [0.8516, 0.23151, 0.29093, 0.33304],
    [0.7344, 0.00332, 0.16256, 0.18719],
    [0.6172, -0.13641, 0.02135, 0.05702],
    [0.5000, -0.20581, -0.11477, -0.06080],
    [0.4531, -0.21090, -0.17119, -0.10648],
    [0.2813, -0.15662, -0.32726, -0.27805],
    [0.1719, -0.10150, -0.24299, -0.38289],
    [0.1016, -0.06434, -0.14612, -0.29730],
    [0.0703, -0.04775, -0.10338, -0.22220],
    [0.0625, -0.04192, -0.09266, -0.20196],
    [0.0547, -0.03717, -0.08186, -0.18109],
];

fn cavity(column: usize, reynolds: Real, n: usize, limit: Real) {
    let h = 1.0 / n as Real;
    let wall = Side::NoSlip(Vec3::ZERO);
    let viscosity = 1.0 / reynolds;
    let mut gas = GasBox::new(GasConfig {
        sides: [[wall; 2], [wall, Side::NoSlip(Vec3::X)], FLAT],
        density: 1.0,
        viscosity,
        tolerance: 1e-6,
        ..GasConfig::new(Grid::new([n, n, 1], h, Vec3::ZERO).unwrap())
    })
    .unwrap();
    let dt = (0.08 * h * h / viscosity).min(h);
    let line = |gas: &GasBox| GHIA.map(|row| gas.velocity_at(Vec3::new(0.5, row[0], 0.5 * h)).x);
    let mut last = line(&gas);
    loop {
        for _ in 0..(1.0 / dt).ceil() as usize {
            gas.step(dt).unwrap();
        }
        let now = line(&gas);
        let changes = now.iter().zip(&last).map(|(a, b)| (a - b).abs());
        let change = changes.fold(0.0, Real::max);
        last = now;
        if change < 1e-5 {
            break;
        }
        assert!(gas.time() < 200.0, "no steady flow");
    }
    let mut worst: Real = 0.0;
    for (row, u) in GHIA.iter().zip(last) {
        println!("y {:.4}: {u:.5}, published {:.5}", row[0], row[column]);
        worst = worst.max((u - row[column]).abs());
    }
    println!(
        "Re {reynolds}, {n} cells, t {:.0}: worst {worst:.5}",
        gas.time()
    );
    assert!(worst <= limit);
}

#[test]
fn cavity_matches_ghia_at_100() {
    cavity(1, 100.0, 64, 0.01);
}

#[test]
#[ignore = "minutes of processor time"]
fn cavity_matches_ghia_at_400() {
    cavity(2, 400.0, 128, 0.02);
}

#[test]
#[ignore = "minutes of processor time"]
fn cavity_matches_ghia_at_1000() {
    cavity(3, 1000.0, 128, 0.03);
}
