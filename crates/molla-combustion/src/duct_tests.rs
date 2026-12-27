use super::*;
use crate::engine::Ambient;
use crate::gas::{REFERENCE, Species};
use std::f64::consts::TAU;

const STILL: Waves = Waves {
    cell: 0.025,
    tail: 1.0,
    friction: 0.0,
    cooling: 0.0,
    temperature: 300.0,
};

/// Air of constant heat capacity.
fn air() -> Gas {
    let mut gas = Gas::petrol();
    gas.species = [Species::constant(287.0, 1.4); 3];
    gas.dissociation = None;
    gas
}

fn filled(gas: &Gas, pressure: Real, temperature: Real) -> Volume {
    let ambient = Ambient {
        pressure,
        temperature,
    };
    Volume::filled(gas, [1.0, 0.0, 0.0], &ambient, 1.0)
}

/// Strongest frequency of `signal`, sampled every `h`, between two limits.
fn pitch(signal: &[Real], h: Real, range: [Real; 2]) -> Real {
    let count = 1200;
    let power = |f: Real| {
        let n = signal.len() as Real;
        let (mut a, mut b) = (0.0, 0.0);
        for (i, v) in signal.iter().enumerate() {
            let (s, c) = (TAU * f * h * i as Real).sin_cos();
            let window = 0.5 - 0.5 * (TAU * i as Real / n).cos();
            a += window * v * c;
            b += window * v * s;
        }
        a * a + b * b
    };
    (0..=count)
        .map(|i| range[0] + (range[1] - range[0]) * i as Real / count as Real)
        .max_by(|a, b| power(*a).total_cmp(&power(*b)))
        .unwrap()
}

#[test]
fn a_pipe_closed_at_one_end_sounds_at_odd_multiples_of_a_quarter_wave() {
    let (gas, length) = (air(), 1.0);
    for (temperature, cell) in [(REFERENCE, 0.02), (800.0, 0.02), (800.0, 0.05)] {
        let still = filled(&gas, 1.0e5, temperature);
        let mut duct = Duct::new(1e-3, length, cell, &still);
        let quarter = (1.4 * 287.0 * temperature).sqrt() / (4.0 * length);
        let h = 2e-5;
        let mut heard = Vec::new();
        for i in 0..10_000 {
            // A short puff at the closed end.
            let puff = if i < 10 { 2e-3 } else { 0.0 };
            let flow = still.contents.outflow(puff, 1.0e5, still.size);
            duct.advance(&gas, &STILL, [Edge::Flow(flow), Edge::Open(&still)], h);
            heard.push(duct.pressures().next().unwrap() - 1.0e5);
        }
        for odd in [1.0, 3.0, 5.0] {
            let want = odd * quarter;
            let got = pitch(
                &heard[20..],
                h,
                [want - 0.6 * quarter, want + 0.6 * quarter],
            );
            println!("{cell} m {odd}: {:.3} %", 100.0 * (got / want - 1.0));
            assert!((got / want - 1.0).abs() < 0.01, "{odd}: {got} for {want}");
        }
    }
}

#[test]
fn a_burst_diaphragm_gives_the_exact_shock_tube() {
    // Pressures 1 and 0.1 bar, densities 1 and 0.125 kg/m³.
    let gas = air();
    let (high, low) = (
        filled(&gas, 1e5, 1e5 / 287.0),
        filled(&gas, 1e4, 1e4 / (287.0 * 0.125)),
    );
    let mut duct = Duct::new(1e-3, 1.0, 0.0025, &high);
    let other = Duct::new(1e-3, 1.0, 0.0025, &low);
    duct.cells[200..].copy_from_slice(&other.cells[200..]);
    let closed = Edge::Flow(Contents::default());
    duct.advance(&gas, &STILL, [closed, closed], 0.2 / 1e5_f64.sqrt());
    let at = |x: Real| (x / 0.0025) as usize;
    let (p, u): (Vec<_>, Vec<_>) = (duct.pressures().collect(), duct.velocities().collect());
    for x in [0.55, 0.65, 0.75, 0.80] {
        assert!(
            (p[at(x)] / 30_313.0 - 1.0).abs() < 0.01,
            "{x}: {}",
            p[at(x)]
        );
        let fast = 0.92745 * 1e5_f64.sqrt();
        assert!((u[at(x)] / fast - 1.0).abs() < 0.01, "{x}: {}", u[at(x)]);
    }
    let density = |x: Real| duct.local(at(x)).rho;
    assert!((density(0.60) / 0.42632 - 1.0).abs() < 0.01);
    assert!((density(0.78) / 0.26557 - 1.0).abs() < 0.01);
    // The shock stands at 0.8504.
    let shock = p.iter().rposition(|p| *p > 2e4).unwrap() as Real * 0.0025;
    assert!((shock - 0.8504).abs() < 0.006, "{shock}");
}

#[test]
fn mass_and_energy_are_kept_with_hot_gas_through_a_valve() {
    let gas = Gas::petrol();
    let mut chamber = filled(&gas, 4e5, 1500.0);
    chamber.size = 1.0;
    let still = filled(&gas, 1e5, REFERENCE);
    let mut duct = Duct::new(1e-3, 0.8, 0.02, &still);
    let (mut came, mut lost) = (Contents::default(), 0.0);
    let start = duct.held();
    let waves = Waves::default();
    for i in 0..2000 {
        let valve = 3e-4 * (i as Real * 0.01).sin().max(0.0);
        let flow = duct.through(&chamber, valve);
        let edges = [Edge::Flow(flow), Edge::Open(&still)];
        let (ends, heat) = duct.advance(&gas, &waves, edges, 3e-5);
        came = came.plus(&ends[0], 1.0).plus(&ends[1], 1.0);
        lost += heat;
    }
    let end = duct.held();
    let moved = came.total().abs().max(start.total());
    assert!((end.total() - start.total() - came.total()).abs() < 1e-10 * moved);
    let change = end.energy - start.energy;
    assert!((change - came.energy + lost).abs() < 1e-8 * lost.abs());
    assert!(duct.pressures().all(|p| p.is_finite() && p > 0.0));
}

#[test]
fn a_steady_jet_into_a_pipe_passes_the_valve_as_into_the_open() {
    let gas = air();
    let chamber = filled(&gas, 1.2e5, 293.0);
    let still = filled(&gas, 1e5, 293.0);
    let (area, valve) = (1e-3, 3e-4);
    let mut duct = Duct::new(area, 0.5, 0.025, &still);
    let mut flow = Contents::default();
    for _ in 0..20_000 {
        flow = duct.through(&chamber, valve);
        duct.advance(&gas, &STILL, [Edge::Flow(flow), Edge::Open(&still)], 3e-5);
    }
    let free = orifice(valve, 1.2e5, 293.0, 287.0, 1.4, 1e5);
    println!(
        "steady flow {:.5} kg/s, into the open {free:.5}",
        flow.total()
    );
    assert!((flow.total() / free - 1.0).abs() < 0.01);
}
