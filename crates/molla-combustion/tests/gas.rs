//! Gas properties, equilibrium and orifice flow against published values.

use molla_combustion::gas::{MOLAR, REFERENCE};
use molla_combustion::*;

/// Vapour heat capacities are not reached by fuel that starts at the reference.
const VAPOUR: [f64; 5] = [10.0, 0.0, 0.0, 0.0, 0.0];
const BAR: f64 = 1e5;

#[test]
fn air_enthalpy_matches_the_gas_tables() {
    let air = Gas::petrol().species[0];
    // Ideal-gas air of Moran and Shapiro, table A-22, kJ/kg.
    for (t, h) in [
        (300.0, 300.19),
        (600.0, 607.02),
        (1000.0, 1046.04),
        (1500.0, 1635.97),
    ] {
        let table = (h - 300.19) * 1e3;
        let ours = air.h(t) - air.h(300.0);
        println!("air at {t} K: {ours:.0} J/kg, table {table:.0} J/kg");
        assert!((ours - table).abs() < 3e-3 * table.max(1e5));
    }
    assert!((air.r - 287.0).abs() < 0.3);
}

/// Temperature after burning a stoichiometric mixture from the reference at
/// constant pressure without heat loss.
fn flame(gas: &Gas, pressure: f64) -> f64 {
    let mixture = [gas.air_fuel, 1.0, 0.0];
    let burnt = [0.0, 0.0, 1.0 + gas.air_fuel];
    let held = |mass, t| Contents { mass, energy: 0.0 }.enthalpy(gas, t, pressure)[0];
    let energy = held(mixture, REFERENCE);
    let (mut lo, mut hi) = (1000.0, 3500.0);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if held(burnt, mid) < energy {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn flame_temperatures_match_published_ones_only_with_dissociation() {
    // Turns, An Introduction to Combustion, table B.1: heating value of the
    // vapour and adiabatic flame temperature in air at one atmosphere.
    for (name, c, h, heating, published) in [
        ("methane", 1.0, 4.0, 50.016e6, 2226.0),
        ("propane", 3.0, 8.0, 46.357e6, 2267.0),
        ("n-octane", 8.0, 18.0, 44.791e6, 2275.0),
    ] {
        let mut gas = Gas::hydrocarbon(c, h, VAPOUR, heating, 0.0, 0.0);
        let hot = flame(&gas, 1.01325 * BAR);
        gas.dissociation = None;
        let frozen = flame(&gas, 1.01325 * BAR);
        println!("{name}: {hot:.0} K, frozen {frozen:.0} K, published {published} K");
        assert!((hot - published).abs() < 15.0, "{name}: {hot}");
        assert!(frozen > published + 60.0);
    }
}

#[test]
fn contents_return_the_state_they_were_filled_with() {
    let gas = Gas::petrol();
    for (share, t, p) in [
        ([1.0, 0.0, 0.0], 298.15, BAR),
        ([0.9, 0.06, 0.04], 700.0, 20.0 * BAR),
        ([0.2, 0.0, 0.8], 2600.0, 60.0 * BAR),
    ] {
        let c = Contents::fill(&gas, share, p, 5e-4, t);
        let guess = gas::Thermo {
            temperature: 900.0,
            pressure: 5.0 * BAR,
            ..Default::default()
        };
        let state = c.state(&gas, 5e-4, &guess);
        assert!((state.temperature / t - 1.0).abs() < 1e-7, "{state:?}");
        assert!((state.pressure / p - 1.0).abs() < 1e-6, "{state:?}");
    }
}

#[test]
fn burning_needs_the_known_mass_of_air() {
    assert!((Gas::petrol().air_fuel - 14.6).abs() < 0.1);
    // C10.8 H18.7 takes 15.475 O2, each with 138.2 g of air, for 148.6 g of fuel.
    assert!((Gas::diesel().air_fuel - 15.475 * 138.2 / 148.57).abs() < 0.03);
    assert!((MOLAR - 8.314).abs() < 1e-3);
}

#[test]
fn orifice_flow_matches_the_isentropic_tables_and_chokes() {
    let (p, t, r, gamma, area) = (5.0 * BAR, 400.0, 287.0, 1.4, 1e-4);
    // Choked air: 0.0404 A p / sqrt(T).
    let choked = 0.040418 * area * p / f64::sqrt(t);
    let flow = |ratio: f64| orifice(area, p, t, r, gamma, ratio * p);
    assert!(
        (flow(0.0) / choked - 1.0).abs() < 1e-4,
        "{}",
        flow(0.0) / choked
    );
    assert_eq!(flow(0.0), flow(0.52));
    assert!(flow(0.55) < flow(0.52));
    // Pressure ratio and A*/A of isentropic flow at Mach 0.3, 0.5 and 0.8.
    for (ratio, widening) in [(0.93947, 2.03507), (0.84302, 1.33984), (0.65602, 1.03823)] {
        let want = choked / widening;
        assert!((flow(ratio) / want - 1.0).abs() < 2e-4, "{ratio}");
    }
    assert_eq!(flow(1.0), 0.0);
}
