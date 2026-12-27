//! Heat transfer, ignition delay, burning and friction laws against values
//! worked out by hand from their published formulas.

use molla_combustion::burn::ignition_delay;
use molla_combustion::wall::Exchange;
use molla_combustion::*;

const BAR: f64 = 1e5;

fn near(name: &str, value: f64, want: f64) {
    println!("{name}: {value:.4}, by hand {want:.4}");
    assert!(
        (value / want - 1.0).abs() < 1e-3,
        "{name}: {value} vs {want}"
    );
}

#[test]
fn heat_transfer_follows_its_published_formulas() {
    let closed = Exchange {
        pressure: 50.0 * BAR,
        temperature: 1500.0,
        volume: 5e-4,
        bore: 0.1,
        piston_speed: 8.0,
        open: false,
        trapped: 0.0,
        excess: 0.0,
    };
    let woschni = HeatTransfer::Woschni;
    near("Woschni", woschni.coefficient(&closed), 859.732);
    let burning = Exchange {
        trapped: 5e-4 * 300.0 / (BAR * 5.5e-4),
        excess: 20.0 * BAR,
        ..closed
    };
    near("Woschni, burning", woschni.coefficient(&burning), 1478.23);
    near(
        "Hohenberg",
        HeatTransfer::Hohenberg.coefficient(&closed),
        1510.94,
    );
    assert_eq!(HeatTransfer::Adiabatic.coefficient(&closed), 0.0);
}

#[test]
fn ignition_waits_less_in_hot_and_dense_gas() {
    let delay = |p: f64, t: f64| ignition_delay(p * BAR, t, 8.0, 50.0).to_degrees();
    near("delay at 40 bar and 900 K", delay(40.0, 900.0), 3.59207);
    near("delay at 60 bar and 1000 K", delay(60.0, 1000.0), 2.88418);
    let poor = ignition_delay(40.0 * BAR, 900.0, 8.0, 40.0).to_degrees();
    assert!(poor > delay(40.0, 900.0));
}

#[test]
fn diesel_burn_splits_into_its_published_parts() {
    let burn = DieselBurn::new(0.6, 0.8e-3, 200.0);
    near("premixed share", burn.premixed(), 0.187687);
    assert_eq!(burn.burnt(0.0), 0.0);
    assert!((burn.burnt(DieselBurn::DURATION) - 1.0).abs() < 1e-9);
    let steps: Vec<_> = (0..=100)
        .map(|i| burn.burnt(DieselBurn::DURATION * i as f64 / 100.0))
        .collect();
    assert!(steps.windows(2).all(|w| w[1] >= w[0]));
    let longer = DieselBurn::new(0.6, 1.6e-3, 200.0);
    assert!(longer.premixed() > burn.premixed());
}

#[test]
fn burnt_fraction_of_a_flame_is_half_where_it_says_so() {
    let wiebe = Wiebe { a: 5.0, m: 2.0 };
    assert!((wiebe.burnt(wiebe.half()) - 0.5).abs() < 1e-12);
    // Scaled so that the burn ends complete: 1 - exp(-5 s^3) = 0.5 (1 - exp(-5)).
    near("half", wiebe.half(), 0.515873);
    assert!((wiebe.burnt(1.0) - 1.0).abs() < 1e-12);
}

#[test]
fn governor_gives_full_fuel_at_rated_speed_and_none_above_its_droop() {
    let gas = Gas::diesel();
    let slider = Slider {
        bore: 0.105,
        stroke: 0.125,
        rod: 0.205,
    };
    let crank = Crankshaft::new(
        slider,
        MovingMasses::heavy(&slider),
        CrankCylinder::inline(&[0], 0.1),
    );
    let Charge::Diesel(d) = CombustionEngine::diesel(crank.unwrap()).charge else {
        panic!("a diesel engine injects its fuel");
    };
    let charge = |speed: f64, air: f64| d.charge(&gas, 80.0, 1.0, speed, air);
    assert_eq!(charge(d.rated, 1.0), d.full);
    assert!((charge(d.rated * (1.0 + 0.5 * d.droop), 1.0) / d.full - 0.5).abs() < 1e-12);
    assert_eq!(charge(d.rated * (1.001 + d.droop), 1.0), 0.0);
    let air = 0.5 * d.full * gas.air_fuel;
    assert!((charge(d.rated, air) - 0.5 * d.smoke_limit * d.full).abs() < 1e-15);
}
