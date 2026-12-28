//! Cell voltage, membrane and limits against published constants and closed formulas.

use molla_combustion::gas::MOLAR;
use molla_fuelcell::membrane::uptake;
use molla_fuelcell::*;

const BAR: f64 = 1e5;
const ATMOSPHERE: f64 = 101_325.0;

#[test]
fn open_voltage_and_heating_values_match_the_tables() {
    // 1.229 V with liquid water at 25 °C; Gibbs energy of steam -228.57 kJ/mol, 1.185 V.
    let t = 298.15;
    let liquid = reversible(t, BAR, BAR, saturation(t));
    let steam = reversible(t, ATMOSPHERE, ATMOSPHERE, ATMOSPHERE);
    println!(
        "liquid {liquid:.4} V, steam {steam:.4} V, {:.2} kJ/mol",
        heating_value() * 1e-3
    );
    assert!((liquid - 1.229).abs() < 0.001);
    assert!((steam - 1.1845).abs() < 0.001);
    assert!((heating_value() - 241_826.0).abs() < 100.0);
    assert!((heating_value() / 2.016e-3 / 119.96e6 - 1.0).abs() < 1e-3);
    // Steam table: 47.4 kPa at 80 °C.
    assert!((saturation(353.15) / 47_410.0 - 1.0).abs() < 0.01);
}

#[test]
fn membrane_conducts_as_measured() {
    // Zawodzinski et al.: 0.07 S/cm at 30 °C and 14 molecules of water for each acid group.
    let m = Membrane::thin(50e-6);
    let s = m.conductivity(14.0, 303.15);
    println!(
        "{:.4} S/cm, water in saturated gas {:.2}",
        0.01 * s,
        uptake(1.0)
    );
    assert!((s / 7.0 - 1.0).abs() < 0.05);
    assert!((uptake(1.0) - 14.0).abs() < 0.05);
}

/// Wet cell in plenty of gas.
fn feed(oxygen: f64, pressure: f64, t: f64) -> Feed {
    let mut f = Feed::default().air(oxygen);
    f.hydrogen = 2.0 * oxygen;
    let steam = saturation(t);
    let damp = steam / (pressure - steam);
    f.damp = f.hydrogen * damp;
    f.moist = (f.oxygen + f.nitrogen) * damp;
    f.temperature = [t; 2];
    f.pressure = [pressure; 2];
    f
}

/// Cell held at a temperature by the coolant.
fn settle(cell: &Cell, feed: &mut Feed, t: f64, load: Load, time: f64) -> (CellState, CellStep) {
    let mut state = cell.start(feed, t);
    let mut step = CellStep::default();
    for _ in 0..(time / 0.01) as usize {
        feed.cooling = 40.0 * cell.area * 1e4 * (state.temperature - t);
        step = cell.advance(&mut state, feed, load, 0.01);
    }
    (state, step)
}

#[test]
fn small_currents_follow_the_tafel_law_and_large_ones_the_supply() {
    let t = 353.15;
    let mut cell = Cell::laboratory(5e-4);
    cell.contact = 0.0;
    // A thick membrane keeps the seeping hydrogen away from the slope.
    cell.membrane.thickness = 500e-6;
    let at = |cell: &Cell, i: f64| {
        let mut f = feed(4e-4, 1.5 * BAR, t);
        let load = Load::Current(i * cell.area);
        let (s, step) = settle(cell, &mut f, t, load, 0.5);
        step.voltage + s.losses.resistance + s.losses.transport
    };
    let slope = at(&cell, 100.0) - at(&cell, 1000.0);
    let law = MOLAR * t / FARADAY * 10.0_f64.ln();
    println!(
        "{:.2} mV for ten times the current, law {:.2} mV",
        1e3 * slope,
        1e3 * law
    );
    assert!((slope / law - 1.0).abs() < 0.02);

    // At no voltage the thin gas at the catalyst sets the current: 4 F c / R.
    let mut cell = Cell::laboratory(5e-4);
    cell.film = 400.0;
    let mut f = feed(2e-3, 1.5 * BAR, t);
    let (_, step) = settle(&cell, &mut f, t, Load::Voltage(0.05), 2.0);
    let share = AIR_OXYGEN * (1.5 * BAR - saturation(t));
    let p = &cell.porous[1];
    let layer = p.thickness / (p.openness * p.gas * ATMOSPHERE / (1.5 * BAR));
    let law = 4.0 * FARADAY * share
        / (MOLAR * t)
        / (layer + cell.film + cell.electrodes[1].film / cell.electrodes[1].roughness);
    let found = step.current / cell.area;
    println!("largest current {found:.0} A/m2, law {law:.0} A/m2");
    assert!((found / law - 1.0).abs() < 0.04);
}

const AIR_OXYGEN: f64 = molla_fuelcell::cell::AIR;
