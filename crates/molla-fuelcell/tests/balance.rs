//! What comes in is found again: amounts, charge and energy under a changing load.

use molla_fuelcell::*;

fn close(name: &str, gap: f64, whole: f64) {
    println!("{name}: {:.2e} of {whole:.4e}", gap / whole);
    assert!((gap / whole).abs() < 1e-9, "{name}: {gap} of {whole}");
}

#[test]
fn a_cell_under_a_rising_load_keeps_every_mole_and_joule() {
    let cell = Cell::road(0.01);
    let t = 343.15;
    let mut feed = Feed::default().air(5e-4);
    feed.hydrogen = 9e-4;
    feed.damp = 2e-4;
    feed.moist = 1e-4;
    feed.temperature = [330.0, 338.0];
    feed.pressure = [1.7e5, 1.5e5];
    let mut state = cell.start(&feed, t);
    let (held, stored) = (cell.held(&state), cell.stored(&state));
    let mut starved = 0.0_f64;
    for k in 0..3000 {
        let load = Load::Current(0.07 * f64::from(k));
        feed.cooling = 60.0 * (state.temperature - t).max(0.0);
        cell.advance(&mut state, &feed, load, 0.01);
        starved = starved.max(0.07 * f64::from(k) - state.density.iter().sum::<f64>() * 0.01 / 8.0);
        let all = state
            .fuel
            .iter()
            .flatten()
            .chain(state.air.iter().flatten());
        assert!(
            all.chain(state.membrane.iter().flatten())
                .all(|x| *x >= 0.0)
        );
    }
    // The end asks for more current than the oxygen can give.
    assert!(starved > 5.0, "{starved}");
    let s = &state.tally;
    let now = cell.held(&state);
    let used = s.charge / (2.0 * FARADAY) + s.seeped;
    let gains = [-used, -0.5 * used, 0.0, used];
    for (k, name) in ["hydrogen", "oxygen", "nitrogen", "water"]
        .iter()
        .enumerate()
    {
        close(
            name,
            s.fed[k] + gains[k] - s.left[k] - (now[k] - held[k]),
            s.fed[k],
        );
    }
    close("water made", s.made - used, used);
    let gap =
        s.enthalpy_in - s.enthalpy_out - s.electric - s.cooling - (cell.stored(&state) - stored);
    close("energy", gap, s.electric);
    assert!(s.liquid > 0.0 && s.crossed != 0.0);
}

#[test]
fn heat_of_the_reaction_warms_the_cell_and_dries_the_water() {
    // Without gas flow and evaporation all heat of reaction and losses warms the solid parts.
    let cell = Cell::road(0.01);
    let mut feed = Feed::default().air(3e-4);
    feed.hydrogen = 6e-4;
    let t = 333.15;
    feed.temperature = [t; 2];
    feed.pressure = [1.5e5; 2];
    let mut state = cell.start(&feed, t);
    for _ in 0..1000 {
        cell.advance(&mut state, &feed, Load::Current(3.0), 0.01);
    }
    let s = state.tally;
    // Steam that left took its heat of evaporation along; the gases were warmed by the way.
    let steam = s.left[3] - s.liquid;
    let latent = 42.4e3 * steam;
    let warmed = cell.heat * cell.area * (state.temperature - t);
    println!(
        "heat {:.0} J, solid {warmed:.0} J, steam {latent:.0} J",
        s.heat
    );
    // The cell also gives power: a fifth of it counted as heat has to break the limit below.
    println!("electric {:.0} J, charge {:.0} C", s.electric, s.charge);
    assert!(0.2 * s.electric > 0.05 * s.heat);
    assert!((warmed + latent - s.heat).abs() < 0.05 * s.heat);
}

#[test]
fn a_stack_accounts_for_all_its_power() {
    let stack = Stack::road(100);
    stack.validate().unwrap();
    let mut state = stack.start(330.0);
    let (held, stored) = (stack.held(&state), stack.stored(&state));
    for k in 0..4000 {
        let wanted = if (k / 500) % 2 == 0 { 350.0 } else { 40.0 };
        stack.advance(&mut state, wanted, 0.005);
    }
    let s = state.tally;
    let now = stack.held(&state);
    let cell = state.cell.tally;
    let used = 100.0 * (cell.charge / (2.0 * FARADAY) + cell.seeped);
    close(
        "hydrogen",
        s.hydrogen - s.purged - used - (now[0] - held[0]),
        s.hydrogen,
    );
    let gap = s.drawn - s.exhaust - s.net - s.heat - (stack.stored(&state) - stored);
    close("energy", gap, s.fuel);
    close(
        "power",
        s.gross - s.compressor - s.pumps - s.converter - s.net,
        s.gross,
    );
    // Not a comparison: a boost converter of this size loses a few percent.
    let lost = s.converter / s.gross;
    println!("converter loses {:.1} %", 100.0 * lost);
    assert!((0.01..0.05).contains(&lost));
}
