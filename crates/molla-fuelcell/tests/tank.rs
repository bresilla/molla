//! Hydrogen in the tank against the tables of the NIST WebBook, and against its own balance.

use molla_combustion::Ambient;
use molla_combustion::molecule::H2;
use molla_fuelcell::tank::{compressibility, density, energy, enthalpy};
use molla_fuelcell::*;

const MEGA: f64 = 1e6;

/// Temperature, pressure in MPa, density in kg/m³, internal energy and enthalpy in kJ/kg.
const TABLE: [[f64; 5]; 15] = [
    [233.15, 1.0, 1.0331, 2046.4, 3014.4],
    [233.15, 11.0, 10.618, 2006.5, 3042.5],
    [233.15, 31.0, 26.039, 1950.0, 3140.6],
    [233.15, 51.0, 37.670, 1916.1, 3269.9],
    [233.15, 71.0, 46.778, 1896.4, 3414.2],
    [288.15, 1.0, 0.83640, 2597.0, 3792.5],
    [288.15, 11.0, 8.6673, 2568.8, 3838.0],
    [288.15, 31.0, 21.734, 2528.0, 3954.3],
    [288.15, 51.0, 32.105, 2502.9, 4091.4],
    [288.15, 71.0, 40.558, 2488.4, 4239.0],
    [358.15, 1.0, 0.67347, 3315.2, 4800.0],
    [358.15, 11.0, 7.0402, 3296.8, 4859.3],
    [358.15, 31.0, 18.001, 3270.2, 4992.3],
    [358.15, 51.0, 27.074, 3254.3, 5138.0],
    [358.15, 71.0, 34.730, 3246.0, 5290.3],
];

#[test]
fn density_and_energy_match_the_nist_tables() {
    let kilo = 1e-3 / H2.mass;
    let mut worst = [0.0_f64; 3];
    for isotherm in TABLE.chunks(5) {
        let first = isotherm[0];
        for [t, p, rho, u, h] in isotherm.iter().copied() {
            let ours = density(t, p * MEGA);
            worst[0] = worst[0].max((ours / rho - 1.0).abs());
            let from = first[1] * MEGA;
            let du = kilo * (energy(t, p * MEGA) - energy(t, from));
            let dh = kilo * (enthalpy(t, p * MEGA) - enthalpy(t, from));
            println!(
                "{t} K {p:4.0} MPa: {ours:7.4} kg/m3 of {rho:7.4}, energy {du:7.2} of {:7.2}, enthalpy {dh:7.2} of {:7.2} kJ/kg",
                u - first[3],
                h - first[4]
            );
            // Against the change over the whole range of pressure on this isotherm.
            let last = isotherm[4];
            worst[1] = worst[1].max(((du - (u - first[3])) / (last[3] - first[3])).abs());
            worst[2] = worst[2].max(((dh - (h - first[4])) / (last[4] - first[4])).abs());
        }
    }
    println!(
        "off by at most: density {:.2e}, energy {:.2e}, enthalpy {:.2e}",
        worst[0], worst[1], worst[2]
    );
    assert!(worst[0] < 1e-3);
    assert!(worst[1] < 0.01 && worst[2] < 0.01);
    // Test point of the paper of the equation.
    assert!((compressibility(300.0, 10.0 * MEGA) - 1.059_852_82).abs() < 1e-7);
    // An ideal gas is far off at 700 bar.
    assert!(compressibility(288.15, 70.0 * MEGA) > 1.4);
}

/// Changes of density (kg/m³) and molar energy and enthalpy with temperature and pressure.
struct Slopes {
    density: [f64; 2],
    energy: [f64; 2],
    enthalpy: f64,
}

fn slopes(t: f64, p: f64) -> Slopes {
    let (dt, dp) = (0.01, 1e-4 * p);
    let warm = |f: fn(f64, f64) -> f64| (f(t + dt, p) - f(t - dt, p)) / (2.0 * dt);
    let press = |f: fn(f64, f64) -> f64| (f(t, p + dp) - f(t, p - dp)) / (2.0 * dp);
    Slopes {
        density: [warm(density), press(density)],
        energy: [warm(energy), press(energy)],
        enthalpy: warm(enthalpy),
    }
}

/// Temperature after a change of pressure without heat, from `dT/dp = T (dv/dT) / cp`.
fn isentrope(mut t: f64, from: f64, to: f64) -> f64 {
    let rate = |t: f64, p: f64| {
        let s = slopes(t, p);
        -t * s.density[0] / density(t, p).powi(2) * H2.mass / s.enthalpy
    };
    let steps = 2000;
    let h = (to - from) / f64::from(steps);
    for k in 0..steps {
        let p = from + h * f64::from(k);
        let half = t + 0.5 * h * rate(t, p);
        t += h * rate(half, p + 0.5 * h);
    }
    t
}

/// Gas and wall temperature of an emptying tank, summed up in small steps from
/// `n cv dT = heat - n' T (dp/dT) v`, with the wall as a second store of heat.
fn small_sum(tank: &Tank, start: f64, warm: f64, rate: f64, seconds: f64) -> [f64; 3] {
    let (mut t, mut wall, mut p) = (warm, warm, start);
    let mut n = density(t, p) * tank.volume / H2.mass;
    let h = 0.02;
    for _ in 0..(seconds / h).round() as usize {
        let s = slopes(t, p);
        let rise = -s.density[0] / s.density[1];
        let cv = s.energy[0] + s.energy[1] * rise;
        let heat = tank.inside * (wall - t);
        t += h * (heat - rate * t * rise * tank.volume / n) / (n * cv);
        wall += h * (tank.outside * (warm - wall) - heat) / tank.wall;
        n -= h * rate;
        for _ in 0..4 {
            p -= (density(t, p) - n * H2.mass / tank.volume) / slopes(t, p).density[1];
        }
    }
    [t, wall, p]
}

#[test]
fn an_emptying_tank_cools_between_the_isentrope_and_its_wall() {
    let tank = Tank::wound(0.122);
    let warm = 288.15;
    for rate in [0.25, 1.0] {
        let mut state = tank.filled(70.0 * MEGA, warm);
        let (amount, stored) = (state.amount, tank.stored(&state));
        let seconds = 1200.0;
        for _ in 0..1200 {
            tank.draw(&mut state, rate, warm, 1.0);
        }
        let lowest = isentrope(warm, 70.0 * MEGA, state.pressure);
        let sum = small_sum(&tank, 70.0 * MEGA, warm, rate, seconds);
        println!(
            "{:.2} g/s: {:.1} bar, {:.2} K, wall {:.2} K; sum in small steps {:.1} bar, {:.2} K, {:.2} K; isentrope {lowest:.1} K",
            1e3 * rate * H2.mass,
            state.pressure * 1e-5,
            state.temperature,
            state.wall,
            sum[2] * 1e-5,
            sum[0],
            sum[1],
        );
        assert!(state.temperature > lowest && state.temperature < state.wall);
        assert!((state.temperature - sum[0]).abs() < 0.2 && (state.wall - sum[1]).abs() < 0.2);
        assert!((amount - state.taken - state.amount).abs() < 1e-9 * amount);
        let gap = stored + state.warmed - state.carried - tank.stored(&state);
        assert!(gap.abs() < 1e-8 * stored.abs(), "{gap}");
        // The state it reports has the energy it holds.
        let held = state.amount * energy(state.temperature, state.pressure);
        assert!((held - state.energy).abs() < 1.0);
    }

    // Both ends: no heat from the wall, and a wall that gives all the gas asks for.
    let ends = |inside: f64, wall: f64| {
        let tank = Tank {
            inside,
            wall,
            outside: 0.0,
            ..tank
        };
        let mut state = tank.filled(70.0 * MEGA, warm);
        for _ in 0..1200 {
            tank.draw(&mut state, 1.0, warm, 1.0);
        }
        state
    };
    let bare = ends(0.0, 85e3);
    let law = isentrope(warm, 70.0 * MEGA, bare.pressure);
    println!("no heat {:.2} K, isentrope {law:.2} K", bare.temperature);
    assert!((bare.temperature - law).abs() < 0.1);
    let endless = ends(1e5, 1e12);
    assert!(
        (endless.temperature - warm).abs() < 0.1,
        "{}",
        endless.temperature
    );
    // From 71 MPa and 288.15 K to 233.15 K, where the entropy of the table is again
    // 25.545 J/(g K): between 31 MPa (25.928) and 41 MPa (24.720).
    let table = 31.0 * (41.0_f64 / 31.0).powf((25.928 - 25.545) / (25.928 - 24.720));
    let found = isentrope(warm, 71.0 * MEGA, table * MEGA);
    println!("isentrope of the table 233.15 K, here {found:.2} K");
    assert!((found - 233.15).abs() < 0.5);
}

#[test]
fn a_filling_tank_warms_and_keeps_its_energy() {
    // Thin gas into an almost empty tank without heat to the wall: the enthalpy of the supply
    // becomes the internal energy of the end.
    let bare = Tank {
        inside: 0.0,
        ..Tank::wound(0.122)
    };
    let supply = Ambient {
        pressure: 1e4,
        temperature: 300.0,
    };
    let first = bare.filled(10.0, 300.0);
    let mut state = first;
    for _ in 0..400 {
        bare.fill(&mut state, 1e-3, supply, 300.0, 1.0);
    }
    println!("thin gas ends at {:.1} K, supply 300 K", state.temperature);
    let gained = state.amount * energy(state.temperature, state.pressure) - first.energy;
    let brought = 0.4 * enthalpy(300.0, 1e4);
    assert!((gained - brought).abs() < 1e-3);
    // Heat capacities of an ideal gas of two atoms: 7/5 of the temperature.
    assert!((state.temperature / 300.0 - 1.4).abs() < 0.02);

    // A car at the pump: from 20 bar to 700 bar with gas at -40 C.
    let tank = Tank::wound(0.122);
    let mut state = tank.filled(2.0 * MEGA, 288.15);
    let (amount, stored) = (state.amount, tank.stored(&state));
    let mut seconds = 0;
    while state.pressure < 70.0 * MEGA {
        let supply = Ambient {
            pressure: state.pressure + 2.0 * MEGA,
            temperature: 233.15,
        };
        tank.fill(&mut state, 12.0, supply, 288.15, 1.0);
        seconds += 1;
        assert!(seconds < 1000);
    }
    println!(
        "{:.2} kg after {seconds} s, gas {:.1} K, wall {:.1} K",
        state.mass(),
        state.temperature,
        state.wall
    );
    assert!((state.amount - amount + state.taken).abs() < 1e-9 * state.amount);
    let gap = stored + state.warmed - state.carried - tank.stored(&state);
    assert!(gap.abs() < 1e-8 * stored.abs(), "{gap}");
    assert!(state.temperature > state.wall && state.wall > 288.15);
}
