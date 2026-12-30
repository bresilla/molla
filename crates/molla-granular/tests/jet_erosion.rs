//! A rocket jet on lunar soil against closed forms and Metzger's landing of 7.5 t.

use glam::DVec3;
use molla_granular::{Dust, ErodibleSoil, Exhaust, Gas, GasLayer, Jet, LightGrain};
use std::f64::consts::{PI, TAU};

const MOON: f64 = 1.62;
/// Speed that the exhaust reaches in a vacuum, sqrt(2 g / (g - 1) R T), m/s.
const VACUUM: f64 = 3208.7;

fn landing_jet(height: f64) -> Jet {
    Jet {
        exhaust: Exhaust::STORABLE,
        exit_radius: 0.8,
        exit_mach: 5.0,
        thrust: 7500.0 * MOON,
        height,
    }
}

fn near(value: f64, expected: f64, share: f64, what: &str) {
    let error = (value / expected - 1.0).abs();
    assert!(error < share, "{what}: {value} against {expected}");
}

#[test]
fn ground_pressure_sums_to_the_thrust() {
    for height in [3.0, 10.0, 31.5] {
        let jet = landing_jet(height);
        let width = height * 1e-3;
        let push: f64 = (0..40_000)
            .map(|i| (f64::from(i) + 0.5) * width)
            .map(|r| jet.pressure(r) * TAU * r * width)
            .sum();
        near(push, jet.thrust, 1e-5, "force on the ground");
    }
}

#[test]
fn near_the_ground_the_nozzle_caps_the_pressure() {
    let jet = landing_jet(1.0);
    near(
        jet.centre_pressure(),
        jet.thrust / (PI * 0.64),
        1e-12,
        "cap",
    );
}

#[test]
fn dynamic_pressure_peaks_where_roberts_says() {
    let jet = landing_jet(10.0);
    let pressure = |r: f64| {
        let gas = jet.at(DVec3::X * r);
        gas.density * gas.velocity.length_squared()
    };
    let peak = (1..100_000)
        .map(|i| f64::from(i) * 1e-4)
        .max_by(|a, b| pressure(*a).total_cmp(&pressure(*b)))
        .unwrap();
    let (g, k) = (1.3f64, 1.3 * 0.3 * 25.0);
    let expected = 10.0 * (g.powf(2.0 * g / ((g - 1.0) * (k + 4.0))) - 1.0).sqrt();
    near(peak, expected, 1e-4, "radius of the peak");
}

#[test]
fn gas_runs_outward_and_never_beats_the_vacuum_speed() {
    let gas = landing_jet(5.0).at(DVec3::new(30.0, 0.0, -40.0));
    let speed = gas.velocity.length();
    assert!(speed < VACUUM && speed > 0.9 * VACUUM, "{speed} m/s");
    near(gas.velocity.x / gas.velocity.z, -0.75, 1e-9, "direction");
    assert_eq!(gas.velocity.y, 0.0);
}

/// Largest energy flux on the ground with the nozzle at `height`, W/m².
fn strongest(height: f64) -> f64 {
    (1..600)
        .map(|i| landing_jet(height).energy_flux(f64::from(i) * 0.1, ErodibleSoil::LUNAR.lift))
        .fold(0.0, f64::max)
}

/// Eroded mass in kg and deepest point in m after a landing from 40 m to 1 m.
fn land(soil: ErodibleSoil) -> (f64, f64) {
    let (dt, growth) = (0.05, 1.03f64);
    let rings: Vec<(f64, f64)> = (0..170)
        .map(|i| 0.05 * growth.powi(i))
        .scan(0.0, |edge, width| {
            let centre = *edge + 0.5 * width;
            *edge += width;
            Some((centre, width))
        })
        .collect();
    let mut depth = vec![0.0; rings.len()];
    let (mut mass, mut height) = (0.0, 40.0);
    while height > 1.0 {
        let jet = landing_jet(height);
        for ((radius, width), depth) in rings.iter().zip(&mut depth) {
            let energy = jet.energy_flux(*radius, soil.lift);
            let rate = soil.rate(energy, *depth, MOON);
            mass += rate * TAU * radius * width * dt;
            *depth += rate / soil.density(*depth) * dt;
        }
        height -= (height / 12.0).clamp(0.5, 1.0) * dt;
    }
    (mass, depth.into_iter().fold(0.0, f64::max))
}

#[test]
fn landing_digs_what_the_paper_digs() {
    let table = [
        (0.0027, 27.0, 10.7e3, 0.04),
        (0.0035, 37.4, 15.3e3, 0.06),
        (0.0042, 62.6, 25.7e3, 0.12),
    ];
    for (efficiency, firming, mass, depth) in table {
        let (blown, dug) = land(ErodibleSoil {
            efficiency,
            firming,
            threshold: strongest(31.5),
            ..ErodibleSoil::LUNAR
        });
        println!("firming {firming}: {blown:.0} kg of {mass}, {dug:.4} m of {depth}");
        near(blown, mass, 0.12, "eroded mass");
        near(dug, depth, 0.12, "deepest point");
    }
}

#[test]
fn dust_starts_to_blow_at_the_observed_height() {
    let soil = ErodibleSoil::LUNAR;
    let start = (100..500)
        .rev()
        .map(|i| f64::from(i) * 0.1)
        .find(|h| strongest(*h) > soil.threshold)
        .unwrap();
    println!("dust starts at {start} m");
    near(start, 31.5, 0.05, "height of the first dust");
}

#[test]
fn still_ground_below_the_threshold_and_firmer_ground_below() {
    let soil = ErodibleSoil::LUNAR;
    assert_eq!(soil.rate(0.12, 0.0, MOON), 0.0);
    let expected = 1300.0 * 0.0035 * (10.0 - 0.123) / (1300.0 * MOON * 3e-4 + 0.376);
    near(
        soil.rate(10.0, 0.0, MOON),
        expected,
        1e-12,
        "rate at the top",
    );
    assert!(soil.rate(10.0, 0.05, MOON) < 0.05 * expected);
    near(soil.density(10.0), 1800.0, 1e-9, "deep density");
}

const AIR: Gas = Gas {
    velocity: DVec3::ZERO,
    density: 1.2,
    thermal_speed: 468.0,
    viscosity: 1.8e-5,
};

#[test]
fn thin_gas_drags_as_single_molecules() {
    let grain = LightGrain {
        diameter: 5.0e-5,
        density: 3100.0,
    };
    let gas = Gas {
        density: 1e-6,
        ..AIR
    };
    let slow = 4.0 / 3.0 * 468.0 * 1.5 * 1e-6 / (3100.0 * 5.0e-5);
    near(grain.drag_rate(&gas, 0.01), slow, 1e-6, "slow grain");
    let fast = 2.0 * 0.75 * 1e-6 * 1e5 / (3100.0 * 5.0e-5);
    near(grain.drag_rate(&gas, 1e5), fast, 1e-4, "fast grain");
}

#[test]
fn dense_gas_drags_as_stokes_says() {
    let grain = LightGrain {
        diameter: 1.0e-5,
        density: 2650.0,
    };
    let stokes = 18.0 * AIR.viscosity / (2650.0 * 1e-10);
    near(grain.drag_rate(&AIR, 1e-4), stokes, 1e-3, "Stokes drag");
    assert_eq!(grain.drag_rate(&Gas::default(), 100.0), 0.0);
}

/// Grains of `mass` each, five sizes, spread over the ground around the nozzle.
fn dust(count: u32, mass: f64) -> Vec<Dust> {
    (0..count)
        .map(|i| {
            let turn = f64::from(i) * 2.399;
            let radius = 0.3 + 6.0 * (f64::from(i) / f64::from(count)).sqrt();
            Dust {
                position: DVec3::new(radius * turn.cos(), 0.0, radius * turn.sin()),
                velocity: DVec3::ZERO,
                grain: LightGrain {
                    diameter: 3.0e-5 * f64::from(1 + i % 5),
                    density: 3100.0,
                },
                mass,
                rise: 0.0,
            }
        })
        .collect()
}

fn outward_speed(d: &Dust) -> f64 {
    d.velocity.dot(d.position.with_y(0.0).normalize_or_zero())
}

#[test]
fn dust_gets_what_the_gas_loses() {
    let jet = landing_jet(3.0);
    let full = jet.push_through(10.0);
    for mass in [1e-4, 1e-2, 1.0] {
        let mut layer = GasLayer::new(16, 40, 10.0);
        let mut cloud = dust(2000, mass);
        let mut given = 0.0;
        for _ in 0..50 {
            given += (full - layer.blow(&jet, DVec3::ZERO, &mut cloud, 1e-3)) * 1e-3;
        }
        let taken: f64 = cloud.iter().map(|d| d.mass * outward_speed(d)).sum();
        println!(
            "{mass} kg a grain: the dust took {:.1} %",
            2e3 * given / full
        );
        near(taken, given, 1e-9, "momentum of the dust");
        assert!(given <= full * 0.05, "{given} N s of {full} N");
    }
}

#[test]
fn heavy_dust_takes_nearly_all_the_push_and_light_dust_none() {
    let jet = landing_jet(3.0);
    let share = |mass: f64| {
        let mut layer = GasLayer::new(16, 40, 10.0);
        let mut cloud = dust(2000, mass);
        let mut left = 0.0;
        for _ in 0..20 {
            left = layer.blow(&jet, DVec3::ZERO, &mut cloud, 1e-3);
        }
        1.0 - left / jet.push_through(10.0)
    };
    assert!(share(1e-6) < 0.01, "{}", share(1e-6));
    assert!(share(10.0) > 0.9, "{}", share(10.0));
}

#[test]
fn fine_grains_outrun_coarse_ones_in_the_same_gas() {
    let jet = landing_jet(3.0);
    let speeds = |mass: f64| {
        let mut layer = GasLayer::new(16, 40, 10.0);
        let mut cloud = dust(2000, mass);
        for _ in 0..30 {
            layer.blow(&jet, DVec3::ZERO, &mut cloud, 1e-3);
        }
        [1.0, 5.0].map(|size| {
            let mut own: Vec<f64> = cloud
                .iter()
                .filter(|d| (d.grain.diameter / 3.0e-5 - size).abs() < 0.1)
                .map(outward_speed)
                .collect();
            own.sort_by(f64::total_cmp);
            own[own.len() / 2]
        })
    };
    let (alone, crowded) = (speeds(1e-6), speeds(0.05));
    println!("30 and 150 um: alone {alone:.1?} m/s, crowded {crowded:.1?} m/s");
    assert!(alone[0] > 2.0 * alone[1]);
    assert!(crowded[0] > 1.5 * crowded[1]);
    assert!(crowded[0] < alone[0]);
}

#[test]
fn outward_push_stays_below_flow_times_vacuum_speed() {
    let jet = landing_jet(3.0);
    let limit = jet.mass_flow() * VACUUM;
    near(jet.flow_through(1e4), jet.mass_flow(), 1e-6, "whole flow");
    let pushes: Vec<f64> = (1..400)
        .map(|i| jet.push_through(f64::from(i) * 0.1))
        .collect();
    assert!(pushes.windows(2).all(|p| p[0] < p[1]));
    let last = pushes[pushes.len() - 1];
    println!(
        "push {last:.0} N, limit {limit:.0} N, thrust {:.0} N",
        jet.thrust
    );
    assert!(last < limit && last > jet.thrust);
}

#[test]
fn dust_flies_a_parabola_without_gas() {
    let jet = Jet {
        thrust: 0.0,
        ..landing_jet(3.0)
    };
    let mut cloud = dust(1, 0.1);
    let start = cloud[0].position;
    cloud[0].velocity = DVec3::new(300.0, 12.0, -40.0);
    let mut layer = GasLayer::new(8, 10, 10.0);
    for _ in 0..1000 {
        layer.blow(&jet, DVec3::NEG_Y * MOON, &mut cloud, 0.01);
    }
    let expected = start + DVec3::new(3000.0, 120.0 - 50.0 * MOON, -400.0);
    assert!((cloud[0].position - expected).length() < 1e-8);
}

#[test]
fn gas_inside_a_circle_is_the_share_of_the_jet_that_struck_there() {
    let jet = landing_jet(10.0);
    let width = 1e-3;
    for radius in [2.0, 5.0, 12.0] {
        let push: f64 = (0..(radius / width) as u32)
            .map(|i| (f64::from(i) + 0.5) * width)
            .map(|r| jet.pressure(r) * TAU * r * width)
            .sum();
        let share = jet.flow_through(radius) / jet.mass_flow();
        near(share, push / jet.thrust, 1e-5, "share of the gas");
    }
}

#[test]
fn viscosity_falls_with_the_root_of_the_temperature() {
    let jet = landing_jet(10.0);
    let (hot, cool) = (jet.at(DVec3::ZERO), jet.at(DVec3::X * 15.0));
    near(hot.viscosity, 7.5e-5, 1e-12, "viscosity in the chamber");
    let colder = cool.thermal_speed / hot.thermal_speed;
    assert!(colder < 0.7, "{colder}");
    near(cool.viscosity / hot.viscosity, colder, 1e-9, "viscosity");
}

/// Share of its speed that the gas keeps 5 m from the axis with grains of `mass` each in it. The
/// gas there must be denser by as much as it is slower.
fn kept_with(mass: f64) -> f64 {
    let jet = landing_jet(3.0);
    let mut layer = GasLayer::new(16, 40, 10.0);
    let mut cloud = dust(2000, mass);
    for _ in 0..20 {
        layer.blow(&jet, DVec3::ZERO, &mut cloud, 1e-3);
    }
    let place = DVec3::new(4.0, 0.0, 3.0);
    let (clean, laden) = (jet.at(place), layer.at(&jet, place));
    let kept = laden.velocity.length() / clean.velocity.length();
    println!("{mass} kg a grain: the gas keeps {kept:.4} of its speed");
    near(laden.density * kept, clean.density, 1e-9, "density");
    kept
}

#[test]
fn laden_gas_is_slower_and_denser_by_as_much() {
    let kept = kept_with(5e-3);
    assert!((0.05..0.95).contains(&kept), "{kept}");
}

#[test]
fn nearly_stopped_gas_is_denser_by_as_much_too() {
    let kept = kept_with(0.05);
    assert!((1e-4..0.01).contains(&kept), "{kept}");
}
