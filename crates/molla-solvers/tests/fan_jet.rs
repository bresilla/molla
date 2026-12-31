//! Jet of a fan on the air grid: momentum of the air against the thrust, and the push on a sail.

use molla_math::Vec3;
use molla_solvers::airflow::{AirConfig, AirForces, AirState, Grid, RotorDisk};

const THRUST: f64 = 4.3;
const RADIUS: f64 = 0.25;
const FAN: Vec3 = Vec3::new(0.6, 0.7, 0.0);
const DT: f64 = 1.0 / 120.0;

fn air(spacing: f64) -> AirState {
    let cells = [3.2, 1.5, 1.5].map(|l: f64| (l / spacing).round() as usize);
    let origin = Vec3::new(0.0, 0.0, -0.5 * cells[2] as f64 * spacing);
    let grid = Grid::new(cells, spacing, origin).unwrap();
    AirState::new(AirConfig {
        pressure_sweeps: 80,
        ..AirConfig::new(grid)
    })
    .unwrap()
}

fn fan(forces: &mut AirForces) {
    let disk = RotorDisk {
        center: FAN,
        axis: -Vec3::X,
        radius: RADIUS,
        thrust: THRUST,
        air_torque: 0.0,
    };
    forces.add_rotor(disk).unwrap();
}

/// Momentum of the air along X, N s.
fn momentum(air: &AirState) -> f64 {
    let config = air.config();
    let sum: f64 = air.face_velocities().iter().map(|v| v.x).sum();
    sum * config.density * config.grid.spacing().powi(3)
}

/// Momentum and pressure through the plane at `x`, N.
fn flow(air: &AirState, x: f64) -> f64 {
    let config = air.config();
    let (g, h) = (config.grid, config.grid.spacing());
    let mut sum = 0.0;
    for j in 0..g.cells()[1] {
        for k in 0..g.cells()[2] {
            let at = g.origin() + Vec3::new(0.0, (j as f64 + 0.5) * h, (k as f64 + 0.5) * h);
            let u = air.velocity_at(at.with_x(x)).unwrap().x;
            let [nx, ny, _] = g.cells();
            let cell = (k * (ny + 1) + j) * (nx + 1) + ((x - g.origin().x) / h) as usize;
            sum += (config.density * u * u + air.pressures()[cell]) * h * h;
        }
    }
    sum
}

/// Push of the air on a square sail of 0.4 m at `x`, put back into the air, N.
fn sail(air: &AirState, forces: &mut AirForces, x: f64) -> f64 {
    const SIDE: usize = 8;
    let area = (0.4 / SIDE as f64).powi(2);
    let mut push = 0.0;
    for j in 0..SIDE {
        for k in 0..SIDE {
            let place = |i: usize| (i as f64 + 0.5) / SIDE as f64 - 0.5;
            let at = Vec3::new(x, FAN.y + 0.4 * place(j), 0.4 * place(k));
            let u = air.velocity_at(at).unwrap().x;
            let force = 0.5 * air.config().density * 1.17 * area * u * u.abs();
            forces.add(at, -Vec3::X * force).unwrap();
            push += force;
        }
    }
    push
}

#[test]
fn the_air_gains_what_the_fan_pushes() {
    let mut air = air(0.05);
    let mut forces = AirForces::new(air.config().grid);
    fan(&mut forces);
    for _ in 0..18 {
        air.step(DT, &forces).unwrap();
    }
    let share = momentum(&air) / (THRUST * 18.0 * DT);
    println!("after 0.15 s the air holds {share:.4} of thrust times time");
    for _ in 18..180 {
        air.step(DT, &forces).unwrap();
    }
    let ideal = 2.0 * (THRUST / (2.0 * 1.225 * std::f64::consts::PI * RADIUS * RADIUS)).sqrt();
    // Across the jet 0.6 m behind the fan; at the open edges the grid speeds the air up.
    let mut fastest: f64 = 0.0;
    for j in -12..=12 {
        for k in -12..=12 {
            let aside = Vec3::new(0.6, f64::from(j), f64::from(k)) * Vec3::new(1.0, 0.025, 0.025);
            fastest = fastest.max(air.velocity_at(FAN + aside).unwrap().x);
        }
    }
    let through: Vec<f64> = [0.3, 0.6, 0.9, 1.5]
        .map(|d| flow(&air, FAN.x + d) / THRUST)
        .to_vec();
    println!("fastest {fastest:.2} m/s, by hand {ideal:.2}");
    println!("momentum and pressure over thrust, 0.3 to 1.5 m behind the fan: {through:.3?}");
    println!("{:?}", air.diagnostics());
    assert!((share - 1.0).abs() < 0.05, "{share}");
    assert!((through[1] - 1.0).abs() < 0.20, "{through:?}");
    assert!((fastest / ideal - 1.0).abs() < 0.25, "{fastest}");
}

/// Push on a fixed sail 0.9 m behind the fan after 1.5 s, N.
fn pushed(spacing: f64) -> f64 {
    let mut air = air(spacing);
    let grid = air.config().grid;
    let (mut push, mut back) = (0.0, 0.0);
    for _ in 0..180 {
        let mut forces = AirForces::new(grid);
        push = sail(&air, &mut forces, FAN.x + 0.9);
        back = forces.wrench(FAN).0.x;
        fan(&mut forces);
        air.step(DT, &forces).unwrap();
    }
    println!(
        "cells {spacing}: push {push:.3} N, {:.3} of the thrust",
        push / THRUST
    );
    assert!((push + back).abs() < 1e-9 && push > 0.0 && push < THRUST);
    push
}

#[test]
fn a_sail_in_the_jet_gets_less_than_the_thrust() {
    pushed(0.05);
}

#[test]
#[ignore = "takes minutes on the processor; push on finer cells"]
fn finer_cells_push_a_sail_the_same() {
    let pushes = [0.05, 0.035].map(pushed);
    assert!((pushes[0] / pushes[1] - 1.0).abs() < 0.15, "{pushes:?}");
}
