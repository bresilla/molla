//! GPU WCSPH smoke test and CPU/GPU parity on free fluid.
//! Run with `make test-sph-gpu`.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_solvers::sph_oracle::SphOracle;
use molla_solvers::{SphConfig, SphSimulation};

fn engine() -> Engine {
    Engine::new_gpu().expect("GPU adapter required")
}

/// Lattice at `spacing` from `min` to at most `max`.
fn lattice(min: [f32; 3], max: [f32; 3], spacing: f32) -> Vec<[f32; 3]> {
    let n = |a: f32, b: f32| (((b - a) / spacing).floor() as i32 + 1).max(1);
    let mut v = Vec::new();
    for ix in 0..n(min[0], max[0]) {
        for iy in 0..n(min[1], max[1]) {
            for iz in 0..n(min[2], max[2]) {
                v.push([
                    min[0] + ix as f32 * spacing,
                    min[1] + iy as f32 * spacing,
                    min[2] + iz as f32 * spacing,
                ]);
            }
        }
    }
    v
}

fn widen(points: &[[f32; 3]]) -> Vec<[f64; 3]> {
    points
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect()
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-gpu`"]
fn column_in_the_domain_box_collapses_and_stays_bounded() {
    let engine = engine();
    let cfg = SphConfig::water();
    let mut sim = SphSimulation::new(&engine, cfg).expect("sph new");
    let particles = lattice([-0.40, 0.05, -0.15], [-0.05, 0.50, 0.15], cfg.h);
    sim.set_particles(engine.queue().unwrap(), &particles)
        .expect("set");
    for _ in 0..200 {
        sim.step_n(&engine, 2.0e-4, 4).expect("step");
    }
    let pos = sim.read_positions(&engine).expect("read");
    assert_eq!(pos.len(), particles.len());
    for (i, p) in pos.iter().enumerate() {
        for (k, &c) in p.iter().enumerate() {
            assert!(c.is_finite(), "particle {i} axis {k} non-finite: {c}");
            assert!(
                c >= cfg.domain_min[k] - 1e-3 && c <= cfg.domain_max[k] + 1e-3,
                "particle {i} left the domain on axis {k}: {c}"
            );
        }
    }
    let min_y = pos.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    assert!(
        min_y < 0.2,
        "fluid never fell toward the floor (min_y={min_y})"
    );
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-gpu`"]
fn a_run_longer_than_one_submission_takes_every_substep() {
    let engine = engine();
    let cfg = SphConfig::water();
    let mut sim = SphSimulation::new(&engine, cfg).expect("sph new");
    let queue = engine.queue().unwrap().clone();
    let device = engine.device().unwrap().clone();
    sim.set_particles(&queue, &[[0.0, 0.5, 0.0]]).expect("set");
    let (dt, substeps) = (1.0e-4_f32, 150);
    sim.step_n(&engine, dt, substeps).expect("step");
    let v = sim.read_velocities_with(&device, &queue).expect("read")[0];
    let free_fall = cfg.gravity[1] * dt * substeps as f32;
    assert!(
        (v[1] - free_fall).abs() < 1.0e-4 * free_fall.abs(),
        "a lone droplet fell at {} m/s after {substeps} substeps, free fall gives {free_fall}",
        v[1]
    );
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-gpu`"]
fn density_matches_the_cpu_reference() {
    let engine = engine();
    let cfg = SphConfig::water();
    let particles = lattice([-0.10, 0.30, -0.10], [0.05, 0.45, 0.05], cfg.h);
    let mut sim = SphSimulation::new(&engine, cfg).expect("sph new");
    sim.set_particles(engine.queue().unwrap(), &particles)
        .expect("set");
    sim.step_n(&engine, 1.0e-4, 1).expect("step");
    let gpu = sim.read_densities(&engine).expect("read densities");
    let mut oracle = SphOracle::from_config(&cfg, &widen(&particles), &[]);
    oracle.compute_density();
    for (i, (g, o)) in gpu.iter().zip(&oracle.density).enumerate() {
        let rel = ((*g as f64) - o).abs() / o.max(1e-6);
        assert!(rel < 5.0e-3, "density[{i}] gpu={g} cpu={o}");
    }
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-gpu`"]
fn trajectory_matches_the_cpu_reference() {
    let engine = engine();
    let cfg = SphConfig::water();
    let particles = lattice([-0.08, 0.30, -0.08], [0.04, 0.42, 0.04], cfg.h);
    let mut sim = SphSimulation::new(&engine, cfg).expect("sph new");
    sim.set_particles(engine.queue().unwrap(), &particles)
        .expect("set");
    let mut oracle = SphOracle::from_config(&cfg, &widen(&particles), &[]);
    let dt = 1.0e-4_f32;
    for _ in 0..20 {
        sim.step_n(&engine, dt, 1).expect("step");
        oracle.step(dt as f64);
    }
    let gpu = sim.read_positions(&engine).expect("read");
    for (i, (g, o)) in gpu.iter().zip(&oracle.pos).enumerate() {
        let drift = (0..3)
            .map(|k| (g[k] as f64 - o[k]).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(drift < 1.0e-4, "particle[{i}] CPU/GPU drift {drift}");
    }
}
