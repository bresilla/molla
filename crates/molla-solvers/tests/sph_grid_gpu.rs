//! The particle grid of the GPU SPH solver in domains with three different sides.
//! Run with `make test-sph-grid-gpu`.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_solvers::{SphConfig, SphSimulation};
use std::f64::consts::PI;

/// Cubic spline of `sph.wgsl`.
fn kernel(r: f64, h: f64) -> f64 {
    let (q, sigma) = (r / h, 1.0 / (PI * h.powi(3)));
    if q < 1.0 {
        sigma * (1.0 - 1.5 * q * q + 0.75 * q.powi(3))
    } else if q < 2.0 {
        sigma * 0.25 * (2.0 - q).powi(3)
    } else {
        0.0
    }
}

/// The density of every particle is the sum over all of them, whichever side is the longest.
#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-grid-gpu`"]
fn densities_are_the_sum_over_every_pair_whichever_side_is_long() {
    let engine = Engine::new_gpu().expect("GPU adapter required");
    let queue = engine.queue().unwrap().clone();
    for size in [[24, 7, 4], [5, 26, 8], [6, 4, 22]] {
        let s = 0.0125_f32;
        let cfg = SphConfig {
            max_particles: 4096,
            domain_min: [0.0; 3],
            domain_max: size.map(|n| n as f32 * s),
            gravity: [0.0; 3],
            ..SphConfig::water().with_spacing(s)
        };
        let mut points = Vec::new();
        for i in 0..size.iter().product::<i32>() {
            let at = [i % size[0], i / size[0] % size[1], i / size[0] / size[1]];
            let off = [i * 7 % 11, i * 5 % 13, i * 3 % 7].map(|k| k as f32 / 40.0);
            points.push(std::array::from_fn(|k| (at[k] as f32 + 0.3 + off[k]) * s));
        }
        let (h, mass) = (f64::from(cfg.h), f64::from(cfg.particle_mass));
        let mut sim = SphSimulation::new(&engine, cfg).unwrap();
        sim.set_particles(&queue, &points).unwrap();
        sim.step(&engine, 1e-9).unwrap();
        let densities = sim.read_densities(&engine).unwrap();
        for (p, density) in points.iter().zip(densities) {
            let pair = |q: &[f32; 3]| {
                let r = (0..3).map(|k| f64::from(p[k] - q[k]).powi(2)).sum::<f64>();
                mass * kernel(r.sqrt(), h)
            };
            let sum: f64 = points.iter().map(pair).sum();
            assert!(
                (f64::from(density) / sum - 1.0).abs() < 1e-5,
                "{size:?}: {density} at {p:?}, not {sum}"
            );
        }
    }
}
