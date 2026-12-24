//! GPU divergence-free SPH at five times the WCSPH time step: still water in
//! a tank and the Martin & Moyce (1952) dam break, each with the fluid's
//! density error held under 0.1%. Run with `make test-sph-dfsph-gpu`.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_math::Vec3;
use molla_solvers::sph::{DfsphSettings, PressureSolver};
use molla_solvers::{SphConfig, SphSimulation, box_tank_walls};

/// DFSPH step as a multiple of [`SphConfig::stable_dt`].
const STEP_FACTOR: f32 = 5.0;
/// Largest mean compression allowed, as a fraction of `rho0`.
const DENSITY_TOLERANCE: f64 = 1e-3;

fn engine() -> Engine {
    Engine::new_gpu().expect("GPU adapter required")
}

/// Cell-centred lattice filling `[min, max]` at `spacing`.
fn fill(min: [f32; 3], max: [f32; 3], spacing: f32) -> Vec<[f32; 3]> {
    let n = |k: usize| ((max[k] - min[k]) / spacing).round().max(1.0) as i32;
    let mut v = Vec::new();
    for ix in 0..n(0) {
        for iy in 0..n(1) {
            for iz in 0..n(2) {
                v.push([
                    min[0] + (ix as f32 + 0.5) * spacing,
                    min[1] + (iy as f32 + 0.5) * spacing,
                    min[2] + (iz as f32 + 0.5) * spacing,
                ]);
            }
        }
    }
    v
}

/// Mean and largest compression of the fluid, as fractions of `rest`.
fn compression(densities: &[f32], rest: f32) -> (f64, f64) {
    let excess = densities
        .iter()
        .map(|&d| (f64::from(d) / f64::from(rest) - 1.0).max(0.0));
    let (sum, max) = excess.fold((0.0, 0.0_f64), |(s, m), e| (s + e, m.max(e)));
    (sum / densities.len().max(1) as f64, max)
}

struct Tank {
    carried: f64,
    weight: f64,
    side: f64,
    leaked: usize,
    top: f32,
    mean_error: f64,
    max_error: f64,
}

/// Still water 0.2 m deep in a 0.4 m tank, settled for 1 s and measured for 0.5 s.
fn still_tank(engine: &Engine, solver: PressureSolver, step_factor: f32) -> Tank {
    let queue = engine.queue().unwrap().clone();
    let device = engine.device().unwrap().clone();
    let s = 0.02_f32;
    let (lo, hi) = ([0.0, 0.0, 0.0], [0.4, 0.4, 0.4]);
    let cfg = SphConfig {
        domain_min: [-0.05; 3],
        domain_max: [0.45; 3],
        ..SphConfig::water().with_spacing(s).with_sound_speed(20.0)
    };
    let fluid = fill(lo, [0.4, 0.2, 0.4], s);
    let walls = box_tank_walls(lo, hi, s);
    let mut sim = SphSimulation::new(engine, cfg).expect("sph new");
    sim.set_pressure_solver(solver).expect("solver");
    sim.set_scene(&queue, &fluid, &walls).expect("scene");
    let dt = step_factor * cfg.stable_dt();
    let substeps = (50.0 / step_factor).round() as u32;
    let frame = dt * substeps as f32;
    for _ in 0..(1.0 / frame) as usize {
        sim.step_n(engine, dt, substeps).expect("settle");
    }
    sim.clear_boundary_forces(&queue);
    let window = (0.5 / frame) as u32;
    let (mut mean_error, mut max_error) = (0.0_f64, 0.0_f64);
    for _ in 0..window {
        sim.step_n(engine, dt, substeps).expect("measure");
        let (mean, max) = compression(&sim.read_densities(engine).unwrap(), cfg.rest_density);
        mean_error = mean_error.max(mean);
        max_error = max_error.max(max);
    }
    let forces = sim
        .read_boundary_forces_with(&device, &queue)
        .expect("forces");
    let load = forces.iter().fold(Vec3::ZERO, |a, f| a + *f) / (window * substeps) as f64;
    let pos = sim.read_positions(engine).expect("read");
    Tank {
        carried: -load.y,
        weight: fluid.len() as f64 * f64::from(cfg.particle_mass) * 9.81,
        side: load.x.abs().max(load.z.abs()),
        leaked: pos
            .iter()
            .filter(|p| (0..3).any(|k| p[k] < lo[k] - 0.5 * s || p[k] > hi[k] + 0.5 * s))
            .count(),
        top: pos.iter().map(|p| p[1]).fold(f32::MIN, f32::max),
        mean_error,
        max_error,
    }
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-dfsph-gpu`"]
fn still_tank_stays_incompressible_at_five_times_the_wcsph_step() {
    let engine = engine();
    let wcsph = still_tank(&engine, PressureSolver::Wcsph, 1.0);
    let dfsph = still_tank(
        &engine,
        PressureSolver::Dfsph(DfsphSettings::default()),
        STEP_FACTOR,
    );
    for (name, t) in [("wcsph 1x", &wcsph), ("dfsph 5x", &dfsph)] {
        println!(
            "tank {name}: walls carry {:.3} of {:.3} N, side {:.4} N, {} leaked, top {:.4} m, \
             mean compression {:.4}%, largest {:.4}%",
            t.carried,
            t.weight,
            t.side,
            t.leaked,
            t.top,
            t.mean_error * 100.0,
            t.max_error * 100.0
        );
    }
    assert_eq!(dfsph.leaked, 0, "fluid left the tank");
    assert!(
        (dfsph.carried / dfsph.weight - 1.0).abs() < 0.02,
        "walls carry {:.3} N of the water's {:.3} N",
        dfsph.carried,
        dfsph.weight
    );
    assert!(dfsph.side < 0.01 * dfsph.weight, "side load {}", dfsph.side);
    assert!(dfsph.top < 0.2 + 0.02, "still water rose to {}", dfsph.top);
    assert!(
        dfsph.mean_error < DENSITY_TOLERANCE,
        "mean compression {:.4}%",
        dfsph.mean_error * 100.0
    );
}

/// Martin & Moyce (1952), Table 2, `n² = 2`, `a = 2¼ in`, mean column: surge
/// front `Z = z / a` against `T = t sqrt(2 g / a)` for a column `a` wide and
/// `2a` tall. The table sets `T = 1.19` where `Z = 1.44`.
const MARTIN_MOYCE: [(f64, f64); 13] = [
    (0.41, 1.11),
    (0.84, 1.22),
    (1.19, 1.44),
    (1.43, 1.67),
    (1.63, 1.89),
    (1.83, 2.11),
    (1.98, 2.33),
    (2.20, 2.56),
    (2.32, 2.78),
    (2.51, 3.00),
    (2.65, 3.22),
    (2.83, 3.44),
    (2.97, 3.67),
];

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-dfsph-gpu`"]
fn dam_break_front_follows_martin_and_moyce_incompressibly() {
    let engine = engine();
    let queue = engine.queue().unwrap().clone();
    let (a, s, depth) = (0.15_f32, 0.005_f32, 0.05_f32);
    let tank = [5.0 * a, 2.4 * a, depth];
    let cfg = SphConfig {
        viscosity: 0.05,
        boundary_viscosity: 0.0,
        domain_min: [-2.0 * s; 3],
        domain_max: [tank[0] + 2.0 * s, tank[1] + 2.0 * s, tank[2] + 2.0 * s],
        ..SphConfig::water().with_spacing(s).with_sound_speed(40.0)
    };
    let fluid = fill([0.0; 3], [a, 2.0 * a, depth], s);
    let walls = box_tank_walls([0.0; 3], tank, s);
    let mut sim = SphSimulation::new(&engine, cfg).expect("sph new");
    sim.set_pressure_solver(PressureSolver::Dfsph(DfsphSettings::default()))
        .expect("solver");
    sim.set_scene(&queue, &fluid, &walls).expect("scene");
    let time_scale = (2.0 * 9.81 / a as f64).sqrt();
    let dt = STEP_FACTOR * cfg.stable_dt();
    let substeps = 4;
    let mut front = vec![(0.0, 1.0)];
    let (mut mean_error, mut max_error) = (0.0_f64, 0.0_f64);
    let mut t = 0.0_f64;
    while t * time_scale < 3.2 {
        sim.step_n(&engine, dt, substeps).expect("step");
        t += (dt * substeps as f32) as f64;
        let pos = sim.read_positions(&engine).expect("read");
        let tip = pos.iter().map(|p| p[0]).fold(f32::MIN, f32::max) + 0.5 * s;
        front.push((t * time_scale, (tip / a) as f64));
        let (mean, max) = compression(&sim.read_densities(&engine).unwrap(), cfg.rest_density);
        mean_error = mean_error.max(mean);
        max_error = max_error.max(max);
    }
    let stats = sim.read_dfsph_stats(&engine).expect("stats");
    let crossing = |z: f64| {
        let k = front.iter().position(|f| f.1 >= z).expect("front reached");
        let (t0, z0) = front[k - 1];
        let (t1, z1) = front[k];
        t0 + (t1 - t0) * (z - z0) / (z1 - z0)
    };
    let at = |time: f64| {
        let k = front
            .iter()
            .position(|f| f.0 >= time)
            .expect("front sampled");
        let (t0, z0) = front[k - 1];
        let (t1, z1) = front[k];
        z0 + (z1 - z0) * (time - t0) / (t1 - t0)
    };
    let shift = 1.19 - crossing(1.44);
    let mut worst: f64 = 0.0;
    for (time, z) in MARTIN_MOYCE {
        let simulated = at(time - shift);
        println!(
            "dfsph dam break: T={time:.2} Z sim {simulated:.3} vs M&M {z:.2} ({:+.1}%)",
            100.0 * (simulated / z - 1.0)
        );
        worst = worst.max((simulated / z - 1.0).abs());
    }
    println!(
        "dfsph dam break: dt {dt:.2e} s ({STEP_FACTOR}x WCSPH), time origin {shift:+.3}, \
         mean compression up to {:.4}%, largest {:.4}%, most iterations {} density / {} divergence",
        mean_error * 100.0,
        max_error * 100.0,
        stats.max_density_iterations,
        stats.max_divergence_iterations
    );
    assert!(
        worst < 0.10,
        "surge front strays {:.1}% from Martin & Moyce",
        worst * 100.0
    );
    assert!(
        mean_error < DENSITY_TOLERANCE,
        "mean compression reached {:.4}%",
        mean_error * 100.0
    );
}
