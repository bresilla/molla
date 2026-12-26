//! GPU WCSPH against Akinci boundary samples: a hydrostatic tank, CPU/GPU
//! parity of the boundary forces, and the Martin & Moyce (1952) dam break.
//! Run with `make test-sph-gpu`.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_solvers::sph_oracle::SphOracle;
use molla_solvers::{SphConfig, SphSimulation, box_tank_walls};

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

fn widen(points: &[[f32; 3]]) -> Vec<[f64; 3]> {
    points
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect()
}

fn handles(engine: &Engine) -> (std::sync::Arc<wgpu::Device>, std::sync::Arc<wgpu::Queue>) {
    (
        engine.device().unwrap().clone(),
        engine.queue().unwrap().clone(),
    )
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-gpu`"]
fn tank_holds_still_water_with_its_weight() {
    let engine = engine();
    let (device, queue) = handles(&engine);
    let s = 0.02_f32;
    let (lo, hi) = ([0.0, 0.0, 0.0], [0.4, 0.4, 0.4]);
    let cfg = SphConfig {
        domain_min: [-0.05; 3],
        domain_max: [0.45; 3],
        ..SphConfig::water().with_spacing(s).with_sound_speed(20.0)
    };
    let fluid = fill(lo, [0.4, 0.2, 0.4], s);
    let walls = box_tank_walls(lo, hi, s);
    let mut sim = SphSimulation::new(&engine, cfg).expect("sph new");
    sim.set_scene(&queue, &fluid, &walls).expect("scene");
    let dt = cfg.stable_dt();
    let substeps = 50;
    for _ in 0..(1.0 / (dt * substeps as f32)) as usize {
        sim.step_n(&engine, dt, substeps).expect("settle");
    }
    sim.clear_boundary_forces(&queue);
    let window = (0.5 / (dt * substeps as f32)) as u32;
    for _ in 0..window {
        sim.step_n(&engine, dt, substeps).expect("measure");
    }
    let forces = sim
        .read_boundary_forces_with(&device, &queue)
        .expect("forces");
    let mean =
        forces.iter().fold(molla_math::Vec3::ZERO, |a, f| a + *f) / (window * substeps) as f64;
    let weight = fluid.len() as f64 * cfg.particle_mass as f64 * 9.81;
    let pos = sim.read_positions(&engine).expect("read");
    let leaked = pos
        .iter()
        .filter(|p| (0..3).any(|k| p[k] < lo[k] - 0.5 * s || p[k] > hi[k] + 0.5 * s))
        .count();
    let top = pos.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
    println!(
        "tank: walls carry {:.3} N of {weight:.3} N, net side load ({:.4}, {:.4}) N, \
         {leaked} leaked, top particle {top:.4} m",
        -mean.y, mean.x, mean.z
    );
    assert_eq!(leaked, 0, "fluid left the tank");
    assert!(
        (-mean.y / weight - 1.0).abs() < 0.02,
        "walls carry {:.3} N of the water's {weight:.3} N",
        -mean.y
    );
    assert!(
        mean.x.abs().max(mean.z.abs()) < 0.01 * weight,
        "side walls push the water sideways: {mean:?}"
    );
    assert!(top < 0.2 + s, "still water rose to {top}");
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-gpu`"]
fn boundary_forces_match_the_cpu_reference() {
    let engine = engine();
    let (device, queue) = handles(&engine);
    let cfg = SphConfig::water();
    let fluid = fill([0.0, 0.0, 0.0], [0.2, 0.15, 0.2], cfg.h);
    let walls = box_tank_walls([0.0; 3], [0.2, 0.3, 0.2], cfg.h);
    let mut sim = SphSimulation::new(&engine, cfg).expect("sph new");
    sim.set_scene(&queue, &fluid, &walls).expect("scene");
    let mut oracle = SphOracle::from_config(&cfg, &widen(&fluid), &widen(&walls));
    let dt = 2.0e-4_f32;
    let mut worst: f64 = 0.0;
    for _ in 0..30 {
        sim.clear_boundary_forces(&queue);
        sim.step_n(&engine, dt, 1).expect("step");
        oracle.step(dt as f64);
        let gpu = sim
            .read_boundary_forces_with(&device, &queue)
            .expect("forces");
        let scale = oracle.force[oracle.n_fluid..]
            .iter()
            .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
            .fold(0.0, f64::max);
        for (g, o) in gpu.iter().zip(&oracle.force[oracle.n_fluid..]) {
            let err = (*g - molla_math::Vec3::from_array(*o)).length();
            worst = worst.max(err / scale);
        }
    }
    let pos = sim.read_positions(&engine).expect("read");
    let drift = pos
        .iter()
        .zip(&oracle.pos)
        .map(|(g, o)| {
            (0..3)
                .map(|k| (g[k] as f64 - o[k]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .fold(0.0, f64::max);
    println!("parity: worst sample force error {worst:.2e} of the largest, drift {drift:.2e} m");
    assert!(
        worst < 1e-3,
        "boundary forces differ by {worst} of the largest"
    );
    assert!(
        drift < 1e-4,
        "fluid drifted {drift} m from the CPU reference"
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
#[ignore = "needs a wgpu adapter; run with `make test-sph-gpu`"]
fn dam_break_front_follows_martin_and_moyce() {
    let engine = engine();
    let queue = engine.queue().unwrap().clone();
    let (a, s, depth) = (0.15_f32, 0.005_f32, 0.05_f32);
    let tank = [5.0 * a, 2.4 * a, depth];
    let cfg = SphConfig {
        wcsph_artificial_viscosity: 0.05,
        boundary_viscosity: 0.0,
        domain_min: [-2.0 * s; 3],
        domain_max: [tank[0] + 2.0 * s, tank[1] + 2.0 * s, tank[2] + 2.0 * s],
        ..SphConfig::water().with_spacing(s).with_sound_speed(40.0)
    };
    let fluid = fill([0.0; 3], [a, 2.0 * a, depth], s);
    let walls = box_tank_walls([0.0; 3], tank, s);
    let mut sim = SphSimulation::new(&engine, cfg).expect("sph new");
    sim.set_scene(&queue, &fluid, &walls).expect("scene");
    let time_scale = (2.0 * 9.81 / a as f64).sqrt();
    let dt = cfg.stable_dt();
    let substeps = 20;
    let mut front = vec![(0.0, 1.0)];
    let mut t = 0.0_f64;
    while t * time_scale < 3.2 {
        sim.step_n(&engine, dt, substeps).expect("step");
        t += (dt * substeps as f32) as f64;
        let pos = sim.read_positions(&engine).expect("read");
        let tip = pos.iter().map(|p| p[0]).fold(f32::MIN, f32::max) + 0.5 * s;
        front.push((t * time_scale, (tip / a) as f64));
    }
    let at = |time: f64| {
        let k = front
            .iter()
            .position(|f| f.0 >= time)
            .expect("front sampled");
        let (t0, z0) = front[k - 1];
        let (t1, z1) = front[k];
        z0 + (z1 - z0) * (time - t0) / (t1 - t0)
    };
    let anchor = {
        let k = front
            .iter()
            .position(|f| f.1 >= 1.44)
            .expect("front reached Z = 1.44");
        let (t0, z0) = front[k - 1];
        let (t1, z1) = front[k];
        t0 + (t1 - t0) * (1.44 - z0) / (z1 - z0)
    };
    let shift = 1.19 - anchor;
    println!("dam break: front reaches Z = 1.44 at T = {anchor:.3}; table time origin {shift:+.3}");
    let mut worst: f64 = 0.0;
    for (time, z) in MARTIN_MOYCE {
        let simulated = at(time - shift);
        println!(
            "dam break: T={time:.2} Z sim {simulated:.3} vs M&M {z:.2} ({:+.1}%), unshifted {:.3}",
            100.0 * (simulated / z - 1.0),
            at(time)
        );
        worst = worst.max((simulated / z - 1.0).abs());
    }
    assert!(
        worst < 0.10,
        "surge front strays {:.1}% from Martin & Moyce",
        worst * 100.0
    );
}
