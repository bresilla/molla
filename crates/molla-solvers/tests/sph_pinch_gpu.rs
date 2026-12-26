//! Fluid caught between coupled bodies. Two free crates close on water
//! between them with gravity off: the pressure on the caught particles must
//! give crates and water no kinetic energy they did not bring, and keep
//! their momentum. A crate a tenth as dense as water floats and is dropped
//! in next to a dense one: neither gains mechanical energy, and the density
//! solve converges. Run with `make test-sph-pinch-gpu`.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_solvers::sph::{DfsphSettings, PressureSolver, surface_box};
use molla_solvers::sph_scene::BOUNDARY_INSET;
use molla_solvers::{SphConfig, SphRigidBody, SphSimulation, box_tank_walls};

fn engine() -> Engine {
    Engine::new_gpu().expect("GPU adapter required")
}

/// A free box crate: mass and principal inertia from its density.
#[derive(Clone, Copy, Debug)]
struct Crate {
    half: Vec3,
    density: f64,
}

impl Crate {
    fn mass(self) -> f64 {
        self.density * 8.0 * self.half.x * self.half.y * self.half.z
    }

    fn inertia(self) -> Vec3 {
        let (h, m) = (self.half, self.mass() / 3.0);
        Vec3::new(
            m * (h.y * h.y + h.z * h.z),
            m * (h.x * h.x + h.z * h.z),
            m * (h.x * h.x + h.y * h.y),
        )
    }

    /// The crate's body for the fluid at `centre` moving at `velocity`,
    /// its samples a boundary inset inside its faces.
    fn body(self, centre: Vec3, velocity: Vec3, spacing: f64) -> SphRigidBody {
        let inset = Vec3::splat(BOUNDARY_INSET * spacing);
        let mut body = SphRigidBody::new(surface_box(self.half - inset, spacing));
        body.pose = Transform::from_translation(centre);
        body.com = centre;
        body.linear_velocity = velocity;
        body.inverse_mass = 1.0 / self.mass();
        body.inverse_inertia = Mat3::from_diagonal(Vec3::ONE / self.inertia());
        body
    }

    /// Twist after the impulse `j` from `start` under `gravity` over `dt`.
    fn answer(self, start: SpatialVector, j: SpatialVector, gravity: Vec3, dt: f64) -> SpatialVector {
        SpatialVector::new(
            start.linear + gravity * dt + j.linear / self.mass(),
            start.angular + j.angular / self.inertia(),
        )
    }

    fn kinetic(self, body: &SphRigidBody) -> f64 {
        let w = body.angular_velocity;
        0.5 * self.mass() * body.linear_velocity.length_squared()
            + 0.5 * (self.inertia() * w * w).element_sum()
    }
}

/// One coupled step of free `crates` under `gravity`, each moved on its new
/// twist; returns the size of the impulse asked about for crate 0 at each ask.
fn free_step(
    engine: &Engine,
    sim: &mut SphSimulation,
    crates: &[Crate],
    gravity: Vec3,
    dt: f32,
) -> Vec<f64> {
    let start: Vec<SpatialVector> = (0..crates.len())
        .map(|i| SpatialVector::new(sim.body(i).linear_velocity, sim.body(i).angular_velocity))
        .collect();
    let step = f64::from(dt);
    let mut asks = Vec::new();
    sim.step_coupled(engine, dt, &mut |j| {
        asks.push(j[0].linear.length());
        Ok(crates
            .iter()
            .zip(&start)
            .zip(j)
            .map(|((c, s), j)| c.answer(*s, *j, gravity, step))
            .collect())
    })
    .unwrap();
    for i in 0..crates.len() {
        let body = sim.body_mut(i);
        let shift = body.linear_velocity * step;
        body.pose.position += shift;
        body.com += shift;
        body.pose.rotation =
            (Quat::from_scaled_axis(body.angular_velocity * step) * body.pose.rotation).normalize();
    }
    asks
}

/// Fluid velocities, mass-weighted heights and the sum of their kinetic energy over mass.
fn fluid_state(engine: &Engine, sim: &mut SphSimulation) -> (Vec<Vec3>, f64, f64) {
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let n = sim.fluid_count() as usize;
    let pos = sim.read_positions_with(device, queue).unwrap();
    let vel: Vec<Vec3> = sim
        .read_velocities_with(device, queue)
        .unwrap()
        .iter()
        .take(n)
        .map(|v| Vec3::new(v[0] as f64, v[1] as f64, v[2] as f64))
        .collect();
    let height = pos.iter().take(n).map(|p| p[1] as f64).sum();
    let kinetic = vel.iter().map(|v| 0.5 * v.length_squared()).sum();
    (vel, height, kinetic)
}

/// Spacing, crate and step of the pinch: the dam example's crates.
const PINCH_SPACING: f32 = 0.0175;
const PINCH_CRATE: Crate = Crate {
    half: Vec3::new(0.07, 0.05, 0.07),
    density: 200.0,
};
const PINCH_DT: f32 = 1.0 / 960.0;
/// Closing speed of the two crates.
const CLOSING: f64 = 0.8;
const PINCH_STEPS: usize = 120;
/// Kinetic energy crates and water may end with, over what they started with.
const PINCH_ENERGY: f64 = 1.0 + 1e-3;
/// Momentum the pinch may move, over one crate's at half the closing speed.
const PINCH_MOMENTUM: f64 = 1e-3;

/// Kinetic energy of crates and water over its start at every step, and the
/// momentum change at the end over one crate's, for a square sheet of
/// `(2 sheet + 1)²` particles a tenth of a spacing off centre between two
/// crates whose sample layers start a spacing from it, under `rounds`.
fn pinch(engine: &Engine, sheet: i32, rounds: u32) -> (Vec<f64>, f64) {
    let s = PINCH_SPACING;
    let cfg = SphConfig {
        gravity: [0.0; 3],
        domain_min: [-1.0; 3],
        domain_max: [1.0; 3],
        ..SphConfig::water().with_spacing(s)
    };
    let m = f64::from(cfg.particle_mass);
    let mut sim = SphSimulation::new(engine, cfg).unwrap();
    sim.set_pressure_solver(PressureSolver::Dfsph(DfsphSettings {
        max_density_error: 5e-4,
        coupling_rounds: rounds,
        ..DfsphSettings::default()
    }))
    .unwrap();
    let c = PINCH_CRATE;
    let x0 = c.half.x - BOUNDARY_INSET * f64::from(s) + f64::from(s);
    let v0 = 0.5 * CLOSING;
    let bodies = vec![
        c.body(Vec3::new(-x0, 0.0, 0.0), Vec3::new(v0, 0.0, 0.0), f64::from(s)),
        c.body(Vec3::new(x0, 0.0, 0.0), Vec3::new(-v0, 0.0, 0.0), f64::from(s)),
    ];
    let fluid: Vec<[f32; 3]> = (-sheet..=sheet)
        .flat_map(|j| (-sheet..=sheet).map(move |k| [0.1 * s, j as f32 * s, k as f32 * s]))
        .collect();
    sim.set_fsi_scene(engine.queue().unwrap(), &fluid, &[], bodies)
        .unwrap();
    let crates = [c, c];
    let total = |sim: &mut SphSimulation| {
        let (vel, _, kinetic) = fluid_state(engine, sim);
        let ke = m * kinetic + (0..2).map(|i| c.kinetic(sim.body(i))).sum::<f64>();
        let p = vel.iter().map(|v| *v * m).sum::<Vec3>()
            + (0..2).map(|i| sim.body(i).linear_velocity * c.mass()).sum::<Vec3>();
        (ke, p)
    };
    let (ke0, p0) = total(&mut sim);
    let mut ratios = Vec::new();
    for step in 0..PINCH_STEPS {
        let asks = free_step(engine, &mut sim, &crates, Vec3::ZERO, PINCH_DT);
        let (ke, _) = total(&mut sim);
        ratios.push(ke / ke0);
        if asks.iter().any(|&a| a > 1e-6) {
            let gap = sim.body(1).com.x - sim.body(0).com.x - 2.0 * (x0 - f64::from(s));
            let shown: Vec<String> = asks.iter().map(|a| format!("{a:.2e}")).collect();
            println!(
                "  {} particles, {rounds} rounds, step {step}: layer gap {:.2} spacings, crates at {:+.3} {:+.3} m/s, energy x{:.3}; impulse on crate 0 at each ask {}",
                fluid.len(),
                gap / f64::from(s),
                sim.body(0).linear_velocity.x,
                sim.body(1).linear_velocity.x,
                ke / ke0,
                shown.join(" ")
            );
        }
    }
    let (_, p) = total(&mut sim);
    (ratios, (p - p0).length() / (c.mass() * v0))
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-pinch-gpu`"]
fn crates_closing_on_caught_water_get_back_no_more_energy_than_they_brought() {
    let engine = engine();
    let mut failed = Vec::new();
    for (sheet, rounds) in [(0, 0), (2, 0), (0, 4), (2, 4)] {
        let (ratios, moved) = pinch(&engine, sheet, rounds);
        let peak = ratios.iter().cloned().fold(0.0, f64::max);
        let end = *ratios.last().unwrap();
        println!(
            "pinch of {} particles, {rounds} rounds: energy at the end x{end:.4}, at most x{peak:.4}, momentum moved {moved:.2e}",
            (2 * sheet + 1).pow(2)
        );
        if !(peak <= PINCH_ENERGY && moved <= PINCH_MOMENTUM) {
            failed.push((sheet, rounds, peak, moved));
        }
    }
    assert!(failed.is_empty(), "sheet, rounds, energy, momentum: {failed:?}");
}

/// Spacing, tank and step of the floating crates.
const POOL_SPACING: f32 = 0.01;
const TANK: [f32; 3] = [0.4, 0.3, 0.4];
const DEPTH: f32 = 0.2;
const POOL_DT: f32 = 1.0 / 480.0;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);
/// Viscosity of the water the crates are gated in.
const POOL_VISCOSITY: f32 = 1e-3;
/// Height a crate is dropped from, its bottom over the water.
const DROP: f64 = 0.03;
/// Energy the crate and water may gain over a run, over the dropped crate's `m g DROP`.
const POOL_ENERGY: f64 = 1e-2;

/// A crate of `density` let go with its bottom at `bottom` for `seconds`
/// in water of `viscosity`; held where it is unless `free`.
#[derive(Clone, Copy, Debug)]
struct Release {
    density: f64,
    bottom: f64,
    seconds: f64,
    viscosity: f32,
    free: bool,
}

/// Mechanical energy of crate and water after each step of `r`, above its
/// value when the crate is let go with the water at rest, in joules; the
/// crate's `m g DROP`; and the most density iterations a step.
fn released(engine: &Engine, r: Release) -> (Vec<f64>, f64, u32) {
    let s = POOL_SPACING;
    let cfg = SphConfig {
        viscosity: r.viscosity,
        boundary_viscosity: r.viscosity,
        domain_min: [-2.0 * s; 3],
        domain_max: [TANK[0] + 2.0 * s, TANK[1] + 2.0 * s, TANK[2] + 2.0 * s],
        ..SphConfig::water().with_spacing(s)
    };
    let m = f64::from(cfg.particle_mass);
    let c = Crate {
        half: Vec3::new(0.06, 0.03, 0.06),
        density: r.density,
    };
    let centre = Vec3::new(0.2, r.bottom + c.half.y, 0.2);
    let clear = c.half + Vec3::splat(0.25 * f64::from(s));
    let n = |k: usize| (TANK[k] / s).round() as i32;
    let fluid: Vec<[f32; 3]> = (0..n(0))
        .flat_map(|ix| (0..(DEPTH / s).round() as i32).flat_map(move |iy| (0..n(2)).map(move |iz| (ix, iy, iz))))
        .map(|(ix, iy, iz)| [(ix as f32 + 0.5) * s, (iy as f32 + 0.5) * s, (iz as f32 + 0.5) * s])
        .filter(|p| {
            let q = Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64) - centre;
            (0..3).any(|k| q[k].abs() > clear[k])
        })
        .collect();
    let mut sim = SphSimulation::new(engine, cfg).unwrap();
    sim.set_pressure_solver(PressureSolver::Dfsph(DfsphSettings {
        max_density_error: 5e-4,
        ..DfsphSettings::default()
    }))
    .unwrap();
    let walls = box_tank_walls([0.0; 3], TANK, s);
    let mut body = c.body(centre, Vec3::ZERO, f64::from(s));
    let (free_mass, free_inertia) = (body.inverse_mass, body.inverse_inertia);
    body.inverse_mass = 0.0;
    body.inverse_inertia = Mat3::ZERO;
    sim.set_fsi_scene(engine.queue().unwrap(), &fluid, &walls, vec![body])
        .unwrap();
    for _ in 0..(0.3 / f64::from(POOL_DT)).round() as usize {
        sim.step_coupled(engine, POOL_DT, &mut |_| Ok(vec![SpatialVector::ZERO]))
            .unwrap();
    }
    let queue = engine.queue().unwrap();
    sim.set_fluid_velocities(queue, &vec![[0.0; 3]; fluid.len()]).unwrap();
    if r.free {
        sim.body_mut(0).inverse_mass = free_mass;
        sim.body_mut(0).inverse_inertia = free_inertia;
    }
    let g = -GRAVITY.y;
    let energy = |sim: &mut SphSimulation| {
        let (_, height, kinetic) = fluid_state(engine, sim);
        let body = sim.body(0);
        m * (kinetic + g * height) + c.kinetic(body) + c.mass() * g * body.com.y
    };
    let e0 = energy(&mut sim);
    let mut gained = Vec::new();
    let mut iterations = 0;
    for _ in 0..(r.seconds / f64::from(POOL_DT)).round() as usize {
        if r.free {
            free_step(engine, &mut sim, &[c], GRAVITY, POOL_DT);
        } else {
            sim.step_coupled(engine, POOL_DT, &mut |_| Ok(vec![SpatialVector::ZERO]))
                .unwrap();
        }
        let stats = sim.read_dfsph_stats(engine).unwrap();
        iterations = iterations.max(stats.max_density_iterations);
        gained.push(energy(&mut sim) - e0);
    }
    println!(
        "{r:?}: crate ends with its bottom at {:.4} m moving {:.3} m/s, {iterations} density iterations at most",
        sim.body(0).com.y - c.half.y,
        sim.body(0).linear_velocity.length()
    );
    (gained, c.mass() * g * DROP, iterations)
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-pinch-gpu`"]
fn light_and_dense_crates_let_go_in_water_gain_no_energy() {
    let engine = engine();
    let afloat = f64::from(DEPTH) - 0.1 * 2.0 * 0.03;
    let runs = [
        ("floating at a tenth of water's density", 100.0, afloat, 0.5),
        ("dropped at a tenth of water's density", 100.0, f64::from(DEPTH) + DROP, 0.5),
        ("dropped at 2.5 times water's density", 2500.0, f64::from(DEPTH) + DROP, 0.25),
    ];
    let mut failed = Vec::new();
    for (name, density, bottom, seconds) in runs {
        let r = Release {
            density,
            bottom,
            seconds,
            viscosity: POOL_VISCOSITY,
            free: true,
        };
        let (gained, scale, iterations) = released(&engine, r);
        let most = gained.iter().cloned().fold(f64::MIN, f64::max) / scale;
        println!("  {name}: energy at most {most:+.4} m g DROP above its start");
        if !(most <= POOL_ENERGY && iterations < DfsphSettings::default().max_iterations) {
            failed.push((name, most, iterations));
        }
    }
    assert!(failed.is_empty(), "crate, energy gained over m g DROP, iterations: {failed:?}");
}
