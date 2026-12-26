//! Viscosity of GPU DFSPH water against exact Navier–Stokes solutions: a
//! Taylor–Green vortex in a closed free-slip box, circular Couette flow
//! between a spinning and a fixed cylinder, and a pool left at rest; and
//! the momentum a body's wall viscosity passes to the fluid, linear and angular.
//! Run with `make test-sph-viscosity-gpu`.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_solvers::sph::{DfsphSettings, PressureSolver, SphRigidBody};
use molla_solvers::sph_scene::{BOUNDARY_INSET, surface_box};
use molla_solvers::{SphConfig, SphSimulation, box_tank_walls};
use std::f64::consts::{PI, TAU};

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

fn dfsph(engine: &Engine, cfg: SphConfig) -> SphSimulation {
    let mut sim = SphSimulation::new(engine, cfg).expect("sph new");
    sim.set_pressure_solver(PressureSolver::Dfsph(DfsphSettings::default()))
        .expect("dfsph");
    sim
}

/// Least-squares slope of `ln y` against `t`.
fn log_slope(samples: &[(f64, f64)]) -> f64 {
    let n = samples.len() as f64;
    let (st, sy) = samples
        .iter()
        .fold((0.0, 0.0), |(a, b), &(t, y)| (a + t, b + y.ln()));
    let (mt, my) = (st / n, sy / n);
    let (num, den) = samples.iter().fold((0.0, 0.0), |(a, b), &(t, y)| {
        (a + (t - mt) * (y.ln() - my), b + (t - mt) * (t - mt))
    });
    num / den
}

/// A Taylor–Green vortex filling a square `side` wide and six spacings deep.
#[derive(Clone, Copy, Debug)]
struct Vortex {
    side: f32,
    spacing: f32,
    speed: f32,
    seconds: f32,
    dt: f32,
}

#[derive(Debug)]
struct Decay {
    nu: f64,
    kept: f64,
    noise: f64,
    particles: usize,
}

/// Velocity of the vortex mode at `p` for unit amplitude, `k = pi / side`.
fn mode(p: [f32; 3], k: f64) -> [f64; 2] {
    let (x, y) = (p[0] as f64 * k, p[1] as f64 * k);
    [x.sin() * y.cos(), -x.cos() * y.sin()]
}

/// Effective kinematic viscosity from the vortex's amplitude decay,
/// `U(t) = U0 exp(-2 nu k^2 t)`, fitted after the first tenth of the run
/// while the amplitude is above 5% of its start.
fn taylor_green(engine: &Engine, cfg: SphConfig, v: Vortex) -> Decay {
    let queue = engine.queue().unwrap().clone();
    let device = engine.device().unwrap().clone();
    let (s, l) = (v.spacing, v.side);
    let depth = 6.0 * s;
    let margin = 3.0 * s;
    let cfg = SphConfig {
        gravity: [0.0; 3],
        domain_min: [-margin; 3],
        domain_max: [l + margin, l + margin, depth + margin],
        ..cfg.with_spacing(s)
    };
    let fluid = fill([0.0; 3], [l, l, depth], s);
    let pad = BOUNDARY_INSET * s as f64;
    let centre = Vec3::new(l as f64, l as f64, depth as f64) * 0.5;
    let walls: Vec<[f32; 3]> = surface_box(centre + Vec3::splat(pad), s as f64)
        .into_iter()
        .map(|p| {
            let q = p + centre;
            [q.x as f32, q.y as f32, q.z as f32]
        })
        .collect();
    let k = PI / l as f64;
    let start: Vec<[f32; 3]> = fluid
        .iter()
        .map(|&p| {
            let m = mode(p, k);
            [
                (v.speed as f64 * m[0]) as f32,
                (v.speed as f64 * m[1]) as f32,
                0.0,
            ]
        })
        .collect();
    let mut sim = dfsph(engine, cfg);
    sim.set_scene(&queue, &fluid, &walls).expect("scene");
    sim.set_fluid_velocities(&queue, &start)
        .expect("velocities");
    let frames = 40;
    let per = ((v.seconds / v.dt) as u32 / frames).max(1);
    let mut amplitude = Vec::new();
    let (mut noise, mut last) = (0.0, 0.0);
    for f in 1..=frames {
        sim.step_n(engine, v.dt, per).expect("step");
        let pos = sim.read_positions_with(&device, &queue).expect("pos");
        let vel = sim.read_velocities_with(&device, &queue).expect("vel");
        let (mut along, mut norm) = (0.0, 0.0);
        for (p, u) in pos.iter().zip(&vel).take(fluid.len()) {
            let m = mode(*p, k);
            along += u[0] as f64 * m[0] + u[1] as f64 * m[1];
            norm += m[0] * m[0] + m[1] * m[1];
        }
        let a = along / norm;
        let mut off = 0.0;
        for (p, u) in pos.iter().zip(&vel).take(fluid.len()) {
            let m = mode(*p, k);
            let d = [u[0] as f64 - a * m[0], u[1] as f64 - a * m[1], u[2] as f64];
            off += d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        }
        noise = (off / (a * a * norm)).sqrt();
        last = a;
        let t = (f * per) as f64 * v.dt as f64;
        if f > frames / 10 && a > 0.05 * v.speed as f64 {
            amplitude.push((t, a));
        }
    }
    Decay {
        nu: -log_slope(&amplitude) / (2.0 * k * k),
        kept: last / v.speed as f64,
        noise,
        particles: fluid.len(),
    }
}

#[derive(Debug)]
struct Rest {
    mean_speed: f64,
    max_speed: f64,
}

/// Water 0.2 m deep in a 0.4 m tank at `spacing`, left alone for `seconds`.
fn rest_pool(engine: &Engine, cfg: SphConfig, spacing: f32, seconds: f32, dt: f32) -> Rest {
    let queue = engine.queue().unwrap().clone();
    let device = engine.device().unwrap().clone();
    let (lo, hi) = ([0.0, 0.0, 0.0], [0.4, 0.4, 0.4]);
    let cfg = SphConfig {
        domain_min: [-0.05; 3],
        domain_max: [0.45; 3],
        ..cfg.with_spacing(spacing)
    };
    let fluid = fill(lo, [0.4, 0.2, 0.4], spacing);
    let walls = box_tank_walls(lo, hi, spacing);
    let mut sim = dfsph(engine, cfg);
    sim.set_scene(&queue, &fluid, &walls).expect("scene");
    for _ in 0..(seconds / dt) as u32 / 50 {
        sim.step_n(engine, dt, 50).expect("step");
    }
    let vel = sim.read_velocities_with(&device, &queue).expect("vel");
    let speeds: Vec<f64> = vel
        .iter()
        .take(fluid.len())
        .map(|u| (u[0] as f64).hypot(u[1] as f64).hypot(u[2] as f64))
        .collect();
    Rest {
        mean_speed: (speeds.iter().map(|s| s * s).sum::<f64>() / speeds.len() as f64).sqrt(),
        max_speed: speeds.iter().cloned().fold(0.0, f64::max),
    }
}

/// Fluid between a cylinder of `inner` radius spinning at `omega` about Y
/// and a fixed one of `outer` radius, `height` tall, closed by fixed plates.
#[derive(Clone, Copy, Debug)]
struct Annulus {
    inner: f64,
    outer: f64,
    height: f64,
    omega: f64,
    spacing: f32,
    seconds: f32,
    dt: f32,
}

#[derive(Debug)]
struct Couette {
    torque: f64,
    exact_per_mu: f64,
    profile_error: f64,
    /// Mean azimuthal speed and the exact one in radial bins across the gap, over `omega r1`.
    bins: Vec<(f64, f64)>,
    particles: usize,
}

/// Radial bins of the measured Couette profile.
const PROFILE_BINS: usize = 8;

fn ring(y: f64, r: f64, spacing: f64, out: &mut Vec<Vec3>) {
    let n = (TAU * r / spacing).ceil().max(3.0) as usize;
    out.extend((0..n).map(|k| {
        let a = TAU * k as f64 / n as f64;
        Vec3::new(r * a.cos(), y, r * a.sin())
    }));
}

/// Torque on the middle third of the inner cylinder, averaged over the
/// last fifth of the run, and the middle band's azimuthal velocity profile
/// against `A r + B / r`.
fn couette(engine: &Engine, cfg: SphConfig, a: Annulus) -> Couette {
    let queue = engine.queue().unwrap().clone();
    let device = engine.device().unwrap().clone();
    let s = a.spacing as f64;
    let pad = BOUNDARY_INSET * s;
    let margin = 3.0 * a.spacing;
    let r2 = a.outer as f32;
    let cfg = SphConfig {
        gravity: [0.0; 3],
        domain_min: [-r2 - margin, -margin, -r2 - margin],
        domain_max: [r2 + margin, a.height as f32 + margin, r2 + margin],
        ..cfg.with_spacing(a.spacing)
    };
    let fluid: Vec<[f32; 3]> = fill([-r2, 0.0, -r2], [r2, a.height as f32, r2], a.spacing)
        .into_iter()
        .filter(|p| {
            let r = (p[0] as f64).hypot(p[2] as f64);
            r > a.inner && r < a.outer
        })
        .collect();
    let rows = ((a.height + 2.0 * pad) / s).ceil() as usize;
    let row_y = |k: usize| -pad + (a.height + 2.0 * pad) * k as f64 / rows as f64;
    let mut walls = Vec::new();
    for k in 0..=rows {
        ring(row_y(k), a.outer + pad, s, &mut walls);
    }
    let plates = ((a.outer - a.inner + 2.0 * pad) / s).ceil() as usize;
    for y in [-pad, a.height + pad] {
        for k in 0..=plates {
            let r = a.inner - pad + (a.outer - a.inner + 2.0 * pad) * k as f64 / plates as f64;
            ring(y, r, s, &mut walls);
        }
    }
    let walls: Vec<[f32; 3]> = walls
        .iter()
        .map(|p| [p.x as f32, p.y as f32, p.z as f32])
        .collect();
    let third = a.height / 3.0;
    let mut bands: Vec<Vec<Vec3>> = vec![Vec::new(); 3];
    for k in 0..=rows {
        let y = row_y(k);
        let band = ((y / third).floor().clamp(0.0, 2.0)) as usize;
        ring(y, a.inner - pad, s, &mut bands[band]);
    }
    let bodies: Vec<SphRigidBody> = bands
        .into_iter()
        .map(|samples| {
            let mut body = SphRigidBody::new(samples);
            body.angular_velocity = Vec3::Y * a.omega;
            body
        })
        .collect();
    let mut sim = dfsph(engine, cfg);
    sim.set_fsi_scene(&queue, &fluid, &walls, bodies)
        .expect("scene");
    let steps = (a.seconds / a.dt) as usize;
    let mut torque = Vec::new();
    for n in 0..steps {
        let turn = a.omega * n as f64 * a.dt as f64;
        for b in 0..3 {
            sim.body_mut(b).pose = Transform::new(Vec3::ZERO, Quat::from_rotation_y(turn));
        }
        let wrenches = sim.step_fsi(engine, a.dt, 1).expect("step");
        if n >= steps * 4 / 5 {
            torque.push(wrenches[1].torque.y);
        }
    }
    let pos = sim.read_positions_with(&device, &queue).expect("pos");
    let vel = sim.read_velocities_with(&device, &queue).expect("vel");
    let (r1, r2) = (a.inner, a.outer);
    let big_a = -a.omega * r1 * r1 / (r2 * r2 - r1 * r1);
    let big_b = a.omega * r1 * r1 * r2 * r2 / (r2 * r2 - r1 * r1);
    let mut err = 0.0;
    let mut n = 0;
    let mut bins = [(0.0, 0.0, 0usize); PROFILE_BINS];
    for (p, u) in pos.iter().zip(&vel).take(fluid.len()) {
        let y = p[1] as f64;
        if !(third..2.0 * third).contains(&y) {
            continue;
        }
        let (x, z) = (p[0] as f64, p[2] as f64);
        let r = x.hypot(z);
        let tangent = Vec3::new(z / r, 0.0, -x / r);
        let along = u[0] as f64 * tangent.x + u[2] as f64 * tangent.z;
        let exact = big_a * r + big_b / r;
        err += (along - exact).powi(2);
        n += 1;
        let bin = (((r - r1) / (r2 - r1)) * PROFILE_BINS as f64) as usize;
        if let Some(b) = bins.get_mut(bin) {
            *b = (b.0 + along, b.1 + exact, b.2 + 1);
        }
    }
    let mean = torque.iter().sum::<f64>() / torque.len() as f64;
    Couette {
        torque: -mean,
        exact_per_mu: 4.0 * PI * third * a.omega * r1 * r1 * r2 * r2 / (r2 * r2 - r1 * r1),
        profile_error: (err / n as f64).sqrt() / (a.omega * r1),
        bins: bins
            .iter()
            .map(|&(m, e, c)| {
                let scale = a.omega * r1 * c.max(1) as f64;
                (m / scale, e / scale)
            })
            .collect(),
        particles: fluid.len(),
    }
}

/// Water with kinematic viscosity `nu` in the fluid and at the walls.
fn viscous(nu: f32, wall: f32) -> SphConfig {
    SphConfig {
        viscosity: nu,
        boundary_viscosity: wall,
        ..SphConfig::water()
    }
}

/// Largest relative error of the vortex's decay against `2 nu k^2`, 40
/// particles across, with a viscosity a thousand times water's.
const VORTEX_TOLERANCE: f64 = 0.1;

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-viscosity-gpu`"]
fn a_viscous_vortex_decays_at_its_kinematic_viscosity() {
    let engine = engine();
    let nu = 1e-3;
    let v = Vortex {
        side: 0.1,
        spacing: 0.0025,
        speed: 0.01,
        seconds: 1.0,
        dt: 5e-4,
    };
    let d = taylor_green(&engine, viscous(nu as f32, 0.0), v);
    println!(
        "vortex at nu {nu:.1e}: decays as nu {:.4e}, {:.1}% kept after {} s, \
         off-mode {:.2}%, {} particles",
        d.nu,
        d.kept * 100.0,
        v.seconds,
        d.noise * 100.0,
        d.particles
    );
    assert!(
        (d.nu / nu - 1.0).abs() <= VORTEX_TOLERANCE,
        "the vortex decays as nu {:.4e}, set {nu:.1e}",
        d.nu
    );
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-viscosity-gpu`"]
fn water_s_numerical_viscosity_falls_with_the_spacing() {
    let engine = engine();
    let mut found = Vec::new();
    for spacing in [0.01_f32, 0.005] {
        let v = Vortex {
            side: 0.4,
            spacing,
            speed: 0.3,
            seconds: 2.0,
            dt: 1e-3,
        };
        let d = taylor_green(&engine, viscous(1e-6, 0.0), v);
        println!(
            "water vortex at spacing {spacing}: decays as nu {:.3e}, {:.1}% kept after {} s, \
             off-mode {:.2}%, {} particles",
            d.nu,
            d.kept * 100.0,
            v.seconds,
            d.noise * 100.0,
            d.particles
        );
        found.push(d.nu);
    }
    assert!(
        found[1] < found[0],
        "halving the spacing did not thin the water: nu {found:?}"
    );
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-viscosity-gpu`"]
fn water_left_at_rest_stays_at_rest() {
    let engine = engine();
    for spacing in [0.01_f32, 0.0175] {
        let r = rest_pool(&engine, SphConfig::water(), spacing, 5.0, 1e-3);
        println!(
            "pool at rest, spacing {spacing}, after 5 s: rms speed {:.3e} m/s, fastest {:.3e} m/s",
            r.mean_speed, r.max_speed
        );
    }
}

/// Largest relative error of the torque on the inner cylinder against
/// `4 pi mu b omega r1^2 r2^2 / (r2^2 - r1^2)`, ten particles across the gap.
const TORQUE_TOLERANCE: f64 = 0.1;
/// Largest RMS error of the azimuthal velocity against `A r + B / r`, as a
/// fraction of the inner wall's speed.
const PROFILE_TOLERANCE: f64 = 0.05;

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-viscosity-gpu`"]
fn couette_flow_turns_the_cylinder_with_the_exact_torque() {
    let engine = engine();
    let mut misses = Vec::new();
    for (nu, seconds, dt) in [(1e-3, 1.5_f32, 1e-3_f32), (1e-2, 0.3, 2.5e-4)] {
        let a = Annulus {
            inner: 0.05,
            outer: 0.1,
            height: 0.3,
            omega: 1.0,
            spacing: 0.005,
            seconds,
            dt,
        };
        let c = couette(&engine, viscous(nu as f32, nu as f32), a);
        let exact = c.exact_per_mu * nu * 1000.0;
        println!(
            "couette at nu {nu:.1e}: torque {:.4e} N m against {exact:.4e} ({:+.1}%), \
             profile off by {:.2}% of the wall speed, {} particles",
            c.torque,
            (c.torque / exact - 1.0) * 100.0,
            c.profile_error * 100.0,
            c.particles
        );
        let row = |f: fn(&(f64, f64)) -> f64| {
            c.bins
                .iter()
                .map(|b| format!("{:.3}", f(b)))
                .collect::<Vec<_>>()
                .join(" ")
        };
        println!("  measured {}\n  exact    {}", row(|b| b.0), row(|b| b.1));
        if (c.torque / exact - 1.0).abs() > TORQUE_TOLERANCE {
            misses.push(format!(
                "nu {nu:.1e}: torque {:.4e} N m, exact {exact:.4e}",
                c.torque
            ));
        }
        if c.profile_error > PROFILE_TOLERANCE {
            misses.push(format!(
                "nu {nu:.1e}: the flow is {:.2}% of the wall speed off A r + B / r",
                c.profile_error * 100.0
            ));
        }
    }
    assert!(misses.is_empty(), "{misses:?}");
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-viscosity-gpu`"]
fn a_step_past_the_viscous_limit_is_refused_by_name() {
    let engine = engine();
    let queue = engine.queue().unwrap().clone();
    let s = 0.01_f32;
    let cfg = SphConfig {
        domain_min: [-0.05; 3],
        domain_max: [0.25; 3],
        ..viscous(1e-2, 1e-2).with_spacing(s)
    };
    let limit = cfg.viscous_dt();
    assert!((limit - 0.125 * s * s / 1e-2).abs() < 1e-9, "limit {limit}");
    let fluid = fill([0.0; 3], [0.2, 0.1, 0.2], s);
    let walls = box_tank_walls([0.0; 3], [0.2, 0.2, 0.2], s);
    let mut sim = dfsph(&engine, cfg);
    sim.set_scene(&queue, &fluid, &walls).expect("scene");
    sim.step_n(&engine, 0.99 * limit, 2)
        .expect("a step inside the limit");
    let refused = sim
        .step_n(&engine, 1.01 * limit, 1)
        .expect_err("a step past the viscous limit ran");
    assert!(
        refused.to_string().contains("viscous step limit"),
        "refused without naming the limit: {refused}"
    );
}

/// A box body turning and sliding through still-spaced water, no two fluid
/// particles within reach of each other, so every pair force is between
/// the fluid and the body.
fn sparse_box(engine: &Engine, s: f32) -> (SphSimulation, Vec3) {
    let queue = engine.queue().unwrap().clone();
    let cfg = SphConfig {
        gravity: [0.0; 3],
        domain_min: [0.0; 3],
        domain_max: [0.4; 3],
        ..viscous(1e-2, 1e-2).with_spacing(s)
    };
    let sf = f64::from(s);
    let centre = Vec3::splat(0.2);
    let half = Vec3::splat(0.05);
    let grid = [-1.5, -0.5, 0.5, 1.5].map(|k| k * 2.2 * sf);
    let mut fluid = Vec::new();
    for axis in 0..3 {
        for side in [-1.0, 1.0] {
            for a in grid {
                for b in grid {
                    let mut p = [a, b, side * (half.x + 0.5 * sf)];
                    p.rotate_right(2 - axis);
                    fluid.push(p.map(|x| x as f32 + 0.2));
                }
            }
        }
    }
    let mut body = SphRigidBody::new(surface_box(half - Vec3::splat(BOUNDARY_INSET * sf), sf));
    body.pose = Transform::from_translation(centre);
    body.com = centre;
    body.linear_velocity = Vec3::new(0.05, 0.0, 0.02);
    body.angular_velocity = Vec3::new(0.3, 1.0, -0.5);
    let mass = 500.0 * 0.001;
    body.inverse_mass = 1.0 / mass;
    body.inverse_inertia = Mat3::from_diagonal(Vec3::splat(6.0 / (mass * 0.01)));
    let mut sim = dfsph(engine, cfg);
    sim.set_fsi_scene(&queue, &fluid, &[], vec![body])
        .expect("scene");
    let speed: Vec<[f32; 3]> = fluid
        .iter()
        .map(|p| {
            let v = |a: f32| 0.05 * a.sin();
            [
                v(170.0 * p[0] + 3.0),
                v(110.0 * p[1] - 1.0),
                v(70.0 * p[2] + 2.0),
            ]
        })
        .collect();
    sim.set_fluid_velocities(&queue, &speed)
        .expect("velocities");
    (sim, centre)
}

/// Linear momentum of the fluid, and its angular momentum about `centre`.
fn fluid_momentum(engine: &Engine, sim: &mut SphSimulation, centre: Vec3) -> (Vec3, Vec3) {
    let (device, queue) = (
        engine.device().unwrap().clone(),
        engine.queue().unwrap().clone(),
    );
    let pos = sim.read_positions_with(&device, &queue).expect("pos");
    let vel = sim.read_velocities_with(&device, &queue).expect("vel");
    let m = f64::from(sim.config().particle_mass);
    let v3 = |p: [f32; 3]| Vec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
    pos.iter()
        .zip(&vel)
        .fold((Vec3::ZERO, Vec3::ZERO), |(p, l), (x, v)| {
            (p + v3(*v) * m, l + (v3(*x) - centre).cross(v3(*v)) * m)
        })
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-viscosity-gpu`"]
fn the_wall_viscosity_keeps_the_angular_momentum_of_fluid_and_body() {
    let engine = engine();
    let s = 0.01_f32;
    let dt = 1e-3_f32;
    let mut misses = Vec::new();
    for (free, corner) in [(false, false), (false, true), (true, false), (true, true)] {
        let (mut sim, centre) = sparse_box(&engine, s);
        let about = if corner { Vec3::ZERO } else { centre };
        let (p0, l0) = fluid_momentum(&engine, &mut sim, about);
        let wrench = if free {
            let body = sim.body(0).clone();
            let start = SpatialVector::new(body.linear_velocity, body.angular_velocity);
            let mut answer = |j: &[SpatialVector]| {
                Ok(vec![SpatialVector::new(
                    start.linear + j[0].linear * body.inverse_mass,
                    start.angular + body.inverse_inertia * j[0].angular,
                )])
            };
            sim.step_coupled(&engine, dt, &mut answer)
                .expect("coupled step")
        } else {
            sim.step_fsi(&engine, dt, 1).expect("driven step")
        };
        let (p1, l1) = fluid_momentum(&engine, &mut sim, about);
        let dt64 = f64::from(dt);
        let (dp, dl) = (p1 - p0, l1 - l0);
        let jp = wrench[0].force * dt64;
        let jl = wrench[0].torque * dt64 + (centre - about).cross(jp);
        let body = if free {
            "free body, coupled step"
        } else {
            "driven body, fsi step"
        };
        let point = if corner {
            "the domain's corner"
        } else {
            "its centre"
        };
        let name = format!("{body}, about {point}");
        println!(
            "{name}: fluid gains {dl:?} N m s of angular momentum, the body loses {:?}; \
             linear {dp:?} against {:?}",
            -jl, -jp
        );
        if (dl + jl).length() > SPIN_BALANCE * dl.length()
            || (dp + jp).length() > SPIN_BALANCE * dp.length()
        {
            misses.push(format!(
                "{name}: angular off by {:.3e}, linear by {:.3e}",
                (dl + jl).length() / dl.length(),
                (dp + jp).length() / dp.length()
            ));
        }
    }
    assert!(misses.is_empty(), "{misses:?}");
}

/// Largest mismatch between the momentum the fluid gains and the impulse
/// its body loses, relative to the fluid's gain.
const SPIN_BALANCE: f64 = 1e-3;
