//! Strong two-way coupling of DFSPH water with a light `RigidWorld` crate
//! (200 kg/m^3): the world solves the crate's step in every density
//! iteration of each DFSPH substep.
//! Run with `make test-sph-strong-gpu`.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_math::{Mat3, Quat, Transform, Vec3};
use molla_sim::MassProperties;
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry};
use molla_solvers::coupling::{self, SphRigid};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::sph::{DfsphSettings, PressureSolver};
use molla_solvers::{SphConfig, SphSimulation, box_tank_walls};

const S: f32 = 0.01;
const TANK: [f32; 3] = [0.6, 0.45, 0.6];
const DEPTH: f32 = 0.25;
const HALF: Vec3 = Vec3::new(0.12, 0.06, 0.12);
const DENSITY: f64 = 200.0;
/// One frame, and the DFSPH substeps inside it.
const FRAME: f64 = 1.0 / 30.0;
const SUBSTEPS: u32 = 16;
/// Start-up of the still pool, left out of the peak speed.
const SETTLE: f64 = 1.0;

fn engine() -> Engine {
    Engine::new_gpu().expect("GPU adapter required")
}

fn config() -> SphConfig {
    SphConfig {
        domain_min: [-2.0 * S; 3],
        domain_max: [TANK[0] + 2.0 * S, TANK[1] + 2.0 * S, TANK[2] + 2.0 * S],
        ..SphConfig::water().with_spacing(S).with_sound_speed(20.0)
    }
}

fn crate_body(world: &mut RigidWorld, pose: Transform) -> BodyHandle {
    let mass = DENSITY * 8.0 * HALF.x * HALF.y * HALF.z;
    let d = HALF * 2.0;
    let inertia = Vec3::new(
        d.y * d.y + d.z * d.z,
        d.x * d.x + d.z * d.z,
        d.x * d.x + d.y * d.y,
    ) * (mass / 12.0);
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: molla_sim::BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(inertia),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: HALF });
    desc.parent = Some(body);
    world.scene.insert_collider(desc).unwrap();
    body
}

/// DFSPH at 10x the WCSPH step, held to 0.05% mean compression.
fn settings() -> DfsphSettings {
    DfsphSettings {
        max_density_error: 5e-4,
        ..DfsphSettings::default()
    }
}

fn archimedes_draft() -> f64 {
    DENSITY * 2.0 * HALF.y / 1000.0
}

/// Water at `DEPTH` filling the tank, minus the space the crate takes at `pose`.
fn pool(pose: Transform) -> Vec<[f32; 3]> {
    let n = |k: usize| (TANK[k] / S).round() as i32;
    let top = (DEPTH / S).round() as i32;
    let mut v = Vec::new();
    for ix in 0..n(0) {
        for iy in 0..top {
            for iz in 0..n(2) {
                let p = [
                    (ix as f32 + 0.5) * S,
                    (iy as f32 + 0.5) * S,
                    (iz as f32 + 0.5) * S,
                ];
                let local =
                    pose.inverse_transform_point(Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64));
                let clear = HALF + Vec3::splat(0.25 * S as f64);
                if (0..3).any(|k| local[k].abs() > clear[k]) {
                    v.push(p);
                }
            }
        }
    }
    v
}

struct Run {
    world: RigidWorld,
    sim: SphSimulation,
    coupled: SphRigid,
    body: BodyHandle,
    /// Largest speed of the crate, and largest gap between the GPU's and the world's
    /// end-of-frame velocity.
    peak_speed: f64,
    mismatch: f64,
    max_iterations: u32,
}

fn start(engine: &Engine, pose: Transform, settings: DfsphSettings) -> Run {
    let mut world = RigidWorld::new().unwrap();
    let body = crate_body(&mut world, pose);
    let (coupled, bodies) = SphRigid::sample(&world, vec![body], S as f64).unwrap();
    let mut sim = SphSimulation::new(engine, config()).unwrap();
    sim.set_pressure_solver(PressureSolver::Dfsph(settings))
        .unwrap();
    let walls = box_tank_walls([0.0; 3], TANK, S);
    sim.set_fsi_scene(engine.queue().unwrap(), &pool(pose), &walls, bodies)
        .unwrap();
    Run {
        world,
        sim,
        coupled,
        body,
        peak_speed: 0.0,
        mismatch: 0.0,
        max_iterations: 0,
    }
}

impl Run {
    /// Advance by `seconds` of 1/30 s frames; returns the mean fluid force on the crate.
    fn advance(&mut self, engine: &Engine, seconds: f64) -> Vec3 {
        let dt = (FRAME / SUBSTEPS as f64) as f32;
        let frames = (seconds / FRAME).round() as usize;
        let mut force = Vec3::ZERO;
        for _ in 0..frames {
            force += self
                .coupled
                .step(&mut self.world, &mut self.sim, engine, dt, SUBSTEPS)
                .unwrap()[0]
                .force;
            let world = self.state().linear_velocity;
            let fluid = self.sim.body(0).linear_velocity;
            self.peak_speed = self.peak_speed.max(world.length());
            self.mismatch = self.mismatch.max((world - fluid).length());
            let stats = self.sim.read_dfsph_stats(engine).unwrap();
            self.max_iterations = self.max_iterations.max(stats.max_density_iterations);
        }
        force / frames.max(1) as f64
    }

    fn state(&self) -> coupling::BodyState {
        coupling::body_state(&self.world, self.body).unwrap()
    }

    /// Fluid head over `level` in rest-volume terms, over the lattice columns more
    /// than two spacings from the walls and outside the central 0.4 m square.
    fn head_above(&mut self, engine: &Engine, level: f64) -> f64 {
        let pos = self.sim.read_positions(engine).unwrap();
        let n = (TANK[0] / S).round() as i32;
        let inner = |i: i32| (10..n - 10).contains(&i);
        let open = |i: i32, k: i32| {
            (2..n - 2).contains(&i) && (2..n - 2).contains(&k) && !(inner(i) && inner(k))
        };
        let columns = (0..n)
            .flat_map(|i| (0..n).map(move |k| (i, k)))
            .filter(|&(i, k)| open(i, k))
            .count();
        let s = S as f64;
        let volume: f64 = pos
            .iter()
            .filter(|p| open((p[0] / S).floor() as i32, (p[2] / S).floor() as i32))
            .map(|p| ((p[1] as f64 + 0.5 * s - level) / s).clamp(0.0, 1.0))
            .sum();
        volume * s / columns as f64
    }
}

fn tilt(rotation: Quat) -> f64 {
    (rotation * Vec3::Y).angle_between(Vec3::Y).to_degrees()
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-strong-gpu`"]
fn light_crate_floats_at_its_draft() {
    let engine = engine();
    let draft = archimedes_draft();
    let centre = Vec3::new(0.3, DEPTH as f64 - draft + HALF.y, 0.3);
    let mut run = start(&engine, Transform::from_translation(centre), settings());
    run.advance(&engine, SETTLE);
    run.peak_speed = 0.0;
    run.advance(&engine, 2.0);
    let (mut head, mut lift, mut speed) = (0.0, 0.0, 0.0_f64);
    let samples = 10;
    for _ in 0..samples {
        lift += run.advance(&engine, FRAME * 3.0).y / samples as f64;
        let bottom = run.state().com().y - HALF.y;
        head += run.head_above(&engine, bottom) / samples as f64;
        speed = speed.max(run.state().linear_velocity.length());
    }
    let state = run.state();
    let weight = state.mass * 9.81;
    let drift = (state.com() - centre).with_y(0.0).length();
    println!(
        "light crate: draft {head:.4} m vs Archimedes {draft:.4} m ({:+.2}%), lift {lift:.3} N \
         of weight {weight:.3} N, late speed {speed:.4} m/s, peak speed after {SETTLE} s {:.4} m/s, \
         tilt {:.2} deg, \
         drift {drift:.4} m, GPU-world velocity gap {:.2e} m/s, density iterations up to {}",
        100.0 * (head / draft - 1.0),
        run.peak_speed,
        tilt(state.pose.rotation),
        run.mismatch,
        run.max_iterations
    );
    assert!(
        run.peak_speed < 0.01,
        "the crate oscillates at {} m/s",
        run.peak_speed
    );
    assert!(
        run.mismatch < 1e-4,
        "the fluid's crate ends the frame {} m/s off the world's",
        run.mismatch
    );
    assert!(speed < 0.005, "the crate never settles ({speed} m/s)");
    assert!(
        (head / draft - 1.0).abs() < 0.10,
        "draft {head:.4} m vs Archimedes {draft:.4} m"
    );
    assert!(
        (lift / weight - 1.0).abs() < 0.05,
        "lift {lift:.3} N vs weight {weight:.3} N"
    );
    assert!(tilt(state.pose.rotation) < 2.0, "the crate tipped");
    assert!(drift < 0.02, "the crate drifted {drift} m");
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-strong-gpu`"]
fn tilted_light_crate_rights_itself() {
    let engine = engine();
    let draft = archimedes_draft();
    let start_tilt = 10.0_f64.to_radians();
    let pose = Transform::new(
        Vec3::new(0.3, DEPTH as f64 - draft + HALF.y, 0.3),
        Quat::from_rotation_z(start_tilt),
    );
    let mut run = start(&engine, pose, settings());
    let mut least = start_tilt.to_degrees();
    for _ in 0..20 {
        run.advance(&engine, 0.1);
        least = least.min(tilt(run.state().pose.rotation));
    }
    let end = tilt(run.state().pose.rotation);
    println!(
        "tilted crate: from {:.1} deg, least tilt {least:.2} deg, after 2 s {end:.2} deg, \
         peak speed {:.3} m/s, GPU-world gap {:.2e} m/s",
        start_tilt.to_degrees(),
        run.peak_speed,
        run.mismatch
    );
    assert!(
        least < 1.0,
        "the crate never came upright (least tilt {least} deg)"
    );
    assert!(end < 2.0, "the crate ends tilted {end} deg");
    assert!(run.mismatch < 1e-4, "GPU-world gap {} m/s", run.mismatch);
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-strong-gpu`"]
fn light_crate_released_under_water_rises_and_floats() {
    let engine = engine();
    let start_y = HALF.y + 0.04;
    let mut run = start(
        &engine,
        Transform::from_translation(Vec3::new(0.3, start_y, 0.3)),
        settings(),
    );
    let mut rise: f64 = 0.0;
    for _ in 0..30 {
        run.advance(&engine, 0.1);
        rise = rise.max(run.state().linear_velocity.y);
    }
    let draft = archimedes_draft();
    let state = run.state();
    let bottom = state.com().y - HALF.y;
    let head = run.head_above(&engine, bottom);
    println!(
        "rising crate: peak upward speed {rise:.3} m/s, peak speed {:.3} m/s, final draft \
         {head:.4} m vs {draft:.4} m, final speed {:.4} m/s, tilt {:.2} deg, GPU-world gap {:.2e} m/s",
        run.peak_speed,
        state.linear_velocity.length(),
        tilt(state.pose.rotation),
        run.mismatch
    );
    assert!(rise > 0.2, "the submerged crate never rose ({rise} m/s)");
    assert!(
        run.peak_speed < 1.5,
        "the crate reached {} m/s",
        run.peak_speed
    );
    assert!(
        state.linear_velocity.length() < 0.05,
        "the crate is still moving at {} m/s",
        state.linear_velocity.length()
    );
    assert!(
        (head / draft - 1.0).abs() < 0.25,
        "after rising the crate floats at {head:.4} m draft"
    );
}
