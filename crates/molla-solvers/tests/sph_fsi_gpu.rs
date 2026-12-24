//! Two-way coupling of GPU SPH water with `RigidWorld` bodies.
//! Run with `make test-sph-gpu`.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_math::{Mat3, Quat, Transform, Vec3};
use molla_sim::MassProperties;
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry};
use molla_solvers::coupling::{self, SphRigid};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::{SphConfig, SphSimulation, box_tank_walls};

const S: f32 = 0.01;
const TANK: [f32; 3] = [0.6, 0.45, 0.6];
const DEPTH: f32 = 0.25;
const HALF: Vec3 = Vec3::new(0.12, 0.06, 0.12);
const DENSITY: f64 = 500.0;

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

fn floating_box(world: &mut RigidWorld, pose: Transform) -> BodyHandle {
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

fn archimedes_draft() -> f64 {
    DENSITY * 2.0 * HALF.y / 1000.0
}

/// Water at `DEPTH` filling the tank, minus the space the box takes at `pose`.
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
}

fn start(engine: &Engine, pose: Transform) -> Run {
    let mut world = RigidWorld::new().unwrap();
    let body = floating_box(&mut world, pose);
    let (coupled, bodies) = SphRigid::sample(&world, vec![body], S as f64).unwrap();
    let mut sim = SphSimulation::new(engine, config()).unwrap();
    let walls = box_tank_walls([0.0; 3], TANK, S);
    sim.set_fsi_scene(engine.queue().unwrap(), &pool(pose), &walls, bodies)
        .unwrap();
    Run {
        world,
        sim,
        coupled,
        body,
    }
}

impl Run {
    /// Advance by `seconds`; returns the mean fluid force on the body.
    fn advance(&mut self, engine: &Engine, seconds: f64) -> Vec3 {
        let dt = config().stable_dt();
        let substeps = (1.0 / 240.0 / dt as f64).ceil() as u32;
        let frame = dt as f64 * substeps as f64;
        let frames = (seconds / frame).round() as usize;
        let mut force = Vec3::ZERO;
        for _ in 0..frames {
            force += self
                .coupled
                .step(&mut self.world, &mut self.sim, engine, dt, substeps)
                .unwrap()[0]
                .force;
        }
        force / frames.max(1) as f64
    }

    fn state(&self) -> coupling::BodyState {
        coupling::body_state(&self.world, self.body).unwrap()
    }

    /// Mean free-surface height over every particle column clear of the walls and the body.
    fn water_level(&mut self, engine: &Engine) -> f64 {
        let pos = self.sim.read_positions(engine).unwrap();
        let centre = self.state().com();
        let mut tops = std::collections::HashMap::new();
        for p in &pos {
            let off_wall = [0, 2].iter().all(|&k| p[k].min(TANK[k] - p[k]) > 2.0 * S);
            let off_body = [0, 2].iter().any(|&k| {
                (p[k] as f64 - centre[k]).abs()
                    > HALF.x.max(HALF.z) * std::f64::consts::SQRT_2 + 3.0 * S as f64
            });
            if off_wall && off_body {
                let key = ((p[0] / S) as i32, (p[2] / S) as i32);
                let top = tops.entry(key).or_insert(f32::MIN);
                *top = top.max(p[1]);
            }
        }
        tops.values().map(|y| *y as f64).sum::<f64>() / tops.len() as f64 + 0.5 * S as f64
    }

    /// Fluid head over `level` in rest-volume terms: particle volume above `level`
    /// per unit area, over the lattice columns more than two spacings from the walls
    /// and outside the central 0.4 m square that holds the body.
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
#[ignore = "needs a wgpu adapter; run with `make test-sph-gpu`"]
fn floating_box_settles_at_the_archimedes_draft() {
    let engine = engine();
    let draft = archimedes_draft();
    let centre = Vec3::new(0.3, DEPTH as f64 - draft + HALF.y, 0.3);
    let mut run = start(&engine, Transform::from_translation(centre));
    run.advance(&engine, 3.0);
    let (mut head, mut surface, mut lift) = (0.0, 0.0, 0.0);
    for _ in 0..80 {
        lift += run.advance(&engine, 0.025).y / 80.0;
        let bottom = run.state().com().y - HALF.y;
        head += run.head_above(&engine, bottom) / 80.0;
        surface += (run.water_level(&engine) - bottom) / 80.0;
    }
    let measured = head;
    let state = run.state();
    let weight = state.mass * 9.81;
    let drift = (state.com() - centre).with_y(0.0).length();
    println!(
        "float: draft (head over the bottom) {measured:.4} m vs Archimedes {draft:.4} m ({:+.2}%), \
         top-particle surface {surface:.4} m, lift {lift:.3} N of weight {weight:.3} N, \
         tilt {:.2} deg, speed {:.4} m/s, drift {drift:.4} m",
        100.0 * (measured / draft - 1.0),
        tilt(state.pose.rotation),
        state.linear_velocity.length()
    );
    assert!(drift < 0.02, "the box drifted {drift} m toward a wall");
    assert!(
        (measured / draft - 1.0).abs() < 0.05,
        "draft {measured:.4} m vs Archimedes {draft:.4} m"
    );
    assert!(tilt(state.pose.rotation) < 2.0, "the box tipped");
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-gpu`"]
fn tilted_box_rights_itself() {
    let engine = engine();
    let draft = archimedes_draft();
    let pose = Transform::new(
        Vec3::new(0.3, DEPTH as f64 - draft + HALF.y, 0.3),
        Quat::from_rotation_z(20f64.to_radians()),
    );
    let mut run = start(&engine, pose);
    let mut worst_late: f64 = 0.0;
    for step in 0..12 {
        run.advance(&engine, 0.25);
        if step >= 8 {
            worst_late = worst_late.max(tilt(run.state().pose.rotation));
        }
    }
    println!("righting: tilt after 2-3 s at most {worst_late:.2} deg (from 20 deg)");
    assert!(
        worst_late < 4.0,
        "the box stays tilted at {worst_late:.2} deg"
    );
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-gpu`"]
fn light_box_released_under_water_rises_and_floats() {
    let engine = engine();
    let start_y = HALF.y + 0.04;
    let mut run = start(
        &engine,
        Transform::from_translation(Vec3::new(0.3, start_y, 0.3)),
    );
    let mut peak_speed: f64 = 0.0;
    for _ in 0..40 {
        run.advance(&engine, 0.05);
        peak_speed = peak_speed.max(run.state().linear_velocity.y);
    }
    let draft = archimedes_draft();
    let bottom = run.state().com().y - HALF.y;
    let head = run.head_above(&engine, bottom);
    println!(
        "rise: peak upward speed {peak_speed:.3} m/s, final draft {head:.4} m vs {draft:.4} m"
    );
    assert!(
        peak_speed > 0.2,
        "the submerged box never rose ({peak_speed} m/s)"
    );
    assert!(
        (head / draft - 1.0).abs() < 0.15,
        "after rising the box floats at {head:.4} m draft"
    );
}
