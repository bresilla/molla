//! `SphSimulation::step_coupled` asks its rigid solver for the bodies'
//! twists once for the anchor and once per round of the GPU-side density
//! solve, or, with no rounds, in every density iteration, each question
//! holding the impulse from before the density solve; it ends on the last
//! answer, whose wrench is the samples' summed load. Light and neutral
//! crates, free or in `RigidWorld`, stay within the spread of repeated
//! every-iteration runs plus what the predicted solve's stopping rule allows,
//! whatever response they state, also when a step runs out of rounds and
//! finishes on that solve, and a body the solver keeps on
//! its velocity loads like a kinematic one. Through `SphRigid` that solver is
//! `RigidWorld`, whose contacts hold crates on the tank floor, its walls and
//! each other at every substep, in an empty tank and under water, and whose
//! friction stops a crate sliding on the floor. Run with
//! `make test-sph-coupled-gpu`.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_sim::MassProperties;
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry};
use molla_solvers::coupling::SphRigid;
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::sph::{CouplingStats, DfsphSettings, PressureSolver, SphWrench, surface_box};
use molla_solvers::{SphConfig, SphRigidBody, SphSimulation, box_tank_walls};

const S: f32 = 0.01;
const TANK: [f32; 3] = [0.4, 0.3, 0.4];
const DEPTH: f32 = 0.2;
const HALF: Vec3 = Vec3::new(0.06, 0.03, 0.06);
const DENSITY: f64 = 2500.0;
/// DFSPH substep: 16 per 1/30 s frame.
const DT: f64 = 1.0 / 480.0;
/// Penetration allowed at any substep: a tenth of the spacing.
const SLOP: f64 = 0.1 * S as f64;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);
const FRICTION: f64 = 0.5;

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

fn settings() -> DfsphSettings {
    DfsphSettings {
        max_density_error: 5e-4,
        ..DfsphSettings::default()
    }
}

/// The density solve asking the rigid solver every iteration.
fn exact() -> DfsphSettings {
    DfsphSettings {
        coupling_rounds: 0,
        ..settings()
    }
}

/// What the coupled steps did between `before` and `after`.
fn since(after: CouplingStats, before: CouplingStats) -> CouplingStats {
    CouplingStats {
        steps: after.steps - before.steps,
        rounds: after.rounds - before.rounds,
        restarts: after.restarts - before.restarts,
        refused: after.refused - before.refused,
        iterations: after.iterations - before.iterations,
        fallbacks: after.fallbacks - before.fallbacks,
        stops: after.stops - before.stops,
        stopped_iterations: after.stopped_iterations - before.stopped_iterations,
        stops_asked: after.stops_asked - before.stops_asked,
        asks: after.asks - before.asks,
        reads: after.reads - before.reads,
        resumes: after.resumes - before.resumes,
        most_resumes: after.most_resumes,
        unsettled: after.unsettled - before.unsettled,
        most_off: after.most_off,
    }
}

fn mass(density: f64) -> f64 {
    density * 8.0 * HALF.x * HALF.y * HALF.z
}

/// Water at `DEPTH` over the tank, clear of the crates at `centres`.
fn pool(centres: &[Vec3]) -> Vec<[f32; 3]> {
    let n = |k: usize| (TANK[k] / S).round() as i32;
    let top = (DEPTH / S).round() as i32;
    let clear = HALF + Vec3::splat(0.25 * S as f64);
    let mut v = Vec::new();
    for ix in 0..n(0) {
        for iy in 0..top {
            for iz in 0..n(2) {
                let p = [
                    (ix as f32 + 0.5) * S,
                    (iy as f32 + 0.5) * S,
                    (iz as f32 + 0.5) * S,
                ];
                let q = Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
                if centres
                    .iter()
                    .all(|c| (0..3).any(|k| (q - *c)[k].abs() > clear[k]))
                {
                    v.push(p);
                }
            }
        }
    }
    v
}

/// A fluid simulation in the tank with one free crate at `centre`, under water.
fn pool_with_crate(engine: &Engine, centre: Vec3, solver: PressureSolver) -> SphSimulation {
    let mut body = SphRigidBody::new(surface_box(HALF, S as f64));
    body.pose = Transform::from_translation(centre);
    body.com = centre;
    let mut sim = SphSimulation::new(engine, config()).unwrap();
    sim.set_pressure_solver(solver).unwrap();
    let walls = box_tank_walls([0.0; 3], TANK, S);
    sim.set_fsi_scene(
        engine.queue().unwrap(),
        &pool(&[centre]),
        &walls,
        vec![body],
    )
    .unwrap();
    sim
}

/// Floor and side walls as static slabs of `friction` around the tank.
fn tank(world: &mut RigidWorld, friction: f64) {
    let [x, y, z] = TANK.map(f64::from);
    let slabs = [
        (
            Vec3::new(0.5 * x, -0.05, 0.5 * z),
            Vec3::new(0.5 * x + 0.1, 0.05, 0.5 * z + 0.1),
        ),
        (
            Vec3::new(-0.05, 0.5 * y, 0.5 * z),
            Vec3::new(0.05, 0.5 * y, 0.5 * z + 0.1),
        ),
        (
            Vec3::new(x + 0.05, 0.5 * y, 0.5 * z),
            Vec3::new(0.05, 0.5 * y, 0.5 * z + 0.1),
        ),
        (
            Vec3::new(0.5 * x, 0.5 * y, -0.05),
            Vec3::new(0.5 * x + 0.1, 0.5 * y, 0.05),
        ),
        (
            Vec3::new(0.5 * x, 0.5 * y, z + 0.05),
            Vec3::new(0.5 * x + 0.1, 0.5 * y, 0.05),
        ),
    ];
    for (centre, half) in slabs {
        let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
        desc.pose = Transform::from_translation(centre);
        desc.friction = friction;
        world.scene.insert_collider(desc).unwrap();
    }
}

fn crate_body(world: &mut RigidWorld, pose: Transform, friction: f64, density: f64) -> BodyHandle {
    let mass = mass(density);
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
    desc.friction = friction;
    world.scene.insert_collider(desc).unwrap();
    body
}

struct Rig {
    world: RigidWorld,
    sim: SphSimulation,
    coupled: SphRigid,
    crates: Vec<BodyHandle>,
}

/// Crates at `poses` in the tank, in water when `wet`, everything of `FRICTION`.
fn rig(engine: &Engine, poses: &[Transform], wet: bool) -> Rig {
    rig_rough(engine, poses, wet, FRICTION)
}

fn rig_rough(engine: &Engine, poses: &[Transform], wet: bool, friction: f64) -> Rig {
    let crates: Vec<_> = poses.iter().map(|&pose| (pose, DENSITY)).collect();
    rig_of(engine, &crates, wet, friction, settings())
}

/// Crates of the given poses and densities, the density solve of `solver`.
fn rig_of(
    engine: &Engine,
    crates: &[(Transform, f64)],
    wet: bool,
    friction: f64,
    solver: DfsphSettings,
) -> Rig {
    let mut world = RigidWorld::new().unwrap();
    tank(&mut world, friction);
    let poses: Vec<_> = crates.iter().map(|&(pose, _)| pose).collect();
    let crates: Vec<_> = crates
        .iter()
        .map(|&(pose, density)| crate_body(&mut world, pose, friction, density))
        .collect();
    let centres: Vec<_> = poses.iter().map(|p| p.position).collect();
    let (coupled, samples) = SphRigid::sample(&world, crates.clone(), S as f64).unwrap();
    let mut sim = SphSimulation::new(engine, config()).unwrap();
    sim.set_pressure_solver(PressureSolver::Dfsph(solver))
        .unwrap();
    let walls = box_tank_walls([0.0; 3], TANK, S);
    let water = if wet { pool(&centres) } else { Vec::new() };
    sim.set_fsi_scene(engine.queue().unwrap(), &water, &walls, samples)
        .unwrap();
    Rig {
        world,
        sim,
        coupled,
        crates,
    }
}

fn corners(pose: Transform) -> impl Iterator<Item = Vec3> {
    (0..8).map(move |k| {
        let sign = |bit: usize| if k & bit == 0 { -1.0 } else { 1.0 };
        pose.transform_point(Vec3::new(
            sign(1) * HALF.x,
            sign(2) * HALF.y,
            sign(4) * HALF.z,
        ))
    })
}

/// Deepest crate corner below the floor or behind a side wall.
fn wall_depth(pose: Transform) -> f64 {
    let [x, _, z] = TANK.map(f64::from);
    corners(pose)
        .map(|c| (-c.y).max(-c.x).max(c.x - x).max(-c.z).max(c.z - z))
        .fold(0.0, f64::max)
}

/// Overlap depth of two crates along their least-overlapping separating
/// axis; negative when they are apart.
fn overlap(a: Transform, b: Transform) -> f64 {
    let axes = |pose: Transform| [Vec3::X, Vec3::Y, Vec3::Z].map(|v| pose.rotation * v);
    let (ua, ub) = (axes(a), axes(b));
    let mut candidates: Vec<Vec3> = ua.iter().chain(&ub).copied().collect();
    for p in ua {
        for q in ub {
            let c = p.cross(q);
            if c.length() > 1e-6 {
                candidates.push(c.normalize());
            }
        }
    }
    let half = HALF.to_array();
    let reach = |u: &[Vec3; 3], n: Vec3| (0..3).map(|k| half[k] * u[k].dot(n).abs()).sum::<f64>();
    let d = b.position - a.position;
    candidates
        .into_iter()
        .map(|n| reach(&ua, n) + reach(&ub, n) - d.dot(n).abs())
        .fold(f64::INFINITY, f64::min)
}

/// Deepest wall penetration and crate overlap after every substep.
struct Track {
    wall: f64,
    overlap: f64,
}

fn run(engine: &Engine, rig: &mut Rig, seconds: f64) -> Track {
    let mut track = Track {
        wall: 0.0,
        overlap: f64::NEG_INFINITY,
    };
    for _ in 0..(seconds / DT).round() as usize {
        rig.coupled
            .step(&mut rig.world, &mut rig.sim, engine, DT as f32, 1)
            .unwrap();
        let poses: Vec<_> = rig.crates.iter().map(|&c| pose(rig, c)).collect();
        for &p in &poses {
            track.wall = track.wall.max(wall_depth(p));
        }
        if let [a, b] = poses[..] {
            track.overlap = track.overlap.max(overlap(a, b));
        }
    }
    track
}

fn pose(rig: &Rig, body: BodyHandle) -> Transform {
    rig.world.scene.body_pose(body).unwrap()
}

fn speed_of(rig: &Rig, body: BodyHandle) -> f64 {
    rig.world.scene.body_velocity(body).unwrap().linear.length()
}

fn bottom(pose: Transform) -> f64 {
    corners(pose).map(|c| c.y).fold(f64::INFINITY, f64::min)
}

fn top(pose: Transform) -> f64 {
    corners(pose).map(|c| c.y).fold(f64::NEG_INFINITY, f64::max)
}

/// A free crate of `mass` under gravity, and every impulse it was handed.
struct Free {
    mass: f64,
    /// Length of its steps (s).
    dt: f64,
    start: SpatialVector,
    asked: Vec<SpatialVector>,
}

impl Free {
    fn of_density(density: f64) -> Self {
        Self {
            mass: density * 8.0 * HALF.x * HALF.y * HALF.z,
            dt: DT,
            start: SpatialVector::ZERO,
            asked: Vec::new(),
        }
    }

    fn inertia(&self) -> f64 {
        let d = HALF * 2.0;
        (d.x * d.x + d.y * d.y) * self.mass / 12.0
    }

    fn answer(&self, j: SpatialVector) -> SpatialVector {
        self.answer_from(self.start, j)
    }

    fn answer_from(&self, start: SpatialVector, j: SpatialVector) -> SpatialVector {
        SpatialVector::new(
            start.linear + GRAVITY * self.dt + j.linear / self.mass,
            start.angular + j.angular / self.inertia(),
        )
    }

    /// Hand `body` this crate's inverse mass and inertia, times `scale`.
    fn state(&self, body: &mut SphRigidBody, scale: f64) {
        body.inverse_mass = scale / self.mass;
        body.inverse_inertia = Mat3::from_diagonal(Vec3::splat(scale / self.inertia()));
    }

    fn twist(&mut self, impulses: &[SpatialVector]) -> Vec<SpatialVector> {
        self.asked.push(impulses[0]);
        vec![self.answer(impulses[0])]
    }
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn with_no_rounds_the_density_solve_asks_every_iteration_and_ends_on_the_last_answer() {
    let engine = engine();
    let centre = Vec3::new(0.2, 0.1, 0.2);
    let mut sim = pool_with_crate(&engine, centre, PressureSolver::Dfsph(exact()));
    for _ in 0..(0.3 / DT).round() as usize {
        sim.step_coupled(&engine, DT as f32, &mut |_| Ok(vec![SpatialVector::ZERO]))
            .unwrap();
    }
    let mut free = Free {
        mass: 1000.0 * 8.0 * HALF.x * HALF.y * HALF.z,
        dt: DT,
        start: SpatialVector::ZERO,
        asked: Vec::new(),
    };
    let mut iterations = 0;
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    for _ in 0..8 {
        free.asked.clear();
        let wrench = sim
            .step_coupled(&engine, DT as f32, &mut |j| Ok(free.twist(j)))
            .unwrap()[0];
        let stats = sim.read_dfsph_stats(&engine).unwrap();
        let body = sim.body(0).clone();
        let forces = sim.read_boundary_forces_with(device, queue).unwrap();
        let on_body = &forces[forces.len() - body.samples.len()..];
        let force: Vec3 = on_body.iter().copied().sum();
        let torque: Vec3 = body
            .world_samples()
            .zip(on_body)
            .map(|((x, _), &f)| (x - body.com).cross(f))
            .sum();
        assert!(
            (wrench.force - force).length() <= 1e-4 * force.length(),
            "wrench {:?} vs the samples' {force:?}",
            wrench.force
        );
        assert!(
            (wrench.torque - torque).length() <= 1e-4 * force.length() * HALF.length(),
            "torque {:?} vs the samples' {torque:?}",
            wrench.torque
        );
        let last = *free.asked.last().unwrap();
        let end = SpatialVector::new(sim.body(0).linear_velocity, sim.body(0).angular_velocity);
        assert_eq!(
            free.asked.len(),
            stats.density_iterations as usize + 2,
            "{} questions for {} density iterations",
            free.asked.len(),
            stats.density_iterations
        );
        iterations = iterations.max(stats.density_iterations);
        let dt = f64::from(DT as f32);
        assert!((wrench.force * dt - last.linear).length() <= 1e-12 * last.linear.length());
        assert!(
            (wrench.torque * dt - last.angular).length() <= 1e-15 + 1e-12 * last.angular.length()
        );
        assert_eq!(end, free.answer(last));
        free.start = end;
    }
    let held = free.asked[0].linear.y;
    let last = free.asked.last().unwrap().linear.y;
    let weight = free.mass * 9.81 * DT;
    println!(
        "neutral crate: asked {} times in the last step, up to {iterations} density iterations, \
         held impulse {held:.4e} N s, last {last:.4e} N s of its weight {weight:.4e} N s, end \
         speed {:.2e} m/s",
        free.asked.len(),
        free.start.linear.length()
    );
    assert!(iterations > 1, "every density solve stopped at once");
    assert!(
        last - held > 0.5 * weight,
        "the density pressure lifts the submerged crate by {:.4e} N s only",
        last - held
    );
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn a_body_the_rigid_solver_keeps_on_its_velocity_moves_the_water_as_a_kinematic_one() {
    let engine = engine();
    let centre = Vec3::new(0.2, 0.1, 0.2);
    let twist = SpatialVector::new(Vec3::new(0.3, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
    for solver in [exact(), settings()] {
        let rounds = solver.coupling_rounds;
        let mut kinematic = pool_with_crate(&engine, centre, PressureSolver::Dfsph(solver));
        let mut coupled = pool_with_crate(&engine, centre, PressureSolver::Dfsph(solver));
        for sim in [&mut kinematic, &mut coupled] {
            sim.body_mut(0).linear_velocity = twist.linear;
            sim.body_mut(0).angular_velocity = twist.angular;
        }
        let (mut gap, mut scale) = (0.0_f64, 0.0_f64);
        let mut asked = Vec::new();
        for step in 0..10 {
            asked.clear();
            let a = kinematic.step_fsi(&engine, DT as f32, 1).unwrap()[0];
            let b = coupled
                .step_coupled(&engine, DT as f32, &mut |j| {
                    asked.push(j[0]);
                    Ok(vec![twist])
                })
                .unwrap()[0];
            gap = gap.max((a.force - b.force).length());
            scale = scale.max(a.force.length());
            if step == 0 {
                println!(
                    "held crate, {rounds} rounds, cold start: first question {:.4e} N s, second \
                     {:.4e} N s, {} questions",
                    asked[0].linear.length(),
                    asked[1].linear.length(),
                    asked.len()
                );
                if rounds == 0 {
                    assert!(
                        asked.len() > 2,
                        "the cold start never iterated the density solve"
                    );
                    assert!(
                        asked[0].linear.length() > 0.0,
                        "the moving crate holds no impulse"
                    );
                    assert_eq!(
                        asked[1], asked[0],
                        "with no pressure yet, the first density question is the held impulse"
                    );
                } else {
                    assert_eq!(
                        asked.len(),
                        2,
                        "the held crate's twist is its prediction, yet the step asked {} times",
                        asked.len()
                    );
                    assert_eq!(
                        asked[0],
                        SpatialVector::ZERO,
                        "a new scene anchors on no impulse"
                    );
                }
            }
        }
        println!(
            "held crate, {rounds} rounds: largest force gap {gap:.3e} N between the coupled and \
             the kinematic step, largest force {scale:.3} N"
        );
        assert!(
            scale > 1.0,
            "the water barely loads the moving crate ({scale} N)"
        );
        assert!(
            gap <= 1e-3 * scale,
            "the coupled step is {gap} N off the kinematic one"
        );
    }
}

/// The crate of `density` held under water for 0.2 s, its free twin
/// stating `scale` times its own response, and the density solve of `solver`.
fn free_pool(
    engine: &Engine,
    density: f64,
    scale: f64,
    solver: DfsphSettings,
) -> (SphSimulation, Free) {
    let centre = Vec3::new(0.2, 0.1, 0.2);
    let mut sim = pool_with_crate(engine, centre, PressureSolver::Dfsph(solver));
    for _ in 0..(0.2 / DT).round() as usize {
        sim.step_coupled(engine, DT as f32, &mut |_| Ok(vec![SpatialVector::ZERO]))
            .unwrap();
    }
    let free = Free::of_density(density);
    free.state(sim.body_mut(0), scale);
    (sim, free)
}

/// One coupled step of the crate under `free`, then the crate moved on its new twist.
fn free_step(engine: &Engine, sim: &mut SphSimulation, free: &mut Free) -> SphWrench {
    let wrench = sim
        .step_coupled(engine, free.dt as f32, &mut |j| Ok(free.twist(j)))
        .unwrap()[0];
    let dt = f64::from(free.dt as f32);
    let body = sim.body_mut(0);
    let shift = body.linear_velocity * dt;
    body.pose.position += shift;
    body.com += shift;
    body.pose.rotation =
        (Quat::from_scaled_axis(body.angular_velocity * dt) * body.pose.rotation).normalize();
    free.start = SpatialVector::new(body.linear_velocity, body.angular_velocity);
    wrench
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn the_predicted_density_solve_asks_for_its_anchor_and_once_per_round() {
    let engine = engine();
    let (mut sim, mut free) = free_pool(&engine, 1000.0, 1.0, settings());
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let dt = f64::from(DT as f32);
    let mut previous = None;
    let mut reads = 0;
    for _ in 0..8 {
        free.asked.clear();
        let before = sim.coupling_stats();
        let start = free.start;
        let wrench = free_step(&engine, &mut sim, &mut free);
        let stats = since(sim.coupling_stats(), before);
        let body = sim.body(0).clone();
        let forces = sim.read_boundary_forces_with(device, queue).unwrap();
        let on_body = &forces[forces.len() - body.samples.len()..];
        let force: Vec3 = on_body.iter().copied().sum();
        assert!(
            (wrench.force - force).length() <= 1e-4 * force.length(),
            "wrench {:?} vs the samples' {force:?}",
            wrench.force
        );
        assert_eq!(
            stats.fallbacks, 0,
            "a free crate stating its own response fell back"
        );
        assert_eq!(
            stats.rounds, 1,
            "a free crate stating its own response took {} rounds",
            stats.rounds
        );
        assert_eq!(
            free.asked.len() as u64,
            1 + stats.rounds,
            "{} questions in {} rounds",
            free.asked.len(),
            stats.rounds
        );
        assert_eq!(stats.asks, free.asked.len() as u64);
        if let Some(previous) = previous {
            let anchor: SpatialVector = free.asked[0];
            assert!(
                (anchor - previous).linear.length() <= 1e-9 * previous.linear.length(),
                "anchored on {anchor:?}, not the last step's impulse {previous:?}"
            );
        }
        let last = *free.asked.last().unwrap();
        assert!((wrench.force * dt - last.linear).length() <= 1e-12 * last.linear.length());
        assert_eq!(free.start, free.answer_from(start, last));
        previous = Some(last);
        reads += stats.reads;
    }
    println!(
        "neutral free crate: one round and two questions a step, {:.2} reads a step, ends at \
         {:.3e} m/s",
        reads as f64 / 8.0,
        free.start.linear.length()
    );
    assert!(reads <= 16, "{reads} reads in 8 steps");
}

/// Every-iteration runs of a free crate whose spread is the noise band.
const NOISE_RUNS: usize = 5;

/// Every-iteration runs of it at half the step.
const HALVED_RUNS: usize = 3;

/// Most fallbacks of a lone coupling round over a run, one per independent
/// direction of a rigid body's response; a dimension count, not a bound
/// proved for BFGS.
const LONE_ROUND_FALLBACKS: usize = 6;

/// Most density iterations of a round the GPU stopped for a body moving
/// faster than a kernel radius per step on its free response. It checks
/// that the stop ends the round before the cap of 100, not a physical limit;
/// such rounds stop after 23 to 26.
const STOPPED_ITERATIONS: u64 = 40;

/// Most coupling rounds a step, on average, for a crate sliding under water
/// on a rough floor, whose friction makes its response unsymmetric.
const SLIDING_ROUNDS: f64 = 2.0;

/// A run of the free crate: its twist and centre of mass after each step,
/// what each step did, and the wall time of the steps.
struct Run {
    path: Vec<(SpatialVector, Vec3)>,
    each: Vec<CouplingStats>,
    seconds: f64,
    reach: f64,
}

impl Run {
    fn total(&self) -> CouplingStats {
        self.each
            .iter()
            .fold(CouplingStats::default(), |a, s| CouplingStats {
                steps: a.steps + s.steps,
                rounds: a.rounds + s.rounds,
                restarts: a.restarts + s.restarts,
                refused: a.refused + s.refused,
                iterations: a.iterations + s.iterations,
                fallbacks: a.fallbacks + s.fallbacks,
                stops: a.stops + s.stops,
                stopped_iterations: a.stopped_iterations + s.stopped_iterations,
                stops_asked: a.stops_asked + s.stops_asked,
                asks: a.asks + s.asks,
                reads: a.reads + s.reads,
                resumes: a.resumes + s.resumes,
                most_resumes: a.most_resumes.max(s.most_resumes),
                unsettled: a.unsettled + s.unsettled,
                most_off: a.most_off.max(s.most_off),
            })
    }

    fn describe(&self) -> String {
        let t = self.total();
        let n = t.steps.max(1) as f64;
        format!(
            "{:.2} rounds, {:.1} iterations, {:.2} questions and {:.2} reads a step, {} \
             restarts, {} refused, {} stopped in {} iterations, {} fallbacks, {:.2} ms a step",
            t.rounds as f64 / n,
            t.iterations as f64 / n,
            t.asks as f64 / n,
            t.reads as f64 / n,
            t.restarts,
            t.refused,
            t.stops,
            t.stopped_iterations,
            t.fallbacks,
            self.seconds * 1e3 / n
        )
    }
}

/// `steps` free steps of the crate of `density` stating `scale` times its
/// response, under `rounds` coupling rounds, none asking about an impulse
/// that changes its velocity by more than a kernel radius per step on that
/// response.
fn free_run(engine: &Engine, density: f64, rounds: u32, scale: f64, steps: usize) -> Run {
    let solver = DfsphSettings {
        coupling_rounds: rounds,
        ..settings()
    };
    free_run_by(engine, density, solver, scale, steps, 1)
}

/// [`free_run`] under `solver`, every step in `parts` equal ones and its
/// path read after each whole step.
fn free_run_by(
    engine: &Engine,
    density: f64,
    solver: DfsphSettings,
    scale: f64,
    steps: usize,
    parts: usize,
) -> Run {
    let (mut sim, mut free) = free_pool(engine, density, scale, solver);
    free.dt = DT / parts as f64;
    let mut run = Run {
        path: Vec::new(),
        each: Vec::new(),
        seconds: 0.0,
        reach: reach(sim.body(0)),
    };
    let clock = std::time::Instant::now();
    for _ in 0..steps {
        let before = sim.coupling_stats();
        for _ in 0..parts {
            free_step(engine, &mut sim, &mut free);
        }
        run.each.push(since(sim.coupling_stats(), before));
        run.path.push((free.start, sim.body(0).com));
    }
    run.seconds = clock.elapsed().as_secs_f64();
    let limit = f64::from(config().h) / f64::from(free.dt as f32);
    let fastest = free
        .asked
        .iter()
        .map(|j| {
            scale
                * (j.linear.length() / free.mass + j.angular.length() / free.inertia() * run.reach)
        })
        .fold(0.0, f64::max);
    assert!(
        fastest <= limit,
        "asked about an impulse changing the crate's velocity by {fastest} m/s, above {limit}"
    );
    let total = run.total();
    assert_eq!(total.stops_asked, 0, "a stopped round was asked about");
    assert!(
        total.stops <= total.refused,
        "{} stopped rounds, {} refused",
        total.stops,
        total.refused
    );
    assert!(
        total.stopped_iterations <= STOPPED_ITERATIONS * total.stops,
        "{} stopped rounds took {} iterations",
        total.stops,
        total.stopped_iterations
    );
    run
}

/// Largest linear and angular speed and position differences over the steps.
#[derive(Clone, Copy, Debug, Default)]
struct Gap {
    linear: f64,
    angular: f64,
    position: f64,
}

impl Gap {
    fn between(a: &[(SpatialVector, Vec3)], b: &[(SpatialVector, Vec3)]) -> Self {
        a.iter()
            .zip(b)
            .fold(Self::default(), |g, ((ta, xa), (tb, xb))| Self {
                linear: g.linear.max((ta.linear - tb.linear).length()),
                angular: g.angular.max((ta.angular - tb.angular).length()),
                position: g.position.max((*xa - *xb).length()),
            })
    }

    fn max(self, o: Self) -> Self {
        Self {
            linear: self.linear.max(o.linear),
            angular: self.angular.max(o.angular),
            position: self.position.max(o.position),
        }
    }

    fn within(self, band: Self) -> bool {
        self.linear <= band.linear && self.angular <= band.angular && self.position <= band.position
    }

    fn plus(self, o: Self) -> Self {
        Self {
            linear: self.linear + o.linear,
            angular: self.angular + o.angular,
            position: self.position + o.position,
        }
    }

    /// Each part as a percentage of `of`'s.
    fn share(self, of: Self) -> [f64; 3] {
        [
            100.0 * self.linear / of.linear,
            100.0 * self.angular / of.angular,
            100.0 * self.position / of.position,
        ]
    }
}

/// Farthest sample of `body` from its centre of mass, at least the kernel radius.
fn reach(body: &SphRigidBody) -> f64 {
    body.world_samples()
        .map(|(p, _)| (p - body.com).length())
        .fold(0.0, f64::max)
        .max(f64::from(config().h))
}

/// Most `steps` predicted steps can stray from the every-iteration solve
/// under their stopping rule: each ends within the speed tolerance of the
/// twist its fluid was solved for, angular over `reach`, the offsets adding
/// up over the steps in the twist and twice over in the position.
fn tolerance_bound(steps: usize, reach: f64) -> Gap {
    let dt = f64::from(DT as f32);
    let tolerance = f64::from(settings().max_density_error) * f64::from(config().h) / dt;
    let n = steps as f64;
    Gap {
        linear: n * tolerance,
        angular: n * tolerance / reach,
        position: tolerance * dt * n * (n + 1.0) / 2.0,
    }
}

/// Print a predicted run's stray from the every-iteration mean against the
/// band and the bound on it, and check it lies within both summed. The
/// share of the band is advisory: a 5-run band is noisy to about 2x.
fn check_stray(label: &str, gap: Gap, band: Gap, bound: Gap) {
    let [l, a, p] = gap.share(band);
    println!(
        "  {label}: {:.2e} m/s, {:.2e} rad/s, {:.2e} m off the mean, {l:.0}%, {a:.0}% and {p:.0}% \
         of the band; bound {:.2e} m/s, {:.2e} rad/s, {:.2e} m",
        gap.linear, gap.angular, gap.position, bound.linear, bound.angular, bound.position
    );
    assert!(
        gap.within(band.plus(bound)),
        "{label}: {gap:?} outside the band {band:?} plus the bound {bound:?}"
    );
}

/// Steps after release whose speeds are only printed. The solver starts on
/// an estimate of the crate's response and halving the step moves the
/// every-iteration solve itself by 0.13 m/s there; from the next step on a
/// wrong estimate no longer shows.
const RELEASE: usize = 2;

/// Speed differences of two paths (m/s): the largest over the first
/// [`RELEASE`] steps, the largest after them, and the one after the last
/// step, the difference in momentum exchanged over the crate's mass.
#[derive(Clone, Copy, Debug, Default)]
struct Speeds {
    release: f64,
    later: f64,
    end: f64,
}

impl Speeds {
    fn between(a: &[(SpatialVector, Vec3)], b: &[(SpatialVector, Vec3)]) -> Self {
        let gap = |k: usize| (a[k].0.linear - b[k].0.linear).length();
        Self {
            release: (0..RELEASE).map(gap).fold(0.0, f64::max),
            later: (RELEASE..a.len()).map(gap).fold(0.0, f64::max),
            end: gap(a.len() - 1),
        }
    }

    /// Most a run may differ from the mean of `runs`: the most two of them
    /// differ by, plus how far half the step moves them (`halved`), plus
    /// the stopping tolerance of one step.
    fn limits(runs: &[Run], mean: &[(SpatialVector, Vec3)], halved: &[Run]) -> Self {
        let mut most = Self::default();
        for (i, a) in runs.iter().enumerate() {
            for b in &runs[i + 1..] {
                let g = Self::between(&a.path, &b.path);
                most.later = most.later.max(g.later);
                most.end = most.end.max(g.end);
            }
        }
        let moved = Self::between(&noise(halved).0, mean);
        let stop = tolerance_bound(1, 1.0).linear;
        Self {
            release: f64::INFINITY,
            later: most.later + moved.later + stop,
            end: most.end + moved.end + stop,
        }
    }
}

/// The runs' mean path and their largest pairwise difference.
fn noise(runs: &[Run]) -> (Vec<(SpatialVector, Vec3)>, Gap) {
    let n = runs.len() as f64;
    let mean = (0..runs[0].path.len())
        .map(|k| {
            let (t, x) = runs
                .iter()
                .fold((SpatialVector::ZERO, Vec3::ZERO), |(t, x), r| {
                    (t + r.path[k].0, x + r.path[k].1)
                });
            (t * (1.0 / n), x / n)
        })
        .collect();
    let mut band = Gap::default();
    for (i, a) in runs.iter().enumerate() {
        for b in &runs[i + 1..] {
            band = band.max(Gap::between(&a.path, &b.path));
        }
    }
    (mean, band)
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn light_and_neutral_free_crates_stay_in_the_every_iteration_noise_band() {
    let engine = engine();
    let steps = (0.05 / DT).round() as usize;
    for density in [200.0, 1000.0] {
        let exact: Vec<_> = (0..NOISE_RUNS)
            .map(|_| free_run(&engine, density, 0, 1.0, steps))
            .collect();
        let (mean, band) = noise(&exact);
        println!(
            "{density} kg/m^3 free crate, {NOISE_RUNS} every-iteration runs over {steps} steps: \
             band {:.2e} m/s, {:.2e} rad/s, {:.2e} m",
            band.linear, band.angular, band.position
        );
        for run in &exact {
            let gap = Gap::between(&run.path, &mean);
            println!(
                "  every iteration: {:.2e} m/s, {:.2e} rad/s, {:.2e} m off the mean; {}",
                gap.linear,
                gap.angular,
                gap.position,
                run.describe()
            );
        }
        let halved: Vec<_> = (0..HALVED_RUNS)
            .map(|_| free_run_by(&engine, density, self::exact(), 1.0, steps, 2))
            .collect();
        let limits = Speeds::limits(&exact, &mean, &halved);
        for (rounds, scale) in [(4, 1.0), (4, 2.0), (4, 0.0), (1, 1.0), (1, 0.0), (1, 2.0)] {
            let run = free_run(&engine, density, rounds, scale, steps);
            let gap = Gap::between(&run.path, &mean);
            let fell: Vec<usize> = (0..steps).filter(|&k| run.each[k].fallbacks > 0).collect();
            println!(
                "  {rounds} rounds stating {scale}x its response: {}; fell back in steps {fell:?}",
                run.describe()
            );
            let speeds = Speeds::between(&run.path, &mean);
            println!(
                "  {density} kg/m^3, {rounds} rounds at {scale}x: {:.4} m/s off in the first {RELEASE} steps, at most {:.4} after them (limit {:.4}), {:.4} at the end (limit {:.4}); {:.2e} rad/s, {:.2e} m; {} steps unsettled",
                speeds.release,
                speeds.later,
                limits.later,
                speeds.end,
                limits.end,
                gap.angular,
                gap.position,
                run.total().unsettled
            );
            // A sanity check only: a solve that ends off its judged twists
            // stays inside these limits too, 0.024 m/s after the release
            // against 0.020 without that fault.
            assert!(
                speeds.later <= limits.later && speeds.end <= limits.end,
                "{density} kg/m^3, {rounds} rounds at {scale}x: {speeds:?} beyond {limits:?}"
            );
            let bound = tolerance_bound(steps, run.reach);
            assert!(
                gap.angular <= band.angular + bound.angular
                    && gap.position <= band.position + bound.position,
                "{density} kg/m^3, {rounds} rounds at {scale}x: {gap:?} outside the band {band:?} plus the bound {bound:?}"
            );
            if scale == 1.0 || rounds > 1 && scale > 0.0 {
                assert!(
                    fell.is_empty(),
                    "{density} kg/m^3, {rounds} rounds at {scale}x fell back"
                );
            }
            let total = run.total();
            if scale == 1.0 {
                assert_eq!(
                    total.stops, 0,
                    "{density} kg/m^3 stating its own response was stopped"
                );
            }
            // The check that decides.
            assert_eq!(
                total.unsettled, 0,
                "{density} kg/m^3, {rounds} rounds at {scale}x ended off the twists judged"
            );
            if density < 1000.0 && scale == 2.0 && rounds > 1 {
                assert!(
                    total.resumes > 0,
                    "{density} kg/m^3 at {scale}x never went on from a stopped solve"
                );
            }
            if rounds > 1 {
                assert!(
                    fell.iter().all(|&k| 2 * k < steps),
                    "{density} kg/m^3, {rounds} rounds at {scale}x still fell back after \
                     learning, in steps {fell:?}"
                );
            } else if scale < 2.0 {
                // At twice the response a lone round falls back in about half
                // the steps, with the resume or without; that costs questions,
                // not accuracy.
                assert!(
                    fell.len() <= LONE_ROUND_FALLBACKS,
                    "{density} kg/m^3, a lone round at {scale}x fell back in steps {fell:?}"
                );
            }
            if density < 1000.0 && scale != 1.0 {
                if rounds == 1 {
                    assert_eq!(
                        run.each[0].fallbacks, 1,
                        "the first step stating {scale}x its response did not fall back"
                    );
                } else if scale == 0.0 {
                    assert!(
                        run.each[0].rounds > 1,
                        "the first step stating no response needed no second round"
                    );
                }
            }
        }
    }
}

/// `steps` coupled steps of the crates in RigidWorld under `solver`: each
/// crate's twist and position after every step, and its deepest wall and
/// crate penetration.
fn world_run(
    engine: &Engine,
    crates: &[(Transform, f64)],
    solver: DfsphSettings,
    steps: usize,
) -> (Run, Track) {
    let mut rig = rig_of(engine, crates, true, FRICTION, solver);
    let mut run_ = Run {
        path: Vec::new(),
        each: Vec::new(),
        seconds: 0.0,
        reach: (0..crates.len())
            .map(|k| reach(rig.sim.body(k)))
            .fold(f64::INFINITY, f64::min),
    };
    let mut track = Track {
        wall: 0.0,
        overlap: f64::NEG_INFINITY,
    };
    let clock = std::time::Instant::now();
    for _ in 0..steps {
        let before = rig.sim.coupling_stats();
        let part = run(engine, &mut rig, DT);
        track.wall = track.wall.max(part.wall);
        track.overlap = track.overlap.max(part.overlap);
        run_.each.push(since(rig.sim.coupling_stats(), before));
        for &c in &rig.crates {
            let v = rig.world.scene.body_velocity(c).unwrap();
            run_.path.push((v, pose(&rig, c).position));
        }
    }
    run_.seconds = clock.elapsed().as_secs_f64();
    (run_, track)
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn light_and_neutral_crates_in_the_world_stay_in_the_every_iteration_noise_band() {
    let engine = engine();
    let crates = [
        (
            Transform::from_translation(Vec3::new(0.12, 0.08, 0.2)),
            200.0,
        ),
        (
            Transform::from_translation(Vec3::new(0.28, 0.08, 0.2)),
            1000.0,
        ),
    ];
    let steps = (0.25 / DT).round() as usize;
    let exact: Vec<_> = (0..NOISE_RUNS)
        .map(|_| world_run(&engine, &crates, exact(), steps).0)
        .collect();
    let (mean, band) = noise(&exact);
    println!(
        "light and neutral crates in the world, {NOISE_RUNS} every-iteration runs over {steps} steps: band \
         {:.2e} m/s, {:.2e} rad/s, {:.2e} m",
        band.linear, band.angular, band.position
    );
    for run in &exact {
        let gap = Gap::between(&run.path, &mean);
        println!(
            "  every iteration: {:.2e} m/s, {:.2e} rad/s, {:.2e} m off the mean; {}",
            gap.linear,
            gap.angular,
            gap.position,
            run.describe()
        );
    }
    let (run, track) = world_run(&engine, &crates, settings(), steps);
    let gap = Gap::between(&run.path, &mean);
    println!(
        "  {} rounds: {}; deepest corner {:.3} mm, overlap {:+.3} mm",
        settings().coupling_rounds,
        run.describe(),
        track.wall * 1e3,
        track.overlap * 1e3
    );
    assert!(track.wall < SLOP && track.overlap < SLOP);
    assert_eq!(
        run.total().fallbacks,
        0,
        "free crates in the world fell back"
    );
    assert_eq!(
        run.total().stops,
        0,
        "a round of crates in the world was stopped"
    );
    check_stray(
        "crates in the world",
        gap,
        band,
        tolerance_bound(steps, run.reach),
    );
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn a_crate_entering_the_water_a_kernel_radius_per_step_is_never_refused() {
    let engine = engine();
    let dt = f64::from(DT as f32);
    let speed = f64::from(config().h) / dt;
    let centre = Vec3::new(0.2, f64::from(DEPTH) + HALF.y + 0.5 * speed * dt, 0.2);
    let mut sim = pool_with_crate(&engine, centre, PressureSolver::Dfsph(settings()));
    for _ in 0..(0.2 / DT).round() as usize {
        sim.step_coupled(&engine, DT as f32, &mut |_| Ok(vec![SpatialVector::ZERO]))
            .unwrap();
    }
    let mut free = Free::of_density(DENSITY);
    free.state(sim.body_mut(0), 1.0);
    free.start = SpatialVector::new(Vec3::new(0.0, -speed, 0.0), Vec3::ZERO);
    sim.body_mut(0).linear_velocity = free.start.linear;
    let before = sim.coupling_stats();
    let deep = f64::from(DEPTH) - 2.0 * HALF.y;
    let mut slowest = speed;
    while sim.body(0).com.y > deep && sim.coupling_stats().steps - before.steps < 30 {
        free_step(&engine, &mut sim, &mut free);
        slowest = slowest.min(-free.start.linear.y);
    }
    let stats = since(sim.coupling_stats(), before);
    println!(
        "crate entering at {speed:.2} m/s: under in {} steps, slowed to {slowest:.2} m/s; {} \
         rounds, {} restarts, {} refused, {} fallbacks, {} questions",
        stats.steps, stats.rounds, stats.restarts, stats.refused, stats.fallbacks, stats.asks
    );
    assert!(sim.body(0).com.y <= deep, "the crate did not go under");
    assert!(slowest < speed, "the water did not slow the crate");
    assert_eq!(
        stats.refused, 0,
        "rounds of the entering crate were refused"
    );
    assert_eq!(stats.fallbacks, 0, "the entering crate fell back");
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn a_crate_sliding_on_a_rough_floor_under_water_takes_few_rounds() {
    let engine = engine();
    let (speed, mu) = (1.0, 0.4);
    let start = Transform::from_translation(Vec3::new(0.1, HALF.y, 0.2));
    let mut rig = rig_of(&engine, &[(start, DENSITY)], true, mu, settings());
    let body = rig.crates[0];
    rig.world
        .scene
        .set_body_velocity(
            body,
            SpatialVector::new(Vec3::new(speed, 0.0, 0.0), Vec3::ZERO),
        )
        .unwrap();
    let steps = (0.25 / DT).round() as usize;
    let mut slid = Run {
        path: Vec::new(),
        each: Vec::new(),
        seconds: 0.0,
        reach: reach(rig.sim.body(0)),
    };
    let mut wall: f64 = 0.0;
    let clock = std::time::Instant::now();
    for _ in 0..steps {
        let before = rig.sim.coupling_stats();
        wall = wall.max(run(&engine, &mut rig, DT).wall);
        slid.each.push(since(rig.sim.coupling_stats(), before));
    }
    slid.seconds = clock.elapsed().as_secs_f64();
    let travel = pose(&rig, body).position.x - start.position.x;
    let fell: Vec<usize> = (0..steps).filter(|&k| slid.each[k].fallbacks > 0).collect();
    let rounds = slid.total().rounds as f64 / steps as f64;
    println!(
        "crate sliding under water on a rough floor: slid {:.1} mm, end speed {:.2e} m/s, \
         deepest corner {:.3} mm; {}; fell back in steps {fell:?}",
        travel * 1e3,
        speed_of(&rig, body),
        wall * 1e3,
        slid.describe()
    );
    assert!(travel > 0.02, "the crate slid only {travel} m");
    assert!(wall < SLOP, "the crate sank {:.3} mm", wall * 1e3);
    assert!(
        rounds <= SLIDING_ROUNDS,
        "{rounds:.2} rounds a step, above {SLIDING_ROUNDS}"
    );
    assert!(
        fell.iter().all(|&k| 2 * k < steps),
        "the sliding crate still fell back after learning, in steps {fell:?}"
    );
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn the_density_solve_refuses_twists_it_cannot_use() {
    let engine = engine();
    let centre = Vec3::new(0.2, 0.1, 0.2);
    let mut sim = pool_with_crate(&engine, centre, PressureSolver::Dfsph(settings()));
    let message =
        |r: molla_core::Result<Vec<_>>| r.err().map(|e| e.to_string()).unwrap_or_default();
    let none = message(sim.step_coupled(&engine, DT as f32, &mut |_| Ok(Vec::new())));
    assert!(none.contains("0 twists for 1 bodies"), "{none}");
    let nan = SpatialVector::new(Vec3::splat(f64::NAN), Vec3::ZERO);
    let bad = message(sim.step_coupled(&engine, DT as f32, &mut |_| Ok(vec![nan])));
    assert!(bad.contains("non-finite"), "{bad}");
    let mut tait = pool_with_crate(&engine, centre, PressureSolver::Wcsph);
    let wcsph =
        message(tait.step_coupled(&engine, DT as f32, &mut |_| Ok(vec![SpatialVector::ZERO])));
    assert!(wcsph.contains("DFSPH"), "{wcsph}");
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn crate_dropped_in_an_empty_tank_rests_on_the_floor() {
    let engine = engine();
    let start = Transform::from_translation(Vec3::new(0.2, HALF.y + 0.01, 0.2));
    let mut rig = rig(&engine, &[start], false);
    let track = run(&engine, &mut rig, 0.4);
    let (pose, speed) = (pose(&rig, rig.crates[0]), speed_of(&rig, rig.crates[0]));
    println!(
        "dry floor: deepest corner {:.3} mm over every substep, rests {:+.3} mm above the \
         floor, speed {speed:.2e} m/s",
        track.wall * 1e3,
        bottom(pose) * 1e3,
    );
    assert!(
        track.wall < SLOP,
        "the crate sank {:.3} mm",
        track.wall * 1e3
    );
    assert!(
        bottom(pose).abs() < SLOP,
        "rests {:+.3} mm off",
        bottom(pose) * 1e3
    );
    assert!(speed < 0.01, "the crate never comes to rest ({speed} m/s)");
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn crate_dropped_on_a_crate_in_an_empty_tank_rests_on_it() {
    let engine = engine();
    let low = Vec3::new(0.2, HALF.y, 0.2);
    let high = low + Vec3::new(0.0, 2.0 * HALF.y + 0.01, 0.0);
    let poses = [low, high].map(Transform::from_translation);
    let mut rig = rig(&engine, &poses, false);
    let track = run(&engine, &mut rig, 0.5);
    let (a, b) = (pose(&rig, rig.crates[0]), pose(&rig, rig.crates[1]));
    let gap = bottom(b) - top(a);
    println!(
        "dry stack: deepest overlap {:+.3} mm and deepest corner {:.3} mm over every \
         substep, gap {:+.3} mm, speed {:.2e} m/s",
        track.overlap * 1e3,
        track.wall * 1e3,
        gap * 1e3,
        speed_of(&rig, rig.crates[1])
    );
    assert!(
        track.overlap < SLOP,
        "the crates overlap {:.3} mm",
        track.overlap * 1e3
    );
    assert!(
        track.wall < SLOP,
        "the lower crate sank {:.3} mm",
        track.wall * 1e3
    );
    assert!(
        gap.abs() < SLOP,
        "the top crate rests {:+.3} mm off",
        gap * 1e3
    );
    assert!(speed_of(&rig, rig.crates[1]) < 0.01);
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn sinking_crate_lands_on_the_floor_and_rests_on_it() {
    let engine = engine();
    let start = Transform::from_translation(Vec3::new(0.2, HALF.y + 0.05, 0.2));
    let mut rig = rig(&engine, &[start], true);
    let track = run(&engine, &mut rig, 1.0);
    let (pose, speed) = (pose(&rig, rig.crates[0]), speed_of(&rig, rig.crates[0]));
    println!(
        "wet floor: deepest corner {:.3} mm over every substep, rests {:+.3} mm above the \
         floor, speed {speed:.2e} m/s",
        track.wall * 1e3,
        bottom(pose) * 1e3,
    );
    assert!(
        track.wall < SLOP,
        "the crate sank {:.3} mm",
        track.wall * 1e3
    );
    assert!(
        (0.0..S as f64).contains(&bottom(pose)),
        "the crate rests {:+.3} mm off the floor, not on one layer of water",
        bottom(pose) * 1e3
    );
    assert!(speed < 0.01, "the crate never comes to rest ({speed} m/s)");
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn crate_thrown_at_a_wall_stops_at_it_without_gaining_speed() {
    let engine = engine();
    let throw = 2.0;
    let start = Transform::from_translation(Vec3::new(0.3, HALF.y, 0.2));
    let mut rig = rig(&engine, &[start], false);
    let body = rig.crates[0];
    rig.world
        .scene
        .set_body_velocity(
            body,
            SpatialVector::new(Vec3::new(throw, 0.0, 0.0), Vec3::ZERO),
        )
        .unwrap();
    let mut fastest: f64 = 0.0;
    let mut track = Track {
        wall: 0.0,
        overlap: 0.0,
    };
    for _ in 0..(0.3 / DT).round() as usize {
        let part = run(&engine, &mut rig, DT);
        track.wall = track.wall.max(part.wall);
        fastest = fastest.max(speed_of(&rig, body));
    }
    let v = rig.world.scene.body_velocity(body).unwrap().linear;
    let reach = pose(&rig, body).position.x + HALF.x - f64::from(TANK[0]);
    println!(
        "throw: deepest corner {:.3} mm over every substep, ends {:+.3} mm from the wall at \
         {:+.3} m/s, fastest {fastest:.3} m/s of {throw} m/s",
        track.wall * 1e3,
        reach * 1e3,
        v.x
    );
    assert!(
        track.wall < SLOP,
        "the crate entered the wall {:.3} mm",
        track.wall * 1e3
    );
    assert!(
        fastest <= throw * (1.0 + 1e-3),
        "the crate sped up to {fastest} m/s"
    );
    assert!(
        v.x <= 1e-12 * throw && v.x.abs() < 0.25 * throw,
        "the crate rebounds at {} m/s",
        v.x
    );
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn crate_sliding_on_a_rough_floor_stops_after_its_coulomb_distance() {
    let engine = engine();
    let (speed, mu) = (1.0, 0.4);
    let start = Transform::from_translation(Vec3::new(0.1, HALF.y, 0.2));
    let mut rig = rig_rough(&engine, &[start], false, mu);
    let body = rig.crates[0];
    rig.world
        .scene
        .set_body_velocity(
            body,
            SpatialVector::new(Vec3::new(speed, 0.0, 0.0), Vec3::ZERO),
        )
        .unwrap();
    let track = run(&engine, &mut rig, 0.4);
    let travel = pose(&rig, body).position.x - start.position.x;
    let coulomb = speed * speed / (2.0 * mu * 9.81);
    println!(
        "rough floor: slid {:.2} mm vs Coulomb {:.2} mm, end speed {:.2e} m/s, deepest corner \
         {:.3} mm",
        travel * 1e3,
        coulomb * 1e3,
        speed_of(&rig, body),
        track.wall * 1e3
    );
    assert!(
        (travel / coulomb - 1.0).abs() < 0.05,
        "slid {travel} m of {coulomb} m"
    );
    assert!(speed_of(&rig, body) < 1e-3, "still sliding");
    assert!(
        track.wall < SLOP,
        "the crate sank {:.3} mm",
        track.wall * 1e3
    );
}

#[test]
#[ignore = "needs a wgpu adapter; run with `make test-sph-coupled-gpu`"]
fn tilted_stack_falls_without_overlap_at_any_substep() {
    let engine = engine();
    let low = Transform::from_translation(Vec3::new(0.2, HALF.y, 0.2));
    let high = Transform::new(
        Vec3::new(0.22, 3.0 * HALF.y + 0.02, 0.2),
        Quat::from_rotation_z(0.3),
    );
    let mut rig = rig(&engine, &[low, high], false);
    let track = run(&engine, &mut rig, 0.6);
    println!(
        "tilted stack: deepest overlap {:+.3} mm and deepest corner {:.3} mm over every substep",
        track.overlap * 1e3,
        track.wall * 1e3
    );
    assert!(
        track.overlap < SLOP,
        "the crates overlap {:.3} mm",
        track.overlap * 1e3
    );
    assert!(track.wall < SLOP, "a crate sank {:.3} mm", track.wall * 1e3);
}
