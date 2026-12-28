use crate::harness::prelude::*;
use crate::harness::water::{self, Look, Particles};
use molla_compute::Engine;
use molla_solvers::coupling::SphRigid;
use molla_solvers::sph::{DfsphSettings, PressureSolver};
use molla_solvers::{SphConfig, SphSimulation, box_tank_walls};

pub const SPEC: Spec = Spec {
    name: "dam_break_boxes",
    about: "A column of water collapses, runs down a tank and carries four light crates with it.",
    look_for: "the bore runs down the tank at the Stoker wet-bed speed, lifts and carries the crates, slams into the far wall and runs up it, then sloshes back while the crates bob upright; at the end the water still fills the volume it started with.",
    view: View::Orbit {
        start: camera([0.8, 0.33, 0.3], 2.8, 0.42, 0.42),
        rate: 0.02,
    },
    seconds: 6.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const S: f32 = 0.0175;
const TANK: [f32; 3] = [1.6, 1.0, 0.6];
const COLUMN: [f32; 2] = [0.45, 0.5];
const POOL: f32 = 0.1;
const SOUND: f32 = 35.0;
const CRATE_HALF: Vec3 = Vec3::new(0.07, 0.05, 0.07);
const CRATE_DENSITY: f64 = 200.0;
/// DFSPH substeps per 1/30 s frame, each one coupled RigidWorld step.
const SUBSTEPS: u32 = 32;
/// Most substeps that run out of coupling rounds and ask RigidWorld every density iteration (%).
const FALLBACKS: f64 = 1.0;
/// Most coupling rounds restarted on half the response, as refused and stopped ones are (%).
const RESTARTS: f64 = 1.0;
/// Most coupling rounds a substep takes on average.
const ROUNDS: f64 = 2.0;
/// Crate penetration into a wall or another crate allowed at any substep.
const SLOP: f64 = 0.1 * S as f64;
/// Most speed the water may give a crate in one substep of `dt` (m/s), the
/// larger of a steady push and a slap. Steady: the pressure of the column's
/// whole head on the crate's largest shadow. Slap: a crate and its added
/// mass, the water it displaces under, meeting at the speed of a fall down
/// the column and moving on together.
fn push_limit(dt: f64) -> f64 {
    let h = 2.0 * CRATE_HALF;
    let faces = Vec3::new(h.y * h.z, h.x * h.z, h.x * h.y);
    let mass = CRATE_DENSITY * h.x * h.y * h.z;
    let head = 9.81 * f64::from(COLUMN[1]);
    let steady = 1000.0 * head * faces.length() * dt / mass;
    let added = 1000.0 * h.x * h.y * h.z;
    let slap = (2.0 * head).sqrt() * added / (mass + added);
    steady.max(slap)
}

/// The volume under the surface is averaged from this time on (s).
const CALMING: f64 = 5.0;
const LOOK: Look = Look {
    spacing: S as f64,
    min: Vec3::ZERO,
    max: Vec3::new(TANK[0] as f64, TANK[1] as f64, TANK[2] as f64),
    foam: [1.4, 2.8],
};

struct DamBreak {
    engine: Engine,
    world: RigidWorld,
    sim: SphSimulation,
    coupled: SphRigid,
    crates: Vec<BodyHandle>,
    dt: f32,
    substeps: u32,
    time: f64,
    water: Particles,
    mass: f64,
    leaked: usize,
    front: Vec<(f64, f64)>,
    bore_speed: f64,
    bore_depth: f64,
    /// Most iterations any density solve took.
    iterations: u32,
    /// Surface over the height its water fills, once a frame while it calms down (m).
    swell: Vec<f64>,
    /// Deepest crate corner in a tank wall, and deepest crate-crate overlap, at any substep.
    wall_depth: f64,
    overlap: f64,
    /// Most speed the water gave a crate in one substep (m/s).
    push: f64,
}

fn solver() -> DfsphSettings {
    DfsphSettings {
        max_density_error: 1e-4,
        max_iterations: 100,
        max_divergence_iterations: 20,
        ..DfsphSettings::default()
    }
}

fn config() -> SphConfig {
    SphConfig {
        max_particles: 260_000,
        domain_min: [-2.0 * S; 3],
        domain_max: [TANK[0] + 2.0 * S, TANK[1] + 2.0 * S, TANK[2] + 2.0 * S],
        ..SphConfig::water().with_spacing(S).with_sound_speed(SOUND)
    }
}

/// Lattice water: the column against the left wall and the pool, minus the crates.
fn water(crates: &[Transform]) -> Vec<[f32; 3]> {
    let clear = CRATE_HALF + Vec3::splat(0.25 * S as f64);
    water::lattice([0.0; 3], TANK, S, |p| {
        let top = if p.x < COLUMN[0] as f64 {
            COLUMN[1]
        } else {
            POOL
        };
        p.y <= top as f64
            && !crates.iter().any(|pose| {
                let local = pose.inverse_transform_point(p);
                (0..3).all(|k| local[k].abs() <= clear[k])
            })
    })
}

/// Speed and depth of the bore of Stoker's wet-bed dam break from depth `upstream` onto `downstream`.
pub fn stoker_bore(upstream: f64, downstream: f64, g: f64) -> (f64, f64) {
    let bore = |h: f64| (g * h * (h + downstream) / (2.0 * downstream)).sqrt();
    let mismatch = |h: f64| {
        let rarefaction = 2.0 * ((g * upstream).sqrt() - (g * h).sqrt());
        rarefaction - bore(h) * (1.0 - downstream / h)
    };
    let (mut lo, mut hi) = (downstream, upstream);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mismatch(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let depth = 0.5 * (lo + hi);
    (bore(depth), depth)
}

fn build() -> Result<Box<dyn Scene>> {
    let engine = crate::harness::gpu::cached(Engine::new_gpu()?)?;
    let mut world = RigidWorld::new()?;
    water::tank_colliders(&mut world, TANK, 0.5)?;
    let draft = CRATE_DENSITY / 1000.0 * 2.0 * CRATE_HALF.y;
    let float_y = POOL as f64 - draft + CRATE_HALF.y;
    let poses = [
        Transform::new(Vec3::new(1.06, float_y, 0.18), Quat::from_rotation_y(0.2)),
        Transform::new(Vec3::new(1.16, float_y, 0.42), Quat::from_rotation_y(-0.35)),
        Transform::new(Vec3::new(1.32, float_y, 0.2), Quat::from_rotation_y(0.6)),
        Transform::new(Vec3::new(1.45, float_y, 0.44), Quat::from_rotation_y(0.1)),
    ];
    let crates = poses
        .iter()
        .map(|pose| water::block(&mut world, *pose, CRATE_HALF, CRATE_DENSITY))
        .collect::<Result<Vec<_>>>()?;
    let (coupled, bodies) = SphRigid::sample(&world, crates.clone(), S as f64)?;
    let cfg = config();
    let mut sim = SphSimulation::new(&engine, cfg)?;
    sim.set_pressure_solver(PressureSolver::Dfsph(solver()))?;
    let fluid = water(&poses);
    let mut walls = box_tank_walls([0.0; 3], TANK, S);
    walls.extend(water::tank_lid(TANK, S));
    let queue = engine.queue().ok_or("no GPU queue")?.clone();
    sim.set_fsi_scene(&queue, &fluid, &walls, bodies)?;
    let (bore_speed, bore_depth) = stoker_bore(COLUMN[1] as f64, POOL as f64, 9.81);
    let substeps = SUBSTEPS;
    let dt = (1.0 / (30.0 * substeps as f64)) as f32;
    Ok(Box::new(DamBreak {
        engine,
        world,
        sim,
        coupled,
        crates,
        dt,
        substeps,
        time: 0.0,
        mass: cfg.particle_mass as f64,
        water: Particles::at_rest(fluid),
        leaked: 0,
        front: Vec::new(),
        bore_speed,
        bore_depth,
        iterations: 0,
        swell: Vec::new(),
        wall_depth: 0.0,
        overlap: f64::NEG_INFINITY,
        push: 0.0,
    }))
}

fn corners(pose: Transform) -> impl Iterator<Item = Vec3> {
    let h = CRATE_HALF;
    (0..8).map(move |k| {
        let sign = |bit: usize| if k & bit == 0 { -1.0 } else { 1.0 };
        pose.transform_point(Vec3::new(sign(1) * h.x, sign(2) * h.y, sign(4) * h.z))
    })
}

/// Deepest corner of a crate at `pose` below the floor or behind a side wall.
fn wall_depth(pose: Transform) -> f64 {
    let [x, _, z] = TANK.map(f64::from);
    corners(pose)
        .map(|c| (-c.y).max(-c.x).max(c.x - x).max(-c.z).max(c.z - z))
        .fold(0.0, f64::max)
}

/// Overlap of two crates along their least-overlapping separating axis;
/// negative when they are apart.
fn overlap(a: Transform, b: Transform) -> f64 {
    let axes = |p: Transform| [Vec3::X, Vec3::Y, Vec3::Z].map(|v| p.rotation * v);
    let (ua, ub) = (axes(a), axes(b));
    let mut normals: Vec<Vec3> = ua.iter().chain(&ub).copied().collect();
    for p in ua {
        for q in ub {
            let c = p.cross(q);
            if c.length() > 1e-6 {
                normals.push(c.normalize());
            }
        }
    }
    let half = CRATE_HALF.to_array();
    let reach = |u: &[Vec3; 3], n: Vec3| (0..3).map(|k| half[k] * u[k].dot(n).abs()).sum::<f64>();
    let d = b.position - a.position;
    normals
        .into_iter()
        .map(|n| reach(&ua, n) + reach(&ub, n) - d.dot(n).abs())
        .fold(f64::INFINITY, f64::min)
}

impl DamBreak {
    fn front_x(&self) -> f64 {
        let mut xs: Vec<f64> = self
            .water
            .positions
            .iter()
            .filter(|p| p[1] as f64 > 0.5 * (POOL as f64 + self.bore_depth))
            .map(|p| p[0] as f64)
            .collect();
        if xs.is_empty() {
            return 0.0;
        }
        let k = xs.len() - 1 - xs.len() / 2000;
        *xs.select_nth_unstable_by(k, f64::total_cmp).1
    }

    /// Speed of the raised bore front between x = 0.55 m and x = 0.95 m, upstream of the crates.
    fn measured_bore_speed(&self) -> Option<f64> {
        let crossing = |x: f64| {
            self.front
                .windows(2)
                .find(|w| w[0].1 < x && w[1].1 >= x)
                .map(|w| w[0].0 + (w[1].0 - w[0].0) * (x - w[0].1) / (w[1].1 - w[0].1))
        };
        let (a, b) = (crossing(0.55)?, crossing(0.95)?);
        (b > a).then(|| 0.4 / (b - a))
    }

    fn energy(&self) -> Result<Energy> {
        let mut total = 0.0;
        let mut scale = 0.0;
        for (p, v) in self.water.positions.iter().zip(&self.water.velocities) {
            let speed2 = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64;
            total += self.mass * (0.5 * speed2 + 9.81 * p[1] as f64);
            scale += self.mass * 9.81 * p[1] as f64;
        }
        for &body in &self.crates {
            let state = molla_solvers::coupling::body_state(&self.world, body)?;
            total +=
                state.mass * (0.5 * state.linear_velocity.length_squared() + 9.81 * state.com().y);
        }
        Ok(Energy { total, scale })
    }
}

impl Scene for DamBreak {
    fn step(&mut self, dt: f64) -> Result<()> {
        let frame = self.dt as f64 * self.substeps as f64;
        for _ in 0..(dt / frame).round().max(1.0) as usize {
            for _ in 0..self.substeps {
                let wrenches =
                    self.coupled
                        .step(&mut self.world, &mut self.sim, &self.engine, self.dt, 1)?;
                for (w, &body) in wrenches.iter().zip(&self.crates) {
                    let mass = molla_solvers::coupling::body_state(&self.world, body)?.mass;
                    let push = w.force.length() * f64::from(self.dt) / mass;
                    self.push = self.push.max(push);
                }
                let mut poses = Vec::with_capacity(self.crates.len());
                for &body in &self.crates {
                    poses.push(self.world.scene.body_pose(body)?);
                }
                for (k, &a) in poses.iter().enumerate() {
                    self.wall_depth = self.wall_depth.max(wall_depth(a));
                    for &b in &poses[k + 1..] {
                        self.overlap = self.overlap.max(overlap(a, b));
                    }
                }
            }
            self.time += frame;
        }
        self.water.read(&mut self.sim, &self.engine)?;
        let stats = self.sim.read_dfsph_stats(&self.engine)?;
        self.iterations = self.iterations.max(stats.max_density_iterations);
        self.leaked = self.leaked.max(self.water.outside([0.0; 3], TANK, S));
        if self.time >= CALMING {
            let [x, _, z] = TANK.map(f64::from);
            let swell = self
                .water
                .swell([0.0, x], [0.0, z], 0.0, f64::from(S), self.mass);
            self.swell.push(swell);
        }
        let front = self.front_x();
        self.front.push((self.time, front));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        water::draw_tank(canvas, TANK);
        rigid::draw_colliders(&self.world, canvas, |body| {
            self.crates
                .iter()
                .position(|&b| b == body)
                .map(|k| palette::cycle(2 * k + 1))
        });
        water::draw_water(canvas, &LOOK, &self.water.positions, &self.water.velocities);
        canvas.text(format!(
            "front speed in theory  {:6.2} m/s",
            self.bore_speed
        ));
        let speed = reading(self.measured_bore_speed(), 6, 2);
        canvas.text(format!("front speed measured   {speed} m/s"));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.water.finite(),
            energy: Some(self.energy()?),
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let measured = self.measured_bore_speed().unwrap_or(0.0);
        let coupling = self.sim.coupling_stats();
        let swell = self.swell.iter().sum::<f64>() / self.swell.len() as f64;
        let afloat = self
            .crates
            .iter()
            .filter_map(|&b| molla_solvers::coupling::body_state(&self.world, b).ok())
            .filter(|s| s.com().y > CRATE_HALF.y + 0.02)
            .count();
        vec![
            Check::within(
                "bore speed error vs Stoker",
                (measured / self.bore_speed - 1.0) * 100.0,
                15.0,
                "%",
            ),
            Check::at_most("particles outside the tank", self.leaked as f64, 0.0, ""),
            Check::at_most(
                "deepest crate corner in a wall",
                self.wall_depth * 1e3,
                SLOP * 1e3,
                "mm",
            ),
            Check::at_most(
                "deepest crate-crate overlap",
                self.overlap.max(0.0) * 1e3,
                SLOP * 1e3,
                "mm",
            ),
            Check::at_most(
                "most speed the water gives a crate in a substep",
                self.push,
                push_limit(f64::from(self.dt)),
                "m/s",
            ),
            Check::within(
                "water level off its volume at the end",
                1e3 * swell,
                0.5e3 * f64::from(S),
                "mm",
            ),
            Check::at_most(
                "most density iterations",
                self.iterations as f64,
                solver().max_iterations as f64 - 1.0,
                "",
            ),
            Check::at_most(
                "substeps out of coupling rounds",
                coupling.fallbacks as f64 * 100.0 / coupling.steps.max(1) as f64,
                FALLBACKS,
                "%",
            ),
            Check::at_most(
                "coupling rounds per substep",
                coupling.rounds as f64 / coupling.steps.max(1) as f64,
                ROUNDS,
                "",
            ),
            Check::at_most(
                "restarted coupling rounds",
                coupling.restarts as f64 * 100.0 / coupling.rounds.max(1) as f64,
                RESTARTS,
                "%",
            ),
            Check::at_most(
                "substeps ending off their judged density",
                coupling.unsettled as f64,
                0.0,
                "",
            ),
            Check::at_most(
                "stopped rounds asked about",
                coupling.stops_asked as f64,
                0.0,
                "",
            ),
            Check::at_least(
                "crates afloat at the end",
                afloat as f64,
                self.crates.len() as f64,
                "",
            ),
        ]
    }
}
