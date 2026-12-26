use crate::harness::prelude::*;
use crate::render::draw::{Surface, Triangle};
use molla_compute::Engine;
use molla_geometry::{SdfGrid, marching_cubes};
use molla_sim::MassProperties;
use molla_sim::runtime::{BodyDesc, ColliderDesc};
use molla_solvers::coupling::SphRigid;
use molla_solvers::sph::{DfsphSettings, PressureSolver};
use molla_solvers::{SphConfig, SphSimulation, box_tank_walls};

pub const SPEC: Spec = Spec {
    name: "dam_break_boxes",
    about: "A 0.5 m water column collapses onto a shallow pool holding four light crates (200 kg/m^3), in GPU DFSPH with Akinci boundaries; the density solve runs on the GPU with the crates moving on RigidWorld's answer for the water's impulse, and RigidWorld solves the crates' step, their contacts with the tank and each other included, once it converges, re-anchoring the solve whenever its answer departs from the prediction.",
    look_for: "the bore runs down the tank at the Stoker wet-bed speed, lifts and carries the crates, slams into the far wall and runs up it, then sloshes back while the crates bob upright; the water stays within a fraction of a percent of its rest density.",
    view: View::Orbit {
        start: camera([0.8, 0.22, 0.3], 2.55, 0.42, 0.42),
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
/// Crate penetration into a wall or another crate allowed at any substep.
const SLOP: f64 = 0.1 * S as f64;
const WATER: Color32 = Color32::from_rgb(38, 112, 150);
const FOAM: Color32 = Color32::from_rgb(226, 238, 242);
const WATER_MATERIAL: f32 = 17.0;

struct DamBreak {
    engine: Engine,
    world: RigidWorld,
    sim: SphSimulation,
    coupled: SphRigid,
    crates: Vec<BodyHandle>,
    dt: f32,
    substeps: u32,
    time: f64,
    positions: Vec<[f32; 3]>,
    velocities: Vec<[f32; 3]>,
    mass: f64,
    leaked: usize,
    front: Vec<(f64, f64)>,
    bore_speed: f64,
    bore_depth: f64,
    /// Largest mean compression after the last density solve of a frame, and the most
    /// iterations any density solve took.
    compression: f64,
    iterations: u32,
    /// Deepest crate corner in a tank wall, and deepest crate-crate overlap, at any substep.
    wall_depth: f64,
    overlap: f64,
}

fn solver() -> DfsphSettings {
    DfsphSettings {
        max_density_error: 5e-4,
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
    let n = |k: usize| (TANK[k] / S + 1e-3).floor() as i32;
    let mut v = Vec::new();
    for ix in 0..n(0) {
        for iy in 0..n(1) {
            for iz in 0..n(2) {
                let p = [
                    (ix as f32 + 0.5) * S,
                    (iy as f32 + 0.5) * S,
                    (iz as f32 + 0.5) * S,
                ];
                let top = if p[0] < COLUMN[0] { COLUMN[1] } else { POOL };
                if p[1] > top {
                    continue;
                }
                let point = Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
                let clear = CRATE_HALF + Vec3::splat(0.25 * S as f64);
                let inside = crates.iter().any(|pose| {
                    let local = pose.inverse_transform_point(point);
                    (0..3).all(|k| local[k].abs() <= clear[k])
                });
                if !inside {
                    v.push(p);
                }
            }
        }
    }
    v
}

/// Fixed slabs on the tank floor and side walls for the rigid crates.
fn tank_colliders(world: &mut RigidWorld) -> Result<()> {
    rigid::ground(world, 0.5)?;
    let [x, y, z] = TANK.map(f64::from);
    let slabs = [
        (
            Vec3::new(-0.05, y * 0.5, z * 0.5),
            Vec3::new(0.05, y * 0.5, z * 0.5 + 0.1),
        ),
        (
            Vec3::new(x + 0.05, y * 0.5, z * 0.5),
            Vec3::new(0.05, y * 0.5, z * 0.5 + 0.1),
        ),
        (
            Vec3::new(x * 0.5, y * 0.5, -0.05),
            Vec3::new(x * 0.5 + 0.1, y * 0.5, 0.05),
        ),
        (
            Vec3::new(x * 0.5, y * 0.5, z + 0.05),
            Vec3::new(x * 0.5 + 0.1, y * 0.5, 0.05),
        ),
    ];
    for (centre, half) in slabs {
        let body = rigid::fixed(world, Transform::from_translation(centre))?;
        rigid::collider(
            world,
            body,
            ColliderGeometry::Cuboid { half_extents: half },
            0.0,
            0.0,
        )?;
    }
    Ok(())
}

fn crate_body(world: &mut RigidWorld, pose: Transform) -> Result<BodyHandle> {
    let mass = CRATE_DENSITY * 8.0 * CRATE_HALF.x * CRATE_HALF.y * CRATE_HALF.z;
    let body = world.scene.insert_body(BodyDesc {
        params: molla_sim::BodyParams::new().with_pose(pose),
        additional_mass: Some(MassProperties {
            mass,
            local_com: Vec3::ZERO,
            inertia: Mat3::from_diagonal(rigid::box_inertia(mass, CRATE_HALF)),
        }),
        ..Default::default()
    })?;
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: CRATE_HALF,
    });
    desc.parent = Some(body);
    world.scene.insert_collider(desc)?;
    Ok(body)
}

/// Lid samples closing the tank top at the wall inset.
fn tank_lid() -> Vec<[f32; 3]> {
    let inset = molla_solvers::sph_scene::BOUNDARY_INSET as f32 * S;
    let n = |k: usize| ((TANK[k] + 2.0 * inset) / S).ceil() as i32;
    let mut out = Vec::new();
    for ix in 0..=n(0) {
        for iz in 0..=n(2) {
            out.push([
                ix as f32 * S - inset,
                TANK[1] + inset,
                iz as f32 * S - inset,
            ]);
        }
    }
    out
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
    let engine = Engine::new_gpu()?;
    let mut world = RigidWorld::new()?;
    tank_colliders(&mut world)?;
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
        .map(|pose| crate_body(&mut world, *pose))
        .collect::<Result<Vec<_>>>()?;
    let (coupled, bodies) = SphRigid::sample(&world, crates.clone(), S as f64)?;
    let cfg = config();
    let mut sim = SphSimulation::new(&engine, cfg)?;
    sim.set_pressure_solver(PressureSolver::Dfsph(solver()))?;
    let fluid = water(&poses);
    let mut walls = box_tank_walls([0.0; 3], TANK, S);
    walls.extend(tank_lid());
    let queue = engine.queue().ok_or("no GPU queue")?.clone();
    sim.set_fsi_scene(&queue, &fluid, &walls, bodies)?;
    let (bore_speed, bore_depth) = stoker_bore(COLUMN[1] as f64, POOL as f64, 9.81);
    let substeps = SUBSTEPS;
    let dt = (1.0 / (30.0 * substeps as f64)) as f32;
    let velocities = vec![[0.0; 3]; fluid.len()];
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
        positions: fluid,
        velocities,
        leaked: 0,
        front: Vec::new(),
        bore_speed,
        bore_depth,
        compression: 0.0,
        iterations: 0,
        wall_depth: 0.0,
        overlap: f64::NEG_INFINITY,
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

/// Zhu-Bridson averaged-sphere field of the particles on a grid of `cell`, with mean speed.
fn water_field(positions: &[[f32; 3]], velocities: &[[f32; 3]], cell: f64) -> (SdfGrid, Vec<f64>) {
    let radius = 2.0 * S as f64;
    let sphere = 0.6 * S as f64;
    let origin = Vec3::splat(-2.0 * cell);
    let dims = TANK.map(|t| ((t as f64 + 4.0 * cell) / cell).ceil() as usize + 1);
    let index = |x: usize, y: usize, z: usize| x + dims[0] * (y + dims[1] * z);
    let count = dims[0] * dims[1] * dims[2];
    let (mut weight, mut centre, mut speed) =
        (vec![0.0; count], vec![Vec3::ZERO; count], vec![0.0; count]);
    let reach = (radius / cell).ceil() as i64;
    for (p, v) in positions.iter().zip(velocities) {
        let p = Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
        let v = Vec3::new(v[0] as f64, v[1] as f64, v[2] as f64).length();
        let g = ((p - origin) / cell).round();
        for dz in -reach..=reach {
            for dy in -reach..=reach {
                for dx in -reach..=reach {
                    let (x, y, z) = (g.x as i64 + dx, g.y as i64 + dy, g.z as i64 + dz);
                    if x < 0
                        || y < 0
                        || z < 0
                        || x >= dims[0] as i64
                        || y >= dims[1] as i64
                        || z >= dims[2] as i64
                    {
                        continue;
                    }
                    let node = origin + Vec3::new(x as f64, y as f64, z as f64) * cell;
                    let q = (node - p).length_squared() / (radius * radius);
                    if q >= 1.0 {
                        continue;
                    }
                    let w = (1.0 - q).powi(3);
                    let i = index(x as usize, y as usize, z as usize);
                    weight[i] += w;
                    centre[i] += p * w;
                    speed[i] += v * w;
                }
            }
        }
    }
    let mut data = vec![radius; count];
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let i = index(x, y, z);
                if weight[i] > 0.0 {
                    let node = origin + Vec3::new(x as f64, y as f64, z as f64) * cell;
                    data[i] = (node - centre[i] / weight[i]).length() - sphere;
                    speed[i] /= weight[i];
                }
            }
        }
    }
    let grid = SdfGrid {
        nx: dims[0] as u32,
        ny: dims[1] as u32,
        nz: dims[2] as u32,
        origin,
        cell_size: cell,
        data,
    };
    (grid, speed)
}

/// Trilinear sample of node values `values` of `grid` at `p`.
fn trilinear(grid: &SdfGrid, values: &[f64], p: Vec3) -> f64 {
    let g = ((p - grid.origin) / grid.cell_size).max(Vec3::ZERO);
    let (nx, ny, nz) = (grid.nx as usize, grid.ny as usize, grid.nz as usize);
    let base = [
        (g.x as usize).min(nx - 2),
        (g.y as usize).min(ny - 2),
        (g.z as usize).min(nz - 2),
    ];
    let f = g - Vec3::new(base[0] as f64, base[1] as f64, base[2] as f64);
    let mut value = 0.0;
    for corner in 0..8 {
        let o = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
        let w = (0..3)
            .map(|k| if o[k] == 1 { f[k] } else { 1.0 - f[k] })
            .product::<f64>();
        value += w * values[(base[0] + o[0]) + nx * ((base[1] + o[1]) + ny * (base[2] + o[2]))];
    }
    value
}

impl DamBreak {
    fn front_x(&self) -> f64 {
        let mut xs: Vec<f64> = self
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

    fn draw_water(&self, canvas: &mut Canvas) {
        let cell = 0.75 * S as f64 * 1.6;
        let (grid, speed) = water_field(&self.positions, &self.velocities, cell);
        let mesh = marching_cubes(&grid, 0.0);
        let normal = |p: Vec3| {
            let e = 0.5 * cell;
            let d = |axis: Vec3| {
                trilinear(&grid, &grid.data, p + axis * e)
                    - trilinear(&grid, &grid.data, p - axis * e)
            };
            Vec3::new(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)).normalize_or(Vec3::Y)
        };
        let normals: Vec<Vec3> = mesh.vertices.iter().map(|&p| normal(p)).collect();
        for t in &mesh.indices {
            let i = t.map(|k| k as usize);
            let p = i.map(|k| mesh.vertices[k]);
            let n = i.map(|k| normals[k]);
            let centre = (p[0] + p[1] + p[2]) / 3.0;
            let foam = ((trilinear(&grid, &speed, centre) - 1.4) / 1.4).clamp(0.0, 1.0);
            let color = palette::mix(WATER, FOAM, foam * foam);
            let outward = n[0] + n[1] + n[2];
            let (front, front_n) = if (p[1] - p[0]).cross(p[2] - p[0]).dot(outward) >= 0.0 {
                (p, n)
            } else {
                ([p[0], p[2], p[1]], [n[0], n[2], n[1]])
            };
            let back = [front[0], front[2], front[1]];
            let back_n = [-front_n[0], -front_n[2], -front_n[1]];
            for (points, normals) in [(front, front_n), (back, back_n)] {
                canvas.triangles.push(Triangle {
                    p: points,
                    color,
                    material: WATER_MATERIAL,
                    surface: Some(Surface {
                        normals,
                        uv: [[0.0; 2]; 3],
                    }),
                });
            }
        }
    }

    fn draw_tank(&self, canvas: &mut Canvas) {
        let [x, y, z] = TANK.map(f64::from);
        let glass = palette::mix(palette::GRAPHITE, palette::SKY, 0.25);
        canvas.cuboid(
            Transform::from_translation(Vec3::new(x * 0.5, -0.03, z * 0.5)),
            Vec3::new(x * 0.5 + 0.06, 0.03, z * 0.5 + 0.06),
            palette::STEEL,
        );
        canvas.cuboid(
            Transform::from_translation(Vec3::new(x * 0.5, y * 0.5, -0.02)),
            Vec3::new(x * 0.5 + 0.04, y * 0.5, 0.02),
            glass,
        );
        canvas.cuboid(
            Transform::from_translation(Vec3::new(-0.02, y * 0.5, z * 0.5)),
            Vec3::new(0.02, y * 0.5, z * 0.5),
            glass,
        );
        let corners = [
            Vec3::new(x, 0.0, 0.0),
            Vec3::new(x, 0.0, z),
            Vec3::new(0.0, 0.0, z),
        ];
        for c in corners {
            canvas.cylinder(c, c + Vec3::Y * y, 0.012, palette::STEEL);
        }
        let rim = [
            Vec3::new(0.0, y, z),
            Vec3::new(x, y, z),
            Vec3::new(x, y, 0.0),
        ];
        canvas.polyline(&rim, 0.012, palette::STEEL);
        canvas.polyline(
            &[
                Vec3::new(0.0, 0.0, z),
                Vec3::new(x, 0.0, z),
                Vec3::new(x, 0.0, 0.0),
            ],
            0.012,
            palette::STEEL,
        );
    }

    fn energy(&self) -> Result<Energy> {
        let mut total = 0.0;
        let mut scale = 0.0;
        for (p, v) in self.positions.iter().zip(&self.velocities) {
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
                self.coupled
                    .step(&mut self.world, &mut self.sim, &self.engine, self.dt, 1)?;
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
        let device = self.engine.device().ok_or("no GPU device")?.clone();
        let queue = self.engine.queue().ok_or("no GPU queue")?.clone();
        self.positions = self.sim.read_positions_with(&device, &queue)?;
        self.velocities = self.sim.read_velocities_with(&device, &queue)?;
        let stats = self.sim.read_dfsph_stats(&self.engine)?;
        self.compression = self.compression.max(stats.density_error as f64);
        self.iterations = self.iterations.max(stats.max_density_iterations);
        let s = S;
        self.leaked = self.leaked.max(
            self.positions
                .iter()
                .filter(|p| (0..3).any(|k| p[k] < -s || p[k] > TANK[k] + s))
                .count(),
        );
        let front = self.front_x();
        self.front.push((self.time, front));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.draw_tank(canvas);
        rigid::draw_colliders(&self.world, canvas, |body| {
            self.crates
                .iter()
                .position(|&b| b == body)
                .map(|k| palette::mix(palette::AMBER, palette::BRICK, k as f64 * 0.3))
        });
        self.draw_water(canvas);
        canvas.text(format!("t                {:6.2} s", self.time));
        canvas.text(format!("particles        {:6}", self.positions.len()));
        canvas.text(format!("Stoker bore      {:6.2} m/s", self.bore_speed));
        if let Some(speed) = self.measured_bore_speed() {
            canvas.text(format!("measured bore    {speed:6.2} m/s"));
        }
        canvas.text(format!(
            "compression      {:6.3} %",
            self.compression * 100.0
        ));
        let coupling = self.sim.coupling_stats();
        let steps = coupling.steps.max(1) as f64;
        canvas.text(format!(
            "coupling rounds  {:6.2} /substep",
            coupling.rounds as f64 / steps
        ));
        canvas.text(format!("out of rounds    {:6}", coupling.fallbacks));
        canvas.text(format!("restarted rounds {:6}", coupling.restarts));
        canvas.text(format!("refused rounds   {:6}", coupling.refused));
        canvas.text(format!("stopped rounds   {:6}", coupling.stops));
    }

    fn sample(&self) -> Result<Sample> {
        let finite = rigid::finite(&self.world)
            && self
                .positions
                .iter()
                .chain(&self.velocities)
                .all(|p| p.iter().all(|c| c.is_finite()));
        Ok(Sample {
            finite,
            energy: Some(self.energy()?),
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let measured = self.measured_bore_speed().unwrap_or(0.0);
        let coupling = self.sim.coupling_stats();
        let afloat = self
            .crates
            .iter()
            .filter_map(|&b| molla_solvers::coupling::body_state(&self.world, b).ok())
            .filter(|s| s.com().y > CRATE_HALF.y + 0.02)
            .count();
        vec![
            Check::at_most(
                "bore speed error vs Stoker",
                (measured / self.bore_speed - 1.0).abs() * 100.0,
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
                "largest mean compression",
                self.compression * 100.0,
                solver().max_density_error as f64 * 100.0,
                "%",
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
