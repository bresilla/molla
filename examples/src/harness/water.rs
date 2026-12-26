//! Shared pieces of the water scenes: the averaged-sphere surface over SPH particles, an
//! open-fronted glass tank, its rigid slabs and the lattice that fills it.

use super::Result;
use super::checks::Check;
use super::look::{Canvas, UNIT_SPHERE, palette};
use super::rigid;
use crate::render::draw::{Surface, Triangle};
use eframe::egui::Color32;
use molla_compute::Engine;
use molla_geometry::{SdfGrid, marching_cubes};
use molla_math::{Transform, Vec3};
use molla_sim::runtime::{BodyHandle, ColliderDesc, ColliderGeometry};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::sph::{DfsphSettings, PressureSolver};
use molla_solvers::sph_scene::SphRigidBody;
use molla_solvers::{SphConfig, SphSimulation};
use std::collections::HashMap;

pub const WATER: Color32 = Color32::from_rgb(38, 112, 150);
pub const FOAM: Color32 = Color32::from_rgb(226, 238, 242);
const WATER_MATERIAL: f32 = 17.0;
/// Radius at which the faces of a droplet enclose the volume of one particle (spacings).
const DROPLET: f64 = 0.64;
/// Crowding up to which a particle shows as a whole droplet, and from which it shows none.
/// A film one particle thick has 2.2, its edge 1.52.
const SPRAY: [f64; 2] = [0.75, 1.5];

pub fn point(p: [f32; 3]) -> Vec3 {
    Vec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
}

/// How a particle set is turned into a water surface.
#[derive(Clone, Copy)]
pub struct Look {
    /// Particle spacing (m).
    pub spacing: f64,
    /// Box the surface is meshed in.
    pub min: Vec3,
    pub max: Vec3,
    /// Speeds at which foam starts and is full (m/s).
    pub foam: [f64; 2],
}

/// Lattice points at `spacing` filling `[min, max]` where `inside` holds.
pub fn lattice(
    min: [f32; 3],
    max: [f32; 3],
    spacing: f32,
    inside: impl Fn(Vec3) -> bool,
) -> Vec<[f32; 3]> {
    let n = |k: usize| ((max[k] - min[k]) / spacing + 1e-3).floor() as i32;
    let mut out = Vec::new();
    for ix in 0..n(0) {
        for iy in 0..n(1) {
            for iz in 0..n(2) {
                let p = [
                    min[0] + (ix as f32 + 0.5) * spacing,
                    min[1] + (iy as f32 + 0.5) * spacing,
                    min[2] + (iz as f32 + 0.5) * spacing,
                ];
                if inside(point(p)) {
                    out.push(p);
                }
            }
        }
    }
    out
}

/// Boundary samples closing the top of the tank `[0, size]` at the wall inset.
pub fn tank_lid(size: [f32; 3], spacing: f32) -> Vec<[f32; 3]> {
    let inset = molla_solvers::sph_scene::BOUNDARY_INSET as f32 * spacing;
    let n = |k: usize| ((size[k] + 2.0 * inset) / spacing).ceil() as i32;
    let mut out = Vec::new();
    for ix in 0..=n(0) {
        for iz in 0..=n(2) {
            out.push([
                ix as f32 * spacing - inset,
                size[1] + inset,
                iz as f32 * spacing - inset,
            ]);
        }
    }
    out
}

/// Ground plane and four fixed side slabs of the tank `[0, size]` for rigid bodies.
pub fn tank_colliders(world: &mut RigidWorld, size: [f32; 3], friction: f64) -> Result<()> {
    rigid::ground(world, friction)?;
    let [x, y, z] = size.map(f64::from);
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

/// Draw the tank `[0, size]`: base, back and left panes, and an open frame in front.
pub fn draw_tank(canvas: &mut Canvas, size: [f32; 3]) {
    let [x, y, z] = size.map(f64::from);
    let glass = palette::mix(palette::STEEL, palette::SKY, 0.35);
    canvas.cuboid(
        Transform::from_translation(Vec3::new(x * 0.5, -0.03, z * 0.5)),
        Vec3::new(x * 0.5 + 0.06, 0.03, z * 0.5 + 0.06),
        palette::VIOLET,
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
    for c in [
        Vec3::new(x, 0.0, 0.0),
        Vec3::new(x, 0.0, z),
        Vec3::new(0.0, 0.0, z),
    ] {
        canvas.cylinder(c, c + Vec3::Y * y, 0.012, palette::STEEL);
    }
    for h in [0.0, y] {
        canvas.polyline(
            &[
                Vec3::new(0.0, h, z),
                Vec3::new(x, h, z),
                Vec3::new(x, h, 0.0),
            ],
            0.012,
            palette::STEEL,
        );
    }
}

/// Zhu-Bridson averaged-sphere field of the particles on a grid of `cell`, empty past the plane
/// z = `cut`, with mean speed.
fn field(
    look: &Look,
    cut: f64,
    positions: &[[f32; 3]],
    velocities: &[[f32; 3]],
    cell: f64,
) -> (SdfGrid, Vec<f64>) {
    let radius = 2.0 * look.spacing;
    let sphere = 0.6 * look.spacing;
    let origin = look.min - Vec3::splat(2.0 * cell);
    let span = (look.max - look.min).to_array();
    let dims = span.map(|t| ((t + 4.0 * cell) / cell).ceil() as usize + 1);
    let index = |x: usize, y: usize, z: usize| x + dims[0] * (y + dims[1] * z);
    let count = dims[0] * dims[1] * dims[2];
    let (mut weight, mut centre, mut speed) =
        (vec![0.0; count], vec![Vec3::ZERO; count], vec![0.0; count]);
    let reach = (radius / cell).ceil() as i64;
    for (p, v) in positions.iter().zip(velocities) {
        let p = point(*p);
        let v = point(*v).length();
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
                data[i] = data[i].max(origin.z + z as f64 * cell - cut);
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

/// Kernel weight of the other particles within two spacings of each particle.
fn crowding(look: &Look, positions: &[[f32; 3]]) -> Vec<f64> {
    let radius = 2.0 * look.spacing;
    let cell = |p: &[f32; 3]| {
        ((point(*p) - look.min) / radius)
            .floor()
            .to_array()
            .map(|x| x as i32)
    };
    let mut cells: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for (i, p) in positions.iter().enumerate() {
        cells.entry(cell(p)).or_default().push(i);
    }
    let weight = |i: usize, j: usize| {
        let q = (point(positions[i]) - point(positions[j])).length_squared() / (radius * radius);
        if i == j {
            0.0
        } else {
            (1.0 - q).max(0.0).powi(3)
        }
    };
    (0..positions.len())
        .map(|i| {
            let c = cell(&positions[i]);
            (0..27)
                .filter_map(|k| {
                    cells.get(&[c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1])
                })
                .flatten()
                .map(|&j| weight(i, j))
                .sum()
        })
        .collect()
}

/// Loose particles and the radius of the droplet each one shows, shrinking to none as others
/// crowd in.
fn spray(look: &Look, positions: &[[f32; 3]]) -> Vec<(usize, f64)> {
    let [whole, none] = SPRAY;
    crowding(look, positions)
        .into_iter()
        .map(|crowd| ((none - crowd) / (none - whole)).clamp(0.0, 1.0))
        .enumerate()
        .filter(|&(_, share)| share > 0.0)
        .map(|(i, share)| (i, share * DROPLET * look.spacing))
        .collect()
}

/// Draw the water surface over the particles, whitened where it moves fast, and loose particles
/// as droplets.
pub fn draw_water(
    canvas: &mut Canvas,
    look: &Look,
    positions: &[[f32; 3]],
    velocities: &[[f32; 3]],
) {
    draw_cut_water(canvas, look, f64::INFINITY, positions, velocities);
}

/// [`draw_water`] with everything in front of the plane z = `cut` taken away.
pub fn draw_cut_water(
    canvas: &mut Canvas,
    look: &Look,
    cut: f64,
    positions: &[[f32; 3]],
    velocities: &[[f32; 3]],
) {
    let cell = 1.2 * look.spacing;
    let (grid, speed) = field(look, cut, positions, velocities, cell);
    let mesh = marching_cubes(&grid, 0.0);
    let normal = |p: Vec3| {
        let e = 0.5 * cell;
        let d = |axis: Vec3| {
            trilinear(&grid, &grid.data, p + axis * e) - trilinear(&grid, &grid.data, p - axis * e)
        };
        Vec3::new(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)).normalize_or(Vec3::Y)
    };
    let normals: Vec<Vec3> = mesh.vertices.iter().map(|&p| normal(p)).collect();
    let [calm, white] = look.foam;
    let tint = |speed: f64| {
        let foam = ((speed - calm) / (white - calm)).clamp(0.0, 1.0);
        palette::mix(WATER, FOAM, foam * foam)
    };
    for t in &mesh.indices {
        let i = t.map(|k| k as usize);
        let p = i.map(|k| mesh.vertices[k]);
        let n = i.map(|k| normals[k]);
        let centre = (p[0] + p[1] + p[2]) / 3.0;
        let color = tint(trilinear(&grid, &speed, centre));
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
    for (i, radius) in spray(look, positions) {
        let centre = point(positions[i]);
        if centre.z > cut {
            continue;
        }
        let color = tint(point(velocities[i]).length());
        canvas
            .triangles
            .extend(UNIT_SPHERE.iter().map(|&normals| Triangle {
                p: normals.map(|n| centre + n * radius),
                color,
                material: WATER_MATERIAL,
                surface: Some(Surface {
                    normals,
                    uv: [[0.0; 2]; 3],
                }),
            }));
    }
}

/// Fluid state read back once a frame.
#[derive(Default)]
pub struct Particles {
    pub positions: Vec<[f32; 3]>,
    pub velocities: Vec<[f32; 3]>,
}

impl Particles {
    pub fn at_rest(positions: Vec<[f32; 3]>) -> Self {
        Self {
            velocities: vec![[0.0; 3]; positions.len()],
            positions,
        }
    }

    pub fn read(
        &mut self,
        sim: &mut molla_solvers::SphSimulation,
        engine: &molla_compute::Engine,
    ) -> Result<()> {
        let device = engine.device().ok_or("no GPU device")?.clone();
        let queue = engine.queue().ok_or("no GPU queue")?.clone();
        self.positions = sim.read_positions_with(&device, &queue)?;
        self.velocities = sim.read_velocities_with(&device, &queue)?;
        Ok(())
    }

    pub fn finite(&self) -> bool {
        self.positions
            .iter()
            .chain(&self.velocities)
            .all(|p| p.iter().all(|c| c.is_finite()))
    }

    /// Kinetic energy and height potential above y = 0 of particles of `mass` (J).
    pub fn energy(&self, mass: f64) -> (f64, f64) {
        let (mut kinetic, mut potential) = (0.0, 0.0);
        for (p, v) in self.positions.iter().zip(&self.velocities) {
            kinetic += 0.5 * mass * point(*v).length_squared();
            potential += mass * 9.81 * f64::from(p[1]);
        }
        (kinetic, potential)
    }

    /// Particles farther than `slack` outside the box `[min, max]`.
    pub fn outside(&self, min: [f32; 3], max: [f32; 3], slack: f32) -> usize {
        self.positions
            .iter()
            .filter(|p| (0..3).any(|k| p[k] < min[k] - slack || p[k] > max[k] + slack))
            .count()
    }

    /// Mean surface height over the columns of `[x0, x1] x [z0, z1]`: the top of the highest
    /// particle in each column of width `2 spacing`, half a spacing above its centre.
    pub fn level(&self, x: [f64; 2], z: [f64; 2], spacing: f64) -> f64 {
        let w = 2.0 * spacing;
        let nx = ((x[1] - x[0]) / w).floor().max(1.0) as usize;
        let nz = ((z[1] - z[0]) / w).floor().max(1.0) as usize;
        let mut top = vec![f64::NEG_INFINITY; nx * nz];
        for p in &self.positions {
            let p = point(*p);
            let (i, k) = ((p.x - x[0]) / w, (p.z - z[0]) / w);
            if i >= 0.0 && k >= 0.0 && (i as usize) < nx && (k as usize) < nz {
                let t = &mut top[k as usize * nx + i as usize];
                *t = t.max(p.y + 0.5 * spacing);
            }
        }
        let wet: Vec<f64> = top.into_iter().filter(|t| t.is_finite()).collect();
        wet.iter().sum::<f64>() / wet.len().max(1) as f64
    }

    /// [`Self::level`] over the height that the particles above `floor` in the same box fill at
    /// rest density, each of them `mass` heavy (m).
    pub fn swell(&self, x: [f64; 2], z: [f64; 2], floor: f64, spacing: f64, mass: f64) -> f64 {
        let held = self
            .positions
            .iter()
            .map(|p| point(*p))
            .filter(|p| p.x >= x[0] && p.x < x[1] && p.z >= z[0] && p.z < z[1] && p.y > floor)
            .count();
        let filled = 1e-3 * mass * held as f64 / ((x[1] - x[0]) * (z[1] - z[0]));
        self.level(x, z, spacing) - floor - filled
    }
}

/// Dynamic box of `density` whose collider touches rigid bodies and carries its fluid samples.
pub fn block(
    world: &mut RigidWorld,
    pose: Transform,
    half: Vec3,
    density: f64,
) -> Result<BodyHandle> {
    let mass = density * 8.0 * half.x * half.y * half.z;
    let body = rigid::body(world, pose, mass, rigid::box_inertia(mass, half))?;
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    desc.parent = Some(body);
    world.scene.insert_collider(desc)?;
    Ok(body)
}

/// Samples of the plane patch `origin + s u + t v`, `s, t` in 0..1, at most `spacing` apart.
pub fn sheet(origin: Vec3, u: Vec3, v: Vec3, spacing: f64) -> Vec<Vec3> {
    let count = |e: Vec3| (e.length() / spacing).ceil().max(1.0) as usize;
    let (nu, nv) = (count(u), count(v));
    (0..=nu)
        .flat_map(|i| {
            (0..=nv).map(move |j| origin + u * (i as f64 / nu as f64) + v * (j as f64 / nv as f64))
        })
        .collect()
}

pub fn narrow(points: &[Vec3]) -> Vec<[f32; 3]> {
    points
        .iter()
        .map(|p| p.to_array().map(|x| x as f32))
        .collect()
}

/// Water at rest density in GPU DFSPH, read back once a frame.
pub struct Fluid {
    pub engine: Engine,
    pub sim: SphSimulation,
    pub water: Particles,
    /// Mass of one particle (kg).
    pub mass: f64,
    /// Frames whose last density solve ran out of rounds before it reached [`COMPRESSION`].
    pub unsolved: usize,
}

/// Mean compression every density solve is run down to.
pub const COMPRESSION: f64 = 5e-4;

impl Fluid {
    /// `fluid` between static `walls` and moving `bodies`, in the box `[min, max]`.
    pub fn new(
        spacing: f32,
        min: [f32; 3],
        max: [f32; 3],
        fluid: Vec<[f32; 3]>,
        walls: &[[f32; 3]],
        bodies: Vec<SphRigidBody>,
    ) -> Result<Self> {
        Self::tuned(
            SphConfig::water(),
            spacing,
            [min, max],
            fluid,
            walls,
            bodies,
        )
    }

    /// [`Fluid::new`] in the box `[min, max]` with the material settings of `base`.
    pub fn tuned(
        base: SphConfig,
        spacing: f32,
        [min, max]: [[f32; 3]; 2],
        fluid: Vec<[f32; 3]>,
        walls: &[[f32; 3]],
        bodies: Vec<SphRigidBody>,
    ) -> Result<Self> {
        let engine = super::gpu::cached(Engine::new_gpu()?)?;
        let samples: usize = bodies.iter().map(|b| b.samples.len()).sum();
        let pad = 2.0 * spacing;
        let config = SphConfig {
            max_particles: (fluid.len() + walls.len() + samples) as u32,
            domain_min: min.map(|x| x - pad),
            domain_max: max.map(|x| x + pad),
            ..base.with_spacing(spacing)
        };
        let mut sim = SphSimulation::new(&engine, config)?;
        sim.set_pressure_solver(PressureSolver::Dfsph(DfsphSettings {
            max_density_error: COMPRESSION as f32,
            max_iterations: 100,
            max_divergence_iterations: 20,
            ..DfsphSettings::default()
        }))?;
        let queue = engine.queue().ok_or("no GPU queue")?.clone();
        sim.set_fsi_scene(&queue, &fluid, walls, bodies)?;
        Ok(Self {
            engine,
            sim,
            water: Particles::at_rest(fluid),
            mass: f64::from(config.particle_mass),
            unsolved: 0,
        })
    }

    /// Read the particles and whether the last solve reached its tolerance.
    pub fn read(&mut self) -> Result<()> {
        self.water.read(&mut self.sim, &self.engine)?;
        let stats = self.sim.read_dfsph_stats(&self.engine)?;
        let solved = stats.density_error <= COMPRESSION as f32;
        self.unsolved += usize::from(!solved);
        Ok(())
    }

    pub fn check(&self) -> Check {
        Check::at_most(
            "frames whose pressure solve ran out of rounds",
            self.unsolved as f64,
            0.0,
            "",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILM: Look = Look {
        spacing: 0.02,
        min: Vec3::ZERO,
        max: Vec3::new(0.4, 0.4, 0.3),
        foam: [1.0, 2.0],
    };

    #[test]
    fn a_lone_particle_shows_wherever_it_sits_on_the_grid() {
        for k in 0..64 {
            let step = [k % 4, k / 4 % 4, k / 16].map(|n| 0.2 + 0.006 * n as f32);
            let mut canvas = Canvas::default();
            draw_water(&mut canvas, &FILM, &[step], &[[0.0; 3]]);
            let centre = point(step);
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                for side in [axis, -axis] {
                    let reach = canvas
                        .triangles
                        .iter()
                        .flat_map(|t| t.p)
                        .map(|p| (p - centre).dot(side))
                        .fold(0.0, f64::max);
                    assert!((reach - 0.0128).abs() < 1e-3, "{reach} m at {step:?}");
                }
            }
        }
    }

    #[test]
    fn droplets_fade_out_as_particles_crowd_in() {
        let radii = |positions: &[[f32; 3]]| spray(&FILM, positions);
        let line = |gap: f32| {
            [
                [0.1, 0.1, 0.1],
                [0.1 + gap, 0.1, 0.1],
                [0.1 - gap, 0.1, 0.1],
            ]
        };
        assert_eq!(radii(&line(0.05)), [(0, 0.0128), (1, 0.0128), (2, 0.0128)]);
        let close = radii(&line(0.015));
        assert!(
            close[0].0 == 0 && close[0].1 < 0.0045 && close[0].1 > 0.003,
            "{close:?}"
        );
        let block = lattice([0.0; 3], [0.4, 0.2, 0.3], 0.02, |_| true);
        assert!(radii(&block).is_empty());
        let film = lattice([0.0; 3], [0.4, 0.02, 0.3], 0.02, |_| true);
        assert_eq!(film.len(), 300);
        assert_eq!(radii(&film).len(), 4);
    }

    #[test]
    fn a_droplet_faces_outward_and_holds_one_particle() {
        let (_, radius) = spray(&FILM, &[[0.2; 3]])[0];
        let volume: f64 = UNIT_SPHERE
            .iter()
            .map(|t| t.map(|n| n * radius))
            .map(|[a, b, c]| a.cross(b).dot(c) / 6.0)
            .sum();
        assert!(
            (volume / FILM.spacing.powi(3) - 1.0).abs() < 0.01,
            "{volume}"
        );
    }

    #[test]
    fn a_filled_lattice_meshes_as_its_box_and_reads_its_level() {
        let s = 0.02_f32;
        let filled = lattice([0.0; 3], [0.4, 0.2, 0.3], s, |_| true);
        assert_eq!(filled.len(), 20 * 10 * 15);
        let water = Particles::at_rest(filled);
        assert!((water.level([0.0, 0.4], [0.0, 0.3], 0.02) - 0.2).abs() < 1e-6);
        let swell = |mass: f64| water.swell([0.0, 0.4], [0.0, 0.3], 0.0, 0.02, mass);
        assert!(swell(0.008).abs() < 1e-6, "{}", swell(0.008));
        assert!((swell(0.0088) + 0.02).abs() < 1e-6, "{}", swell(0.0088));
        let look = Look {
            spacing: 0.02,
            min: Vec3::ZERO,
            max: Vec3::new(0.4, 0.4, 0.3),
            foam: [1.0, 2.0],
        };
        let mut canvas = Canvas::default();
        draw_water(&mut canvas, &look, &water.positions, &water.velocities);
        let top = canvas
            .triangles
            .iter()
            .flat_map(|t| t.p)
            .map(|p| p.y)
            .fold(0.0, f64::max);
        assert!((top - 0.2).abs() < 0.01, "surface at {top}");
        assert_eq!(water.outside([0.0; 3], [0.2, 0.2, 0.3], 0.0), 1500);
    }
}
