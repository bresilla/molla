//! Shared pieces of the sand scenes: a GPU granular world read back after each
//! frame, its grains drawn round or as cubes that grow with their filling, and grain energy.

use super::Result;
use super::look::{Canvas, palette};
use crate::render::draw::{Surface, Triangle};
use eframe::egui::Color32;
use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, Particle};
use molla_math::{Transform, Vec3};

/// Dry sand and darker sand for alternating layers, by tag.
pub const LAYERS: [Color32; 2] = [palette::SAND, Color32::from_rgb(150, 104, 70)];

/// A granular world and the grains of its last frame.
pub struct Sand {
    pub world: GranularWorld,
    pub grains: Vec<Particle>,
}

impl Sand {
    pub fn new(config: GranularConfig, material: GranularMaterial) -> Result<Self> {
        let engine = super::gpu::cached(molla_granular::engine()?)?;
        let world = GranularWorld::new(&engine, config, material)?;
        Ok(Self {
            world,
            grains: Vec::new(),
        })
    }

    /// Advance one frame and read the grains back.
    pub fn step(&mut self, dt: f64) -> Result<()> {
        self.world.step(dt as f32)?;
        self.read()
    }

    pub fn read(&mut self) -> Result<()> {
        self.grains = self.world.read_particles()?;
        Ok(())
    }

    pub fn finite(&self) -> bool {
        self.grains
            .iter()
            .all(|g| g.position.iter().chain(&g.velocity).all(|x| x.is_finite()))
    }

    pub fn grain_mass(&self) -> f64 {
        let cfg = self.world.config();
        f64::from(self.world.materials()[0].density) * f64::from(cfg.particle_volume())
    }

    /// Kinetic plus gravitational energy of the grains above the floor (J).
    pub fn energy(&self) -> f64 {
        let m = self.grain_mass();
        let g = -f64::from(self.world.config().gravity[1]);
        self.grains
            .iter()
            .map(|p| {
                let v = Vec3::new(
                    f64::from(p.velocity[0]),
                    f64::from(p.velocity[1]),
                    f64::from(p.velocity[2]),
                );
                m * (0.5 * v.length_squared() + g * f64::from(p.position[1]))
            })
            .sum()
    }

    /// Lowest grain height (m), `None` before any grain exists.
    pub fn lowest(&self) -> Option<f64> {
        self.grains
            .iter()
            .map(|p| f64::from(p.position[1]))
            .reduce(f64::min)
    }

    pub fn fastest(&self) -> f64 {
        self.grains
            .iter()
            .map(|p| {
                let v = p.velocity;
                f64::from((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            })
            .fold(0.0, f64::max)
    }

    pub fn points(&self) -> Vec<[f32; 3]> {
        self.grains.iter().map(|p| p.position).collect()
    }

    /// Draw the bed: round grains where it is small enough, else cubes of `cell` that grow with
    /// what they hold. `colors` are picked by tag.
    pub fn draw(&self, canvas: &mut Canvas, cell: f64, colors: &[Color32]) {
        let cfg = self.world.config();
        if widest_face(cfg) > ROUND_GRAINS {
            return draw_cubes(cfg, &self.grains, canvas, cell, colors);
        }
        let view = GrainView {
            eye: canvas.eye.unwrap_or(Vec3::Y * 1e3),
            colors,
            hidden: &[[1, 0]],
            solid: &[],
            mirror: false,
        };
        draw_grains(cfg, &self.grains, canvas, view);
    }
}

/// Most grains that may lie side by side on one face of a bed drawn as round grains.
const ROUND_GRAINS: f64 = 1.2e5;

/// Grains side by side on the largest face of the domain.
fn widest_face(cfg: &GranularConfig) -> f64 {
    let size: [f64; 3] =
        std::array::from_fn(|a| f64::from(cfg.domain_max[a]) - f64::from(cfg.domain_min[a]));
    let face = (0..3).map(|a| size[a] * size[(a + 1) % 3]);
    face.fold(0.0, f64::max) / f64::from(cfg.particle_spacing()).powi(2)
}

/// Fill of a cube, against its rest density, at which it first shows and at which it is whole.
const SHOWN: (f64, f64) = (0.15, 0.6);

/// Draw `grains` as cubes of `cell`. Every grain is shared between the eight cubes around it, so
/// a cube grows and shrinks smoothly, out from its fuller neighbours.
fn draw_cubes(
    cfg: &GranularConfig,
    grains: &[Particle],
    canvas: &mut Canvas,
    cell: f64,
    colors: &[Color32],
) {
    let min = cfg.domain_min.map(f64::from);
    let dims: [usize; 3] = std::array::from_fn(|a| {
        (((f64::from(cfg.domain_max[a]) - min[a]) / cell - 1e-3).ceil() as usize).max(1)
    });
    let index = |c: [usize; 3]| (c[2] * dims[1] + c[1]) * dims[0] + c[0];
    let mut fill = vec![[0f32; 2]; dims[0] * dims[1] * dims[2]];
    let part = (f64::from(cfg.particle_spacing()) / cell).powi(3) as f32;
    let per_cell = 1.0 / cell;
    for g in grains {
        let near: [[(usize, f32); 2]; 3] = std::array::from_fn(|a| {
            let at = (f64::from(g.position[a]) - min[a]) * per_cell - 0.5;
            let low = at.floor();
            let up = (at - low) as f32;
            let clamped = |c: isize| c.clamp(0, dims[a] as isize - 1) as usize;
            [
                (clamped(low as isize), 1.0 - up),
                (clamped(low as isize + 1), up),
            ]
        });
        for (k, along_z) in near[2] {
            for (j, along_y) in near[1] {
                let share = part * along_z * along_y;
                for (i, along_x) in near[0] {
                    let held = &mut fill[index([i, j, k])];
                    held[0] += share * along_x;
                    held[1] += share * along_x * g.tag as f32;
                }
            }
        }
    }
    let grown =
        |i: usize| ((f64::from(fill[i][0]) - SHOWN.0) / (SHOWN.1 - SHOWN.0)).clamp(0.0, 1.0);
    for k in 0..dims[2] {
        for j in 0..dims[1] {
            for i in 0..dims[0] {
                let c = [i, j, k];
                let size = grown(index(c));
                if size == 0.0 {
                    continue;
                }
                if size == 1.0 && (0..3).all(|a| c[a] > 0 && c[a] + 1 < dims[a]) {
                    let i = index(c);
                    let around = [1, dims[0], dims[0] * dims[1]];
                    if around
                        .iter()
                        .all(|s| grown(i - s) == 1.0 && grown(i + s) == 1.0)
                    {
                        continue;
                    }
                }
                let beside: [[f64; 2]; 3] = std::array::from_fn(|a| {
                    [0usize, 1].map(|side| {
                        let mut next = c;
                        match side {
                            0 if c[a] > 0 => next[a] -= 1,
                            1 if c[a] + 1 < dims[a] => next[a] += 1,
                            _ => return size,
                        }
                        grown(index(next))
                    })
                });
                let mut lo = Vec3::ZERO;
                let mut hi = Vec3::ZERO;
                for a in 0..3 {
                    let [low, high] = beside[a];
                    let width = size + (1.0 - size) * (low.min(high) / size).min(1.0);
                    let lean = (high - low) / (high + low).max(size);
                    let gap = (1.0 - width) * cell;
                    lo[a] = min[a] + c[a] as f64 * cell + 0.5 * gap * (1.0 + lean);
                    hi[a] = lo[a] + width * cell;
                }
                let tag = (f64::from(fill[index(c)][1] / fill[index(c)][0]).round() as usize)
                    % colors.len();
                let shade = ((i * 73_856_093) ^ (j * 19_349_663) ^ (k * 83_492_791)) % 1000;
                let color = palette::mix(colors[tag], Color32::BLACK, 0.12 * shade as f64 / 1000.0);
                let centre = 0.5 * (lo + hi);
                for axis in 0..3 {
                    for side in [0usize, 1] {
                        let edge = if side == 0 {
                            c[axis] == 0
                        } else {
                            c[axis] + 1 == dims[axis]
                        };
                        if size == 1.0 && beside[axis][side] == 1.0 && !edge {
                            continue;
                        }
                        let (b, d) = ((axis + 1) % 3, (axis + 2) % 3);
                        let corner = |u: usize, v: usize| {
                            let mut p = lo;
                            p[axis] = [lo, hi][side][axis];
                            p[b] = [lo, hi][u][b];
                            p[d] = [lo, hi][v][d];
                            p
                        };
                        canvas.quad(
                            [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)],
                            centre,
                            color,
                        );
                    }
                }
            }
        }
    }
}

/// Tray of `color` round sand in `x` by `z`: a thin floor and rims as high as `rim`, the side
/// at `z.0` left open when `cut`.
pub fn draw_tray(
    canvas: &mut Canvas,
    x: (f64, f64),
    z: (f64, f64),
    rim: f64,
    cut: bool,
    color: Color32,
) {
    let wall = 0.02 * (x.1 - x.0).min(3.0);
    let near = if cut { z.0 } else { z.0 - wall };
    let mut slab = |a: Vec3, b: Vec3| {
        let centre = Transform::from_translation((a + b) * 0.5);
        canvas.cuboid(centre, (b - a) * 0.5, color);
    };
    slab(Vec3::new(x.0, 0.0, near), Vec3::new(x.1, 0.05 * wall, z.1));
    for (from, to) in [(x.0 - wall, x.0), (x.1, x.1 + wall)] {
        slab(Vec3::new(from, 0.0, near), Vec3::new(to, rim, z.1 + wall));
    }
    slab(Vec3::new(x.0, 0.0, z.1), Vec3::new(x.1, rim, z.1 + wall));
    if !cut {
        slab(Vec3::new(x.0, 0.0, near), Vec3::new(x.1, rim, z.0));
    }
}

/// Darker sand that stands out from [`palette::SAND`], for bands and two-colour mixes.
pub const UMBER: Color32 = Color32::from_rgb(158, 84, 44);

fn hash(mut h: u32) -> u32 {
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

/// Undeformed grains on a jittered lattice at `spacing` in `[min, max]`, tagged by `tag`;
/// `None` leaves the seed out.
pub fn seeds(
    min: [f32; 3],
    max: [f32; 3],
    spacing: f32,
    tag: impl Fn(Vec3) -> Option<u32>,
) -> Vec<Particle> {
    let n: [u32; 3] = std::array::from_fn(|a| ((max[a] - min[a]) / spacing + 1e-3) as u32);
    let mut out = Vec::new();
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let c = [i, j, k];
                let h = hash(i.wrapping_mul(0x8da6_b343) ^ j.wrapping_mul(0xd816_3841) ^ hash(k));
                let position: [f32; 3] = std::array::from_fn(|a| {
                    let shift = ((h >> (8 * a)) & 0xff) as f32 / 255.0;
                    min[a] + (c[a] as f32 + shift) * spacing
                });
                let p = Vec3::new(
                    f64::from(position[0]),
                    f64::from(position[1]),
                    f64::from(position[2]),
                );
                if let Some(tag) = tag(p) {
                    out.push(Particle {
                        position,
                        velocity: [0.0; 3],
                        material: molla_granular::MaterialId(0),
                        tag,
                        id: 0,
                    });
                }
            }
        }
    }
    out
}

/// What of a grain bed is drawn, and from where.
#[derive(Clone, Copy)]
pub struct GrainView<'a> {
    pub eye: Vec3,
    pub colors: &'a [Color32],
    /// Domain faces `[axis, side]` backed by something opaque, where grains stay hidden.
    pub hidden: &'a [[usize; 2]],
    /// Opaque boxes, as pose and half extents: grains touching only them stay hidden as well.
    pub solid: &'a [(Transform, Vec3)],
    /// Draw the bed's mirror image in the plane z = 0 as well.
    pub mirror: bool,
}

impl Sand {
    pub fn draw_grains(&self, canvas: &mut Canvas, view: GrainView) {
        draw_grains(self.world.config(), &self.grains, canvas, view);
    }
}

/// Draw every grain within one grid cell of a free surface as a small shaded dome turned to the
/// eye.
fn draw_grains(cfg: &GranularConfig, grains: &[Particle], canvas: &mut Canvas, view: GrainView) {
    let per_cell = 1.0 / f64::from(cfg.cell_size);
    let radius = 0.74 * f64::from(cfg.particle_spacing());
    let min = cfg.domain_min.map(f64::from);
    let span: [f64; 3] =
        std::array::from_fn(|a| (f64::from(cfg.domain_max[a]) - min[a]) * per_cell);
    let dims = span.map(|n| n.ceil() as usize + 3);
    let last = span.map(|n| (n - 1e-3).floor() as usize + 1);
    let index = |c: [usize; 3]| (c[2] * dims[1] + c[1]) * dims[0] + c[0];
    let cells: Vec<u32> = grains
        .iter()
        .map(|g| {
            let c = std::array::from_fn(|a| {
                let at = (f64::from(g.position[a]) - min[a]) * per_cell;
                (at.max(0.0) as usize + 1).min(dims[a] - 2)
            });
            index(c) as u32
        })
        .collect();
    let mut count = vec![0u8; dims[0] * dims[1] * dims[2]];
    for &i in &cells {
        count[i as usize] = count[i as usize].saturating_add(1);
    }
    let mut buried: Vec<bool> = count.iter().map(|&n| n >= 3).collect();
    for k in 0..dims[2] {
        for j in 0..dims[1] {
            for i in 0..dims[0] {
                let c = [i, j, k];
                if let Some(a) = (0..3).find(|&a| c[a] == 0 || c[a] > last[a]) {
                    buried[index(c)] = view.hidden.contains(&[a, usize::from(c[a] > 0)]);
                }
            }
        }
    }
    let cell = f64::from(cfg.cell_size);
    for (pose, half) in view.solid {
        let half = *half + Vec3::splat(0.5 * cell);
        let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| pose.rotation * a);
        let span = |a: usize| (0..3).map(|b| axes[b][a].abs() * half[b]).sum::<f64>();
        let [i, j, k]: [std::ops::Range<usize>; 3] = std::array::from_fn(|a| {
            let at = |x: f64| ((x - min[a]) * per_cell).max(0.0) as usize + 1;
            let (low, high) = (pose.position[a] - span(a), pose.position[a] + span(a));
            at(low).min(dims[a])..(at(high) + 1).min(dims[a])
        });
        for (k, j) in k.flat_map(|k| j.clone().map(move |j| (k, j))) {
            for i in i.clone() {
                let c = [i, j, k];
                let p = std::array::from_fn(|a| min[a] + (c[a] as f64 - 0.5) * cell);
                let off = Vec3::from_array(p) - pose.position;
                buried[index(c)] |= (0..3).all(|a| off.dot(axes[a]).abs() <= half[a]);
            }
        }
    }
    for stride in [1, dims[0], dims[0] * dims[1]] {
        let filled = buried.clone();
        for i in stride..filled.len() - stride {
            buried[i] = filled[i - stride] & filled[i] & filled[i + stride];
        }
    }
    let sides = 1 + usize::from(view.mirror);
    let shown = cells.iter().filter(|&&i| !buried[i as usize]).count();
    canvas.triangles.reserve(5 * sides * shown);
    for (g, &i) in grains.iter().zip(&cells) {
        if buried[i as usize] {
            continue;
        }
        let h = hash(g.id.wrapping_add(0x9e37_79b9));
        let shade = f64::from(h & 0xff) / 255.0;
        let base = view.colors[g.tag as usize % view.colors.len()];
        let color = if shade > 0.93 {
            palette::mix(base, Color32::WHITE, 0.25)
        } else {
            palette::mix(base, Color32::BLACK, 0.34 * shade * shade)
        };
        let turn = f64::from((h >> 8) & 0xff) / 255.0 * std::f64::consts::TAU;
        let p = g.position.map(f64::from);
        for z in [p[2], -p[2]].into_iter().take(sides) {
            dome(
                canvas,
                Vec3::new(p[0], p[1], z),
                view.eye,
                radius,
                turn,
                color,
            );
        }
    }
}

/// Five-sided dome of `radius` at `p` with its top turned to `eye`, shaded as a sphere.
fn dome(canvas: &mut Canvas, p: Vec3, eye: Vec3, radius: f64, turn: f64, color: Color32) {
    let up = (eye - p).normalize_or(Vec3::Y);
    let u = up.cross(Vec3::Y).normalize_or(Vec3::X);
    let v = up.cross(u);
    let ring: [Vec3; 5] = std::array::from_fn(|i| {
        let (sin, cos) = (turn + std::f64::consts::TAU * i as f64 / 5.0).sin_cos();
        u * cos + v * sin
    });
    for i in 0..5 {
        let (a, b) = (ring[i], ring[(i + 1) % 5]);
        canvas.triangles.push(Triangle {
            p: [p + up * radius, p + a * radius, p + b * radius],
            color,
            material: 10.0,
            surface: Some(Surface {
                normals: [up, a * 0.94 + up * 0.34, b * 0.94 + up * 0.34],
                uv: [[0.0; 2]; 3],
            }),
        });
    }
}

/// Least-squares slope of `ys` against `xs`.
pub fn slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let sxy: f64 = xs.iter().zip(ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let sxx: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    sxy / sxx
}

/// Mean height of the surface of the grains `points` over the box `x` by `0..depth` (as
/// `[x, y, z]`, z measured into the box). In each column the surface is the lowest height at
/// which a cube of side `cube` holds less than half the solid fraction of the settled bed,
/// `number` grains per cubic metre.
pub fn surface_height(
    points: &[[f64; 3]],
    x: (f64, f64),
    depth: f64,
    cube: f64,
    number: f64,
) -> f64 {
    let nx = ((x.1 - x.0) / cube).round().max(1.0) as usize;
    let nz = (depth / cube).round().max(1.0) as usize;
    let (dx, dz) = ((x.1 - x.0) / nx as f64, depth / nz as f64);
    let mut columns = vec![Vec::new(); nx * nz];
    for &[px, y, z] in points.iter().filter(|p| (x.0..x.1).contains(&p[0])) {
        let i = (((px - x.0) / dx) as usize).min(nx - 1);
        let k = ((z / dz).max(0.0) as usize).min(nz - 1);
        columns[k * nx + i].push(y);
    }
    let step = 0.025 * cube;
    let tops = columns.iter_mut().map(|column| {
        column.sort_unstable_by(f64::total_cmp);
        let below = |y: f64| column.partition_point(|&q| q < y) as f64;
        (0..)
            .map(|n| f64::from(n) * step)
            .find(|y| {
                let (low, high) = ((y - 0.5 * cube).max(0.0), y + 0.5 * cube);
                below(high) - below(low) < 0.5 * number * dx * dz * (high - low)
            })
            .unwrap_or(0.0)
    });
    tops.sum::<f64>() / (nx * nz) as f64
}

/// Slope (deg) at which a deep layer shears along itself when its yield cone matches the
/// friction angle `phi` (deg) in triaxial compression: shear over pressure
/// `2 sqrt(3) sin(phi) / (3 - sin(phi))`.
pub fn cone_slope(phi: f64) -> f64 {
    let s = phi.to_radians().sin();
    (2.0 * 3f64.sqrt() * s / (3.0 - s)).atan().to_degrees()
}

/// Rigid pose about the z axis as the rotation of a granular collider.
pub fn about_z(angle: f64) -> [f32; 4] {
    let (s, c) = (0.5 * angle).sin_cos();
    [0.0, 0.0, s as f32, c as f32]
}

/// Highest grain of each `bin` wide column of `points` from `start` along `step` (+1 or -1) x.
pub fn heights(points: &[[f32; 3]], start: f32, step: f32, bin: f32, bins: usize) -> Vec<f32> {
    let mut top = vec![0.0f32; bins];
    for p in points {
        let i = (p[0] - start) * step / bin;
        if i >= 0.0 && (i as usize) < bins {
            top[i as usize] = top[i as usize].max(p[1]);
        }
    }
    top
}

#[cfg(test)]
mod tests {
    use super::*;
    use molla_math::Quat;

    #[test]
    fn cone_slope_stands_above_the_friction_angle() {
        assert!(cone_slope(0.0).abs() < 1e-12);
        assert!((cone_slope(33.0) - 37.53).abs() < 0.01);
    }

    /// Volume of the cubes drawn for one grain at height `y` above a full layer, from the
    /// divergence theorem over their faces.
    fn cube_volume(y: f32) -> f64 {
        let mut cfg = GranularConfig::new([0.0; 3], [0.1; 3]);
        cfg.cell_size = 0.02;
        let mut grains = seeds([0.0; 3], [0.1, 0.02, 0.1], 0.01, |_| Some(0));
        for n in 0..8 {
            let shift = |bit: u32| 0.045 + 0.01 * ((n >> bit) & 1) as f32;
            let position = [shift(0), y + 0.01 * ((n >> 1) & 1) as f32, shift(2)];
            grains.push(Particle {
                position,
                ..grains[0]
            });
        }
        let mut canvas = Canvas::default();
        draw_cubes(&cfg, &grains, &mut canvas, 0.02, &LAYERS);
        let part = |t: &Triangle| t.p[0].dot(t.p[1].cross(t.p[2])) / 6.0;
        canvas.triangles.iter().map(part).sum()
    }

    #[test]
    fn cubes_grow_and_shrink_smoothly_under_a_falling_clump() {
        let step = 0.0002;
        let volumes: Vec<f64> = (0..300)
            .map(|i| cube_volume(0.08 - step * i as f32))
            .collect();
        let cube = 0.02f64.powi(3);
        assert!(
            volumes[0] > 20.0 * cube && volumes[0] < 27.0 * cube,
            "{}",
            volumes[0] / cube
        );
        let jump = volumes
            .windows(2)
            .map(|v| (v[1] - v[0]).abs())
            .fold(0.0, f64::max);
        assert!(
            jump < 0.12 * cube,
            "{:.3} of a cube in one step",
            jump / cube
        );
    }

    #[test]
    fn grains_against_an_opaque_box_stay_hidden_and_the_others_show() {
        let mut cfg = GranularConfig::new([-0.3, 0.0, -0.3], [0.3, 0.4, 0.3]);
        cfg.cell_size = 0.02;
        let turn = Quat::from_rotation_z(0.04);
        let floor = Transform::new(Vec3::new(0.0, 0.1, 0.0), turn);
        let half = Vec3::new(0.2, 0.03, 0.2);
        let grains = seeds([-0.3, 0.0, -0.3], [0.3, 0.4, 0.3], 0.01, |p| {
            let q = floor.inverse_transform_point(p);
            (q.x.abs() < 0.19 && q.z.abs() < 0.19 && (0.031..0.15).contains(&q.y)).then_some(0)
        });
        let heights = |solid: &[(Transform, Vec3)]| -> Vec<f64> {
            let view = GrainView {
                eye: Vec3::new(0.0, 0.5, 2.0),
                colors: &LAYERS,
                hidden: &[],
                solid,
                mirror: false,
            };
            let mut canvas = Canvas::default();
            draw_grains(&cfg, &grains, &mut canvas, view);
            let domes = canvas
                .triangles
                .chunks(5)
                .map(|t| (t[0].p[1] + t[2].p[1]) * 0.5);
            domes
                .map(|p| floor.inverse_transform_point(p))
                .filter(|q| q.x.abs() < 0.13 && q.z.abs() < 0.13)
                .map(|q| q.y)
                .collect()
        };
        let (open, closed) = (heights(&[]), heights(&[(floor, half)]));
        let low = |h: &[f64]| h.iter().filter(|y| **y < 0.08).count();
        let high = |h: &[f64]| h.iter().filter(|y| **y >= 0.08).count();
        assert!(low(&open) > 1000, "{} grains on the floor", low(&open));
        assert_eq!(low(&closed), 0);
        assert!(high(&open) > 1000);
        assert_eq!(high(&closed), high(&open));
    }
    #[test]
    fn a_grain_turns_no_faster_than_the_eye() {
        let corners = |angle: f64| {
            let mut canvas = Canvas::default();
            let eye = Vec3::new(angle.cos() * 0.6, angle.sin(), angle.cos() * 0.8);
            dome(&mut canvas, Vec3::ZERO, eye, 1.0, 0.7, Color32::WHITE);
            canvas
                .triangles
                .iter()
                .flat_map(|t| t.p)
                .collect::<Vec<_>>()
        };
        for i in 0..140 {
            let angle = 0.01 * f64::from(i);
            let (a, b) = (corners(angle), corners(angle + 0.01));
            let moved = a.iter().zip(&b).map(|(a, b)| (*a - *b).length());
            let moved = moved.fold(0.0, f64::max);
            assert!(moved < 0.0101, "{moved} at {angle}");
        }
    }
    #[test]
    fn seeds_fill_the_chosen_part_of_a_box_at_the_lattice_density() {
        let half = |p: Vec3| (p.x < 0.1).then_some(3);
        let grains = seeds([0.0; 3], [0.2, 0.1, 0.1], 0.01, half);
        let error = grains.len() as f64 / 1000.0 - 1.0;
        assert!(error.abs() < 0.06, "{}", grains.len());
        assert!(grains.iter().all(|g| g.tag == 3 && g.position[0] < 0.1));
    }

    #[test]
    fn a_pit_is_read_from_its_grains_past_falling_ones() {
        let floor = |x: f64| 0.3 - 0.6 * (0.2 - (x - 0.5).abs()).max(0.0);
        let grains = |top: &dyn Fn(f64) -> f64| -> Vec<[f64; 3]> {
            seeds([0.0; 3], [1.0, 0.35, 0.4], 0.01, |p| {
                (p.y < top(p.x)).then_some(0)
            })
            .iter()
            .map(|g| g.position.map(f64::from))
            .collect()
        };
        let mut pit = grains(&floor);
        pit.extend((0..60).map(|i| [0.3 + 0.0066 * f64::from(i), 0.5, 0.2]));
        let mean = 0.3 - 0.6 * 0.2 * 0.2;
        for cube in [0.04, 0.05, 0.08] {
            let read = |points: &[[f64; 3]]| surface_height(points, (0.0, 1.0), 0.4, cube, 1e6);
            assert!((read(&grains(&|_| 0.3)) - 0.3).abs() < 2e-3);
            assert!((read(&pit) - mean).abs() < 2e-3, "{}", read(&pit));
        }
    }

    #[test]
    fn heights_read_a_flank_in_either_direction() {
        let points = [[0.05, 0.3, 0.0], [0.15, 0.2, 0.0], [-0.05, 0.1, 0.0]];
        assert_eq!(heights(&points, 0.0, 1.0, 0.1, 2), [0.3, 0.2]);
        assert_eq!(heights(&points, 0.0, -1.0, 0.1, 2), [0.1, 0.0]);
    }
}
