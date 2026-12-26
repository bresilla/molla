//! Shared pieces of the sand scenes: a GPU granular world read back after each
//! frame, its grains drawn as the exposed faces of a voxel grid, and grain energy.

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

    /// Draw the grains as voxels of `cell` holding at least two grains, coloured
    /// by the mean tag into `colors`.
    pub fn draw(&self, canvas: &mut Canvas, cell: f64, colors: &[Color32]) {
        let cfg = self.world.config();
        let min = cfg.domain_min.map(f64::from);
        let dims: [usize; 3] = std::array::from_fn(|a| {
            ((f64::from(cfg.domain_max[a]) - min[a]) / cell).ceil() as usize + 1
        });
        let index = |c: [usize; 3]| (c[2] * dims[1] + c[1]) * dims[0] + c[0];
        let mut count = vec![0u32; dims[0] * dims[1] * dims[2]];
        let mut tags = vec![0u32; count.len()];
        for g in &self.grains {
            let c: [f64; 3] = std::array::from_fn(|a| (f64::from(g.position[a]) - min[a]) / cell);
            if c.iter().zip(&dims).all(|(&x, &d)| x >= 0.0 && x < d as f64) {
                let i = index(c.map(|x| x as usize));
                count[i] += 1;
                tags[i] += g.tag;
            }
        }
        let filled = |c: [isize; 3]| {
            c.iter()
                .zip(&dims)
                .all(|(&x, &d)| x >= 0 && (x as usize) < d)
                && count[index(c.map(|x| x as usize))] >= 2
        };
        for k in 0..dims[2] {
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    let c = [i, j, k];
                    let n = count[index(c)];
                    if n < 2 {
                        continue;
                    }
                    let tag = ((f64::from(tags[index(c)]) / f64::from(n)).round() as usize)
                        % colors.len();
                    let shade = ((i * 73_856_093) ^ (j * 19_349_663) ^ (k * 83_492_791)) % 1000;
                    let color =
                        palette::mix(colors[tag], Color32::BLACK, 0.12 * shade as f64 / 1000.0);
                    let lo = Vec3::new(
                        min[0] + i as f64 * cell,
                        min[1] + j as f64 * cell,
                        min[2] + k as f64 * cell,
                    );
                    let centre = lo + Vec3::splat(0.5 * cell);
                    for axis in 0..3 {
                        for side in [0usize, 1] {
                            let mut next = c.map(|x| x as isize);
                            next[axis] += if side == 1 { 1 } else { -1 };
                            if filled(next) {
                                continue;
                            }
                            let (b, d) = ((axis + 1) % 3, (axis + 2) % 3);
                            let corner = |u: usize, v: usize| {
                                let mut p = lo;
                                p[axis] += side as f64 * cell;
                                p[b] += u as f64 * cell;
                                p[d] += v as f64 * cell;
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
    /// Draw the bed's mirror image in the plane z = 0 as well.
    pub mirror: bool,
}

impl Sand {
    /// Draw every grain within one grid cell of a free surface as a small shaded dome turned
    /// to the eye.
    pub fn draw_grains(&self, canvas: &mut Canvas, view: GrainView) {
        let cfg = self.world.config();
        let cell = f64::from(cfg.cell_size);
        let radius = 0.74 * f64::from(cfg.particle_spacing());
        let min = cfg.domain_min.map(f64::from);
        let dims: [usize; 3] = std::array::from_fn(|a| {
            ((f64::from(cfg.domain_max[a]) - min[a]) / cell).ceil() as usize + 1
        });
        let index = |c: [usize; 3]| (c[2] * dims[1] + c[1]) * dims[0] + c[0];
        let cell_of = |p: [f32; 3]| -> [usize; 3] {
            std::array::from_fn(|a| {
                (((f64::from(p[a]) - min[a]) / cell).max(0.0) as usize).min(dims[a] - 1)
            })
        };
        let mut count = vec![0u8; dims[0] * dims[1] * dims[2]];
        for g in &self.grains {
            let n = &mut count[index(cell_of(g.position))];
            *n = n.saturating_add(1);
        }
        let last = std::array::from_fn::<usize, 3, _>(|a| {
            ((f64::from(cfg.domain_max[a]) - min[a]) / cell - 1e-3).floor() as usize
        });
        let filled = |c: [isize; 3]| {
            for a in 0..3 {
                let side = usize::from(c[a] > 0);
                if c[a] < 0 || c[a] as usize > last[a] {
                    return view.hidden.contains(&[a, side]);
                }
            }
            count[index(c.map(|x| x as usize))] >= 3
        };
        let mut open = vec![false; count.len()];
        for k in 0..dims[2] {
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    let c = [i, j, k];
                    if count[index(c)] > 0 {
                        open[index(c)] = (0..27).any(|n| {
                            let step = [n % 3, (n / 3) % 3, n / 9];
                            !filled(std::array::from_fn(|a| c[a] as isize + step[a] - 1))
                        });
                    }
                }
            }
        }
        for g in &self.grains {
            if !open[index(cell_of(g.position))] {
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
            for z in [p[2], -p[2]].into_iter().take(1 + usize::from(view.mirror)) {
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
}

/// Five-sided dome of `radius` at `p` with its top turned to `eye`, shaded as a sphere.
fn dome(canvas: &mut Canvas, p: Vec3, eye: Vec3, radius: f64, turn: f64, color: Color32) {
    let up = (eye - p).normalize_or(Vec3::Y);
    let helper = if up.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let u = up.cross(helper).normalize();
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

    #[test]
    fn cone_slope_stands_above_the_friction_angle() {
        assert!(cone_slope(0.0).abs() < 1e-12);
        assert!((cone_slope(33.0) - 37.53).abs() < 0.01);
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
