//! Shared pieces of the sand scenes: a GPU granular world read back after each
//! frame, its grains drawn as the exposed faces of a voxel grid, and grain energy.

use super::Result;
use super::look::{Canvas, palette};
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

/// Least-squares slope of `ys` against `xs`.
pub fn slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let sxy: f64 = xs.iter().zip(ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let sxx: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    sxy / sxx
}
