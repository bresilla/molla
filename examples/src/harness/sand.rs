//! Shared pieces of the sand scenes: a GPU granular world read back after each
//! frame, its grains drawn round or as cubes that grow with their filling, and grain energy.

use super::Result;
use super::look::{Canvas, palette};
use crate::render::studio::Grain;
use eframe::egui::Color32;
use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, Particle};
use molla_math::{Transform, Vec3};
use std::ops::Range;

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
            colors,
            hidden: &[[1, 0]],
            ..Default::default()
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

/// What of a grain bed is drawn, and how.
#[derive(Clone, Copy)]
pub struct GrainView<'a> {
    /// Colours picked by tag.
    pub colors: &'a [Color32],
    /// Domain faces `[axis, side]` backed by something opaque, where grains stay hidden.
    pub hidden: &'a [[usize; 2]],
    /// Opaque boxes, as pose and half extents: grains touching only them stay hidden as well.
    pub solid: &'a [(Transform, Vec3)],
    /// See-through boxes. The small grains of a `detail` above one stay out of both kinds.
    pub clear: &'a [(Transform, Vec3)],
    /// Round grains drawn for each simulated one, one to eight: they fill its share of the bed.
    pub detail: u32,
    /// Draw the bed's mirror image in the plane z = 0 as well.
    pub mirror: bool,
}

impl Default for GrainView<'_> {
    fn default() -> Self {
        Self {
            colors: &LAYERS,
            hidden: &[],
            solid: &[],
            clear: &[],
            detail: 1,
            mirror: false,
        }
    }
}

impl Sand {
    pub fn draw_grains(&self, canvas: &mut Canvas, view: GrainView) {
        draw_grains(self.world.config(), &self.grains, canvas, view);
    }
}

/// Share of the room around a grain that others fill, between which the small grains shrink to
/// nothing and the whole ones behind them grow. It is a half on a flat surface and one a cell
/// below it.
const DEEP: (f64, f64) = (0.75, 0.85);

/// Zero where small grains show, one where only whole ones are drawn.
fn depth(filled: f64) -> f64 {
    ((filled - DEEP.0) / (DEEP.1 - DEEP.0)).clamp(0.0, 1.0)
}

/// Draw every grain within one grid cell of a free surface as a small shaded dome turned to the
/// eye, or as several smaller ones.
fn draw_grains(cfg: &GranularConfig, grains: &[Particle], canvas: &mut Canvas, view: GrainView) {
    let cells = Cells::new(cfg);
    let homes: Vec<u32> = in_parts(grains, |part, out| {
        out.extend(part.iter().map(|g| cells.home(g.position) as u32));
    });
    let mut count = vec![0u8; cells.len()];
    for &i in &homes {
        count[i as usize] = count[i as usize].saturating_add(1);
    }
    let spacing = f64::from(cfg.particle_spacing());
    let split = (view.detail > 1).then(|| {
        let fill = cells.fill(&count, cfg.particles_per_axis, &view);
        Split {
            buried: cells.sunk(&fill),
            fill,
            walls: Wall::all(&view, spacing),
            cells: &cells,
            detail: view.detail.min(8),
            spacing,
        }
    });
    let buried = match &split {
        Some(_) => Vec::new(),
        None => cells.buried(&count, &view),
    };
    let numbered: Vec<(&Particle, u32)> = grains.iter().zip(homes).collect();
    let drawn = in_parts(&numbered, |part, out| {
        for &(g, home) in part {
            if buried.get(home as usize) == Some(&true) {
                continue;
            }
            let base = view.colors[g.tag as usize % view.colors.len()];
            let first = out.len();
            match &split {
                Some(split) => split.draw(g, base, out),
                None => {
                    let h = hash(g.id.wrapping_add(0x9e37_79b9));
                    out.push(grain(g.position.map(f64::from), 0.74 * spacing, h, 5, base));
                }
            }
            if view.mirror {
                for i in first..out.len() {
                    let mut twin = out[i];
                    twin.position[2] = -twin.position[2];
                    out.push(twin);
                }
            }
        }
    });
    canvas.grains.extend(drawn);
}

/// Run `work` on equal shares of `items` side by side and join what they give in order.
fn in_parts<T: Sync, R: Send>(items: &[T], work: impl Fn(&[T], &mut Vec<R>) + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let share = items.len().div_ceil(threads).max(4096);
    std::thread::scope(|scope| {
        let parts: Vec<_> = items
            .chunks(share)
            .map(|part| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    work(part, &mut out);
                    out
                })
            })
            .collect();
        let mut parts = parts.into_iter().map(|part| part.join().unwrap());
        let mut all = parts.next().unwrap_or_default();
        parts.for_each(|part| all.extend(part));
        all
    })
}

/// Round grain at `p` in a shade of `base` picked by the bits of `h`.
fn grain(p: [f64; 3], radius: f64, h: u32, sides: u32, base: Color32) -> Grain {
    let shade = f64::from(h & 0xff) / 255.0;
    let color = if shade > 0.93 {
        palette::mix(base, Color32::WHITE, 0.25)
    } else {
        palette::mix(base, Color32::BLACK, 0.34 * shade * shade)
    };
    Grain {
        position: p.map(|v| v as f32),
        radius: radius as f32,
        color: [color.r(), color.g(), color.b(), (h >> 8) as u8],
        sides,
    }
}

/// Grid cells of a bed with one empty cell around the domain.
struct Cells {
    min: [f64; 3],
    max: [f64; 3],
    cell: f64,
    dims: [usize; 3],
    /// Last cell of the domain on each axis.
    last: [usize; 3],
}

impl Cells {
    fn new(cfg: &GranularConfig) -> Self {
        let (min, max) = (cfg.domain_min.map(f64::from), cfg.domain_max.map(f64::from));
        let cell = f64::from(cfg.cell_size);
        let span: [f64; 3] = std::array::from_fn(|a| (max[a] - min[a]) / cell);
        Self {
            min,
            max,
            cell,
            dims: span.map(|n| n.ceil() as usize + 3),
            last: span.map(|n| (n - 1e-3).floor() as usize + 1),
        }
    }

    fn len(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    fn strides(&self) -> [usize; 3] {
        [1, self.dims[0], self.dims[0] * self.dims[1]]
    }

    fn index(&self, c: [usize; 3]) -> usize {
        (c[2] * self.dims[1] + c[1]) * self.dims[0] + c[0]
    }

    /// Cell that holds `p`.
    fn home(&self, p: [f32; 3]) -> usize {
        self.index(std::array::from_fn(|a| {
            let at = (f64::from(p[a]) - self.min[a]) / self.cell;
            (at.max(0.0) as usize + 1).min(self.dims[a] - 2)
        }))
    }

    /// Call `visit` with index and position of every cell whose point, at `shift` cells from its
    /// lower corner, may lie within `reach` of the box of half extents `half` at `pose`.
    fn around(
        &self,
        pose: &Transform,
        half: Vec3,
        reach: f64,
        shift: f64,
        mut visit: impl FnMut(usize, Vec3),
    ) {
        let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| pose.rotation * a);
        let [i, j, k]: [Range<usize>; 3] = std::array::from_fn(|a| {
            let span = (0..3).map(|b| axes[b][a].abs() * half[b]).sum::<f64>() + reach;
            let at = |x: f64| ((x - self.min[a]) / self.cell + 1.0 - shift).max(0.0);
            let (low, high) = (pose.position[a] - span, pose.position[a] + span);
            (at(low).ceil() as usize).min(self.dims[a])..(at(high) as usize + 1).min(self.dims[a])
        });
        for (k, j) in k.flat_map(|k| j.clone().map(move |j| (k, j))) {
            for i in i.clone() {
                let c = [i, j, k];
                let p =
                    std::array::from_fn(|a| self.min[a] + (c[a] as f64 - 1.0 + shift) * self.cell);
                visit(self.index(c), Vec3::from_array(p));
            }
        }
    }

    /// Set the cells around the domain: true behind the faces that something opaque backs.
    fn mark_outside(&self, buried: &mut [bool], view: &GrainView) {
        for k in 0..self.dims[2] {
            for j in 0..self.dims[1] {
                for i in 0..self.dims[0] {
                    let c = [i, j, k];
                    if let Some(a) = (0..3).find(|&a| c[a] == 0 || c[a] > self.last[a]) {
                        buried[self.index(c)] = view.hidden.contains(&[a, usize::from(c[a] > 0)]);
                    }
                }
            }
        }
    }

    /// Cells whose neighbours are all full of grains or behind something opaque.
    fn buried(&self, count: &[u8], view: &GrainView) -> Vec<bool> {
        let mut buried: Vec<bool> = count.iter().map(|&n| n >= 3).collect();
        let reach = Vec3::splat(0.5 * self.cell);
        for (pose, half) in view.solid {
            self.around(pose, *half + reach, 0.0, 0.5, |i, p| {
                let q = pose.inverse_transform_point(p);
                buried[i] |= (0..3).all(|a| q[a].abs() <= half[a] + reach[a]);
            });
        }
        self.mark_outside(&mut buried, view);
        self.inner(buried)
    }

    /// Those of the marked cells whose neighbours are all marked.
    fn inner(&self, mut marked: Vec<bool>) -> Vec<bool> {
        for stride in self.strides() {
            let all = marked.clone();
            for i in stride..all.len() - stride {
                marked[i] = all[i - stride] & all[i] & all[i + stride];
            }
        }
        marked
    }

    /// Cell corners at least a cell below every free surface.
    fn sunk(&self, fill: &[f32]) -> Vec<bool> {
        self.inner(fill.iter().map(|&f| f > 0.65).collect())
    }

    /// Share of the reachable room in the eight cells around each cell's lower corner that grains
    /// fill at the density of a settled bed; a cell packed tighter counts as full.
    fn fill(&self, count: &[u8], per_axis: u32, view: &GrainView) -> Vec<f32> {
        let full = per_axis.pow(3) as f32;
        let mut fill: Vec<f32> = count
            .iter()
            .map(|&n| (f32::from(n) / full).min(1.0) / 8.0)
            .collect();
        for stride in self.strides() {
            for i in (stride..fill.len()).rev() {
                fill[i] += fill[i - stride];
            }
        }
        let mut open = vec![1.0f32; fill.len()];
        let share = |from: f64, to: f64| {
            let h = self.cell;
            ((to.min(h) - from.max(-h)) / (2.0 * h)).clamp(0.0, 1.0)
        };
        for (pose, half) in view.solid {
            self.around(pose, *half, self.cell, 0.0, |i, p| {
                let q = pose.inverse_transform_point(p);
                let taken = (0..3).map(|a| share(-half[a] - q[a], half[a] - q[a]));
                open[i] *= 1.0 - taken.product::<f64>() as f32;
            });
        }
        let middle = std::array::from_fn(|a| 0.5 * (self.min[a] + self.max[a]));
        let middle = Transform::from_translation(Vec3::from_array(middle));
        for &[axis, side] in view.hidden {
            let mut half = Vec3::splat(1e3 * self.cell * self.dims.iter().sum::<usize>() as f64);
            half[axis] = self.cell;
            let mut slab = middle;
            slab.position[axis] = [self.min[axis] - self.cell, self.max[axis] + self.cell][side];
            self.around(&slab, half, self.cell, 0.0, |i, p| {
                let at = p[axis] - slab.position[axis];
                open[i] *= 1.0 - share(-self.cell - at, self.cell - at) as f32;
            });
        }
        for (fill, open) in fill.iter_mut().zip(open) {
            *fill = if open < 0.05 { 1.0 } else { *fill / open };
        }
        fill
    }

    /// Values of [`fill`](Self::fill) at `p`, between the corners of its cell.
    fn at(&self, fill: &[f32], p: Vec3) -> f64 {
        let at: [f64; 3] = std::array::from_fn(|a| {
            ((p[a] - self.min[a]) / self.cell + 1.0).clamp(0.0, self.dims[a] as f64 - 1.001)
        });
        let first = self.index(at.map(|x| x as usize));
        let strides = self.strides();
        (0..8)
            .map(|corner| {
                let (mut i, mut share) = (first, 1.0);
                for a in 0..3 {
                    let up = corner >> a & 1;
                    i += up * strides[a];
                    share *= [1.0 - at[a].fract(), at[a].fract()][up];
                }
                share * f64::from(fill[i])
            })
            .sum()
    }
}

/// Box that small grains stay out of, and the room around it where they may touch it.
struct Wall {
    pose: Transform,
    half: Vec3,
    opaque: bool,
    low: Vec3,
    high: Vec3,
}

impl Wall {
    fn all(view: &GrainView, reach: f64) -> Vec<Self> {
        let solid = view.solid.iter().map(|b| (b, true));
        solid
            .chain(view.clear.iter().map(|b| (b, false)))
            .map(|(&(pose, half), opaque)| {
                let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| (pose.rotation * a).abs());
                let span = axes[0] * half.x + axes[1] * half.y + axes[2] * half.z;
                let span = span + Vec3::splat(2.0 * reach);
                Self {
                    pose,
                    half,
                    opaque,
                    low: pose.position - span,
                    high: pose.position + span,
                }
            })
            .collect()
    }

    fn near(&self, p: Vec3) -> bool {
        (0..3).all(|a| (self.low[a]..self.high[a]).contains(&p[a]))
    }

    /// True for a ball at `p` that the box hides whole.
    fn hides(&self, p: Vec3, radius: f64) -> bool {
        let q = self.pose.inverse_transform_point(p);
        self.opaque && (0..3).all(|a| q[a].abs() < self.half[a] - radius)
    }

    /// Move a ball at `p` out of the box, to the nearest of the faces that `home` lies in
    /// front of, or the one it is least deep behind, as long as `room` holds the new place.
    fn keep_out(&self, p: Vec3, radius: f64, home: Vec3, room: impl Fn(Vec3) -> bool) -> Vec3 {
        let q = self.pose.inverse_transform_point(p);
        if (0..3).any(|a| q[a].abs() >= self.half[a] + radius) {
            return p;
        }
        let home = self.pose.inverse_transform_point(home);
        let face: [f64; 3] = std::array::from_fn(|a| (self.half[a] + radius).copysign(home[a]));
        let deep = |a: usize| (self.half[a] - home[a].abs()).max(0.0);
        let least = (0..3).map(deep).fold(f64::INFINITY, f64::min) + 1e-6;
        let way = |a: &usize| (face[*a] - q[*a]).abs();
        let at = |axis: usize| {
            let mut q = q;
            q[axis] = face[axis];
            self.pose.transform_point(q)
        };
        (0..3)
            .filter(|&a| deep(a) <= least && room(at(a)))
            .min_by(|a, b| way(a).total_cmp(&way(b)))
            .map_or(p, at)
    }
}

/// Corners of the outline of a small grain.
const SIDES: u32 = 12;

/// How each simulated grain is drawn as `detail` small ones.
struct Split<'a> {
    cells: &'a Cells,
    /// Cell corners around which nothing shows.
    buried: Vec<bool>,
    fill: Vec<f32>,
    walls: Vec<Wall>,
    detail: u32,
    spacing: f64,
}

impl Split<'_> {
    /// Eighths of a grain's share in the order they are filled: the first four lie farthest apart.
    const ORDER: [u32; 8] = [0, 3, 5, 6, 7, 4, 2, 1];

    /// Add the small grains of `g` that lie near a free surface, or `g` itself just below them.
    /// Places, sizes and shades follow from the number of `g` alone.
    fn draw(&self, g: &Particle, base: Color32, out: &mut Vec<Grain>) {
        let home = Vec3::from_array(g.position.map(f64::from));
        let half_cell = 0.5 * self.cells.cell as f32;
        if self.buried[self.cells.home(g.position.map(|x| x + half_cell))] {
            return;
        }
        let walls = || self.walls.iter().filter(|w| w.near(home));
        if walls().any(|w| w.hides(home, 0.74 * self.spacing)) {
            return;
        }
        let (min, max) = (self.cells.min, self.cells.max);
        let inside = |p: Vec3| (0..3).all(|a| (min[a]..max[a]).contains(&p[a]));
        let settle = |mut p: Vec3, radius: f64| {
            for a in 0..3 {
                p[a] = p[a].clamp(min[a] + radius, max[a] - radius);
            }
            (0..2).fold(p, |p, _| {
                walls().fold(p, |p, w| w.keep_out(p, radius, home, inside))
            })
        };
        let filled = self.cells.at(&self.fill, home);
        if filled > DEEP.0 {
            let radius = self.spacing * depth(filled);
            let shade = palette::mix(base, Color32::BLACK, 0.25);
            let p = settle(home, radius).to_array();
            out.push(grain(p, radius, hash(g.id), SIDES, shade));
        }
        if filled > DEEP.1 + 0.15 {
            return;
        }
        let half = 0.65 * self.spacing;
        let full = 0.74 * self.spacing / f64::from(self.detail).cbrt();
        let turn = hash(!g.id) & 7;
        for piece in Self::ORDER
            .into_iter()
            .take(self.detail as usize)
            .map(|i| i ^ turn)
        {
            let place = hash(g.id.wrapping_mul(0x8da6_b343) ^ hash(piece.wrapping_add(1)));
            let look = hash(place ^ 0x9e37_79b9);
            let radius = full * (0.85 + 0.3 * f64::from(look >> 24) / 255.0);
            let mut p = home;
            for a in 0..3 {
                let jitter = f64::from(place >> (8 * a) & 0xff) / 255.0 - 0.5;
                p[a] += (f64::from(piece >> a & 1) - 0.5 + 0.8 * jitter) * half;
            }
            p = settle(p, radius);
            let radius = radius * (1.0 - depth(self.cells.at(&self.fill, p)));
            if radius > 0.0 {
                out.push(grain(p.to_array(), radius, look, SIDES, base));
            }
        }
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
    use crate::render::draw::Triangle;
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
                solid,
                ..Default::default()
            };
            let mut canvas = Canvas::default();
            draw_grains(&cfg, &grains, &mut canvas, view);
            let places = canvas
                .grains
                .iter()
                .map(|g| Vec3::from_array(g.position.map(f64::from)));
            places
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

    /// Bed 0.12 m deep on an opaque floor against an opaque back wall, open in front and on top.
    fn bed() -> (GranularConfig, Vec<Particle>, [(Transform, Vec3); 2]) {
        let mut cfg = GranularConfig::new([-0.3, 0.0, -0.3], [0.3, 0.4, 0.3]);
        cfg.cell_size = 0.02;
        let at = |x, y, z| Transform::from_translation(Vec3::new(x, y, z));
        let walls = [
            (at(0.0, 0.05, 0.0), Vec3::new(0.3, 0.05, 0.3)),
            (at(0.0, 0.2, -0.25), Vec3::new(0.3, 0.2, 0.05)),
        ];
        let mut grains = seeds([-0.3, 0.1, -0.2], [0.3, 0.22, 0.2], 0.01, |_| Some(0));
        grains.iter_mut().zip(0..).for_each(|(g, id)| g.id = id);
        (cfg, grains, walls)
    }

    fn small(cfg: &GranularConfig, grains: &[Particle], solid: &[(Transform, Vec3)]) -> Vec<Grain> {
        let mut canvas = Canvas::default();
        let view = GrainView {
            solid,
            detail: 8,
            ..Default::default()
        };
        draw_grains(cfg, grains, &mut canvas, view);
        canvas.grains
    }

    /// Largest share of the squares of a face, half a grain wide, that no small grain covers.
    fn holes(drawn: &[Grain], across: [usize; 2], low: [f32; 2], high: [f32; 2]) -> f64 {
        let step = 0.0025;
        let n = [0, 1].map(|a| ((high[a] - low[a]) / step) as usize);
        let mut seen = vec![false; n[0] * n[1]];
        for g in drawn {
            let at = across.map(|a| g.position[a]);
            let near = |a: usize| {
                let to = |x: f32| (((x - low[a]) / step).max(0.0) as usize).min(n[a]);
                to(at[a] - g.radius)..to(at[a] + g.radius + step)
            };
            for (j, i) in near(1).flat_map(|j| near(0).map(move |i| (j, i))) {
                let d = [i, j].map(|v| (v as f32 + 0.5) * step);
                let off = (low[0] + d[0] - at[0]).hypot(low[1] + d[1] - at[1]);
                seen[j * n[0] + i] |= off < g.radius;
            }
        }
        seen.iter().filter(|s| !**s).count() as f64 / seen.len() as f64
    }

    #[test]
    fn small_grains_close_the_open_faces_and_leave_out_the_rest() {
        let (cfg, grains, walls) = bed();
        let drawn = small(&cfg, &grains, &walls);
        let top = holes(&drawn, [0, 2], [-0.28, -0.2], [0.28, 0.18]);
        let front = holes(&drawn, [0, 1], [-0.28, 0.1], [0.28, 0.2]);
        println!("{} drawn, open {top} on top, {front} in front", drawn.len());
        assert!(
            top < 2e-3 && front < 2e-3,
            "open {top} on top, {front} in front"
        );
        let inner = |g: &&Grain| g.position[0].abs() < 0.24 && g.position[2] < 0.14;
        let low = drawn
            .iter()
            .filter(inner)
            .filter(|g| g.position[1] < 0.17)
            .count();
        assert!(
            low * 100 < drawn.len(),
            "{low} of {} drawn inside",
            drawn.len()
        );
    }

    /// A bed half as dense again as it was seeded is covered by small grains, not by dark ones.
    #[test]
    fn a_tightly_packed_bed_keeps_its_small_grains_in_front() {
        let (cfg, mut grains, walls) = bed();
        let more = grains.iter().step_by(2).map(|g| Particle {
            position: [-g.position[0], g.position[1], -g.position[2]],
            ..*g
        });
        let more: Vec<_> = more.collect();
        grains.extend(more);
        let mut drawn = small(&cfg, &grains, &walls);
        drawn.retain(|g| g.radius < 0.005);
        let front = holes(&drawn, [0, 1], [-0.28, 0.1], [0.28, 0.2]);
        assert!(front < 0.02, "open {front} in front");
    }

    #[test]
    fn small_grains_stay_out_of_boxes_and_go_with_their_grain() {
        let (cfg, mut grains, walls) = bed();
        for g in small(&cfg, &grains, &walls) {
            let [_, y, z] = g.position;
            assert!(
                y - g.radius > 0.1 - 1e-5 && z - g.radius > -0.2 - 1e-5,
                "{g:?}"
            );
        }
        let one = [grains.swap_remove(1000)];
        let sunk = one.map(|g| Particle {
            position: [0.0, 0.05, 0.285],
            ..g
        });
        assert_eq!(small(&cfg, &sunk, &walls), []);
        let before = small(&cfg, &one, &[]);
        assert_eq!(before.len(), 8);
        let moved = one.map(|g| Particle {
            position: g.position.map(|v| v + 0.03125),
            ..g
        });
        for (a, b) in before.iter().zip(small(&cfg, &moved, &[])) {
            assert_eq!((a.color, a.radius), (b.color, b.radius));
            assert!((0..3).all(|i| (b.position[i] - a.position[i] - 0.03125).abs() < 1e-6));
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
