//! Shared pieces of the sand scenes: a GPU granular world read back after each
//! frame, its grains drawn round, and grain energy.

use super::Result;
use super::look::{Canvas, palette};
use crate::render::studio::Grain;
use eframe::egui::Color32;
use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, Particle};
use molla_math::{Transform, Vec3};
use std::ops::Range;

/// Ivory and orange-brown sand for alternating layers, by tag.
pub const LAYERS: [Color32; 2] = [
    Color32::from_rgb(250, 236, 198),
    Color32::from_rgb(196, 136, 90),
];

/// Two shades of dry sand that lies beside damp sand, and two of the damp one.
pub const DRY: [Color32; 2] = [LAYERS[0], Color32::from_rgb(224, 194, 148)];
pub const DAMP: [Color32; 2] = [
    Color32::from_rgb(172, 124, 80),
    Color32::from_rgb(138, 95, 58),
];

/// A granular world and the grains of its last frame.
pub struct Sand {
    pub world: GranularWorld,
    pub grains: Vec<Particle>,
    scatter: Scatter,
}

impl Sand {
    pub fn new(config: GranularConfig, material: GranularMaterial) -> Result<Self> {
        let engine = super::gpu::cached(molla_granular::engine()?)?;
        Ok(Self::of(GranularWorld::new(&engine, config, material)?))
    }

    /// The sand of a `world` that exists already.
    pub fn of(world: GranularWorld) -> Self {
        Self {
            world,
            grains: Vec::new(),
            scatter: Scatter::default(),
        }
    }

    /// Advance one frame and read the grains back.
    pub fn step(&mut self, dt: f64) -> Result<()> {
        self.world.step(dt as f32)?;
        self.read_after(dt)
    }

    /// Read the grains back `dt` after the last reading and follow those that fly.
    pub fn read_after(&mut self, dt: f64) -> Result<()> {
        self.read()?;
        let gravity = Vec3::from_array(self.world.config().gravity.map(f64::from));
        self.scatter.follow(&self.grains, gravity, dt);
        Ok(())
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
}

/// Extra speed of a small grain in free flight, at most, as a share of the speed it was thrown with.
const EXTRA: f64 = 0.10;
/// Time after which a held grain counts as landed (s).
const LANDED: f64 = 0.03;
/// Time in which the small grains of one that hit something early gather, down to 1 / e (s).
const GATHER: f64 = 0.03;

/// Follows the flights of the grains, in which the small ones drawn for each drift apart: every one
/// has a velocity a little of its own and so flies a parabola of its own. They come together again
/// before the height of the throw is reached, so that nothing thrown hangs over the ground.
#[derive(Default)]
struct Scatter {
    flights: Vec<Flight>,
    /// Extra way of the fastest small grain of each since it was thrown (m), by number.
    apart: Vec<f32>,
}

#[derive(Clone, Copy, Default)]
struct Flight {
    velocity: Vec3,
    /// Speed (m/s) and height (m) at the throw.
    thrown: f64,
    from: f64,
    held: f64,
}

impl Scatter {
    /// Compare the velocities with those `dt` ago: a grain flies when only `gravity` changed its own.
    fn follow(&mut self, grains: &[Particle], gravity: Vec3, dt: f64) {
        let fall = gravity * dt;
        let pull = gravity.length();
        let up = -gravity / pull.max(1e-9);
        for g in grains {
            let i = g.id as usize;
            let velocity = Vec3::from_array(g.velocity.map(f64::from));
            if i >= self.flights.len() {
                self.flights.resize(
                    i + 1,
                    Flight {
                        held: LANDED,
                        ..Flight::default()
                    },
                );
                self.apart.resize(i + 1, 0.0);
            }
            let flight = &mut self.flights[i];
            let off = (velocity - flight.velocity - fall).length();
            let height = Vec3::from_array(g.position.map(f64::from)).dot(up);
            if off < 0.3 * fall.length() + 0.01 * velocity.length() {
                if flight.held >= LANDED {
                    flight.thrown = velocity.length();
                    flight.from = height;
                }
                flight.held = 0.0;
                let extra = EXTRA * flight.thrown;
                let left = time_above(height - flight.from, velocity.dot(up), pull);
                let most = 2.0 * extra * left;
                self.apart[i] = (f64::from(self.apart[i]) + extra * dt).min(most) as f32;
            } else {
                flight.held += dt;
                self.apart[i] *= (-dt / GATHER).exp() as f32;
            }
            flight.velocity = velocity;
        }
    }
}

/// Time until a grain `height` over the place of its throw and rising at `climb` falls back to it (s).
fn time_above(height: f64, climb: f64, gravity: f64) -> f64 {
    if gravity < 1e-9 {
        return f64::INFINITY;
    }
    let square = climb * climb + 2.0 * gravity * height;
    if square < 0.0 {
        return 0.0;
    }
    ((climb + square.sqrt()) / gravity).max(0.0)
}

/// Extra way of one small grain as a share of the most, from the bits of `h`.
fn own_way(h: u32) -> Vec3 {
    let h = hash(h ^ 0x5bd1_e995);
    let part = |i: u32| f64::from(h >> (10 * i) & 0x3ff) / 1023.0;
    let (up, turn) = (2.0 * part(0) - 1.0, std::f64::consts::TAU * part(1));
    let flat = (1.0 - up * up).sqrt();
    Vec3::new(flat * turn.cos(), up, flat * turn.sin()) * part(2).cbrt()
}

/// One in thin air, zero on and in a bed, by the share of the room around a grain that is taken.
fn airy(crowd: f64) -> f64 {
    ((0.4 - crowd) / 0.25).clamp(0.0, 1.0)
}

/// Tray of `color` round sand in `x` by `z`: a thin floor and rims as high as `rim`, the side
/// at `z.0` left open when `cut`. The floor then ends just inside the sand.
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
    let floor = if cut { z.0 + 0.5 * wall } else { near };
    slab(Vec3::new(x.0, 0.0, floor), Vec3::new(x.1, 0.05 * wall, z.1));
    for (from, to) in [(x.0 - wall, x.0), (x.1, x.1 + wall)] {
        slab(Vec3::new(from, 0.0, near), Vec3::new(to, rim, z.1 + wall));
    }
    slab(Vec3::new(x.0, 0.0, z.1), Vec3::new(x.1, rim, z.1 + wall));
    if !cut {
        slab(Vec3::new(x.0, 0.0, near), Vec3::new(x.1, rim, z.0));
    }
}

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
                        variation: 0,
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
    /// See-through boxes. Grains stay out of both kinds.
    pub clear: &'a [(Transform, Vec3)],
    /// Round grains drawn for each simulated one, one to eight: they fill its share of the bed.
    pub detail: u32,
    /// Draw the bed's mirror image in the plane z = 0 as well.
    pub mirror: bool,
    /// How far the small grains of each simulated one have flown apart (m), by its number.
    pub apart: &'a [f32],
}

impl Default for GrainView<'_> {
    fn default() -> Self {
        Self {
            colors: &LAYERS,
            hidden: &[],
            solid: &[],
            clear: &[],
            detail: 8,
            mirror: false,
            apart: &[],
        }
    }
}

impl Sand {
    pub fn draw_grains(&self, canvas: &mut Canvas, view: GrainView) {
        let view = GrainView {
            apart: &self.scatter.apart,
            ..view
        };
        draw_grains(self.world.config(), &self.grains, canvas, view);
    }

    /// Draw the grains and `others` that do not move as one bed.
    pub fn draw_with(&self, others: Vec<Particle>, canvas: &mut Canvas, view: GrainView) {
        let view = GrainView {
            apart: &self.scatter.apart,
            ..view
        };
        let mut all = others;
        all.extend_from_slice(&self.grains);
        draw_grains(self.world.config(), &all, canvas, view);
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

/// How much farther apart than in a settled bed the small grains of a simulated one lie where
/// `filled` of the room around it is taken: more the looser it is, up to single ones in free fall.
fn spread(filled: f64) -> f64 {
    (0.25 / filled.max(1e-3)).powf(0.45).clamp(1.0, 3.4)
}

/// Draw every grain within one grid cell of a free surface as `detail` round
/// ones, and whole grains behind them that close the gaps.
fn draw_grains(cfg: &GranularConfig, grains: &[Particle], canvas: &mut Canvas, view: GrainView) {
    let cells = Cells::new(cfg);
    let homes: Vec<u32> = in_parts(grains, 4096, |part, out| {
        out.extend(part.iter().map(|g| cells.home(g.position) as u32));
    });
    let mut count = vec![0u8; cells.len()];
    for &i in &homes {
        count[i as usize] = count[i as usize].saturating_add(1);
    }
    let spacing = f64::from(cfg.particle_spacing());
    let (fill, crowd) = cells.fill(&count, cfg.particles_per_cell(), &view);
    let split = Split {
        buried: cells.sunk(&fill),
        fill,
        crowd,
        backed: view.hidden,
        walls: Wall::all(&view, spacing),
        cells: &cells,
        detail: view.detail.clamp(1, 8),
        apart: view.apart,
        spacing,
    };
    let drawn = in_parts(grains, 4096, |part, out| {
        for g in part {
            let base = view.colors[g.tag as usize % view.colors.len()];
            let first = out.len();
            split.draw(g, base, out);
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

/// Threads one drawing may take.
pub(super) fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(8))
}

/// Run `work` on equal shares of `items`, of `least` items or more, side by side and join what they
/// give in order.
pub(super) fn in_parts<T: Sync, R: Send>(
    items: &[T],
    least: usize,
    work: impl Fn(&[T], &mut Vec<R>) + Sync,
) -> Vec<R> {
    let share = items.len().div_ceil(threads()).max(least);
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
fn grain(p: [f64; 3], radius: f64, h: u32, base: Color32) -> Grain {
    let shade = f64::from(h & 0xff) / 255.0;
    let color = palette::mix(base, Color32::BLACK, 0.12 * shade);
    Grain {
        position: p.map(|v| v as f32),
        radius: radius as f32,
        color: [color.r(), color.g(), color.b(), (h >> 8) as u8],
        sides: SIDES,
    }
}

/// Grid cells of a bed with one empty cell around the domain.
struct Cells {
    min: [f64; 3],
    max: [f64; 3],
    cell: f64,
    dims: [usize; 3],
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
    /// The second list counts the room as at least half of the eight cells, so that a lone grain on
    /// a box stays lone.
    fn fill(&self, count: &[u8], full: f32, view: &GrainView) -> (Vec<f32>, Vec<f32>) {
        let mut open = vec![1.0f32; count.len()];
        let share = |from: f64, to: f64| {
            let h = 0.5 * self.cell;
            ((to.min(h) - from.max(-h)) / self.cell).clamp(0.0, 1.0)
        };
        for (pose, half) in view.solid {
            self.around(pose, *half, self.cell, 0.5, |i, p| {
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
            self.around(&slab, half, self.cell, 0.5, |i, p| {
                let at = p[axis] - slab.position[axis];
                open[i] *= 1.0 - share(-self.cell - at, self.cell - at) as f32;
            });
        }
        let mut fill: Vec<f32> = count
            .iter()
            .zip(&open)
            .map(|(&n, open)| (f32::from(n) / full).min(*open))
            .collect();
        for stride in self.strides() {
            for i in (stride..fill.len()).rev() {
                fill[i] += fill[i - stride];
                open[i] += open[i - stride];
            }
        }
        let crowd = fill
            .iter()
            .zip(&open)
            .map(|(fill, open)| fill / open.max(4.0))
            .collect();
        for (fill, open) in fill.iter_mut().zip(open) {
            *fill = if open < 0.4 { 1.0 } else { *fill / open };
        }
        (fill, crowd)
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

    /// Distance from the nearest face of the box to `p`, negative inside, and that face's normal.
    fn face(&self, p: Vec3) -> (f64, Vec3) {
        let q = self.pose.inverse_transform_point(p);
        let gaps: [f64; 3] = std::array::from_fn(|a| q[a].abs() - self.half[a]);
        let axis = (1..3).fold(0, |b, a| if gaps[a] > gaps[b] { a } else { b });
        let normal = self.pose.rotation * [Vec3::X, Vec3::Y, Vec3::Z][axis];
        (gaps[axis], normal * q[axis].signum())
    }

    /// `offset` from `home` with its part along the nearest face cut to the gap in between, or to
    /// that part of `tight` where it is more.
    fn cut(&self, offset: Vec3, tight: Vec3, home: Vec3) -> Vec3 {
        let (gap, normal) = self.face(home);
        let along = offset.dot(normal);
        let most = gap.max(tight.dot(normal).abs());
        offset - normal * (along - along.clamp(-most, most))
    }
}

/// Corners of the outline of a grain.
const SIDES: u32 = 12;

/// How each simulated grain is drawn as `detail` small ones.
struct Split<'a> {
    cells: &'a Cells,
    /// Cell corners around which nothing shows.
    buried: Vec<bool>,
    fill: Vec<f32>,
    /// The same, but low for a lone grain that lies on a box as well.
    crowd: Vec<f32>,
    /// Domain faces with something opaque behind them. A thin layer on one gets grains sunk into it.
    backed: &'a [[usize; 2]],
    walls: Vec<Wall>,
    detail: u32,
    apart: &'a [f32],
    spacing: f64,
}

impl Split<'_> {
    /// Eighths of a grain's share in the order they are filled: the first four lie farthest apart.
    const ORDER: [u32; 8] = [0, 3, 5, 6, 7, 4, 2, 1];

    /// Add the small grains of `g` that lie near a free surface, and whole ones behind them.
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
        let shade = palette::mix(base, Color32::BLACK, 0.2);
        let mut behind = |p: Vec3, radius| out.push(grain(p.to_array(), radius, hash(g.id), shade));
        let room = depth(filled);
        // A thin layer lies on something opaque and has little above it.
        let little = |normal: Vec3| {
            let above = home + normal * self.cells.cell;
            self.cells.at(&self.fill, above) < 0.6
        };
        let on_box = walls().filter(|w| w.opaque).any(|w| {
            let (gap, normal) = w.face(home);
            gap < self.spacing && little(normal)
        });
        let on_face = self.backed.iter().any(|&[axis, side]| {
            let mut normal = Vec3::ZERO;
            normal[axis] = 1.0 - 2.0 * side as f64;
            (home[axis] - [min, max][side][axis]).abs() < self.spacing && little(normal)
        });
        if room > 0.0 {
            let radius = self.spacing * room * if on_box { 0.5 } else { 1.0 };
            behind(settle(home, radius), radius);
        }
        for &[axis, side] in self.backed {
            let face = [min, max][side][axis];
            if room < 1.0 && (home[axis] - face).abs() < self.spacing {
                let mut p = home;
                p[axis] += (face - home[axis]).signum() * 0.5 * self.spacing;
                let layer = ((filled - 0.15) / 0.15).clamp(0.0, 1.0);
                if layer > 0.0 {
                    behind(p, 0.8 * self.spacing * layer);
                }
            }
        }
        if filled > DEEP.1 + 0.14 {
            return;
        }
        let half = if self.detail > 1 { 0.65 } else { 0.0 } * self.spacing;
        let crowd = self.cells.at(&self.crowd, home);
        let mut loose = spread(crowd);
        if on_box || on_face {
            loose = loose.max((0.6 / crowd.max(1e-3)).powf(0.7)).min(3.4);
        }
        let flown = self.apart.get(g.id as usize).map_or(0.0, |d| f64::from(*d));
        let flown = flown * airy(crowd);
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
            let tight = Vec3::from_array(std::array::from_fn(|a| {
                let jitter = f64::from(place >> (8 * a) & 0xff) / 255.0 - 0.5;
                (f64::from(piece >> a & 1) - 0.5 + 0.8 * jitter) * half
            }));
            // Thrown apart, each small one flies out by its own amount.
            let apart = ((loose - 1.0) / 1.2).clamp(0.0, 1.0);
            let own = f64::from(hash(look) >> 24) / 255.0;
            let mut offset = tight * loose * (1.0 + 1.4 * apart * own) + own_way(look) * flown;
            for a in 0..3 {
                let gap = (home[a] - min[a]).min(max[a] - home[a]);
                let most = gap.max(tight[a].abs());
                offset[a] = offset[a].clamp(-most, most);
            }
            let offset = walls().fold(offset, |offset, w| w.cut(offset, tight, home));
            let p = settle(home + offset, radius);
            let radius = radius * (1.0 - depth(self.cells.at(&self.fill, p)));
            if radius > 0.0 {
                out.push(grain(p.to_array(), radius, look, base));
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

/// Whether a wall made of `parts` pushes sand at `at` towards `out`, as seen by a grid node there.
#[cfg(test)]
pub fn holds(parts: &[molla_granular::Collider], at: [f32; 3], out: [f32; 3]) -> bool {
    parts.iter().any(|c| {
        let (d, n) = c.distance(at.into());
        d <= 0.0 && n.dot(out.into()) > 0.5
    })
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

    #[test]
    fn small_grains_of_a_thrown_one_fly_their_own_parabolas() {
        let mut cfg = GranularConfig::new([-1.0, 0.0, -1.0], [3.0, 3.0, 1.0]);
        cfg.cell_size = 0.02;
        let (gravity, start) = (Vec3::NEG_Y * 1.62, Vec3::new(2.0, 1.5, 0.0));
        let dt = 1.0 / 120.0;
        let at = |t: f64| Particle {
            position: (Vec3::new(-0.5, 0.5, 0.0) + start * t + gravity * (0.5 * t * t))
                .as_vec3()
                .to_array(),
            velocity: (start + gravity * t).as_vec3().to_array(),
            material: molla_granular::MaterialId(0),
            tag: 0,
            id: 3,
            variation: 0,
        };
        let mut scatter = Scatter::default();
        let mut frames = Vec::new();
        for i in 0..=120 {
            let grains = [at(f64::from(i) * dt)];
            scatter.follow(&grains, gravity, dt);
            let mut canvas = Canvas::default();
            let view = GrainView {
                apart: &scatter.apart,
                ..Default::default()
            };
            draw_grains(&cfg, &grains, &mut canvas, view);
            let places: Vec<Vec3> = canvas
                .grains
                .iter()
                .map(|g| Vec3::from_array(g.position.map(f64::from)))
                .collect();
            assert_eq!(places.len(), 8);
            frames.push(places);
        }
        for piece in 0..8 {
            let p = |i: usize| frames[i][piece];
            let bend = (p(120) - p(70) * 2.0 + p(20)) / (50.0 * dt).powi(2);
            assert!((bend - gravity).length() < 1e-3, "{bend}");
        }
        let nearest = |frame: &[Vec3]| {
            let near = (0..8).map(|i| {
                (0..8)
                    .filter(|j| *j != i)
                    .map(|j| frame[i].distance(frame[j]))
                    .fold(f64::INFINITY, f64::min)
            });
            near.sum::<f64>() / 8.0
        };
        assert!(nearest(&frames[120]) > 3.0 * nearest(&frames[2]));
    }

    #[test]
    fn grains_at_rest_or_pushed_do_not_drift() {
        let mut scatter = Scatter::default();
        let mut grain = Particle {
            position: [0.0; 3],
            velocity: [0.0; 3],
            material: molla_granular::MaterialId(0),
            tag: 0,
            id: 0,
            variation: 0,
        };
        let gravity = Vec3::NEG_Y * 9.81;
        for i in 0..60 {
            scatter.follow(&[grain], gravity, 0.01);
            grain.velocity[0] = 0.3 * (i / 30) as f32 * i as f32;
        }
        assert_eq!(scatter.apart, [0.0]);
    }

    /// Thrown from the ground, once back to it and once into a wall half way.
    #[test]
    fn small_grains_are_together_again_when_their_grain_lands() {
        let gravity = Vec3::NEG_Y * 1.62;
        let dt = 1.0 / 120.0;
        for flight in [1.6 / 0.81, 0.8 / 0.81] {
            let mut scatter = Scatter::default();
            let mut grain = Particle {
                position: [0.0; 3],
                velocity: [0.0; 3],
                material: molla_granular::MaterialId(0),
                tag: 0,
                id: 0,
                variation: 0,
            };
            let (mut most, mut before) = (0.0_f32, 0.0);
            let frames = (flight / dt) as usize;
            for i in 0..=frames {
                let t = i as f64 * dt;
                grain.position = [(3.0 * t) as f32, (1.6 * t - 0.81 * t * t) as f32, 0.0];
                grain.velocity = [3.0, (1.6 - 1.62 * t) as f32, 0.0];
                scatter.follow(&[grain], gravity, dt);
                before = scatter.apart[0];
                most = most.max(before);
            }
            assert!(most > 0.3, "{most}");
            if flight > 1.5 {
                assert!(before < 0.01, "{before} m apart at the landing");
            }
            grain.velocity = [0.0; 3];
            for _ in 0..18 {
                scatter.follow(&[grain], gravity, dt);
                assert!(scatter.apart[0] <= before);
                before = scatter.apart[0];
            }
            assert!(before < 0.004, "{before} m apart 0.15 s after it");
        }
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
        let few = low(&closed);
        assert!(20 * few < low(&open), "{few} of {} on the box", low(&open));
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

    fn small(
        cfg: &GranularConfig,
        grains: &[Particle],
        solid: &[(Transform, Vec3)],
        detail: u32,
    ) -> Vec<Grain> {
        let mut canvas = Canvas::default();
        let view = GrainView {
            solid,
            detail,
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
        for detail in [1, 2, 4, 8] {
            let drawn = small(&cfg, &grains, &walls, detail);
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
        let mut drawn = small(&cfg, &grains, &walls, 8);
        drawn.retain(|g| g.radius < 0.005);
        let front = holes(&drawn, [0, 1], [-0.28, 0.1], [0.28, 0.2]);
        assert!(front < 0.02, "open {front} in front");
    }

    /// A thin layer pressed onto a floor between two cell corners is all small grains.
    #[test]
    fn a_thin_packed_layer_on_a_floor_keeps_its_small_grains() {
        let (cfg, _, mut walls) = bed();
        walls[0].0.position.y += 0.008;
        let mut grains = Vec::new();
        for turn in [1.0, -1.0] {
            grains.extend(
                seeds([-0.2, 0.108, -0.18], [0.2, 0.12, 0.18], 0.01, |_| Some(0))
                    .into_iter()
                    .map(|g| Particle {
                        position: [turn * g.position[0], g.position[1], turn * g.position[2]],
                        ..g
                    }),
            );
        }
        let drawn = small(&cfg, &grains, &walls, 8);
        let whole = drawn.iter().filter(|g| g.radius > 0.005).count();
        assert!(whole * 100 < grains.len(), "{whole} of {}", grains.len());
    }

    /// Share of `drawn` that touch another one.
    fn touching(drawn: &[Grain]) -> f64 {
        let touch = |a: &Grain, b: &Grain| {
            let d: f32 = (0..3)
                .map(|i| (a.position[i] - b.position[i]).powi(2))
                .sum();
            d.sqrt() < a.radius + b.radius
        };
        let all = drawn.iter().enumerate();
        let hit = all.filter(|(i, a)| {
            let mut others = drawn.iter().enumerate();
            others.any(|(j, b)| *i != j && touch(a, b))
        });
        hit.count() as f64 / drawn.len() as f64
    }

    /// Lone grains in the air show as single small ones. On a floor they lie spread out on it.
    #[test]
    fn loose_grains_fall_apart_into_single_ones() {
        let (cfg, _, walls) = bed();
        let lone = |y: f32| -> Vec<Particle> {
            (0..36)
                .map(|id| Particle {
                    position: [
                        -0.25 + 0.1 * (id % 6) as f32,
                        y,
                        -0.15 + 0.08 * (id / 6) as f32,
                    ],
                    velocity: [0.0; 3],
                    material: molla_granular::MaterialId(0),
                    tag: 0,
                    id,
                    variation: 0,
                })
                .collect()
        };
        let air = small(&cfg, &lone(0.25), &walls, 8);
        assert_eq!(air.len(), 36 * 8);
        assert!(touching(&air) < 0.15, "{} touch", touching(&air));
        let laid = small(&cfg, &lone(0.105), &walls, 8);
        assert!(
            touching(&laid) < 0.4,
            "{} touch on the floor",
            touching(&laid)
        );
        for g in laid {
            assert!((0.1..0.112).contains(&g.position[1]), "{g:?}");
        }
    }

    #[test]
    fn small_grains_stay_out_of_boxes_and_go_with_their_grain() {
        let (cfg, mut grains, walls) = bed();
        for g in small(&cfg, &grains, &walls, 8) {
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
        assert_eq!(small(&cfg, &sunk, &walls, 8), []);
        let before = small(&cfg, &one, &[], 8);
        assert_eq!(before.len(), 8);
        let moved = one.map(|g| Particle {
            position: g.position.map(|v| v + 0.03125),
            ..g
        });
        for (a, b) in before.iter().zip(small(&cfg, &moved, &[], 8)) {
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
