//! Shared pieces of the water scenes: the averaged-sphere surface over SPH particles, an
//! open-fronted glass tank, its rigid slabs and the lattice that fills it.

use super::Result;
use super::checks::Check;
use super::look::{Canvas, UNIT_SPHERE, palette};
use super::rigid;
use super::sand::{in_parts, threads};
use crate::render::draw::{Surface, Triangle};
use eframe::egui::Color32;
use molla_compute::Engine;
use molla_geometry::{SdfGrid, marching_cubes};
use molla_math::dense3::eig3_sym;
use molla_math::{Mat3, Transform, Vec3};
use molla_sim::runtime::{BodyHandle, ColliderDesc, ColliderGeometry};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::sph::{DfsphSettings, PressureSolver};
use molla_solvers::sph_scene::SphRigidBody;
use molla_solvers::{SphConfig, SphSimulation};

pub const WATER: Color32 = Color32::from_rgb(38, 112, 150);
pub const FOAM: Color32 = Color32::from_rgb(226, 238, 242);
/// Water less than about a particle thick, which hardly darkens what is behind it.
const CLEAR: Color32 = Color32::from_rgb(128, 184, 208);
const WATER_MATERIAL: f32 = 17.0;
/// Mesh cell of the surface (spacings).
const MESH: f64 = 0.7;
/// Crowding, the kernel weight of the others within two spacings, over which a particle starts to
/// count in the averaged spheres. A film one particle thick has 2.2, deep water 4.2.
const DENSE: [f64; 2] = [0.4, 1.5];
/// Crowding over which the patches of thin water fade out.
const THIN: [f64; 2] = [2.4, 3.0];
/// Distance at which particles of a thin sheet or stream still join (spacings).
const SIGHT: f64 = 3.0;
/// Weight of the others within [`SIGHT`] from which a particle is no longer a drop: one other
/// 2.5 spacings away.
const JOINED: f64 = 0.03;
/// Half thickness of a patch (spacings), largest ratio of its axes, and the part of its radius at
/// which a patch on its own ends.
const THICK: f64 = 1.5;
const STRETCH: f64 = 2.5;
const EDGE: f64 = 0.45;
/// Variance added to all axes of a patch, and offset along the motion of one at [`FAST`] or more.
const ROUND: f64 = 0.12;
const RUN: f64 = 1.3;
const FAST: f64 = 2.0;
/// Way that a patch moves to the middle of its neighbours.
const SMOOTH: f64 = 0.5;
/// Spread of the neighbours across a sheet or stream (spacings) up to which it is clear, and from
/// which it is as dark as deep water.
const DEPTH: [f64; 2] = [0.2, 0.6];
/// Mean radius of the largest drop (spacings), the smallest over the largest, the speeds at which
/// drops are round and at which they are longest (m/s), and their length over their width then.
const DROP: f64 = 0.5;
const LEAST_DROP: f64 = 0.5;
const DROP_SPEED: [f64; 2] = [0.4, 4.0];
const LONG: f64 = 2.5;
/// Spreads the sizes of drops evenly over their numbers.
const GOLDEN: f64 = 0.618_033_988_749_895;

/// Farthest that the surface of thin water moves inwards to draw no more water than there is
/// (spacings).
const SHRINK: f64 = 0.22;
/// Particles in a block two spacings wide from which it is full. At rest it holds 8.
const FULL: usize = 7;
/// Distance to the surface past which a node counts as dry (spacings).
const FAR: f64 = 1.3;
/// Cells along a side of the cubes the surface is meshed in.
const BRICK: usize = 8;
/// Part of the smoothing that water one particle thick is spared, as it would vanish.
const KEEP: f64 = 0.7;
/// Radius of the averaged spheres (spacings).
const SPHERE: f64 = 0.5;
/// Foam taken off clear water, and how far its colour goes to [`CLEAR`].
const DULL: f64 = 0.6;
const PALE: f64 = 0.8;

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

/// Particles sorted into cells one spacing wide; lengths in spacings.
struct Neighbours {
    dims: [usize; 3],
    start: Vec<usize>,
    order: Vec<usize>,
    points: Vec<Vec3>,
}

impl Neighbours {
    fn new(look: &Look, positions: &[[f32; 3]]) -> Self {
        let scaled = |p: Vec3| (p - look.min) / look.spacing;
        let dims = scaled(look.max)
            .to_array()
            .map(|t| t.ceil().max(1.0) as usize);
        let points: Vec<Vec3> = positions.iter().map(|&p| scaled(point(p))).collect();
        let cells: Vec<usize> = points
            .iter()
            .map(|&p| {
                let [x, y, z] = Self::cell(dims, p);
                x + dims[0] * (y + dims[1] * z)
            })
            .collect();
        let mut start = vec![0; dims[0] * dims[1] * dims[2] + 1];
        cells.iter().for_each(|&c| start[c + 1] += 1);
        for c in 1..start.len() {
            start[c] += start[c - 1];
        }
        let mut next = start.clone();
        let mut order = vec![0; points.len()];
        for (i, &c) in cells.iter().enumerate() {
            order[next[c]] = i;
            next[c] += 1;
        }
        Self {
            dims,
            start,
            points: order.iter().map(|&i| points[i]).collect(),
            order,
        }
    }

    fn cell(dims: [usize; 3], p: Vec3) -> [usize; 3] {
        let p = p.to_array();
        std::array::from_fn(|a| (p[a].max(0.0) as usize).min(dims[a] - 1))
    }

    /// Blocks two spacings wide with water on all sides, at least a block away from the surface,
    /// and which particles lie in them.
    fn deep(&self) -> (Vec<[usize; 3]>, Vec<bool>) {
        let size = self.dims.map(|n| n.div_ceil(2));
        let at = |b: [usize; 3]| b[0] + size[0] * (b[1] + size[1] * b[2]);
        let block = |p: Vec3| Self::cell(self.dims, p).map(|c| c / 2);
        let mut count = vec![0; size[0] * size[1] * size[2]];
        self.points.iter().for_each(|&p| count[at(block(p))] += 1);
        let mut inside = vec![false; count.len()];
        let mut blocks = Vec::new();
        for z in 1..size[2].saturating_sub(1) {
            for y in 1..size[1].saturating_sub(1) {
                for x in 1..size[0].saturating_sub(1) {
                    let around = |k: usize| [x + k % 3 - 1, y + k / 3 % 3 - 1, z + k / 9 - 1];
                    if (0..27).all(|k| count[at(around(k))] >= FULL) {
                        inside[at([x, y, z])] = true;
                        blocks.push([x, y, z]);
                    }
                }
            }
        }
        let particles = self.points.iter().map(|&p| inside[at(block(p))]).collect();
        (blocks, particles)
    }

    /// Call `visit` with the particles at most `radius` from `p` and their kernel weights, until
    /// these add up to `enough`. Returns the sum.
    fn each(&self, p: Vec3, radius: f64, enough: f64, mut visit: impl FnMut(Vec3, f64)) -> f64 {
        let mut total = 0.0;
        let at = Self::cell(self.dims, p);
        let reach = radius.ceil() as usize;
        let first = at.map(|c| c.saturating_sub(reach));
        let last: [usize; 3] = std::array::from_fn(|a| (at[a] + reach).min(self.dims[a] - 1));
        for z in first[2]..=last[2] {
            for y in first[1]..=last[1] {
                let row = self.dims[0] * (y + self.dims[1] * z);
                for &other in
                    &self.points[self.start[row + first[0]]..self.start[row + last[0] + 1]]
                {
                    let q = (other - p).length_squared() / (radius * radius);
                    if q < 1.0 {
                        let w = (1.0 - q).powi(3);
                        total += w;
                        visit(other, w);
                    }
                }
                if total >= enough {
                    return total;
                }
            }
        }
        total
    }
}

/// Water around one particle: an ellipsoid stretched along the sheet or stream its neighbours form
/// (Yu and Turk 2010, anisotropic kernels), or the plain ball of the averaged spheres.
struct Splat {
    centre: Vec3,
    /// Takes an offset to the unit ball the ellipsoid came from.
    to_ball: Mat3,
    /// Half size of the box around the ellipsoid.
    reach: Vec3,
    /// What it adds to the [`Sums`] of a node at its centre.
    adds: Sums,
}

/// Kernel sums at a node: weight and weighted centre of dense water, weight of thin water, then
/// speed and clearness weighted by both. The last one marks deep water.
type Sums = [f32; 8];

impl Splat {
    /// Add to the nodes in `sums`, the planes of `nodes` from z = `first` on, and to their `wet`
    /// rows.
    fn add(&self, nodes: &Nodes, first: usize, sums: &mut [Sums], wet: &mut [[usize; 2]]) {
        let [nx, ny, _] = nodes.dims;
        let [_, ys, zs] = nodes.within(self.centre, self.reach);
        let step = self.to_ball.col(0) * nodes.cell;
        let bend = step.length_squared();
        for z in zs.start.max(first)..zs.end.min(first + wet.len() / ny) {
            for y in ys.clone() {
                let start = self.to_ball * (nodes.at(0, y, z) - self.centre);
                let middle = -start.dot(step) / bend;
                let room = middle * middle - (start.length_squared() - 1.0) / bend;
                if room <= 0.0 {
                    continue;
                }
                let xs = (middle - room.sqrt()).ceil().max(0.0) as usize
                    ..((middle + room.sqrt()).floor() + 1.0).clamp(0.0, nx as f64) as usize;
                if xs.is_empty() {
                    continue;
                }
                let row = y + ny * (z - first);
                wet[row] = [wet[row][0].min(xs.start), wet[row][1].max(xs.end)];
                for x in xs {
                    let away = x as f64 - middle;
                    let w = (bend * (room - away * away)) as f32;
                    let w = w * w * w;
                    let node = &mut sums[nx * row + x];
                    node.iter_mut()
                        .zip(&self.adds)
                        .for_each(|(s, a)| *s += w * a);
                }
            }
        }
    }
}

/// Particles sorted by how the water around them is drawn.
#[derive(Default)]
struct Parts {
    dense: Vec<Splat>,
    thin: Vec<Splat>,
    /// Particles alone in the air and the share of a drop each one shows.
    drops: Vec<(usize, f64)>,
}

fn parts(look: &Look, positions: &[[f32; 3]], velocities: &[[f32; 3]]) -> (Parts, Vec<[usize; 3]>) {
    let near = Neighbours::new(look, positions);
    let (deep, inside) = near.deep();
    let radius = 2.0 * look.spacing;
    let ball = Mat3::IDENTITY * (1.0 / radius);
    let all: Vec<usize> = (0..positions.len()).filter(|&k| !inside[k]).collect();
    let shares = in_parts(&all, 1024, |share, out: &mut Vec<Parts>| {
        let mut parts = Parts::default();
        for &k in share {
            let (i, p) = (near.order[k], near.points[k]);
            let (at, motion) = (point(positions[i]), point(velocities[i]));
            let speed = motion.length();
            let crowd = near.each(p, 2.0, 1.0 + THIN[1], |_, _| {}) - 1.0;
            let dense = ramp(crowd, DENSE);
            if dense > 0.0 {
                let adds = [1.0, at.x, at.y, at.z, 0.0, speed, 0.0, 0.0];
                parts.dense.push(Splat {
                    centre: at,
                    to_ball: ball,
                    reach: Vec3::splat(radius),
                    adds: adds.map(|a| (a * dense) as f32),
                });
            }
            let thin = 1.0 - ramp(crowd, THIN);
            if thin <= 0.0 {
                continue;
            }
            let (mut mean, mut spread) = (Vec3::ZERO, Mat3::ZERO);
            let total = near.each(p, SIGHT, f64::INFINITY, |other, w| {
                let d = other - p;
                mean += d * w;
                spread += Mat3::from_cols(d * d.x, d * d.y, d * d.z) * w;
            });
            let joined = ((total - 1.0) / JOINED).clamp(0.0, 1.0);
            if joined < 1.0 {
                parts.drops.push((i, 1.0 - joined));
            }
            if joined <= 0.0 {
                continue;
            }
            mean /= total;
            let outer = |v: Vec3| Mat3::from_cols(v * v.x, v * v.y, v * v.z);
            let along = motion.normalize_or_zero() * RUN * (speed / FAST).min(1.0);
            let around = spread * (1.0 / total) - outer(mean);
            let across = eig3_sym(around).0.min_element().max(0.0).sqrt();
            let (variance, axes) = eig3_sym(around + outer(along));
            let size = variance.to_array().map(|v| (v.max(0.0) + ROUND).sqrt());
            let least = size.iter().copied().fold(f64::INFINITY, f64::min);
            let half = size.map(|s| look.spacing * THICK * (s / least).min(STRETCH));
            let [a, b, c] = [0, 1, 2].map(|k| axes.col(k));
            let shrink = Mat3::from_cols(a / half[0], b / half[1], c / half[2]);
            let (u, v, w) = (a * half[0], b * half[1], c * half[2]);
            let clear = 1.0 - ramp(across, DEPTH);
            let adds = [0.0, 0.0, 0.0, 0.0, 1.0, speed, clear, 0.0];
            parts.thin.push(Splat {
                centre: at + mean * SMOOTH * look.spacing,
                to_ball: shrink.transpose(),
                reach: (u * u + v * v + w * w).powf(0.5),
                adds: adds.map(|a| (a * thin * joined) as f32),
            });
        }
        out.push(parts);
    });
    let mut parts = Parts::default();
    for share in shares {
        parts.dense.extend(share.dense);
        parts.thin.extend(share.thin);
        parts.drops.extend(share.drops);
    }
    (parts, deep)
}

fn ramp(x: f64, [low, high]: [f64; 2]) -> f64 {
    ((x - low) / (high - low)).clamp(0.0, 1.0)
}

/// How far the surface of thin water moves inwards for the drawn volume to match `own`, at most
/// `limit`. `depths` holds the distance to the surface at every node that thin water reaches,
/// without and with that water, and `rest` the volume drawn elsewhere.
fn shrink(depths: &[[f64; 2]], rest: f64, own: f64, cell: f64, limit: f64) -> f64 {
    let drawn = |shift: f64| {
        let parts = depths.iter().map(|&[a, b]| filled(a.min(b + shift), cell));
        rest + parts.sum::<f64>()
    };
    let (mut low, mut high) = (0.0, limit);
    if drawn(low) <= own {
        return low;
    }
    for _ in 0..7 {
        let middle = 0.5 * (low + high);
        if drawn(middle) > own {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// Volume of the water in the cube of side `cell` around a node at distance `d` from the surface.
fn filled(d: f64, cell: f64) -> f64 {
    (0.5 - d / cell).clamp(0.0, 1.0) * cell.powi(3)
}

struct Nodes {
    origin: Vec3,
    cell: f64,
    dims: [usize; 3],
}

impl Nodes {
    fn at(&self, x: usize, y: usize, z: usize) -> Vec3 {
        self.origin + Vec3::new(x as f64, y as f64, z as f64) * self.cell
    }

    /// Nodes in the box `reach` around `p`, as ranges per axis.
    fn within(&self, p: Vec3, reach: Vec3) -> [std::ops::Range<usize>; 3] {
        let [low, high] =
            [p - reach, p + reach].map(|p| ((p - self.origin) / self.cell).to_array());
        std::array::from_fn(|a| {
            let end = (high[a].floor() + 1.0).clamp(0.0, self.dims[a] as f64) as usize;
            (low[a].ceil().max(0.0) as usize).min(end)..end
        })
    }
}

/// Nodes that water reaches: for every row along x of a grid, the first one and the one past the
/// last.
struct Wet {
    dims: [usize; 3],
    rows: Vec<[usize; 2]>,
}

impl Wet {
    /// The same with one more node on every side, short of the outermost nodes of the grid.
    fn grown(&self) -> Self {
        let [nx, ny, nz] = self.dims;
        let mut rows = vec![[usize::MAX, 0]; self.rows.len()];
        for z in 1..nz - 1 {
            for y in 1..ny - 1 {
                let row = y + ny * z;
                for near in [row, row - 1, row + 1, row - ny, row + ny] {
                    let [first, past] = self.rows[near];
                    if first < past {
                        let [low, high] = rows[row];
                        rows[row] = [
                            low.min(first.saturating_sub(1).max(1)),
                            high.max((past + 1).min(nx - 1)),
                        ];
                    }
                }
            }
        }
        Self {
            dims: self.dims,
            rows,
        }
    }

    /// Indices of the wet nodes of every row with water.
    fn each(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        let rows = self.rows.iter().enumerate().filter(|(_, r)| r[0] < r[1]);
        rows.map(|(k, r)| k * self.dims[0] + r[0]..k * self.dims[0] + r[1])
    }

    /// One pass of the weights 1, 2, 1 along every axis over the wet nodes.
    fn blur(&self, shown: &mut Vec<Shown>) {
        let [nx, ny, nz] = self.dims;
        let deck = nz.div_ceil(threads());
        let mut other = vec![[0.0; 4]; shown.len()];
        for stride in [1, nx, nx * ny] {
            std::thread::scope(|scope| {
                let decks = other
                    .chunks_mut(nx * ny * deck)
                    .zip(self.rows.chunks(ny * deck));
                for (k, (out, rows)) in decks.enumerate() {
                    let shown = &shown[..];
                    scope.spawn(move || {
                        let first = nx * ny * deck * k;
                        for (row, &[from, past]) in rows.iter().enumerate() {
                            for i in nx * row + from.min(past)..nx * row + past {
                                let [a, b, c] = [first + i - stride, first + i, first + i + stride]
                                    .map(|i| shown[i]);
                                out[i] = std::array::from_fn(|k| 0.25 * (a[k] + 2.0 * b[k] + c[k]));
                            }
                        }
                    });
                }
            });
            std::mem::swap(shown, &mut other);
        }
    }
}

/// What the water shows at a node: how much nearer to the surface than [`FAR`] it is, past which
/// it counts from inside, then its mean speed and clearness.
type Shown = [f32; 4];

/// The water on a grid.
struct Shape {
    nodes: Nodes,
    wet: Wet,
    shown: Vec<Shown>,
    /// [`FAR`] in metres.
    far: f64,
}

impl Shape {
    /// Averaged spheres of Zhu and Bridson where water is dense, joined with the stretched kernels
    /// of thin water. Empty past the plane z = `cut`.
    fn new(look: &Look, cut: f64, parts: &Parts, deep: &[[usize; 3]], count: usize) -> Self {
        let cell = MESH * look.spacing;
        let span = (look.max - look.min).to_array();
        let nodes = Nodes {
            origin: look.min - Vec3::splat(3.0 * cell),
            cell,
            dims: span.map(|t| ((t + 6.0 * cell) / cell).ceil() as usize + 1),
        };
        let [nx, ny, nz] = nodes.dims;
        let mut wet = Wet {
            dims: nodes.dims,
            rows: vec![[usize::MAX, 0]; ny * nz],
        };
        let mut sums: Vec<Sums> = vec![[0.0; 8]; nx * ny * nz];
        let deck = nz.div_ceil(threads());
        std::thread::scope(|scope| {
            let decks = sums.chunks_mut(nx * ny * deck);
            for (k, (sums, rows)) in decks.zip(wet.rows.chunks_mut(ny * deck)).enumerate() {
                let nodes = &nodes;
                scope.spawn(move || {
                    let all = parts.dense.iter().chain(&parts.thin);
                    all.for_each(|splat| splat.add(nodes, k * deck, sums, rows));
                });
            }
        });
        for block in deep {
            let middle = Vec3::from_array(block.map(|b| 2.0 * b as f64 + 1.0));
            let reach = Vec3::splat(2.0 * look.spacing);
            let [xs, ys, zs] = nodes.within(look.min + middle * look.spacing, reach);
            for z in zs {
                for y in ys.clone() {
                    let row = y + ny * z;
                    let [first, past] = wet.rows[row];
                    wet.rows[row] = [first.min(xs.start), past.max(xs.end)];
                    sums[nx * row + xs.start..nx * row + xs.end]
                        .iter_mut()
                        .for_each(|s| s[7] = 1.0);
                }
            }
        }
        let far = FAR * look.spacing;
        let sphere = SPHERE * look.spacing;
        let mut shown: Vec<Shown> = vec![[0.0; 4]; sums.len()];
        let (mut depths, mut places, mut rest) = (Vec::new(), Vec::new(), 0.0);
        for i in wet.each().flatten() {
            let [dense, x, y, z, thin, speed, clear, inside] = sums[i].map(f64::from);
            let mut depth = if inside > 0.0 { -sphere } else { far };
            if dense > 0.0 {
                let node = nodes.at(i % nx, i / nx % ny, i / (nx * ny));
                depth = depth.min((node - Vec3::new(x, y, z) / dense).length() - sphere);
            }
            if thin > 0.0 {
                let level = (1.0 - EDGE * EDGE - thin.cbrt()) / (2.0 * EDGE);
                depths.push([depth, level * THICK * look.spacing]);
                places.push(i);
            } else {
                rest += filled(depth, cell);
            }
            let total = (dense + thin).max(f64::MIN_POSITIVE);
            shown[i] = [far - depth, speed / total, clear / total, 0.0].map(|v| v as f32);
        }
        let own = count as f64 * look.spacing.powi(3);
        let shift = shrink(&depths, rest, own, cell, SHRINK * look.spacing);
        // Thin water ends at the box the particles stay in, as dense water does by itself.
        for (&i, [_, thin]) in places.iter().zip(&depths) {
            let node = nodes.at(i % nx, i / nx % ny, i / (nx * ny));
            let outside = (look.min - node).max(node - look.max).max_element();
            shown[i][0] = shown[i][0].max((far - (thin + shift).max(outside)) as f32);
        }
        let wet = wet.grown();
        let sharp: Vec<[f32; 2]> = places.iter().map(|&i| [shown[i][0], shown[i][2]]).collect();
        wet.blur(&mut shown);
        for (&i, [near, clear]) in places.iter().zip(sharp) {
            let blurred = shown[i][0];
            shown[i][0] += (near - blurred) * clear * KEEP as f32;
        }
        if cut.is_finite() {
            for i in wet.each().flatten() {
                let past = nodes.origin.z + (i / (nx * ny)) as f64 * cell - cut;
                shown[i][0] = shown[i][0].min((far - past) as f32);
            }
        }
        Self {
            nodes,
            wet,
            shown,
            far,
        }
    }

    /// The surface as triangles facing outwards, coloured by `tint` from speed and clearness.
    fn mesh(&self, tint: impl Fn(f64, f64) -> Color32 + Sync) -> Vec<Triangle> {
        let bricks = self.nodes.dims.map(|n| (n - 1).div_ceil(BRICK));
        let all: Vec<[usize; 3]> = (0..bricks[0] * bricks[1] * bricks[2])
            .map(|k| {
                [
                    k % bricks[0],
                    k / bricks[0] % bricks[1],
                    k / bricks[0] / bricks[1],
                ]
            })
            .collect();
        in_parts(&all, 64, |share, out| {
            for grid in share.iter().filter_map(|&brick| self.brick(brick)) {
                let mesh = marching_cubes(&grid, 0.0);
                for t in &mesh.indices {
                    let p = t.map(|k| mesh.vertices[k as usize]);
                    let seen = p.map(|p| self.vertex(p));
                    let n = seen.map(|(n, _)| n);
                    let mean =
                        |k: usize| seen.iter().map(|(_, s)| f64::from(s[k])).sum::<f64>() / 3.0;
                    let facing = (p[1] - p[0]).cross(p[2] - p[0]).dot(n[0] + n[1] + n[2]) >= 0.0;
                    let turn = |v: [Vec3; 3]| if facing { v } else { [v[0], v[2], v[1]] };
                    out.push(Triangle {
                        p: turn(p),
                        color: tint(mean(1), mean(2)),
                        material: WATER_MATERIAL,
                        surface: Some(Surface {
                            normals: turn(n),
                            uv: [[0.0; 2]; 3],
                        }),
                    });
                }
            }
        })
    }

    /// Distances to the surface in the cube of [`BRICK`] cells at `brick`, if it passes through.
    fn brick(&self, brick: [usize; 3]) -> Option<SdfGrid> {
        let [nx, ny, _] = self.nodes.dims;
        let low = brick.map(|b| b * BRICK);
        let size: [usize; 3] =
            std::array::from_fn(|a| (BRICK + 1).min(self.nodes.dims[a] - low[a]));
        let rows = || {
            (low[2]..low[2] + size[2])
                .flat_map(move |z| (low[1]..low[1] + size[1]).map(move |y| y + ny * z))
        };
        let meets = |row: usize| {
            let [first, past] = self.wet.rows[row];
            first < past && first < low[0] + size[0] && past > low[0]
        };
        if !rows().any(meets) {
            return None;
        }
        let far = self.far as f32;
        let data: Vec<f64> = rows()
            .flat_map(|row| &self.shown[nx * row + low[0]..nx * row + low[0] + size[0]])
            .map(|shown| f64::from(far - shown[0]))
            .collect();
        let inside = data.iter().filter(|&&d| d < 0.0).count();
        (inside > 0 && inside < data.len()).then(|| SdfGrid {
            nx: size[0] as u32,
            ny: size[1] as u32,
            nz: size[2] as u32,
            origin: self.nodes.at(low[0], low[1], low[2]),
            cell_size: self.nodes.cell,
            data,
        })
    }

    /// Outward direction at `p`, a point on an edge between two nodes, and what it shows.
    fn vertex(&self, p: Vec3) -> (Vec3, Shown) {
        let dims = self.nodes.dims;
        let g = ((p - self.nodes.origin) / self.nodes.cell).to_array();
        let low: [usize; 3] = std::array::from_fn(|a| ((g[a] + 1e-6) as usize).min(dims[a] - 1));
        let part: [f64; 3] = std::array::from_fn(|a| (g[a] - low[a] as f64).max(0.0));
        let strides = [1, dims[0], dims[0] * dims[1]];
        let along = (0..3)
            .max_by(|&a, &b| part[a].total_cmp(&part[b]))
            .unwrap_or(0);
        let start = low[0] + strides[1] * low[1] + strides[2] * low[2];
        let end = start
            + if low[along] + 1 < dims[along] {
                strides[along]
            } else {
                0
            };
        let fall = |i: usize| {
            Vec3::from_array(strides.map(|s| {
                f64::from(self.shown[i.saturating_sub(s)][0])
                    - f64::from(self.shown[(i + s).min(self.shown.len() - 1)][0])
            }))
        };
        let t = part[along];
        let shown = std::array::from_fn(|k| {
            let [a, b] = [start, end].map(|i| self.shown[i][k]);
            a + (b - a) * t as f32
        });
        (fall(start).lerp(fall(end), t).normalize_or(Vec3::Y), shown)
    }
}

/// Draw the water surface over the particles, whitened where it moves fast, and particles alone in
/// the air as small drops stretched along their motion.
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
    let (parts, deep) = parts(look, positions, velocities);
    let shape = Shape::new(look, cut, &parts, &deep, positions.len());
    let [calm, white] = look.foam;
    canvas.triangles.extend(shape.mesh(|speed, clear| {
        let foam = ramp(speed, [calm, white]) * (1.0 - DULL * clear);
        let water = palette::mix(WATER, CLEAR, PALE * clear);
        palette::mix(water, FOAM, foam * foam)
    }));
    for &(i, share) in &parts.drops {
        let centre = point(positions[i]);
        if centre.z > cut {
            continue;
        }
        let v = point(velocities[i]);
        let along = v.normalize_or(Vec3::Y);
        let long = 1.0 + (LONG - 1.0) * ramp(v.length(), DROP_SPEED);
        let size = LEAST_DROP + (1.0 - LEAST_DROP) * (i as f64 * GOLDEN).fract();
        let wide = share * size * DROP * look.spacing / long.cbrt();
        canvas
            .triangles
            .extend(UNIT_SPHERE.iter().map(|&ball| Triangle {
                p: ball.map(|n| centre + (n + along * (long - 1.0) * n.dot(along)) * wide),
                color: palette::mix(WATER, CLEAR, 0.5),
                material: WATER_MATERIAL,
                surface: Some(Surface {
                    normals:
                        ball.map(|n| (n - along * (1.0 - 1.0 / long) * n.dot(along)).normalize()),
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

    fn drawn(positions: &[[f32; 3]], velocity: [f32; 3]) -> Vec<Triangle> {
        let mut canvas = Canvas::default();
        let velocities = vec![velocity; positions.len()];
        draw_water(&mut canvas, &FILM, positions, &velocities);
        canvas.triangles
    }

    /// Whether a line along `z` through `(x, y)` meets water.
    fn covered(water: &[Triangle], x: f64, y: f64) -> bool {
        water.iter().any(|t| {
            let side = |a: Vec3, b: Vec3| (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
            let w = [(0, 1), (1, 2), (2, 0)].map(|(a, b)| side(t.p[a], t.p[b]));
            w.iter().all(|&w| w >= 0.0) || w.iter().all(|&w| w <= 0.0)
        })
    }

    #[test]
    fn a_lone_particle_is_a_small_drop_stretched_along_its_motion() {
        for k in 0..64 {
            let at = [k % 4, k / 4 % 4, k / 16].map(|n| 0.2 + 0.006 * n as f32);
            let water = drawn(&[at], [0.0, -3.0, 0.0]);
            let reach = |side: Vec3| {
                water
                    .iter()
                    .flat_map(|t| t.p)
                    .map(|p| (p - point(at)).dot(side))
                    .fold(0.0, f64::max)
            };
            for side in [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z] {
                assert!((reach(side) - 0.00392).abs() < 1e-4, "{}", reach(side));
            }
            for side in [Vec3::Y, -Vec3::Y] {
                assert!((reach(side) - 0.00816).abs() < 1e-4, "{}", reach(side));
            }
            let volume: f64 = water
                .iter()
                .map(|t| t.p.map(|p| p - point(at)))
                .map(|[a, b, c]| a.cross(b).dot(c) / 6.0)
                .sum();
            assert!((volume / 0.005_f64.powi(3) - 3.83).abs() < 0.1, "{volume}");
        }
    }

    /// Particles of a torn, slanted film up to 2.2 spacings apart along the film.
    #[test]
    fn a_thin_falling_film_has_no_holes_and_no_drops() {
        for gap in [1.0, 1.6, 2.2] {
            let step = 0.02 * gap;
            let count = (0.25 / step) as usize;
            let end = step * (count - 1) as f64;
            for tilt in [0.0, 0.4, 0.8] {
                let right = Vec3::new(1.0, 0.0, tilt).normalize();
                let up = Vec3::new(-0.3 * tilt, 1.0, 0.3).normalize();
                let up = (up - right * up.dot(right)).normalize();
                let at = |a: f64, b: f64| Vec3::new(0.09, 0.05, 0.03) + right * a + up * b;
                let film: Vec<[f32; 3]> = (0..count * count)
                    .map(|k| at((k % count) as f64 * step, (k / count) as f64 * step))
                    .map(|p| p.to_array().map(|x| x as f32))
                    .collect();
                let velocities = vec![[0.0, -2.0, 0.0]; film.len()];
                assert!(parts(&FILM, &film, &velocities).0.drops.is_empty());
                let water = drawn(&film, [0.0, -2.0, 0.0]);
                for k in 0..900 {
                    let p = at(end * (k % 30) as f64 / 29.0, end * (k / 30) as f64 / 29.0);
                    assert!(covered(&water, p.x, p.y), "hole at {p}, {gap}, {tilt}");
                }
            }
        }
    }

    #[test]
    fn a_film_on_a_wall_ends_at_the_wall() {
        let film = lattice([0.1, 0.1, 0.0], [0.3, 0.3, 0.02], 0.02, |_| true);
        let water = drawn(&film, [0.0, -2.0, 0.0]);
        let least = water.iter().flat_map(|t| t.p).map(|p| p.z);
        let least = least.fold(f64::INFINITY, f64::min);
        assert!(least.abs() < 0.003, "{least}");
    }

    #[test]
    fn a_thread_of_particles_is_one_stream() {
        let thread: Vec<[f32; 3]> = (0..8)
            .map(|k| [0.203, 0.03 + 0.044 * k as f32, 0.155])
            .collect();
        let water = drawn(&thread, [0.0, -2.0, 0.0]);
        for k in 0..200 {
            let y = 0.03 + 0.308 * f64::from(k) / 199.0;
            assert!(covered(&water, 0.203, y), "gap at {y}");
        }
        let widest = water
            .iter()
            .flat_map(|t| t.p)
            .map(|p| p.x - 0.203)
            .fold(0.0, f64::max);
        assert!(widest < 0.02, "{widest}");
    }

    #[test]
    fn thin_water_shrinks_to_the_volume_it_has() {
        let depths: Vec<[f64; 2]> = (-10..=10)
            .map(|k| [FAR, 0.01 * (f64::from(k).abs() - 2.3)])
            .collect();
        let shift = |own: f64| shrink(&depths, 0.0, own * 1e-6, 0.01, 0.004);
        assert_eq!(shift(4.7), 0.0);
        assert!((shift(4.2) - 0.002).abs() < 1e-4, "{}", shift(4.2));
        assert_eq!(shift(1.0), 0.004);
    }

    #[test]
    fn deep_water_has_no_patches_inside() {
        let block = lattice([0.0; 3], [0.4, 0.2, 0.3], 0.02, |_| true);
        let (parts, _) = parts(&FILM, &block, &vec![[0.0; 3]; block.len()]);
        assert!(parts.drops.is_empty());
        let inside = |p: Vec3| p.x > 0.02 && p.x < 0.38 && p.z > 0.02 && p.z < 0.28;
        assert!(!parts.thin.iter().any(|patch| inside(patch.centre)));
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
