//! A field of soil columns of which only the blocks near a tool are grains.
//!
//! At rest the soil is the columns of a [`Field`] and nothing else. A block that wakes gives
//! whole grains, each a whole number of units of mass; a block that rests counts them back into
//! its columns and takes the height they have come to. Single grains are not kept.
//!
//! The solver is only known by its [`GrainHost`].

use std::collections::{BTreeMap, BTreeSet};

use glam::{Mat3, Vec3};
use molla_core::{Error, Result};
use molla_terrain::{Column, Dug, Field, UNIT_MASS};
use rayon::prelude::*;

use super::given::weight_stress;
use super::grain::Grain;
use super::held::HeldGround;
use super::living::{Disturber, GrainHost, Look, Owners};
use super::store::TileKey;
use crate::emitter::{hash3, unit};
use crate::material::GranularMaterial;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkedConfig {
    /// Grid cell and grain spacing of the solver, m.
    pub cell: f32,
    pub spacing: f32,
    /// Columns along the side of a block.
    pub block: usize,
    /// Height down to which soil becomes grains, m. Below it the columns stand still.
    pub floor: f64,
    /// Material of the grains in the solver and the tag they get.
    pub material: u32,
    pub tag: u32,
    /// Gravity along -y, m/s^2.
    pub gravity: f32,
    /// Distance around a tool inside which soil is grains, m.
    pub margin: f32,
    /// Distance beyond the margin inside which grains do not rest, m.
    pub reserve: f32,
    /// Farthest that grains of a quiet block may be from their places, in cells.
    pub still: f32,
    /// Share of the grains of a quiet block that may leave their places in a resting time.
    pub strays: f32,
    /// Fastest that the grains of a quiet block may move together, in cells per second.
    pub creep: f32,
    /// Time a block stays quiet before it rests, s.
    pub rest_time: f32,
    /// Way of every grain under which a block rests as if it had never woken, in cells.
    pub untouched: f32,
    /// Number that places the grains.
    pub seed: u32,
    /// Whether the walls of the solver's box stand at the sides of the field along x and z and
    /// hold the soil there. A tool may come close to such a side.
    pub walls: [bool; 2],
    /// Whether a block that wakes takes over the sideways pressure of the grains beside it.
    pub pressed: bool,
    /// Sideways pressure of grains against a block at rest, as a share of the soil's own mean
    /// upright pressure, above which the block wakes.
    pub push_share: Option<f32>,
}

impl WorkedConfig {
    pub fn new(cell: f32, spacing: f32, floor: f64) -> Self {
        Self {
            cell,
            spacing,
            block: 6,
            floor,
            material: 0,
            tag: 0,
            gravity: 9.81,
            margin: 10.0 * cell,
            reserve: 2.0 * cell,
            still: 0.1,
            strays: 0.002,
            creep: 0.05,
            rest_time: 0.25,
            untouched: 0.02,
            seed: 1,
            walls: [false; 2],
            pressed: false,
            push_share: Some(0.1),
        }
    }
}

/// Counts since the field was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkedCounts {
    /// Blocks that became grains, and those that came to rest in a new shape.
    pub woken: u64,
    pub packed: u64,
    /// Blocks that rested as they had been.
    pub untouched: u64,
    /// Blocks that grains have reached but that lie outside the solver's box or the field.
    pub outside: u64,
}

/// A block of grains and what its columns were.
#[derive(Clone, Debug)]
struct Block {
    dug: Vec<Dug>,
    /// Places the grains woke at, by their number from `first` on.
    places: Vec<Vec3>,
    first: u32,
    /// Frozen grains under the floor.
    footing: Vec<Grain>,
    quiet: f32,
    gone: u32,
}

/// Grains a column gives: those above the floor and the frozen ones below.
struct Sample {
    units: u32,
    grains: Vec<Grain>,
    footing: Vec<Grain>,
}

/// Mean stress and number of the grains in one cell of a column's height.
type Pressures = BTreeMap<(Column, i32), (Mat3, u32)>;

/// Cells of frozen ground kept beside and under the grains: the reach of a grid node.
const REACH: f32 = 1.5;

pub struct Worked {
    field: Field,
    config: WorkedConfig,
    grain_units: u32,
    awake: BTreeMap<TileKey, Block>,
    pending: BTreeSet<TileKey>,
    since: f32,
    next_id: u32,
    counts: WorkedCounts,
    /// Grains that the solver holds for the field.
    moving: usize,
}

fn around(key: TileKey) -> impl Iterator<Item = TileKey> {
    let steps = (-1..=1).flat_map(|z| (-1..=1).map(move |x| (z, x)));
    steps.filter(|s| *s != (0, 0)).map(move |(z, x)| TileKey {
        z: key.z + z,
        x: key.x + x,
    })
}

impl Worked {
    pub fn new(field: Field, config: WorkedConfig, material: &GranularMaterial) -> Result<Self> {
        let wrong = |what: &str| Err(Error::Build(format!("worked field: {what}")));
        let whole = |v: f64| (v - v.round()).abs() < 1e-3 && v.round() >= 1.0;
        let wide = field.spacing();
        let side = wide * config.block as f64;
        if !whole(wide / f64::from(config.cell)) || !whole(wide / f64::from(config.spacing)) {
            return wrong("a column has to be a whole number of cells and of grain spacings wide");
        }
        if side < 4.5 * f64::from(config.cell) {
            return wrong("a block has to be 5 cells wide or more");
        }
        let corner = field.origin().map(|o| (o - 0.5 * wide) / side);
        if corner.iter().any(|c| (c - c.round()).abs() > 1e-6) {
            return wrong("the field's corner has to lie on a corner of a block");
        }
        let top = field.density(Column(0));
        if (f64::from(material.density) / top - 1.0).abs() > 1e-3 {
            return wrong("the grains need the density of the field's top layer");
        }
        let positive = [
            config.cell,
            config.spacing,
            config.gravity,
            config.margin,
            config.still,
            config.creep,
            config.rest_time,
        ];
        if positive.iter().any(|v| !(*v > 0.0 && v.is_finite())) || !(config.reserve >= 0.0) {
            return wrong("sizes, margins and limits have to be positive");
        }
        let units = top * f64::from(config.spacing).powi(3) / UNIT_MASS;
        if !(1e3..1e9).contains(&units) {
            return wrong("a grain has to weigh between a gram's thousandth and a kilogram");
        }
        Ok(Self {
            grain_units: units.round() as u32,
            field,
            config,
            awake: BTreeMap::new(),
            pending: BTreeSet::new(),
            since: 0.0,
            next_id: 0,
            counts: WorkedCounts::default(),
            moving: 0,
        })
    }

    /// The columns. Those of woken blocks end at the floor.
    pub fn field(&self) -> &Field {
        &self.field
    }

    /// The columns, to be worked on between steps. Columns of woken blocks should be left alone.
    pub fn field_mut(&mut self) -> &mut Field {
        &mut self.field
    }

    pub fn config(&self) -> &WorkedConfig {
        &self.config
    }

    pub fn counts(&self) -> WorkedCounts {
        self.counts
    }

    /// Units of mass of one grain.
    pub fn grain_units(&self) -> u32 {
        self.grain_units
    }

    /// Soil in columns and grains together, units.
    pub fn total(&self) -> u64 {
        self.field.total() + self.moving as u64 * u64::from(self.grain_units)
    }

    pub fn awake(&self) -> impl Iterator<Item = TileKey> + '_ {
        self.awake.keys().copied()
    }

    /// Width of a block, m.
    pub fn side(&self) -> f64 {
        self.field.spacing() * self.config.block as f64
    }

    /// Whether the point lies over a block of grains.
    pub fn is_awake(&self, x: f64, z: f64) -> bool {
        self.awake.contains_key(&self.block_of(x, z))
    }

    fn block_of(&self, x: f64, z: f64) -> TileKey {
        let [x, z] = [x, z].map(|v| (v / self.side()).floor() as i32);
        TileKey { z, x }
    }

    /// Columns of woken blocks, in order: slopes must not slip into them.
    pub fn closed(&self) -> Vec<Column> {
        let mut out: Vec<Column> = self
            .awake
            .values()
            .flat_map(|b| b.dug.iter().map(Dug::column))
            .collect();
        out.sort_unstable();
        out
    }

    /// Columns of a block, row by row; nothing if it is not wholly in the field.
    fn columns(&self, key: TileKey) -> Vec<Column> {
        let n = self.config.block as i64;
        let first = [key.x, key.z].into_iter().zip(self.field.origin());
        let first: Vec<i64> = first
            .map(|(k, o)| {
                let corner = (o - 0.5 * self.field.spacing()) / self.side();
                (i64::from(k) - corner.round() as i64) * n
            })
            .collect();
        let size = self.field.size().map(|n| n as i64);
        if (0..2).any(|a| first[a] < 0 || first[a] + n > size[a]) {
            return Vec::new();
        }
        (0..n * n)
            .filter_map(|c| {
                let (i, k) = (first[0] + c % n, first[1] + c / n);
                self.field.column(i as usize, k as usize)
            })
            .collect()
    }

    /// Slope of the surface over a column, over up to `reach` columns to each side. Woken columns
    /// end at the floor and do not count.
    fn slope(&self, c: Column, reach: usize) -> [f32; 2] {
        let steps = self.field.steps(c).map(|n| n as i64);
        std::array::from_fn(|axis| {
            let mut ends = [(0, self.field.surface(c)); 2];
            for (end, sign) in ends.iter_mut().zip([-1, 1]) {
                for n in 1..=reach as i64 {
                    let mut at = steps;
                    at[axis] += sign * n;
                    let [Ok(i), Ok(k)] = at.map(usize::try_from) else {
                        break;
                    };
                    let Some(next) = self.field.column(i, k) else {
                        break;
                    };
                    let [x, z] = self.field.position(next);
                    if self.is_awake(x, z) {
                        break;
                    }
                    *end = (sign * n, self.field.surface(next));
                }
            }
            let [a, b] = ends;
            let way = (b.0 - a.0).max(1) as f64 * self.field.spacing();
            ((b.1 - a.1) / way) as f32
        })
    }

    /// Grains of a column as it is now. Their places depend on the seed, the column and their
    /// rank from the top, so a column at rest beside grains shows the ones it would wake with.
    fn grains_of(&self, c: Column, material: &GranularMaterial) -> Sample {
        let (cfg, wide) = (&self.config, self.field.spacing());
        let mut layers = Vec::new();
        self.field.above(c, cfg.floor, &mut layers);
        let above: u64 = layers.iter().map(|l| u64::from(l.units)).sum();
        let g = u64::from(self.grain_units);
        let most = self.field.units(c) / g;
        let count = ((above + g / 2) / g).min(most);
        let deep = cfg.floor - f64::from(REACH * cfg.cell);
        self.field.above(c, deep, &mut layers);
        let all: u64 = layers.iter().map(|l| u64::from(l.units)).sum();
        let all = (all / g).max(count);

        let fine = (wide / f64::from(cfg.spacing)).round() as u64;
        let round = fine * fine;
        let strides: Vec<u64> = (1..=round).filter(|s| gcd(*s, round) == 1).collect();
        let [x, z] = self.field.position(c);
        let corner = [x - 0.5 * wide, z - 0.5 * wide];
        let top = self.field.surface(c);
        let heavy = g as f64 * UNIT_MASS * f64::from(cfg.gravity) / (wide * wide);
        let load = (heavy * all as f64) as f32;
        let shape = if load > 0.0 {
            weight_stress(load, self.slope(c, 2), material) * (1.0 / load)
        } else {
            Mat3::ZERO
        };
        // The surface tilts within the column, so that a flank has no steps.
        let tilt = self.slope(c, 1).map(|s| s.clamp(-1.0, 1.0));
        let (mut layer, mut before, mut depth) = (0, 0.0, 0.0);
        let mut grains = Vec::with_capacity(all as usize);
        for r in 0..all {
            let middle = (r as f64 + 0.5) * g as f64;
            while layer + 1 < layers.len() && middle > before + f64::from(layers[layer].units) {
                before += f64::from(layers[layer].units);
                depth += layers[layer].thickness;
                layer += 1;
            }
            let l = &layers[layer];
            let down = depth + l.thickness * (middle - before) / f64::from(l.units.max(1));
            let turn = hash3(c.0 ^ cfg.seed, (r / round) as u32, 0x5bd1);
            let stride = strides[(turn >> 16) as usize % strides.len()];
            let cell = (r % round * stride + u64::from(turn & 0xffff)) % round;
            let h = hash3(c.0, r as u32, cfg.seed);
            let off = [
                (cell % fine) as f32 + 0.5 + 0.98 * unit(h),
                (cell / fine) as f32 + 0.5 + 0.98 * unit(h >> 8),
            ];
            let rise = [0, 1].map(|a| tilt[a] * (off[a] - 0.5 * fine as f32) * cfg.spacing);
            grains.push(Grain {
                position: Vec3::new(
                    corner[0] as f32 + off[0] * cfg.spacing,
                    (top - down) as f32 + rise[0] + rise[1],
                    corner[1] as f32 + off[1] * cfg.spacing,
                ),
                stress: shape * (heavy * (r as f64 + 0.5)) as f32,
                volume_gain: 0.0,
                plastic: 0.0,
                material: cfg.material,
                variation: 0,
                tag: cfg.tag,
                id: 0,
            });
        }
        let footing = grains.split_off(count as usize);
        Sample {
            units: (count * g) as u32,
            grains,
            footing,
        }
    }

    /// Mean stress in every cell of the columns that `host` holds grains of.
    fn pressures(&self, host: &impl GrainHost) -> Result<Pressures> {
        let mut out = Pressures::new();
        for g in host.stresses()? {
            let p = g.position;
            if let Some(c) = self.field.nearest(f64::from(p.x), f64::from(p.z)) {
                let all = out.entry((c, self.layer(p.y))).or_insert((Mat3::ZERO, 0));
                all.0 += g.stress;
                all.1 += 1;
            }
        }
        for (stress, n) in out.values_mut() {
            *stress *= 1.0 / *n as f32;
        }
        Ok(out)
    }

    /// Blocks at rest that moving grains push sideways by more than `share` of the upright
    /// pressure, over the soil's own sideways pressure.
    fn pushed(&self, host: &impl GrainHost, share: f32) -> Result<Vec<TileKey>> {
        let material = self.material(host)?;
        let rest = material.poisson / (1.0 - material.poisson);
        let pressures = self.pressures(host)?;
        let n = self.config.block;
        let mut out = Vec::new();
        for key in self.awake.keys() {
            let columns = self.columns(*key);
            for (axis, side) in [(0, -1), (0, 1), (1, -1), (1, 1)] {
                let (x, z) = if axis == 0 { (side, 0) } else { (0, side) };
                let next = TileKey {
                    z: key.z + z,
                    x: key.x + x,
                };
                if self.awake.contains_key(&next) || self.is_walled(next) {
                    continue;
                }
                let (mut push, mut weight) = (0.0, 0.0);
                for m in 0..n {
                    let edge = if side < 0 { 0 } else { n - 1 };
                    let c = columns[if axis == 0 {
                        m * n + edge
                    } else {
                        edge * n + m
                    }];
                    for (_, (s, _)) in pressures.range((c, i32::MIN)..=(c, i32::MAX)) {
                        push -= s.col(2 * axis)[2 * axis];
                        weight -= s.col(1)[1];
                    }
                }
                if push - rest * weight > share * weight {
                    out.push(next);
                }
            }
        }
        Ok(out)
    }

    fn layer(&self, y: f32) -> i32 {
        ((y - self.config.floor as f32) / self.config.cell).floor() as i32
    }

    /// Passes the sideways pressure of moving grains beside a block on to the `grains` that one of
    /// its columns wakes with: until now the block has held it up as a solid. It fades as in an
    /// elastic layer that sticks to the floor.
    fn press_on(
        &self,
        key: TileKey,
        c: Column,
        grains: &mut [Grain],
        pressures: &Pressures,
        material: &GranularMaterial,
    ) {
        let steps = self.field.steps(c).map(|n| n as i64);
        let n = self.config.block as i64;
        let corner = self.columns(key).first().map(|c| self.field.steps(*c));
        let Some(corner) = corner.map(|c| c.map(|n| n as i64)) else {
            return;
        };
        let (mu, lambda) = material.lame();
        let depth = self.field.surface(c) - self.config.floor;
        let fade = depth.max(1e-3) * f64::from(((lambda + 2.0 * mu) / (3.0 * mu)).sqrt());
        for axis in 0..2 {
            let beside = [corner[axis] - 1, corner[axis] + n].map(|at| {
                let mut of = steps;
                of[axis] = at;
                let [Ok(i), Ok(k)] = of.map(usize::try_from) else {
                    return None;
                };
                let way = ((at - steps[axis]).abs() as f64 - 0.5) * self.field.spacing();
                let share = (-way / fade).exp() as f32;
                self.field.column(i, k).map(|c| (c, share))
            });
            let (a, b) = (2 * axis, 2 - 2 * axis);
            for g in grains.iter_mut() {
                let layer = self.layer(g.position.y);
                let own = g.stress.col(a)[a];
                let found = beside.iter().flatten();
                let most = found
                    .filter_map(|(c, share)| {
                        let there = pressures.get(&(*c, layer))?.0.col(a)[a];
                        Some(own + share * (there - own))
                    })
                    .fold(own, f32::min);
                g.stress.col_mut(a)[a] = most;
                g.stress.col_mut(b)[b] += material.poisson * (most - own);
            }
        }
    }

    /// Grains that a column at rest would wake with, from the top down to `depth` below its
    /// surface.
    pub fn resting_grains(&self, c: Column, depth: f32, material: &GranularMaterial) -> Vec<Grain> {
        let mut grains = self.grains_of(c, material).grains;
        let low = self.field.surface(c) as f32 - depth;
        grains.retain(|g| g.position.y >= low);
        grains
    }

    /// Blocks within `margin` of the box of `d`.
    fn near(&self, d: &Disturber, margin: f32) -> Vec<TileKey> {
        let m = f64::from(margin);
        let at = |x: f32, z: f32, s: f64| self.block_of(f64::from(x) + s * m, f64::from(z) + s * m);
        let first = at(d.min[0], d.min[2], -1.0);
        let last = at(d.max[0], d.max[2], 1.0);
        (first.z..=last.z)
            .flat_map(|z| (first.x..=last.x).map(move |x| TileKey { z, x }))
            .filter(|k| {
                let high = self.columns(*k).into_iter().map(|c| self.field.surface(c));
                self.awake.contains_key(k)
                    || f64::from(d.min[1]) - m <= high.fold(f64::NEG_INFINITY, f64::max)
            })
            .collect()
    }

    /// Whether a block lies beyond a side of the field that a wall stands at.
    fn is_walled(&self, key: TileKey) -> bool {
        let wide = self.field.spacing();
        [key.x, key.z].into_iter().enumerate().any(|(a, k)| {
            let from = self.field.origin()[a] - 0.5 * wide;
            let middle = (f64::from(k) + 0.5) * self.side();
            let inside = middle > from && middle < from + wide * self.field.size()[a] as f64;
            self.config.walls[a] && !inside
        })
    }

    /// Whether the solver's box holds the whole block.
    fn fits(&self, key: TileKey, [low, high]: [[f32; 2]; 2]) -> bool {
        let slack = 0.25 * self.config.spacing;
        let side = self.side();
        [key.x, key.z].into_iter().enumerate().all(|(a, k)| {
            let first = f64::from(k) * side;
            first as f32 >= low[a] - slack && (first + side) as f32 <= high[a] + slack
        })
    }

    /// Turns the blocks near `tools` into grains. Call before every step.
    pub fn wake(&mut self, host: &mut impl GrainHost, tools: &[Disturber]) -> Result<()> {
        let extent = host.extent();
        let mut want = BTreeSet::new();
        for d in tools {
            want.extend(self.near(d, self.config.margin));
        }
        want.retain(|k| !self.awake.contains_key(k) && !self.is_walled(*k));
        if want
            .iter()
            .any(|k| !self.fits(*k, extent) || self.columns(*k).is_empty())
        {
            return Err(Error::Build(
                "worked field: a tool is so close to the side of the field or of the solver's box that soil beyond it has to be grains"
                    .into(),
            ));
        }
        for k in std::mem::take(&mut self.pending) {
            if self.is_walled(k) {
                continue;
            }
            if !self.fits(k, extent) || self.columns(k).is_empty() {
                self.counts.outside += 1;
            } else if !self.awake.contains_key(&k) {
                want.insert(k);
            }
        }
        if want.is_empty() {
            return Ok(());
        }
        let material = self.material(host)?;
        let pressures = if self.config.pressed && !self.awake.is_empty() {
            self.pressures(host)?
        } else {
            Pressures::new()
        };
        let made: Vec<(TileKey, Vec<(Column, Sample)>)> = want
            .into_iter()
            .map(|k| (k, self.columns(k)))
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(k, columns)| {
                let of = |c| {
                    let mut made = self.grains_of(c, &material);
                    self.press_on(k, c, &mut made.grains, &pressures, &material);
                    (c, made)
                };
                (k, columns.into_iter().map(of).collect())
            })
            .collect();
        let mut all = Vec::new();
        let mut blocks = Vec::new();
        for (key, columns) in made {
            let first = self.next_id;
            let (start, mut footing, mut digs) = (all.len(), Vec::new(), Vec::new());
            for (c, mut made) in columns {
                for g in &mut made.grains {
                    g.id = self.next_id;
                    self.next_id = self.next_id.wrapping_add(1);
                }
                digs.push((c, made.units));
                all.append(&mut made.grains);
                footing.append(&mut made.footing);
            }
            let places = all[start..].iter().map(|g: &Grain| g.position).collect();
            let block = Block {
                dug: Vec::new(),
                places,
                first,
                footing,
                quiet: 0.0,
                gone: 0,
            };
            blocks.push((key, digs, block));
        }
        host.add(&all)?;
        self.moving += all.len();
        for (key, digs, mut block) in blocks {
            for (c, units) in digs {
                block.dug.push(self.field.dig(c, units, self.config.floor)?);
            }
            self.awake.insert(key, block);
            self.counts.woken += 1;
        }
        self.set_border(host, &material)
    }

    fn material(&self, host: &impl GrainHost) -> Result<GranularMaterial> {
        let found = host.materials().get(self.config.material as usize).copied();
        found.ok_or_else(|| Error::Build("worked field: the solver lacks its material".into()))
    }

    /// Turns quiet blocks back into columns and notes blocks that moving grains have reached.
    /// Call after every step of `dt` seconds.
    pub fn rest(&mut self, host: &mut impl GrainHost, tools: &[Disturber], dt: f32) -> Result<()> {
        if host.moving() != self.moving {
            return Err(Error::Solver(format!(
                "worked field: {} grains were given to the solver and it holds {}",
                self.moving,
                host.moving()
            )));
        }
        let owners = Owners {
            side: self.side(),
            slack: 0.5 * self.config.cell,
            awake: self.awake.keys().copied().collect(),
        };
        self.since += dt;
        let look = Look {
            limit: self.config.still,
            swing: 0.0,
            strip: 2.0 * self.config.cell,
            dt,
            renew: self.since >= self.config.rest_time,
        };
        let since = self.since;
        if look.renew {
            self.since = 0.0;
        }
        for (key, a) in host.activity(&owners, look)? {
            let Some(block) = self.awake.get_mut(&key) else {
                if a.left > 0 {
                    self.pending.insert(key);
                }
                continue;
            };
            block.gone += a.left;
            let creep = a.way.iter().map(|w| w.length()).fold(0.0, f32::max) / since;
            let creeps = look.renew && creep > self.config.creep;
            if block.gone as f32 > self.config.strays * a.grains as f32 || creeps {
                block.quiet = 0.0;
                block.gone = 0;
                let beyond = [(0, -1), (0, 1), (-1, 0), (1, 0)];
                for (left, (z, x)) in a.sides.iter().zip(beyond) {
                    let next = TileKey {
                        z: key.z + z,
                        x: key.x + x,
                    };
                    if *left {
                        self.pending.insert(next);
                    }
                }
            } else {
                block.quiet += dt;
            }
            if look.renew {
                block.gone = 0;
            }
        }
        if let Some(share) = self.config.push_share
            && !self.awake.is_empty()
        {
            self.pending.extend(self.pushed(host, share)?);
        }
        self.pending.retain(|k| !self.awake.contains_key(k));
        let mut near = BTreeSet::new();
        for d in tools {
            near.extend(self.near(d, self.config.margin + self.config.reserve));
        }
        let settled = |k: &TileKey| {
            let b = self.awake.get(k);
            b.is_none_or(|b| b.quiet >= self.config.rest_time)
        };
        let ready =
            |k: &&TileKey| !near.contains(k) && settled(k) && around(**k).all(|n| settled(&n));
        let resting: Vec<TileKey> = self.awake.keys().filter(ready).copied().collect();
        self.put_away(host, &owners, &resting, false)
    }

    /// Turns all grains back into columns, whether they move or not. With `anew` even
    /// untouched blocks are measured and counted.
    pub fn rest_all(&mut self, host: &mut impl GrainHost, anew: bool) -> Result<()> {
        let all: Vec<TileKey> = self.awake.keys().copied().collect();
        let owners = Owners {
            side: self.side(),
            slack: f32::INFINITY,
            awake: all.clone(),
        };
        self.put_away(host, &owners, &all, anew)
    }

    fn put_away(
        &mut self,
        host: &mut impl GrainHost,
        owners: &Owners,
        resting: &[TileKey],
        anew: bool,
    ) -> Result<()> {
        if resting.is_empty() {
            return Ok(());
        }
        let material = self.material(host)?;
        let taken = host.take(owners, resting)?;
        self.moving -= taken.iter().map(Vec::len).sum::<usize>();
        for (key, grains) in resting.iter().zip(taken) {
            let Some(block) = self.awake.remove(key) else {
                continue;
            };
            if !anew && self.is_untouched(&block, &grains) {
                for dug in &block.dug {
                    self.field.bury(dug)?;
                }
                self.counts.untouched += 1;
                continue;
            }
            self.pack(*key, &block, &grains)?;
            self.counts.packed += 1;
        }
        self.set_border(host, &material)
    }

    fn is_untouched(&self, block: &Block, grains: &[Grain]) -> bool {
        let limit = self.config.untouched * self.config.cell;
        grains.len() == block.places.len()
            && grains.iter().all(|g| {
                let place = block.places.get(g.id.wrapping_sub(block.first) as usize);
                place.is_some_and(|p| p.distance_squared(g.position) <= limit * limit)
            })
    }

    /// Counts the grains of a block into its columns and gives each the height of its grains.
    fn pack(&mut self, key: TileKey, block: &Block, grains: &[Grain]) -> Result<()> {
        let n = self.config.block;
        let wide = self.field.spacing();
        let corner = [key.x, key.z].map(|k| f64::from(k) * self.side());
        let mut stacks: Vec<Vec<f32>> = vec![Vec::new(); n * n];
        for g in grains {
            let along = |v: f32, a: usize| {
                let steps = ((f64::from(v) - corner[a]) / wide).floor().max(0.0);
                (steps as usize).min(n - 1)
            };
            stacks[along(g.position.z, 1) * n + along(g.position.x, 0)].push(g.position.y);
        }
        let round = (wide / f64::from(self.config.spacing)).round().powi(2) as usize;
        let given = f64::from(self.config.spacing).powi(3) / (wide * wide);
        for (dug, mut stack) in block.dug.iter().zip(stacks) {
            stack.sort_by(|a, b| b.total_cmp(a));
            let mean = |from: usize| {
                let of = &stack[from..from + round];
                of.iter().map(|y| f64::from(*y)).sum::<f64>() / round as f64
            };
            // The upper grains lie half their own spacing below the surface.
            let surface = if stack.len() >= 2 * round {
                mean(0) + 0.5 * (mean(0) - mean(round))
            } else {
                self.config.floor + stack.len() as f64 * given
            };
            let units = stack.len() as u64 * u64::from(self.grain_units);
            let units = u32::try_from(units)
                .map_err(|_| Error::Solver("worked field: too many grains in a column".into()))?;
            self.field
                .fill(dug.column(), units, surface.max(self.config.floor))?;
        }
        Ok(())
    }

    /// Hands the solver the columns at rest and the frozen grains beside and under the others.
    fn set_border(&self, host: &mut impl GrainHost, material: &GranularMaterial) -> Result<()> {
        if self.awake.is_empty() && host.moving() == 0 {
            return host.set_border(HeldGround::new([0.0; 2], self.config.cell, [0, 0]), &[]);
        }
        let cell = f64::from(self.config.cell);
        let wide = self.field.spacing();
        let [low, high] = host.extent();
        let size = self.field.size();
        let first: [f64; 2] = std::array::from_fn(|a| {
            let corner = self.field.origin()[a] - 0.5 * wide;
            let in_box = ((f64::from(low[a]) - corner) / cell - 1e-3).ceil().max(0.0);
            corner + in_box * cell
        });
        let cells: [usize; 2] = std::array::from_fn(|a| {
            let end = self.field.origin()[a] + (size[a] as f64 - 0.5) * wide;
            ((end.min(f64::from(high[a])) - first[a]) / cell + 1e-3)
                .floor()
                .max(0.0) as usize
        });
        let mut solid = HeldGround::new(first.map(|v| v as f32), self.config.cell, cells);
        for (n, top) in solid.tops.iter_mut().enumerate() {
            let x = first[0] + ((n % cells[0]) as f64 + 0.5) * cell;
            let z = first[1] + ((n / cells[0]) as f64 + 0.5) * cell;
            if let Some(c) = self.field.nearest(x, z) {
                *top = self.field.surface(c) as f32;
            }
        }
        let side = self.side();
        let reach = f64::from(REACH * self.config.cell);
        let ring: BTreeSet<TileKey> = self
            .awake
            .keys()
            .flat_map(|k| around(*k))
            .filter(|k| !self.awake.contains_key(k))
            .collect();
        let gap = |p: [f64; 2], k: TileKey| {
            [k.x, k.z].into_iter().zip(p).all(|(k, v)| {
                let from = f64::from(k) * side;
                v >= from - reach && v <= from + side + reach
            })
        };
        let columns: Vec<(TileKey, Column)> = ring
            .iter()
            .flat_map(|k| self.columns(*k).into_iter().map(move |c| (*k, c)))
            .collect();
        let rims: Vec<Vec<Grain>> = columns
            .par_iter()
            .map(|(key, c)| {
                let beside: Vec<TileKey> = around(*key)
                    .filter(|k| self.awake.contains_key(k))
                    .collect();
                let [x, z] = self.field.position(*c);
                let half = 0.5 * wide;
                let close = |k: &TileKey| {
                    [-half, half]
                        .iter()
                        .any(|a| [-half, half].iter().any(|b| gap([x + a, z + b], *k)))
                };
                if !beside.iter().any(close) {
                    return Vec::new();
                }
                let made = self.grains_of(*c, material);
                let mut all = made.grains;
                all.extend(made.footing);
                all.retain(|g| {
                    let p = [f64::from(g.position.x), f64::from(g.position.z)];
                    beside.iter().any(|k| gap(p, *k))
                });
                all
            })
            .collect();
        let mut edge = rims.concat();
        for block in self.awake.values() {
            edge.extend(&block.footing);
        }
        edge.retain(|g| {
            let p = [g.position.x, g.position.z];
            (0..2).all(|a| p[a] >= low[a] && p[a] <= high[a])
        });
        host.set_border(solid, &edge)
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}
