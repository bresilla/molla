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
    /// Sideways pressure of grains against a block at rest, over that of soil at rest and as a
    /// share of the upright pressure, above which the block wakes. Later would be too late: a
    /// block at rest holds the pressure up as a solid, and wakes without it.
    pub push_share: f32,
    /// Distance from the nearest tool, m, beyond which grains wake no more ground. It bounds the
    /// work, and the ground out there holds as if it were rigid. With [`WorkedConfig::freeze`]
    /// grains that come to lie on it become part of its columns.
    pub reach: f32,
    /// Turns slow soil that no tool is near back into columns without waiting for rest.
    pub freeze: Option<Freeze>,
}

/// Which blocks become columns although they still move. Their mass is kept and the rest of their
/// motion is lost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Freeze {
    /// Distance from the nearest tool, m.
    pub distance: f32,
    /// Speed that no more than [`FAST_SHARE`] of the grains may pass, m/s.
    pub speed: f32,
}

/// How far around moving blocks grains are expected to fly, m.
const FLIGHT: f64 = 1.5;

/// Share of the grains of a block that may still be fast when it freezes.
pub const FAST_SHARE: f32 = 0.05;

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
            push_share: 1.0,
            reach: f32::INFINITY,
            freeze: None,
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

/// Grains by column, as places from its middle.
type Stacks = BTreeMap<Column, Stack>;

/// Cells of frozen ground kept under the grains, the reach of a grid node. Without it the lowest
/// crumbled grains see too little soil around them and settle a little whenever they wake.
const REACH: f32 = 1.5;

#[derive(Clone, Debug, Default)]
struct Stack {
    places: Vec<[f64; 3]>,
    /// Grains that have lost more than half of their cohesion.
    crumbled: u32,
}

/// Place and size of the field's columns.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Grid {
    origin: [f64; 2],
    spacing: f64,
    size: [usize; 2],
}

impl Grid {
    fn of(field: &Field) -> Self {
        Self {
            origin: field.origin(),
            spacing: field.spacing(),
            size: field.size(),
        }
    }
}

/// The blocks of a field that are grains. The field stays with its owner, so that wheels can
/// work on the same one between the steps.
pub struct Worked {
    grid: Grid,
    config: WorkedConfig,
    grain_units: u32,
    awake: BTreeMap<TileKey, Block>,
    pending: BTreeSet<TileKey>,
    since: f32,
    next_id: u32,
    counts: WorkedCounts,
    /// Grains that the solver holds for the field.
    moving: usize,
    /// Whether the solver's border is older than the blocks. It is renewed before the next step.
    stale: bool,
    /// Whether a grain flew beyond the part of the ground that the solver was given. It then gets
    /// all of it until none is out there.
    wide: bool,
}

fn around(key: TileKey) -> impl Iterator<Item = TileKey> {
    let steps = (-1..=1).flat_map(|z| (-1..=1).map(move |x| (z, x)));
    steps.filter(|s| *s != (0, 0)).map(move |(z, x)| TileKey {
        z: key.z + z,
        x: key.x + x,
    })
}

impl Worked {
    pub fn new(field: &Field, config: WorkedConfig, material: &GranularMaterial) -> Result<Self> {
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
            grid: Grid::of(field),
            config,
            awake: BTreeMap::new(),
            pending: BTreeSet::new(),
            since: 0.0,
            stale: false,
            wide: false,
            next_id: 0,
            counts: WorkedCounts::default(),
            moving: 0,
        })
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

    /// Soil in the columns of `field` and in grains together, units.
    pub fn total(&self, field: &Field) -> u64 {
        field.total() + self.moving as u64 * u64::from(self.grain_units)
    }

    pub fn awake(&self) -> impl Iterator<Item = TileKey> + '_ {
        self.awake.keys().copied()
    }

    /// Width of a block, m.
    pub fn side(&self) -> f64 {
        self.grid.spacing * self.config.block as f64
    }

    /// Whether the point lies over a block of grains.
    pub fn is_awake(&self, x: f64, z: f64) -> bool {
        self.awake.contains_key(&self.block_of(x, z))
    }

    fn block_of(&self, x: f64, z: f64) -> TileKey {
        let [x, z] = [x, z].map(|v| (v / self.side()).floor() as i32);
        TileKey { z, x }
    }

    /// Columns of a block, row by row; nothing if it is not wholly in the field.
    fn columns(&self, key: TileKey) -> Vec<Column> {
        let n = self.config.block as i64;
        let first = [key.x, key.z].into_iter().zip(self.grid.origin);
        let first: Vec<i64> = first
            .map(|(k, o)| {
                let corner = (o - 0.5 * self.grid.spacing) / self.side();
                (i64::from(k) - corner.round() as i64) * n
            })
            .collect();
        let size = self.grid.size.map(|n| n as i64);
        if (0..2).any(|a| first[a] < 0 || first[a] + n > size[a]) {
            return Vec::new();
        }
        (0..n * n)
            .map(|c| Column((((first[1] + c / n) * size[0]) + first[0] + c % n) as u32))
            .collect()
    }

    /// Slope of the surface over a column, over up to `reach` columns to each side. Woken columns
    /// end at the floor and do not count.
    fn slope(&self, field: &Field, c: Column, reach: usize) -> [f32; 2] {
        let steps = field.steps(c).map(|n| n as i64);
        std::array::from_fn(|axis| {
            let mut ends = [(0, field.surface(c)); 2];
            for (end, sign) in ends.iter_mut().zip([-1, 1]) {
                for n in 1..=reach as i64 {
                    let mut at = steps;
                    at[axis] += sign * n;
                    let [Ok(i), Ok(k)] = at.map(usize::try_from) else {
                        break;
                    };
                    let Some(next) = field.column(i, k) else {
                        break;
                    };
                    let [x, z] = field.position(next);
                    if self.is_awake(x, z) {
                        break;
                    }
                    *end = (sign * n, field.surface(next));
                }
            }
            let [a, b] = ends;
            let way = (b.0 - a.0).max(1) as f64 * self.grid.spacing;
            ((b.1 - a.1) / way) as f32
        })
    }

    /// Grains of a column as it is now. Their places depend on the seed, the column and their
    /// rank from the top, so a column at rest beside grains shows the ones it would wake with.
    fn grains_of(&self, field: &Field, c: Column, material: &GranularMaterial) -> Sample {
        let (cfg, wide) = (&self.config, self.grid.spacing);
        let mut layers = Vec::new();
        field.above(c, cfg.floor, &mut layers);
        let above: u64 = layers.iter().map(|l| u64::from(l.units)).sum();
        let g = u64::from(self.grain_units);
        let most = field.units(c) / g;
        let count = ((above + g / 2) / g).min(most);
        let deep = cfg.floor - f64::from(REACH * cfg.cell);
        field.above(c, deep, &mut layers);
        let all: u64 = layers.iter().map(|l| u64::from(l.units)).sum();
        let all = (all / g).max(count);
        let torn = material.tear_strain.unwrap_or(0.0);
        let crumbled = (field.crumbled(c) + g / 2) / g;

        let fine = (wide / f64::from(cfg.spacing)).round() as u64;
        let round = fine * fine;
        let strides: Vec<u64> = (1..=round).filter(|s| gcd(*s, round) == 1).collect();
        let [x, z] = field.position(c);
        let corner = [x - 0.5 * wide, z - 0.5 * wide];
        let top = field.surface(c);
        let heavy = g as f64 * UNIT_MASS * f64::from(cfg.gravity) / (wide * wide);
        let load = (heavy * all as f64) as f32;
        let shape = if load > 0.0 {
            let soil = if crumbled > 0 {
                material.torn(torn)
            } else {
                *material
            };
            weight_stress(load, self.slope(field, c, 2), &soil) * (1.0 / load)
        } else {
            Mat3::ZERO
        };
        // The surface tilts within the column, so that a flank has no steps.
        let tilt = self.slope(field, c, 1).map(|s| s.clamp(-1.0, 1.0));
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
                plastic: if r < crumbled { torn } else { 0.0 },
                material: cfg.material,
                variation: 0,
                tag: cfg.tag,
                id: 0,
            });
        }
        let mut footing = grains.split_off(count as usize);
        // Firm soil with cohesion stands on the floor by itself.
        if crumbled == 0 && material.cohesion > 0.0 {
            footing.clear();
        }
        Sample {
            units: (count * g) as u32,
            grains,
            footing,
        }
    }

    /// Blocks at rest beside `key` that its moving grains push sideways by more than the limit.
    fn pushed<'a>(
        &'a self,
        key: TileKey,
        press: &'a [[f32; 2]; 4],
        material: &GranularMaterial,
    ) -> impl Iterator<Item = TileKey> + 'a {
        let rest = material.poisson / (1.0 - material.poisson);
        beyond(key)
            .into_iter()
            .zip(press)
            .filter(move |(next, [push, weight])| {
                !self.awake.contains_key(next)
                    && !self.is_walled(*next)
                    && push - rest * weight > self.config.push_share * weight
            })
            .map(|(next, _)| next)
    }

    /// Grains that a column at rest would wake with, from the top down to `depth` below its
    /// surface.
    pub fn resting_grains(
        &self,
        field: &Field,
        c: Column,
        depth: f32,
        material: &GranularMaterial,
    ) -> Vec<Grain> {
        let mut grains = self.grains_of(field, c, material).grains;
        let low = field.surface(c) as f32 - depth;
        grains.retain(|g| g.position.y >= low);
        grains
    }

    /// Blocks within `margin` of the box of `d`.
    fn near(&self, field: &Field, d: &Disturber, margin: f32) -> Vec<TileKey> {
        let m = f64::from(margin);
        let at = |x: f32, z: f32, s: f64| self.block_of(f64::from(x) + s * m, f64::from(z) + s * m);
        let first = at(d.min[0], d.min[2], -1.0);
        let last = at(d.max[0], d.max[2], 1.0);
        (first.z..=last.z)
            .flat_map(|z| (first.x..=last.x).map(move |x| TileKey { z, x }))
            .filter(|k| {
                let high = self.columns(*k).into_iter().map(|c| field.surface(c));
                self.awake.contains_key(k)
                    || f64::from(d.min[1]) - m <= high.fold(f64::NEG_INFINITY, f64::max)
            })
            .collect()
    }

    /// Whether a block lies beyond a side of the field that a wall stands at.
    fn is_walled(&self, key: TileKey) -> bool {
        let wide = self.grid.spacing;
        [key.x, key.z].into_iter().enumerate().any(|(a, k)| {
            let from = self.grid.origin[a] - 0.5 * wide;
            let middle = (f64::from(k) + 0.5) * self.side();
            let inside = middle > from && middle < from + wide * self.grid.size[a] as f64;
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

    fn knows(&self, field: &Field) -> Result<()> {
        if Grid::of(field) == self.grid {
            return Ok(());
        }
        Err(Error::Solver("worked field: this is another field".into()))
    }

    /// Turns the blocks near `tools` into grains. Call before every step.
    pub fn wake(
        &mut self,
        field: &mut Field,
        host: &mut impl GrainHost,
        tools: &[Disturber],
    ) -> Result<()> {
        self.knows(field)?;
        let extent = host.extent();
        let mut want = BTreeSet::new();
        for d in tools {
            want.extend(self.near(field, d, self.config.margin));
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
            return if self.stale {
                self.set_border(field, host)
            } else {
                Ok(())
            };
        }
        let material = self.material(host)?;
        let columns = &*field;
        let made: Vec<(TileKey, Vec<(Column, Sample)>)> = want
            .into_iter()
            .map(|k| (k, self.columns(k)))
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(k, block)| {
                let of = |c| (c, self.grains_of(columns, c, &material));
                (k, block.into_iter().map(of).collect())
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
                block.dug.push(field.dig(c, units, self.config.floor)?);
            }
            self.awake.insert(key, block);
            self.counts.woken += 1;
        }
        self.set_border(field, host)
    }

    fn material(&self, host: &impl GrainHost) -> Result<GranularMaterial> {
        let found = host.materials().get(self.config.material as usize).copied();
        found.ok_or_else(|| Error::Build("worked field: the solver lacks its material".into()))
    }

    /// Turns quiet blocks back into columns and notes blocks that moving grains have reached.
    /// Call after every step of `dt` seconds.
    pub fn rest(
        &mut self,
        field: &mut Field,
        host: &mut impl GrainHost,
        tools: &[Disturber],
        dt: f32,
    ) -> Result<()> {
        self.knows(field)?;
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
            fast: self.config.freeze.map_or(f32::INFINITY, |f| f.speed),
            dt,
            renew: self.since >= self.config.rest_time,
        };
        let since = self.since;
        if look.renew {
            self.since = 0.0;
        }
        let material = self.material(host)?;
        let reached: Option<BTreeSet<TileKey>> = self.config.reach.is_finite().then(|| {
            let reach = self.config.reach;
            tools
                .iter()
                .flat_map(|d| self.near(field, d, reach))
                .collect()
        });
        let in_reach = |k: &TileKey| reached.as_ref().is_none_or(|r| r.contains(k));
        let mut slow = BTreeSet::new();
        // Grains that came to lie on columns out of reach.
        let mut lying = Vec::new();
        for (key, a) in host.activity(&owners, look)? {
            if self.awake.contains_key(&key) {
                if a.fast as f32 <= FAST_SHARE * a.grains as f32 {
                    slow.insert(key);
                }
                let pushed: Vec<TileKey> = self.pushed(key, &a.press, &material).collect();
                self.pending.extend(pushed.into_iter().filter(in_reach));
            }
            let Some(block) = self.awake.get_mut(&key) else {
                if !in_reach(&key) {
                    // Now and then is enough, and each time the card sorts all grains.
                    let idle = a.grains > 0 && a.fast == 0;
                    if look.renew && self.config.freeze.is_some() && idle {
                        lying.push(key);
                    }
                } else if a.left > 0 {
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
                for (left, next) in a.sides.iter().zip(beyond(key)) {
                    if *left && in_reach(&next) {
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
        self.pending.retain(|k| !self.awake.contains_key(k));
        if look.renew && !self.awake.is_empty() {
            // Others may have moved the columns beside the grains.
            self.stale = true;
        }
        if host.strays() > 0 {
            (self.wide, self.stale) = (true, true);
        } else if self.wide && look.renew {
            self.wide = self.flown(host)?;
        }
        let mut near = BTreeSet::new();
        for d in tools {
            near.extend(self.near(field, d, self.config.margin + self.config.reserve));
        }
        let settled = |k: &TileKey| {
            let b = self.awake.get(k);
            b.is_none_or(|b| b.quiet >= self.config.rest_time)
        };
        let ready =
            |k: &&TileKey| !near.contains(k) && settled(k) && around(**k).all(|n| settled(&n));
        let mut close = BTreeSet::new();
        if let Some(freeze) = self.config.freeze {
            let hold = |d| self.near(field, d, freeze.distance);
            close.extend(tools.iter().flat_map(hold));
        }
        let freezes =
            |k: &&TileKey| self.config.freeze.is_some() && slow.contains(k) && !close.contains(k);
        let rests = |k: &&TileKey| ready(k) || freezes(k);
        let resting: Vec<TileKey> = self.awake.keys().filter(rests).copied().collect();
        self.stale |= !resting.is_empty();
        self.put_away(field, host, &owners, &resting, false)?;
        lying.retain(|k| !self.columns(*k).is_empty() && !self.awake.contains_key(k));
        self.gather(field, host, &lying)
    }

    /// Turns all grains back into columns, whether they move or not. With `anew` even
    /// untouched blocks are measured and counted.
    pub fn rest_all(
        &mut self,
        field: &mut Field,
        host: &mut impl GrainHost,
        anew: bool,
    ) -> Result<()> {
        self.knows(field)?;
        let all: Vec<TileKey> = self.awake.keys().copied().collect();
        let owners = Owners {
            side: self.side(),
            slack: f32::INFINITY,
            awake: all.clone(),
        };
        self.put_away(field, host, &owners, &all, anew)?;
        self.set_border(field, host)?;
        self.pick_up(field, host)
    }

    /// Lays grains that have come to lie on ground at rest onto their columns as loose soil.
    fn pick_up(&mut self, field: &mut Field, host: &mut impl GrainHost) -> Result<()> {
        if self.moving == 0 {
            return Ok(());
        }
        let home = |g: &Grain| self.block_of(f64::from(g.position.x), f64::from(g.position.z));
        let homes: BTreeSet<TileKey> = host.stresses()?.iter().map(home).collect();
        let homes: Vec<TileKey> = homes
            .into_iter()
            .filter(|k| !self.columns(*k).is_empty())
            .collect();
        self.gather(field, host, &homes)?;
        self.set_border(field, host)
    }

    /// Lays the grains over the resting blocks `homes`, which are in order, onto their columns.
    fn gather(
        &mut self,
        field: &mut Field,
        host: &mut impl GrainHost,
        homes: &[TileKey],
    ) -> Result<()> {
        if homes.is_empty() {
            return Ok(());
        }
        let mut awake: Vec<TileKey> = self.awake.keys().chain(homes).copied().collect();
        awake.sort_unstable();
        let owners = Owners {
            side: self.side(),
            slack: 0.5 * self.config.cell,
            awake,
        };
        let taken = host.take(&owners, homes)?;
        for g in taken.iter().flatten() {
            let [x, z] = [g.position.x, g.position.z].map(f64::from);
            let c = field
                .nearest(x, z)
                .ok_or_else(|| Error::Solver("worked field: a grain lies beside it".into()))?;
            field.add(c, self.grain_units, field.top_kind())?;
            self.moving -= 1;
        }
        self.stale = true;
        Ok(())
    }

    fn put_away(
        &mut self,
        field: &mut Field,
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
        let mut stacks = BTreeMap::new();
        for (key, grains) in resting.iter().zip(taken) {
            let Some(block) = self.awake.remove(key) else {
                continue;
            };
            if !anew && self.is_untouched(&block, &grains) {
                for dug in &block.dug {
                    field.bury(dug)?;
                }
                self.counts.untouched += 1;
                continue;
            }
            self.stack(*key, &block, &grains, &material, &mut stacks);
            self.counts.packed += 1;
        }
        self.pack(field, &stacks)
    }

    fn is_untouched(&self, block: &Block, grains: &[Grain]) -> bool {
        let limit = self.config.untouched * self.config.cell;
        grains.len() == block.places.len()
            && grains.iter().all(|g| {
                let place = block.places.get(g.id.wrapping_sub(block.first) as usize);
                place.is_some_and(|p| p.distance_squared(g.position) <= limit * limit)
            })
    }

    /// Sorts the grains of a block into its columns.
    fn stack(
        &self,
        key: TileKey,
        block: &Block,
        grains: &[Grain],
        material: &GranularMaterial,
        stacks: &mut Stacks,
    ) {
        let n = self.config.block;
        let wide = self.grid.spacing;
        let corner = [key.x, key.z].map(|k| f64::from(k) * self.side());
        let mut columns = vec![Stack::default(); n * n];
        for g in grains {
            let p = [g.position.x, g.position.z].map(f64::from);
            let at: [f64; 2] = std::array::from_fn(|a| (p[a] - corner[a]) / wide);
            let [i, k] = at.map(|v| (v.max(0.0) as usize).min(n - 1));
            let off = |v: f64, n: usize| (v - n as f64 - 0.5) * wide;
            let of = &mut columns[k * n + i];
            of.places
                .push([off(at[0], i), f64::from(g.position.y), off(at[1], k)]);
            of.crumbled += u32::from(material.cohesion_left(g.plastic) < 0.5);
        }
        stacks.extend(block.dug.iter().map(Dug::column).zip(columns));
    }

    /// Counts the grains of every column into it and gives it their height.
    fn pack(&self, field: &mut Field, stacks: &Stacks) -> Result<()> {
        // Heights tell the tilt of every column, and that its height: twice is enough.
        let level = |(c, s): (&Column, &Stack)| (*c, self.height_of(&s.places, [0.0; 2]));
        let mut heights: BTreeMap<Column, f64> = stacks.iter().map(level).collect();
        for _ in 0..2 {
            let of = |(c, s): (&Column, &Stack)| {
                (
                    *c,
                    self.height_of(&s.places, self.tilt(field, &heights, *c)),
                )
            };
            heights = stacks.iter().map(of).collect();
        }
        for ((c, stack), height) in stacks.iter().zip(heights.values()) {
            let units = stack.places.len() as u64 * u64::from(self.grain_units);
            let units = u32::try_from(units)
                .map_err(|_| Error::Solver("worked field: too many grains in a column".into()))?;
            field.fill(
                *c,
                units,
                stack.crumbled * self.grain_units,
                height.max(self.config.floor),
            )?;
        }
        Ok(())
    }

    /// Slope over a column of grains, whose surfaces lie at `heights`. Columns at rest beside it
    /// count, grains that still move do not.
    fn tilt(&self, field: &Field, heights: &BTreeMap<Column, f64>, c: Column) -> [f64; 2] {
        let steps = field.steps(c).map(|v| v as i64);
        std::array::from_fn(|axis| {
            let height = |sign: i64| {
                let mut next = steps;
                next[axis] += sign;
                let [Ok(i), Ok(k)] = next.map(usize::try_from) else {
                    return None;
                };
                let c = field.column(i, k)?;
                let [x, z] = field.position(c);
                let rests = || (!self.is_awake(x, z)).then(|| field.surface(c));
                heights.get(&c).copied().or_else(rests)
            };
            let (a, b) = (height(-1), height(1));
            let way = (i32::from(a.is_some()) + i32::from(b.is_some())).max(1);
            let own = heights[&c];
            let rise = b.unwrap_or(own) - a.unwrap_or(own);
            (rise / (f64::from(way) * self.grid.spacing)).clamp(-1.0, 1.0)
        })
    }

    /// Height over the middle of a column of grains, given by their places from that middle,
    /// under a surface with this tilt.
    fn height_of(&self, stack: &[[f64; 3]], tilt: [f64; 2]) -> f64 {
        let wide = self.grid.spacing;
        let spacing = f64::from(self.config.spacing);
        let round = (wide / spacing).round().powi(2) as usize;
        if stack.len() < 2 * round {
            return self.config.floor + stack.len() as f64 * spacing.powi(3) / (wide * wide);
        }
        let level = stack.iter().map(|g| g[1] - tilt[0] * g[0] - tilt[1] * g[2]);
        let mut level: Vec<f64> = level.collect();
        level.sort_by(|a, b| b.total_cmp(a));
        let mean = |from: usize| level[from..from + round].iter().sum::<f64>() / round as f64;
        // The uppermost grains lie half their own distance below the surface.
        mean(0) + 0.5 * (mean(0) - mean(round))
    }

    /// Part of the ground of `cells` cells from `first` that the solver has to know: as far as
    /// [`FLIGHT`] around the blocks that are grains, and all of it once one flew farther.
    fn window(&self, first: [f64; 2], cells: [usize; 2], all: bool) -> ([f64; 2], [usize; 2]) {
        let cell = f64::from(self.config.cell);
        let keys = || self.awake.keys().map(|k| [k.x, k.z]);
        if all || self.awake.is_empty() {
            return (first, cells);
        }
        // Whole blocks, as the solver counts its tiles from the corner of the window.
        let far = (FLIGHT / self.side()).ceil() as i32;
        let ends = [0, 1].map(|a| {
            let (low, high) = keys().fold((i32::MAX, i32::MIN), |(low, high), k| {
                (low.min(k[a]), high.max(k[a] + 1))
            });
            let at = |k: i32| {
                ((f64::from(k) * self.side() - first[a]) / cell)
                    .round()
                    .max(0.0)
            };
            let (from, to) = (at(low - far) as usize, at(high + far) as usize);
            (from.min(cells[a]), to.min(cells[a]))
        });
        let corner = [0, 1].map(|a| first[a] + ends[a].0 as f64 * cell);
        (corner, ends.map(|(from, to)| to - from))
    }

    /// Corner and cells of the field inside the solver's box.
    fn covered(&self, host: &impl GrainHost) -> ([f64; 2], [usize; 2]) {
        let cell = f64::from(self.config.cell);
        let wide = self.grid.spacing;
        let [low, high] = host.extent();
        let size = self.grid.size;
        let first: [f64; 2] = std::array::from_fn(|a| {
            let corner = self.grid.origin[a] - 0.5 * wide;
            let in_box = ((f64::from(low[a]) - corner) / cell - 1e-3).ceil().max(0.0);
            corner + in_box * cell
        });
        let cells: [usize; 2] = std::array::from_fn(|a| {
            let end = self.grid.origin[a] + (size[a] as f64 - 0.5) * wide;
            ((end.min(f64::from(high[a])) - first[a]) / cell + 1e-3)
                .floor()
                .max(0.0) as usize
        });
        (first, cells)
    }

    /// Whether a grain is beyond the ground around the blocks that are grains. True if the solver
    /// cannot tell where its grains are.
    fn flown(&self, host: &impl GrainHost) -> Result<bool> {
        let (first, cells) = self.covered(host);
        let (first, cells) = self.window(first, cells, false);
        let grains = host.stresses()?;
        let end = [0, 1].map(|a| first[a] + cells[a] as f64 * f64::from(self.config.cell));
        let beyond = |g: &Grain| {
            let at = [g.position.x, g.position.z].map(f64::from);
            (0..2).any(|a| at[a] < first[a] || at[a] > end[a])
        };
        Ok(grains.len() < host.moving() || grains.iter().any(beyond))
    }

    /// Hands the solver the columns at rest and the frozen grains under the others.
    fn set_border(&mut self, field: &Field, host: &mut impl GrainHost) -> Result<()> {
        self.stale = false;
        if self.awake.is_empty() && host.moving() == 0 {
            return host.set_border(HeldGround::new([0.0; 2], self.config.cell, [0, 0]), &[]);
        }
        let cell = f64::from(self.config.cell);
        let [low, high] = host.extent();
        let (first, cells) = self.covered(host);
        let (first, cells) = self.window(first, cells, self.wide);
        let mut solid = HeldGround::new(first.map(|v| v as f32), self.config.cell, cells);
        for (n, top) in solid.tops.iter_mut().enumerate() {
            let x = first[0] + ((n % cells[0]) as f64 + 0.5) * cell;
            let z = first[1] + ((n / cells[0]) as f64 + 0.5) * cell;
            if let Some(c) = field.nearest(x, z) {
                *top = field.surface(c) as f32;
            }
        }
        let mut edge: Vec<Grain> = Vec::new();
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

/// Blocks beyond the sides of one: -x, +x, -z, +z.
fn beyond(key: TileKey) -> [TileKey; 4] {
    [(0, -1), (0, 1), (-1, 0), (1, 0)].map(|(z, x)| TileKey {
        z: key.z + z,
        x: key.x + x,
    })
}
