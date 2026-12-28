//! Which tiles are grains and which are at rest, and the change between both.

use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use molla_core::{Error, Result};

use rayon::prelude::*;

use super::grain::Grain;
use super::held::HeldGround;
use super::load::load_radius;
use super::outline::Sweep;
use super::store::{KeptTile, TileKey, TileStore, shifted};
use super::surface::GivenGround;
use crate::material::GranularMaterial;

/// Motion of the grains in one tile.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Activity {
    pub grains: u32,
    /// Grains that have left their place. In a tile at rest, where grains are
    /// about to land, the sum of the decelerations with which they stop, m/s^2.
    pub left: u32,
    /// The same within two cells of each side: -x, +x, -z, +z.
    pub sides: [bool; 4],
    /// Mean way of the others from their places, in cells, then block by block that of
    /// those among them in the two topmost cells: along x, then z, [`BLOCK`] cells wide.
    pub way: Vec<Vec3>,
}

/// Cells along the side of the blocks of a tile whose creep is looked at one by one. The
/// grid hardly moves a patch that is smaller.
pub const BLOCK: usize = 2;

/// Which tile a grain belongs to: the one it lies in, or the one that is awake
/// beside it when the grain is only `slack` past the side of ground at rest.
#[derive(Clone, Debug, PartialEq)]
pub struct Owners {
    pub side: f64,
    pub slack: f32,
    /// Tiles that are grains, in order.
    pub awake: Vec<TileKey>,
}

impl Owners {
    pub fn owner(&self, p: Vec3) -> TileKey {
        let home = TileKey::of(p, self.side);
        let awake = |k: &TileKey| self.awake.binary_search(k).is_ok();
        if awake(&home) {
            return home;
        }
        let s = self.slack;
        [
            (-s, 0.0),
            (s, 0.0),
            (0.0, -s),
            (0.0, s),
            (-s, -s),
            (s, -s),
            (-s, s),
            (s, s),
        ]
        .iter()
        .map(|(x, z)| TileKey::of(p + Vec3::new(*x, 0.0, *z), self.side))
        .find(awake)
        .unwrap_or(home)
    }
}

/// How the motion of grains is measured. A grain has left its place when it has
/// been farther than `limit` from it for longer than `swing`: ground that swings
/// comes back in between, ground that slides does not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// Way from its place, in cells.
    pub limit: f32,
    /// Time it may be farther away, s.
    pub swing: f32,
    /// Width along each side of a tile that is measured on its own, m.
    pub strip: f32,
    /// Time since the last look, s.
    pub dt: f32,
    /// Whether every grain gets a new place after this look.
    pub renew: bool,
}

/// Solver that holds the grains of the tiles that are awake.
pub trait GrainHost {
    fn materials(&self) -> &[GranularMaterial];
    /// Adds all of `grains` or none of them.
    fn add(&mut self, grains: &[Grain]) -> Result<()>;
    /// Motion per tile, tiles in order. Every grain has a place. One that has
    /// left it, or has none yet, gets a new place where it is.
    fn activity(&mut self, owners: &Owners, look: Look) -> Result<Vec<(TileKey, Activity)>>;
    /// Grains that move, those of frozen ground left out.
    fn moving(&self) -> usize;
    /// Most grains it holds, moving and frozen.
    fn capacity(&self) -> usize {
        usize::MAX
    }
    /// Lowest and highest x and z that grains can reach.
    fn extent(&self) -> [[f32; 2]; 2] {
        [[f32::NEG_INFINITY; 2], [f32::INFINITY; 2]]
    }
    /// Grains beyond the solid ground at the last look.
    fn strays(&self) -> usize {
        0
    }
    /// Removes the grains of `tiles`, which are in order, and returns those of
    /// each. The solver alone says which tile a grain leaves with.
    fn take(&mut self, owners: &Owners, tiles: &[TileKey]) -> Result<Vec<Vec<Grain>>>;
    /// Replaces the ground at rest around the grains and its frozen edge grains.
    fn set_border(&mut self, solid: HeldGround, edge: &[Grain]) -> Result<()>;
}

/// Box of a tool or body that disturbs the ground, and its velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Disturber {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub velocity: [f32; 3],
    /// Weight it puts on the ground, N, and how fast that grows, N/s.
    pub load: f32,
    pub load_rate: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LivingConfig {
    pub ground: GivenGround,
    /// Grid cell of the solver, m.
    pub cell: f32,
    /// Gravity along -y, m/s^2.
    pub gravity: f32,
    /// Distance around a disturber inside which ground is grains, m.
    pub wake_margin: f32,
    /// Share of the ground's own stress that a load may add in a tile at rest.
    pub load_share: f32,
    /// Distance beyond the wake margin inside which grains do not rest, m.
    pub rest_margin: f32,
    /// Time ahead for which a disturber's path is woken, s.
    pub look_ahead: f32,
    /// Farthest a grain may be from its place in a quiet tile, in cells, for
    /// longer than `swing`; places are renewed every `rest_time`. In a tile that is
    /// not quiet, one at a side that is farther wakes the tile beyond it.
    pub still: f32,
    /// Share of the grains of a quiet tile that may leave their places in one
    /// `rest_time`: somewhere a single grain always rolls.
    pub strays: f32,
    /// Fastest that all grains of a quiet tile together, or those in the top two cells of
    /// any of its blocks, may move, in cells per second. Swing and single grains cancel out
    /// in it, creep does not.
    pub creep: f32,
    /// Time in which swinging ground comes back to its place, s; `None` takes a little more than the slowest swing of the
    /// ground, four times the way of a shear wave down through its layers.
    pub swing: Option<f32>,
    /// Time a tile stays quiet before it rests, s; at least a quarter more than `swing`.
    pub rest_time: f32,
    /// Distance from every disturber beyond which a tile rests even while some of
    /// its grains still creep, m. An approximation that bounds the ground awake
    /// behind a machine; motion left there is cut off and counted in
    /// [`GroundCounts::cut`]. `None` waits until the ground is quiet.
    pub rest_beyond: Option<f32>,
    /// Movement under which a tile that rests again counts as untouched, in cells.
    pub untouched: f32,
    /// Most memory for tiles at rest, bytes.
    pub memory_limit: u64,
}

impl LivingConfig {
    pub fn new(ground: GivenGround, cell: f32) -> Self {
        Self {
            ground,
            cell,
            gravity: 9.81,
            wake_margin: 20.0 * cell,
            load_share: 0.1,
            rest_margin: 4.0 * cell,
            look_ahead: 0.05,
            still: 0.1,
            strays: 0.002,
            creep: 0.02,
            swing: None,
            rest_time: 0.25,
            rest_beyond: None,
            untouched: 0.02,
            memory_limit: 4 << 30,
        }
    }
}

/// What keeps a tile of grains awake.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unrest {
    /// Time since more than a few grains left their places, s.
    pub quiet: f32,
    /// Grains that had left their places at the last look.
    pub left: u32,
    /// Speed of all grains together or of the fastest block at the top, in cells per second.
    pub creep: f32,
    pub settled: bool,
}

/// Mean way of the grains of a tile, and of those at the top of its blocks, over the time it has
/// been quiet. The slope of a line through it is their speed; swinging to and fro hardly tilts
/// the line.
#[derive(Clone, Debug, Default)]
struct Drift {
    /// Way up to the last time the grains got new places, in cells.
    past: Vec<Vec3>,
    way: Vec<(f32, Vec<Vec3>)>,
}

impl Drift {
    /// Notes the `way` at `time` and forgets what is older than two resting times.
    fn add(&mut self, time: f32, way: &[Vec3], rest_time: f32) {
        self.past.resize(way.len(), Vec3::ZERO);
        if self
            .way
            .last()
            .is_some_and(|w| time - w.0 < rest_time / 16.0)
        {
            return;
        }
        let far = self.past.iter().zip(way).map(|(past, way)| *past + *way);
        self.way.push((time, far.collect()));
        self.way.retain(|w| time - w.0 <= 2.0 * rest_time);
    }

    /// Notes that every grain has got a new place, `way` from its last one.
    fn renew(&mut self, way: &[Vec3]) {
        self.past.resize(way.len(), Vec3::ZERO);
        for (past, way) in self.past.iter_mut().zip(way) {
            *past += *way;
        }
    }

    /// The fastest of them.
    fn speed(&self) -> f32 {
        let n = self.way.len() as f32;
        let middle = self.way.iter().map(|w| w.0).sum::<f32>() / n;
        let spread: f32 = self.way.iter().map(|w| (w.0 - middle).powi(2)).sum();
        if spread <= 0.0 {
            return 0.0;
        }
        let lean = |i: usize| {
            let of = self
                .way
                .iter()
                .filter_map(|w| Some((w.0 - middle) * *w.1.get(i)?));
            of.sum::<Vec3>().length()
        };
        (0..self.past.len()).map(lean).fold(0.0, f32::max) / spread
    }
}

/// What a tile was before it woke.
#[derive(Clone, Debug)]
enum Record {
    Given { first_id: u32 },
    Kept(KeptTile),
}

#[derive(Clone, Debug)]
struct Awake {
    record: Record,
    quiet: f32,
    left: u32,
    /// Grains that have left since all got new places or the tile was last restless.
    gone: u32,
    drift: Drift,
    footing: Vec<Grain>,
}

/// A tile about to rest.
enum Packed {
    /// As given ground is anyway, with this many grains.
    Given(usize),
    /// As it was when it woke.
    Same(KeptTile),
    New(KeptTile),
}

/// Resting tile beside grains: its surface columns and the grains near its sides.
#[derive(Clone, Debug)]
struct Rim {
    tops: Vec<f32>,
    grains: Vec<Grain>,
}

/// Counts since the ground was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroundCounts {
    pub woken: u64,
    /// Tiles put to rest with a new shape.
    pub kept: u64,
    /// Tiles put to rest by `rest_beyond` while grains still moved.
    pub cut: u64,
    /// Tiles that rested again as they had been.
    pub untouched: u64,
    /// Steps in which a disturber reached into a tile at rest.
    pub missed: u64,
    /// Tiles that had to wake but found no room in the solver. One that still
    /// has to in the next step counts again.
    pub refused: u64,
}

/// Ground of any extent whose tiles are grains near disturbers and at rest elsewhere.
pub struct Living {
    config: LivingConfig,
    /// Weight of the lightest layer, N/m^3.
    unit_weight: f32,
    /// Time in which swinging ground comes back, s.
    swing: f32,
    /// Time since the grains got new places, s.
    since: f32,
    rest_time: f32,
    store: TileStore,
    awake: BTreeMap<TileKey, Awake>,
    rims: BTreeMap<TileKey, Rim>,
    pending: BTreeSet<TileKey>,
    next_id: u32,
    counts: GroundCounts,
    /// Grains the solver holds for the ground, and all grains of the tiles
    /// that are no longer as given.
    moving: usize,
    taken: usize,
    /// Bytes the last tile that found no room needs, and whether that was said.
    short: Option<u64>,
    told: bool,
    /// Whether it was said that the solver has no room for all tiles.
    crowded: bool,
    /// Tiles of solid ground laid out beside the ring around the grains, where
    /// thrown grains land.
    apron: i32,
    /// First and last tile, x and z, of the ring around the grains.
    window: Option<[[i32; 2]; 2]>,
}

/// Tiles of solid ground laid out at first beside the ring around the grains.
const APRON: i32 = 4;

/// Cells of frozen ground kept beside and under the grains: the reach of a grid node.
const REACH: f32 = 1.5;

fn around(key: TileKey) -> impl Iterator<Item = TileKey> {
    (-1..=1).flat_map(move |z| {
        (-1..=1)
            .filter(move |x| (z, *x) != (0, 0))
            .map(move |x| TileKey {
                z: key.z + z,
                x: key.x + x,
            })
    })
}

/// Period in which `ground` on a rigid floor swings to and fro at its slowest, s.
fn slowest_swing(ground: &GivenGround, materials: &[GranularMaterial]) -> f32 {
    let mut left = ground.spacing * ground.grains as f32;
    let mut time = 0.0;
    for (i, layer) in ground.layers.iter().enumerate() {
        let last = i + 1 == ground.layers.len();
        let thick = if last {
            left
        } else {
            layer.thickness.min(left)
        };
        let m = &materials[layer.material.0 as usize];
        time += thick * (m.density / m.lame().0).sqrt();
        left -= thick;
    }
    4.0 * time
}

impl Living {
    pub fn new(config: LivingConfig, materials: &[GranularMaterial]) -> Result<Self> {
        config.ground.validate(materials.len())?;
        let per_cell = config.cell / config.ground.spacing;
        let cells = config.ground.side() / f64::from(config.cell);
        let swing = config
            .swing
            .unwrap_or_else(|| 1.1 * slowest_swing(&config.ground, materials));
        let positive = [
            config.cell,
            config.gravity,
            config.wake_margin,
            config.load_share,
            config.still,
            config.creep,
        ];
        let whole = |v: f64| (v - v.round()).abs() < 1e-3 && v.round() >= 1.0;
        if positive.iter().any(|v| !(*v > 0.0 && v.is_finite()))
            || config.rest_margin < 0.0
            || config.look_ahead < 0.0
            || config.still > 0.4
            || !(0.0..1.0).contains(&config.strays)
            || swing < 0.0
            || !swing.is_finite()
            || !(config.rest_time > 0.0)
            || config
                .rest_beyond
                .is_some_and(|v| !(v >= config.wake_margin + config.rest_margin))
            || !whole(f64::from(per_cell))
            || !whole(cells)
            || cells < 4.5
        {
            return Err(Error::Build(
                "living ground needs positive margins and limits, grains still within 0.4 cells, a rest time above zero, no rest limit within the margins and tiles of 5 cells or more"
                    .into(),
            ));
        }
        let lightest = config
            .ground
            .layers
            .iter()
            .map(|l| materials[l.material.0 as usize].density)
            .fold(f32::INFINITY, f32::min);
        Ok(Self {
            unit_weight: lightest * config.gravity,
            swing,
            since: 0.0,
            rest_time: config.rest_time.max(1.25 * swing),
            store: TileStore::new(config.memory_limit),
            config,
            awake: BTreeMap::new(),
            rims: BTreeMap::new(),
            pending: BTreeSet::new(),
            next_id: 0,
            counts: GroundCounts::default(),
            moving: 0,
            taken: 0,
            short: None,
            told: false,
            crowded: false,
            apron: APRON,
            window: None,
        })
    }

    pub fn config(&self) -> &LivingConfig {
        &self.config
    }

    pub fn store(&self) -> &TileStore {
        &self.store
    }

    pub fn counts(&self) -> GroundCounts {
        self.counts
    }

    /// What keeps a tile of grains awake.
    pub fn unrest(&self, key: TileKey) -> Option<Unrest> {
        self.awake.get(&key).map(|t| Unrest {
            quiet: t.quiet,
            left: t.left,
            creep: t.drift.speed(),
            settled: self.is_quiet(t),
        })
    }

    /// Whether a tile has hardly moved for long enough, its grains one by one and
    /// all together.
    fn is_quiet(&self, tile: &Awake) -> bool {
        tile.quiet >= self.rest_time && tile.drift.speed() <= self.config.creep
    }

    /// Tiles that are grains, in order.
    pub fn awake(&self) -> impl Iterator<Item = TileKey> + '_ {
        self.awake.keys().copied()
    }

    pub fn is_awake(&self, key: TileKey) -> bool {
        self.awake.contains_key(&key)
    }

    fn corner(&self, key: TileKey) -> [f32; 2] {
        key.corner(self.config.ground.side())
    }

    /// Cells along one side of a tile.
    fn cells(&self) -> usize {
        (self.config.ground.side() / f64::from(self.config.cell)).round() as usize
    }

    /// Distance around `d` that must be grains: the wake margin, or the reach of
    /// the load it will have after the look-ahead time.
    pub fn margin(&self, d: &Disturber) -> f32 {
        let half = 0.5 * (d.max[0] - d.min[0]).min(d.max[2] - d.min[2]);
        self.config.wake_margin.max(self.load_reach(d) - half)
    }

    /// Reach of the load that `d` will have after the look-ahead time, from its middle, m.
    fn load_reach(&self, d: &Disturber) -> f32 {
        let load = d.load + d.load_rate.max(0.0) * self.config.look_ahead;
        let depth = self.config.ground.spacing * self.config.ground.grains as f32;
        load_radius(load, self.unit_weight, depth, self.config.load_share)
    }

    /// Distance over the ground between a tile and the box of `d`.
    fn gap(&self, key: TileKey, d: &Disturber) -> f32 {
        let [x, z] = self.corner(key);
        let side = self.config.ground.side() as f32;
        let along = |lo: f32, a: usize| (d.min[a] - lo - side).max(lo - d.max[a]).max(0.0);
        along(x, 0).hypot(along(z, 2))
    }

    /// Whether a tile lies farther than `rest_beyond` from every disturber.
    fn is_far(&self, key: TileKey, disturbers: &[Disturber]) -> bool {
        let Some(limit) = self.config.rest_beyond else {
            return false;
        };
        !disturbers.is_empty() && disturbers.iter().all(|d| self.gap(key, d) > limit)
    }

    /// Tiles within `margin` of the path of `d` over the look-ahead time.
    fn reached(&self, d: &Disturber, margin: f32) -> Vec<TileKey> {
        let ground = &self.config.ground;
        let t = self.config.look_ahead;
        let lo = |a: usize| d.min[a] + (d.velocity[a] * t).min(0.0) - margin;
        let hi = |a: usize| d.max[a] + (d.velocity[a] * t).max(0.0) + margin;
        let first = ground.tile_of(f64::from(lo(0)), f64::from(lo(2)));
        let last = ground.tile_of(f64::from(hi(0)), f64::from(hi(2)));
        let mut out = Vec::new();
        for z in first.z..=last.z {
            for x in first.x..=last.x {
                let key = TileKey { z, x };
                if lo(1) <= self.highest(key) {
                    out.push(key);
                }
            }
        }
        out
    }

    /// Highest point of the ground at rest in a tile; for given ground, over
    /// its corners and centre.
    fn highest(&self, key: TileKey) -> f32 {
        if let Some(t) = self.store.get(key) {
            return t.tops().iter().copied().fold(f32::NEG_INFINITY, f32::max);
        }
        let side = self.config.ground.side();
        [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)]
            .iter()
            .map(|(a, b)| {
                let x = (f64::from(key.x) + a) * side;
                let z = (f64::from(key.z) + b) * side;
                self.config.ground.surface.height(x, z) as f32
            })
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// Tiles that `d` wakes with `more` added to its margins. Without a `sweep` everything
    /// within the margin of its box; with one, what its surface comes close to within the wake
    /// margin and what its load reaches from its footprint.
    fn disturbed(&self, d: &Disturber, sweep: Option<&Sweep>, more: f32) -> Vec<TileKey> {
        let points = sweep.map_or(&[][..], |s| &s.points);
        let Some(first) = points.first() else {
            return self.reached(d, self.margin(d) + more);
        };
        // a part of the surface may be this far from the nearest point
        let margin = self.config.wake_margin + more + 1.5 * self.config.cell;
        let load = self.load_reach(d) + more;
        // everything that can come into question
        let (low, high) = points
            .iter()
            .fold((*first, *first), |(a, b), p| (a.min(*p), b.max(*p)));
        let path = Disturber {
            min: low.to_array(),
            max: high.to_array(),
            velocity: [0.0; 3],
            ..*d
        };
        let all = self.reached(&path, margin.max(load));
        let Some(first) = all.first() else {
            return all;
        };
        let (z0, z1) = (first.z, all.last().unwrap_or(first).z);
        let x0 = all.iter().map(|k| k.x).min().unwrap_or(first.x);
        let x1 = all.iter().map(|k| k.x).max().unwrap_or(first.x);
        let wide = (x1 - x0 + 1) as usize;
        let at = |k: &TileKey| (k.z - z0) as usize * wide + (k.x - x0) as usize;
        let mut tops = vec![f32::NEG_INFINITY; wide * (z1 - z0 + 1) as usize];
        for k in &all {
            tops[at(k)] = self.highest(*k);
        }
        let highest = tops.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let side = self.config.ground.side() as f32;
        let mut woken = vec![false; tops.len()];
        // box of what is in the ground, or its lowest point if nothing is
        let mut foot = [[f32::INFINITY; 2], [f32::NEG_INFINITY; 2]];
        let mut lowest = points[0];
        for p in points {
            if p.y < lowest.y {
                lowest = *p;
            }
            if p.y > highest + margin {
                continue;
            }
            let key = self.config.ground.tile_of(f64::from(p.x), f64::from(p.z));
            let inside = (x0..=x1).contains(&key.x) && (z0..=z1).contains(&key.z);
            if inside && p.y <= tops[at(&key)] {
                foot[0] = [foot[0][0].min(p.x), foot[0][1].min(p.z)];
                foot[1] = [foot[1][0].max(p.x), foot[1][1].max(p.z)];
            }
            let tile = |v: f32| (v / side).floor() as i32;
            for z in tile(p.z - margin).max(z0)..=tile(p.z + margin).min(z1) {
                for x in tile(p.x - margin).max(x0)..=tile(p.x + margin).min(x1) {
                    let k = TileKey { z, x };
                    let i = at(&k);
                    if woken[i] {
                        continue;
                    }
                    let [cx, cz] = [x, z].map(|v| v as f32 * side);
                    let gap = Vec3::new(
                        (cx - p.x).max(p.x - cx - side).max(0.0),
                        (p.y - tops[i]).max(0.0),
                        (cz - p.z).max(p.z - cz - side).max(0.0),
                    );
                    woken[i] = gap.length_squared() <= margin * margin;
                }
            }
        }
        if foot[0][0] > foot[1][0] {
            foot = [[lowest.x, lowest.z]; 2];
        }
        let half = 0.5 * (foot[1][0] - foot[0][0]).min(foot[1][1] - foot[0][1]);
        let press = Disturber {
            min: [foot[0][0], low.y, foot[0][1]],
            max: [foot[1][0], high.y, foot[1][1]],
            ..path
        };
        all.into_iter()
            .filter(|k| woken[at(k)] || (d.load > 0.0 && self.gap(*k, &press) <= load - half))
            .collect()
    }

    /// Turns the ground near `disturbers` into grains. Call before every step.
    pub fn wake(&mut self, host: &mut impl GrainHost, disturbers: &[Disturber]) -> Result<()> {
        self.wake_near(host, disturbers, &[])
    }

    /// The same with the way of the surface of every disturber, in the same order: only what it
    /// comes close to wakes, not all that is near the box.
    pub fn wake_near(
        &mut self,
        host: &mut impl GrainHost,
        disturbers: &[Disturber],
        sweeps: &[Sweep],
    ) -> Result<()> {
        let mut want = std::mem::take(&mut self.pending);
        for (i, d) in disturbers.iter().enumerate() {
            want.extend(self.disturbed(d, sweeps.get(i), 0.0));
        }
        want.retain(|k| !self.awake.contains_key(k));
        if want.is_empty() {
            return Ok(());
        }
        let want = self.that_fit(want, disturbers, host.capacity());
        if want.is_empty() {
            return Ok(());
        }
        let materials = host.materials().to_vec();
        let gravity = self.config.gravity;
        let mut next_id = self.next_id;
        let per_tile = self.config.ground.grains_per_tile() as u32;
        let plan: Vec<(TileKey, u32)> = want
            .iter()
            .map(|&key| {
                let first_id = next_id;
                if self.store.get(key).is_none() {
                    next_id = next_id.wrapping_add(per_tile);
                }
                (key, first_id)
            })
            .collect();
        let layers = (REACH * self.config.cell / self.config.ground.spacing).ceil() as u32;
        let made: Vec<(Vec<Grain>, Awake)> = plan
            .par_iter()
            .map(|&(key, first_id)| {
                let corner = self.corner(key);
                let (grains, record) = match self.store.get(key) {
                    Some(t) => (shifted(t.grains(), corner), Record::Kept(t.clone())),
                    None => {
                        let tile = self.config.ground.tile(key, first_id, &materials, gravity);
                        let given = Record::Given { first_id };
                        (shifted(tile.into_iter(), corner), given)
                    }
                };
                let footing = self.config.ground.footing(key, layers, &materials, gravity);
                let awake = Awake {
                    record,
                    quiet: 0.0,
                    left: 0,
                    gone: 0,
                    drift: Drift::default(),
                    footing: shifted(footing.into_iter(), corner),
                };
                (grains, awake)
            })
            .collect();
        let (parts, woken): (Vec<_>, Vec<_>) = made.into_iter().unzip();
        let grains = parts.concat();
        if let Err(e) = host.add(&grains) {
            self.pending = want;
            return Err(e);
        }
        self.next_id = next_id;
        self.counts.woken += woken.len() as u64;
        self.moving += grains.len();
        for ((key, _), tile) in plan.into_iter().zip(woken) {
            if self.store.take(key).is_none() {
                self.taken += self.config.ground.grains_per_tile();
            }
            self.awake.insert(key, tile);
        }
        self.update_border(host, &materials)
    }

    /// Those of the tiles `want` that the solver has room for with the frozen
    /// grains around them, nearest to a disturber first. The rest is counted
    /// and stays solid ground.
    fn that_fit(
        &mut self,
        want: BTreeSet<TileKey>,
        disturbers: &[Disturber],
        capacity: usize,
    ) -> BTreeSet<TileKey> {
        let ground = &self.config.ground;
        let columns = ground.columns as usize;
        let layers = (REACH * self.config.cell / ground.spacing).ceil() as usize;
        let tile = ground.grains_per_tile() + layers * columns * columns;
        let side = layers * (columns + layers) * ground.grains as usize;
        let mut taken: BTreeSet<TileKey> = self.awake.keys().copied().collect();
        // sides of a tile with solid ground beyond them
        let open = |taken: &BTreeSet<TileKey>, k: &TileKey| {
            [(0, -1), (0, 1), (-1, 0), (1, 0)]
                .iter()
                .filter(|(z, x)| {
                    !taken.contains(&TileKey {
                        z: k.z + z,
                        x: k.x + x,
                    })
                })
                .count()
        };
        let mut edges: usize = taken.iter().map(|k| open(&taken, k)).sum();
        let need = |tiles: usize, edges: usize| tiles * tile + edges * side;
        // enough for all of them apart from each other
        if need(taken.len() + want.len(), edges + 4 * want.len()) <= capacity {
            return want;
        }
        let gap = |k: &TileKey| {
            let gaps = disturbers.iter().map(|d| self.gap(*k, d));
            gaps.fold(f32::INFINITY, f32::min)
        };
        let mut order: Vec<(f32, TileKey)> = want.iter().map(|k| (gap(k), *k)).collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut fit = BTreeSet::new();
        for (_, k) in &order {
            let beside = open(&taken, k);
            let more = edges + beside - (4 - beside);
            if need(taken.len() + 1, more) > capacity {
                break;
            }
            edges = more;
            taken.insert(*k);
            fit.insert(*k);
        }
        let refused = order.len() - fit.len();
        let grains = ground.grains_per_tile();
        self.counts.refused += refused as u64;
        if refused > 0 && !self.crowded {
            self.crowded = true;
            eprintln!(
                "molla: living ground: no room for all ground that has to wake: {} tiles of {grains} grains wanted to, the nearest {} did, the others stay solid; GranularConfig::max_particles allows {capacity} grains",
                order.len(),
                fit.len()
            );
        }
        fit
    }

    /// Tiles at rest that grains have reached or are about to hit, and those around
    /// that feel the blow: it presses like a tool, together with what lands beside it.
    fn hit(&self, activity: &[(TileKey, Activity)]) -> Vec<TileKey> {
        let blows: BTreeMap<TileKey, u32> = activity
            .iter()
            .filter(|(k, _)| !self.awake.contains_key(k))
            .map(|(k, a)| (*k, a.left))
            .collect();
        let ground = &self.config.ground;
        let grain = self.unit_weight / self.config.gravity * ground.spacing.powi(3);
        let depth = ground.spacing * ground.grains as f32;
        let mut out = Vec::new();
        for (key, own) in &blows {
            let beside: u32 = around(*key).filter_map(|k| blows.get(&k)).sum();
            let force = own.saturating_add(beside) as f32 * grain;
            let radius = load_radius(force, self.unit_weight, depth, self.config.load_share);
            // from the middle of the tile, a small blow stays inside it
            let reach = (f64::from(radius) / ground.side()).round() as i32;
            for (z, x) in (-reach..=reach).flat_map(|z| (-reach..=reach).map(move |x| (z, x))) {
                let near = TileKey {
                    z: key.z + z,
                    x: key.x + x,
                };
                if !self.awake.contains_key(&near) {
                    out.push(near);
                }
            }
        }
        out
    }

    /// Puts quiet tiles away and marks tiles that moving grains have reached.
    /// Call after every step of `dt` seconds.
    pub fn rest(
        &mut self,
        host: &mut impl GrainHost,
        disturbers: &[Disturber],
        dt: f32,
    ) -> Result<()> {
        self.rest_away(host, disturbers, &[], dt)
    }

    /// The same with the way of the surface of every disturber, as in [`wake_near`](Self::wake_near).
    pub fn rest_away(
        &mut self,
        host: &mut impl GrainHost,
        disturbers: &[Disturber],
        sweeps: &[Sweep],
        dt: f32,
    ) -> Result<()> {
        let owners = Owners {
            side: self.config.ground.side(),
            slack: 0.5 * self.config.cell,
            awake: self.awake.keys().copied().collect(),
        };
        // way is counted over one resting time: a place kept longer would add up
        // creep far too slow to see, until no tile is ever quiet
        self.since += dt;
        let look = Look {
            limit: self.config.still,
            swing: self.swing,
            strip: 2.0 * self.config.cell,
            dt,
            renew: self.since >= self.rest_time,
        };
        if look.renew {
            self.since = 0.0;
        }
        let far: BTreeSet<TileKey> = owners
            .awake
            .iter()
            .filter(|k| self.is_far(**k, disturbers))
            .copied()
            .collect();
        let mut activity = host.activity(&owners, look)?;
        // grains fly beyond the solid ground around: it grows, and where they are
        // about to land is seen now, not one look too late
        let mut strays = usize::MAX;
        while host.strays() > 0 && host.strays() < strays {
            strays = host.strays();
            self.apron = self.apron.saturating_mul(2);
            let materials = host.materials().to_vec();
            self.update_border(host, &materials)?;
            let again = Look {
                renew: false,
                ..look
            };
            let landing = host.activity(&owners, again)?;
            activity.retain(|(k, _)| self.awake.contains_key(k));
            activity.extend(
                landing
                    .into_iter()
                    .filter(|(k, _)| !self.awake.contains_key(k)),
            );
            activity.sort_by_key(|(k, _)| *k);
        }
        self.pending.extend(self.hit(&activity));
        for (key, a) in activity {
            let Some(tile) = self.awake.get_mut(&key) else {
                continue;
            };
            tile.left = a.left;
            tile.gone += a.left;
            if tile.gone as f32 > self.config.strays * a.grains as f32 {
                tile.quiet = 0.0;
                tile.gone = 0;
                tile.drift = Drift::default();
            } else {
                tile.quiet += dt;
                tile.drift.add(tile.quiet, &a.way, self.rest_time);
            }
            if look.renew {
                tile.gone = 0;
                tile.drift.renew(&a.way);
            }
            let wakes = tile.quiet == 0.0 && !far.contains(&key);
            let beyond = [(0, -1), (0, 1), (-1, 0), (1, 0)];
            for (left, (z, x)) in a.sides.iter().zip(beyond) {
                let next = TileKey {
                    z: key.z + z,
                    x: key.x + x,
                };
                if wakes && *left && !self.awake.contains_key(&next) {
                    self.pending.insert(next);
                }
            }
        }
        let mut near = BTreeSet::new();
        for (i, d) in disturbers.iter().enumerate() {
            let sweep = sweeps.get(i);
            near.extend(self.disturbed(d, sweep, self.config.rest_margin));
            if self.touches_rest(d, sweep) {
                self.counts.missed += 1;
            }
        }
        let settled = |k: &TileKey| {
            self.awake
                .get(k)
                .is_none_or(|t| self.is_quiet(t) || far.contains(k))
        };
        let resting: Vec<TileKey> = self
            .awake
            .keys()
            .filter(|k| !near.contains(k) && settled(k) && around(**k).all(|n| settled(&n)))
            .copied()
            .collect();
        let full = |more: u64| self.store.bytes() + more > self.store.limit();
        if resting.is_empty() || self.short.is_some_and(full) {
            return self.check_grains(host);
        }
        let materials = host.materials().to_vec();
        let before = host.moving();
        let taken = host.take(&owners, &resting)?;
        let grains: usize = taken.iter().map(Vec::len).sum();
        if taken.len() != resting.len() || before != host.moving() + grains {
            return Err(Error::Build(format!(
                "living ground: {} grains left the solver and {grains} came to rest",
                before - host.moving().min(before)
            )));
        }
        self.moving -= grains;
        let packed: Vec<Result<Packed>> = resting
            .par_iter()
            .zip(&taken)
            .map(|(k, grains)| self.pack(*k, grains, &materials))
            .collect();
        let mut tiles = resting.into_iter().zip(taken);
        for packed in packed {
            let Some((key, grains)) = tiles.next() else {
                break;
            };
            let moved = self.awake.get(&key);
            let moved = moved.is_some_and(|t| !self.is_quiet(t));
            let stored = packed.and_then(|p| self.put_away(key, p));
            self.counts.cut += u64::from(moved && matches!(stored, Ok(true)));
            if !matches!(stored, Ok(true)) {
                let back: Vec<Grain> = grains
                    .into_iter()
                    .chain(tiles.flat_map(|(_, g)| g))
                    .collect();
                host.add(&back)?;
                self.moving += back.len();
                stored?;
                break;
            }
        }
        self.check_grains(host)?;
        self.update_border(host, &materials)
    }

    /// Compares the grains of a tile with what it was and packs them.
    fn pack(
        &self,
        key: TileKey,
        grains: &[Grain],
        materials: &[GranularMaterial],
    ) -> Result<Packed> {
        let Some(tile) = self.awake.get(&key) else {
            return Ok(Packed::Given(0));
        };
        let corner = self.corner(key);
        let local = shifted(grains.iter().copied(), [-corner[0], -corner[1]]);
        let gravity = self.config.gravity;
        let before: Vec<Grain> = match &tile.record {
            Record::Given { first_id } => {
                self.config.ground.tile(key, *first_id, materials, gravity)
            }
            Record::Kept(t) => t.grains().collect(),
        };
        Ok(if !self.is_untouched(&before, &local) {
            let side = self.config.ground.side() as f32;
            Packed::New(KeptTile::new(&local, side, self.cells())?)
        } else if let Record::Kept(t) = &tile.record {
            Packed::Same(t.clone())
        } else {
            Packed::Given(before.len())
        })
    }

    /// Stores one tile. Without room for it nothing changes and the answer is no.
    fn put_away(&mut self, key: TileKey, packed: Packed) -> Result<bool> {
        let same = !matches!(packed, Packed::New(_));
        match packed {
            Packed::Given(grains) => self.taken -= grains,
            Packed::Same(t) | Packed::New(t) => {
                if !self.has_room(t.bytes()) {
                    return Ok(false);
                }
                self.store.put(key, t)?;
            }
        }
        self.counts.untouched += u64::from(same);
        self.counts.kept += u64::from(!same);
        self.awake.remove(&key);
        Ok(true)
    }

    /// Whether a tile of `more` bytes fits the memory for ground at rest; says
    /// so once when it does not.
    fn has_room(&mut self, more: u64) -> bool {
        let (used, limit) = (self.store.bytes(), self.store.limit());
        if used + more <= limit {
            self.short = None;
            return true;
        }
        if !self.told {
            self.told = true;
            let mb = |b: u64| b as f64 * 1e-6;
            eprintln!(
                "molla: living ground: memory for ground at rest is full: {:.1} MB needed, {:.1} MB allowed by LivingConfig::memory_limit; ground that has moved stays grains and steps take longer",
                mb(used + more),
                mb(limit)
            );
        }
        self.short = Some(more);
        false
    }

    /// Whether ground stayed solid because the solver had no room for its grains.
    pub fn is_crowded(&self) -> bool {
        self.crowded
    }

    /// Whether ground stays grains because the memory for ground at rest is full.
    pub fn is_full(&self) -> bool {
        self.short.is_some()
    }

    /// An error when grains taken from the ground are neither in the solver nor
    /// at rest.
    fn check_grains(&self, host: &impl GrainHost) -> Result<()> {
        let (held, resting) = (host.moving(), self.store.grains());
        if held < self.moving || self.moving + resting != self.taken {
            return Err(Error::Build(format!(
                "living ground: of {} grains taken from the ground {} are held and {resting} rest; the solver has {held}",
                self.taken, self.moving
            )));
        }
        Ok(())
    }

    fn is_untouched(&self, before: &[Grain], now: &[Grain]) -> bool {
        let limit = self.config.untouched * self.config.cell;
        let mut sorted: Vec<&Grain> = now.iter().collect();
        sorted.sort_by_key(|g| g.id);
        before.len() == now.len()
            && before.iter().zip(sorted).all(|(a, b)| {
                a.id == b.id && (a.position - b.position).length_squared() <= limit * limit
            })
    }

    /// Whether the box of `d` reaches below the surface of a tile at rest.
    fn touches_rest(&self, d: &Disturber, sweep: Option<&Sweep>) -> bool {
        let ground = &self.config.ground;
        if let Some(s) = sweep.filter(|s| s.now > 0) {
            return s.points[..s.now].iter().any(|p| {
                let key = ground.tile_of(f64::from(p.x), f64::from(p.z));
                !self.awake.contains_key(&key) && p.y <= self.highest(key) - self.config.cell
            });
        }
        let first = ground.tile_of(f64::from(d.min[0]), f64::from(d.min[2]));
        let last = ground.tile_of(f64::from(d.max[0]), f64::from(d.max[2]));
        (first.z..=last.z).any(|z| {
            (first.x..=last.x).any(|x| {
                let key = TileKey { z, x };
                !self.awake.contains_key(&key) && d.min[1] <= self.highest(key)
            })
        })
    }

    fn rim(&self, key: TileKey, materials: &[GranularMaterial]) -> Result<Rim> {
        let side = self.config.ground.side() as f32;
        let made;
        let tile = match self.store.get(key) {
            Some(t) => t,
            None => {
                let g = self
                    .config
                    .ground
                    .tile(key, 0, materials, self.config.gravity);
                made = KeptTile::new(&g, side, self.cells())?;
                &made
            }
        };
        let width = REACH * self.config.cell;
        let near = |v: f32| v <= width || v >= side - width;
        let rim = tile
            .grains()
            .filter(|g| near(g.position.x) || near(g.position.z));
        Ok(Rim {
            grains: shifted(rim, self.corner(key)),
            tops: tile.tops().to_vec(),
        })
    }

    /// Hands the solver the ground at rest beside and under the grains.
    fn update_border(
        &mut self,
        host: &mut impl GrainHost,
        materials: &[GranularMaterial],
    ) -> Result<()> {
        let ring: BTreeSet<TileKey> = self
            .awake
            .keys()
            .flat_map(|k| around(*k))
            .filter(|k| !self.awake.contains_key(k))
            .collect();
        self.rims.retain(|k, _| ring.contains(k));
        let new: Vec<TileKey> = ring
            .iter()
            .filter(|k| !self.rims.contains_key(k))
            .copied()
            .collect();
        let rims: Vec<Rim> = new
            .par_iter()
            .map(|k| self.rim(*k, materials))
            .collect::<Result<_>>()?;
        self.rims.extend(new.into_iter().zip(rims));
        let all = || self.awake.keys().chain(&ring);
        if !self.awake.is_empty() {
            let min = all().fold([i32::MAX; 2], |m, k| [m[0].min(k.x), m[1].min(k.z)]);
            let max = all().fold([i32::MIN; 2], |m, k| [m[0].max(k.x), m[1].max(k.z)]);
            self.window = Some([min, max]);
        }
        // grains in the air keep the ground they were thrown from under them
        let Some([min, max]) = self.window.filter(|_| host.moving() > 0) else {
            let none = HeldGround::new([0.0; 2], self.config.cell, [0, 0]);
            return host.set_border(none, &[]);
        };
        let side = self.config.ground.side();
        let [low, high] = host.extent();
        let tile = |v: f32| (f64::from(v) / side).floor() as i32;
        let min = std::array::from_fn::<_, 2, _>(|a| {
            (min[a].saturating_sub(self.apron))
                .max(tile(low[a]))
                .min(min[a])
        });
        let max = std::array::from_fn::<_, 2, _>(|a| {
            (max[a].saturating_add(self.apron))
                .min(tile(high[a]))
                .max(max[a])
        });
        let n = self.cells();
        let size = [
            (max[0] - min[0] + 1) as usize * n,
            (max[1] - min[1] + 1) as usize * n,
        ];
        let origin = self.corner(TileKey {
            z: min[1],
            x: min[0],
        });
        let mut solid = HeldGround::new(origin, self.config.cell, size);
        let half = 0.5 * f64::from(self.config.cell);
        let every =
            (min[1]..=max[1]).flat_map(|z| (min[0]..=max[0]).map(move |x| TileKey { z, x }));
        for key in every {
            let tops = match (self.rims.get(&key), self.store.get(key)) {
                (Some(r), _) => Some(&r.tops[..]),
                (None, Some(t)) => Some(t.tops()),
                (None, None) => None,
            };
            let awake = self.awake.contains_key(&key);
            let corner = [
                f64::from(key.x) * self.config.ground.side(),
                f64::from(key.z) * self.config.ground.side(),
            ];
            for k in 0..n {
                for i in 0..n {
                    let x = corner[0] + f64::from(self.config.cell) * i as f64 + half;
                    let z = corner[1] + f64::from(self.config.cell) * k as f64 + half;
                    let bottom = self.config.ground.bottom(x, z) as f32;
                    let top = match tops {
                        _ if awake => bottom,
                        Some(t) => t[k * n + i].max(bottom),
                        None => self.config.ground.surface.height(x, z) as f32,
                    };
                    let a = (key.x - min[0]) as usize * n + i;
                    let b = (key.z - min[1]) as usize * n + k;
                    solid.tops[b * size[0] + a] = top;
                }
            }
        }
        let width = REACH * self.config.cell;
        let side = self.config.ground.side() as f32;
        let mut edge = Vec::new();
        for (key, rim) in &self.rims {
            let beside: Vec<[f32; 2]> = around(*key)
                .filter(|k| self.awake.contains_key(k))
                .map(|k| self.corner(k))
                .collect();
            edge.extend(rim.grains.iter().filter(|g| {
                let p = g.position;
                beside.iter().any(|c| {
                    p.x >= c[0] - width
                        && p.x <= c[0] + side + width
                        && p.z >= c[1] - width
                        && p.z <= c[1] + side + width
                })
            }));
        }
        for tile in self.awake.values() {
            edge.extend(&tile.footing);
        }
        host.set_border(solid, &edge)
    }

    /// Height of the ground at rest over `(x, z)`; `None` where it is grains.
    pub fn resting_height(&self, x: f64, z: f64) -> Option<f32> {
        let ground = &self.config.ground;
        let key = ground.tile_of(x, z);
        if self.awake.contains_key(&key) {
            return None;
        }
        let Some(tile) = self.store.get(key) else {
            return Some(ground.surface.height(x, z) as f32);
        };
        let n = self.cells();
        let cell = f64::from(self.config.cell);
        let along = |v: f64, k: i32| {
            let u = (v - f64::from(k) * ground.side()) / cell - 0.5;
            let i = u.floor().clamp(0.0, (n - 2) as f64);
            (i as usize, (u - i).clamp(0.0, 1.0) as f32)
        };
        let (i, a) = along(x, key.x);
        let (k, b) = along(z, key.z);
        let bottom = ground.bottom(x, z) as f32;
        let at = |i: usize, k: usize| tile.tops()[k * n + i].max(bottom);
        let low = at(i, k) * (1.0 - a) + at(i + 1, k) * a;
        let high = at(i, k + 1) * (1.0 - a) + at(i + 1, k + 1) * a;
        Some(low * (1.0 - b) + high * b + 0.2 * ground.spacing)
    }

    /// Grains of a tile at rest, in the frame of the world.
    pub fn resting_grains(&self, key: TileKey, materials: &[GranularMaterial]) -> Vec<Grain> {
        let corner = self.corner(key);
        match self.store.get(key) {
            Some(t) => shifted(t.grains(), corner),
            None => shifted(
                self.config
                    .ground
                    .tile(key, 0, materials, self.config.gravity)
                    .into_iter(),
                corner,
            ),
        }
    }
}

impl Activity {
    /// Counts a grain at `local` in a tile of side `side`. One without a place
    /// so far is `new`: it counts as moving but wakes no other tile. It wakes the
    /// one beyond a side only where it `touches` the ground there.
    pub fn count(
        &mut self,
        local: Vec3,
        side: f32,
        strip: f32,
        left: bool,
        new: bool,
        touches: [bool; 4],
    ) {
        self.grains += 1;
        self.left += u32::from(left | new);
        let near = [
            local.x < strip,
            local.x > side - strip,
            local.z < strip,
            local.z > side - strip,
        ];
        for (i, s) in self.sides.iter_mut().enumerate() {
            *s |= near[i] & touches[i] & left;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_and_deep_ground_swings_slower() {
        let soft = GranularMaterial {
            youngs: 2.6e5,
            poisson: 0.3,
            density: 1600.0,
            ..GranularMaterial::dry_sand()
        };
        let hard = GranularMaterial {
            youngs: 2.6e7,
            ..soft
        };
        let layer = |thickness, material| super::super::surface::GroundLayer {
            thickness,
            material: crate::MaterialId(material),
            tag: 0,
        };
        let mut ground = GivenGround {
            surface: super::super::surface::GivenSurface::Flat(0.0),
            layers: vec![layer(0.1, 0)],
            spacing: 0.01,
            columns: 16,
            grains: 40,
            seed: 1,
        };
        // shear waves run at 7.906 m/s in the soft ground, ten times that in the hard
        let materials = [soft, hard];
        let time = slowest_swing(&ground, &materials);
        assert!((time - 1.6 / 7.906).abs() < 1e-4, "{time}");
        ground.layers.push(layer(0.1, 1));
        let time = slowest_swing(&ground, &materials);
        assert!((time - 4.0 * (0.1 + 0.03) / 7.906).abs() < 1e-4, "{time}");
    }

    #[test]
    fn a_grain_just_past_a_side_stays_with_the_tile_that_is_awake() {
        let owners = Owners {
            side: 0.2,
            slack: 0.01,
            awake: vec![TileKey { z: 0, x: 0 }],
        };
        let at = |x: f32, z: f32| owners.owner(Vec3::new(x, 0.0, z));
        let own = TileKey { z: 0, x: 0 };
        for (x, z) in [
            (0.1, 0.1),
            (0.205, 0.1),
            (-0.005, 0.1),
            (0.205, 0.207),
            (0.1, -0.009),
        ] {
            assert_eq!(at(x, z), own, "{x} {z}");
        }
        assert_eq!(at(0.215, 0.1), TileKey { z: 0, x: 1 });
        assert_eq!(at(0.1, -0.02), TileKey { z: -1, x: 0 });
    }
}
