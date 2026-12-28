//! Which tiles are grains and which are at rest, and the change between both.

use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use molla_core::{Error, Result};

use super::grain::Grain;
use super::held::HeldGround;
use super::load::load_radius;
use super::store::{KeptTile, TileKey, TileStore, shifted};
use super::surface::GivenGround;
use crate::material::GranularMaterial;

/// Motion of the grains in one tile.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Activity {
    pub grains: u32,
    /// Fastest grain, m/s.
    pub speed: f32,
    /// Fastest grain within two cells of each side: -x, +x, -z, +z.
    pub sides: [f32; 4],
}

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

/// Solver that holds the grains of the tiles that are awake.
pub trait GrainHost {
    fn materials(&self) -> &[GranularMaterial];
    /// Adds all of `grains` or none of them.
    fn add(&mut self, grains: &[Grain]) -> Result<()>;
    /// Motion per tile, tiles in order; `strip` is the width along each side
    /// that is measured on its own.
    fn activity(&mut self, owners: &Owners, strip: f32) -> Result<Vec<(TileKey, Activity)>>;
    /// Grains that move, those of frozen ground left out.
    fn moving(&self) -> usize;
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
    /// Speed under which every grain of a tile counts as quiet, m/s.
    pub rest_speed: f32,
    /// Time a tile stays quiet before it rests, s.
    pub rest_time: f32,
    /// Speed of grains at a tile's side that wakes the tile beyond it, m/s.
    pub spread_speed: f32,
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
            rest_speed: 0.01,
            rest_time: 0.25,
            spread_speed: 0.05,
            untouched: 0.02,
            memory_limit: 4 << 30,
        }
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
    footing: Vec<Grain>,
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
    /// Tiles that rested again as they had been.
    pub untouched: u64,
    /// Steps in which a disturber reached into a tile at rest.
    pub missed: u64,
}

/// Ground of any extent whose tiles are grains near disturbers and at rest elsewhere.
pub struct Living {
    config: LivingConfig,
    /// Weight of the lightest layer, N/m^3.
    unit_weight: f32,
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
}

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

impl Living {
    pub fn new(config: LivingConfig, materials: &[GranularMaterial]) -> Result<Self> {
        config.ground.validate(materials.len())?;
        let per_cell = config.cell / config.ground.spacing;
        let cells = config.ground.side() / f64::from(config.cell);
        let positive = [
            config.cell,
            config.gravity,
            config.wake_margin,
            config.load_share,
            config.rest_speed,
            config.spread_speed,
        ];
        let whole = |v: f64| (v - v.round()).abs() < 1e-3 && v.round() >= 1.0;
        if positive.iter().any(|v| !(*v > 0.0 && v.is_finite()))
            || config.rest_margin < 0.0
            || config.look_ahead < 0.0
            || config.spread_speed < config.rest_speed
            || !whole(f64::from(per_cell))
            || !whole(cells)
            || cells < 4.5
        {
            return Err(Error::Build(
                "living ground needs positive margins and speeds and tiles of 5 cells or more"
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
        let load = d.load + d.load_rate.max(0.0) * self.config.look_ahead;
        let depth = self.config.ground.spacing * self.config.ground.grains as f32;
        let radius = load_radius(load, self.unit_weight, depth, self.config.load_share);
        let half = 0.5 * (d.max[0] - d.min[0]).min(d.max[2] - d.min[2]);
        self.config.wake_margin.max(radius - half)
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

    /// Turns the ground near `disturbers` into grains. Call before every step.
    pub fn wake(&mut self, host: &mut impl GrainHost, disturbers: &[Disturber]) -> Result<()> {
        let mut want = std::mem::take(&mut self.pending);
        for d in disturbers {
            want.extend(self.reached(d, self.margin(d)));
        }
        want.retain(|k| !self.awake.contains_key(k));
        if want.is_empty() {
            return Ok(());
        }
        let materials = host.materials().to_vec();
        let gravity = self.config.gravity;
        let mut next_id = self.next_id;
        let mut grains = Vec::new();
        let mut woken = Vec::new();
        for &key in &want {
            let corner = self.corner(key);
            let record = match self.store.get(key) {
                Some(t) => {
                    grains.extend(shifted(t.grains(), corner));
                    Record::Kept(t.clone())
                }
                None => {
                    let tile = self.config.ground.tile(key, next_id, &materials, gravity);
                    let first_id = next_id;
                    next_id = next_id.wrapping_add(tile.len() as u32);
                    grains.extend(shifted(tile.into_iter(), corner));
                    Record::Given { first_id }
                }
            };
            let layers = (REACH * self.config.cell / self.config.ground.spacing).ceil() as u32;
            let footing = self.config.ground.footing(key, layers, &materials, gravity);
            woken.push((
                key,
                Awake {
                    record,
                    quiet: 0.0,
                    footing: shifted(footing.into_iter(), corner),
                },
            ));
        }
        if let Err(e) = host.add(&grains) {
            self.pending = want;
            return Err(e);
        }
        self.next_id = next_id;
        self.counts.woken += woken.len() as u64;
        self.moving += grains.len();
        for (key, tile) in woken {
            if self.store.take(key).is_none() {
                self.taken += self.config.ground.grains_per_tile();
            }
            self.awake.insert(key, tile);
        }
        self.update_border(host, &materials)
    }

    /// Puts quiet tiles away and marks tiles that moving grains have reached.
    /// Call after every step of `dt` seconds.
    pub fn rest(
        &mut self,
        host: &mut impl GrainHost,
        disturbers: &[Disturber],
        dt: f32,
    ) -> Result<()> {
        let owners = Owners {
            side: self.config.ground.side(),
            slack: 0.5 * self.config.cell,
            awake: self.awake.keys().copied().collect(),
        };
        let strip = 2.0 * self.config.cell;
        let spread = self.config.spread_speed;
        for (key, a) in host.activity(&owners, strip)? {
            let Some(tile) = self.awake.get_mut(&key) else {
                self.pending.insert(key);
                continue;
            };
            let quiet = a.speed < self.config.rest_speed;
            tile.quiet = if quiet { tile.quiet + dt } else { 0.0 };
            let beyond = [(0, -1), (0, 1), (-1, 0), (1, 0)];
            for (speed, (z, x)) in a.sides.iter().zip(beyond) {
                let next = TileKey {
                    z: key.z + z,
                    x: key.x + x,
                };
                if *speed > spread && !self.awake.contains_key(&next) {
                    self.pending.insert(next);
                }
            }
        }
        let mut near = BTreeSet::new();
        for d in disturbers {
            let margin = self.margin(d) + self.config.rest_margin;
            near.extend(self.reached(d, margin));
            if self.touches_rest(d) {
                self.counts.missed += 1;
            }
        }
        let settled = |k: &TileKey| {
            self.awake
                .get(k)
                .is_none_or(|t| t.quiet >= self.config.rest_time)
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
        let mut tiles = resting.into_iter().zip(taken);
        while let Some((key, grains)) = tiles.next() {
            let stored = self.put_away(key, &grains, &materials);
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

    /// Stores one tile. Without room for it nothing changes and the answer is no.
    fn put_away(
        &mut self,
        key: TileKey,
        grains: &[Grain],
        materials: &[GranularMaterial],
    ) -> Result<bool> {
        let Some(tile) = self.awake.get(&key) else {
            return Ok(true);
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
        let same = self.is_untouched(&before, &local);
        let kept = if same {
            match &tile.record {
                Record::Given { .. } => {
                    self.taken -= before.len();
                    None
                }
                Record::Kept(t) => Some(t.clone()),
            }
        } else {
            let side = self.config.ground.side() as f32;
            Some(KeptTile::new(&local, side, self.cells())?)
        };
        if let Some(t) = kept {
            if !self.has_room(t.bytes()) {
                return Ok(false);
            }
            self.store.put(key, t)?;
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
    fn touches_rest(&self, d: &Disturber) -> bool {
        let ground = &self.config.ground;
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
        for &key in &ring {
            if !self.rims.contains_key(&key) {
                let rim = self.rim(key, materials)?;
                self.rims.insert(key, rim);
            }
        }
        let all = || self.awake.keys().chain(&ring);
        let min = all().fold([i32::MAX; 2], |m, k| [m[0].min(k.x), m[1].min(k.z)]);
        let max = all().fold([i32::MIN; 2], |m, k| [m[0].max(k.x), m[1].max(k.z)]);
        if self.awake.is_empty() {
            let none = HeldGround::new([0.0; 2], self.config.cell, [0, 0]);
            return host.set_border(none, &[]);
        }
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
        for &key in all() {
            let rim = self.rims.get(&key);
            let corner = [
                f64::from(key.x) * self.config.ground.side(),
                f64::from(key.z) * self.config.ground.side(),
            ];
            for k in 0..n {
                for i in 0..n {
                    let x = corner[0] + f64::from(self.config.cell) * i as f64 + half;
                    let z = corner[1] + f64::from(self.config.cell) * k as f64 + half;
                    let bottom = self.config.ground.bottom(x, z) as f32;
                    let top = rim.map_or(bottom, |r| r.tops[k * n + i].max(bottom));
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
    /// Counts a grain at `local` in a tile of side `side` moving at `speed`.
    pub fn count(&mut self, local: Vec3, side: f32, strip: f32, speed: f32) {
        self.grains += 1;
        self.speed = self.speed.max(speed);
        let near = [
            local.x < strip,
            local.x > side - strip,
            local.z < strip,
            local.z > side - strip,
        ];
        for (s, hit) in self.sides.iter_mut().zip(near) {
            if hit {
                *s = s.max(speed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
