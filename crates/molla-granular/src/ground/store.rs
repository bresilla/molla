//! Tiles of ground at rest, packed in main memory.

use std::collections::BTreeMap;

use glam::Vec3;
use molla_core::{Error, Result};

use super::grain::{Grain, KeptGrain, KeptScale};

/// Tile index along z, then x: the order in which tiles are always visited.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TileKey {
    pub z: i32,
    pub x: i32,
}

impl TileKey {
    /// Tile of side `side` under `p`.
    pub fn of(p: Vec3, side: f64) -> Self {
        Self {
            z: (f64::from(p.z) / side).floor() as i32,
            x: (f64::from(p.x) / side).floor() as i32,
        }
    }

    /// World x and z of the tile's lowest corner.
    pub fn corner(self, side: f64) -> [f32; 2] {
        [
            (f64::from(self.x) * side) as f32,
            (f64::from(self.z) * side) as f32,
        ]
    }
}

/// Grains of one tile at rest, relative to the tile's corner in x and z.
#[derive(Clone, Debug, PartialEq)]
pub struct KeptTile {
    scale: KeptScale,
    grains: Vec<KeptGrain>,
    kinds: Vec<(u32, u32)>,
    tops: Vec<f32>,
}

impl KeptTile {
    /// Packs `grains`; `columns` is the number of surface columns along one
    /// side of a tile `side` metres wide.
    pub fn new(grains: &[Grain], side: f32, columns: usize) -> Result<Self> {
        let mut kinds: Vec<(u32, u32)> = grains.iter().map(|g| (g.material, g.tag)).collect();
        kinds.sort_unstable();
        kinds.dedup();
        if kinds.len() > usize::from(u16::MAX) {
            return Err(Error::Build(format!(
                "a tile holds {} kinds of grains, above {}",
                kinds.len(),
                u16::MAX
            )));
        }
        let scale = KeptScale::of(grains);
        let mut tops = vec![f32::NEG_INFINITY; columns * columns];
        let mut order: Vec<&Grain> = grains.iter().collect();
        order.sort_by_key(|g| g.id);
        let mut kept = Vec::with_capacity(grains.len());
        for g in order {
            let at = |v: f32| ((v / side * columns as f32) as usize).min(columns - 1);
            let top = &mut tops[at(g.position.z) * columns + at(g.position.x)];
            *top = top.max(g.position.y);
            let kind = kinds
                .binary_search(&(g.material, g.tag))
                .unwrap_or_default();
            kept.push(scale.pack(g, kind as u16));
        }
        Ok(Self {
            scale,
            grains: kept,
            kinds,
            tops,
        })
    }

    pub fn len(&self) -> usize {
        self.grains.len()
    }

    pub fn is_empty(&self) -> bool {
        self.grains.is_empty()
    }

    /// Grains in order of their ids.
    pub fn grains(&self) -> impl Iterator<Item = Grain> + '_ {
        self.grains.iter().map(|k| {
            let (material, tag) = self.kinds[usize::from(k.kind)];
            self.scale.unpack(k, material, tag)
        })
    }

    /// Highest grain of each surface column, row-major `[z][x]`; negative
    /// infinity where a column is empty.
    pub fn tops(&self) -> &[f32] {
        &self.tops
    }

    pub fn bytes(&self) -> u64 {
        let grains = self.grains.len() * std::mem::size_of::<KeptGrain>();
        let rest = self.kinds.len() * 8 + self.tops.len() * 4 + std::mem::size_of::<Self>();
        (grains + rest) as u64
    }
}

/// All tiles at rest that something has disturbed, with a limit on their memory.
#[derive(Clone, Debug)]
pub struct TileStore {
    tiles: BTreeMap<TileKey, KeptTile>,
    bytes: u64,
    grains: usize,
    limit: u64,
}

impl TileStore {
    /// Store that refuses tiles beyond `limit` bytes.
    pub fn new(limit: u64) -> Self {
        Self {
            tiles: BTreeMap::new(),
            bytes: 0,
            grains: 0,
            limit,
        }
    }

    /// Puts a tile away in place of an earlier one; over the limit the store
    /// stays as it was and the error names both sizes.
    pub fn put(&mut self, key: TileKey, tile: KeptTile) -> Result<()> {
        let old = self.tiles.get(&key).map_or(0, KeptTile::bytes);
        let bytes = self.bytes - old + tile.bytes();
        if bytes > self.limit {
            return Err(Error::Build(format!(
                "ground at rest needs {bytes} bytes, above its limit of {}",
                self.limit
            )));
        }
        self.take(key);
        self.bytes = bytes;
        self.grains += tile.len();
        self.tiles.insert(key, tile);
        Ok(())
    }

    pub fn take(&mut self, key: TileKey) -> Option<KeptTile> {
        let tile = self.tiles.remove(&key)?;
        self.bytes -= tile.bytes();
        self.grains -= tile.len();
        Some(tile)
    }

    pub fn get(&self, key: TileKey) -> Option<&KeptTile> {
        self.tiles.get(&key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (TileKey, &KeptTile)> {
        self.tiles.iter().map(|(k, t)| (*k, t))
    }

    /// Grains of all tiles at rest.
    pub fn grains(&self) -> usize {
        self.grains
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn limit(&self) -> u64 {
        self.limit
    }
}

/// Moves `grains` by `shift` along x and z.
pub fn shifted(grains: impl Iterator<Item = Grain>, shift: [f32; 2]) -> Vec<Grain> {
    grains
        .map(|g| Grain {
            position: g.position + Vec3::new(shift[0], 0.0, shift[1]),
            ..g
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat3;

    fn grains(n: u32) -> Vec<Grain> {
        (0..n)
            .rev()
            .map(|k| Grain {
                position: Vec3::new(
                    0.08 * ((k * 37) % 101) as f32 / 101.0,
                    0.12 * ((k * 53) % 89) as f32 / 89.0,
                    0.08 * ((k * 71) % 97) as f32 / 97.0,
                ),
                stress: Mat3::from_diagonal(Vec3::new(-1.0, -2.0, -1.0) * k as f32),
                volume_gain: 0.01,
                plastic: 0.5,
                material: k % 2,
                tag: k % 5,
                variation: 0,
                id: k,
            })
            .collect()
    }

    #[test]
    fn a_tile_returns_every_grain_and_its_kind() {
        let given = grains(500);
        let tile = KeptTile::new(&given, 0.08, 8).unwrap();
        assert_eq!(tile.len(), 500);
        for (k, g) in tile.grains().enumerate() {
            let want = given.iter().find(|w| w.id == g.id).unwrap();
            assert_eq!(g.id, k as u32);
            assert_eq!((g.material, g.tag), (want.material, want.tag));
            assert!((g.position - want.position).length() < 1e-5);
        }
        let highest = given.iter().map(|g| g.position.y).fold(0.0, f32::max);
        assert_eq!(tile.tops().iter().copied().fold(0.0, f32::max), highest);
    }

    #[test]
    fn twenty_rests_keep_the_same_bytes() {
        let first = KeptTile::new(&grains(500), 0.08, 8).unwrap();
        let mut tile = first.clone();
        for _ in 0..20 {
            let g: Vec<Grain> = tile.grains().collect();
            tile = KeptTile::new(&g, 0.08, 8).unwrap();
        }
        assert_eq!(tile.grains, first.grains);
    }

    #[test]
    fn store_counts_bytes_and_stops_at_its_limit() {
        let tile = KeptTile::new(&grains(100), 0.08, 8).unwrap();
        let mut store = TileStore::new(2 * tile.bytes());
        let key = |x| TileKey { z: 0, x };
        store.put(key(1), tile.clone()).unwrap();
        store.put(key(0), tile.clone()).unwrap();
        store.put(key(0), tile.clone()).unwrap();
        assert_eq!(store.bytes(), 2 * tile.bytes());
        assert!(store.put(key(2), tile.clone()).is_err());
        assert_eq!(store.iter().count(), 2);
        assert!(store.take(key(0)).is_some() && store.take(key(0)).is_none());
        assert_eq!(store.bytes(), tile.bytes());
        store.put(key(2), tile).unwrap();
        let order: Vec<i32> = store.iter().map(|(k, _)| k.x).collect();
        assert_eq!(order, [1, 2]);
    }
}
