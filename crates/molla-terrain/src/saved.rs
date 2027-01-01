//! A field as bytes and back.

use molla_core::{Error, Pack, Result, Unpack};

use crate::ground::Surface;
use crate::tile::{CELLS, Marks, TILE, Tile};
use crate::{Field, Ledger};

const LAYOUT: u64 = 2;
/// Bytes of one column.
const COLUMN: usize = 30;

/// FNV-1a over the bytes.
fn sum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn broken(why: &str) -> Error {
    Error::Storage(format!("saved field {why}"))
}

/// Takes the next `N` bytes of a column record.
fn next<const N: usize>(bytes: &mut &[u8]) -> [u8; N] {
    let (head, rest) = bytes.split_at(N);
    *bytes = rest;
    std::array::from_fn(|i| head[i])
}

impl Tile {
    fn pack(&self, out: &mut Pack) {
        let mut bytes = Vec::with_capacity(CELLS * COLUMN + TILE * 8);
        for c in 0..CELLS {
            bytes.extend(self.level[c].to_le_bytes());
            bytes.extend(self.plastic[c].to_le_bytes());
            bytes.extend(self.creep[c].to_le_bytes());
            bytes.extend(self.ground[c].to_le_bytes());
            bytes.extend(self.cover[c].to_le_bytes());
            bytes.extend(self.top[c].to_le_bytes());
        }
        for marks in [self.hot, self.dug] {
            bytes.extend(marks.rows().iter().flat_map(|row| row.to_le_bytes()));
        }
        out.whole(u64::from(self.key));
        out.whole(self.changed);
        out.bytes(&bytes);
    }

    fn unpack(from: &mut Unpack<'_>, tiles: usize, layers: usize) -> Result<Box<Self>> {
        let key = from.whole()?;
        if key >= tiles as u64 {
            return Err(broken("has a tile outside the field"));
        }
        let mut tile = Box::new(Self::new(key as u32, 0));
        tile.changed = from.whole()?;
        let mut bytes = from.bytes()?;
        if bytes.len() != CELLS * COLUMN + TILE * 8 {
            return Err(broken("has a tile of another size"));
        }
        for c in 0..CELLS {
            tile.level[c] = f64::from_le_bytes(next(&mut bytes));
            tile.plastic[c] = f64::from_le_bytes(next(&mut bytes));
            tile.creep[c] = f32::from_le_bytes(next(&mut bytes));
            tile.ground[c] = u32::from_le_bytes(next(&mut bytes));
            tile.cover[c] = u32::from_le_bytes(next(&mut bytes));
            tile.top[c] = u16::from_le_bytes(next(&mut bytes));
            let finite = tile.level[c].is_finite() && tile.plastic[c].is_finite();
            if !finite || !tile.creep[c].is_finite() || usize::from(tile.layer(c)) >= layers {
                return Err(broken("has a column that cannot be"));
            }
        }
        for marks in [&mut tile.hot, &mut tile.dug] {
            *marks = Marks::from_rows(std::array::from_fn(|_| {
                u32::from_le_bytes(next(&mut bytes))
            }));
        }
        Ok(tile)
    }
}

impl Field {
    /// Number that differs between fields made with another grid or ground.
    fn fingerprint(&self) -> u64 {
        let mut out = Pack::new();
        out.reals(&[self.origin[0], self.origin[1], self.spacing]);
        out.whole(self.size[0] as u64);
        out.whole(self.size[1] as u64);
        for l in &self.ground.layers {
            out.reals(&[l.thickness, l.density, l.loose_density, f64::from(l.kind)]);
        }
        match &self.ground.surface {
            Surface::Flat(level) => out.reals(&[*level]),
            Surface::Every(heights) => out.reals(heights),
            Surface::Coarse {
                origin,
                spacing,
                size,
                heights,
            } => {
                out.reals(&[origin[0], origin[1], *spacing, size[0] as f64]);
                out.reals(heights);
            }
        }
        sum(&out.finish())
    }

    /// Touched tiles, slopes still on the move and the ledger.
    pub fn save(&self) -> Vec<u8> {
        let mut out = Pack::new();
        out.whole(LAYOUT);
        out.whole(self.fingerprint());
        for value in [
            self.ledger.added,
            self.ledger.taken,
            self.ledger.changed_kind,
            self.change,
        ] {
            out.whole(value);
        }
        out.whole(self.tiles.len() as u64);
        for tile in &self.tiles {
            tile.pack(&mut out);
        }
        out.finish()
    }

    /// Takes over what [`Field::save`] wrote for a field made with the same grid and ground.
    /// Changes nothing if it fails.
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut from = Unpack::new(saved);
        if from.whole()? != LAYOUT {
            return Err(broken("is written in another layout"));
        }
        if from.whole()? != self.fingerprint() {
            return Err(broken("belongs to another grid or ground"));
        }
        let ledger = Ledger {
            added: from.whole()?,
            taken: from.whole()?,
            changed_kind: from.whole()?,
        };
        let change = from.whole()?;
        let count = from.count()?;
        let mut slots = vec![u32::MAX; self.slots.len()];
        let mut tiles = Vec::new();
        let mut restless = Vec::new();
        for t in 0..count {
            let mut tile = Tile::unpack(&mut from, slots.len(), self.stack.layers.len())?;
            let slot = &mut slots[tile.key as usize];
            if *slot != u32::MAX || tile.changed > change {
                return Err(broken("does not fit together"));
            }
            *slot = t as u32;
            tile.restless = tile.hot != Marks::default();
            if tile.restless {
                restless.push(t as u32);
            }
            tiles.push(tile);
        }
        from.end()?;
        self.ledger = ledger;
        self.change = change;
        self.slots = slots;
        self.tiles = tiles;
        self.restless = restless;
        Ok(())
    }
}
