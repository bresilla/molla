//! The field: tiles, and what is done to their columns.

use molla_core::{Error, Result};
use molla_math::Real;

use crate::ground::{Ground, Stack};
use crate::tile::{CELLS, TILE, Tile};
use crate::{Column, UNIT_MASS};

const UNTOUCHED: u32 = u32::MAX;
/// Depth over which pressed soil has become denser, m.
const PRESSED: Real = 0.3;

/// What a pressure law needs to know of a column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Footing {
    /// Height from which sinkage counts, m.
    pub level: Real,
    /// Depth below `level` at which the column begins to carry, m; negative above it. That is
    /// the surface of the firm soil, or of loose soil once pressed back to its given density.
    pub plastic: Real,
    /// Depth that earlier passes have added, m.
    pub creep: Real,
}

/// One layer of a column as it is now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnLayer {
    /// m.
    pub thickness: Real,
    pub units: u32,
    pub kind: u8,
    pub loose: bool,
}

/// Units that came into the field and left it, and units that were counted to another kind
/// because a column holds loose soil of one kind only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    pub added: u64,
    pub taken: u64,
    pub changed_kind: u64,
}

/// A bounded field of soil columns. A column is a point of the grid and stands for the square
/// of one spacing around it.
#[derive(Clone, Debug)]
pub struct Field {
    pub(crate) origin: [Real; 2],
    pub(crate) spacing: Real,
    pub(crate) size: [usize; 2],
    pub(crate) ground: Ground,
    pub(crate) stack: Stack,
    /// Index of every tile in `tiles`, row by row along x.
    pub(crate) slots: Vec<u32>,
    pub(crate) tiles: Vec<Box<Tile>>,
    pub(crate) ledger: Ledger,
    pub(crate) change: u64,
    /// Tiles with hot columns.
    pub(crate) restless: Vec<u32>,
    limit: u64,
}

impl Field {
    /// Field of `size` columns along x and z, `spacing` apart from `origin` on.
    pub fn new(origin: [Real; 2], spacing: Real, size: [usize; 2], ground: Ground) -> Result<Self> {
        let columns = size[0].saturating_mul(size[1]);
        if !(spacing > 0.0 && spacing.is_finite() && origin.iter().all(|v| v.is_finite()))
            || columns == 0
            || columns >= u32::MAX as usize
        {
            return Err(Error::Build("invalid grid of a field".into()));
        }
        let stack = Stack::new(&ground, columns, spacing * spacing)?;
        let tiles = size[0].div_ceil(TILE) * size[1].div_ceil(TILE);
        Ok(Self {
            origin,
            spacing,
            size,
            ground,
            stack,
            slots: vec![UNTOUCHED; tiles],
            tiles: Vec::new(),
            ledger: Ledger::default(),
            change: 0,
            restless: Vec::new(),
            limit: 4 << 30,
        })
    }

    /// Most bytes that touched tiles may take; 4 GiB at first.
    pub fn set_limit(&mut self, bytes: u64) {
        self.limit = bytes;
    }

    pub fn size(&self) -> [usize; 2] {
        self.size
    }

    pub fn spacing(&self) -> Real {
        self.spacing
    }

    pub fn origin(&self) -> [Real; 2] {
        self.origin
    }

    pub fn column(&self, i: usize, k: usize) -> Option<Column> {
        (i < self.size[0] && k < self.size[1]).then(|| Column((k * self.size[0] + i) as u32))
    }

    /// Steps of a column along x and z.
    pub fn steps(&self, c: Column) -> [usize; 2] {
        [c.0 as usize % self.size[0], c.0 as usize / self.size[0]]
    }

    /// Column whose square holds the point, if the field does.
    pub fn nearest(&self, x: Real, z: Real) -> Option<Column> {
        let along = |v: Real, o: Real| {
            let s = ((v - o) / self.spacing).round();
            (s >= 0.0).then_some(s as usize)
        };
        self.column(along(x, self.origin[0])?, along(z, self.origin[1])?)
    }

    /// World x and z of a column.
    pub fn position(&self, c: Column) -> [Real; 2] {
        let [i, k] = self.steps(c);
        [
            self.origin[0] + i as Real * self.spacing,
            self.origin[1] + k as Real * self.spacing,
        ]
    }

    /// Height of the surface before anything touched it.
    pub fn given(&self, c: Column) -> Real {
        self.ground.surface.at(c.0 as usize, self.position(c))
    }

    /// Tile in the table and cell in the tile.
    pub(crate) fn place(&self, i: usize, k: usize) -> (usize, usize) {
        let across = self.size[0].div_ceil(TILE);
        (k / TILE * across + i / TILE, k % TILE * TILE + i % TILE)
    }

    pub(crate) fn find(&self, c: Column) -> Option<(usize, usize)> {
        let [i, k] = self.steps(c);
        let (slot, cell) = self.place(i, k);
        let tile = self.slots[slot];
        (tile != UNTOUCHED).then_some((tile as usize, cell))
    }

    pub(crate) fn cover_height(&self, t: usize, cell: usize) -> Real {
        let tile = &self.tiles[t];
        Real::from(tile.cover[cell]) * self.stack.loose[usize::from(tile.layer(cell))]
    }

    pub fn surface(&self, c: Column) -> Real {
        match self.find(c) {
            Some((t, cell)) => {
                let tile = &self.tiles[t];
                tile.level[cell] - tile.plastic[cell] + self.cover_height(t, cell)
            }
            None => self.given(c),
        }
    }

    /// Height of the surface over any point of the field, bilinear between columns.
    pub fn height(&self, x: Real, z: Real) -> Option<Real> {
        let along = |v: Real, o: Real, n: usize| {
            let s = (v - o) / self.spacing;
            (s >= 0.0 && s <= (n - 1) as Real).then(|| {
                let low = (s as usize).min(n.saturating_sub(2));
                (low, (low + 1).min(n - 1), s - low as Real)
            })
        };
        let (i0, i1, u) = along(x, self.origin[0], self.size[0])?;
        let (k0, k1, v) = along(z, self.origin[1], self.size[1])?;
        let h = |i: usize, k: usize| self.surface(Column((k * self.size[0] + i) as u32));
        let low = h(i0, k0) * (1.0 - u) + h(i1, k0) * u;
        let high = h(i0, k1) * (1.0 - u) + h(i1, k1) * u;
        Some(low * (1.0 - v) + high * v)
    }

    pub fn footing(&self, c: Column) -> Footing {
        match self.find(c) {
            Some((t, cell)) => {
                let tile = &self.tiles[t];
                let firm = tile.plastic[cell];
                Footing {
                    level: tile.level[cell],
                    plastic: if tile.cover[cell] == 0 {
                        firm
                    } else {
                        let layer = usize::from(tile.layer(cell));
                        firm - Real::from(tile.cover[cell]) * self.stack.firm[layer]
                    },
                    creep: Real::from(tile.creep[cell]),
                }
            }
            None => Footing {
                level: self.given(c),
                plastic: 0.0,
                creep: 0.0,
            },
        }
    }

    /// Thickness of the loose soil on a column, m.
    pub fn cover(&self, c: Column) -> Real {
        self.find(c)
            .map_or(0.0, |(t, cell)| self.cover_height(t, cell))
    }

    /// Units at the top of a column that have been dug up, pushed aside or crumbled, pressed
    /// again since or not.
    pub fn crumbled(&self, c: Column) -> u64 {
        self.find(c).map_or(0, |(t, cell)| {
            let tile = &self.tiles[t];
            u64::from(tile.cover[cell]) + u64::from(tile.broken(cell, self.stack.step))
        })
    }

    /// Density that the uppermost firm soil has as given, kg/m³.
    pub fn density(&self, c: Column) -> Real {
        let units = self
            .find(c)
            .map_or(self.stack.total, |(t, cell)| self.tiles[t].ground[cell]);
        self.stack.layers[self.stack.top(units)].density
    }

    /// Layers of a column from the top down. Soil that was pressed is denser over the upper
    /// 0.3 m.
    pub fn layers(&self, c: Column, out: &mut Vec<ColumnLayer>) {
        out.clear();
        let found = self.find(c);
        let units = found.map_or(self.stack.total, |(t, cell)| self.tiles[t].ground[cell]);
        if let Some((t, cell)) = found
            && self.tiles[t].cover[cell] > 0
        {
            out.push(ColumnLayer {
                thickness: self.cover_height(t, cell),
                units: self.tiles[t].cover[cell],
                kind: self.stack.layers[usize::from(self.tiles[t].layer(cell))].kind,
                loose: true,
            });
        }
        let given = self.stack.height(units);
        let firm = found.map_or(self.stack.depth, |(t, cell)| {
            let tile = &self.tiles[t];
            tile.level[cell] - tile.plastic[cell] - self.given(c) + self.stack.depth
        });
        let lost = given - firm.max(0.0);
        let zone = if lost < PRESSED.min(given) {
            PRESSED.min(given)
        } else {
            given
        };
        let share = if zone > 0.0 { 1.0 - lost / zone } else { 0.0 };
        let fill = self.stack.fill(units);
        let mut left = zone;
        for l in 0..self.stack.units.len() {
            let thick = Real::from(fill[l]) * self.stack.firm[l];
            let upper = ((left.min(thick) / self.stack.firm[l]).round() as u32).min(fill[l]);
            left = (left - thick).max(0.0);
            for (part, scale) in [(upper, share), (fill[l] - upper, 1.0)] {
                if part > 0 {
                    out.push(ColumnLayer {
                        thickness: Real::from(part) * self.stack.firm[l] * scale,
                        units: part,
                        kind: self.stack.layers[l].kind,
                        loose: false,
                    });
                }
            }
        }
    }

    /// Units in a column.
    pub fn units(&self, c: Column) -> u64 {
        self.find(c)
            .map_or(u64::from(self.stack.total), |(t, cell)| {
                let tile = &self.tiles[t];
                u64::from(tile.ground[cell]) + u64::from(tile.cover[cell])
            })
    }

    /// Units in the whole field.
    pub fn total(&self) -> u64 {
        let [nx, nz] = self.size;
        let across = nx.div_ceil(TILE);
        let mut columns = (nx * nz) as u64;
        let mut sum = 0;
        for tile in &self.tiles {
            let (ti, tk) = (tile.key as usize % across, tile.key as usize / across);
            let wide = TILE.min(nx - ti * TILE);
            for k in 0..TILE.min(nz - tk * TILE) {
                for cell in k * TILE..k * TILE + wide {
                    sum += u64::from(tile.ground[cell]) + u64::from(tile.cover[cell]);
                }
                columns -= wide as u64;
            }
        }
        sum + columns * u64::from(self.stack.total)
    }

    pub fn ledger(&self) -> Ledger {
        self.ledger
    }

    pub fn touched_tiles(&self) -> usize {
        self.tiles.len()
    }

    fn tile_bytes(tiles: usize) -> u64 {
        (tiles * (size_of::<Tile>() + size_of::<Box<Tile>>())) as u64
    }

    /// Memory of the table, the given surface and all touched tiles.
    pub fn bytes(&self) -> u64 {
        (self.slots.len() * size_of::<u32>()) as u64
            + self.ground.surface.bytes()
            + Self::tile_bytes(self.tiles.len())
    }

    pub(crate) fn check(&self, c: Column) -> Result<()> {
        if (c.0 as usize) < self.size[0] * self.size[1] {
            Ok(())
        } else {
            Err(Error::Solver("column outside the field".into()))
        }
    }

    /// Makes the tiles of `columns`. Fails before it changes anything if a column lies outside
    /// or the tiles would pass the limit.
    pub fn touch(&mut self, columns: &[Column]) -> Result<()> {
        let mut new = Vec::new();
        for &c in columns {
            self.check(c)?;
            let [i, k] = self.steps(c);
            let slot = self.place(i, k).0;
            if self.slots[slot] == UNTOUCHED && !new.contains(&slot) {
                new.push(slot);
            }
        }
        if new.is_empty() {
            return Ok(());
        }
        if Self::tile_bytes(self.tiles.len() + new.len()) > self.limit {
            return Err(Error::Solver(
                "the field needs more memory than its limit".into(),
            ));
        }
        let across = self.size[0].div_ceil(TILE);
        for slot in new {
            let mut tile = Box::new(Tile::new(slot as u32, self.stack.total));
            for cell in 0..CELLS {
                let i = slot % across * TILE + cell % TILE;
                let k = slot / across * TILE + cell / TILE;
                if let Some(c) = self.column(i, k) {
                    tile.level[cell] = self.given(c);
                }
            }
            self.slots[slot] = self.tiles.len() as u32;
            self.tiles.push(tile);
        }
        Ok(())
    }

    /// Touches a column and marks its tile as changed.
    pub(crate) fn open(&mut self, c: Column) -> Result<(usize, usize)> {
        self.touch(&[c])?;
        let [i, k] = self.steps(c);
        let (slot, cell) = self.place(i, k);
        let t = self.slots[slot] as usize;
        self.change += 1;
        self.tiles[t].changed = self.change;
        Ok((t, cell))
    }

    /// Has the slopes around a column looked at in the next round.
    pub(crate) fn heat(&mut self, t: usize, cell: usize) {
        let tile = &mut self.tiles[t];
        tile.hot.set(cell);
        if !tile.restless {
            tile.restless = true;
            self.restless.push(t as u32);
        }
    }

    /// Presses the surface of a column to `plastic` below its level. Loose soil on it becomes
    /// firm; no soil leaves the column.
    pub fn press(&mut self, c: Column, plastic: Real) -> Result<()> {
        if !plastic.is_finite() {
            return Err(Error::Solver("a column pressed to no finite depth".into()));
        }
        self.touch(&[c])?;
        let (firm, loose) = self.find(c).map_or((0, 0), |(t, cell)| {
            (self.tiles[t].ground[cell], self.tiles[t].cover[cell])
        });
        let Some(sum) = firm.checked_add(loose) else {
            return Err(Error::Solver("too much soil in one column".into()));
        };
        let (t, cell) = self.open(c)?;
        let tile = &mut self.tiles[t];
        tile.plastic[cell] = plastic;
        if loose > 0 {
            let kind = self.stack.layers[usize::from(tile.layer(cell))].kind;
            let broken = tile.broken(cell, self.stack.step) + loose;
            tile.ground[cell] = sum;
            tile.set_broken(cell, broken, self.stack.step);
            tile.cover[cell] = 0;
            self.ledger.changed_kind += self.stack.others(firm, sum, kind);
        }
        self.heat(t, cell);
        Ok(())
    }

    /// Sets the depth that earlier passes have added to a column.
    pub fn set_creep(&mut self, c: Column, creep: Real) -> Result<()> {
        if !(creep >= 0.0 && creep.is_finite()) {
            return Err(Error::Solver("added depth must not be negative".into()));
        }
        let (t, cell) = self.open(c)?;
        self.tiles[t].creep[cell] = creep as f32;
        Ok(())
    }

    /// Lays loose soil of the given layer on a column that has room for it.
    pub(crate) fn lay(&mut self, t: usize, cell: usize, units: u32, layer: u8) {
        self.heat(t, cell);
        let tile = &mut self.tiles[t];
        let have = (tile.cover[cell], tile.layer(cell));
        self.ledger.changed_kind += self.stack.mix(tile, cell, &[have, (units, layer)]);
    }

    /// Kind of the uppermost given layer.
    pub fn top_kind(&self) -> u8 {
        self.stack.layers[0].kind
    }

    /// Lays loose soil from outside the field on a column.
    pub fn add(&mut self, c: Column, units: u32, kind: u8) -> Result<()> {
        self.check(c)?;
        let Some(layer) = self.stack.of_kind(kind) else {
            return Err(Error::Solver("no soil of this kind in the field".into()));
        };
        let have = self
            .find(c)
            .map_or(0, |(t, cell)| self.tiles[t].cover[cell]);
        if have.checked_add(units).is_none() {
            return Err(Error::Solver("too much soil in one column".into()));
        }
        let (t, cell) = self.open(c)?;
        self.lay(t, cell, units, layer as u8);
        self.ledger.added += u64::from(units);
        Ok(())
    }

    /// Takes up to `units` out of a column, loose soil first, and returns how many it had.
    pub fn take(&mut self, c: Column, units: u32) -> Result<u32> {
        let (t, cell) = self.open(c)?;
        let loose = self.tiles[t].cover[cell].min(units);
        self.tiles[t].cover[cell] -= loose;
        let firm = self.tiles[t].ground[cell].min(units - loose);
        self.lower(t, cell, firm);
        self.heat(t, cell);
        self.ledger.taken += u64::from(loose) + u64::from(firm);
        Ok(loose + firm)
    }

    /// Takes firm soil off the top of a column. What it bares keeps its hardness.
    pub(crate) fn lower(&mut self, t: usize, cell: usize, units: u32) {
        let tile = &mut self.tiles[t];
        let before = tile.ground[cell];
        let broken = tile.broken(cell, self.stack.step);
        tile.ground[cell] = before - units;
        tile.set_broken(cell, broken.saturating_sub(units), self.stack.step);
        if units > 0 {
            tile.level[cell] -= self.stack.height(before) - self.stack.height(before - units);
        }
    }

    /// Tiles changed since `seen`, and the number to pass the next time; begin with 0.
    /// Every reader keeps its own number.
    pub fn changed(&self, seen: u64) -> (u64, impl Iterator<Item = [usize; 2]> + '_) {
        let across = self.size[0].div_ceil(TILE);
        let tiles = self
            .tiles
            .iter()
            .filter(move |t| t.changed > seen)
            .map(move |t| [t.key as usize % across, t.key as usize / across]);
        (self.change, tiles)
    }

    /// Columns of a tile along x and z.
    pub fn tile_columns(&self, [i, k]: [usize; 2]) -> [std::ops::Range<usize>; 2] {
        let range = |t: usize, n: usize| (t * TILE).min(n)..((t + 1) * TILE).min(n);
        [range(i, self.size[0]), range(k, self.size[1])]
    }

    /// Mass of `units`, kg.
    pub fn mass(units: u64) -> Real {
        units as Real * UNIT_MASS
    }
}

impl Stack {
    /// Puts `parts` (units and given layer) together as the loose soil of a column. The kind
    /// with most units names it, the lower number on a tie. Returns the units of other kinds.
    pub(crate) fn mix(&self, tile: &mut Tile, cell: usize, parts: &[(u32, u8)]) -> u64 {
        let kind = |layer: u8| self.layers[usize::from(layer)].kind;
        let of = |k: u8| -> u64 {
            let same = parts.iter().filter(|p| kind(p.1) == k);
            same.map(|p| u64::from(p.0)).sum()
        };
        let total: u64 = parts.iter().map(|p| u64::from(p.0)).sum();
        let best = parts
            .iter()
            .filter(|p| p.0 > 0)
            .map(|p| kind(p.1))
            .max_by_key(|&k| (of(k), std::cmp::Reverse(k)));
        let Some(best) = best else {
            tile.cover[cell] = 0;
            return 0;
        };
        tile.cover[cell] = total as u32;
        tile.set_layer(cell, self.of_kind(best).unwrap_or(0) as u8);
        total - of(best)
    }
}
