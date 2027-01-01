//! Soil that leaves its columns for a while, to be moved as grains, and comes back.

use molla_core::{Error, Result};
use molla_math::Real;

use crate::field::{ColumnLayer, Field};
use crate::{Column, tile::Tile};

/// What a column was before soil was dug out of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dug {
    column: Column,
    /// Soil that was dug out.
    pub units: u32,
    level: Real,
    plastic: Real,
    creep: f32,
    cover: u32,
    top: u16,
}

impl Dug {
    pub fn column(&self) -> Column {
        self.column
    }
}

impl Field {
    /// Layers of a column above the height `floor`, from the top down.
    pub fn above(&self, c: Column, floor: Real, out: &mut Vec<ColumnLayer>) {
        self.layers(c, out);
        let mut left = self.surface(c) - floor;
        for layer in out.iter_mut() {
            let share = (left / layer.thickness.max(Real::MIN_POSITIVE)).clamp(0.0, 1.0);
            left -= layer.thickness;
            if share < 1.0 {
                layer.units = (Real::from(layer.units) * share).round() as u32;
                layer.thickness *= share;
            }
        }
        out.retain(|l| l.units > 0);
    }

    /// Whether soil was dug out of a column and has not come back. Such a column takes nothing
    /// from its neighbours.
    pub fn is_dug(&self, c: Column) -> bool {
        self.find(c)
            .is_some_and(|(t, cell)| self.tiles[t].dug.get(cell))
    }

    /// Takes the uppermost `units` out of a column and leaves its surface at `floor`. Only soil
    /// of the top layer can be dug.
    pub fn dig(&mut self, c: Column, units: u32, floor: Real) -> Result<Dug> {
        if u64::from(units) > self.units(c) || !floor.is_finite() {
            return Err(Error::Solver("a column holds less soil than that".into()));
        }
        let (t, cell) = self.open(c)?;
        let tile = &self.tiles[t];
        let firm = units.saturating_sub(tile.cover[cell]);
        if self.stack.units.len() > 1 && firm > self.stack.fill(tile.ground[cell])[0] {
            return Err(Error::Solver("digging ends within the top layer".into()));
        }
        let tile = &mut self.tiles[t];
        let dug = Dug {
            column: c,
            units,
            level: tile.level[cell],
            plastic: tile.plastic[cell],
            creep: tile.creep[cell],
            cover: tile.cover[cell],
            top: tile.top[cell],
        };
        // What the firm soil under the floor was pressed by stays with it. Loose soil that stays
        // counts as firm.
        let firm = Real::from(units.saturating_sub(dug.cover)) * self.stack.firm[0];
        let crumbled = u64::from(dug.cover) + u64::from(tile.broken(cell, self.stack.step));
        tile.ground[cell] =
            (u64::from(tile.ground[cell]) + u64::from(tile.cover[cell]) - u64::from(units)) as u32;
        tile.cover[cell] = 0;
        let left = crumbled
            .saturating_sub(u64::from(units))
            .min(u64::from(tile.ground[cell])) as u32;
        tile.set_broken(cell, left, self.stack.step);
        let level = dug.level - firm;
        rest_at(tile, cell, level, level - floor);
        tile.dug.set(cell);
        self.ledger.taken += u64::from(units);
        Ok(dug)
    }

    /// Puts the soil of [`Self::dig`] back as if it had never left.
    pub fn bury(&mut self, dug: &Dug) -> Result<()> {
        let (t, cell) = self.open(dug.column)?;
        let tile = &mut self.tiles[t];
        let sum = u64::from(tile.ground[cell]) + u64::from(dug.units);
        let Some(ground) = sum
            .checked_sub(u64::from(dug.cover))
            .and_then(|g| u32::try_from(g).ok())
        else {
            return Err(Error::Solver("other soil lies in the column by now".into()));
        };
        tile.ground[cell] = ground;
        tile.cover[cell] = dug.cover;
        tile.top[cell] = dug.top;
        tile.level[cell] = dug.level;
        tile.plastic[cell] = dug.plastic;
        tile.creep[cell] = dug.creep;
        tile.dug.clear(cell);
        self.ledger.added += u64::from(dug.units);
        Ok(())
    }

    /// Lays `units` of the top layer's soil on a dug column so that its surface comes to
    /// `surface`. Soil that stands lower than at its given density counts as pressed. Where it
    /// stands higher, a share of it lies loose; if all of it does not reach up there, the
    /// surface stays lower. The uppermost `crumbled` units of it have crumbled.
    pub fn fill(&mut self, c: Column, units: u32, crumbled: u32, surface: Real) -> Result<()> {
        let room = self.units(c) + u64::from(units);
        if u32::try_from(room).is_err() || !surface.is_finite() {
            return Err(Error::Solver("too much soil in one column".into()));
        }
        let (t, cell) = self.open(c)?;
        let tile = &self.tiles[t];
        let below = tile.plastic[cell];
        let base = tile.level[cell] - below;
        let [firm, loose] = [self.stack.firm[0], self.stack.loose[0]];
        let over = surface - base - Real::from(units) * firm;
        let cover = if over > 0.0 && loose > firm {
            ((over / (loose - firm)).round() as u32).min(units)
        } else {
            0
        };
        let level = tile.level[cell] + Real::from(units - cover) * firm;
        let tile = &mut self.tiles[t];
        let below_it = tile.broken(cell, self.stack.step);
        tile.ground[cell] += units - cover;
        let firm = crumbled.min(units).saturating_sub(cover);
        let more = if crumbled >= units { below_it } else { 0 };
        tile.set_broken(cell, firm + more, self.stack.step);
        tile.cover[cell] = cover;
        tile.set_layer(cell, 0);
        tile.dug.clear(cell);
        rest_at(tile, cell, level, below + (-over).max(0.0));
        self.ledger.added += u64::from(units);
        self.heat(t, cell);
        Ok(())
    }
}

/// Firm soil up to `level`, pressed by `plastic` since.
fn rest_at(tile: &mut Tile, cell: usize, level: Real, plastic: Real) {
    tile.level[cell] = level;
    tile.plastic[cell] = plastic;
    tile.creep[cell] = 0.0;
}
