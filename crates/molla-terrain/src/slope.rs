//! Soil pushed aside, and slopes that slip.
//!
//! All flows of a round follow from the heights before it and are whole units, so their sum
//! does not depend on an order and no direction is preferred: a mirrored or quarter-turned
//! field gives mirrored heights bit for bit. Flows along eight directions pile soil into an
//! octagon; between those directions its tangent is up to 8 % above the limit.

use molla_core::{Error, Result};
use molla_math::Real;

use crate::ground::MAX_LAYERS;
use crate::tile::{Marks, TILE};
use crate::{Column, Field};

/// Slopes that soil stands at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slope {
    /// Steepest slope of loose soil, rad.
    pub angle: Real,
    /// Height that an edge of firm soil stands upright, m.
    pub wall: Real,
}

impl Slope {
    pub fn is_valid(&self) -> bool {
        (0.0..std::f64::consts::FRAC_PI_2).contains(&self.angle)
            && self.wall >= 0.0
            && self.wall.is_finite()
    }
}

/// What the last rounds of slipping did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Settled {
    /// Units that moved in all rounds.
    pub moved: u64,
    /// Columns looked at in the last round.
    pub columns: usize,
    /// Largest height over the limit between two neighbours before the last round, m.
    pub excess: Real,
}

const AROUND: [[isize; 2]; 8] = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
    [1, 1],
    [1, -1],
    [-1, 1],
    [-1, -1],
];
/// Share of the height over the limit that flows to one neighbour in a round. With eight
/// neighbours a column changes by at most half of it.
const RATE: Real = 1.0 / 16.0;

/// Loose soil on its way to a column.
struct Flow {
    tile: u32,
    cell: u16,
    layer: u8,
    units: u32,
}

impl Field {
    fn beside(&self, i: usize, k: usize, [di, dk]: [isize; 2]) -> Option<[usize; 2]> {
        let i = i.checked_add_signed(di).filter(|&i| i < self.size[0])?;
        let k = k.checked_add_signed(dk).filter(|&k| k < self.size[1])?;
        Some([i, k])
    }

    fn steps_in(&self, t: usize, cell: usize) -> [usize; 2] {
        let across = self.size[0].div_ceil(TILE);
        let key = self.tiles[t].key as usize;
        [
            key % across * TILE + cell % TILE,
            key / across * TILE + cell / TILE,
        ]
    }

    /// Moves up to `units` of firm soil from the top of `from` onto the columns `to`, shared
    /// by their whole-number weights. Returns what moved: the remainder of the division and
    /// what finds no room stay in `from`. The height of `from` does not change, that is the
    /// part of [`Field::press`].
    pub fn push(&mut self, from: Column, units: u32, to: &[(Column, u32)]) -> Result<u32> {
        let sum: u64 = to.iter().map(|t| u64::from(t.1)).sum();
        self.check(from)?;
        for t in to {
            self.check(t.0)?;
        }
        if sum == 0 || units == 0 {
            return Ok(0);
        }
        let mut all: Vec<Column> = to.iter().map(|t| t.0).collect();
        all.push(from);
        self.touch(&all)?;
        let (t, cell) = self.open(from)?;
        let have = self.tiles[t].ground[cell];
        let units = units.min(have);
        let layer = self.stack.top(have);
        let mut moved = 0;
        for &(c, weight) in to {
            let part = (u64::from(units) * u64::from(weight) / sum) as u32;
            let (t, cell) = self.open(c)?;
            let tile = &self.tiles[t];
            let fits = tile.cover[cell].checked_add(part).is_some() && !tile.dug.get(cell);
            if part > 0 && fits {
                self.lay(t, cell, part, layer as u8);
                moved += part;
            }
        }
        let kind = self.stack.layers[layer].kind;
        self.ledger.changed_kind += self.stack.others(have - moved, have, kind);
        let tile = &mut self.tiles[t];
        let broken = tile.broken(cell, self.stack.step);
        tile.ground[cell] = have - moved;
        tile.set_broken(cell, broken.saturating_sub(moved), self.stack.step);
        Ok(moved)
    }

    /// Whether no slope is left to look at.
    pub fn at_rest(&self) -> bool {
        self.restless.is_empty()
    }

    /// Lets soil slip for at most `rounds` rounds around the columns that have changed. The
    /// columns `closed` and dug ones neither give nor take; they are looked at again once they are open.
    pub fn settle(&mut self, slope: &Slope, closed: &[Column], rounds: usize) -> Result<Settled> {
        if !slope.is_valid() {
            return Err(Error::Solver("invalid slope of soil".into()));
        }
        let mut out = Settled::default();
        if self.restless.is_empty() || rounds == 0 {
            return Ok(out);
        }
        self.touch(closed)?;
        for &c in closed {
            if let Some((t, cell)) = self.find(c) {
                self.tiles[t].closed.set(cell);
            }
        }
        let mut result = Ok(());
        for _ in 0..rounds {
            result = self.round(slope, &mut out);
            if result.is_err() || out.excess == 0.0 {
                break;
            }
        }
        for &c in closed {
            if let Some((t, _)) = self.find(c) {
                self.tiles[t].closed = Marks::default();
            }
        }
        result.map(|()| out)
    }

    /// Columns that are hot or lie beside a hot one.
    fn work(&mut self) -> Result<Vec<(u32, u16)>> {
        let mut hot = Vec::new();
        let mut edge = Vec::new();
        for &t in &self.restless {
            for cell in self.tiles[t as usize].hot.iter() {
                let [i, k] = self.steps_in(t as usize, cell);
                hot.push([i, k]);
                let inner = |v: usize| (2..TILE - 2).contains(&(v % TILE));
                if !(inner(i) && inner(k)) {
                    for d in AROUND {
                        edge.extend(self.beside(i, k, [2 * d[0], 2 * d[1]]));
                        edge.extend(self.beside(i, k, d));
                    }
                }
            }
        }
        let edge: Vec<Column> = edge
            .into_iter()
            .map(|[i, k]| Column((k * self.size[0] + i) as u32))
            .collect();
        self.touch(&edge)?;
        let mut work = Vec::with_capacity(2 * hot.len());
        for [i, k] in hot {
            for d in [[0, 0]].into_iter().chain(AROUND) {
                let Some([i, k]) = self.beside(i, k, d) else {
                    continue;
                };
                let (slot, cell) = self.place(i, k);
                let t = self.slots[slot];
                if self.tiles[t as usize].queued.set(cell) {
                    work.push((t, cell as u16));
                }
            }
        }
        for &(t, _) in &work {
            self.tiles[t as usize].queued = Marks::default();
        }
        Ok(work)
    }

    fn round(&mut self, slope: &Slope, out: &mut Settled) -> Result<()> {
        let work = self.work()?;
        out.columns = work.len();
        out.excess = 0.0;
        let steep = slope.angle.tan();
        let mut flows: Vec<Flow> = Vec::new();
        let mut leaving: Vec<(u32, u16, u32)> = Vec::new();
        let mut waiting = Vec::new();
        for &(t, cell) in &work {
            let (t, c) = (t as usize, usize::from(cell));
            if self.tiles[t].is_shut(c) {
                continue;
            }
            let (parts, given, held) = self.leave(t, c, slope.wall, steep, &mut out.excess);
            if held {
                waiting.push((t as u32, c));
            }
            if given == 0 {
                continue;
            }
            let tile = &self.tiles[t];
            let layer = if tile.cover[c] > 0 {
                tile.layer(c)
            } else {
                self.stack.top(tile.ground[c]) as u8
            };
            leaving.push((t as u32, cell, given));
            let [i, k] = self.steps_in(t, c);
            for (d, units) in AROUND.into_iter().zip(parts) {
                if units > 0
                    && let Some([i, k]) = self.beside(i, k, d)
                {
                    let (slot, cell) = self.place(i, k);
                    flows.push(Flow {
                        tile: self.slots[slot],
                        cell: cell as u16,
                        layer,
                        units,
                    });
                }
            }
        }
        for t in std::mem::take(&mut self.restless) {
            let tile = &mut self.tiles[t as usize];
            tile.restless = false;
            let hot = std::mem::take(&mut tile.hot);
            waiting.extend(hot.iter().filter(|&c| tile.is_shut(c)).map(|c| (t, c)));
        }
        for (t, c) in waiting {
            self.heat(t as usize, c);
        }
        if leaving.is_empty() {
            return Ok(());
        }
        self.change += 1;
        for (t, cell, units) in leaving {
            let (t, c) = (t as usize, usize::from(cell));
            let tile = &mut self.tiles[t];
            tile.changed = self.change;
            let loose = tile.cover[c].min(units);
            tile.cover[c] -= loose;
            if units > loose {
                let had = tile.ground[c];
                if loose > 0 {
                    let kind = self.stack.layers[usize::from(tile.layer(c))].kind;
                    self.ledger.changed_kind += self.stack.others(had - (units - loose), had, kind);
                } else {
                    let kind = self.stack.layers[self.stack.top(had)].kind;
                    self.ledger.changed_kind += self.stack.others(had - units, had, kind);
                }
                self.lower(t, c, units - loose);
            }
            self.heat(t, c);
            out.moved += u64::from(units);
        }
        self.arrive(flows);
        Ok(())
    }

    /// Units that a column gives to each neighbour in a round, their sum, and whether it is
    /// too steep toward a closed neighbour and has to be looked at again.
    fn leave(
        &self,
        t: usize,
        c: usize,
        wall: Real,
        steep: Real,
        worst: &mut Real,
    ) -> ([u32; 8], u32, bool) {
        let tile = &self.tiles[t];
        let firm = tile.level[c] - tile.plastic[c];
        let surface = firm + self.cover_height(t, c);
        let layer = if tile.cover[c] > 0 {
            usize::from(tile.layer(c))
        } else {
            self.stack.top(tile.ground[c])
        };
        let [i, k] = self.steps_in(t, c);
        let mut want = [0u64; 8];
        let mut standing = [false; 8];
        let mut held = false;
        for (n, d) in AROUND.into_iter().enumerate() {
            let Some([i, k]) = self.beside(i, k, d) else {
                continue;
            };
            let (slot, cell) = self.place(i, k);
            let other = self.slots[slot];
            let mut closed = false;
            let low = if other == u32::MAX {
                self.given(Column((k * self.size[0] + i) as u32))
            } else {
                let o = &self.tiles[other as usize];
                closed = o.is_shut(cell);
                o.level[cell] - o.plastic[cell] + self.cover_height(other as usize, cell)
            };
            standing[n] = firm > low && firm - low <= wall;
            let base = if standing[n] { firm } else { low };
            let away = if d[0] != 0 && d[1] != 0 {
                std::f64::consts::SQRT_2
            } else {
                1.0
            };
            let over = surface - base - steep * self.spacing * away;
            if over > 0.0 {
                want[n] = (over * RATE / self.stack.loose[layer]) as u64;
                if closed {
                    held |= want[n] > 0;
                    want[n] = 0;
                }
                if want[n] > 0 {
                    *worst = worst.max(over);
                }
            }
        }
        let sum = |want: &[u64; 8], edge: bool| -> u64 {
            (0..8)
                .filter(|&n| standing[n] == edge)
                .map(|n| want[n])
                .sum()
        };
        let cover = u64::from(tile.cover[c]);
        let all = cover + u64::from(tile.ground[c]);
        let mut cut = |edge: bool, most: u64| {
            let have = sum(&want, edge);
            if have > most {
                for n in (0..8).filter(|&n| standing[n] == edge) {
                    want[n] = want[n] * most / have;
                }
            }
            sum(&want, edge)
        };
        let edge = cut(true, cover);
        let open = cut(false, (all - edge).min(u64::from(u32::MAX) - edge));
        (want.map(|w| w as u32), (edge + open) as u32, held)
    }

    /// Lays all flows of a round down. Flows onto one column are first added up per kind.
    fn arrive(&mut self, mut flows: Vec<Flow>) {
        flows.sort_unstable_by_key(|f| (f.tile, f.cell, f.layer));
        for group in flows.chunk_by(|a, b| (a.tile, a.cell) == (b.tile, b.cell)) {
            let (t, c) = (group[0].tile as usize, usize::from(group[0].cell));
            let tile = &mut self.tiles[t];
            tile.changed = self.change;
            let mut parts = [(0u32, 0u8); MAX_LAYERS + 1];
            parts[0] = (tile.cover[c], tile.layer(c));
            let mut n = 0;
            for f in group {
                if n == 0 || parts[n].1 != f.layer {
                    n += 1;
                    parts[n] = (0, f.layer);
                }
                parts[n].0 += f.units;
            }
            self.ledger.changed_kind += self.stack.mix(tile, c, &parts[..=n]);
            self.heat(t, c);
        }
    }
}
