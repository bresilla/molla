//! Terrain of the humanoids: stepped square hills and pits with low plates between them.

use super::net::Random;
use molla_core::Result;
use molla_geometry::block_field::BlockField;
use molla_math::Real;

/// No hill or pit has more steps than this between the ground and its top or floor.
pub const MOST_STEPS: i32 = 15;
/// Width of a terrain column (m).
pub const CELL: Real = 0.1;
/// Heights are whole numbers of this unit (m).
const UNIT: Real = 0.001;

/// One stepped square hill, or a pit when `rise` is negative.
#[derive(Clone, Copy, Debug)]
pub struct Hill {
    /// Middle column and half width, in columns.
    pub at: [i32; 2],
    pub half: i32,
    /// Columns per tread, and height of one step in units.
    pub tread: i32,
    pub rise: i32,
    pub steps: i32,
}

impl Hill {
    /// Hill with as many steps as fit around a flat top at least `top` columns wide.
    fn fitted(at: [i32; 2], half: i32, tread: i32, rise: i32, top: i32, most: i32) -> Self {
        let steps = ((half - top / 2) / tread).clamp(1, most.min(MOST_STEPS));
        Self {
            at,
            half,
            tread,
            rise,
            steps,
        }
    }

    /// Steps above or below the ground at a column.
    fn level(&self, i: i32, j: i32) -> i32 {
        let away = (i - self.at[0]).abs().max((j - self.at[1]).abs());
        if away > self.half {
            0
        } else {
            ((self.half - away) / self.tread + 1).min(self.steps)
        }
    }
}

/// Terrain being laid out: the height of every column in units, and its steps from the ground.
struct Plan {
    size: i32,
    height: Vec<i32>,
    level: Vec<i32>,
}

impl Plan {
    fn new(size: i32) -> Self {
        let n = (size * size) as usize;
        Self {
            size,
            height: vec![0; n],
            level: vec![0; n],
        }
    }

    /// Raise a rectangle by one low plate, wherever the ground carries less than two.
    fn plate(&mut self, from: [i32; 2], to: [i32; 2], rise: i32) {
        for j in from[1].max(0)..to[1].min(self.size) {
            for i in from[0].max(0)..to[0].min(self.size) {
                let k = (j * self.size + i) as usize;
                if (0..2).contains(&self.level[k]) {
                    self.level[k] += 1;
                    self.height[k] += rise;
                }
            }
        }
    }

    fn hill(&mut self, hill: &Hill) {
        let [x, z] = hill.at;
        for j in (z - hill.half).max(0)..=(z + hill.half).min(self.size - 1) {
            for i in (x - hill.half).max(0)..=(x + hill.half).min(self.size - 1) {
                let k = (j * self.size + i) as usize;
                self.level[k] = hill.level(i, j);
                self.height[k] = self.level[k] * hill.rise;
            }
        }
    }

    fn field(&self) -> Result<BlockField> {
        let n = self.size as usize;
        let corner = -0.5 * self.size as Real * CELL;
        let heights = self.height.iter().map(|&h| Real::from(h) * UNIT).collect();
        BlockField::new(n, n, CELL, [corner; 2], heights)
    }
}

/// The world on show.
pub struct Country {
    pub field: BlockField,
    pub hills: Vec<Hill>,
    /// Steps of every column above or below the ground.
    pub level: Vec<i32>,
}

/// Columns along each side of the world on show, and the width of its bare border.
const COUNTRY: i32 = 900;
const BORDER: i32 = 10;

/// Hills and pits of many sizes at free places, their steps growing from 5 cm at one side of
/// the world to 18 cm at the other, and low plates on the ground between them.
pub fn country(seed: u64) -> Result<Country> {
    let mut random = Random(seed);
    let mut plan = Plan::new(COUNTRY);
    for _ in 0..1500 {
        let at = [0; 2].map(|_| random.below(COUNTRY as usize) as i32);
        let size = [0; 2].map(|_| 8 + random.below(40) as i32);
        plan.plate(
            at,
            [at[0] + size[0], at[1] + size[1]],
            25 + random.below(30) as i32,
        );
    }
    let mut hills: Vec<Hill> = Vec::new();
    for round in 0..6000 {
        let largest = if round < 600 { 58 } else { 34 };
        let half = 16 + random.below(largest - 16) as i32;
        let room = COUNTRY - 2 * (half + BORDER);
        let at = [0; 2].map(|_| half + BORDER + random.below(room as usize) as i32);
        let apart = |h: &Hill| {
            let away = (h.at[0] - at[0]).abs().max((h.at[1] - at[1]).abs());
            away > h.half + half + 9
        };
        if !hills.iter().all(apart) {
            continue;
        }
        let along = f64::from(at[0]) / f64::from(COUNTRY);
        let rise = (50.0 + 130.0 * (along + random.between(-0.12, 0.12)).clamp(0.0, 1.0)) as i32;
        let tread = 3 + random.below(2) as i32;
        let sign = if random.unit() < 0.7 { 1 } else { -1 };
        hills.push(Hill::fitted(at, half, tread, sign * rise, 10, 2000 / rise));
    }
    for hill in &hills {
        plan.hill(hill);
    }
    Ok(Country {
        field: plan.field()?,
        hills,
        level: plan.level,
    })
}

/// Rows of rising difficulty and lanes of the training ground, and the width of a tile (m).
pub const GRADES: usize = 10;
pub const LANES: usize = 10;
pub const TILE: Real = 8.0;

/// Height of one step in row `grade` (m).
pub fn step_height(grade: usize) -> Real {
    0.02 * grade as Real
}

/// Training ground of the same terrain, sorted: a hill or a pit in the middle of every tile,
/// from flat ground in the first row to steps of 18 cm in the last. Every fifth lane has plates.
pub fn school(seed: u64) -> Result<BlockField> {
    let mut random = Random(seed);
    let tile = (TILE / CELL) as i32;
    let mut plan = Plan::new(tile * GRADES as i32);
    for grade in 0..GRADES {
        let rise = (step_height(grade) / UNIT).round() as i32;
        for lane in 0..LANES {
            let corner = [grade as i32 * tile, lane as i32 * tile];
            let middle = corner.map(|c| c + tile / 2);
            if lane % 5 == 4 {
                for _ in 0..14 {
                    let at = corner.map(|c| c + random.below(tile as usize - 20) as i32);
                    let size = [0; 2].map(|_| 8 + random.below(28) as i32);
                    plan.plate(at, [at[0] + size[0], at[1] + size[1]], rise.min(110));
                }
            } else {
                let tread = 3 + (lane % 2) as i32;
                let sign = if lane % 5 < 2 { 1 } else { -1 };
                plan.hill(&Hill::fitted(middle, 34, tread, sign * rise, 12, 12));
            }
        }
    }
    plan.field()
}

/// Middle of a training tile (x, z).
pub fn tile_middle(grade: usize, lane: usize) -> [Real; 2] {
    let at = |k: usize, n: usize| (k as Real + 0.5 - 0.5 * n as Real) * TILE;
    [at(grade, GRADES), at(lane, LANES)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_column_is_more_than_fifteen_steps_from_the_ground() {
        let mut highest = 0;
        for seed in 0..4 {
            let country = country(seed).unwrap();
            assert!(country.hills.len() > 60, "{}", country.hills.len());
            let top = country.level.iter().map(|l| l.abs()).max().unwrap();
            assert!(top <= MOST_STEPS, "{top}");
            highest = highest.max(top);
            for (k, &level) in country.level.iter().enumerate() {
                let (i, j) = (k as i64 % 900, k as i64 / 900);
                let height = country.field.top(i, j).abs();
                assert!(
                    height <= Real::from(level.abs()) * 0.1801,
                    "{height} {level}"
                );
                assert!(height <= 2.0);
            }
        }
        assert!(highest >= 10, "{highest}");
    }

    #[test]
    fn hills_stand_clear_of_each_other_and_their_steps_grow_across_the_world() {
        let country = country(1).unwrap();
        for (k, a) in country.hills.iter().enumerate() {
            for b in &country.hills[..k] {
                let away = (a.at[0] - b.at[0]).abs().max((a.at[1] - b.at[1]).abs());
                assert!(away > a.half + b.half);
            }
            assert!((50..=180).contains(&a.rise.abs()) && a.tread >= 3);
        }
        let mean = |low: i32, high: i32| {
            let rises = country
                .hills
                .iter()
                .filter(|h| (low..high).contains(&h.at[0]));
            let rises: Vec<i32> = rises.map(|h| h.rise.abs()).collect();
            rises.iter().sum::<i32>() / rises.len() as i32
        };
        assert!(mean(600, 900) > mean(0, 300) + 50);
    }

    #[test]
    fn training_rows_rise_from_flat_to_eighteen_centimetres() {
        let field = school(1).unwrap();
        for grade in 0..GRADES {
            let [x, z] = tile_middle(grade, 0);
            let edge = field.height(x - 3.35, z);
            assert!((edge - step_height(grade)).abs() < 1e-9, "{grade}: {edge}");
            assert_eq!(field.height(x - 3.95, z), 0.0);
            assert!(field.height(x, z) <= 12.0 * step_height(grade) + 1e-9);
        }
    }
}
