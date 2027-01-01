//! Fields of soil that remember what drove over them.
//!
//! A [`Field`] is a grid of soil columns in tiles of [`TILE`] by [`TILE`]. A column keeps the
//! mass and the height of its soil apart, so a rut can be pressed soil, soil pushed aside, or
//! both. Ground that nothing has touched takes no memory but one table entry per tile.
//!
//! Mass is counted in whole units of [`UNIT_MASS`], so it is exact. The field knows no wheels
//! and no pressure law: whoever presses on it reads a [`Footing`], decides how deep it goes and
//! calls [`Field::press`], then [`Field::push`] for the share that goes aside and
//! [`Field::settle`] to let slopes slip that have become too steep.

mod dig;
mod field;
mod ground;
mod saved;
mod slope;
mod tile;

pub use dig::Dug;
pub use field::{ColumnLayer, Field, Footing, Ledger};
pub use ground::{Ground, Layer, Surface};
pub use slope::{Settled, Slope};
pub use tile::TILE;

/// Mass of one unit of soil, kg: a power of two, so that sums of units are exact in `f64`.
pub const UNIT_MASS: f64 = 1.0 / 1_048_576.0;

/// Number of a column, `k * nx + i`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Column(pub u32);
