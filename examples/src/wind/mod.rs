//! Wind: gusts that travel over the ground and what stands in them.

pub mod drones;
mod flag;
mod grass;
pub mod meadow;
pub mod race;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&drones::SPEC),
    Entry::Scene(&meadow::SPEC),
    Entry::Scene(&race::SPEC),
];
