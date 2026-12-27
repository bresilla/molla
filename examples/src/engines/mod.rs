//! Combustion engines: from the burning gas to the turning shaft.

pub mod cutaway;
pub mod engine_cycle;
pub mod engine_layouts;
pub mod engine_rotary;
pub mod pace;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&engine_cycle::SPEC),
    Entry::Scene(&engine_rotary::SPEC),
    Entry::Scene(&engine_layouts::SPEC),
];
