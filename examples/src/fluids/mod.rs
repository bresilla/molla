//! Fluids: SPH water coupled to rigid bodies.

pub mod dam_break_boxes;
pub mod floating_blocks;
pub mod water_wheel;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&dam_break_boxes::SPEC),
    Entry::Scene(&floating_blocks::SPEC),
    Entry::Scene(&water_wheel::SPEC),
];
