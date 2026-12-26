//! Fluids: SPH water coupled to rigid bodies.

pub mod boat_waves;
pub mod dam_break_boxes;
pub mod floating_blocks;
pub mod slosh_tank;
pub mod water_pour;
pub mod water_wheel;
pub mod wave_tank;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&dam_break_boxes::SPEC),
    Entry::Scene(&floating_blocks::SPEC),
    Entry::Scene(&water_wheel::SPEC),
    Entry::Scene(&wave_tank::SPEC),
    Entry::Scene(&boat_waves::SPEC),
    Entry::Scene(&slosh_tank::SPEC),
    Entry::Scene(&water_pour::SPEC),
];
