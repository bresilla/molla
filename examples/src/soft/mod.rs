//! Soft bodies: Neo-Hookean tetrahedral solids on VBD.

pub mod jelly_cube;
pub mod jelly_stairs;
pub mod soft_drop;
pub mod soft_gripper;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&jelly_cube::SPEC),
    Entry::Scene(&jelly_stairs::SPEC),
    Entry::Scene(&soft_drop::SPEC),
    Entry::Scene(&soft_gripper::SPEC),
];
