//! Fluids: SPH water coupled to rigid bodies.

pub mod dam_break_boxes;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[Entry::Scene(&dam_break_boxes::SPEC)];
