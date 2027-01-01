//! VBD cloth: membranes with bending, friction, self-collision and two-way rigid contact.

pub mod cloth_fold;
pub mod cloth_snap;
pub mod cloth_swing;
pub mod cloth_table;
pub mod flags;
pub mod hammock;
pub mod silk_over_sphere;
pub mod trampoline;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&hammock::SPEC),
    Entry::Scene(&cloth_table::SPEC),
    Entry::Scene(&cloth_snap::SPEC),
    Entry::Scene(&cloth_fold::SPEC),
    Entry::Scene(&flags::SPEC),
    Entry::Scene(&silk_over_sphere::SPEC),
    Entry::Scene(&trampoline::SPEC),
    Entry::Scene(&cloth_swing::SPEC),
];
