//! VBD cloth: membranes with bending, friction and two-way rigid contact.

pub mod cloth_snap;
pub mod cloth_table;
pub mod flags;
pub mod hammock;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&hammock::SPEC),
    Entry::Scene(&cloth_table::SPEC),
    Entry::Scene(&cloth_snap::SPEC),
    Entry::Scene(&flags::SPEC),
];
