//! Actuators: tendons, muscles and suction on Featherstone.

pub mod muscle_arm;
pub mod tendon_rig;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&tendon_rig::SPEC),
    Entry::Scene(&muscle_arm::SPEC),
];
