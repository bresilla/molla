//! Robots built in code: legs, grippers, hands, balancing and learned control.

pub mod kit;
pub mod legged;
pub mod quadruped_walk;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&quadruped_walk::SPEC),
];
