//! Space: zero-g docking and a two-stage launch vehicle on the space devices.

pub mod planetary_lander;
pub mod space_docking;
pub mod starship;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&planetary_lander::SPEC),
    Entry::App(&space_docking::APP),
    Entry::App(&starship::APP),
];
