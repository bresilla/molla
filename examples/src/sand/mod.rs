//! Granular media: MLS-MPM sand with Drucker-Prager plasticity.

pub mod sand_collapse;
pub mod sand_footprint;
pub mod sand_impact;
pub mod sand_pour;
pub mod sand_silo;
pub mod sand_wheel;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&sand_pour::SPEC),
    Entry::Scene(&sand_collapse::SPEC),
    Entry::Scene(&sand_silo::SPEC),
    Entry::Scene(&sand_impact::SPEC),
    Entry::Scene(&sand_wheel::SPEC),
    Entry::Scene(&sand_footprint::SPEC),
];
