//! Granular media: MLS-MPM sand with Drucker-Prager plasticity.

pub mod field_blade;
pub mod grain_trailer;
pub mod hourglass;
pub mod live_blade;
pub mod mixing_drum;
pub mod mud_stuck;
pub mod sand_avalanche;
pub mod sand_castle;
pub mod sand_collapse;
pub mod sand_collapse_gate;
pub mod sand_drift;
pub mod sand_excavator;
pub mod sand_field;
pub mod sand_footprint;
pub mod sand_footprint_fine;
pub mod sand_impact;
pub mod sand_impact_large;
pub mod sand_mound;
pub mod sand_plough;
pub mod sand_pour;
pub mod sand_pour_large;
pub mod sand_silo;
pub mod sand_silo_deep;
pub mod sand_stamp;
pub mod sand_wheel_braked;
pub mod sand_wheel_heavy;
pub mod wheel_then_blade;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&sand_pour::SPEC),
    Entry::Scene(&sand_pour_large::SPEC),
    Entry::Scene(&sand_collapse::SPEC),
    Entry::Scene(&sand_collapse_gate::SPEC),
    Entry::Scene(&sand_silo::SPEC),
    Entry::Scene(&sand_silo_deep::SPEC),
    Entry::Scene(&sand_impact::SPEC),
    Entry::Scene(&sand_impact_large::SPEC),
    Entry::Scene(&sand_wheel_braked::SPEC),
    Entry::Scene(&sand_wheel_heavy::SPEC),
    Entry::Scene(&sand_footprint::SPEC),
    Entry::Scene(&sand_footprint_fine::SPEC),
    Entry::Scene(&sand_castle::SPEC),
    Entry::Scene(&sand_mound::SPEC),
    Entry::Scene(&sand_stamp::SPEC),
    Entry::Scene(&sand_field::SPEC),
    Entry::Scene(&sand_drift::SPEC),
    Entry::Scene(&mud_stuck::SPEC),
    Entry::Scene(&hourglass::SPEC),
    Entry::Scene(&mixing_drum::SPEC),
    Entry::Scene(&sand_avalanche::SPEC),
    Entry::Scene(&sand_excavator::SPEC),
    Entry::Scene(&sand_plough::SPEC),
    Entry::Scene(&grain_trailer::SPEC),
    Entry::Scene(&field_blade::SPEC),
    Entry::Scene(&wheel_then_blade::SPEC),
    Entry::Scene(&live_blade::SPEC),
];
