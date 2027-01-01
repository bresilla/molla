//! Engines, motors and fuel cells: from the fuel or the battery to the turning shaft.

pub mod battery_to_wheels;
pub mod cutaway;
pub mod diesel_pto;
pub mod engine_cycle;
pub mod engine_layouts;
pub mod engine_rotary;
pub mod fuel_to_wheels;
pub mod gears;
pub mod hydrogen_cell;
pub mod live_plough;
pub mod live_tiller;
pub mod live_tractor;
pub mod motor_cut;
pub mod motor_field;
pub mod pace;
pub mod sound;
pub mod tractor_giant;
pub mod tractor_hydrogen;
pub mod tractor_plough;
pub mod tractor_recoil;
pub mod tractor_tree;
pub mod wind_lifts;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&engine_cycle::SPEC),
    Entry::Scene(&engine_rotary::SPEC),
    Entry::Scene(&engine_layouts::SPEC),
    Entry::Scene(&diesel_pto::SPEC),
    Entry::Scene(&fuel_to_wheels::SPEC),
    Entry::Scene(&tractor_plough::SPEC),
    Entry::Scene(&live_plough::SPEC),
    Entry::Scene(&live_tiller::SPEC),
    Entry::Scene(&tractor_tree::SPEC),
    Entry::Scene(&motor_field::SPEC),
    Entry::Scene(&battery_to_wheels::SPEC),
    Entry::Scene(&wind_lifts::SPEC),
    Entry::Scene(&hydrogen_cell::SPEC),
    Entry::Scene(&tractor_hydrogen::SPEC),
];
