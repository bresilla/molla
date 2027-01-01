//! Trees: strand branches that bend, cut and break, with leaves and wind.

pub mod adaptive_step;
pub mod apple_branch_break;
pub mod apple_tree;
pub mod apple_tree_model;
pub mod apple_tree_sim;
pub mod big_tree_beam;
pub mod big_tree_draw;
pub mod big_tree_foliage;
#[cfg(test)]
mod big_tree_jolt;
#[cfg(test)]
mod big_tree_landing;
pub mod big_tree_model;
pub mod big_tree_pictures;
#[cfg(test)]
mod big_tree_rest;
pub mod big_tree_saves;
pub mod big_tree_sim;
pub mod big_tree_storm;
pub mod branch;
pub mod branch_draw;
pub mod grab_handle;
pub mod leafy_draw;
pub mod leafy_model;
pub mod leafy_tree;
pub mod orchard_wind;
pub mod tree_felling;
pub mod trunk_snap;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&apple_branch_break::SPEC),
    Entry::App(&apple_tree::APP),
    Entry::App(&leafy_tree::APP),
    Entry::Scene(&orchard_wind::SPEC),
    Entry::Scene(&big_tree_storm::SPEC),
    Entry::Scene(&trunk_snap::SPEC),
    Entry::Scene(&tree_felling::SPEC),
];
