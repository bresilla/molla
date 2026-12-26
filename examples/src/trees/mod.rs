//! Trees: strand branches that bend, cut and break, with leaves and wind.

pub mod adaptive_step;
pub mod apple_branch_break;
pub mod apple_tree;
pub mod apple_tree_model;
pub mod apple_tree_sim;
pub mod branch;
pub mod branch_draw;
pub mod grab_handle;
pub mod leafy_draw;
pub mod leafy_model;
pub mod leafy_tree;
pub mod orchard_wind;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&apple_branch_break::SPEC),
    Entry::App(&apple_tree::APP),
    Entry::App(&leafy_tree::APP),
    Entry::Scene(&orchard_wind::SPEC),
];
