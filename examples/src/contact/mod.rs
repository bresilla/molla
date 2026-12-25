//! Rigid contact: stacks, impacts and mixed shapes on meshes and heightfields.

pub mod box_pyramid;
pub mod brick_wall;
pub mod incline_rest;
#[allow(dead_code)]
pub mod collision_pour;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&box_pyramid::SPEC),
    Entry::Scene(&brick_wall::SPEC),
    Entry::Scene(&brick_wall::SPEC_GPU),
    Entry::Scene(&collision_pour::SPEC),
    Entry::Scene(&incline_rest::SPEC),
];
