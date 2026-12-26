//! Rigid contact: stacks, impacts and mixed shapes on meshes and heightfields.

pub mod box_pyramid;
pub mod brick_wall;
pub mod convex_pile;
pub mod domino_run;
pub mod incline_rest;
pub mod marble_run;
pub mod soft_press;
#[allow(dead_code)]
pub mod collision_pour;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&box_pyramid::SPEC),
    Entry::Scene(&brick_wall::SPEC),
    Entry::Scene(&brick_wall::SPEC_GPU),
    Entry::Scene(&collision_pour::SPEC),
    Entry::Scene(&incline_rest::SPEC),
    Entry::Scene(&domino_run::SPEC),
    Entry::Scene(&marble_run::SPEC),
    Entry::Scene(&convex_pile::SPEC),
    Entry::Scene(&soft_press::SPEC),
];
