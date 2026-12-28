//! Rigid contact: stacks, impacts and mixed shapes on meshes and heightfields.

pub mod box_pyramid;
pub mod brick_wall;
#[allow(dead_code)]
pub mod collision_pour;
pub mod chain_reaction;
pub mod convex_pile;
pub mod domino_run;
pub mod friction_race;
pub mod great_chain;
pub mod incline_rest;
pub mod marble_run;
pub mod pea_belts;
pub mod pea_crop;
pub mod pea_thresher;
pub mod soft_press;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&box_pyramid::SPEC),
    Entry::Scene(&brick_wall::SPEC),
    Entry::Scene(&brick_wall::SPEC_GPU),
    Entry::Scene(&collision_pour::SPEC),
    Entry::Scene(&incline_rest::SPEC),
    Entry::Scene(&friction_race::SPEC),
    Entry::Scene(&domino_run::SPEC),
    Entry::Scene(&marble_run::SPEC),
    Entry::Scene(&convex_pile::SPEC),
    Entry::Scene(&chain_reaction::SPEC),
    Entry::Scene(&soft_press::SPEC),
    Entry::Scene(&pea_thresher::SPEC),
    Entry::Scene(&pea_belts::SPEC),
    Entry::Scene(&great_chain::bench::SPEC),
    Entry::Scene(&great_chain::look::SPEC),
    Entry::Scene(&great_chain::look::LAMP),
    Entry::Scene(&great_chain::look::SWITCH),
];
