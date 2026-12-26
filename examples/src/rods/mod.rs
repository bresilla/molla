//! Rods and strands: VBD cables, bonded strand bridges and the cable lab.

pub mod cable_lab;
pub mod cantilever_beams;
pub mod cargo_bridge;
pub mod cargo_bridge_gpu;
pub mod hair_strands;
pub mod net_catch;
pub mod rope_bridge;
pub mod vbd_cable;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&vbd_cable::SPEC),
    Entry::Scene(&rope_bridge::SPEC),
    Entry::Scene(&hair_strands::SPEC),
    Entry::Scene(&net_catch::SPEC),
    Entry::Scene(&cantilever_beams::SPEC),
    Entry::Scene(&cargo_bridge::SPEC),
    Entry::Scene(&cargo_bridge_gpu::SPEC),
    Entry::App(&cable_lab::APP),
];
