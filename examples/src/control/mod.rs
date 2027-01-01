//! Control: inverse kinematics, operational-space control and batched arm environments.

pub mod arm_fleet;
pub mod arm_ik;
pub mod arm_swarm;
pub mod crane_sway;
pub mod ik_arm;
pub mod osc_arm;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&ik_arm::SPEC),
    Entry::Scene(&osc_arm::SPEC),
    Entry::Scene(&arm_fleet::SPEC),
    Entry::Scene(&crane_sway::SPEC),
    Entry::App(&arm_ik::APP),
    Entry::App(&arm_swarm::APP),
];
