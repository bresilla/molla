//! Robots built in code: legs, grippers, hands, balancing and learned control.

pub mod arm;
pub mod blind_balancer;
pub mod dexterous_hand;
pub mod estimator;
pub mod gripper_pick;
pub mod hexapod_terrain;
pub mod humanoid_hills;
pub mod kit;
pub mod learned_policy;
pub mod legged;
pub mod parallel_robot;
pub mod quadruped_walk;
pub mod robot_leap;
pub mod robot_sorting_cell;
pub mod robot_team;
pub mod tendon_hand;
pub mod throw_to_target;
pub mod wheeled_balancer;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&quadruped_walk::SPEC),
    Entry::Scene(&gripper_pick::SPEC),
    Entry::Scene(&robot_sorting_cell::SPEC),
    Entry::Scene(&hexapod_terrain::SPEC),
    Entry::Scene(&tendon_hand::SPEC),
    Entry::Scene(&dexterous_hand::SPEC),
    Entry::Scene(&wheeled_balancer::SPEC),
    Entry::Scene(&parallel_robot::SPEC),
    Entry::Scene(&throw_to_target::SPEC),
    Entry::Scene(&learned_policy::SPEC),
    Entry::Scene(&robot_team::SPEC),
    Entry::Scene(&robot_leap::SPEC),
    Entry::Scene(&blind_balancer::SPEC),
    Entry::App(&humanoid_hills::APP),
];
