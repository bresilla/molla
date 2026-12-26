//! Joints and linkages: hinges, sliders, ball joints and closed loops.

pub mod cartpole;
pub mod chain_stairs;
pub mod chain_whip;
pub mod double_pendulum;
pub mod four_bar;
pub mod gear_train;
pub mod gyro_tops;
pub mod long_chain;
pub mod newtons_cradle;
pub mod pendulum;
pub mod ragdoll_stairs;
pub mod walking_linkage;
pub mod wrecking_ball;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&pendulum::SPEC),
    Entry::Scene(&double_pendulum::SPEC),
    Entry::Scene(&cartpole::SPEC),
    Entry::Scene(&four_bar::SPEC),
    Entry::Scene(&chain_stairs::SPEC),
    Entry::Scene(&newtons_cradle::SPEC),
    Entry::Scene(&gyro_tops::SPEC),
    Entry::Scene(&gear_train::SPEC),
    Entry::Scene(&wrecking_ball::SPEC),
    Entry::Scene(&ragdoll_stairs::SPEC),
    Entry::Scene(&walking_linkage::SPEC),
    Entry::Scene(&long_chain::SPEC),
    Entry::Scene(&chain_whip::SPEC),
];
