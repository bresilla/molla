//! Gradients: trajectory optimisation through the Featherstone adjoint.

pub mod ilqr_arm;
pub mod ilqr_cartpole;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&ilqr_cartpole::SPEC),
    Entry::Scene(&ilqr_arm::SPEC),
];
