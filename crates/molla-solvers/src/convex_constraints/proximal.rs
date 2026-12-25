//! Proximal-point passes that drive regularized rows to their exact targets.

use molla_core::Result;
use molla_math::Real;

use super::ConvexSolverConfig;
use super::primal::{ConstraintSolution, Scratch, solve_with_scratch};
use super::rows::{ConstraintRows, MINVAL};
use super::tree::TreeMass;

const FLOOR: Real = 1e-8;

/// Diagnostics of [`solve_exact`]; a solve never fails on its residual.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExactSolveStats {
    pub passes: usize,
    pub newton_iterations: usize,
    /// Largest target violation of a hard row over its own target or force,
    /// floored at `FLOOR` of the largest among rows that carry force.
    pub residual: Real,
    pub converged: bool,
}

/// Solve rows prepared by [`ConstraintRows::prepare_direct`] so that rows
/// marked `hard` meet their targets: every pass shifts the hard targets by
/// `R f` of the previous pass, a proximal-point iteration on the dual that
/// starts from `f = 0` and so leaves redundant rows with the least
/// `R`-weighted force. `start` seeds the first pass's iterate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_exact(
    config: &ConvexSolverConfig,
    mass: &TreeMass,
    rows: &mut ConstraintRows,
    hard: &[bool],
    qacc_smooth: &[Real],
    qfrc_smooth: &[Real],
    start: Option<&[Real]>,
    passes: usize,
    tolerance: Real,
    out: &mut ConstraintSolution,
    scratch: &mut Scratch,
) -> Result<ExactSolveStats> {
    let n = rows.nefc();
    let target = rows.aref.clone();
    let mut previous = vec![0.0; n];
    let mut warm: Option<Vec<Real>> = start.map(<[Real]>::to_vec);
    let mut stats = ExactSolveStats::default();
    for pass in 0..passes.max(1) {
        for i in 0..n {
            rows.aref[i] = target[i]
                + if hard[i] {
                    rows.r[i] * previous[i]
                } else {
                    0.0
                };
        }
        solve_with_scratch(
            config,
            mass,
            rows,
            qacc_smooth,
            qfrc_smooth,
            warm.as_deref(),
            out,
            scratch,
        )?;
        stats.passes = pass + 1;
        stats.newton_iterations += out.stats.iterations;
        let own = |i: usize| target[i].abs().max(rows.diag_a[i] * out.force[i].abs());
        let floor = FLOOR
            * (0..n)
                .filter(|&i| out.force[i] != 0.0)
                .map(own)
                .fold(MINVAL, Real::max);
        stats.residual = (0..n)
            .filter(|&i| hard[i])
            .map(|i| rows.r[i] * (out.force[i] - previous[i]).abs() / own(i).max(floor))
            .fold(0.0, Real::max);
        stats.converged = stats.residual <= tolerance;
        previous.copy_from_slice(&out.force);
        if stats.converged {
            break;
        }
        warm = Some(out.qacc.clone());
    }
    rows.aref.copy_from_slice(&target);
    Ok(stats)
}
