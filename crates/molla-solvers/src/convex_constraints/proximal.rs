//! Proximal-point passes that drive regularized rows to their exact targets.

use molla_core::{Error, Result};
use molla_math::Real;

use super::ConvexSolverConfig;
use super::primal::{ConstraintSolution, Scratch, solve_with_scratch};
use super::rows::{ConstraintRows, MINVAL};
use super::tree::TreeMass;

const FLOOR: Real = 1e-8;
/// Largest residual a stalled solve is accepted at.
const STALL: Real = 1e-7;
/// Fraction of the residual two passes back that a pass must stay under.
const PROGRESS: Real = 0.9;

/// Diagnostics of an exact row solve; a solve never fails on its residual.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExactSolveStats {
    pub passes: usize,
    pub newton_iterations: usize,
    /// Largest target violation of a hard row over its own target or force,
    /// floored at `FLOOR` of the largest among rows that carry force.
    pub residual: Real,
    /// The residual met the tolerance, or stalled at most `STALL`.
    pub converged: bool,
    /// The passes stopped on a residual that fell by under a tenth over the
    /// last two passes, with it and the violation over the first pass's
    /// scale at most `STALL`.
    pub stalled: bool,
}

/// Whether the passes stop at `residual`, given the residual two passes
/// before and the violation `settled` over the first pass's scale, as
/// (stop, stalled, converged).
fn verdict(residual: Real, before: Real, settled: Real, tolerance: Real) -> (bool, bool, bool) {
    if residual <= tolerance {
        (true, false, true)
    } else if residual.max(settled) <= STALL && residual > PROGRESS * before {
        (true, true, true)
    } else {
        (false, false, false)
    }
}

/// Solve rows prepared by [`ConstraintRows::prepare_direct`] so that rows
/// marked `hard` meet their targets: every pass shifts the hard targets by
/// `R f` of the previous pass, a proximal-point iteration on the dual that
/// starts from `centre`, or `f = 0` without one, and so leaves redundant rows
/// with the force nearest it in the `R`-weighted norm. `start` seeds the first
/// pass's iterate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_exact(
    config: &ConvexSolverConfig,
    mass: &TreeMass,
    rows: &mut ConstraintRows,
    hard: &[bool],
    qacc_smooth: &[Real],
    qfrc_smooth: &[Real],
    start: Option<&[Real]>,
    centre: Option<&[Real]>,
    passes: usize,
    tolerance: Real,
    out: &mut ConstraintSolution,
    scratch: &mut Scratch,
) -> Result<ExactSolveStats> {
    let n = rows.nefc();
    let mut previous = match centre {
        None => vec![0.0; n],
        Some(force) if force.len() == n && force.iter().all(|f| f.is_finite()) => force.to_vec(),
        Some(_) => return Err(Error::Solver("invalid proximal centre".into())),
    };
    let target = rows.aref.clone();
    let mut warm: Option<Vec<Real>> = start.map(<[Real]>::to_vec);
    let mut stats = ExactSolveStats::default();
    let mut history = [Real::INFINITY; 2];
    let mut first = Vec::new();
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
        if pass == 0 {
            first = (0..n).map(|i| own(i).max(floor)).collect();
        }
        let shift = |i: usize| rows.r[i] * (out.force[i] - previous[i]).abs();
        let worst = |scale: &dyn Fn(usize) -> Real| {
            (0..n)
                .filter(|&i| hard[i])
                .map(|i| shift(i) / scale(i))
                .fold(0.0, Real::max)
        };
        stats.residual = worst(&|i| own(i).max(floor));
        let settled = worst(&|i| first[i]);
        let (stop, stalled, converged) = verdict(stats.residual, history[0], settled, tolerance);
        stats.stalled = stalled;
        stats.converged = converged;
        history = [history[1], stats.residual];
        previous.copy_from_slice(&out.force);
        if stop {
            break;
        }
        warm = Some(out.qacc.clone());
    }
    rows.aref.copy_from_slice(&target);
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_stop_on_a_stalled_residual_and_accept_it_only_below_the_floor() {
        assert_eq!(
            verdict(1e-11, Real::INFINITY, 1e-11, 1e-10),
            (true, false, true)
        );
        assert_eq!(
            verdict(1e-3, Real::INFINITY, 1e-3, 1e-10),
            (false, false, false)
        );
        assert_eq!(verdict(5e-9, 1e-8, 5e-9, 1e-10), (false, false, false));
        assert_eq!(verdict(5e-9, 5.2e-9, 5e-9, 1e-10), (true, true, true));
        assert_eq!(verdict(9e-8, 9.5e-8, 9e-8, 1e-10), (true, true, true));
        assert_eq!(verdict(2e-7, 2.1e-7, 2e-7, 1e-10), (false, false, false));
        assert_eq!(verdict(1e-3, 1e-3, 1e-3, 1e-10), (false, false, false));
        assert_eq!(verdict(5e-8, 5.2e-8, 1e-6, 1e-10), (false, false, false));
    }
}
