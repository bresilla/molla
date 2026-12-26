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
/// Fraction of the last pass's residual above which a pass is slow.
const SLOW: Real = 0.1;
/// Factor a slow pass scales the hard disk rows' regularization by.
const SHRINK: Real = 0.01;
/// Smallest fraction of its prepared value a hard disk row's regularization reaches.
const SHARPEST: Real = 1e-4;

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
    /// Smallest fraction of their prepared regularization the hard disk rows
    /// were scaled to, 1 without sharpening.
    pub sharpest: Real,
}

#[cfg(test)]
thread_local! {
    /// Keeps every pass of this thread's solves at the prepared regularization.
    pub(crate) static UNSHARPENED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether slow passes may sharpen the hard disk rows.
#[cfg(test)]
fn sharpening() -> bool {
    !UNSHARPENED.with(std::cell::Cell::get)
}

/// Whether slow passes may sharpen the hard disk rows.
#[cfg(not(test))]
fn sharpening() -> bool {
    true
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
/// with the force nearest it in the `R`-weighted norm. A pass whose residual
/// stays above `SLOW` of the last one scales every hard disk row's `R` by
/// `SHRINK`, down to `SHARPEST` of its prepared value. Passes that stop on
/// sharpened rows go on at the prepared `R`, without further sharpening,
/// until they stop there, the first of them from the rates that belong to
/// the sharpened forces, `M^-1 J' f` past the smooth accelerations.
/// The prepared `R`, `D` and targets are restored on every return, errors
/// included. `start` seeds the first pass's iterate.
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
    let mut stats = ExactSolveStats {
        sharpest: 1.0,
        ..ExactSolveStats::default()
    };
    let mut history = [Real::INFINITY; 2];
    let mut first = Vec::new();
    let prepared = (rows.r.clone(), rows.d.clone());
    let mut disk = vec![false; n];
    for blk in rows
        .blocks
        .iter()
        .filter(|b| b.kind == super::ConstraintKind::Disk)
    {
        disk[blk.row] = hard[blk.row];
        disk[blk.row + 1] = hard[blk.row + 1];
    }
    let mut sharpness: Real = 1.0;
    let mut checking = false;
    let solved = 'passes: {
        for pass in 0..passes.max(1) {
            for i in 0..n {
                rows.aref[i] = target[i]
                    + if hard[i] {
                        rows.r[i] * previous[i]
                    } else {
                        0.0
                    };
            }
            if let Err(error) = solve_with_scratch(
                config,
                mass,
                rows,
                qacc_smooth,
                qfrc_smooth,
                warm.as_deref(),
                out,
                scratch,
            ) {
                break 'passes Err(error);
            }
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
            let (stop, stalled, converged) =
                verdict(stats.residual, history[0], settled, tolerance);
            stats.stalled = stalled;
            stats.converged = converged;
            let slow = pass > 0 && stats.residual > SLOW * history[1];
            history = [history[1], stats.residual];
            previous.copy_from_slice(&out.force);
            if stop && sharpness >= 1.0 {
                break;
            }
            if stop {
                sharpness = 1.0;
                checking = true;
                rows.r.copy_from_slice(&prepared.0);
                rows.d.copy_from_slice(&prepared.1);
                history = [Real::INFINITY; 2];
                let mut rates = out.qfrc_constraint.clone();
                mass.solve(&mut rates);
                for (rate, smooth) in rates.iter_mut().zip(qacc_smooth) {
                    *rate += smooth;
                }
                warm = Some(rates);
                continue;
            } else if slow && !checking && sharpness > SHARPEST && sharpening() {
                sharpness = (sharpness * SHRINK).max(SHARPEST);
                stats.sharpest = sharpness;
                for i in (0..n).filter(|&i| disk[i]) {
                    rows.r[i] = sharpness * prepared.0[i];
                    rows.d[i] = 1.0 / rows.r[i];
                }
            }
            warm = Some(out.qacc.clone());
        }
        Ok(stats)
    };
    rows.aref.copy_from_slice(&target);
    rows.r.copy_from_slice(&prepared.0);
    rows.d.copy_from_slice(&prepared.1);
    solved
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
    #[test]
    fn nearly_redundant_disks_converge_in_few_passes_and_keep_their_regularization() {
        use super::super::{ConstraintSolverKind, FrictionCone, TreeWork};
        let mut mass = TreeMass::new(&[-1, -1, -1, -1]).unwrap();
        for k in 0..4 {
            mass.add(k, k, 1.0);
        }
        mass.factor().unwrap();
        let coupling = 5e-7_f64.sqrt();
        let mut rows = ConstraintRows::new(4, FrictionCone::Elliptic);
        rows.add_disk([&[(0, 1.0)], &[(1, 1.0)]], 1e3, 0).unwrap();
        rows.add_disk(
            [&[(0, 1.0), (2, coupling)], &[(1, 1.0), (3, coupling)]],
            1e3,
            1,
        )
        .unwrap();
        let target = [1.0, 0.5, 1.0, 0.5];
        rows.prepare_direct(
            &mass,
            &target,
            &[0.0; 4],
            &[1e-6; 4],
            &mut TreeWork::default(),
        )
        .unwrap();
        let prepared = (rows.r.clone(), rows.d.clone());
        let config = ConvexSolverConfig {
            solver: ConstraintSolverKind::Newton,
            iterations: 64,
            tolerance: 1e-24,
            ls_tolerance: 1e-10,
            ..ConvexSolverConfig::default()
        };
        let mut out = ConstraintSolution::default();
        let stats = solve_exact(
            &config,
            &mass,
            &mut rows,
            &[true; 4],
            &[0.0; 4],
            &[0.0; 4],
            None,
            None,
            32,
            1e-10,
            &mut out,
            &mut Scratch::default(),
        )
        .unwrap();
        assert!(stats.converged && stats.passes <= 6, "{stats:?}");
        assert_eq!((rows.r.clone(), rows.d.clone()), prepared);
        let a = &out.qacc;
        let slip = [
            a[0] - target[0],
            a[1] - target[1],
            a[0] + coupling * a[2] - target[2],
            a[1] + coupling * a[3] - target[3],
        ];
        assert!(slip.iter().all(|s| s.abs() < 1e-10), "{slip:?}");
    }
    #[test]
    fn a_pass_that_fails_restores_the_prepared_rows_and_targets() {
        use super::super::{ConstraintSolverKind, FrictionCone, TreeWork};
        let mut mass = TreeMass::new(&[-1, -1]).unwrap();
        for k in 0..2 {
            mass.add(k, k, 1.0);
        }
        mass.factor().unwrap();
        let mut rows = ConstraintRows::new(2, FrictionCone::Elliptic);
        rows.add_disk([&[(0, 1.0)], &[(1, 1.0)]], 1e3, 0).unwrap();
        rows.prepare_direct(
            &mass,
            &[1.0, 0.5],
            &[0.0; 2],
            &[1e-6; 2],
            &mut TreeWork::default(),
        )
        .unwrap();
        let prepared = (rows.aref.clone(), rows.r.clone(), rows.d.clone());
        assert!(prepared.1.iter().all(|&r| r > 0.0), "{prepared:?}");
        let config = ConvexSolverConfig {
            solver: ConstraintSolverKind::Newton,
            ..ConvexSolverConfig::default()
        };
        let solved = solve_exact(
            &config,
            &mass,
            &mut rows,
            &[true; 2],
            &[0.0; 1],
            &[0.0; 2],
            None,
            Some(&[2.0, -1.0]),
            8,
            1e-10,
            &mut ConstraintSolution::default(),
            &mut Scratch::default(),
        );
        assert!(solved.is_err(), "{solved:?}");
        assert_eq!(
            (rows.aref.clone(), rows.r.clone(), rows.d.clone()),
            prepared
        );
    }
}
