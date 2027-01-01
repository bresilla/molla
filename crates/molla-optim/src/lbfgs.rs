//! Limited-memory BFGS (L-BFGS) quasi-Newton optimizer (CPU host path).
//!
//! Nocedal & Wright, *Numerical Optimization* (2nd ed.), Algorithm 7.4
//! (two-loop recursion) with Armijo backtracking line search and curvature
//! pair safeguarding. Well suited for smooth differentiable-physics
//! trajectory optimization and parameter identification where first-order
//! methods (Adam/SGD) converge slowly due to ill-conditioning.

use std::collections::VecDeque;

use molla_math::Real;

/// Configuration for [`LbfgsSolver::minimize`].
#[derive(Copy, Clone, Debug)]
pub struct LbfgsConfig {
    /// Number of `(s, y)` curvature pairs retained in memory (`m`).
    pub history: usize,
    /// Maximum number of outer L-BFGS iterations.
    pub max_iters: usize,
    /// Stop when `‖∇f‖_∞ ≤ grad_tol` (or L2 norm if smaller).
    pub grad_tol: Real,
    /// Stop when `‖Δθ‖_2 ≤ step_tol * (1 + ‖θ‖_2)`.
    pub step_tol: Real,
    /// Armijo sufficient-decrease parameter (`c₁ ∈ (0, 1)`).
    pub c1: Real,
    /// Maximum function evaluations during each backtracking line search.
    pub line_search_max_evals: usize,
    /// Backtracking contraction factor (`∈ (0, 1)`).
    pub backtrack_factor: Real,
    /// Minimum allowed line-search step length before declaring stall.
    pub min_step: Real,
    /// Optional upper bound on the initial search direction L2 norm.
    pub max_step_norm: Option<Real>,
}

impl Default for LbfgsConfig {
    fn default() -> Self {
        Self {
            history: 10,
            max_iters: 100,
            grad_tol: 1.0e-6,
            step_tol: 1.0e-12,
            c1: 1.0e-4,
            line_search_max_evals: 20,
            backtrack_factor: 0.5,
            min_step: 1.0e-12,
            max_step_norm: None,
        }
    }
}

/// Summary returned by [`LbfgsSolver::minimize`].
#[derive(Copy, Clone, Debug)]
pub struct LbfgsResult {
    /// Final objective value `f(θ)`.
    pub value: Real,
    /// Final L2 gradient norm `‖∇f(θ)‖₂`.
    pub grad_norm: Real,
    /// Number of outer iterations completed.
    pub iters: usize,
    /// Total objective + gradient evaluations performed.
    pub evals: usize,
    /// `true` if `grad_tol` or `step_tol` convergence was reached.
    pub converged: bool,
}

/// Stateless entry point for L-BFGS minimization.
pub struct LbfgsSolver;

impl LbfgsSolver {
    /// Minimize `f(params)` in place using L-BFGS with Armijo backtracking.
    ///
    /// `eval(params, grad)` must write `∇f(params)` into `grad` and return `f(params)`.
    pub fn minimize<F>(params: &mut [Real], cfg: &LbfgsConfig, mut eval: F) -> LbfgsResult
    where
        F: FnMut(&[Real], &mut [Real]) -> Real,
    {
        let n = params.len();
        if n == 0 {
            let value = eval(params, &mut []);
            return LbfgsResult {
                value,
                grad_norm: 0.0,
                iters: 0,
                evals: 1,
                converged: value.is_finite(),
            };
        }

        let m = cfg.history.max(1);
        let mut grad = vec![0.0; n];
        let mut f = eval(params, &mut grad);
        let mut evals = 1usize;
        let mut g_norm = l2_norm(&grad);
        if !f.is_finite() || !g_norm.is_finite() {
            return LbfgsResult {
                value: f,
                grad_norm: g_norm,
                iters: 0,
                evals,
                converged: false,
            };
        }
        if g_norm <= cfg.grad_tol {
            return LbfgsResult {
                value: f,
                grad_norm: g_norm,
                iters: 0,
                evals,
                converged: true,
            };
        }

        let mut s_hist: VecDeque<Vec<Real>> = VecDeque::with_capacity(m);
        let mut y_hist: VecDeque<Vec<Real>> = VecDeque::with_capacity(m);
        let mut rho_hist: VecDeque<Real> = VecDeque::with_capacity(m);

        let mut dir = vec![0.0; n];
        let mut q = vec![0.0; n];
        let mut trial_x = vec![0.0; n];
        let mut trial_g = vec![0.0; n];
        let mut alpha_buf = vec![0.0; m];

        let mut iters = 0usize;
        let mut converged = false;

        for iter in 0..cfg.max_iters {
            iters = iter + 1;

            // Two-loop recursion to compute p = -H_k * g_k.
            q.copy_from_slice(&grad);
            let k_hist = s_hist.len();
            for i in (0..k_hist).rev() {
                let a = rho_hist[i] * dot(&s_hist[i], &q);
                alpha_buf[i] = a;
                let y = &y_hist[i];
                for j in 0..n {
                    q[j] -= a * y[j];
                }
            }
            let gamma = if k_hist > 0 {
                let s_last = &s_hist[k_hist - 1];
                let y_last = &y_hist[k_hist - 1];
                let yy = dot(y_last, y_last);
                if yy > 1e-30 {
                    (dot(s_last, y_last) / yy).clamp(1e-12, 1e12)
                } else {
                    1.0
                }
            } else {
                1.0 / g_norm.max(1.0)
            };
            for j in 0..n {
                dir[j] = gamma * q[j];
            }
            for i in 0..k_hist {
                let beta = rho_hist[i] * dot(&y_hist[i], &dir);
                let coeff = alpha_buf[i] - beta;
                let s = &s_hist[i];
                for j in 0..n {
                    dir[j] += coeff * s[j];
                }
            }
            for d in &mut dir {
                *d = -*d;
            }

            // Safeguard: reset to steepest descent if not a descent direction.
            let mut slope = dot(&grad, &dir);
            if !slope.is_finite() || slope >= 0.0 {
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                let inv = 1.0 / g_norm.max(1.0);
                for j in 0..n {
                    dir[j] = -grad[j] * inv;
                }
                slope = dot(&grad, &dir);
            }

            if let Some(max_norm) = cfg.max_step_norm {
                let d_norm = l2_norm(&dir);
                if d_norm > max_norm && max_norm > 0.0 {
                    let scale = max_norm / d_norm;
                    for d in &mut dir {
                        *d *= scale;
                    }
                    slope *= scale;
                }
            }

            // Armijo backtracking line search.
            let mut step = 1.0_f64;
            let mut accepted = false;
            let mut f_next = f;
            for _ in 0..cfg.line_search_max_evals {
                for j in 0..n {
                    trial_x[j] = params[j] + step * dir[j];
                }
                f_next = eval(&trial_x, &mut trial_g);
                evals += 1;
                if f_next.is_finite()
                    && trial_g.iter().all(|g| g.is_finite())
                    && f_next <= f + cfg.c1 * step * slope
                {
                    accepted = true;
                    break;
                }
                step *= cfg.backtrack_factor;
                if step < cfg.min_step {
                    break;
                }
            }

            if !accepted {
                // If history was non-empty, try clearing curvature memory once
                // and continuing from steepest descent on the next iteration.
                if !s_hist.is_empty() {
                    s_hist.clear();
                    y_hist.clear();
                    rho_hist.clear();
                    continue;
                }
                break;
            }

            // Compute curvature pair (s, y).
            let mut s = vec![0.0; n];
            let mut y = vec![0.0; n];
            for j in 0..n {
                s[j] = trial_x[j] - params[j];
                y[j] = trial_g[j] - grad[j];
            }
            let s_norm = l2_norm(&s);
            let y_norm = l2_norm(&y);
            let sy = dot(&s, &y);

            // Commit step.
            params.copy_from_slice(&trial_x);
            grad.copy_from_slice(&trial_g);
            f = f_next;
            g_norm = l2_norm(&grad);

            if g_norm <= cfg.grad_tol {
                converged = true;
                break;
            }
            if s_norm <= cfg.step_tol * (1.0 + l2_norm(params)) {
                converged = true;
                break;
            }

            // Curvature safeguard before pushing (s, y).
            if sy > 1e-12 * s_norm * y_norm {
                if s_hist.len() == m {
                    s_hist.pop_front();
                    y_hist.pop_front();
                    rho_hist.pop_front();
                }
                s_hist.push_back(s);
                y_hist.push_back(y);
                rho_hist.push_back(1.0 / sy);
            }
        }

        LbfgsResult {
            value: f,
            grad_norm: g_norm,
            iters,
            evals,
            converged,
        }
    }
}

#[inline]
fn dot(a: &[Real], b: &[Real]) -> Real {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn l2_norm(a: &[Real]) -> Real {
    dot(a, a).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lbfgs_solves_rosenbrock_2d_and_10d() {
        // 2D Rosenbrock: f(x, y) = (1 - x)^2 + 100(y - x^2)^2, min at (1, 1).
        let mut x = vec![-1.2, 1.0];
        let res = LbfgsSolver::minimize(
            &mut x,
            &LbfgsConfig {
                max_iters: 100,
                grad_tol: 1e-9,
                ..Default::default()
            },
            |p, g| {
                let a = 1.0 - p[0];
                let b = p[1] - p[0] * p[0];
                g[0] = -2.0 * a - 400.0 * p[0] * b;
                g[1] = 200.0 * b;
                a * a + 100.0 * b * b
            },
        );
        assert!(res.converged, "2D Rosenbrock did not converge: {res:?}");
        assert!(res.value < 1e-14, "value={}", res.value);
        assert!((x[0] - 1.0).abs() < 1e-6 && (x[1] - 1.0).abs() < 1e-6);

        // 10D coupled Rosenbrock.
        let mut x10 = vec![-0.5; 10];
        let res10 = LbfgsSolver::minimize(
            &mut x10,
            &LbfgsConfig {
                history: 12,
                max_iters: 250,
                grad_tol: 1e-8,
                ..Default::default()
            },
            |p, g| {
                g.fill(0.0);
                let mut f = 0.0;
                for i in 0..p.len() - 1 {
                    let a = 1.0 - p[i];
                    let b = p[i + 1] - p[i] * p[i];
                    f += a * a + 100.0 * b * b;
                    g[i] += -2.0 * a - 400.0 * p[i] * b;
                    g[i + 1] += 200.0 * b;
                }
                f
            },
        );
        assert!(
            res10.converged,
            "10D Rosenbrock did not converge: {res10:?}"
        );
        assert!(res10.value < 1e-12, "value={}", res10.value);
        for &xi in &x10 {
            assert!((xi - 1.0).abs() < 1e-5, "xi={xi}");
        }
    }

    #[test]
    fn lbfgs_handles_ill_conditioned_quadratic_faster_than_first_order() {
        let diag = [1.0, 10.0, 100.0, 1000.0];
        let target = [2.0, -1.5, 0.7, -0.3];
        let mut x = vec![0.0; 4];
        let res = LbfgsSolver::minimize(
            &mut x,
            &LbfgsConfig {
                max_iters: 40,
                grad_tol: 1e-9,
                ..Default::default()
            },
            |p, g| {
                let mut f = 0.0;
                for i in 0..4 {
                    let d = p[i] - target[i];
                    f += 0.5 * diag[i] * d * d;
                    g[i] = diag[i] * d;
                }
                f
            },
        );
        assert!(res.converged, "res={res:?}");
        assert!(res.iters <= 35, "took {} iters", res.iters);
        for i in 0..4 {
            assert!((x[i] - target[i]).abs() < 1e-8);
        }
    }
}
