//! Levenberg-Marquardt (damped Gauss-Newton) nonlinear least-squares solver.
//!
//! Minimizes `f(θ) = ½ ‖r(θ)‖₂²` using Marquardt diagonal scaling and Nielsen's
//! smooth trust-region damping update. Ideal for robotics inverse kinematics,
//! physics parameter identification (mass / inertia / stiffness estimation),
//! and trajectory residual fitting.

use molla_math::Real;
use molla_math::dense_solve::dense_chol;

/// Configuration for [`LmSolver::minimize`] and [`LmSolver::minimize_fd`].
#[derive(Copy, Clone, Debug)]
pub struct LmConfig {
    /// Maximum outer iterations.
    pub max_iters: usize,
    /// Stop when `‖r(θ)‖₂ ≤ residual_tol`.
    pub residual_tol: Real,
    /// Stop when `‖Jᵀ r‖_∞ ≤ grad_tol`.
    pub grad_tol: Real,
    /// Stop when `‖Δθ‖₂ ≤ step_tol * (1 + ‖θ‖₂)`.
    pub step_tol: Real,
    /// Initial damping parameter `λ₀ > 0`.
    pub initial_damping: Real,
    /// Lower bound on damping `λ`.
    pub min_damping: Real,
    /// Upper bound on damping `λ`.
    pub max_damping: Real,
}

impl Default for LmConfig {
    fn default() -> Self {
        Self {
            max_iters: 100,
            residual_tol: 1.0e-9,
            grad_tol: 1.0e-9,
            step_tol: 1.0e-12,
            initial_damping: 1.0e-3,
            min_damping: 1.0e-12,
            max_damping: 1.0e12,
        }
    }
}

/// Summary returned by [`LmSolver::minimize`] / [`LmSolver::minimize_fd`].
#[derive(Copy, Clone, Debug)]
pub struct LmResult {
    /// Final least-squares objective `½ ‖r‖₂²`.
    pub cost: Real,
    /// Final residual norm `‖r‖₂`.
    pub residual_norm: Real,
    /// Final gradient infinity-norm `‖Jᵀ r‖_∞`.
    pub grad_norm: Real,
    /// Number of iterations performed.
    pub iters: usize,
    /// Number of residual evaluations performed.
    pub evals: usize,
    /// `true` if any convergence criterion was met.
    pub converged: bool,
}

/// Stateless entry point for Levenberg-Marquardt nonlinear least squares.
pub struct LmSolver;

impl LmSolver {
    /// Minimize `½ ‖r(params)‖₂²` given an analytical residual + Jacobian callback.
    ///
    /// `eval(params, residuals, jacobian)` must write:
    /// - `residuals` (length `n_residuals`),
    /// - row-major `jacobian` (length `n_residuals * params.len()`,
    ///   entry `jacobian[i * n + j] = ∂r_i / ∂params_j`).
    pub fn minimize<F>(
        params: &mut [Real],
        n_residuals: usize,
        cfg: &LmConfig,
        mut eval: F,
    ) -> LmResult
    where
        F: FnMut(&[Real], &mut [Real], &mut [Real]),
    {
        let n = params.len();
        let m = n_residuals;
        if n == 0 || m == 0 {
            return LmResult {
                cost: 0.0,
                residual_norm: 0.0,
                grad_norm: 0.0,
                iters: 0,
                evals: 0,
                converged: true,
            };
        }

        let mut r = vec![0.0; m];
        let mut j_mat = vec![0.0; m * n];
        eval(params, &mut r, &mut j_mat);
        let mut evals = 1usize;

        let mut r_norm_sq = dot(&r, &r);
        let mut cost = 0.5 * r_norm_sq;
        let mut r_norm = r_norm_sq.sqrt();
        if !cost.is_finite() || j_mat.iter().any(|v| !v.is_finite()) {
            return LmResult {
                cost,
                residual_norm: r_norm,
                grad_norm: Real::NAN,
                iters: 0,
                evals,
                converged: false,
            };
        }

        let mut jtj = vec![0.0; n * n];
        let mut g = vec![0.0; n];
        assemble_normal_eqs(&j_mat, &r, m, n, &mut jtj, &mut g);
        let mut g_inf = inf_norm(&g);
        if r_norm <= cfg.residual_tol || g_inf <= cfg.grad_tol {
            return LmResult {
                cost,
                residual_norm: r_norm,
                grad_norm: g_inf,
                iters: 0,
                evals,
                converged: true,
            };
        }

        let mut lambda = cfg.initial_damping.clamp(cfg.min_damping, cfg.max_damping);
        let mut nu = 2.0_f64;

        let mut lhs = vec![0.0; n * n];
        let mut rhs = vec![0.0; n];
        let mut delta = vec![0.0; n];
        let mut diag_scale = vec![0.0; n];
        let mut trial_x = vec![0.0; n];
        let mut trial_r = vec![0.0; m];
        let mut trial_j = vec![0.0; m * n];

        let mut iters = 0usize;
        let mut converged = false;

        for iter in 0..cfg.max_iters {
            iters = iter + 1;

            for i in 0..n {
                diag_scale[i] = jtj[i * n + i].max(1.0e-6);
            }

            let mut step_accepted = false;
            for _attempt in 0..24 {
                lhs.copy_from_slice(&jtj);
                for i in 0..n {
                    lhs[i * n + i] += lambda * diag_scale[i];
                    rhs[i] = -g[i];
                }
                if !solve_spd_system(&mut lhs, &rhs, &mut delta, n) {
                    lambda = (lambda * nu).min(cfg.max_damping);
                    nu *= 2.0;
                    if lambda >= cfg.max_damping {
                        break;
                    }
                    continue;
                }

                let step_norm = l2_norm(&delta);
                if step_norm <= cfg.step_tol * (1.0 + l2_norm(params)) {
                    converged = true;
                    step_accepted = true;
                    break;
                }

                for i in 0..n {
                    trial_x[i] = params[i] + delta[i];
                }
                eval(&trial_x, &mut trial_r, &mut trial_j);
                evals += 1;

                let trial_r_sq = dot(&trial_r, &trial_r);
                let trial_cost = 0.5 * trial_r_sq;

                // Predicted reduction: ½ Δᵀ (λ D Δ − g)
                let mut pred = 0.0;
                for i in 0..n {
                    pred += delta[i] * (lambda * diag_scale[i] * delta[i] - g[i]);
                }
                pred *= 0.5;

                let rho = if trial_cost.is_finite() && pred > 0.0 {
                    (cost - trial_cost) / pred
                } else {
                    -1.0
                };

                if rho > 0.0 && trial_j.iter().all(|v| v.is_finite()) {
                    params.copy_from_slice(&trial_x);
                    r.copy_from_slice(&trial_r);
                    j_mat.copy_from_slice(&trial_j);
                    r_norm_sq = trial_r_sq;
                    cost = trial_cost;
                    r_norm = r_norm_sq.sqrt();
                    assemble_normal_eqs(&j_mat, &r, m, n, &mut jtj, &mut g);
                    g_inf = inf_norm(&g);

                    // Nielsen's smooth damping decrease.
                    let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(cfg.min_damping);
                    nu = 2.0;
                    step_accepted = true;
                    break;
                } else {
                    lambda = (lambda * nu).min(cfg.max_damping);
                    nu *= 2.0;
                    if lambda >= cfg.max_damping {
                        break;
                    }
                }
            }

            if converged {
                break;
            }
            if r_norm <= cfg.residual_tol || g_inf <= cfg.grad_tol {
                converged = true;
                break;
            }
            if !step_accepted {
                break;
            }
        }

        LmResult {
            cost,
            residual_norm: r_norm,
            grad_norm: g_inf,
            iters,
            evals,
            converged,
        }
    }

    /// Convenience wrapper computing `J` via central finite differences of `residual_fn`.
    pub fn minimize_fd<F>(
        params: &mut [Real],
        n_residuals: usize,
        fd_eps: Real,
        cfg: &LmConfig,
        mut residual_fn: F,
    ) -> LmResult
    where
        F: FnMut(&[Real], &mut [Real]),
    {
        let n = params.len();
        let m = n_residuals;
        let mut p_pert = vec![0.0; n];
        let mut r_plus = vec![0.0; m];
        let mut r_minus = vec![0.0; m];
        Self::minimize(params, m, cfg, |p, r, j_mat| {
            residual_fn(p, r);
            p_pert.copy_from_slice(p);
            for col in 0..n {
                let eps = fd_eps * (1.0 + p[col].abs());
                p_pert[col] = p[col] + eps;
                residual_fn(&p_pert, &mut r_plus);
                p_pert[col] = p[col] - eps;
                residual_fn(&p_pert, &mut r_minus);
                p_pert[col] = p[col];
                let inv = 0.5 / eps;
                for row in 0..m {
                    j_mat[row * n + col] = (r_plus[row] - r_minus[row]) * inv;
                }
            }
        })
    }
}

fn assemble_normal_eqs(
    j_mat: &[Real],
    r: &[Real],
    m: usize,
    n: usize,
    jtj: &mut [Real],
    g: &mut [Real],
) {
    jtj.fill(0.0);
    g.fill(0.0);
    for row in 0..m {
        let jr = &j_mat[row * n..(row + 1) * n];
        let ri = r[row];
        for i in 0..n {
            let ji = jr[i];
            g[i] += ji * ri;
            for k in i..n {
                jtj[i * n + k] += ji * jr[k];
            }
        }
    }
    for i in 0..n {
        for k in 0..i {
            jtj[i * n + k] = jtj[k * n + i];
        }
    }
}

fn solve_spd_system(a: &mut [Real], b: &[Real], x: &mut [Real], n: usize) -> bool {
    if dense_chol(a, n).is_err() {
        return false;
    }
    // Forward substitution: L y = b (store y in x).
    for i in 0..n {
        let mut sum = b[i];
        for j in 0..i {
            sum -= a[i * n + j] * x[j];
        }
        let diag = a[i * n + i];
        if !diag.is_finite() || diag.abs() < 1e-30 {
            return false;
        }
        x[i] = sum / diag;
    }
    // Back substitution: Lᵀ x = y.
    for i in (0..n).rev() {
        let mut sum = x[i];
        for j in (i + 1)..n {
            sum -= a[j * n + i] * x[j];
        }
        let diag = a[i * n + i];
        if !diag.is_finite() || diag.abs() < 1e-30 {
            return false;
        }
        x[i] = sum / diag;
    }
    x.iter().all(|v| v.is_finite())
}

#[inline]
fn dot(a: &[Real], b: &[Real]) -> Real {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn l2_norm(a: &[Real]) -> Real {
    dot(a, a).sqrt()
}

#[inline]
fn inf_norm(a: &[Real]) -> Real {
    a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lm_identifies_nonlinear_damped_oscillator_parameters() {
        // Model: y(t) = a * exp(-b * t) * cos(w * t), true params = [2.5, 0.4, 3.1].
        let true_p = [2.5_f64, 0.4, 3.1];
        let ts: Vec<Real> = (0..25).map(|i| i as Real * 0.15).collect();
        let obs: Vec<Real> = ts
            .iter()
            .map(|&t| true_p[0] * (-true_p[1] * t).exp() * (true_p[2] * t).cos())
            .collect();

        let mut p = vec![1.0, 0.1, 2.5];
        let res = LmSolver::minimize(&mut p, ts.len(), &LmConfig::default(), |theta, r, j| {
            let (a, b, w) = (theta[0], theta[1], theta[2]);
            for (i, &t) in ts.iter().enumerate() {
                let e = (-b * t).exp();
                let c = (w * t).cos();
                let s = (w * t).sin();
                r[i] = a * e * c - obs[i];
                j[i * 3] = e * c;
                j[i * 3 + 1] = -a * t * e * c;
                j[i * 3 + 2] = -a * t * e * s;
            }
        });
        assert!(res.converged, "LM did not converge: {res:?}");
        assert!(res.residual_norm < 1e-8);
        for k in 0..3 {
            assert!((p[k] - true_p[k]).abs() < 1e-7, "param[{k}]={}", p[k]);
        }
    }

    #[test]
    fn lm_fd_solves_2link_planar_inverse_kinematics() {
        let (l1, l2) = (0.7, 0.5);
        let target = [0.6, 0.55];
        let mut q = vec![0.1, 0.2];
        let res = LmSolver::minimize_fd(&mut q, 2, 1e-6, &LmConfig::default(), |theta, r| {
            let x = l1 * theta[0].cos() + l2 * (theta[0] + theta[1]).cos();
            let y = l1 * theta[0].sin() + l2 * (theta[0] + theta[1]).sin();
            r[0] = x - target[0];
            r[1] = y - target[1];
        });
        assert!(res.converged, "IK LM-FD did not converge: {res:?}");
        assert!(res.residual_norm < 1e-8);
    }
}
