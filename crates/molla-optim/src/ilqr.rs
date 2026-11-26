//! Iterative Linear Quadratic Regulator (iLQR / Gauss-Newton DDP).
//!
//! Solves discrete-time nonlinear finite-horizon optimal control problems:
//! ```text
//! min_{u_0..u_{T-1}}  Σ_{t=0}^{T-1} l_t(x_t, u_t) + l_T(x_T)
//! subject to          x_{t+1} = f_t(x_t, u_t)
//! ```
//! with Levenberg-Marquardt state regularization on the backward Riccati pass,
//! Armijo backtracking line search on the nonlinear forward rollout, optional
//! box control clamps, and closed-loop feedback gains `K_t`.
//!
//! Reference: Tassa, Erez & Todorov (2012), *Synthesis and Stabilization of
//! Complex Behaviors through Online Trajectory Optimization*.

use molla_math::Real;
use molla_math::dense_solve::dense_chol;

/// Configuration for [`IlqrSolver::solve`].
#[derive(Copy, Clone, Debug)]
pub struct IlqrConfig {
    /// Maximum outer iLQR iterations.
    pub max_iters: usize,
    /// Stop when relative cost decrease `|ΔJ| / max(1, |J|) ≤ cost_tol`.
    pub cost_tol: Real,
    /// Stop when maximum feedforward norm `max_t ‖k_t‖_∞ ≤ grad_tol`.
    pub grad_tol: Real,
    /// Initial Levenberg-Marquardt regularization `μ`.
    pub initial_reg: Real,
    /// Minimum regularization floor.
    pub min_reg: Real,
    /// Maximum regularization ceiling (abort if exceeded).
    pub max_reg: Real,
    /// Multiplicative factor for adjusting `μ`.
    pub reg_factor: Real,
    /// Backtracking line-search fractions tried in order.
    pub line_search_alphas: [Real; 8],
}

impl Default for IlqrConfig {
    fn default() -> Self {
        Self {
            max_iters: 80,
            cost_tol: 1.0e-7,
            grad_tol: 1.0e-6,
            initial_reg: 1.0e-4,
            min_reg: 1.0e-8,
            max_reg: 1.0e8,
            reg_factor: 5.0,
            line_search_alphas: [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.01, 0.001],
        }
    }
}

/// First-order dynamics Jacobian and second-order stage-cost derivatives at `(x_t, u_t)`.
#[derive(Clone, Debug)]
pub struct IlqrLinearization {
    /// `∂f/∂x`, row-major `nx × nx`.
    pub fx: Vec<Real>,
    /// `∂f/∂u`, row-major `nx × nu`.
    pub fu: Vec<Real>,
    /// `∂l/∂x`, length `nx`.
    pub lx: Vec<Real>,
    /// `∂l/∂u`, length `nu`.
    pub lu: Vec<Real>,
    /// `∂²l/∂x²`, symmetric row-major `nx × nx`.
    pub lxx: Vec<Real>,
    /// `∂²l/(∂u ∂x)`, row-major `nu × nx`.
    pub lux: Vec<Real>,
    /// `∂²l/∂u²`, symmetric row-major `nu × nu`.
    pub luu: Vec<Real>,
}

/// Terminal cost gradient and Hessian at `x_T`.
#[derive(Clone, Debug)]
pub struct IlqrTerminal {
    /// `∂l_T/∂x`, length `nx`.
    pub lx: Vec<Real>,
    /// `∂²l_T/∂x²`, symmetric row-major `nx × nx`.
    pub lxx: Vec<Real>,
}

/// Solution returned by [`IlqrSolver::solve`].
#[derive(Clone, Debug)]
pub struct IlqrResult {
    /// Optimal state trajectory `x_0 .. x_T` (length `horizon + 1`).
    pub xs: Vec<Vec<Real>>,
    /// Optimal control sequence `u_0 .. u_{T-1}` (length `horizon`).
    pub us: Vec<Vec<Real>>,
    /// Time-varying feedback gains `K_t` (row-major `nu × nx`, length `horizon`).
    /// Closed-loop control law: `u = u_t + K_t (x - x_t)`.
    pub gains_k: Vec<Vec<Real>>,
    /// Final total trajectory cost.
    pub cost: Real,
    /// Number of iLQR iterations performed.
    pub iters: usize,
    /// `true` if cost or feedforward tolerance was met.
    pub converged: bool,
}

/// Stateless entry point for finite-horizon iLQR trajectory optimization.
pub struct IlqrSolver;

impl IlqrSolver {
    /// Compute finite-difference dynamics Jacobians `(fx, fu)` around `(x, u)`.
    pub fn linearize_dynamics_fd<F>(
        x: &[Real],
        u: &[Real],
        t: usize,
        eps: Real,
        mut step_fn: F,
    ) -> (Vec<Real>, Vec<Real>)
    where
        F: FnMut(&[Real], &[Real], usize) -> Vec<Real>,
    {
        let nx = x.len();
        let nu = u.len();
        let mut fx = vec![0.0; nx * nx];
        let mut fu = vec![0.0; nx * nu];
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        for j in 0..nx {
            let h = eps * (1.0 + x[j].abs());
            xp[j] = x[j] + h;
            xm[j] = x[j] - h;
            let fp = step_fn(&xp, u, t);
            let fm = step_fn(&xm, u, t);
            xp[j] = x[j];
            xm[j] = x[j];
            let inv = 0.5 / h;
            for i in 0..nx {
                fx[i * nx + j] = (fp[i] - fm[i]) * inv;
            }
        }
        let mut up = u.to_vec();
        let mut um = u.to_vec();
        for j in 0..nu {
            let h = eps * (1.0 + u[j].abs());
            up[j] = u[j] + h;
            um[j] = u[j] - h;
            let fp = step_fn(x, &up, t);
            let fm = step_fn(x, &um, t);
            up[j] = u[j];
            um[j] = u[j];
            let inv = 0.5 / h;
            for i in 0..nx {
                fu[i * nu + j] = (fp[i] - fm[i]) * inv;
            }
        }
        (fx, fu)
    }

    /// Solve a finite-horizon nonlinear optimal control problem from `x0` and initial controls `u_init`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve<FS, FC, FT, FL, FTL>(
        x0: &[Real],
        u_init: &[Vec<Real>],
        u_bounds: Option<(&[Real], &[Real])>,
        cfg: &IlqrConfig,
        mut step_fn: FS,
        mut stage_cost_fn: FC,
        mut terminal_cost_fn: FT,
        mut linearize_fn: FL,
        mut terminal_deriv_fn: FTL,
    ) -> IlqrResult
    where
        FS: FnMut(&[Real], &[Real], usize) -> Vec<Real>,
        FC: FnMut(&[Real], &[Real], usize) -> Real,
        FT: FnMut(&[Real]) -> Real,
        FL: FnMut(&[Real], &[Real], usize) -> IlqrLinearization,
        FTL: FnMut(&[Real]) -> IlqrTerminal,
    {
        let horizon = u_init.len();
        let nx = x0.len();
        let nu = u_init.first().map_or(0, Vec::len);
        if horizon == 0 || nx == 0 || nu == 0 {
            let cost = terminal_cost_fn(x0);
            return IlqrResult {
                xs: vec![x0.to_vec()],
                us: Vec::new(),
                gains_k: Vec::new(),
                cost,
                iters: 0,
                converged: true,
            };
        }

        let clamp_u = |u: &mut [Real]| {
            if let Some((lo, hi)) = u_bounds {
                for i in 0..nu {
                    u[i] = u[i].clamp(lo[i], hi[i]);
                }
            }
        };

        // Initial rollout.
        let mut us: Vec<Vec<Real>> = u_init
            .iter()
            .map(|u| {
                let mut uc = u.clone();
                clamp_u(&mut uc);
                uc
            })
            .collect();
        let mut xs = vec![Vec::new(); horizon + 1];
        xs[0] = x0.to_vec();
        let mut cost = 0.0;
        for t in 0..horizon {
            cost += stage_cost_fn(&xs[t], &us[t], t);
            xs[t + 1] = step_fn(&xs[t], &us[t], t);
        }
        cost += terminal_cost_fn(&xs[horizon]);

        let mut ks = vec![vec![0.0; nu]; horizon];
        let mut gains_k = vec![vec![0.0; nu * nx]; horizon];
        let mut reg = cfg.initial_reg.clamp(cfg.min_reg, cfg.max_reg);
        let mut iters = 0usize;
        let mut converged = false;

        for iter in 0..cfg.max_iters {
            iters = iter + 1;

            let lin: Vec<IlqrLinearization> = (0..horizon)
                .map(|t| linearize_fn(&xs[t], &us[t], t))
                .collect();
            let term = terminal_deriv_fn(&xs[horizon]);

            // Backward Riccati pass with automatic regularization increase on non-PD Q_uu.
            let mut backward_ok = false;
            let mut dv1 = 0.0_f64;
            let mut dv2 = 0.0_f64;
            let mut max_k_inf = 0.0_f64;

            while reg <= cfg.max_reg {
                let mut vx = term.lx.clone();
                let mut vxx = term.lxx.clone();
                dv1 = 0.0;
                dv2 = 0.0;
                max_k_inf = 0.0;
                let mut pd = true;

                for t in (0..horizon).rev() {
                    let lt = &lin[t];
                    // Regularized Vxx_reg = Vxx + reg * I.
                    let mut vxx_reg = vxx.clone();
                    for i in 0..nx {
                        vxx_reg[i * nx + i] += reg;
                    }

                    // Q_x = l_x + fxᵀ V_x
                    let mut qx = lt.lx.clone();
                    for i in 0..nx {
                        let mut s = 0.0;
                        for r in 0..nx {
                            s += lt.fx[r * nx + i] * vx[r];
                        }
                        qx[i] += s;
                    }
                    // Q_u = l_u + fuᵀ V_x
                    let mut qu = lt.lu.clone();
                    for i in 0..nu {
                        let mut s = 0.0;
                        for r in 0..nx {
                            s += lt.fu[r * nu + i] * vx[r];
                        }
                        qu[i] += s;
                    }

                    // Temp matrices: Vxx_reg * fx (nx×nx), Vxx_reg * fu (nx×nu).
                    let vxx_fx = matmul(&vxx_reg, nx, nx, &lt.fx, nx);
                    let vxx_fu = matmul(&vxx_reg, nx, nx, &lt.fu, nu);

                    // Q_xx = l_xx + fxᵀ Vxx_reg fx
                    let mut qxx = lt.lxx.clone();
                    add_at_b(&lt.fx, nx, nx, &vxx_fx, nx, &mut qxx);

                    // Q_ux = l_ux + fuᵀ Vxx_reg fx
                    let mut qux = lt.lux.clone();
                    add_at_b(&lt.fu, nx, nu, &vxx_fx, nx, &mut qux);

                    // Q_uu_unreg = l_uu + fuᵀ Vxx fu; regularized Q_uu = Q_uu_reg + reg * I_u.
                    let vxx_fx_unreg = matmul(&vxx, nx, nx, &lt.fx, nx);
                    let vxx_fu_unreg = matmul(&vxx, nx, nx, &lt.fu, nu);
                    let mut qxx_unreg = lt.lxx.clone();
                    add_at_b(&lt.fx, nx, nx, &vxx_fx_unreg, nx, &mut qxx_unreg);
                    let mut qux_unreg = lt.lux.clone();
                    add_at_b(&lt.fu, nx, nu, &vxx_fx_unreg, nx, &mut qux_unreg);
                    let mut quu_unreg = lt.luu.clone();
                    add_at_b(&lt.fu, nx, nu, &vxx_fu_unreg, nu, &mut quu_unreg);

                    // Q_uu_reg = l_uu + fuᵀ (Vxx + reg*I) fu + reg * I_u.
                    let mut quu = lt.luu.clone();
                    add_at_b(&lt.fu, nx, nu, &vxx_fu, nu, &mut quu);
                    for i in 0..nu {
                        quu[i * nu + i] += reg;
                    }
                    // Symmetrize Q_uu.
                    for i in 0..nu {
                        for j in (i + 1)..nu {
                            let avg = 0.5 * (quu[i * nu + j] + quu[j * nu + i]);
                            quu[i * nu + j] = avg;
                            quu[j * nu + i] = avg;
                        }
                    }

                    // Factorize Q_uu via Cholesky.
                    let mut chol = quu.clone();
                    if dense_chol(&mut chol, nu).is_err() {
                        pd = false;
                        break;
                    }

                    // Solve Q_uu * k_t = -Q_u.
                    let neg_qu: Vec<Real> = qu.iter().map(|&v| -v).collect();
                    let k_t = match chol_solve(&chol, &neg_qu, nu) {
                        Some(v) => v,
                        None => {
                            pd = false;
                            break;
                        }
                    };
                    for &kv in &k_t {
                        max_k_inf = max_k_inf.max(kv.abs());
                    }

                    // Solve Q_uu * K_t = -Q_ux (column by column over nx).
                    let mut big_k = vec![0.0; nu * nx];
                    let mut col_rhs = vec![0.0; nu];
                    for col in 0..nx {
                        for r in 0..nu {
                            col_rhs[r] = -qux[r * nx + col];
                        }
                        let col_sol = match chol_solve(&chol, &col_rhs, nu) {
                            Some(v) => v,
                            None => {
                                pd = false;
                                break;
                            }
                        };
                        for r in 0..nu {
                            big_k[r * nx + col] = col_sol[r];
                        }
                    }
                    if !pd {
                        break;
                    }

                    // Expected cost reduction terms (using unregularized Q_uu):
                    //   dv1 += kᵀ Q_u
                    //   dv2 += ½ kᵀ Q_uu_unreg k
                    let mut quu_k = vec![0.0; nu];
                    for i in 0..nu {
                        let mut s = 0.0;
                        for j in 0..nu {
                            s += quu_unreg[i * nu + j] * k_t[j];
                        }
                        quu_k[i] = s;
                    }
                    for i in 0..nu {
                        dv1 += k_t[i] * qu[i];
                        dv2 += 0.5 * k_t[i] * quu_k[i];
                    }

                    // Value function update (Tassa et al. eq. 11, using unregularized Q blocks):
                    //   V_x  = Q_x  + Kᵀ Q_uu k + Kᵀ Q_u + Q_uxᵀ k
                    //   V_xx = Q_xx + Kᵀ Q_uu K + Kᵀ Q_ux + Q_uxᵀ K
                    let mut next_vx = qx;
                    for i in 0..nx {
                        let mut s = 0.0;
                        for r in 0..nu {
                            let kir = big_k[r * nx + i];
                            s += kir * (quu_k[r] + qu[r]) + qux_unreg[r * nx + i] * k_t[r];
                        }
                        next_vx[i] += s;
                    }

                    let quu_bigk = matmul(&quu_unreg, nu, nu, &big_k, nx);
                    let mut next_vxx = qxx_unreg;
                    add_at_b(&big_k, nu, nx, &quu_bigk, nx, &mut next_vxx);
                    add_at_b(&big_k, nu, nx, &qux_unreg, nx, &mut next_vxx);
                    add_at_b(&qux_unreg, nu, nx, &big_k, nx, &mut next_vxx);
                    let _ = qxx;
                    // Symmetrize V_xx.
                    for i in 0..nx {
                        for j in (i + 1)..nx {
                            let avg = 0.5 * (next_vxx[i * nx + j] + next_vxx[j * nx + i]);
                            next_vxx[i * nx + j] = avg;
                            next_vxx[j * nx + i] = avg;
                        }
                    }

                    vx = next_vx;
                    vxx = next_vxx;
                    ks[t] = k_t;
                    gains_k[t] = big_k;
                }

                if pd {
                    backward_ok = true;
                    break;
                }
                reg *= cfg.reg_factor;
            }

            if !backward_ok {
                break;
            }
            if max_k_inf <= cfg.grad_tol {
                converged = true;
                break;
            }

            // Forward line search.
            let mut accepted = false;
            let mut best_xs = Vec::new();
            let mut best_us = Vec::new();
            let mut best_cost = cost;

            for &alpha in &cfg.line_search_alphas {
                let mut cand_xs = vec![Vec::new(); horizon + 1];
                let mut cand_us = vec![vec![0.0; nu]; horizon];
                cand_xs[0] = x0.to_vec();
                let mut cand_cost = 0.0;
                let mut finite = true;

                for t in 0..horizon {
                    let dx: Vec<Real> = (0..nx).map(|i| cand_xs[t][i] - xs[t][i]).collect();
                    for i in 0..nu {
                        let mut u_i = us[t][i] + alpha * ks[t][i];
                        for j in 0..nx {
                            u_i += gains_k[t][i * nx + j] * dx[j];
                        }
                        cand_us[t][i] = u_i;
                    }
                    clamp_u(&mut cand_us[t]);
                    let c_stage = stage_cost_fn(&cand_xs[t], &cand_us[t], t);
                    let x_next = step_fn(&cand_xs[t], &cand_us[t], t);
                    if !c_stage.is_finite() || x_next.iter().any(|v| !v.is_finite()) {
                        finite = false;
                        break;
                    }
                    cand_cost += c_stage;
                    cand_xs[t + 1] = x_next;
                }
                if !finite {
                    continue;
                }
                let c_term = terminal_cost_fn(&cand_xs[horizon]);
                if !c_term.is_finite() {
                    continue;
                }
                cand_cost += c_term;

                let expected = -(alpha * dv1 + alpha * alpha * dv2);
                let actual = cost - cand_cost;
                if actual > 0.0 && (expected <= 0.0 || actual / expected > 1e-4) {
                    accepted = true;
                    best_xs = cand_xs;
                    best_us = cand_us;
                    best_cost = cand_cost;
                    break;
                }
            }

            if accepted {
                let rel_drop = (cost - best_cost) / cost.abs().max(1.0);
                xs = best_xs;
                us = best_us;
                cost = best_cost;
                reg = (reg / cfg.reg_factor).max(cfg.min_reg);
                if rel_drop <= cfg.cost_tol {
                    converged = true;
                    break;
                }
            } else {
                reg *= cfg.reg_factor;
                if reg > cfg.max_reg {
                    break;
                }
            }
        }

        IlqrResult {
            xs,
            us,
            gains_k,
            cost,
            iters,
            converged,
        }
    }
}

fn matmul(a: &[Real], m: usize, k: usize, b: &[Real], n: usize) -> Vec<Real> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for r in 0..k {
            let air = a[i * k + r];
            for j in 0..n {
                out[i * n + j] += air * b[r * n + j];
            }
        }
    }
    out
}

/// Computes `out += Aᵀ * B`, where `A` is `rows × cols_a` and `B` is `rows × cols_b`.
fn add_at_b(
    a: &[Real],
    rows: usize,
    cols_a: usize,
    b: &[Real],
    cols_b: usize,
    out: &mut [Real],
) {
    for r in 0..rows {
        let ar = &a[r * cols_a..(r + 1) * cols_a];
        let br = &b[r * cols_b..(r + 1) * cols_b];
        for i in 0..cols_a {
            let ari = ar[i];
            for j in 0..cols_b {
                out[i * cols_b + j] += ari * br[j];
            }
        }
    }
}

fn chol_solve(l: &[Real], b: &[Real], n: usize) -> Option<Vec<Real>> {
    let mut x = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * n + j] * x[j];
        }
        let d = l[i * n + i];
        if !d.is_finite() || d.abs() < 1e-30 {
            return None;
        }
        x[i] = s / d;
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for j in (i + 1)..n {
            s -= l[j * n + i] * x[j];
        }
        let d = l[i * n + i];
        if !d.is_finite() || d.abs() < 1e-30 {
            return None;
        }
        x[i] = s / d;
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ilqr_solves_linear_quadratic_double_integrator_in_few_iters() {
        let dt = 0.05;
        let horizon = 40;
        let x0 = [1.0, 0.0];
        let u_init = vec![vec![0.0]; horizon];
        let q_w = [2.0, 0.5];
        let r_w = 0.01;
        let qf_w = [100.0, 20.0];

        let step = |x: &[Real], u: &[Real], _t: usize| vec![x[0] + dt * x[1], x[1] + dt * u[0]];
        let stage_cost = |x: &[Real], u: &[Real], _t: usize| {
            0.5 * (q_w[0] * x[0] * x[0] + q_w[1] * x[1] * x[1] + r_w * u[0] * u[0])
        };
        let term_cost = |x: &[Real]| 0.5 * (qf_w[0] * x[0] * x[0] + qf_w[1] * x[1] * x[1]);

        let res = IlqrSolver::solve(
            &x0,
            &u_init,
            None,
            &IlqrConfig::default(),
            step,
            stage_cost,
            term_cost,
            |x, u, _t| IlqrLinearization {
                fx: vec![1.0, dt, 0.0, 1.0],
                fu: vec![0.0, dt],
                lx: vec![q_w[0] * x[0], q_w[1] * x[1]],
                lu: vec![r_w * u[0]],
                lxx: vec![q_w[0], 0.0, 0.0, q_w[1]],
                lux: vec![0.0, 0.0],
                luu: vec![r_w],
            },
            |x| IlqrTerminal {
                lx: vec![qf_w[0] * x[0], qf_w[1] * x[1]],
                lxx: vec![qf_w[0], 0.0, 0.0, qf_w[1]],
            },
        );
        assert!(res.converged, "LQR did not converge: iters={}", res.iters);
        assert!(res.iters <= 5, "LQR took {} iters", res.iters);
        let xf = &res.xs[horizon];
        assert!(xf[0].abs() < 0.05 && xf[1].abs() < 0.05, "xf={xf:?}");
    }

    #[test]
    fn ilqr_swings_up_nonlinear_pendulum_with_torque_limits() {
        let dt = 0.05;
        let g = 9.81;
        let l = 1.0;
        let horizon = 80;
        let x0 = [0.0, 0.0]; // hanging straight down; target is theta = pi (upright)
        let target = std::f64::consts::PI;
        let u_init = vec![vec![0.5]; horizon];

        let step = |x: &[Real], u: &[Real], _t: usize| {
            let th = x[0];
            let w = x[1];
            let alpha = -(g / l) * th.sin() - 0.1 * w + u[0];
            let w_next = w + dt * alpha;
            let th_next = th + dt * w_next;
            vec![th_next, w_next]
        };
        // Smooth running control cost + strong terminal upright objective so
        // an underactuated pendulum (|u| <= 6 < mgL = 9.81) is free to pump.
        let stage_cost = |_x: &[Real], u: &[Real], _t: usize| 0.5 * 0.01 * u[0] * u[0];
        let term_cost = |x: &[Real]| {
            let e = x[0] - target;
            0.5 * (100.0 * e * e + 10.0 * x[1] * x[1])
        };

        let res = IlqrSolver::solve(
            &x0,
            &u_init,
            Some((&[-6.0], &[6.0])),
            &IlqrConfig {
                max_iters: 150,
                ..Default::default()
            },
            step,
            stage_cost,
            term_cost,
            |x, u, t| {
                let (fx, fu) = IlqrSolver::linearize_dynamics_fd(x, u, t, 1e-6, step);
                IlqrLinearization {
                    fx,
                    fu,
                    lx: vec![0.0, 0.0],
                    lu: vec![0.01 * u[0]],
                    lxx: vec![0.0, 0.0, 0.0, 0.0],
                    lux: vec![0.0, 0.0],
                    luu: vec![0.01],
                }
            },
            |x| {
                let e = x[0] - target;
                IlqrTerminal {
                    lx: vec![100.0 * e, 10.0 * x[1]],
                    lxx: vec![100.0, 0.0, 0.0, 10.0],
                }
            },
        );
        let xf = &res.xs[horizon];
        assert!(
            (xf[0] - target).abs() < 0.05 && xf[1].abs() < 0.15,
            "pendulum swing-up missed: xf={xf:?}, cost={}",
            res.cost
        );
        assert!(res.us.iter().all(|u| u[0] >= -6.0 - 1e-12 && u[0] <= 6.0 + 1e-12));
    }
}
