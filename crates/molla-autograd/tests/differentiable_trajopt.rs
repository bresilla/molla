//! End-to-end differentiable physics + trajectory optimization tests combining
//! `molla-autograd` (`FeatherstoneRevoluteChain`, `SmoothGroundContact`,
//! `reverse_trajectory`, `step_linearization`) with `molla-optim` (`LbfgsSolver`,
//! `IlqrSolver`, `LmSolver`).

use molla_autograd::featherstone_adjoint::JacobianStrategy;
use molla_autograd::{FeatherstoneRevoluteChain, JacobianScratch, SmoothGroundContact};
use molla_math::{Mat3, Real, Vec3};
use molla_optim::{
    IlqrConfig, IlqrLinearization, IlqrSolver, IlqrTerminal, LbfgsConfig, LbfgsSolver, LmConfig,
    LmSolver,
};

/// L-BFGS trajectory optimization using exact analytical reverse-mode gradients
/// through Featherstone ABA + smooth ground-plane contact & friction.
#[test]
fn lbfgs_reaches_target_with_smooth_ground_contact() {
    let horizon = 30;
    let mut chain = FeatherstoneRevoluteChain::two_link_arm(0.5, 0.4, 1.0, 0.02, horizon)
        .with_ground_contact(SmoothGroundContact::plane(-0.55, 250.0, 15.0, 0.4));
    chain.damping = 0.25;

    // Start with EE touching/lightly penetrating the ground plane y = -0.55.
    let q0 = vec![2.2, 0.35];
    let qd0 = vec![0.0, 0.0];
    let target = Vec3::new(0.45, 0.35, 0.0);
    let r_effort = 1.0e-4;
    let w_term_pos = 40.0;
    let w_term_vel = 0.1;

    let n = chain.links.len();
    let mut params = vec![0.0; horizon * n];
    let mut scratch = JacobianScratch::new(n);

    let initial_ee = chain.end_effector(&chain.rollout(&q0, &qd0, &vec![vec![0.0; n]; horizon]).q[horizon]);
    let initial_dist = (initial_ee - target).length();
    assert!(initial_dist > 0.3, "expected non-trivial initial error: {initial_dist}");

    let cfg = LbfgsConfig {
        history: 15,
        max_iters: 120,
        grad_tol: 1e-4,
        ..LbfgsConfig::default()
    };

    let res = LbfgsSolver::minimize(&mut params, &cfg, |p, grad| {
        let tau: Vec<Vec<Real>> = (0..horizon)
            .map(|t| p[t * n..(t + 1) * n].to_vec())
            .collect();
        let trace = chain.rollout(&q0, &qd0, &tau);

        let mut loss = 0.0;
        let mut running_tau = vec![vec![0.0; n]; horizon];
        for t in 0..horizon {
            for k in 0..n {
                loss += 0.5 * r_effort * tau[t][k] * tau[t][k];
                running_tau[t][k] = r_effort * tau[t][k];
            }
        }

        let q_f = &trace.q[horizon];
        let qd_f = &trace.qd[horizon];
        let ee_f = chain.end_effector(q_f);
        let err = ee_f - target;
        loss += 0.5 * w_term_pos * err.length_squared();
        let mut term_qd = vec![0.0; n];
        for k in 0..n {
            loss += 0.5 * w_term_vel * qd_f[k] * qd_f[k];
            term_qd[k] = w_term_vel * qd_f[k];
        }

        let j_ee = chain.fk_jacobian(q_f);
        let grad_ee = err * w_term_pos;
        let term_q: Vec<Real> = (0..n).map(|k| grad_ee.dot(j_ee[k])).collect();

        let grads = chain
            .reverse_trajectory(
                &trace,
                None,
                None,
                Some(&running_tau),
                &term_q,
                &term_qd,
                &mut scratch,
                JacobianStrategy::AnalyticFull,
            )
            .expect("analytic trajectory reverse");
        for t in 0..horizon {
            for k in 0..n {
                grad[t * n + k] = grads.grad_tau[t][k];
            }
        }
        loss
    });

    let opt_tau: Vec<Vec<Real>> = (0..horizon)
        .map(|t| params[t * n..(t + 1) * n].to_vec())
        .collect();
    let final_trace = chain.rollout(&q0, &qd0, &opt_tau);
    let final_ee = chain.end_effector(&final_trace.q[horizon]);
    let final_dist = (final_ee - target).length();
    assert!(
        final_dist < 0.02,
        "L-BFGS contact trajopt failed to reach target: initial={initial_dist:.4}, final={final_dist:.4}, value={:.4}, iters={}",
        res.value,
        res.iters
    );
}

/// iLQR pendulum swing-up directly driven by `FeatherstoneRevoluteChain::step_linearization`
/// (exact analytical `(fx, fu)`), plus closed-loop disturbance stabilization via `gains_k`.
#[test]
fn ilqr_swings_up_featherstone_pendulum_using_analytic_linearization() {
    let horizon = 70;
    let dt = 0.02;
    let mut chain = FeatherstoneRevoluteChain::pendulum(0.6, 1.0, dt, 1);
    chain.damping = 0.08;

    // Hanging straight down: q = PI (since ee_local = +Y * l and gravity = -Y).
    let x0 = [std::f64::consts::PI, 0.0];
    let u_init = vec![vec![0.0]; horizon];
    let u_lo = [-6.0];
    let u_hi = [6.0];

    let q_stage = [0.5, 0.05];
    let r_stage = 0.02;
    let q_term = [80.0, 12.0];

    let mut scratch = JacobianScratch::new(1);
    let cfg = IlqrConfig {
        max_iters: 100,
        cost_tol: 1e-7,
        grad_tol: 1e-5,
        ..IlqrConfig::default()
    };

    let res = IlqrSolver::solve(
        &x0,
        &u_init,
        Some((&u_lo, &u_hi)),
        &cfg,
        |x, u, _| {
            let (qn, qdn, _) = chain.forward_step(&[x[0]], &[x[1]], u);
            vec![qn[0], qdn[0]]
        },
        |x, u, _| {
            0.5 * (q_stage[0] * x[0] * x[0] + q_stage[1] * x[1] * x[1] + r_stage * u[0] * u[0])
        },
        |x| 0.5 * (q_term[0] * x[0] * x[0] + q_term[1] * x[1] * x[1]),
        |x, u, _| {
            let (fx, fu) = chain
                .step_linearization(&[x[0]], &[x[1]], u, &mut scratch)
                .expect("analytic step linearization");
            IlqrLinearization {
                fx,
                fu,
                lx: vec![q_stage[0] * x[0], q_stage[1] * x[1]],
                lu: vec![r_stage * u[0]],
                lxx: vec![q_stage[0], 0.0, 0.0, q_stage[1]],
                lux: vec![0.0, 0.0],
                luu: vec![r_stage],
            }
        },
        |x| IlqrTerminal {
            lx: vec![q_term[0] * x[0], q_term[1] * x[1]],
            lxx: vec![q_term[0], 0.0, 0.0, q_term[1]],
        },
    );

    let xf = &res.xs[horizon];
    assert!(
        xf[0].abs() < 0.08 && xf[1].abs() < 0.25,
        "iLQR pendulum swing-up missed upright target: xf={xf:?}, cost={:.4}, iters={}",
        res.cost,
        res.iters
    );

    // Verify closed-loop feedback gains `K_t` stabilize a perturbed initial state
    // much better than open-loop replay.
    let mut x_open = vec![x0[0] - 0.04, 0.05];
    let mut x_closed = x_open.clone();
    for t in 0..horizon {
        let (qo, qdo, _) = chain.forward_step(&[x_open[0]], &[x_open[1]], &res.us[t]);
        x_open = vec![qo[0], qdo[0]];

        let dx0 = x_closed[0] - res.xs[t][0];
        let dx1 = x_closed[1] - res.xs[t][1];
        let u_fb = (res.us[t][0] + res.gains_k[t][0] * dx0 + res.gains_k[t][1] * dx1)
            .clamp(u_lo[0], u_hi[0]);
        let (qc, qdc, _) = chain.forward_step(&[x_closed[0]], &[x_closed[1]], &[u_fb]);
        x_closed = vec![qc[0], qdc[0]];
    }
    let err_open = x_open[0].hypot(x_open[1]);
    let err_closed = x_closed[0].hypot(x_closed[1]);
    assert!(
        err_closed < err_open * 0.1 && err_closed < 0.6,
        "closed-loop iLQR gains did not reject perturbation: open={err_open:.4}, closed={err_closed:.4}"
    );
}

/// iLQR driving a 2-link Featherstone arm using exact analytical `step_linearization`.
#[test]
fn ilqr_drives_two_link_arm_with_analytic_linearization() {
    let horizon = 35;
    let mut chain = FeatherstoneRevoluteChain::two_link_arm(0.5, 0.4, 1.0, 0.02, 1);
    chain.damping = 0.15;

    let x0 = [1.4, -0.9, 0.0, 0.0];
    let x_goal = [0.25, 0.45, 0.0, 0.0];
    let u_init = vec![vec![0.0, 0.0]; horizon];

    let q_stage = [1.0, 1.0, 0.05, 0.05];
    let r_stage = [1.0e-3, 1.0e-3];
    let q_term = [200.0, 200.0, 20.0, 20.0];

    let mut scratch = JacobianScratch::new(2);
    let res = IlqrSolver::solve(
        &x0,
        &u_init,
        None,
        &IlqrConfig::default(),
        |x, u, _| {
            let (qn, qdn, _) = chain.forward_step(&x[0..2], &x[2..4], u);
            vec![qn[0], qn[1], qdn[0], qdn[1]]
        },
        |x, u, _| {
            let mut c = 0.0;
            for i in 0..4 {
                let d = x[i] - x_goal[i];
                c += 0.5 * q_stage[i] * d * d;
            }
            for i in 0..2 {
                c += 0.5 * r_stage[i] * u[i] * u[i];
            }
            c
        },
        |x| {
            let mut c = 0.0;
            for i in 0..4 {
                let d = x[i] - x_goal[i];
                c += 0.5 * q_term[i] * d * d;
            }
            c
        },
        |x, u, _| {
            let (fx, fu) = chain
                .step_linearization(&x[0..2], &x[2..4], u, &mut scratch)
                .expect("2-link analytic step linearization");
            let mut lxx = vec![0.0; 16];
            for i in 0..4 {
                lxx[i * 4 + i] = q_stage[i];
            }
            IlqrLinearization {
                fx,
                fu,
                lx: (0..4).map(|i| q_stage[i] * (x[i] - x_goal[i])).collect(),
                lu: vec![r_stage[0] * u[0], r_stage[1] * u[1]],
                lxx,
                lux: vec![0.0; 8],
                luu: vec![r_stage[0], 0.0, 0.0, r_stage[1]],
            }
        },
        |x| {
            let mut lxx = vec![0.0; 16];
            for i in 0..4 {
                lxx[i * 4 + i] = q_term[i];
            }
            IlqrTerminal {
                lx: (0..4).map(|i| q_term[i] * (x[i] - x_goal[i])).collect(),
                lxx,
            }
        },
    );

    let xf = &res.xs[horizon];
    let pos_err = (xf[0] - x_goal[0]).hypot(xf[1] - x_goal[1]);
    let vel_err = xf[2].hypot(xf[3]);
    assert!(
        pos_err < 0.03 && vel_err < 0.1,
        "iLQR 2-link arm missed goal: xf={xf:?}, pos_err={pos_err:.4}, vel_err={vel_err:.4}"
    );
}

/// Levenberg-Marquardt system identification recovering unknown link masses and
/// joint damping from an observed 2-link Featherstone trajectory.
#[test]
fn lm_identifies_chain_mass_and_damping_from_trajectory() {
    let horizon = 20;
    let dt = 0.015;
    let l1 = 0.5;
    let l2 = 0.4;

    let build_chain = |m1: Real, m2: Real, damping: Real| {
        let mut chain = FeatherstoneRevoluteChain::two_link_arm(l1, l2, m1, dt, horizon);
        chain.links[1].mass = m2;
        chain.links[1].inertia_local = Mat3::from_diagonal(Vec3::splat(m2 * l2 * l2 / 12.0));
        chain.damping = damping;
        chain
    };

    let true_params = [1.65, 0.85, 0.35];
    let q0 = vec![0.7, -0.5];
    let qd0 = vec![0.2, -0.4];
    let tau: Vec<Vec<Real>> = (0..horizon)
        .map(|t| {
            let s = t as Real * 0.35;
            vec![5.0 * s.sin() + 1.2, -3.5 * s.cos() + 0.6]
        })
        .collect();

    let true_chain = build_chain(true_params[0], true_params[1], true_params[2]);
    let obs = true_chain.rollout(&q0, &qd0, &tau);

    // Start from a significantly wrong initial guess.
    let mut est = [1.0, 1.4, 0.05];
    let n_res = horizon * 4;
    let cfg = LmConfig {
        max_iters: 150,
        residual_tol: 1e-10,
        grad_tol: 1e-10,
        ..LmConfig::default()
    };
    let res = LmSolver::minimize_fd(&mut est, n_res, 1e-6, &cfg, |p, r| {
        let m1 = p[0].max(0.05);
        let m2 = p[1].max(0.05);
        let d = p[2].max(0.0);
        let c = build_chain(m1, m2, d);
        let tr = c.rollout(&q0, &qd0, &tau);
        for t in 0..horizon {
            r[t * 4] = tr.q[t + 1][0] - obs.q[t + 1][0];
            r[t * 4 + 1] = tr.q[t + 1][1] - obs.q[t + 1][1];
            r[t * 4 + 2] = tr.qd[t + 1][0] - obs.qd[t + 1][0];
            r[t * 4 + 3] = tr.qd[t + 1][1] - obs.qd[t + 1][1];
        }
    });

    assert!(res.converged, "LM sysid did not converge: {res:?}");
    for i in 0..3 {
        assert!(
            (est[i] - true_params[i]).abs() < 1e-4,
            "param[{i}] mismatch: est={} true={}",
            est[i],
            true_params[i]
        );
    }
}
