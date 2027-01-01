//! Primal solvers (Newton, CG) on MuJoCo's convex constraint cost, the cone
//! algebra shared with the dual solver, and the solve entry point.

use molla_core::{Error, Result};
use molla_math::Real;

use super::hessian::BlockHessian;
use super::rows::{Block, ConstraintKind, ConstraintRows, MINVAL};
use super::tree::TreeMass;
use super::{ConstraintSolverKind, ConvexSolverConfig};

/// Diagnostics of one constraint solve; a solve never fails on its residual.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConvexSolveStats {
    pub solver: ConstraintSolverKind,
    pub iterations: usize,
    /// Total cost (primal solvers) or dual cost (PGS) at the returned iterate.
    pub cost: Real,
    /// Last scaled cost decrease.
    pub improvement: Real,
    /// Half the last measured Newton decrement `g' H^-1 g`, or its upper
    /// bound `g' M^-1 g` when that already settles the solve (always for CG).
    pub decrement: Real,
    /// Scaled gradient norm (primal) at the returned iterate.
    pub gradient: Real,
    pub converged: bool,
    /// The solve stopped because the decrement was within the rounding error of the gradient.
    pub rounded: bool,
    pub warm_start_used: bool,
    pub line_search_evaluations: usize,
    pub noslip_iterations: usize,
    pub nefc: usize,
}

/// Constrained accelerations and row forces.
#[derive(Clone, Debug, Default)]
pub struct ConstraintSolution {
    pub qacc: Vec<Real>,
    pub force: Vec<Real>,
    pub qfrc_constraint: Vec<Real>,
    pub stats: ConvexSolveStats,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum RowState {
    #[default]
    Satisfied,
    Quadratic,
    LinearNeg,
    LinearPos,
    Cone,
}

pub(crate) fn jac_mul(rows: &ConstraintRows, x: &[Real], out: &mut [Real]) {
    for (i, o) in out.iter_mut().enumerate().take(rows.nefc()) {
        let (idx, val) = rows.jacobian_row(i);
        *o = idx.iter().zip(val).map(|(&c, &v)| v * x[c as usize]).sum();
    }
}

pub(crate) fn jac_tmul_add(rows: &ConstraintRows, f: &[Real], out: &mut [Real]) {
    for (i, &fi) in f.iter().enumerate().take(rows.nefc()) {
        if fi != 0.0 {
            let (idx, val) = rows.jacobian_row(i);
            for (&c, &v) in idx.iter().zip(val) {
                out[c as usize] += v * fi;
            }
        }
    }
}

/// Elliptic-cone zone, cost, force and optional Hessian (row-major `dim x dim`)
/// for constraint residuals `jar` with row weights `d`.
pub(crate) fn elliptic(
    blk: &Block,
    jar: &[Real],
    d: &[Real],
    force: &mut [Real],
    hess: Option<&mut [Real]>,
) -> (RowState, Real) {
    let dim = blk.dim;
    let mu = blk.mu_reg;
    let mut u = [0.0; 6];
    u[0] = jar[0] * mu;
    let mut t2 = 0.0;
    for j in 1..dim {
        u[j] = jar[j] * blk.mu[j - 1];
        t2 += u[j] * u[j];
    }
    let n = u[0];
    let t = t2.sqrt();
    if n >= mu * t || (t <= 0.0 && n >= 0.0) {
        force[..dim].fill(0.0);
        if let Some(h) = hess {
            h[..dim * dim].fill(0.0);
        }
        return (RowState::Satisfied, 0.0);
    }
    if mu * n + t <= 0.0 || (t <= 0.0 && n < 0.0) {
        let mut cost = 0.0;
        for j in 0..dim {
            force[j] = -d[j] * jar[j];
            cost += 0.5 * d[j] * jar[j] * jar[j];
        }
        if let Some(h) = hess {
            h[..dim * dim].fill(0.0);
            for j in 0..dim {
                h[j * dim + j] = d[j];
            }
        }
        return (RowState::Quadratic, cost);
    }
    let dm = d[0] / (mu * mu * (1.0 + mu * mu)).max(MINVAL);
    let nmt = n - mu * t;
    let f0 = -dm * nmt * mu;
    force[0] = f0;
    for j in 1..dim {
        force[j] = -f0 / t * u[j] * blk.mu[j - 1];
    }
    if let Some(h) = hess {
        let mut g = [0.0; 6];
        g[0] = mu;
        for j in 1..dim {
            g[j] = -mu * blk.mu[j - 1] * u[j] / t;
        }
        for r in 0..dim {
            for c in 0..dim {
                h[r * dim + c] = dm * g[r] * g[c];
            }
        }
        let curv = -dm * nmt * mu / t;
        for r in 1..dim {
            for c in 1..dim {
                let delta = if r == c { 1.0 } else { 0.0 };
                h[r * dim + c] += curv * blk.mu[r - 1] * blk.mu[c - 1] * (delta - u[r] * u[c] / t2);
            }
        }
    }
    (RowState::Cone, 0.5 * dm * nmt * nmt)
}

/// Disk zone, cost, force and 2x2 Hessian for residuals `jar`, isotropic
/// regularizer `r` and `radius`.
pub(crate) fn disk(
    jar: [Real; 2],
    r: Real,
    radius: Real,
    force: &mut [Real],
    hess: &mut [Real],
) -> (RowState, Real) {
    let n = jar[0].hypot(jar[1]);
    if radius <= 0.0 {
        force[..2].fill(0.0);
        hess[..4].fill(0.0);
        return (RowState::Satisfied, 0.0);
    }
    if n <= r * radius {
        force[0] = -jar[0] / r;
        force[1] = -jar[1] / r;
        hess[..4].copy_from_slice(&[1.0 / r, 0.0, 0.0, 1.0 / r]);
        return (RowState::Quadratic, 0.5 * n * n / r);
    }
    let u = [jar[0] / n, jar[1] / n];
    force[0] = -radius * u[0];
    force[1] = -radius * u[1];
    let c = radius / n;
    hess[..4].copy_from_slice(&[
        c * (1.0 - u[0] * u[0]),
        -c * u[0] * u[1],
        -c * u[0] * u[1],
        c * (1.0 - u[1] * u[1]),
    ]);
    (RowState::Cone, radius * n - 0.5 * r * radius * radius)
}

/// Interval zone, force and cost of one row with residual `jar`.
pub(crate) fn interval(jar: Real, r: Real, [lower, upper]: [Real; 2]) -> (RowState, Real, Real) {
    if jar < -r * upper {
        (
            RowState::LinearNeg,
            upper,
            -upper * jar - 0.5 * r * upper * upper,
        )
    } else if jar > -r * lower {
        (
            RowState::LinearPos,
            lower,
            -lower * jar - 0.5 * r * lower * lower,
        )
    } else {
        (RowState::Quadratic, -jar / r, 0.5 * jar * jar / r)
    }
}

/// Row forces and states for residuals `jar`; returns the constraint cost.
pub(crate) fn update_constraints(
    rows: &ConstraintRows,
    jar: &[Real],
    force: &mut [Real],
    state: &mut [RowState],
    mut cone_h: Option<&mut [[Real; 36]]>,
) -> Real {
    let mut cost = 0.0;
    for (b, blk) in rows.blocks.iter().enumerate() {
        let range = blk.row..blk.row + blk.len;
        match blk.kind {
            ConstraintKind::Equality => {
                for i in range {
                    state[i] = RowState::Quadratic;
                    force[i] = -rows.d[i] * jar[i];
                    cost += 0.5 * rows.d[i] * jar[i] * jar[i];
                }
            }
            ConstraintKind::FrictionLoss => {
                let i = blk.row;
                let fl = rows.floss[i];
                let r = rows.r[i];
                if jar[i] <= -r * fl {
                    state[i] = RowState::LinearNeg;
                    force[i] = fl;
                    cost += -fl * jar[i] - 0.5 * r * fl * fl;
                } else if jar[i] >= r * fl {
                    state[i] = RowState::LinearPos;
                    force[i] = -fl;
                    cost += fl * jar[i] - 0.5 * r * fl * fl;
                } else {
                    state[i] = RowState::Quadratic;
                    force[i] = -rows.d[i] * jar[i];
                    cost += 0.5 * rows.d[i] * jar[i] * jar[i];
                }
            }
            ConstraintKind::Limit
            | ConstraintKind::ContactFrictionless
            | ConstraintKind::ContactPyramidal => {
                for i in range {
                    if jar[i] < 0.0 {
                        state[i] = RowState::Quadratic;
                        force[i] = -rows.d[i] * jar[i];
                        cost += 0.5 * rows.d[i] * jar[i] * jar[i];
                    } else {
                        state[i] = RowState::Satisfied;
                        force[i] = 0.0;
                    }
                }
            }
            ConstraintKind::ContactElliptic => {
                let hess = cone_h.as_deref_mut().map(|h| &mut h[b][..]);
                let (s, c) = elliptic(
                    blk,
                    &jar[range.clone()],
                    &rows.d[range.clone()],
                    &mut force[range.clone()],
                    hess,
                );
                state[range].fill(s);
                cost += c;
            }
            ConstraintKind::Interval => {
                let i = blk.row;
                let (s, f, c) = interval(jar[i], rows.r[i], rows.bounds[i]);
                state[i] = s;
                force[i] = f;
                cost += c;
            }
            ConstraintKind::Disk => {
                let i = blk.row;
                let mut h = [0.0; 4];
                let (s, c) = disk(
                    [jar[i], jar[i + 1]],
                    rows.r[i],
                    rows.bounds[i][1],
                    &mut force[range.clone()],
                    &mut h,
                );
                if let Some(cone) = cone_h.as_deref_mut() {
                    cone[b][..4].copy_from_slice(&h);
                }
                state[range].fill(s);
                cost += c;
            }
        }
    }
    cost
}

#[derive(Debug, Default)]
pub(crate) struct Scratch {
    pub jar: Vec<Real>,
    pub force: Vec<Real>,
    pub state: Vec<RowState>,
    pub cone_h: Vec<[Real; 36]>,
    pub ma: Vec<Real>,
    pub grad: Vec<Real>,
    pub mgrad: Vec<Real>,
    pub dir: Vec<Real>,
    pub jd: Vec<Real>,
    pub md: Vec<Real>,
    pub hess: BlockHessian,
    pub trial: Vec<Real>,
    pub tforce: Vec<Real>,
}

impl Scratch {
    fn fit(&mut self, nv: usize, nefc: usize, blocks: usize) {
        for v in [
            &mut self.jar,
            &mut self.force,
            &mut self.jd,
            &mut self.tforce,
        ] {
            v.resize(nefc, 0.0);
        }
        self.state.resize(nefc, RowState::Satisfied);
        self.cone_h.resize(blocks, [0.0; 36]);
        for v in [
            &mut self.ma,
            &mut self.grad,
            &mut self.mgrad,
            &mut self.dir,
            &mut self.md,
            &mut self.trial,
        ] {
            v.resize(nv, 0.0);
        }
    }
}

pub(crate) struct Problem<'a> {
    pub mass: &'a TreeMass,
    pub rows: &'a ConstraintRows,
    pub qacc_smooth: &'a [Real],
    pub qfrc_smooth: &'a [Real],
    pub scale: Real,
}

impl Problem<'_> {
    /// Cost at `a`; fills `ma`, `jar`, forces and states (and cone Hessians).
    pub(crate) fn evaluate(&self, a: &[Real], s: &mut Scratch, hessian: bool) -> Real {
        self.mass.mul(a, &mut s.ma);
        jac_mul(self.rows, a, &mut s.jar);
        for (j, r) in s.jar.iter_mut().zip(&self.rows.aref) {
            *j -= r;
        }
        let cone = if hessian {
            Some(&mut s.cone_h[..])
        } else {
            None
        };
        let constraint = update_constraints(self.rows, &s.jar, &mut s.force, &mut s.state, cone);
        let mut gauss = 0.0;
        for k in 0..a.len() {
            gauss += 0.5 * (a[k] - self.qacc_smooth[k]) * (s.ma[k] - self.qfrc_smooth[k]);
        }
        gauss + constraint
    }

    /// Gradient `M a - qfrc_smooth - J' f` from the last evaluation; returns its scaled norm.
    fn gradient(&self, s: &mut Scratch) -> Real {
        for k in 0..s.grad.len() {
            s.grad[k] = s.ma[k] - self.qfrc_smooth[k];
        }
        for (i, &fi) in s.force.iter().enumerate() {
            if fi != 0.0 {
                let (idx, val) = self.rows.jacobian_row(i);
                for (&c, &v) in idx.iter().zip(val) {
                    s.grad[c as usize] -= v * fi;
                }
            }
        }
        self.scale * s.grad.iter().map(|g| g * g).sum::<Real>().sqrt()
    }

    /// Half the Newton decrement of the gradient's rounding error at `a`,
    /// `ROUNDOFF` ulps of each term's magnitude: through `M^-1` for the mass,
    /// smooth and force terms, and through each loaded row's `D` for the
    /// cancellation in its residual `J a - aref`.
    fn roundoff(&self, a: &[Real], s: &mut Scratch) -> Real {
        let ulp = ROUNDOFF * Real::EPSILON;
        for k in 0..s.trial.len() {
            s.trial[k] = ulp * (s.ma[k].abs() + self.qfrc_smooth[k].abs());
        }
        let mut stiff = 0.0;
        for (i, &fi) in s.force.iter().enumerate() {
            if fi != 0.0 {
                let (idx, val) = self.rows.jacobian_row(i);
                let mut size = self.rows.aref[i].abs();
                for (&c, &v) in idx.iter().zip(val) {
                    s.trial[c as usize] += ulp * (v * fi).abs();
                    size += (v * a[c as usize]).abs();
                }
                stiff += self.rows.d[i] * (ulp * size).powi(2);
            }
        }
        s.md.copy_from_slice(&s.trial);
        self.mass.solve(&mut s.md);
        0.5 * (s.trial.iter().zip(&s.md).map(|(e, m)| e * m).sum::<Real>() + stiff)
    }

    /// First and second derivative of the cost along `dir` at step `alpha`.
    fn line_derivatives(&self, s: &mut Scratch, g1: Real, g2: Real, alpha: Real) -> (Real, Real) {
        let rows = self.rows;
        let mut d1 = g1 + alpha * g2;
        let mut d2 = g2;
        for blk in &rows.blocks {
            let range = blk.row..blk.row + blk.len;
            match blk.kind {
                ConstraintKind::Equality => {
                    for i in range {
                        let jar = s.jar[i] + alpha * s.jd[i];
                        d1 += rows.d[i] * jar * s.jd[i];
                        d2 += rows.d[i] * s.jd[i] * s.jd[i];
                    }
                }
                ConstraintKind::FrictionLoss => {
                    let i = blk.row;
                    let jar = s.jar[i] + alpha * s.jd[i];
                    let fl = rows.floss[i];
                    let r = rows.r[i];
                    if jar <= -r * fl {
                        d1 -= fl * s.jd[i];
                    } else if jar >= r * fl {
                        d1 += fl * s.jd[i];
                    } else {
                        d1 += rows.d[i] * jar * s.jd[i];
                        d2 += rows.d[i] * s.jd[i] * s.jd[i];
                    }
                }
                ConstraintKind::Limit
                | ConstraintKind::ContactFrictionless
                | ConstraintKind::ContactPyramidal => {
                    for i in range {
                        let jar = s.jar[i] + alpha * s.jd[i];
                        if jar < 0.0 {
                            d1 += rows.d[i] * jar * s.jd[i];
                            d2 += rows.d[i] * s.jd[i] * s.jd[i];
                        }
                    }
                }
                ConstraintKind::ContactElliptic => {
                    let dim = blk.dim;
                    let mut jar = [0.0; 6];
                    for j in 0..dim {
                        jar[j] = s.jar[blk.row + j] + alpha * s.jd[blk.row + j];
                    }
                    let mut f = [0.0; 6];
                    let mut h = [0.0; 36];
                    elliptic(blk, &jar[..dim], &rows.d[range], &mut f, Some(&mut h));
                    let jd = &s.jd[blk.row..blk.row + dim];
                    for r in 0..dim {
                        d1 -= f[r] * jd[r];
                        for c in 0..dim {
                            d2 += jd[r] * h[r * dim + c] * jd[c];
                        }
                    }
                }
                ConstraintKind::Interval => {
                    let i = blk.row;
                    let jar = s.jar[i] + alpha * s.jd[i];
                    let (state, f, _) = interval(jar, rows.r[i], rows.bounds[i]);
                    d1 -= f * s.jd[i];
                    if state == RowState::Quadratic {
                        d2 += rows.d[i] * s.jd[i] * s.jd[i];
                    }
                }
                ConstraintKind::Disk => {
                    let i = blk.row;
                    let jar = [
                        s.jar[i] + alpha * s.jd[i],
                        s.jar[i + 1] + alpha * s.jd[i + 1],
                    ];
                    let (mut f, mut h) = ([0.0; 2], [0.0; 4]);
                    disk(jar, rows.r[i], rows.bounds[i][1], &mut f, &mut h);
                    let jd = [s.jd[i], s.jd[i + 1]];
                    d1 -= f[0] * jd[0] + f[1] * jd[1];
                    d2 += jd[0] * (h[0] * jd[0] + h[1] * jd[1])
                        + jd[1] * (h[2] * jd[0] + h[3] * jd[1]);
                }
            }
        }
        (d1, d2)
    }

    /// Exact line search along `s.dir` by safeguarded Newton on the derivative.
    fn line_search(
        &self,
        cfg: &ConvexSolverConfig,
        a: &[Real],
        s: &mut Scratch,
        evals: &mut usize,
    ) -> Real {
        jac_mul(self.rows, &s.dir, &mut s.jd);
        self.mass.mul(&s.dir, &mut s.md);
        let mut g1 = 0.0;
        let mut g2 = 0.0;
        for k in 0..a.len() {
            g1 += s.dir[k] * (s.ma[k] - self.qfrc_smooth[k]);
            g2 += s.dir[k] * s.md[k];
        }
        let (d0, dd0) = self.line_derivatives(s, g1, g2, 0.0);
        *evals += 1;
        if d0 >= 0.0 || d0.is_nan() {
            return 0.0;
        }
        let gtol = cfg.ls_tolerance.max(MINVAL) * d0.abs();
        let mut lo = 0.0;
        let mut hi = Real::INFINITY;
        let mut alpha = -d0 / dd0.max(MINVAL);
        for _ in 0..cfg.ls_iterations.max(1) {
            let (d1, d2) = self.line_derivatives(s, g1, g2, alpha);
            *evals += 1;
            if d1.abs() <= gtol {
                return alpha;
            }
            if d1 < 0.0 {
                lo = alpha;
            } else {
                hi = alpha;
            }
            let mut next = if d2 > MINVAL {
                alpha - d1 / d2
            } else {
                Real::NAN
            };
            if !(next > lo && next < hi) {
                next = if hi.is_finite() {
                    0.5 * (lo + hi)
                } else {
                    2.0 * alpha
                };
            }
            alpha = next;
        }
        if lo > 0.0 { lo } else { 0.5 * alpha }
    }
}

fn primal(
    p: &Problem<'_>,
    cfg: &ConvexSolverConfig,
    newton: bool,
    a: &mut [Real],
    s: &mut Scratch,
    stats: &mut ConvexSolveStats,
) {
    let nv = a.len();
    let mut cost = p.evaluate(a, s, newton);
    stats.gradient = p.gradient(s);
    if !newton {
        s.mgrad.copy_from_slice(&s.grad);
        p.mass.solve(&mut s.mgrad);
        for k in 0..nv {
            s.dir[k] = -s.mgrad[k];
        }
    }
    let mut old_grad_dot = s
        .grad
        .iter()
        .zip(&s.mgrad)
        .map(|(g, m)| g * m)
        .sum::<Real>();
    stats.iterations = 0;
    stats.converged = false;
    loop {
        if newton {
            s.mgrad.copy_from_slice(&s.grad);
            p.mass.solve(&mut s.mgrad);
        }
        stats.decrement = 0.5
            * s.grad
                .iter()
                .zip(&s.mgrad)
                .map(|(g, m)| g * m)
                .sum::<Real>();
        if decrement_settled(stats.decrement, cost, cfg.tolerance) {
            stats.converged = true;
            break;
        }
        if newton {
            s.hess.assemble(p.mass, p.rows, &s.state, &s.cone_h);
            let ok = s.hess.factor();
            s.dir.copy_from_slice(&s.grad);
            if ok {
                s.hess.solve(&mut s.dir);
            } else {
                p.mass.solve(&mut s.dir);
            }
            for d in s.dir.iter_mut() {
                *d = -*d;
            }
            stats.decrement = -0.5 * s.grad.iter().zip(&s.dir).map(|(g, d)| g * d).sum::<Real>();
            if decrement_settled(stats.decrement, cost, cfg.tolerance) {
                stats.converged = true;
                break;
            }
        }
        // Stop unconverged once the decrement is within the gradient's roundoff.
        stats.rounded = stats.decrement <= p.roundoff(a, s);
        if stats.rounded || stats.iterations >= cfg.iterations {
            break;
        }
        let alpha = p.line_search(cfg, a, s, &mut stats.line_search_evaluations);
        stats.iterations += 1;
        if alpha <= 0.0 {
            break;
        }
        for k in 0..nv {
            a[k] += alpha * s.dir[k];
        }
        let new_cost = p.evaluate(a, s, newton);
        stats.improvement = p.scale * (cost - new_cost);
        cost = new_cost;
        stats.gradient = p.gradient(s);
        if !newton {
            s.trial.copy_from_slice(&s.mgrad);
            s.mgrad.copy_from_slice(&s.grad);
            p.mass.solve(&mut s.mgrad);
            let num: Real = (0..nv).map(|k| s.grad[k] * (s.mgrad[k] - s.trial[k])).sum();
            let beta = (num / old_grad_dot.max(MINVAL)).max(0.0);
            old_grad_dot = s.grad.iter().zip(&s.mgrad).map(|(g, m)| g * m).sum();
            for k in 0..nv {
                s.dir[k] = -s.mgrad[k] + beta * s.dir[k];
            }
        }
    }
    stats.cost = cost;
}

/// Ulps of each gradient term taken as its rounding error.
const ROUNDOFF: Real = 16.0;

/// Half a Newton decrement within `tolerance` of the cost's own scale.
fn decrement_settled(half: Real, cost: Real, tolerance: Real) -> bool {
    half <= tolerance * cost.abs().max(1.0)
}

/// Solve one constraint problem: minimize
/// `1/2 (a - a0)' M (a - a0) + s(J a - aref)` over accelerations `a`, where
/// `M` is the factored `mass`, `a0 = qacc_smooth`, `M a0 = qfrc_smooth`, and
/// `s` is the soft-constraint cost of `rows` (already prepared).
///
/// Returns the best iterate within the configured budget; `stats.converged`
/// reports whether the tolerance was met.
pub fn solve_constraints(
    config: &ConvexSolverConfig,
    mass: &TreeMass,
    rows: &ConstraintRows,
    qacc_smooth: &[Real],
    qfrc_smooth: &[Real],
    warm_start: Option<&[Real]>,
    out: &mut ConstraintSolution,
) -> Result<()> {
    let mut scratch = Scratch::default();
    solve_with_scratch(
        config,
        mass,
        rows,
        qacc_smooth,
        qfrc_smooth,
        warm_start,
        out,
        &mut scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_with_scratch(
    config: &ConvexSolverConfig,
    mass: &TreeMass,
    rows: &ConstraintRows,
    qacc_smooth: &[Real],
    qfrc_smooth: &[Real],
    warm_start: Option<&[Real]>,
    out: &mut ConstraintSolution,
    s: &mut Scratch,
) -> Result<()> {
    let nv = mass.nv();
    let nefc = rows.nefc();
    if rows.nv() != nv || qacc_smooth.len() != nv || qfrc_smooth.len() != nv {
        return Err(Error::Solver(
            "constraint problem dimensions disagree".into(),
        ));
    }
    if rows.r.len() != nefc {
        return Err(Error::Solver("constraint rows were not prepared".into()));
    }
    s.fit(nv, nefc, rows.block_count());
    let problem = Problem {
        mass,
        rows,
        qacc_smooth,
        qfrc_smooth,
        scale: 1.0 / (mass.mean_diagonal().max(MINVAL) * nv.max(1) as Real),
    };
    let mut stats = ConvexSolveStats {
        solver: config.solver,
        nefc,
        ..ConvexSolveStats::default()
    };
    let mut a = qacc_smooth.to_vec();
    if nefc > 0 {
        if let Some(warm) = warm_start.filter(|w| config.warm_start && w.len() == nv) {
            let cold = problem.evaluate(&a, s, false);
            let hot = problem.evaluate(warm, s, false);
            if hot < cold {
                a.copy_from_slice(warm);
                stats.warm_start_used = true;
            }
        }
        match config.solver {
            ConstraintSolverKind::Newton => {
                s.hess.analyze(mass, rows);
                primal(&problem, config, true, &mut a, s, &mut stats);
            }
            ConstraintSolverKind::Cg => primal(&problem, config, false, &mut a, s, &mut stats),
            ConstraintSolverKind::Pgs => {
                problem.evaluate(&a, s, false);
                super::dual::pgs(&problem, config, &mut a, s, &mut stats);
            }
        }
        if config.solver != ConstraintSolverKind::Pgs {
            problem.evaluate(&a, s, false);
        }
        if config.noslip_iterations > 0 {
            super::dual::noslip(&problem, config, &mut a, s, &mut stats);
        }
    } else {
        stats.converged = true;
    }
    out.qacc.clear();
    out.qacc.extend_from_slice(&a);
    out.force.clear();
    out.force.extend_from_slice(&s.force[..nefc]);
    out.qfrc_constraint.clear();
    out.qfrc_constraint.resize(nv, 0.0);
    jac_tmul_add(rows, &out.force, &mut out.qfrc_constraint);
    out.stats = stats;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{FrictionCone, TreeWork};
    use super::*;
    use molla_sim::{SolImp, SolRef};

    #[test]
    fn a_stiff_kink_does_not_stop_the_newton_solve_short() {
        let mut mass = TreeMass::new(&[-1, -1, -1]).unwrap();
        for k in 0..3 {
            mass.add(k, k, 1.0);
        }
        mass.factor().unwrap();
        let (solref, solimp) = (SolRef::default(), SolImp::default());
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let mut rows = ConstraintRows::new(3, FrictionCone::Elliptic);
        rows.add_equality(
            &[&[(2, 1.0)], &[(2, 1.0)]],
            &[0.0; 2],
            &[0.0; 2],
            solref,
            solimp,
            0,
        )
        .unwrap();
        rows.add_limit(&[(0, half), (1, half)], 0.0, 0.0, 0.0, solref, solimp, 1)
            .unwrap();
        rows.add_limit(&[(0, -1.0)], 0.0, 0.0, 0.0, solref, solimp, 2)
            .unwrap();
        let pull = 3.5e-4;
        let (offset, stop) = (20.0_f64.sqrt(), 1e-12);
        rows.prepare_direct(
            &mass,
            &[offset, -offset, pull, -stop],
            &[1.0, 1.0, 1.0, 1e-12],
            &[1.0; 4],
            &mut TreeWork::default(),
        )
        .unwrap();
        let config = ConvexSolverConfig {
            solver: ConstraintSolverKind::Newton,
            iterations: 64,
            tolerance: 1e-14,
            ls_tolerance: 1e-10,
            warm_start: false,
            ..ConvexSolverConfig::default()
        };
        let mut out = ConstraintSolution::default();
        solve_constraints(&config, &mass, &rows, &[0.0; 3], &[0.0; 3], None, &mut out).unwrap();
        let stats = out.stats;
        assert!(stats.converged && stats.iterations >= 2, "{stats:?}");
        assert!((stats.cost - 20.0).abs() < 1e-6, "{stats:?}");
        let y = (pull - half * out.qacc[0]) * half / 1.5;
        assert!(out.qacc[0] <= 2.0 * stop, "{:?}", out.qacc);
        assert!(
            (out.qacc[1] - y).abs() < 1e-12 * y,
            "{:?} against {y}",
            out.qacc
        );
    }

    #[test]
    fn a_solve_asked_past_its_roundoff_stops_there_unconverged() {
        let mut mass = TreeMass::new(&[-1, 0]).unwrap();
        mass.add(0, 0, 3.0);
        mass.add(1, 1, 0.5);
        mass.add(1, 0, 0.4);
        mass.factor().unwrap();
        let (solref, solimp) = (SolRef::default(), SolImp::default());
        let mut rows = ConstraintRows::new(2, FrictionCone::Elliptic);
        rows.add_equality(&[&[(0, 1.0), (1, 0.3)]], &[0.0], &[0.0], solref, solimp, 0)
            .unwrap();
        rows.add_limit(&[(1, 1.0)], 0.0, 0.0, 0.0, solref, solimp, 1)
            .unwrap();
        rows.prepare_direct(
            &mass,
            &[7.0, 2.5],
            &[1e-9, 1e-6],
            &[1.0; 2],
            &mut TreeWork::default(),
        )
        .unwrap();
        let config = ConvexSolverConfig {
            solver: ConstraintSolverKind::Newton,
            iterations: 64,
            tolerance: 0.0,
            warm_start: false,
            ..ConvexSolverConfig::default()
        };
        let mut out = ConstraintSolution::default();
        solve_constraints(
            &config,
            &mass,
            &rows,
            &[1.0, -2.0],
            &[2.2, -0.6],
            None,
            &mut out,
        )
        .unwrap();
        let stats = out.stats;
        assert!(stats.iterations < 16, "{stats:?}");
        assert!(stats.converged == (stats.decrement == 0.0), "{stats:?}");
    }

    #[test]
    fn a_warm_start_within_the_newton_decrement_takes_no_iteration() {
        let mut mass = TreeMass::new(&[-1]).unwrap();
        mass.add(0, 0, 1.0);
        mass.factor().unwrap();
        let mut rows = ConstraintRows::new(1, FrictionCone::Elliptic);
        rows.add_equality(
            &[&[(0, 1.0)]],
            &[0.0],
            &[0.0],
            SolRef::default(),
            SolImp::default(),
            0,
        )
        .unwrap();
        let stiffness = 1e6;
        rows.prepare_direct(
            &mass,
            &[0.0],
            &[1.0 / stiffness],
            &[1.0],
            &mut TreeWork::default(),
        )
        .unwrap();
        let config = ConvexSolverConfig {
            solver: ConstraintSolverKind::Newton,
            iterations: 64,
            tolerance: 1e-14,
            warm_start: true,
            ..ConvexSolverConfig::default()
        };
        let warm = [1.0 / (1.0 + stiffness) + 1e-11];
        let mut out = ConstraintSolution::default();
        solve_constraints(&config, &mass, &rows, &[1.0], &[1.0], Some(&warm), &mut out).unwrap();
        let stats = out.stats;
        assert!(
            stats.warm_start_used && stats.converged && stats.iterations == 0,
            "{stats:?}"
        );
    }

    #[test]
    fn the_stop_scales_with_the_cost() {
        assert!(decrement_settled(1e-13, 20.0, 1e-14));
        assert!(!decrement_settled(3e-13, 20.0, 1e-14));
        assert!(decrement_settled(1e-14, 1e-6, 1e-14));
        assert!(!decrement_settled(2e-14, 1e-6, 1e-14));
    }
}
