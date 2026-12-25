use super::rk4::{Stages, keep_euler};
use super::{
    JointEffort, MAX_JOINT_DOFS, apply_joint_equalities, build_motion_subspace, joint_type_from_u32,
};
use crate::analysis::articulations;
use crate::core::Result;
use crate::joint_mass::MassSeed;
use crate::math::{Mat3, Quat, Real, SpatialVector, Vec3, spatial_cross};
use crate::penalty_contact::ContactForce;
use crate::rigid_impulse::MassFactor;
use crate::sim::{BodyFlags, JointType, Model, State, eval_body_velocities, eval_fk};
use molla_math::dense_solve::{back_sub_in_place, dense_chol, forward_sub_in_place};

/// Quasi-Newton controls of [`Integrator::SymplecticEuler`](super::Integrator::SymplecticEuler).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SymplecticSettings {
    /// Most quasi-Newton iterations in one momentum solve.
    pub max_iterations: u32,
    /// Bound on the kinetic-energy norm `√(Δq̇ᵀ M Δq̇)` of the last correction, relative
    /// to the kinetic-energy norm of the rates.
    pub tolerance: Real,
    /// Most times an unconverged substep is retried as two half substeps before the
    /// substep takes the Euler update.
    pub max_halvings: u32,
}

impl Default for SymplecticSettings {
    fn default() -> Self {
        Self {
            max_iterations: 16,
            tolerance: 1e-12,
            max_halvings: 3,
        }
    }
}

/// Counters of [`Integrator::SymplecticEuler`](super::Integrator::SymplecticEuler) substeps
/// since the solver was built.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SymplecticStats {
    /// Momentum solves run, half-substep retries included.
    pub solves: u64,
    /// Quasi-Newton iterations over all solves.
    pub iterations: u64,
    /// Forward-difference Jacobians built over all solves, one residual evaluation per DOF of
    /// the widest articulation each.
    pub jacobians: u64,
    /// Most iterations one solve used.
    pub max_iterations: u32,
    /// Iterations of the latest solve.
    pub last_iterations: u32,
    /// Relative size of the last correction of the latest solve.
    pub last_residual: Real,
    /// Substeps retried as two half substeps.
    pub halvings: u64,
    /// Substeps that took the Euler update after every retry failed to converge.
    pub fallbacks: u64,
    /// Converged solves rejected for ending farther from the explicit predictor `M(q_n)⁻¹·D·p(q̇_n)`
    /// than half their distance from the starting rates.
    pub rejections: u64,
}

/// Outcome of one momentum solve.
enum Solve {
    Converged { q: Vec<Real>, qd: Vec<Real> },
    Diverged,
}

/// One symplectic Euler substep. The Euler evaluation at `state_in` supplies the applied
/// and constraint forces, the contact readings and efforts, and the fallback update.
pub(super) fn step<'m>(
    stages: &Stages<'_, 'm>,
    settings: &SymplecticSettings,
    stats: &mut SymplecticStats,
    state_in: &State,
    state_out: &mut State,
    contact_forces: &mut Vec<ContactForce>,
    efforts: &mut Vec<JointEffort>,
    mass_seed: &mut MassSeed<'m>,
) -> Result<()> {
    let model = stages.model;
    stages.evaluate(state_in, state_out, contact_forces, efforts, mass_seed)?;
    if model.joint_count == 0 {
        return Ok(());
    }
    let euler = state_out.clone_host()?;
    let Some((q, qd)) = advance(stages, settings, stats, state_in, &euler, 0)? else {
        stats.fallbacks += 1;
        return Ok(());
    };
    settle(
        stages,
        state_in,
        &euler,
        q,
        qd,
        state_out,
        stages.defer_constraints,
    )
}

/// Rates and coordinates after `stages.dt` from `state`, retried in halves while unconverged.
fn advance(
    stages: &Stages<'_, '_>,
    settings: &SymplecticSettings,
    stats: &mut SymplecticStats,
    state: &State,
    euler: &State,
    depth: u32,
) -> Result<Option<(Vec<Real>, Vec<Real>)>> {
    if let Solve::Converged { q, qd } = solve(stages, settings, stats, state, euler)? {
        return Ok(Some((q, qd)));
    }
    if depth >= settings.max_halvings {
        return Ok(None);
    }
    stats.halvings += 1;
    let half = Stages {
        dt: 0.5 * stages.dt,
        ..*stages
    };
    let mut start = state.clone_host()?;
    for _ in 0..2 {
        let mut half_euler = start.clone_host()?;
        half.evaluate(
            &start,
            &mut half_euler,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut MassSeed::new(stages.model),
        )?;
        let Some((q, qd)) = advance(&half, settings, stats, &start, &half_euler, depth + 1)? else {
            return Ok(None);
        };
        let mut next = start.clone_host()?;
        settle(&half, &start, &half_euler, q, qd, &mut next, false)?;
        start = next;
    }
    Ok(Some((
        start.joint_q.host()?.to_vec(),
        start.joint_qd.host()?.to_vec(),
    )))
}

/// Writes `q`, `qd` into `out`, keeping the Euler result on joints the step does not advance.
fn settle(
    stages: &Stages<'_, '_>,
    state_in: &State,
    euler: &State,
    mut q: Vec<Real>,
    mut qd: Vec<Real>,
    out: &mut State,
    defer: bool,
) -> Result<()> {
    let model = stages.model;
    let advancing = stages.advancing()?;
    keep_euler(model, &advancing, euler, &mut q, &mut qd)?;
    let active_joints = stages.activation.map(|active| active.joints.as_slice());
    apply_joint_equalities(model, &mut q, &mut qd, active_joints)?;
    out.joint_q.host_mut()?.copy_from_slice(&q);
    out.joint_qd.host_mut()?.copy_from_slice(&qd);
    if !defer {
        eval_fk(model, out)?;
        eval_body_velocities(model, out)?;
    }
    if let Some(active) = stages.activation {
        active.restore(model, state_in, out)?;
    }
    Ok(())
}

/// Mass matrix of each articulation at the poses of `state`.
fn mass_matrices(model: &Model, state: &State, spans: &Spans) -> Result<Vec<Vec<Real>>> {
    (0..spans.len())
        .map(|a| crate::crba::mass_matrix(model, state, a))
        .collect()
}

/// Mass matrix factor of each articulation, `None` when one cannot be factored.
fn mass_factors(matrices: &[Vec<Real>], spans: &Spans) -> Option<Vec<MassSolve>> {
    matrices
        .iter()
        .zip(spans)
        .map(|(matrix, (_, [d0, d1]))| MassSolve::new(matrix, d1 - d0))
        .collect()
}

/// Factor of one articulation's mass matrix: Cholesky when it is positive definite, otherwise
/// the spectral pseudo-inverse of [`MassFactor`].
enum MassSolve {
    Cholesky {
        matrix: Vec<Real>,
        lower: Vec<Real>,
        n: usize,
    },
    Spectral(MassFactor),
}

impl MassSolve {
    fn new(matrix: &[Real], n: usize) -> Option<Self> {
        let mut lower = matrix.to_vec();
        if dense_chol(&mut lower, n).is_ok() && lower.iter().all(|v| v.is_finite()) {
            return Some(Self::Cholesky {
                matrix: matrix.to_vec(),
                lower,
                n,
            });
        }
        MassFactor::new(matrix, n).ok().map(Self::Spectral)
    }

    /// `M⁻¹·rhs`; the Cholesky solve takes one step of iterative refinement.
    fn solve(&self, rhs: &[Real]) -> Result<Vec<Real>> {
        match self {
            Self::Cholesky { matrix, lower, n } => {
                let substitute = |b: &[Real]| -> Result<Vec<Real>> {
                    let mut x = b.to_vec();
                    forward_sub_in_place(lower, &mut x, *n)?;
                    back_sub_in_place(lower, &mut x, *n)?;
                    Ok(x)
                };
                let mut x = substitute(rhs)?;
                let left: Vec<Real> = rhs
                    .iter()
                    .zip(product(matrix, &x))
                    .map(|(b, mx)| b - mx)
                    .collect();
                for (value, correction) in x.iter_mut().zip(substitute(&left)?) {
                    *value += correction;
                }
                Ok(x)
            }
            Self::Spectral(factor) => factor.solve(rhs),
        }
    }
}

type Spans = Vec<([usize; 2], [usize; 2])>;

/// Dense LU factorization with partial pivoting of a row-major square matrix.
struct Lu {
    n: usize,
    lu: Vec<Real>,
    rows: Vec<usize>,
}

impl Lu {
    /// Factors `a`, or `None` when a pivot vanishes or is not finite.
    fn new(mut a: Vec<Real>, n: usize) -> Option<Self> {
        let mut rows: Vec<usize> = (0..n).collect();
        for col in 0..n {
            let pivot =
                (col..n).max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))?;
            let value = a[pivot * n + col];
            if !value.is_finite() || value.abs() < Real::MIN_POSITIVE {
                return None;
            }
            if pivot != col {
                for k in 0..n {
                    a.swap(col * n + k, pivot * n + k);
                }
                rows.swap(col, pivot);
            }
            for row in col + 1..n {
                let factor = a[row * n + col] / value;
                a[row * n + col] = factor;
                for k in col + 1..n {
                    a[row * n + k] -= factor * a[col * n + k];
                }
            }
        }
        Some(Self { n, lu: a, rows })
    }

    /// Solution `x` of `A·x = b`.
    fn solve(&self, b: &[Real]) -> Vec<Real> {
        let n = self.n;
        let mut x: Vec<Real> = self.rows.iter().map(|&r| b[r]).collect();
        for row in 0..n {
            let lower: Real = (0..row).map(|k| self.lu[row * n + k] * x[k]).sum();
            x[row] -= lower;
        }
        for row in (0..n).rev() {
            let upper: Real = (row + 1..n).map(|k| self.lu[row * n + k] * x[k]).sum();
            x[row] = (x[row] - upper) / self.lu[row * n + row];
        }
        x
    }
}

/// Momentum equation `M(q_n)·ξ = D(ξ)·(base + h·∂L/∂q(q_n, ξ))` of one substep.
struct Equation<'a> {
    model: &'a Model,
    spans: &'a Spans,
    matrices: &'a [Vec<Real>],
    rotations: &'a [usize],
    base: &'a [Real],
    h: Real,
}

impl Equation<'_> {
    /// Residual `M·ξ − D(ξ)·p(ξ)` and momentum `p(ξ) = base + h·∂L/∂q(q_n, ξ)`, with `at`
    /// posed at `q_n`.
    fn residual(&self, at: &mut State, xi: &[Real]) -> Result<(Vec<Real>, Vec<Real>)> {
        at.joint_qd.host_mut()?.copy_from_slice(xi);
        eval_body_velocities(self.model, at)?;
        let force = lagrangian_forces(self.model, at, self.spans)?;
        let momentum: Vec<Real> = self
            .base
            .iter()
            .zip(&force)
            .map(|(b, f)| b + self.h * f)
            .collect();
        let mut out: Vec<Real> = momentum.iter().map(|p| -p).collect();
        for &d in self.rotations {
            let omega = Vec3::new(xi[d], xi[d + 1], xi[d + 2]);
            let part = Vec3::new(momentum[d], momentum[d + 1], momentum[d + 2]);
            let moved = dexp_transpose(omega * self.h, part);
            out[d..d + 3].copy_from_slice(&[-moved.x, -moved.y, -moved.z]);
        }
        for ((_, [d0, d1]), matrix) in self.spans.iter().zip(self.matrices) {
            for (k, value) in product(matrix, &xi[*d0..*d1]).into_iter().enumerate() {
                out[d0 + k] += value;
            }
        }
        Ok((out, momentum))
    }

    /// LU factors of the forward-difference Jacobian of the residual at `xi`, one per
    /// articulation; DOF `k` of every articulation is perturbed in the same evaluation.
    fn jacobian(&self, at: &mut State, xi: &[Real], residual: &[Real]) -> Result<Option<Vec<Lu>>> {
        let sizes: Vec<usize> = self.spans.iter().map(|(_, [d0, d1])| d1 - d0).collect();
        let mut blocks: Vec<Vec<Real>> = sizes.iter().map(|n| vec![0.0; n * n]).collect();
        for k in 0..sizes.iter().copied().max().unwrap_or(0) {
            let mut shifted = xi.to_vec();
            let mut steps = vec![0.0; sizes.len()];
            for (a, (_, [d0, _])) in self.spans.iter().enumerate() {
                if k < sizes[a] {
                    let d = d0 + k;
                    shifted[d] += Real::EPSILON.sqrt() * xi[d].abs().max(1.0);
                    steps[a] = shifted[d] - xi[d];
                }
            }
            let (moved, _) = self.residual(at, &shifted)?;
            for (a, (_, [d0, _])) in self.spans.iter().enumerate() {
                let n = sizes[a];
                if k < n {
                    for row in 0..n {
                        blocks[a][row * n + k] = (moved[d0 + row] - residual[d0 + row]) / steps[a];
                    }
                }
            }
        }
        Ok(blocks
            .into_iter()
            .zip(sizes)
            .map(|(block, n)| Lu::new(block, n))
            .collect())
    }

    /// Quasi-Newton iteration from `xi`: the rates, their momentum, the iterations used and the
    /// relative size of the last correction. Corrections start with `M(q_n)` as the Jacobian,
    /// which is the fixed-point iteration, and switch to the forward-difference Jacobian at the
    /// current rates whenever a correction exceeds a tenth of the one before; the first correction
    /// with a new Jacobian is not compared.
    fn newton(
        &self,
        at: &mut State,
        mut xi: Vec<Real>,
        start: &[MassSolve],
        settings: &SymplecticSettings,
        stats: &mut SymplecticStats,
    ) -> Result<(Vec<Real>, Vec<Real>, u32, Real)> {
        let (mut residual, mut momentum) = self.residual(at, &xi)?;
        let mut jacobian: Option<Vec<Lu>> = None;
        let mut previous = Real::INFINITY;
        let mut change = Real::NAN;
        let mut used = 0;
        while used < settings.max_iterations.max(1) {
            if residual.iter().any(|r| !r.is_finite()) {
                change = Real::NAN;
                break;
            }
            used += 1;
            let delta = match &jacobian {
                Some(blocks) => {
                    let mut delta = vec![0.0; xi.len()];
                    for ((_, [d0, d1]), lu) in self.spans.iter().zip(blocks) {
                        delta[*d0..*d1].copy_from_slice(&lu.solve(&residual[*d0..*d1]));
                    }
                    delta
                }
                None => solve_rates(start, self.spans, &residual)?,
            };
            for (x, d) in xi.iter_mut().zip(&delta) {
                *x -= d;
            }
            change = energy_norm(self.matrices, self.spans, &delta)
                / energy_norm(self.matrices, self.spans, &xi).max(Real::MIN_POSITIVE);
            (residual, momentum) = self.residual(at, &xi)?;
            if change <= settings.tolerance {
                break;
            }
            let slow = change > 0.1 * previous;
            previous = change;
            if slow && residual.iter().all(|r| r.is_finite()) {
                stats.jacobians += 1;
                jacobian = self.jacobian(at, &xi, &residual)?;
                if jacobian.is_none() {
                    change = Real::NAN;
                    break;
                }
                previous = Real::INFINITY;
            }
        }
        Ok((xi, momentum, used, change))
    }
}

/// First rate of every unreversed ball or free-like rotation with three unlocked axes.
fn rotation_blocks(model: &Model) -> Result<Vec<usize>> {
    let kinds = model.joint_type.host()?;
    let dofs = model.joint_dof_offset.host()?;
    let reversed = model.joint_reversed.host()?;
    let lower = model.joint_limit_lower.host()?;
    let upper = model.joint_limit_upper.host()?;
    let locked = |k: usize| {
        lower[k].is_finite() && upper[k].is_finite() && (upper[k] - lower[k]).abs() < 1e-12
    };
    Ok((0..model.joint_count)
        .filter(|&j| reversed[j] == 0)
        .filter_map(|j| match joint_type_from_u32(kinds[j]) {
            JointType::Ball => Some(dofs[j] as usize),
            JointType::Free | JointType::D6 | JointType::Distance => Some(dofs[j] as usize + 3),
            _ => None,
        })
        .filter(|&d| !(d..d + 3).any(locked))
        .collect())
}

/// `dexp_xᵀ·μ` for the right-trivialized differential `dexp_x = I + a·[x]× + b·[x]×²` of the
/// rotation exponential, with `a = (1 − cos θ)/θ²`, `b = (θ − sin θ)/θ³`, `θ = |x|`.
fn dexp_transpose(x: Vec3, momentum: Vec3) -> Vec3 {
    let theta = x.length();
    let (a, b) = if theta < 1e-4 {
        let t2 = theta * theta;
        (0.5 - t2 / 24.0, 1.0 / 6.0 - t2 / 120.0)
    } else {
        (
            (1.0 - theta.cos()) / (theta * theta),
            (theta - theta.sin()) / (theta * theta * theta),
        )
    };
    let turned = x.cross(momentum);
    momentum - turned * a + x.cross(turned) * b
}

/// Solves `M(q_n)·ξ = D(ξ)·(p_n + h·(f_n + ∂L/∂q(q_n, ξ)))` by quasi-Newton iteration, where `D` is
/// `dexp_{h·ω}ᵀ` on each rotation and identity elsewhere; then moves the coordinates with `ξ`
/// and returns the rates `M(q_{n+1})⁻¹·p_{n+1}`.
fn solve(
    stages: &Stages<'_, '_>,
    settings: &SymplecticSettings,
    stats: &mut SymplecticStats,
    state: &State,
    euler: &State,
) -> Result<Solve> {
    let model = stages.model;
    let h = stages.dt;
    let active_joints = stages.activation.map(|active| active.joints.as_slice());
    let mut q0 = state.joint_q.host()?.to_vec();
    let mut v0 = state.joint_qd.host()?.to_vec();
    apply_joint_equalities(model, &mut q0, &mut v0, active_joints)?;
    let acceleration: Vec<Real> = euler
        .joint_qd
        .host()?
        .iter()
        .zip(&v0)
        .map(|(out, v)| (out - v) / h)
        .collect();
    let finite = |values: &[Real]| values.iter().all(|value| value.is_finite());
    if !(finite(&q0) && finite(&v0) && finite(&acceleration)) {
        record(stats, 0, Real::NAN);
        return Ok(Solve::Diverged);
    }

    let mut at = state.clone_host()?;
    at.joint_q.host_mut()?.copy_from_slice(&q0);
    at.joint_qd.host_mut()?.copy_from_slice(&v0);
    eval_fk(model, &mut at)?;
    eval_body_velocities(model, &mut at)?;
    let spans = articulations(model)?;
    let matrices = mass_matrices(model, &at, &spans)?;
    let mut base = vec![0.0; model.joint_dof_total];
    for (a, ((_, [d0, d1]), matrix)) in spans.iter().zip(&matrices).enumerate() {
        let applied = crate::rnea::inverse_dynamics(model, &at, a, &acceleration[*d0..*d1])?;
        let momentum = product(matrix, &v0[*d0..*d1]);
        for (k, d) in (*d0..*d1).enumerate() {
            base[d] = momentum[k] + h * applied[k];
        }
    }

    let rotations = rotation_blocks(model)?;
    let equation = Equation {
        model,
        spans: &spans,
        matrices: &matrices,
        rotations: &rotations,
        base: &base,
        h,
    };
    let Some(start) = mass_factors(&matrices, &spans) else {
        record(stats, 0, Real::NAN);
        return Ok(Solve::Diverged);
    };
    let (explicit, _) = equation.residual(&mut at, &v0)?;
    let guess: Vec<Real> = v0
        .iter()
        .zip(solve_rates(&start, &spans, &explicit)?)
        .map(|(v, step)| v - step)
        .collect();
    let (mut rates, momentum, used, change) =
        equation.newton(&mut at, guess.clone(), &start, settings, stats)?;
    record(stats, used, change);
    if change.is_nan() || change > settings.tolerance {
        return Ok(Solve::Diverged);
    }
    let distance = |from: &[Real]| {
        let gap: Vec<Real> = rates.iter().zip(from).map(|(r, f)| r - f).collect();
        energy_norm(&matrices, &spans, &gap)
    };
    let floor = Real::EPSILON.sqrt() * energy_norm(&matrices, &spans, &rates);
    if distance(&guess) > 0.5 * distance(&v0) + floor {
        stats.rejections += 1;
        return Ok(Solve::Diverged);
    }

    let advancing = stages.advancing()?;
    let mut q = exponential_positions(stages, &advancing, &q0, &rates, h)?;
    if !stages.defer_constraints {
        stages.bound(&advancing, &mut q, &mut rates)?;
    }
    if !finite(&q) {
        return Ok(Solve::Diverged);
    }
    at.joint_q.host_mut()?.copy_from_slice(&q);
    eval_fk(model, &mut at)?;
    let Some(end) = mass_factors(&mass_matrices(model, &at, &spans)?, &spans) else {
        return Ok(Solve::Diverged);
    };
    let mut qd = solve_rates(&end, &spans, &momentum)?;
    if !stages.defer_constraints {
        stages.bound(&advancing, &mut q, &mut qd)?;
    }
    if !finite(&qd) {
        return Ok(Solve::Diverged);
    }
    Ok(Solve::Converged { q, qd })
}

/// Adds one momentum solve of `used` iterations ending at relative correction `change`.
fn record(stats: &mut SymplecticStats, used: u32, change: Real) {
    stats.solves += 1;
    stats.iterations += u64::from(used);
    stats.max_iterations = stats.max_iterations.max(used);
    stats.last_iterations = used;
    stats.last_residual = change;
}

fn product(matrix: &[Real], v: &[Real]) -> Vec<Real> {
    let n = v.len();
    (0..n)
        .map(|r| (0..n).map(|c| matrix[r * n + c] * v[c]).sum())
        .collect()
}

/// `M⁻¹·momentum` per articulation, all NaN when `momentum` is not finite.
fn solve_rates(factors: &[MassSolve], spans: &Spans, momentum: &[Real]) -> Result<Vec<Real>> {
    if momentum.iter().any(|value| !value.is_finite()) {
        return Ok(vec![Real::NAN; momentum.len()]);
    }
    let mut rates = vec![0.0; momentum.len()];
    for ((_, [d0, d1]), factor) in spans.iter().zip(factors) {
        rates[*d0..*d1].copy_from_slice(&factor.solve(&momentum[*d0..*d1])?);
    }
    Ok(rates)
}

/// `√(vᵀ M v)` over every articulation.
fn energy_norm(matrices: &[Vec<Real>], spans: &Spans, v: &[Real]) -> Real {
    spans
        .iter()
        .zip(matrices)
        .map(|((_, [d0, d1]), matrix)| {
            let part = &v[*d0..*d1];
            product(matrix, part)
                .iter()
                .zip(part)
                .map(|(m, x)| m * x)
                .sum::<Real>()
        })
        .sum::<Real>()
        .max(0.0)
        .sqrt()
}

/// Coordinates after `dt` at `rates`, with ball and free rotations advanced by the exponential map.
fn exponential_positions(
    stages: &Stages<'_, '_>,
    advancing: &[bool],
    q0: &[Real],
    rates: &[Real],
    dt: Real,
) -> Result<Vec<Real>> {
    let model = stages.model;
    let mut q = stages.positions(q0, rates, dt)?;
    let kinds = model.joint_type.host()?;
    let coords = model.joint_coord_offset.host()?;
    let dofs = model.joint_dof_offset.host()?;
    for j in (0..model.joint_count).filter(|&j| advancing[j]) {
        let (c, d) = match joint_type_from_u32(kinds[j]) {
            JointType::Ball => (coords[j] as usize, dofs[j] as usize),
            JointType::Free | JointType::D6 | JointType::Distance => {
                (coords[j] as usize + 3, dofs[j] as usize + 3)
            }
            _ => continue,
        };
        let omega = Vec3::new(rates[d], rates[d + 1], rates[d + 2]);
        let start = Quat::from_xyzw(q0[c], q0[c + 1], q0[c + 2], q0[c + 3]);
        let rotation = (Quat::from_scaled_axis(omega * dt) * start).normalize();
        q[c..c + 4].copy_from_slice(&[rotation.x, rotation.y, rotation.z, rotation.w]);
    }
    Ok(q)
}

fn spatial_dot(a: SpatialVector, b: SpatialVector) -> Real {
    a.linear.dot(b.linear) + a.angular.dot(b.angular)
}

/// Lagrangian force `∂L/∂q = Ṡᵀ·H − G` per DOF, where `H` is the subtree momentum and `G` the
/// gravity load of each joint, from the poses and body velocities of `state`.
pub(super) fn lagrangian_forces(model: &Model, state: &State, spans: &Spans) -> Result<Vec<Real>> {
    let poses = state.body_q.host()?;
    let velocities = state.body_qd.host()?;
    let q = state.joint_q.host()?;
    let qd = state.joint_qd.host()?;
    let kinds = model.joint_type.host()?;
    let parents = model.joint_parent.host()?;
    let children = model.joint_child.host()?;
    let axes = model.joint_axis.host()?;
    let dofs = model.joint_dof_offset.host()?;
    let reversed = model.joint_reversed.host()?;
    let enabled = model.joint_enabled.host()?;
    let flags = model.body_flags.host()?;
    let masses = model.body_mass.host()?;
    let inertias = model.body_inertia.host()?;
    let coms = model.body_com.host()?;
    let worlds = model.body_world.host()?;
    let gravity = model.gravity.host()?;
    let lower = model.joint_limit_lower.host()?;
    let upper = model.joint_limit_upper.host()?;
    let mut out = vec![0.0; model.joint_dof_total];
    for ([j0, j1], _) in spans {
        let (j0, j1) = (*j0, *j1);
        let origin = poses[children[j0] as usize].position;
        let center = |b: usize| poses[b].position + poses[b].rotation * coms[b] - origin;
        let spatial_velocity = |b: i32| {
            if b < 0 {
                return SpatialVector::ZERO;
            }
            let v = velocities[b as usize];
            SpatialVector::new(v.linear - v.angular.cross(center(b as usize)), v.angular)
        };

        let n = j1 - j0;
        let mut momentum = vec![SpatialVector::ZERO; n];
        let mut weight = vec![SpatialVector::ZERO; n];
        let mut parent_local = vec![None; n];
        for k in 0..n {
            let j = j0 + k;
            let b = children[j] as usize;
            let c = center(b);
            let rotation = Mat3::from_quat(poses[b].rotation);
            let inertia = rotation * inertias[b] * rotation.transpose();
            let linear = velocities[b].linear * masses[b];
            momentum[k] =
                SpatialVector::new(linear, inertia * velocities[b].angular + c.cross(linear));
            let load = gravity[worlds[b].max(0) as usize] * masses[b];
            weight[k] = SpatialVector::new(load, c.cross(load));
            if parents[j] >= 0 {
                parent_local[k] = (0..k).find(|&kk| children[j0 + kk] == parents[j]);
            }
        }
        for k in (0..n).rev() {
            if let Some(p) = parent_local[k] {
                momentum[p] = momentum[p] + momentum[k];
                weight[p] = weight[p] + weight[k];
            }
        }

        for k in 0..n {
            let j = j0 + k;
            if enabled[j] == 0 || flags[children[j] as usize] & BodyFlags::IMMOVABLE != 0 {
                continue;
            }
            let kind = joint_type_from_u32(kinds[j]);
            let d = dofs[j] as usize;
            let (mut frame, direction) = model.joint_motion_frame(poses, q, j)?;
            frame.position -= origin;
            let mut columns = [SpatialVector::ZERO; MAX_JOINT_DOFS];
            let mut active = [false; MAX_JOINT_DOFS];
            let width = build_motion_subspace(
                kind,
                frame,
                axes[j],
                d,
                lower,
                upper,
                &mut columns,
                &mut active,
            );
            crate::crba::filter_locked_columns(kind, d, lower, upper, &mut columns);
            let carrier = spatial_velocity(if reversed[j] != 0 {
                children[j]
            } else {
                parents[j]
            });
            let pivot_rate = match kind {
                JointType::Free | JointType::D6 | JointType::Distance => {
                    frame.rotation * Vec3::new(qd[d], qd[d + 1], qd[d + 2])
                }
                _ => Vec3::ZERO,
            };
            for (a, column) in columns.iter().take(width).enumerate() {
                let s = column.scale(direction);
                if s == SpatialVector::ZERO {
                    continue;
                }
                let mut value =
                    spatial_dot(spatial_cross(carrier, s), momentum[k]) + spatial_dot(s, weight[k]);
                if a >= 3 {
                    value += pivot_rate.cross(s.angular).dot(momentum[k].linear);
                }
                out[d + a] = value;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FeatherstoneSolver, Integrator, Solver};
    use molla_core::{BodyId, WorldId};
    use molla_math::Transform;
    use molla_sim::{BodyParams, Contacts, ModelBuilder};

    /// Free root with an offset COM, a ball child, a tilted hinge grandchild and a slider branch.
    fn tree() -> Model {
        let mut b = ModelBuilder::new();
        b.set_world_gravity(WorldId(0), Vec3::new(0.3, -9.81, 0.2));
        let body = |b: &mut ModelBuilder, at: Vec3, mass: Real, com: Vec3, diag: Vec3| {
            b.add_body(
                BodyParams::new()
                    .with_pose(Transform::from_translation(at))
                    .with_mass(mass)
                    .with_com(com)
                    .with_inertia(Mat3::from_diagonal(diag)),
            )
        };
        let root = body(
            &mut b,
            Vec3::new(1.0, 2.0, -0.5),
            3.0,
            Vec3::new(0.1, -0.05, 0.08),
            Vec3::new(0.2, 0.3, 0.4),
        );
        let arm = body(
            &mut b,
            Vec3::new(1.0, 1.4, -0.5),
            1.5,
            Vec3::new(0.0, -0.2, 0.03),
            Vec3::new(0.05, 0.02, 0.06),
        );
        let tip = body(
            &mut b,
            Vec3::new(1.2, 0.9, -0.4),
            0.7,
            Vec3::new(0.05, -0.1, 0.0),
            Vec3::new(0.01, 0.03, 0.02),
        );
        let slider = body(
            &mut b,
            Vec3::new(1.5, 2.0, -0.5),
            0.9,
            Vec3::new(0.0, 0.04, -0.02),
            Vec3::new(0.02, 0.02, 0.01),
        );
        let tilt = Transform {
            position: Vec3::new(1.0, 2.0, -0.5),
            rotation: Quat::from_axis_angle(Vec3::new(0.3, 1.0, -0.2).normalize(), 0.7),
        };
        b.add_joint_free(BodyId::NONE, root, tilt, Transform::IDENTITY)
            .unwrap();
        b.add_joint_ball(
            root,
            arm,
            Transform::from_translation(Vec3::new(0.0, -0.3, 0.0)),
            Transform::from_translation(Vec3::new(0.0, 0.3, 0.0)),
        )
        .unwrap();
        b.add_joint_revolute(
            arm,
            tip,
            Transform::from_translation(Vec3::new(0.1, -0.3, 0.05)),
            Transform::from_translation(Vec3::new(-0.1, 0.2, -0.05)),
            Vec3::new(0.2, 0.1, 1.0).normalize(),
        )
        .unwrap();
        b.add_joint_prismatic(
            root,
            slider,
            Transform::from_translation(Vec3::new(0.5, 0.0, 0.0)),
            Transform::IDENTITY,
            Vec3::new(1.0, 0.3, -0.4).normalize(),
        )
        .unwrap();
        b.build().unwrap()
    }

    fn momentum(model: &Model, state: &State) -> Vec<Real> {
        let spans = articulations(model).unwrap();
        let rates = state.joint_qd.host().unwrap();
        let mut out = vec![0.0; model.joint_dof_total];
        for (a, (_, [d0, d1])) in spans.iter().enumerate() {
            let matrix = crate::crba::mass_matrix(model, state, a).unwrap();
            out[*d0..*d1].copy_from_slice(&product(&matrix, &rates[*d0..*d1]));
        }
        out
    }

    #[test]
    fn lagrangian_force_is_the_momentum_rate_of_the_unforced_flow() {
        let model = tree();
        let mut state = model.state().unwrap();
        let rates = [0.3, -0.2, 0.5, 1.1, -0.7, 0.9, 2.0, -1.5, 0.8, 3.0, -0.6];
        state.joint_qd.host_mut().unwrap().copy_from_slice(&rates);
        eval_fk(&model, &mut state).unwrap();
        eval_body_velocities(&model, &mut state).unwrap();
        let mut solver = FeatherstoneSolver::new_cpu().with_integrator(Integrator::Rk4);
        let control = model.control();
        let contacts = Contacts::with_capacity(0);
        let delta = 1e-4;
        let mut states = vec![state];
        for _ in 0..2 {
            let mut next = states[0].clone_host().unwrap();
            solver
                .step(
                    &model,
                    states.last().unwrap(),
                    &control,
                    &contacts,
                    delta,
                    &mut next,
                )
                .unwrap();
            states.push(next);
        }
        let spans = articulations(&model).unwrap();
        let force = lagrangian_forces(&model, &states[1], &spans).unwrap();
        let (before, after) = (momentum(&model, &states[0]), momentum(&model, &states[2]));
        for (d, f) in force.iter().enumerate() {
            let rate = (after[d] - before[d]) / (2.0 * delta);
            assert!(
                (f - rate).abs() <= 1e-6 * rate.abs().max(1.0),
                "dof {d}: force {f}, momentum rate {rate}"
            );
        }
    }
}
