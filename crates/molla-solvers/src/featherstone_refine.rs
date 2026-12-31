//! Error-controlled refinement of the semi-implicit Euler substep of an articulation whose
//! velocity products change too fast for it.
//!
//! The Euler substep takes the velocity products at its start rates `v`, which puts the
//! rate error `e = h·(a(q, v + ½·h·a) − a(q, v))` into every substep. An articulation is
//! refined when `|e| > (Ω·h)²·max(|v|, h·|a|)` in the kinetic-energy norm. Refined substeps
//! are integrated with fourth-order Runge-Kutta steps whose length follows an embedded
//! third-order estimate.

use super::{JointScratch, MAX_JOINT_DOFS, build_motion_subspace, joint_type_from_u32};
use super::{clamp_or_passthrough, project_into_limits, rotate_inertia, sv_dot};
use crate::core::Result;
use crate::joint_limits::has_mixed_stops;
use crate::math::{
    Mat3, Quat, Real, SpatialMatrix6, SpatialVector, Vec3, spatial_cross, spatial_cross_dual,
};
use crate::penalty_contact::ContactForce;
use crate::sim::{BodyFlags, JointType, Model, State};

/// Runge-Kutta steps tried in one substep of one articulation.
pub(super) const MAX_STEPS: u32 = 64;
/// Rate error, relative to the rates, taken as rounding of the dynamics solves.
const ROUNDING: Real = 1e-11;

/// Counters of the refined articulation substeps of
/// [`FeatherstoneSolver::refine_above`](super::FeatherstoneSolver::refine_above).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RefineStats {
    /// Articulation substeps whose velocity products were checked.
    pub checked: u64,
    /// Checked substeps whose error bound exceeded the tolerance, so the error was computed.
    pub estimated: u64,
    /// Substeps integrated with Runge-Kutta steps.
    pub refined: u64,
    /// Runge-Kutta steps those substeps took.
    pub steps: u64,
    /// Runge-Kutta steps retried at half their length.
    pub rejections: u64,
    /// Substeps over the tolerance that kept the Euler step: 64 tries did not reach it, or a
    /// ball or free joint turns more than half a turn in the substep.
    pub exhausted: u64,
}

impl RefineStats {
    pub(super) fn absorb(&mut self, other: Self) {
        self.checked += other.checked;
        self.estimated += other.estimated;
        self.refined += other.refined;
        self.steps += other.steps;
        self.rejections += other.rejections;
        self.exhausted += other.exhausted;
    }
}

/// A refined articulation substep, as the momentum transport reads it.
#[derive(Clone, Debug)]
pub(crate) struct Refined {
    pub(crate) articulation: usize,
    /// External impulse of the substep about the root body's start position.
    pub(crate) impulse: SpatialVector,
    /// Mean over the substep of the linear impulse applied so far.
    pub(crate) advance: Vec3,
    /// Joint rates of the articulation at the end of the substep.
    pub(crate) rates: Vec<Real>,
}

/// Refined articulations of the latest substep, and counters over all substeps.
#[derive(Debug, Default)]
pub(crate) struct Refinement {
    pub(super) stats: RefineStats,
    pub(super) records: Vec<Refined>,
}

impl Refinement {
    pub(crate) fn of(&self, articulation: usize) -> Option<&Refined> {
        self.records
            .iter()
            .find(|record| record.articulation == articulation)
    }
}

/// Changes over half a substep of one body's motion at the start pose.
#[derive(Clone, Copy)]
struct Probe {
    /// Change of its spatial velocity.
    change: SpatialVector,
    /// Change of its spatial acceleration at zero joint accelerations.
    product: SpatialVector,
}

impl Probe {
    const STILL: Self = Self {
        change: SpatialVector::ZERO,
        product: SpatialVector::ZERO,
    };
}

/// Squared kinetic-energy norms summed over the bodies of an articulation.
#[derive(Clone, Copy, Debug)]
struct Weight {
    /// Of the rate error per unit time.
    error: Real,
    /// Of the rates, without the motion of a floating articulation's centre of mass.
    speed: Real,
    /// Of the substep's rate change, without the motion of that centre.
    gain: Real,
    /// Of the rates or of their change, whichever is larger.
    total: Real,
    floating: bool,
    mass: Real,
    momentum: Vec3,
    push: Vec3,
}

impl Weight {
    fn new(floating: bool) -> Self {
        Self {
            error: 0.0,
            speed: 0.0,
            gain: 0.0,
            total: 0.0,
            floating,
            mass: 0.0,
            momentum: Vec3::ZERO,
            push: Vec3::ZERO,
        }
    }

    /// Adds the motion of a body's centre, `arm` from the origin, on a body moving `before`.
    fn add_centre(&mut self, mass: Real, before: SpatialVector, probe: &Probe, arm: Vec3) {
        let (change, product) = (probe.change, probe.product);
        let moved = before.linear + before.angular.cross(arm);
        let shift = change.linear + change.angular.cross(arm);
        let centre = product.linear
            + product.angular.cross(arm)
            + (before.angular + change.angular).cross(shift)
            + change.angular.cross(moved);
        self.error += mass * centre.length_squared();
        self.speed += mass * moved.length_squared();
        self.gain += 4.0 * mass * shift.length_squared();
        if self.floating {
            self.mass += mass;
            self.momentum += moved * mass;
            self.push += shift * (2.0 * mass);
        }
    }

    fn finish(&mut self) {
        self.total = self.speed.max(self.gain);
        if self.mass > 0.0 {
            self.speed -= self.momentum.length_squared() / self.mass;
            self.gain -= self.push.length_squared() / self.mass;
        }
    }

    /// Whether the error over a substep `h` is finite and stays within the tolerance.
    fn passes(&self, rate: Real, h: Real) -> bool {
        let error = h * self.error.clamp(0.0, Real::INFINITY).sqrt();
        error.is_finite() && error <= tolerance(rate, h, self.speed, self.gain, self.total)
    }
}

/// Upper bound on the principal moments of a body and on how far apart they are, infinite for
/// moments no mass distribution has.
fn moment_bound(inertia: &Mat3) -> Real {
    let (x, y, z) = (inertia.x_axis, inertia.y_axis, inertia.z_axis);
    let half = 0.5 * (1.0 + 1e-9) * (x.x + y.y + z.z);
    let fits = if x.y == 0.0 && x.z == 0.0 && y.z == 0.0 {
        x.x <= half && y.y <= half && z.z <= half
    } else {
        // Every moment is at most `half` when `half - inertia` has no negative moment.
        let rest = Mat3::from_diagonal(Vec3::splat(half)) - *inertia;
        let minor = rest.x_axis.x * rest.y_axis.y - rest.x_axis.y * rest.x_axis.y;
        rest.x_axis.x > 0.0 && minor > 0.0 && rest.determinant() > 0.0
    };
    if fits { half } else { Real::INFINITY }
}

/// Bodies of one articulation as its Euler pass left them.
pub(super) struct Pass<'a, const LOCAL: bool> {
    pub(super) model: &'a Model,
    pub(super) joints: std::ops::Range<usize>,
    pub(super) poses: &'a [crate::math::Transform],
    pub(super) origin: Vec3,
    pub(super) axes: &'a JointScratch<[SpatialVector; MAX_JOINT_DOFS], LOCAL>,
    pub(super) active: &'a JointScratch<[bool; MAX_JOINT_DOFS], LOCAL>,
    pub(super) counts: &'a JointScratch<usize, LOCAL>,
    pub(super) velocities: &'a JointScratch<SpatialVector, LOCAL>,
    pub(super) products: &'a JointScratch<SpatialVector, LOCAL>,
}

/// Buffers and settings of the refinement of a run of articulations.
pub(super) struct Refiner {
    rate: Real,
    probes: Vec<Probe>,
    /// Bound on the rate error that the latest check found.
    #[cfg(test)]
    bound: Real,
    /// Joint and body state of the stages, cloned from the substep input on first use.
    state: Option<State>,
    pub(super) stats: RefineStats,
    pub(super) records: Vec<Refined>,
}

impl Refiner {
    pub(super) fn new(rate: Real) -> Self {
        Self {
            rate,
            probes: Vec::new(),
            #[cfg(test)]
            bound: 0.0,
            state: None,
            stats: RefineStats::default(),
            records: Vec::new(),
        }
    }

    /// Whether the rate error of the Euler substep may exceed the tolerance, by the bound
    /// `h·√(Σ m·|Δa|² + n·I⁻¹n)` with `Δa` the change of a body's centre acceleration and `n`
    /// that of its moment about the centre, both at zero joint accelerations.
    pub(super) fn trips<const LOCAL: bool>(
        &mut self,
        pass: &Pass<'_, LOCAL>,
        qd: &[Real],
        q_dd: &[Real],
        h: Real,
    ) -> Result<bool> {
        self.stats.checked += 1;
        let outer = self.sketch(pass, qd, q_dd, h)?;
        #[cfg(not(test))]
        if outer.passes(self.rate, h) {
            return Ok(false);
        }
        let bound = self.weigh(pass, qd, q_dd, h)?;
        #[cfg(test)]
        {
            // Rounding can leave the gain of a free fall below zero.
            let scale = 1e-9 * (bound.total.sqrt() + bound.gain.max(0.0).sqrt());
            let error = outer.error.clamp(0.0, Real::INFINITY).sqrt() * (1.0 + 1e-9);
            assert!(error.is_nan() || bound.error.max(0.0).sqrt() <= error + scale / h);
            assert!(outer.speed.max(0.0).sqrt() <= bound.speed.max(0.0).sqrt() + scale);
            assert!(outer.gain.max(0.0).sqrt() <= bound.gain.max(0.0).sqrt() + scale);
            self.bound = h * bound.error.max(0.0).sqrt();
            if outer.passes(self.rate, h) {
                return Ok(false);
            }
        }
        Ok(!bound.passes(self.rate, h))
    }

    /// Fills the probes, and weighs the bodies with the turning part of the error bounded from
    /// above and that of the rates left out, without turning vectors into the body frames.
    fn sketch<const LOCAL: bool>(
        &mut self,
        pass: &Pass<'_, LOCAL>,
        qd: &[Real],
        q_dd: &[Real],
        h: Real,
    ) -> Result<Weight> {
        let model = pass.model;
        let kinds = model.joint_type.host()?;
        let parents = model.joint_parent.host()?;
        let children = model.joint_child.host()?;
        let offsets = model.joint_dof_offset.host()?;
        let flags = model.body_flags.host()?;
        let masses = model.body_mass.host()?;
        let coms = model.body_com.host()?;
        let inertias = model.body_inertia.host()?;
        let begin = pass.joints.start;
        let half = 0.5 * h;
        let mut weight = Weight::new(floats(model, begin)?);
        self.probes.clear();
        self.probes.resize(pass.joints.len(), Probe::STILL);
        for j in pass.joints.clone() {
            let child = children[j] as usize;
            if flags[child] & BodyFlags::IMMOVABLE != 0 {
                continue;
            }
            let dof = offsets[j] as usize;
            let (axes, active, count) = (&pass.axes[j], &pass.active[j], pass.counts[j]);
            let mut push = SpatialVector::ZERO;
            for k in 0..count {
                if active[k] {
                    push = push + axes[k].scale(half * q_dd[dof + k]);
                }
            }
            let before = pass.velocities[j];
            let mut change = push;
            let mut joint = before + push;
            let mut product = SpatialVector::ZERO - pass.products[j];
            if let Some(k) = (begin..j)
                .rev()
                .find(|&k| parents[j] >= 0 && children[k] == parents[j])
            {
                let base = &self.probes[k - begin];
                change = change + base.change;
                product = product + base.product;
                joint = joint - pass.velocities[k];
            }
            product = product + spatial_cross(before + change, joint);
            if count == MAX_JOINT_DOFS && is_free(joint_type_from_u32(kinds[j])) {
                // The translation axes keep their directions as the child turns.
                let slide = (0..3)
                    .filter(|&k| active[k])
                    .map(|k| axes[k].linear * (qd[dof + k] + half * q_dd[dof + k]))
                    .sum::<Vec3>();
                product.linear -= joint.angular.cross(slide) * direction(model, j)?;
            }
            let probe = Probe { change, product };
            self.probes[j - begin] = probe;

            let pose = &pass.poses[child];
            let mut arm = pose.position - pass.origin;
            if coms[child] != Vec3::ZERO {
                arm += pose.rotation * coms[child];
            }
            weight.add_centre(masses[child], before, &probe, arm);
            let turn = before.angular + change.angular * 0.5;
            let spread = change.angular.length_squared() * turn.length_squared();
            weight.error += 2.0
                * moment_bound(&inertias[child])
                * (product.angular.length_squared() + 2.0 * spread);
        }
        weight.finish();
        Ok(weight)
    }

    /// Weighs the bodies of the filled probes with their inertias.
    fn weigh<const LOCAL: bool>(
        &self,
        pass: &Pass<'_, LOCAL>,
        qd: &[Real],
        q_dd: &[Real],
        h: Real,
    ) -> Result<Weight> {
        let model = pass.model;
        let children = model.joint_child.host()?;
        let offsets = model.joint_dof_offset.host()?;
        let flags = model.body_flags.host()?;
        let masses = model.body_mass.host()?;
        let coms = model.body_com.host()?;
        let inertias = model.body_inertia.host()?;
        let armature = model.joint_armature.host()?;
        let mut weight = Weight::new(floats(model, pass.joints.start)?);
        for (j, probe) in pass.joints.clone().zip(&self.probes) {
            let child = children[j] as usize;
            if flags[child] & BodyFlags::IMMOVABLE != 0 {
                continue;
            }
            let dof = offsets[j] as usize;
            for k in (0..pass.counts[j]).filter(|&k| pass.active[j][k]) {
                weight.speed += armature[dof + k] * qd[dof + k].powi(2);
                weight.gain += armature[dof + k] * (h * q_dd[dof + k]).powi(2);
            }
            let pose = pass.poses[child];
            let arm = pose.position - pass.origin + pose.rotation * coms[child];
            let before = pass.velocities[j];
            weight.add_centre(masses[child], before, probe, arm);
            let inertia = inertias[child];
            let turn = Mat3::from_quat(pose.rotation).transpose();
            let (spin, extra) = (turn * before.angular, turn * probe.change.angular);
            let (held, gained) = (inertia * spin, inertia * extra);
            let gyro = (spin + extra).cross(held + gained) - spin.cross(held);
            let twist = turn * probe.product.angular;
            let across = if gyro == Vec3::ZERO {
                0.0
            } else if inertia.determinant() > 0.0 {
                gyro.dot(inertia.inverse() * gyro)
            } else {
                Real::INFINITY
            };
            weight.error += twist.dot(inertia * twist) + 2.0 * twist.dot(gyro) + across;
            weight.speed += spin.dot(held);
            weight.gain += 4.0 * extra.dot(gained);
        }
        weight.finish();
        Ok(weight)
    }

    /// Integrates the articulation over `h` with controlled Runge-Kutta steps when the rate
    /// error of its Euler substep exceeds the tolerance, writing the coordinates and rates it
    /// ends at. The joint torques that give `q_dd` at the start and the body `wrenches` are
    /// held. While one of the `contacts` loads the articulation, the error of the rate change
    /// that its velocity products alone make has to exceed the tolerance too. Returns whether
    /// it did.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn refine(
        &mut self,
        model: &Model,
        input: &State,
        articulation: usize,
        joints: std::ops::Range<usize>,
        wrenches: &[SpatialVector],
        contacts: &[ContactForce],
        q_in: &[Real],
        qd_in: &[Real],
        q_dd: &[Real],
        h: Real,
        q_new: &mut [Real],
        qd_new: &mut [Real],
    ) -> Result<bool> {
        self.stats.estimated += 1;
        let dofs = model.joint_dof_offset.host()?;
        let coords = model.joint_coord_offset.host()?;
        let span = dofs[joints.start] as usize..dofs[joints.end] as usize;
        let place = coords[joints.start] as usize..coords[joints.end] as usize;
        let state = match &mut self.state {
            Some(state) => state,
            empty => empty.insert(input.clone_host()?),
        };
        let (q0, v0) = (&q_in[place.clone()], &qd_in[span.clone()]);
        let mut chain = Chain::new(model, state, input, joints.clone(), wrenches)?;
        chain.pose(q0, 0.0)?;
        let a0 = chain.unlocked(&q_dd[span.clone()]);
        chain.move_at(v0, 0.0)?;
        chain.hold(&a0)?;
        let total = chain
            .energy(v0, false)
            .max(chain.energy(&a0, false) * h * h);
        let speed = chain.energy(v0, chain.floating);
        let gain = chain.energy(&a0, chain.floating) * h * h;
        let floor = rounding(total);
        let limit = tolerance(self.rate, h, speed, gain, total);
        let error = chain.rate_error(v0, &a0, &a0, h)?;
        #[cfg(test)]
        assert!(error <= self.bound * (1.0 + 1e-6) + 1e-12 * total.sqrt());
        if error <= limit {
            return Ok(false);
        }
        let children = &model.joint_child.host()?[joints.clone()];
        let held = contacts.iter().any(|contact| {
            contact.normal_force > 0.0
                && !contact.law_owned
                && contact
                    .bodies
                    .into_iter()
                    .flatten()
                    .any(|body| children.contains(&(body.index() as i32)))
        });
        if held {
            // Velocity products move the rates by `own`, the torques and loads by the rest.
            chain.move_at(&vec![0.0; v0.len()], 0.0)?;
            let own: Vec<Real> = chain.solve()?.iter().zip(&a0).map(|(l, a)| a - l).collect();
            let gain = chain.energy(&own, chain.floating) * h * h;
            let limit = tolerance(self.rate, h, speed, gain, total);
            if chain.rate_error(v0, &a0, &own, h)? <= limit {
                return Ok(false);
            }
        }
        let end = if aliases(model, joints.clone(), v0, h)? {
            None
        } else {
            chain.integrate(q0, v0, a0, h, limit, floor, &mut self.stats)?
        };
        let Some(mut end) = end else {
            self.stats.exhausted += 1;
            return Ok(false);
        };
        if aliases(model, joints, &end.v, h)? {
            self.stats.exhausted += 1;
            return Ok(false);
        }
        self.stats.refined += 1;
        chain.rest_locked(&mut end)?;
        q_new[place].copy_from_slice(&end.q);
        qd_new[span].copy_from_slice(&end.v);
        self.records.push(Refined {
            articulation,
            impulse: end.impulse,
            advance: end.advance,
            rates: end.v,
        });
        Ok(true)
    }

    /// [`settle`] on the articulation refined last, at the pose it reached.
    pub(super) fn stop(
        &mut self,
        model: &Model,
        joints: std::ops::Range<usize>,
        h: Real,
        cap_rates: bool,
        rigorous_distance: bool,
        q: &mut [Real],
        qd: &mut [Real],
    ) -> Result<crate::RowSolveStats> {
        let (Some(state), Some(record)) = (&mut self.state, self.records.last_mut()) else {
            return Ok(crate::RowSolveStats::default());
        };
        let first = model.joint_dof_offset.host()?[joints.start] as usize;
        let stats = settle(
            model,
            state,
            record.articulation,
            joints,
            h,
            cap_rates,
            rigorous_distance,
            q,
            qd,
        )?;
        let count = record.rates.len();
        record.rates.copy_from_slice(&qd[first..first + count]);
        Ok(stats)
    }
}

/// Projects the coordinates `q` of an articulation into their limits, caps its rates `qd` if
/// `cap_rates` is set, and stops the rates that would leave the limits within `h` by impulses on
/// the whole articulation at `q`. `state` is scratch: only the articulation's part of it is
/// written and read.
#[allow(clippy::too_many_arguments)]
fn settle(
    model: &Model,
    state: &mut State,
    articulation: usize,
    joints: std::ops::Range<usize>,
    h: Real,
    cap_rates: bool,
    rigorous_distance: bool,
    q: &mut [Real],
    qd: &mut [Real],
) -> Result<crate::RowSolveStats> {
    let dofs = model.joint_dof_offset.host()?;
    let coords = model.joint_coord_offset.host()?;
    let caps = model.joint_velocity_limit.host()?;
    let span = dofs[joints.start] as usize..dofs[joints.end] as usize;
    let place = coords[joints.start] as usize..coords[joints.end] as usize;
    for dof in span.clone().filter(|_| cap_rates) {
        qd[dof] = clamp_or_passthrough(qd[dof], caps[dof]);
    }
    let mut bounded = has_mixed_stops(model, joints.clone(), rigorous_distance)?;
    for joint in joints.clone() {
        bounded |= crate::distance_constraints::has_scalar_bounds(model, joint)?;
    }
    if !bounded {
        return Ok(crate::RowSolveStats::default());
    }
    project_into_limits(model, joints.clone(), q)?;
    state.joint_q.host_mut()?[place.clone()].copy_from_slice(&q[place]);
    state.joint_qd.host_mut()?[span.clone()].copy_from_slice(&qd[span.clone()]);
    molla_sim::eval_fk_joints(
        model,
        joints,
        state.joint_q.host()?,
        state.body_q.host_mut()?,
    )?;
    let mut change = vec![0.0; qd.len()];
    let stats = crate::joint_limits::react_scalar_stops(
        model,
        state,
        articulation,
        &mut change,
        h,
        rigorous_distance,
        &mut crate::joint_mass::JointMass::new(model, state),
    )?;
    for dof in span {
        qd[dof] += h * change[dof];
    }
    Ok(stats)
}

/// Moves a refined articulation from the end `q`, `qd` of its substep by the change that
/// `corrected` makes to its recorded rates, then settles it into its limits.
#[allow(clippy::too_many_arguments)]
pub(super) fn carry(
    model: &Model,
    input: &State,
    record: &Refined,
    joints: std::ops::Range<usize>,
    h: Real,
    rigorous_distance: bool,
    corrected: &[Real],
    q: &mut [Real],
    qd: &mut [Real],
) -> Result<()> {
    let first = model.joint_dof_offset.host()?[joints.start] as usize;
    let span = first..first + record.rates.len();
    if corrected[span.clone()] == record.rates[..] {
        return Ok(());
    }
    let mut change = vec![0.0; qd.len()];
    for (dof, rate) in span.clone().zip(&record.rates) {
        change[dof] = corrected[dof] - rate;
    }
    let base = q.to_vec();
    super::integration::integrate(
        model,
        joints.clone(),
        &base,
        &change,
        &vec![0.0; qd.len()],
        h,
        rigorous_distance,
        true,
        false,
        q,
        qd,
    )?;
    qd[span.clone()].copy_from_slice(&corrected[span]);
    settle(
        model,
        &mut input.clone_host()?,
        record.articulation,
        joints,
        h,
        true,
        rigorous_distance,
        q,
        qd,
    )?;
    Ok(())
}

/// `(Ω·h)²·max(|v|, h·|a|)` plus [`rounding`], from the squared norms.
fn tolerance(rate: Real, h: Real, speed: Real, gain: Real, total: Real) -> Real {
    (rate * h).powi(2) * speed.max(gain).max(0.0).sqrt() + rounding(total)
}

/// Norm of the rate error taken as rounding, from the squared norm of the rates or of their
/// change over the substep.
fn rounding(total: Real) -> Real {
    ROUNDING * total.max(0.0).sqrt()
}

fn is_free(kind: JointType) -> bool {
    matches!(kind, JointType::Free | JointType::Distance | JointType::D6)
}

/// Whether the root joint leaves its body free in the world.
fn floats(model: &Model, root: usize) -> Result<bool> {
    let kind = joint_type_from_u32(model.joint_type.host()?[root]);
    let first = model.joint_dof_offset.host()?[root] as usize;
    let lower = model.joint_limit_lower.host()?;
    let upper = model.joint_limit_upper.host()?;
    Ok(matches!(kind, JointType::Free | JointType::D6)
        && model.joint_parent.host()?[root] < 0
        && model.joint_enabled.host()?[root] != 0
        && (first..first + 6).all(|dof| !lower[dof].is_finite() && !upper[dof].is_finite()))
}

/// Sign of the joint's axes: -1 for a joint whose coordinates are measured from its child.
fn direction(model: &Model, joint: usize) -> Result<Real> {
    Ok(if model.joint_reversed.host()?[joint] != 0 {
        -1.0
    } else {
        1.0
    })
}

fn blend(base: &[Real], step: Real, slope: &[Real]) -> Vec<Real> {
    base.iter().zip(slope).map(|(b, s)| b + step * s).collect()
}

/// One body with the joint that carries it, at the pose and rates last set.
struct Link {
    joint: usize,
    parent: Option<usize>,
    child: usize,
    kind: JointType,
    dof: usize,
    prescribed: bool,
    /// Applied force and moment at the centre of mass.
    load: SpatialVector,
    axes: [SpatialVector; MAX_JOINT_DOFS],
    active: [bool; MAX_JOINT_DOFS],
    count: usize,
    arm: Vec3,
    inertia: SpatialMatrix6,
    velocity: SpatialVector,
    product: SpatialVector,
    /// Spatial acceleration of a prescribed body.
    driven: SpatialVector,
}

/// End of a refined substep.
struct End {
    q: Vec<Real>,
    v: Vec<Real>,
    impulse: SpatialVector,
    advance: Vec3,
}

/// Dynamics of one articulation under held joint torques and body loads.
struct Chain<'a> {
    model: &'a Model,
    state: &'a mut State,
    input: &'a State,
    joints: std::ops::Range<usize>,
    origin: Vec3,
    first: usize,
    links: Vec<Link>,
    torque: Vec<Real>,
    floating: bool,
}

impl<'a> Chain<'a> {
    fn new(
        model: &'a Model,
        state: &'a mut State,
        input: &'a State,
        joints: std::ops::Range<usize>,
        wrenches: &[SpatialVector],
    ) -> Result<Self> {
        let kinds = model.joint_type.host()?;
        let parents = model.joint_parent.host()?;
        let children = model.joint_child.host()?;
        let offsets = model.joint_dof_offset.host()?;
        let flags = model.body_flags.host()?;
        let masses = model.body_mass.host()?;
        let worlds = model.body_world.host()?;
        let gravity = model.gravity.host()?;
        let first = offsets[joints.start] as usize;
        let links = joints
            .clone()
            .map(|j| {
                let child = children[j] as usize;
                let weight = gravity[worlds[child].max(0) as usize] * masses[child];
                Link {
                    joint: j,
                    parent: (joints.start..j)
                        .rev()
                        .find(|&k| parents[j] >= 0 && children[k] == parents[j])
                        .map(|k| k - joints.start),
                    child,
                    kind: joint_type_from_u32(kinds[j]),
                    dof: offsets[j] as usize - first,
                    prescribed: flags[child] & BodyFlags::IMMOVABLE != 0,
                    load: SpatialVector::new(
                        weight + wrenches[child].linear,
                        wrenches[child].angular,
                    ),
                    axes: [SpatialVector::ZERO; MAX_JOINT_DOFS],
                    active: [false; MAX_JOINT_DOFS],
                    count: 0,
                    arm: Vec3::ZERO,
                    inertia: SpatialMatrix6::ZERO,
                    velocity: SpatialVector::ZERO,
                    product: SpatialVector::ZERO,
                    driven: SpatialVector::ZERO,
                }
            })
            .collect();
        Ok(Self {
            model,
            origin: input.body_q.host()?[children[joints.start] as usize].position,
            first,
            links,
            torque: vec![0.0; offsets[joints.end] as usize - first],
            floating: floats(model, joints.start)?,
            state,
            input,
            joints,
        })
    }

    /// Places the bodies at joint coordinates `q`, `time` after the start of the substep.
    fn pose(&mut self, q: &[Real], time: Real) -> Result<()> {
        let model = self.model;
        let coords = model.joint_coord_offset.host()?;
        let place = coords[self.joints.start] as usize..coords[self.joints.end] as usize;
        self.state.joint_q.host_mut()?[place].copy_from_slice(q);
        let flags = model.body_flags.host()?;
        let coms = model.body_com.host()?;
        for link in self.links.iter().filter(|link| link.prescribed) {
            let start = self.input.body_q.host()?[link.child];
            let mut pose = start;
            if flags[link.child] & BodyFlags::KINEMATIC_DRIVEN != 0 {
                let velocity = self.input.body_qd.host()?[link.child];
                let push = model.body_kinematic_acceleration.host()?[link.child];
                let turn = (velocity.angular + push.angular * (0.5 * time)) * time;
                pose.rotation = (Quat::from_scaled_axis(turn) * start.rotation).normalize();
                pose.position = start.transform_point(coms[link.child])
                    + velocity.linear * time
                    + push.linear * (0.5 * time * time)
                    - pose.rotation * coms[link.child];
            }
            self.state.body_q.host_mut()?[link.child] = pose;
        }
        molla_sim::eval_fk_joints(
            model,
            self.joints.clone(),
            self.state.joint_q.host()?,
            self.state.body_q.host_mut()?,
        )?;
        let poses = self.state.body_q.host()?;
        let joint_q = self.state.joint_q.host()?;
        let axes = model.joint_axis.host()?;
        let enabled = model.joint_enabled.host()?;
        let lower = model.joint_limit_lower.host()?;
        let upper = model.joint_limit_upper.host()?;
        let masses = model.body_mass.host()?;
        let inertias = model.body_inertia.host()?;
        for link in &mut self.links {
            let j = link.joint;
            let (mut frame, direction) = model.joint_motion_frame(poses, joint_q, j)?;
            frame.position -= self.origin;
            let dof = self.first + link.dof;
            link.count = build_motion_subspace(
                link.kind,
                frame,
                axes[j],
                dof,
                lower,
                upper,
                &mut link.axes,
                &mut link.active,
            );
            if link.prescribed || enabled[j] == 0 {
                link.count = 0;
            }
            for k in 0..link.count {
                link.axes[k] = link.axes[k].scale(direction);
                // A scalar joint whose limits coincide does not move.
                link.active[k] &= is_free(link.kind)
                    || link.kind == JointType::Ball
                    || (upper[dof + k] - lower[dof + k]).abs() >= 1e-12
                    || !lower[dof + k].is_finite();
            }
            let pose = poses[link.child];
            link.arm = pose.position - self.origin + pose.rotation * coms[link.child];
            link.inertia = SpatialMatrix6::from_body(
                masses[link.child],
                link.arm,
                rotate_inertia(pose.rotation, inertias[link.child]),
            );
        }
        Ok(())
    }

    /// Sets the body velocities and velocity products of joint rates `v` at the current pose.
    fn move_at(&mut self, v: &[Real], time: Real) -> Result<()> {
        let flags = self.model.body_flags.host()?;
        for i in 0..self.links.len() {
            let base = match self.links[i].parent {
                Some(parent) => self.links[parent].velocity,
                None => SpatialVector::ZERO,
            };
            let link = &mut self.links[i];
            if link.prescribed {
                (link.velocity, link.driven) = (SpatialVector::ZERO, SpatialVector::ZERO);
                link.product = SpatialVector::ZERO;
                if flags[link.child] & BodyFlags::FIXED == 0 {
                    let push = self.model.body_kinematic_acceleration.host()?[link.child];
                    let mut centre = self.input.body_qd.host()?[link.child];
                    if flags[link.child] & BodyFlags::KINEMATIC_DRIVEN != 0 {
                        centre = centre + push.scale(time);
                    }
                    let turn = centre.angular;
                    link.velocity = SpatialVector::new(centre.linear - turn.cross(link.arm), turn);
                    link.driven = SpatialVector::new(
                        push.linear - push.angular.cross(link.arm) - turn.cross(centre.linear),
                        push.angular,
                    );
                }
                continue;
            }
            let (mut joint, mut slide) = (SpatialVector::ZERO, Vec3::ZERO);
            for k in (0..link.count).filter(|&k| link.active[k]) {
                let part = link.axes[k].scale(v[link.dof + k]);
                joint = joint + part;
                if k < 3 {
                    slide += part.linear;
                }
            }
            link.velocity = base + joint;
            link.product = spatial_cross(link.velocity, joint);
            if is_free(link.kind) {
                link.product.linear -=
                    joint.angular.cross(slide) * direction(self.model, link.joint)?;
            }
        }
        Ok(())
    }

    /// `accelerations` with zeros where no axis is active.
    fn unlocked(&self, accelerations: &[Real]) -> Vec<Real> {
        let mut free = vec![0.0; accelerations.len()];
        for link in &self.links {
            for k in (0..link.count).filter(|&k| link.active[k]) {
                free[link.dof + k] = accelerations[link.dof + k];
            }
        }
        free
    }

    /// Velocity-product force of a body less its load, about the origin.
    fn bias(link: &Link) -> SpatialVector {
        let load = SpatialVector::new(
            link.load.linear,
            link.load.angular + link.arm.cross(link.load.linear),
        );
        spatial_cross_dual(link.velocity, link.inertia.mul_sv(link.velocity)) - load
    }

    /// Holds the joint torques that give `accelerations` at the current pose and rates.
    fn hold(&mut self, accelerations: &[Real]) -> Result<()> {
        let armature = self.model.joint_armature.host()?;
        let mut motion = vec![SpatialVector::ZERO; self.links.len()];
        for (i, link) in self.links.iter().enumerate() {
            let base = link
                .parent
                .map_or(SpatialVector::ZERO, |parent| motion[parent]);
            motion[i] = if link.prescribed {
                link.driven
            } else {
                (0..link.count)
                    .filter(|&k| link.active[k])
                    .fold(base + link.product, |sum, k| {
                        sum + link.axes[k].scale(accelerations[link.dof + k])
                    })
            };
        }
        let mut force: Vec<SpatialVector> = self
            .links
            .iter()
            .zip(&motion)
            .map(|(link, &a)| link.inertia.mul_sv(a) + Self::bias(link))
            .collect();
        for (i, link) in self.links.iter().enumerate().rev() {
            if link.prescribed {
                continue;
            }
            for k in (0..link.count).filter(|&k| link.active[k]) {
                self.torque[link.dof + k] = sv_dot(link.axes[k], force[i])
                    + armature[self.first + link.dof + k] * accelerations[link.dof + k];
            }
            if let Some(parent) = link.parent {
                force[parent] = force[parent] + force[i];
            }
        }
        Ok(())
    }

    /// Joint accelerations at the current pose and rates by the articulated-body recursion,
    /// taking the axes of a joint one at a time.
    fn solve(&self) -> Result<Vec<Real>> {
        let armature = self.model.joint_armature.host()?;
        let count = self.links.len();
        let mut inertia: Vec<_> = self.links.iter().map(|link| link.inertia).collect();
        let mut bias: Vec<_> = self.links.iter().map(Self::bias).collect();
        let mut reach = vec![[SpatialVector::ZERO; MAX_JOINT_DOFS]; count];
        let mut drive = vec![[0.0; MAX_JOINT_DOFS]; count];
        let mut inverse = vec![[0.0; MAX_JOINT_DOFS]; count];
        for (i, link) in self.links.iter().enumerate().rev() {
            if link.prescribed {
                continue;
            }
            for k in (0..link.count).rev().filter(|&k| link.active[k]) {
                let axis = link.axes[k];
                let across = inertia[i].mul_sv(axis);
                let pivot = sv_dot(axis, across) + armature[self.first + link.dof + k];
                if pivot <= 0.0 {
                    continue;
                }
                reach[i][k] = across;
                inverse[i][k] = 1.0 / pivot;
                drive[i][k] = self.torque[link.dof + k] - sv_dot(axis, bias[i]);
                inertia[i] =
                    inertia[i].sub(&SpatialMatrix6::outer(across, across.scale(inverse[i][k])));
                bias[i] = bias[i] + across.scale(drive[i][k] * inverse[i][k]);
            }
            if let Some(parent) = link.parent {
                inertia[parent] = inertia[parent].add(&inertia[i]);
                bias[parent] = bias[parent] + bias[i] + inertia[i].mul_sv(link.product);
            }
        }
        let mut motion = vec![SpatialVector::ZERO; count];
        let mut accelerations = vec![0.0; self.torque.len()];
        for (i, link) in self.links.iter().enumerate() {
            if link.prescribed {
                motion[i] = link.driven;
                continue;
            }
            let mut a = link
                .parent
                .map_or(SpatialVector::ZERO, |parent| motion[parent])
                + link.product;
            for k in (0..link.count).filter(|&k| link.active[k]) {
                let rate = (drive[i][k] - sv_dot(reach[i][k], a)) * inverse[i][k];
                accelerations[link.dof + k] = rate;
                a = a + link.axes[k].scale(rate);
            }
            motion[i] = a;
        }
        Ok(accelerations)
    }

    /// Norm of the rate change over `h` that rates moved on from `v0` by half a substep of
    /// `push` add to that of the accelerations `a0`, at the current pose.
    fn rate_error(&mut self, v0: &[Real], a0: &[Real], push: &[Real], h: Real) -> Result<Real> {
        self.move_at(&blend(v0, 0.5 * h, push), 0.0)?;
        let error: Vec<Real> = self
            .solve()?
            .iter()
            .zip(a0)
            .map(|(b, a)| h * (b - a))
            .collect();
        Ok(self.energy(&error, false).max(0.0).sqrt())
    }

    /// `vᵀ·M·v` of joint rates `v` at the current pose, less the part of the centre of mass
    /// when `internal`.
    fn energy(&self, v: &[Real], internal: bool) -> Real {
        let armature = self.model.joint_armature.host().unwrap_or(&[]);
        let mut motion = vec![SpatialVector::ZERO; self.links.len()];
        let (mut sum, mut mass, mut momentum) = (0.0, 0.0, Vec3::ZERO);
        for (i, link) in self.links.iter().enumerate() {
            if link.prescribed {
                continue;
            }
            let mut velocity = link
                .parent
                .map_or(SpatialVector::ZERO, |parent| motion[parent]);
            for k in (0..link.count).filter(|&k| link.active[k]) {
                let rate = v[link.dof + k];
                velocity = velocity + link.axes[k].scale(rate);
                sum += armature
                    .get(self.first + link.dof + k)
                    .map_or(0.0, |a| a * rate * rate);
            }
            motion[i] = velocity;
            let held = link.inertia.mul_sv(velocity);
            sum += sv_dot(velocity, held);
            momentum += held.linear;
            mass += link.inertia.m[0][0];
        }
        if internal && mass > 0.0 {
            sum -= momentum.length_squared() / mass;
        }
        sum
    }

    /// External force and moment on a floating articulation about the origin.
    fn load(&self) -> Result<SpatialVector> {
        if !self.floating {
            return Ok(SpatialVector::ZERO);
        }
        let root = &self.links[0];
        let (frame, direction) = self.model.joint_motion_frame(
            self.state.body_q.host()?,
            self.state.joint_q.host()?,
            root.joint,
        )?;
        let force = frame.rotation * Vec3::from_slice(&self.torque[..3]) * direction;
        let moment = frame.rotation * Vec3::from_slice(&self.torque[3..6]) * direction
            + (frame.position - self.origin).cross(force);
        Ok(self
            .links
            .iter()
            .fold(SpatialVector::new(force, moment), |sum, link| {
                sum + SpatialVector::new(
                    link.load.linear,
                    link.load.angular + link.arm.cross(link.load.linear),
                )
            }))
    }

    /// Classic Runge-Kutta steps over `h` whose error stays below the step's share of `limit`,
    /// or below `floor`, or `None` after [`MAX_STEPS`] tries.
    fn integrate(
        &mut self,
        q0: &[Real],
        v0: &[Real],
        a0: Vec<Real>,
        h: Real,
        limit: Real,
        floor: Real,
        stats: &mut RefineStats,
    ) -> Result<Option<End>> {
        let (mut q, mut v, mut a) = (q0.to_vec(), v0.to_vec(), a0);
        let mut load = self.load()?;
        let (mut impulse, mut advance) = (SpatialVector::ZERO, Vec3::ZERO);
        let (mut time, mut left, mut s) = (0.0, h, h);
        for _ in 0..MAX_STEPS {
            s = s.min(left);
            let mut slopes = vec![a.clone()];
            let mut rates = vec![v.clone()];
            let mut loads = vec![load];
            for node in [0.5, 0.5, 1.0] {
                let last = slopes.len() - 1;
                let shift: Vec<Real> = rates[last].iter().map(|r| node * s * r).collect();
                let rate = blend(&v, node * s, &slopes[last]);
                self.pose(&self.shifted(&q, &shift)?, time + node * s)?;
                self.move_at(&rate, time + node * s)?;
                slopes.push(self.solve()?);
                loads.push(self.load()?);
                rates.push(self.untwisted(&shift, rate));
            }
            let mean = |parts: &[Vec<Real>]| -> Vec<Real> {
                (0..v.len())
                    .map(|i| {
                        s / 6.0
                            * (parts[0][i] + 2.0 * parts[1][i] + 2.0 * parts[2][i] + parts[3][i])
                    })
                    .collect()
            };
            let q1 = self.shifted(&q, &mean(&rates))?;
            let v1 = blend(&v, 1.0, &mean(&slopes));
            self.pose(&q1, time + s)?;
            self.move_at(&v1, time + s)?;
            let a1 = self.solve()?;
            let gap: Vec<Real> = slopes[3]
                .iter()
                .zip(&a1)
                .map(|(b, a)| s / 6.0 * (b - a))
                .collect();
            let error = self.energy(&gap, false).max(0.0).sqrt();
            let goal = floor + (limit - floor) * s / h;
            if error > goal
                || error.is_nan()
                || q1.iter().chain(&v1).any(|value| !value.is_finite())
            {
                stats.rejections += 1;
                s *= 0.5;
                continue;
            }
            stats.steps += 1;
            left = if s >= left { 0.0 } else { left - s };
            time += s;
            let push = (loads[0] + (loads[1] + loads[2]).scale(2.0) + loads[3]).scale(s / 6.0);
            let within = (loads[0].linear + loads[1].linear + loads[2].linear) * (s * s / 6.0);
            impulse = impulse + push;
            advance += (push.linear * left + within) / h;
            (q, v, a) = (q1, v1, a1);
            load = self.load()?;
            if left <= 0.0 {
                return Ok(Some(End {
                    q,
                    v,
                    impulse,
                    advance,
                }));
            }
            if error < goal / 16.0 {
                s *= 2.0;
            }
        }
        Ok(None)
    }

    /// Zeroes the rates of the axes that do not move and puts locked scalar and translation
    /// coordinates at their limit.
    fn rest_locked(&self, end: &mut End) -> Result<()> {
        let coords = self.model.joint_coord_offset.host()?;
        let dofs = self.model.joint_dof_offset.host()?;
        let lower = self.model.joint_limit_lower.host()?;
        let start = coords[self.joints.start] as usize;
        for link in &self.links {
            let c = coords[link.joint] as usize - start;
            let total = (dofs[link.joint + 1] - dofs[link.joint]) as usize;
            for k in (0..total).filter(|&k| k >= link.count || !link.active[k]) {
                end.v[link.dof + k] = 0.0;
                let turning = rotation_start(link.kind).is_some_and(|first| k >= first);
                if k < link.count && !turning && lower[self.first + link.dof + k].is_finite() {
                    end.q[c + k] = lower[self.first + link.dof + k];
                }
            }
        }
        Ok(())
    }

    /// Coordinates `q` moved by `shift`: scalars add, rotations turn by a rotation vector.
    fn shifted(&self, q: &[Real], shift: &[Real]) -> Result<Vec<Real>> {
        let coords = self.model.joint_coord_offset.host()?;
        let start = coords[self.joints.start] as usize;
        let mut moved = q.to_vec();
        for link in self.links.iter().filter(|link| link.count > 0) {
            let c = coords[link.joint] as usize - start;
            let turns = |k: usize| rotation_start(link.kind) == Some(k);
            let mut k = 0;
            while k < link.count {
                if turns(k) {
                    let turn = Quat::from_scaled_axis(Vec3::from_slice(&shift[link.dof + k..]));
                    let start = Quat::from_slice(&q[c + k..c + k + 4]);
                    moved[c + k..c + k + 4].copy_from_slice(&(turn * start).normalize().to_array());
                    break;
                }
                moved[c + k] += shift[link.dof + k];
                k += 1;
            }
        }
        Ok(moved)
    }

    /// Rates of the rotation vectors `shift` whose rotations turn at the angular rates in
    /// `rate`; scalar rates pass through.
    fn untwisted(&self, shift: &[Real], mut rate: Vec<Real>) -> Vec<Real> {
        for link in self.links.iter().filter(|link| link.count > 0) {
            if let Some(k) = rotation_start(link.kind) {
                let i = link.dof + k;
                let turn = Vec3::from_slice(&shift[i..]);
                let spin = Vec3::from_slice(&rate[i..]);
                let once = turn.cross(spin);
                let slope = spin - once * 0.5 + turn.cross(once) / 12.0;
                rate[i..i + 3].copy_from_slice(&slope.to_array());
            }
        }
        rate
    }
}

/// Whether a ball or free joint turns more than half a turn in `h` at `rates`, past which its
/// end rotation no longer tells its rates.
fn aliases(model: &Model, joints: std::ops::Range<usize>, rates: &[Real], h: Real) -> Result<bool> {
    let kinds = model.joint_type.host()?;
    let dofs = model.joint_dof_offset.host()?;
    let first = dofs[joints.start] as usize;
    Ok(joints
        .filter_map(|j| {
            rotation_start(joint_type_from_u32(kinds[j])).map(|r| dofs[j] as usize - first + r)
        })
        .any(|r| h * Vec3::from_slice(&rates[r..r + 3]).length() > std::f64::consts::PI))
}

/// First of a joint's three rotation rates, for joints with a rotation coordinate.
fn rotation_start(kind: JointType) -> Option<usize> {
    match kind {
        JointType::Ball => Some(0),
        kind if is_free(kind) => Some(3),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::BodyId;
    use crate::math::Transform;
    use crate::sim::{BodyParams, Contacts, ModelBuilder};
    use crate::{FeatherstoneSolver, Integrator, Solver};

    /// A floating root carrying one joint of every moving kind, in two branches.
    fn tree() -> Model {
        let mut b = ModelBuilder::new();
        let bodies: Vec<BodyId> = (0..6)
            .map(|i| {
                let size = 0.02 + 0.01 * i as Real;
                b.add_body(
                    BodyParams::new()
                        .with_mass(0.4 + 0.1 * i as Real)
                        .with_inertia(Mat3::from_diagonal(Vec3::new(size, 1.5 * size, 0.8 * size))),
                )
            })
            .collect();
        let out = Transform::new(Vec3::new(0.2, 0.1, -0.05), Quat::from_rotation_x(0.4));
        let back = Transform::from_translation(Vec3::new(-0.15, 0.02, 0.1));
        let axis = Vec3::new(0.2, 1.0, -0.4).normalize();
        b.add_joint_free(BodyId::NONE, bodies[0], out, back)
            .unwrap();
        b.add_joint_ball(bodies[0], bodies[1], out, back).unwrap();
        let hinge = b.add_joint_revolute(bodies[1], bodies[2], out, back, axis);
        b.set_joint_armature(hinge.unwrap(), &[0.03]).unwrap();
        b.add_joint_prismatic(bodies[0], bodies[3], out, back, axis)
            .unwrap();
        b.add_joint_d6(bodies[3], bodies[4], out, back).unwrap();
        b.add_joint_revolute(bodies[4], bodies[5], out, back, Vec3::X)
            .unwrap();
        b.build().unwrap()
    }

    fn moving(model: &Model, scale: Real) -> State {
        let mut state = model.state().unwrap();
        for (i, rate) in state.joint_qd.host_mut().unwrap().iter_mut().enumerate() {
            *rate = scale * (1.7 * i as Real + 0.3).sin();
        }
        state
    }

    fn advance(model: &Model, solver: &mut FeatherstoneSolver, h: Real, steps: usize) -> State {
        let mut state = moving(model, 3.0);
        let mut next = state.clone_host().unwrap();
        let (control, contacts) = (model.control(), Contacts::with_capacity(1));
        for _ in 0..steps {
            solver
                .step(model, &state, &control, &contacts, h, &mut next)
                .unwrap();
            std::mem::swap(&mut state, &mut next);
        }
        state
    }

    fn gap(a: &State, b: &State) -> Real {
        let far = |a: &[Real], b: &[Real]| {
            a.iter()
                .zip(b)
                .fold(0.0, |worst: Real, (a, b)| worst.max((a - b).abs()))
        };
        far(a.joint_q.host().unwrap(), b.joint_q.host().unwrap())
            .max(far(a.joint_qd.host().unwrap(), b.joint_qd.host().unwrap()))
    }

    #[test]
    fn refined_substeps_follow_every_joint_kind() {
        let model = tree();
        let h = 1.0 / 240.0;
        let mut fine = FeatherstoneSolver::new_cpu()
            .with_substeps(64)
            .with_integrator(Integrator::Rk4);
        let reference = advance(&model, &mut fine, h, 24);
        let mut refined = FeatherstoneSolver::new_cpu().with_refine_above(Some(0.5));
        let error = gap(&advance(&model, &mut refined, h, 24), &reference);
        let plain = gap(
            &advance(&model, &mut FeatherstoneSolver::new_cpu(), h, 24),
            &reference,
        );
        println!(
            "refined {error:e}, plain {plain:e}, {:?}",
            refined.refine_stats()
        );
        assert_eq!(refined.refine_stats().refined, 24);
        assert!(
            error < 1e-6 && error < 1e-3 * plain,
            "{error:e} of {plain:e}"
        );
    }

    /// `refine` holds each error it computes against the bound `trips` found.
    #[test]
    fn bound_covers_the_rate_error() {
        let model = tree();
        for (scale, h) in [(0.1, 1e-2), (3.0, 1e-3), (30.0, 1e-4)] {
            let mut solver = FeatherstoneSolver::new_cpu().with_refine_above(Some(1e-3));
            let mut state = moving(&model, scale);
            let mut next = state.clone_host().unwrap();
            for _ in 0..50 {
                solver
                    .step(
                        &model,
                        &state,
                        &model.control(),
                        &Contacts::with_capacity(1),
                        h,
                        &mut next,
                    )
                    .unwrap();
                std::mem::swap(&mut state, &mut next);
            }
            assert_eq!(solver.refine_stats().estimated, 50);
        }
    }
}
