use super::activation::ActiveSet;
use super::carry::Carried;
use super::symplectic::exponential_positions;
use super::{JointEffort, apply_joint_equalities, clamp_joint_pos, clamp_or_passthrough};
use super::{cpu_euler_step, integration, joint_type_from_u32};
use crate::core::Result;
use crate::joint_mass::MassSeed;
use crate::math::{Real, Vec3};
use crate::penalty_contact::ContactForce;
use crate::sim::{
    BodyFlags, Contacts, Control, JointType, Model, State, eval_body_velocities, eval_fk,
};

/// Stage weights of the classic Runge-Kutta tableau.
const WEIGHTS: [Real; 4] = [1.0, 2.0, 2.0, 1.0];
/// Offsets of stages two to four as fractions of the step.
const NODES: [Real; 3] = [0.5, 0.5, 1.0];

/// Inputs shared by the four stage evaluations of one step.
pub(super) struct Stages<'a, 'm> {
    pub(super) model: &'m Model,
    pub(super) control: &'a Control,
    pub(super) contacts: &'a Contacts,
    pub(super) dt: Real,
    pub(super) stable_motor_feedback: bool,
    pub(super) rigorous_distance: bool,
    pub(super) activation: Option<&'a ActiveSet>,
    pub(super) defer_constraints: bool,
}

impl<'m> Stages<'_, 'm> {
    /// One Euler step of length `dt` from `input`.
    pub(super) fn evaluate(
        &self,
        input: &State,
        output: &mut State,
        readings: &mut Vec<ContactForce>,
        efforts: &mut Vec<JointEffort>,
        seed: &mut MassSeed<'m>,
    ) -> Result<()> {
        cpu_euler_step(
            self.model,
            input,
            self.control,
            self.contacts,
            self.dt,
            output,
            self.stable_motor_feedback,
            self.rigorous_distance,
            readings,
            efforts,
            self.activation,
            seed,
            self.defer_constraints,
            &mut crate::rigid_rows::RowSolveStats::default(),
            None,
            None,
        )
    }

    /// Coordinates reached from `q` moving at `rate` for `dt`.
    pub(super) fn positions(&self, q: &[Real], rate: &[Real], dt: Real) -> Result<Vec<Real>> {
        let mut next = q.to_vec();
        let mut unused = rate.to_vec();
        integration::integrate(
            self.model,
            0..self.model.joint_count,
            q,
            rate,
            &vec![0.0; rate.len()],
            dt,
            self.rigorous_distance,
            true,
            false,
            &mut next,
            &mut unused,
        )?;
        Ok(next)
    }

    /// Joints the Euler step advances.
    pub(super) fn advancing(&self) -> Result<Vec<bool>> {
        let model = self.model;
        let enabled = model.joint_enabled.host()?;
        let children = model.joint_child.host()?;
        let flags = model.body_flags.host()?;
        Ok((0..model.joint_count)
            .map(|j| {
                enabled[j] != 0
                    && flags[children[j] as usize] & BodyFlags::IMMOVABLE == 0
                    && self.activation.is_none_or(|active| active.joints[j])
            })
            .collect())
    }

    /// First rate of every advancing ball or free-like rotation with three unlocked axes.
    fn turns(&self, advancing: &[bool]) -> Result<Vec<usize>> {
        let model = self.model;
        let kinds = model.joint_type.host()?;
        let dofs = model.joint_dof_offset.host()?;
        let lower = model.joint_limit_lower.host()?;
        let upper = model.joint_limit_upper.host()?;
        let locked = |k: usize| {
            lower[k].is_finite() && upper[k].is_finite() && (upper[k] - lower[k]).abs() < 1e-12
        };
        Ok((0..model.joint_count)
            .filter(|&j| advancing[j])
            .filter_map(|j| match joint_type_from_u32(kinds[j]) {
                JointType::Ball => Some(dofs[j] as usize),
                JointType::Free | JointType::D6 | JointType::Distance => Some(dofs[j] as usize + 3),
                _ => None,
            })
            .filter(|&d| !(d..d + 3).any(locked))
            .collect())
    }

    /// Caps joint rates and projects scalar coordinates into their limits.
    pub(super) fn bound(&self, advancing: &[bool], q: &mut [Real], qd: &mut [Real]) -> Result<()> {
        let model = self.model;
        let kinds = model.joint_type.host()?;
        let coords = model.joint_coord_offset.host()?;
        let dofs = model.joint_dof_offset.host()?;
        let lower = model.joint_limit_lower.host()?;
        let upper = model.joint_limit_upper.host()?;
        let caps = model.joint_velocity_limit.host()?;
        for j in (0..model.joint_count).filter(|&j| advancing[j]) {
            let (c, d) = (coords[j] as usize, dofs[j] as usize);
            for k in d..dofs[j + 1] as usize {
                qd[k] = clamp_or_passthrough(qd[k], caps[k]);
            }
            if matches!(
                joint_type_from_u32(kinds[j]),
                JointType::Revolute | JointType::Prismatic
            ) {
                let (place, rate) = clamp_joint_pos(q[c], qd[d], lower[d], upper[d]);
                q[c] = place;
                if (upper[d] - lower[d]).abs() < 1e-12 {
                    qd[d] = rate;
                }
            }
        }
        Ok(())
    }

    /// Stops the scalar rates `qd` that would carry `q` out of its limits
    /// within the step, by impulses on the whole articulation at pose `q`.
    fn stop(&self, input: &State, advancing: &[bool], q: &[Real], qd: &mut [Real]) -> Result<()> {
        let model = self.model;
        let kinds = model.joint_type.host()?;
        let coords = model.joint_coord_offset.host()?;
        let dofs = model.joint_dof_offset.host()?;
        let lower = model.joint_limit_lower.host()?;
        let upper = model.joint_limit_upper.host()?;
        let starts = model.articulation_start.host()?;
        let leaves = |j: usize| {
            let (c, d) = (coords[j] as usize, dofs[j] as usize);
            advancing[j]
                && matches!(
                    joint_type_from_u32(kinds[j]),
                    JointType::Revolute | JointType::Prismatic
                )
                && (q[c] + self.dt * qd[d] < lower[d] || q[c] + self.dt * qd[d] > upper[d])
        };
        let stopped: Vec<(usize, std::ops::Range<usize>)> = (0..model.articulation_count.max(1))
            .map(|art| {
                let joints = if model.articulation_count == 0 {
                    0..model.joint_count
                } else {
                    starts[art] as usize..starts[art + 1] as usize
                };
                (art, joints)
            })
            .filter(|(_, joints)| joints.clone().any(leaves))
            .collect();
        if stopped.is_empty() {
            return Ok(());
        }
        let mut end = input.clone_host()?;
        end.joint_q.host_mut()?.copy_from_slice(q);
        end.joint_qd.host_mut()?.copy_from_slice(qd);
        eval_fk(model, &mut end)?;
        let mut mass = crate::joint_mass::JointMass::new(model, &end);
        let mut change = vec![0.0; qd.len()];
        for (art, _) in stopped {
            crate::joint_limits::react_scalar_stops(
                model,
                &end,
                art,
                &mut change,
                self.dt,
                self.rigorous_distance,
                &mut mass,
            )?;
        }
        for (rate, change) in qd.iter_mut().zip(change) {
            *rate += self.dt * change;
        }
        Ok(())
    }
}

/// Adds `factor` times the commutator `a × b` of two angular velocities to `rates`, for the
/// rotations that start at `turns`.
fn commute(rates: &mut [Real], turns: &[usize], a: &[Real], b: &[Real], factor: Real) {
    let at = |v: &[Real], d: usize| Vec3::new(v[d], v[d + 1], v[d + 2]);
    for &d in turns {
        let change = at(a, d).cross(at(b, d)) * factor;
        for k in 0..3 {
            rates[d + k] += change[k];
        }
    }
}

/// One stage of an RK4 step: its coordinates, rates, acceleration and weight.
#[derive(Clone, Debug, Default)]
pub(crate) struct Stage {
    /// Coordinates the stage is evaluated at.
    pub(crate) q: Vec<Real>,
    /// Rates the stage is evaluated at.
    pub(crate) qd: Vec<Real>,
    /// Rate change per unit time of the stage's Euler step.
    pub(crate) acceleration: Vec<Real>,
    /// Weight of the stage in the classic tableau.
    pub(crate) weight: Real,
    /// Share of the stage's acceleration in the step's mean rate, per unit step.
    pub(crate) drift: Real,
}

/// The stages of a step and the rates they lead to: the four stages of an RK4
/// step, or the one bias-free stage at zero rates of an implicit gyroscopic step.
#[derive(Clone, Debug, Default)]
pub(crate) struct Trace {
    /// The four RK4 stages in tableau order, or the implicit step's one stage.
    pub(crate) stages: Vec<Stage>,
    /// Rates of the RK4 output after its bounds and equalities, or of the
    /// implicit solve before the step's stops and contacts.
    pub(crate) rates: Vec<Real>,
}

/// One classic fourth-order Runge-Kutta step. A stage's acceleration is the
/// rate change of an Euler step of length `dt` from the stage state; the
/// coordinates of every stage and of the result advance from the start.
/// Rotations advance by the exponential map, with the two commutators of
/// angular velocities that keep them fourth order (Runge-Kutta-Munthe-Kaas).
/// The contacts of a later stage move with their bodies and keep their normals.
/// `recorded`, when given, receives the four stages and the rates the step ends at.
pub(super) fn step<'m>(
    stages: &Stages<'_, 'm>,
    state_in: &State,
    state_out: &mut State,
    contact_forces: &mut Vec<ContactForce>,
    efforts: &mut Vec<JointEffort>,
    mass_seed: &mut MassSeed<'m>,
    mut recorded: Option<&mut Trace>,
) -> Result<()> {
    let model = stages.model;
    let dt = stages.dt;
    if let Some(recorded) = recorded.as_deref_mut() {
        recorded.stages.clear();
        recorded.rates.clear();
    }
    stages.evaluate(state_in, state_out, contact_forces, efforts, mass_seed)?;
    if model.joint_count == 0 {
        return Ok(());
    }
    let active_joints = stages.activation.map(|active| active.joints.as_slice());
    let advancing = stages.advancing()?;
    let turns = stages.turns(&advancing)?;
    let mut q0 = state_in.joint_q.host()?.to_vec();
    let mut v0 = state_in.joint_qd.host()?.to_vec();
    apply_joint_equalities(model, &mut q0, &mut v0, active_joints)?;

    let mut slope = accelerations(state_out.joint_qd.host()?, &v0, dt);
    if let Some(recorded) = recorded.as_deref_mut() {
        recorded.stages.push(Stage {
            q: q0.clone(),
            qd: v0.clone(),
            acceleration: slope.clone(),
            weight: WEIGHTS[0],
            drift: drift(0),
        });
    }
    let mut acceleration_sum: Vec<Real> = slope.iter().map(|a| WEIGHTS[0] * a).collect();
    let mut rate_sum: Vec<Real> = v0.iter().map(|v| WEIGHTS[0] * v).collect();
    let mut readings = Readings::start(contact_forces, efforts);
    let mut stage = state_in.clone_host()?;
    let mut carried = if stages.contacts.count > 0 && !stages.defer_constraints {
        stage.joint_q.host_mut()?.copy_from_slice(&q0);
        eval_fk(model, &mut stage)?;
        Some(Carried::new(model, stages.contacts, &stage)?)
    } else {
        None
    };
    let mut output = state_in.clone_host()?;
    let mut stage_forces = Vec::new();
    let mut stage_efforts = Vec::new();
    let mut previous = v0.clone();
    for (k, (node, &weight)) in NODES.into_iter().zip(&WEIGHTS[1..]).enumerate() {
        let mut moving = previous.clone();
        if k == 1 {
            commute(&mut moving, &turns, &v0, &previous, -0.25 * dt);
        }
        let q = exponential_positions(stages, &advancing, &q0, &moving, node * dt)?;
        let rate: Vec<Real> = v0
            .iter()
            .zip(&slope)
            .map(|(v, a)| v + node * dt * a)
            .collect();
        stage.joint_q.host_mut()?.copy_from_slice(&q);
        stage.joint_qd.host_mut()?.copy_from_slice(&rate);
        let contacts = match carried.as_mut() {
            Some(carried) => {
                eval_fk(model, &mut stage)?;
                carried.at(&stage)?
            }
            None => stages.contacts,
        };
        Stages {
            contacts,
            ..*stages
        }
        .evaluate(
            &stage,
            &mut output,
            &mut stage_forces,
            &mut stage_efforts,
            &mut MassSeed::new(model),
        )?;
        slope = accelerations(output.joint_qd.host()?, &rate, dt);
        if let Some(recorded) = recorded.as_deref_mut() {
            recorded.stages.push(Stage {
                q: q.clone(),
                qd: rate.clone(),
                acceleration: slope.clone(),
                weight,
                drift: drift(recorded.stages.len()),
            });
        }
        for (sum, a) in acceleration_sum.iter_mut().zip(&slope) {
            *sum += weight * a;
        }
        for (sum, v) in rate_sum.iter_mut().zip(&rate) {
            *sum += weight * v;
        }
        readings.add(&stage_forces, &stage_efforts, weight);
        previous = rate;
    }

    let total: Real = WEIGHTS.iter().sum();
    let mut mean_rate: Vec<Real> = rate_sum.iter().map(|v| v / total).collect();
    commute(&mut mean_rate, &turns, &v0, &previous, -dt / 12.0);
    let mut q = exponential_positions(stages, &advancing, &q0, &mean_rate, dt)?;
    let mut qd: Vec<Real> = v0
        .iter()
        .zip(&acceleration_sum)
        .map(|(v, a)| v + dt * a / total)
        .collect();
    keep_euler(model, &advancing, state_out, &mut q, &mut qd)?;
    if !stages.defer_constraints {
        stages.bound(&advancing, &mut q, &mut qd)?;
        stages.stop(state_in, &advancing, &q, &mut qd)?;
    }
    apply_joint_equalities(model, &mut q, &mut qd, active_joints)?;
    state_out.joint_q.host_mut()?.copy_from_slice(&q);
    state_out.joint_qd.host_mut()?.copy_from_slice(&qd);
    if !stages.defer_constraints {
        eval_fk(model, state_out)?;
        eval_body_velocities(model, state_out)?;
    }
    if let Some(active) = stages.activation {
        active.restore(model, state_in, state_out)?;
    }
    if let Some(recorded) = recorded {
        recorded.rates = state_out.joint_qd.host()?.to_vec();
    }
    readings.finish(total, contact_forces, efforts);
    Ok(())
}

fn accelerations(output: &[Real], input: &[Real], dt: Real) -> Vec<Real> {
    output
        .iter()
        .zip(input)
        .map(|(o, i)| (o - i) / dt)
        .collect()
}

/// Share of stage `stage`'s acceleration in the step's mean rate: the next
/// stage's rate carries it at the next node, weighted by the next stage.
fn drift(stage: usize) -> Real {
    let total: Real = WEIGHTS.iter().sum();
    NODES
        .get(stage)
        .map_or(0.0, |node| WEIGHTS[stage + 1] * node / total)
}

/// Copies the Euler result into the joints RK4 does not advance.
pub(super) fn keep_euler(
    model: &Model,
    advancing: &[bool],
    euler: &State,
    q: &mut [Real],
    qd: &mut [Real],
) -> Result<()> {
    let coords = model.joint_coord_offset.host()?;
    let dofs = model.joint_dof_offset.host()?;
    let euler_q = euler.joint_q.host()?;
    let euler_qd = euler.joint_qd.host()?;
    for j in (0..model.joint_count).filter(|&j| !advancing[j]) {
        let c = coords[j] as usize..coords[j + 1] as usize;
        let d = dofs[j] as usize..dofs[j + 1] as usize;
        q[c.clone()].copy_from_slice(&euler_q[c]);
        qd[d.clone()].copy_from_slice(&euler_qd[d]);
    }
    Ok(())
}

/// Weighted sums of the stage contact readings (by index) and joint efforts.
struct Readings {
    forces: Vec<ContactForce>,
    efforts: Vec<JointEffort>,
}

impl Readings {
    fn start(forces: &[ContactForce], efforts: &[JointEffort]) -> Self {
        let mut sum = Self {
            forces: forces.to_vec(),
            efforts: vec![JointEffort::default(); efforts.len()],
        };
        for reading in &mut sum.forces {
            reading.normal_force = 0.0;
            reading.force_on_b = crate::math::Vec3::ZERO;
            reading.tangent_impulse = crate::math::Vec3::ZERO;
        }
        sum.add(forces, efforts, WEIGHTS[0]);
        sum
    }

    fn add(&mut self, forces: &[ContactForce], efforts: &[JointEffort], weight: Real) {
        for (sum, reading) in self.forces.iter_mut().zip(forces) {
            sum.normal_force += weight * reading.normal_force;
            sum.force_on_b += reading.force_on_b * weight;
            sum.tangent_impulse += reading.tangent_impulse * weight;
            sum.acted |= reading.acted;
        }
        for (sum, effort) in self.efforts.iter_mut().zip(efforts) {
            sum.drive += weight * effort.drive;
            sum.brake += weight * effort.brake;
            sum.drive_gain += weight * effort.drive_gain;
            sum.brake_gain += weight * effort.brake_gain;
            sum.drive_law = effort.drive_law;
            sum.brake_law = effort.brake_law;
        }
    }

    fn finish(self, total: Real, forces: &mut Vec<ContactForce>, efforts: &mut Vec<JointEffort>) {
        *forces = self.forces;
        *efforts = self.efforts;
        for reading in forces.iter_mut() {
            reading.normal_force /= total;
            reading.force_on_b /= total;
            reading.tangent_impulse /= total;
        }
        for effort in efforts.iter_mut() {
            effort.drive /= total;
            effort.brake /= total;
            effort.drive_gain /= total;
            effort.brake_gain /= total;
        }
    }
}
