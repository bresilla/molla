//! Actuator constants computed once per model (MuJoCo `mj_setConst` and `mj_setLengthRange`).
//!
//! `acc0` is the norm of the joint and body acceleration produced by a unit actuator
//! force in the initial configuration, `|M⁻¹ · moment|`; a muscle with a negative
//! `force` uses `scale / acc0` as its peak force.
//!
//! The length range is copied from the joint or tendon limits (`use_limit`), or found
//! by simulation: from the initial configuration, the actuator is pushed with the force
//! that gives an acceleration of `accel` (optionally capped at `max_force`), with the
//! velocity decayed by `exp(-dt / time_constant)` each step, for `total_time` seconds
//! in each direction. Gravity, contacts, joint damping, springs, effort limits and muscle
//! forces are off during the simulation; joint limits stay on. The extremes over the
//! last `interval` seconds form the range, and each side must vary by less than
//! `tolerance` of the range over that interval.

use molla_core::{Error, Result};
use molla_math::{Mat3, Real, Vec3};
use molla_sim::actuator::actuator_transmission;
use molla_sim::kinematics::joint_type;
use molla_sim::tendon::all_tendon_kinematics;
use molla_sim::{
    ActuatorBias, ActuatorGain, Contacts, GeneralActuator, GeneralizedForce, JointType, Model,
    PointKinematics, State, Transmission, eval_fk,
};

use crate::{FeatherstoneSolver, Solver, mass_matrix};

const MINVAL: Real = 1e-15;

/// Actuators whose length range is computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LengthRangeMode {
    /// None.
    None,
    /// Muscles only.
    Muscle,
    /// Every actuator.
    All,
}

/// Options of the length range computation (MuJoCo `compiler/lengthrange`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LengthRangeOptions {
    /// Actuators to compute.
    pub mode: LengthRangeMode,
    /// Keep a length range that already has low < high.
    pub use_existing: bool,
    /// Copy the limits of a limited joint or tendon transmission.
    pub use_limit: bool,
    /// Target acceleration of the push (in length units per second squared).
    pub accel: Real,
    /// Cap on the norm of the generalized push force; 0 means no cap.
    pub max_force: Real,
    /// Velocity decay time constant (s).
    pub time_constant: Real,
    /// Simulation timestep (s).
    pub timestep: Real,
    /// Simulated time per direction (s).
    pub total_time: Real,
    /// Final window over which the extremes are taken (s).
    pub interval: Real,
    /// Allowed variation over the window, relative to the range.
    pub tolerance: Real,
}

impl Default for LengthRangeOptions {
    /// MuJoCo defaults.
    fn default() -> Self {
        Self {
            mode: LengthRangeMode::Muscle,
            use_existing: true,
            use_limit: false,
            accel: 20.0,
            max_force: 0.0,
            time_constant: 1.0,
            timestep: 0.01,
            total_time: 10.0,
            interval: 2.0,
            tolerance: 0.05,
        }
    }
}

impl LengthRangeOptions {
    fn validate(&self) -> Result<()> {
        let positive = [
            self.accel,
            self.time_constant,
            self.timestep,
            self.total_time,
        ];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0))
            || !(self.max_force >= 0.0
                && self.interval > 0.0
                && self.interval <= self.total_time
                && self.tolerance > 0.0)
        {
            return Err(Error::Solver(
                "length range: accel, time constant, timestep, total time, interval and \
                 tolerance must be positive, interval at most the total time, max force >= 0"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Initial state with forward kinematics evaluated.
fn initial_state(model: &Model) -> Result<State> {
    let mut state = model.state()?;
    eval_fk(model, &mut state)?;
    Ok(state)
}

/// Transmission length and moment of `actuator` in `state`, with no contacts.
fn transmission(
    model: &Model,
    state: &State,
    actuator: &GeneralActuator,
) -> Result<(Real, GeneralizedForce)> {
    let kin = PointKinematics::new(model, state)?;
    let tendons = if matches!(actuator.transmission, Transmission::Tendon(_)) {
        all_tendon_kinematics(model, &kin)?
    } else {
        Vec::new()
    };
    let trn = actuator_transmission(&kin, actuator, &tendons, Some(&Contacts::with_capacity(0)))?;
    Ok((trn.length, trn.moment))
}

/// Solve `m x = b` for a symmetric positive semidefinite `m`; dofs with no inertia get 0.
fn solve_spd(m: &[Real], b: &[Real]) -> Vec<Real> {
    let n = b.len();
    let scale = (0..n).map(|i| m[i * n + i].abs()).fold(0.0, Real::max);
    let active: Vec<usize> = (0..n).filter(|&i| m[i * n + i] > 1e-12 * scale).collect();
    let k = active.len();
    let mut l = vec![0.0; k * k];
    for r in 0..k {
        for c in 0..=r {
            let mut s = m[active[r] * n + active[c]];
            for p in 0..c {
                s -= l[r * k + p] * l[c * k + p];
            }
            l[r * k + c] = if r == c {
                s.max(MINVAL).sqrt()
            } else {
                s / l[c * k + c]
            };
        }
    }
    let mut y: Vec<Real> = active.iter().map(|&i| b[i]).collect();
    for r in 0..k {
        for p in 0..r {
            y[r] -= l[r * k + p] * y[p];
        }
        y[r] /= l[r * k + r];
    }
    for r in (0..k).rev() {
        for p in r + 1..k {
            y[r] -= l[p * k + r] * y[p];
        }
        y[r] /= l[r * k + r];
    }
    let mut x = vec![0.0; n];
    for (&i, v) in active.iter().zip(y) {
        x[i] = v;
    }
    x
}

/// Norm of the acceleration produced by the generalized force `f` in `state`.
fn acceleration_norm(model: &Model, state: &State, f: &GeneralizedForce) -> Result<Real> {
    let mut sum = 0.0;
    let dof = model.joint_dof_offset.host()?;
    let articulations: Vec<(usize, usize)> = if model.articulation_count == 0 {
        vec![(0, model.joint_dof_total)]
    } else {
        let starts = model.articulation_start.host()?;
        starts
            .windows(2)
            .map(|w| (dof[w[0] as usize] as usize, dof[w[1] as usize] as usize))
            .collect()
    };
    for (a, &(lo, hi)) in articulations.iter().enumerate() {
        let tau = &f.joint[lo..hi];
        if tau.iter().all(|t| *t == 0.0) {
            continue;
        }
        let m = mass_matrix(model, state, a)?;
        if m.len() != tau.len() * tau.len() {
            return Err(Error::Solver(
                "actuator constants: mass matrix does not match the articulation dofs".into(),
            ));
        }
        sum += solve_spd(&m, tau).iter().map(|x| x * x).sum::<Real>();
    }
    let mass = model.body_mass.host()?;
    let inertia = model.body_inertia.host()?;
    let body_q = state.body_q.host()?;
    for (b, w) in f.body.iter().enumerate() {
        if w.linear == Vec3::ZERO && w.angular == Vec3::ZERO || mass[b] <= 0.0 {
            continue;
        }
        let r = Mat3::from_quat(body_q[b].rotation);
        let alpha = r * (inertia[b].inverse() * (r.transpose() * w.angular));
        sum += (w.linear / mass[b]).length_squared() + alpha.length_squared();
    }
    Ok(sum.sqrt())
}

/// `acc0` of `actuator`: acceleration norm of a unit actuator force in the initial configuration.
pub fn actuator_acc0(model: &Model, actuator: &GeneralActuator) -> Result<Real> {
    actuator.validate(model)?;
    let state = initial_state(model)?;
    let (_, moment) = transmission(model, &state, actuator)?;
    acceleration_norm(model, &state, &moment)
}

/// Limits of a limited 1-dof joint or tendon transmission, as actuator lengths.
fn limit_range(model: &Model, actuator: &GeneralActuator) -> Result<Option<[Real; 2]>> {
    let range = match actuator.transmission {
        Transmission::Joint(j) | Transmission::JointInParent(j) => {
            if !matches!(
                joint_type(model, j.index())?,
                JointType::Revolute | JointType::Prismatic
            ) {
                return Ok(None);
            }
            let d = model.joint_dof_offset.host()?[j.index()] as usize;
            let lo = model.joint_limit_lower.host()?[d];
            let hi = model.joint_limit_upper.host()?[d];
            if !(lo.is_finite() && hi.is_finite() && lo < hi) {
                return Ok(None);
            }
            let g = actuator.gear[0];
            [g * lo, g * hi]
        }
        Transmission::Tendon(t) => match model.tendon(t)?.properties().range {
            Some([lo, hi]) if lo < hi => [actuator.gear[0] * lo, actuator.gear[0] * hi],
            _ => return Ok(None),
        },
        _ => return Ok(None),
    };
    Ok(Some([range[0].min(range[1]), range[0].max(range[1])]))
}

/// Model fields switched off while the length range is simulated.
struct Quiet {
    gravity: Vec<Vec3>,
    friction: Vec<Real>,
    effort: Vec<Real>,
    cable: [Vec<Real>; 4],
    muscle_force: Vec<Real>,
}

impl Quiet {
    fn silence(model: &mut Model) -> Result<Self> {
        fn take(buffer: &mut molla_storage::Buffer<Real>, value: Real) -> Result<Vec<Real>> {
            let saved = buffer.host()?.to_vec();
            buffer.host_mut()?.fill(value);
            Ok(saved)
        }
        let gravity = model.gravity.host()?.to_vec();
        model.gravity.host_mut()?.fill(Vec3::ZERO);
        Ok(Self {
            gravity,
            friction: take(&mut model.joint_friction, 0.0)?,
            effort: take(&mut model.joint_effort_limit, Real::INFINITY)?,
            cable: [
                take(&mut model.joint_cable_stiffness_linear, 0.0)?,
                take(&mut model.joint_cable_stiffness_bend, 0.0)?,
                take(&mut model.joint_cable_damping_linear, 0.0)?,
                take(&mut model.joint_cable_damping_bend, 0.0)?,
            ],
            muscle_force: take(&mut model.muscle_f_max, 0.0)?,
        })
    }

    fn restore(self, model: &mut Model) -> Result<()> {
        model.gravity.host_mut()?.copy_from_slice(&self.gravity);
        model
            .joint_friction
            .host_mut()?
            .copy_from_slice(&self.friction);
        model
            .joint_effort_limit
            .host_mut()?
            .copy_from_slice(&self.effort);
        let [a, b, c, d] = &self.cable;
        model
            .joint_cable_stiffness_linear
            .host_mut()?
            .copy_from_slice(a);
        model
            .joint_cable_stiffness_bend
            .host_mut()?
            .copy_from_slice(b);
        model
            .joint_cable_damping_linear
            .host_mut()?
            .copy_from_slice(c);
        model
            .joint_cable_damping_bend
            .host_mut()?
            .copy_from_slice(d);
        model
            .muscle_f_max
            .host_mut()?
            .copy_from_slice(&self.muscle_force);
        Ok(())
    }
}

/// Lowest and highest actuator length over the final window of one push direction.
fn push(
    model: &Model,
    actuator: &GeneralActuator,
    sign: Real,
    opt: &LengthRangeOptions,
) -> Result<[Real; 2]> {
    let mut solver = FeatherstoneSolver::new_cpu();
    let mut state = initial_state(model)?;
    let mut next = model.state()?;
    let mut control = model.control();
    let contacts = Contacts::with_capacity(0);
    let decay = (-opt.timestep / opt.time_constant.max(0.01)).exp();
    let steps = (opt.total_time / opt.timestep - 1e-9).ceil() as usize;
    let mut seen = [Real::INFINITY, Real::NEG_INFINITY];
    for step in 0..steps {
        for v in state.joint_qd.host_mut()? {
            *v *= decay;
        }
        let (length, mut force) = transmission(model, &state, actuator)?;
        if force
            .body
            .iter()
            .any(|w| w.linear != Vec3::ZERO || w.angular != Vec3::ZERO)
        {
            return Err(Error::Solver(format!(
                "actuator '{}': the length range simulation needs articulated bodies",
                actuator.name
            )));
        }
        let norm = acceleration_norm(model, &state, &force)?;
        force.scale(sign * opt.accel / norm.max(MINVAL));
        let size = force.joint.iter().map(|f| f * f).sum::<Real>().sqrt();
        if opt.max_force > 0.0 && size > opt.max_force {
            force.scale(opt.max_force / size);
        }
        control
            .joint_force
            .host_mut()?
            .copy_from_slice(&force.joint);
        solver.step(model, &state, &control, &contacts, opt.timestep, &mut next)?;
        std::mem::swap(&mut state, &mut next);
        if !length.is_finite() || state.joint_q.host()?.iter().any(|q| !q.is_finite()) {
            return Err(Error::Solver(format!(
                "actuator '{}': unstable length range simulation",
                actuator.name
            )));
        }
        if (step + 1) as Real * opt.timestep > opt.total_time - opt.interval {
            seen = [seen[0].min(length), seen[1].max(length)];
        }
    }
    Ok(seen)
}

/// Length range of `actuator`: its transmission limits with `use_limit`, otherwise simulated.
///
/// `model` is changed during the simulation and restored before returning; call this
/// before uploading the model to a device.
pub fn actuator_length_range(
    model: &mut Model,
    actuator: &GeneralActuator,
    opt: &LengthRangeOptions,
) -> Result<[Real; 2]> {
    opt.validate()?;
    actuator.validate(model)?;
    if opt.use_limit
        && let Some(range) = limit_range(model, actuator)?
    {
        return Ok(range);
    }
    let quiet = Quiet::silence(model)?;
    let low = push(model, actuator, -1.0, opt);
    let high = push(model, actuator, 1.0, opt);
    quiet.restore(model)?;
    let (low, high) = (low?, high?);
    let range = [low[0], high[1]];
    let span = range[1] - range[0];
    if !(span > 0.0) {
        return Err(Error::Solver(format!(
            "actuator '{}': invalid length range ({}, {})",
            actuator.name, range[0], range[1]
        )));
    }
    for side in [low, high] {
        if side[1] - side[0] > opt.tolerance * span {
            return Err(Error::Solver(format!(
                "actuator '{}': length range did not converge: window ({}, {}), range ({}, {})",
                actuator.name, side[0], side[1], range[0], range[1]
            )));
        }
    }
    Ok(range)
}

fn needs_range(actuator: &GeneralActuator, opt: &LengthRangeOptions) -> bool {
    let muscle = matches!(actuator.gain, ActuatorGain::Muscle(_))
        || matches!(actuator.bias, ActuatorBias::Muscle(_));
    let wanted = match opt.mode {
        LengthRangeMode::None => false,
        LengthRangeMode::Muscle => muscle,
        LengthRangeMode::All => true,
    };
    let existing = actuator.length_range[0] < actuator.length_range[1];
    wanted && !(opt.use_existing && existing)
}

/// Set `acc0` and, as `opt` selects, the length range of every actuator in `actuators`.
pub fn set_actuator_constants(
    model: &mut Model,
    actuators: &mut [GeneralActuator],
    opt: &LengthRangeOptions,
) -> Result<()> {
    for actuator in actuators.iter_mut() {
        actuator.acc0 = actuator_acc0(model, actuator)?;
        if needs_range(actuator, opt) {
            actuator.length_range = actuator_length_range(model, actuator, opt)?;
        }
    }
    Ok(())
}

/// [`set_actuator_constants`] for the actuators compiled into `model`.
pub fn compile_actuator_constants(model: &mut Model, opt: &LengthRangeOptions) -> Result<()> {
    let mut actuators = model.actuators().to_vec();
    set_actuator_constants(model, &mut actuators, opt)?;
    model.actuators_mut().clone_from_slice(&actuators);
    Ok(())
}
