//! General actuators (MuJoCo `actuator/general` and its shortcuts).
//!
//! An actuator maps a scalar control through activation dynamics, a gain
//! and a bias to a scalar force `f = gain · input + bias`, and through a
//! transmission to generalized forces `momentᵀ f`. The transmission also
//! defines the actuator length and velocity read by the gain and bias.
//!
//! Evaluation order follows MuJoCo `mj_fwdActuation` and `mj_Euler`: the
//! control is clamped to `ctrl_range` and delayed by `delay` evaluations, the
//! activation rate is computed, the force uses the current activation (or the
//! next one with `act_early`) and is clamped to `force_range` and then to the
//! state-dependent `limit`, and the activation is integrated over the step
//! (exactly for `FilterExact`) and clamped to `act_range`.
//!
//! Muscles read the actuator length range, and a muscle with a negative
//! `force` has a peak force of `scale / acc0`. Both constants are computed by
//! `molla_solvers::set_actuator_constants` (MuJoCo `mj_setConst` and
//! `mj_setLengthRange`) or set by hand.

use molla_core::{BodyId, Error, JointId, Result, ShapeId, SiteId, TendonId};
use molla_math::{Mat3, Quat, Real, SpatialVector, Vec3};
use std::collections::VecDeque;

use crate::kinematics::{GeneralizedForce, PointKinematics, joint_type_from_u32, rotvec};
use crate::tendon::TendonKinematics;
use crate::{Contacts, Control, JointType, Model, ModelBuilder, State};

const MINVAL: Real = 1e-15;

/// Where the actuator force acts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Transmission {
    /// Joint dofs; the gear is expressed in the child frame for ball and free joints.
    Joint(JointId),
    /// Joint dofs; the gear is expressed in the parent frame for ball and free joints.
    JointInParent(JointId),
    /// Slider-crank: a rod of `rod_length` from `crank_site` to a slider moving along
    /// the local Z axis of `slider_site`.
    SliderCrank {
        /// Crank pin site.
        crank_site: SiteId,
        /// Slider site; its local Z axis is the slider direction.
        slider_site: SiteId,
        /// Connecting rod length (m).
        rod_length: Real,
    },
    /// Tendon length.
    Tendon(TendonId),
    /// Wrench at a site, or site motion relative to a reference site.
    Site {
        /// Site the wrench acts at.
        site: SiteId,
        /// Reference frame; `None` gives a pure wrench with zero length.
        ref_site: Option<SiteId>,
    },
    /// Attraction along the normals of contacts touching a body (adhesion).
    Body(BodyId),
}

/// Activation dynamics: how the internal activation follows the control.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActuatorDynamics {
    /// Stateless: the force reads the control directly.
    None,
    /// `ȧ = u`.
    Integrator,
    /// `ȧ = (u − a) / tau`, integrated with Euler.
    Filter {
        /// Time constant (s).
        tau: Real,
    },
    /// `ȧ = (u − a) / tau`, integrated exactly.
    FilterExact {
        /// Time constant (s).
        tau: Real,
    },
    /// Millard et al. (2013) muscle activation with optional smooth switching.
    Muscle {
        /// Activation time constant (s).
        tau_act: Real,
        /// Deactivation time constant (s).
        tau_deact: Real,
        /// Width of the smooth switch between both time constants.
        tau_smooth: Real,
    },
    /// `ȧ = u − length`: integrated position error of a PID servo, clamped to `±imax`.
    /// The force reads the control and adds `ki · a`.
    IntegralError {
        /// Integral gain.
        ki: Real,
        /// Bound on the integrated error.
        imax: Real,
    },
}

impl ActuatorDynamics {
    /// True when the actuator carries an activation state.
    #[must_use]
    pub fn is_stateful(&self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Shape of the MuJoCo muscle force-length-velocity curves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuscleCurve {
    /// Operating range of normalized length `[low, high]`.
    pub range: [Real; 2],
    /// Peak active force (N); a negative value means `scale / acc0`.
    pub force: Real,
    /// Peak force times `acc0`, used when `force` is negative.
    pub scale: Real,
    /// Lower normalized length where the active force vanishes.
    pub lmin: Real,
    /// Upper normalized length where the active force vanishes.
    pub lmax: Real,
    /// Shortening velocity at which the force vanishes (lengths per second).
    pub vmax: Real,
    /// Passive force at `lmax`, relative to the peak force.
    pub fpmax: Real,
    /// Active force at saturating lengthening velocity, relative to the peak force.
    pub fvmax: Real,
}

impl Default for MuscleCurve {
    /// MuJoCo defaults: the peak force is `200 / acc0`.
    fn default() -> Self {
        Self {
            range: [0.75, 1.05],
            force: -1.0,
            scale: 200.0,
            lmin: 0.5,
            lmax: 1.6,
            vmax: 1.5,
            fpmax: 1.3,
            fvmax: 1.2,
        }
    }
}

impl MuscleCurve {
    /// MuJoCo defaults with a peak force of `force`.
    #[must_use]
    pub fn with_force(force: Real) -> Self {
        Self {
            force,
            ..Self::default()
        }
    }

    /// Curve with the peak force resolved for an actuator with `acc0`.
    #[must_use]
    pub fn resolved(&self, acc0: Real) -> Self {
        let force = if self.force < 0.0 {
            self.scale / acc0.max(MINVAL)
        } else {
            self.force
        };
        Self { force, ..*self }
    }

    fn optimum_length(&self, length_range: [Real; 2]) -> Real {
        (length_range[1] - length_range[0]) / (self.range[1] - self.range[0]).max(MINVAL)
    }

    fn normalized(&self, length: Real, length_range: [Real; 2]) -> Real {
        self.range[0] + (length - length_range[0]) / self.optimum_length(length_range).max(MINVAL)
    }
}

/// Active force-length curve of the muscle (`mju_muscleGainLength`).
#[must_use]
pub fn muscle_gain_length(length: Real, lmin: Real, lmax: Real) -> Real {
    if !(lmin <= length && length <= lmax) {
        return 0.0;
    }
    let a = 0.5 * (lmin + 1.0);
    let b = 0.5 * (1.0 + lmax);
    if length <= a {
        let x = (length - lmin) / (a - lmin).max(MINVAL);
        0.5 * x * x
    } else if length <= 1.0 {
        let x = (1.0 - length) / (1.0 - a).max(MINVAL);
        1.0 - 0.5 * x * x
    } else if length <= b {
        let x = (length - 1.0) / (b - 1.0).max(MINVAL);
        1.0 - 0.5 * x * x
    } else {
        let x = (lmax - length) / (lmax - b).max(MINVAL);
        0.5 * x * x
    }
}

/// Active muscle gain (`mju_muscleGain`); negative values pull.
#[must_use]
pub fn muscle_gain(
    curve: &MuscleCurve,
    length: Real,
    velocity: Real,
    length_range: [Real; 2],
) -> Real {
    let l0 = curve.optimum_length(length_range);
    let l = curve.normalized(length, length_range);
    let v = velocity / (l0 * curve.vmax).max(MINVAL);
    let fl = muscle_gain_length(l, curve.lmin, curve.lmax);
    let y = curve.fvmax - 1.0;
    let fv = if v <= -1.0 {
        0.0
    } else if v <= 0.0 {
        (v + 1.0) * (v + 1.0)
    } else if v <= y {
        curve.fvmax - (y - v) * (y - v) / y.max(MINVAL)
    } else {
        curve.fvmax
    };
    -curve.force * fl * fv
}

/// Passive muscle force (`mju_muscleBias`); negative values pull.
#[must_use]
pub fn muscle_bias(curve: &MuscleCurve, length: Real, length_range: [Real; 2]) -> Real {
    let l = curve.normalized(length, length_range);
    let b = 0.5 * (1.0 + curve.lmax);
    if l <= 1.0 {
        0.0
    } else if l <= b {
        let x = (l - 1.0) / (b - 1.0).max(MINVAL);
        -curve.force * curve.fpmax * 0.5 * x * x
    } else {
        let x = (l - b) / (b - 1.0).max(MINVAL);
        -curve.force * curve.fpmax * (0.5 + x)
    }
}

/// Muscle activation rate (`mju_muscleDynamics`).
#[must_use]
pub fn muscle_activation_rate(
    ctrl: Real,
    act: Real,
    tau_act: Real,
    tau_deact: Real,
    tau_smooth: Real,
) -> Real {
    let u = ctrl.clamp(0.0, 1.0);
    let a = act.clamp(0.0, 1.0);
    let t_act = tau_act * (0.5 + 1.5 * a);
    let t_deact = tau_deact / (0.5 + 1.5 * a);
    let du = u - act;
    let tau = if tau_smooth < MINVAL {
        if du > 0.0 { t_act } else { t_deact }
    } else {
        let s = du / tau_smooth + 0.5;
        let sig = if s <= 0.0 {
            0.0
        } else if s >= 1.0 {
            1.0
        } else {
            s * s * s * (3.0 * s * (2.0 * s - 5.0) + 10.0)
        };
        t_deact + (t_act - t_deact) * sig
    };
    du / tau.max(MINVAL)
}

/// Gain term of the force law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActuatorGain {
    /// `gain = g`.
    Fixed(Real),
    /// `gain = p0 + p1 · length + p2 · velocity`.
    Affine([Real; 3]),
    /// Muscle force-length-velocity curve.
    Muscle(MuscleCurve),
}

/// Bias term of the force law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActuatorBias {
    /// No bias.
    None,
    /// `bias = b0 + b1 · length + b2 · velocity`.
    Affine([Real; 3]),
    /// Passive muscle force.
    Muscle(MuscleCurve),
}

/// Bound on the force that depends on the actuator state, applied after `force_range`.
#[derive(Clone, Debug, PartialEq)]
pub enum ActuatorLimit {
    /// No bound besides `force_range`.
    None,
    /// DC motor torque-speed envelope `stall · (±1 − v / no_load_speed)`, with the
    /// actuator velocity `v` clamped to `±corner_velocity`.
    DcMotor {
        /// Stall force or torque.
        stall: Real,
        /// Velocity at which the envelope reaches zero.
        no_load_speed: Real,
        /// Velocity clamp before the envelope is evaluated.
        corner_velocity: Real,
    },
    /// Symmetric bound interpolated linearly in the actuator length, held at the ends.
    Table {
        /// Increasing sample lengths.
        lengths: Vec<Real>,
        /// Nonnegative bound at each sample.
        efforts: Vec<Real>,
    },
}

impl ActuatorLimit {
    /// Clamp `force` at `length` and `velocity`.
    #[must_use]
    pub fn apply(&self, force: Real, length: Real, velocity: Real) -> Real {
        match self {
            Self::None => force,
            Self::DcMotor {
                stall,
                no_load_speed,
                corner_velocity,
            } => {
                let v = velocity.clamp(-corner_velocity, *corner_velocity) / no_load_speed;
                force.clamp(stall * (-1.0 - v), stall * (1.0 - v))
            }
            Self::Table { lengths, efforts } => {
                let k = lengths.partition_point(|&l| l <= length);
                let bound = if k == 0 {
                    efforts[0]
                } else if k == lengths.len() {
                    efforts[k - 1]
                } else {
                    let s = (length - lengths[k - 1]) / (lengths[k] - lengths[k - 1]);
                    efforts[k - 1] + s * (efforts[k] - efforts[k - 1])
                };
                force.clamp(-bound, bound)
            }
        }
    }

    fn validate(&self) -> std::result::Result<(), &'static str> {
        match self {
            Self::None => Ok(()),
            Self::DcMotor {
                stall,
                no_load_speed,
                corner_velocity,
            } => {
                let finite = stall.is_finite() && no_load_speed.is_finite();
                if finite && *stall > 0.0 && *no_load_speed > 0.0 && *corner_velocity > 0.0 {
                    Ok(())
                } else {
                    Err("dc motor needs finite positive stall and no-load speed, positive corner")
                }
            }
            Self::Table { lengths, efforts } => {
                let increasing = lengths.windows(2).all(|w| w[0] < w[1]);
                let finite = lengths.iter().all(|l| l.is_finite());
                let bounds = efforts.iter().all(|e| e.is_finite() && *e >= 0.0);
                if !lengths.is_empty()
                    && lengths.len() == efforts.len()
                    && increasing
                    && finite
                    && bounds
                {
                    Ok(())
                } else {
                    Err("limit table needs matching increasing lengths and nonnegative efforts")
                }
            }
        }
    }
}

/// One general actuator with its own activation state.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneralActuator {
    /// Unique actuator name.
    pub name: String,
    /// Where the force acts.
    pub transmission: Transmission,
    /// Gear: scalar ratio in `gear[0]`, or a 6-D wrench axis (force, torque).
    pub gear: [Real; 6],
    /// Activation dynamics.
    pub dynamics: ActuatorDynamics,
    /// Gain law.
    pub gain: ActuatorGain,
    /// Bias law.
    pub bias: ActuatorBias,
    /// Control clamp.
    pub ctrl_range: Option<[Real; 2]>,
    /// Force clamp.
    pub force_range: Option<[Real; 2]>,
    /// Activation clamp.
    pub act_range: Option<[Real; 2]>,
    /// Actuator length range, read by muscles.
    pub length_range: [Real; 2],
    /// Acceleration norm of a unit actuator force in the initial configuration
    /// (MuJoCo `actuator_acc0`), set with the actuator constants.
    pub acc0: Real,
    /// Use the next activation in the force (removes the one-step lag).
    pub act_early: bool,
    /// Evaluations by which the control lags.
    pub delay: usize,
    /// State-dependent force bound.
    pub limit: ActuatorLimit,
    /// Current activation.
    pub activation: Real,
    /// Controls of the last `delay` evaluations, oldest first.
    pub history: VecDeque<Real>,
}

impl GeneralActuator {
    fn base(
        name: &str,
        transmission: Transmission,
        gain: ActuatorGain,
        bias: ActuatorBias,
    ) -> Self {
        Self {
            name: name.to_owned(),
            transmission,
            gear: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dynamics: ActuatorDynamics::None,
            gain,
            bias,
            ctrl_range: None,
            force_range: None,
            act_range: None,
            length_range: [0.0, 0.0],
            acc0: 0.0,
            act_early: false,
            delay: 0,
            limit: ActuatorLimit::None,
            activation: 0.0,
            history: VecDeque::new(),
        }
    }

    /// Direct force: `f = ctrl`.
    #[must_use]
    pub fn motor(name: &str, transmission: Transmission) -> Self {
        Self::base(
            name,
            transmission,
            ActuatorGain::Fixed(1.0),
            ActuatorBias::None,
        )
    }

    /// Position servo: `f = kp (ctrl − length) − kv velocity`.
    #[must_use]
    pub fn position(name: &str, transmission: Transmission, kp: Real, kv: Real) -> Self {
        Self::base(
            name,
            transmission,
            ActuatorGain::Fixed(kp),
            ActuatorBias::Affine([0.0, -kp, -kv]),
        )
    }

    /// Velocity servo: `f = kv (ctrl − velocity)`.
    #[must_use]
    pub fn velocity(name: &str, transmission: Transmission, kv: Real) -> Self {
        Self::base(
            name,
            transmission,
            ActuatorGain::Fixed(kv),
            ActuatorBias::Affine([0.0, 0.0, -kv]),
        )
    }

    /// Position servo on the integral of the control, activation clamped to `act_range`.
    #[must_use]
    pub fn intvelocity(
        name: &str,
        transmission: Transmission,
        kp: Real,
        kv: Real,
        act_range: [Real; 2],
    ) -> Self {
        let mut a = Self::position(name, transmission, kp, kv);
        a.dynamics = ActuatorDynamics::Integrator;
        a.act_range = Some(act_range);
        a
    }

    /// PID servo: `f = kp (ctrl − length) + ki ∫(ctrl − length) dt − kd velocity`,
    /// with the integral clamped to `±imax` and updated before the force.
    #[must_use]
    pub fn pid(
        name: &str,
        transmission: Transmission,
        kp: Real,
        ki: Real,
        kd: Real,
        imax: Real,
    ) -> Self {
        let mut a = Self::position(name, transmission, kp, kd);
        a.dynamics = ActuatorDynamics::IntegralError { ki, imax };
        a.act_early = true;
        a
    }

    /// Damper: `f = −kv · ctrl · velocity`, control in `[0, max_ctrl]`.
    #[must_use]
    pub fn damper(name: &str, transmission: Transmission, kv: Real, max_ctrl: Real) -> Self {
        let mut a = Self::base(
            name,
            transmission,
            ActuatorGain::Affine([0.0, 0.0, -kv]),
            ActuatorBias::None,
        );
        a.ctrl_range = Some([0.0, max_ctrl]);
        a
    }

    /// Pneumatic or hydraulic cylinder: filtered pressure times `area`, plus an affine bias.
    #[must_use]
    pub fn cylinder(
        name: &str,
        transmission: Transmission,
        area: Real,
        timeconst: Real,
        bias: [Real; 3],
    ) -> Self {
        let mut a = Self::base(
            name,
            transmission,
            ActuatorGain::Fixed(area),
            ActuatorBias::Affine(bias),
        );
        a.dynamics = ActuatorDynamics::Filter { tau: timeconst };
        a
    }

    /// MuJoCo muscle over `length_range`, control in `[0, 1]`.
    #[must_use]
    pub fn muscle(
        name: &str,
        transmission: Transmission,
        curve: MuscleCurve,
        length_range: [Real; 2],
    ) -> Self {
        let mut a = Self::base(
            name,
            transmission,
            ActuatorGain::Muscle(curve),
            ActuatorBias::Muscle(curve),
        );
        a.dynamics = ActuatorDynamics::Muscle {
            tau_act: 0.01,
            tau_deact: 0.04,
            tau_smooth: 0.0,
        };
        a.ctrl_range = Some([0.0, 1.0]);
        a.length_range = length_range;
        a
    }

    /// Adhesion: `gain · ctrl` attraction across contacts of `body`, control in `[0, max_ctrl]`.
    #[must_use]
    pub fn adhesion(name: &str, body: BodyId, gain: Real, max_ctrl: Real) -> Self {
        let mut a = Self::base(
            name,
            Transmission::Body(body),
            ActuatorGain::Fixed(gain),
            ActuatorBias::None,
        );
        a.ctrl_range = Some([0.0, max_ctrl]);
        a
    }

    /// Position servo on `joint` whose setpoint passes an exact first-order filter of `tau`.
    #[must_use]
    pub fn filtered_position_servo(
        name: &str,
        joint: JointId,
        kp: Real,
        kv: Real,
        tau: Real,
        force_limit: Real,
    ) -> Self {
        let mut a = Self::position(name, Transmission::Joint(joint), kp, kv);
        a.dynamics = ActuatorDynamics::FilterExact { tau };
        a.force_range = Some([-force_limit, force_limit]);
        a
    }

    /// Scalar gear ratio.
    #[must_use]
    pub fn with_gear(mut self, gear: Real) -> Self {
        self.gear = [gear, 0.0, 0.0, 0.0, 0.0, 0.0];
        self
    }

    /// 6-D gear (force then torque) for site, ball and free transmissions.
    #[must_use]
    pub fn with_gear6(mut self, gear: [Real; 6]) -> Self {
        self.gear = gear;
        self
    }

    /// Activation dynamics.
    #[must_use]
    pub fn with_dynamics(mut self, dynamics: ActuatorDynamics) -> Self {
        self.dynamics = dynamics;
        self
    }

    /// Control clamp.
    #[must_use]
    pub fn with_ctrl_range(mut self, low: Real, high: Real) -> Self {
        self.ctrl_range = Some([low, high]);
        self
    }

    /// Force clamp.
    #[must_use]
    pub fn with_force_range(mut self, low: Real, high: Real) -> Self {
        self.force_range = Some([low, high]);
        self
    }

    /// Activation clamp.
    #[must_use]
    pub fn with_act_range(mut self, low: Real, high: Real) -> Self {
        self.act_range = Some([low, high]);
        self
    }

    /// Length range read by muscles.
    #[must_use]
    pub fn with_length_range(mut self, low: Real, high: Real) -> Self {
        self.length_range = [low, high];
        self
    }

    /// Force reads the next activation instead of the current one.
    #[must_use]
    pub fn with_act_early(mut self, act_early: bool) -> Self {
        self.act_early = act_early;
        self
    }

    /// Control lag in evaluations.
    #[must_use]
    pub fn with_delay(mut self, steps: usize) -> Self {
        self.delay = steps;
        self
    }

    /// State-dependent force bound.
    #[must_use]
    pub fn with_limit(mut self, limit: ActuatorLimit) -> Self {
        self.limit = limit;
        self
    }

    fn muscle_curves(&self) -> [Option<MuscleCurve>; 2] {
        [
            match self.gain {
                ActuatorGain::Muscle(c) => Some(c),
                _ => None,
            },
            match self.bias {
                ActuatorBias::Muscle(c) => Some(c),
                _ => None,
            },
        ]
    }

    /// Check the constants a muscle reads: its length range, and `acc0` for a scaled force.
    pub fn check_constants(&self) -> Result<()> {
        let bad = |m: &str| {
            Err(Error::Solver(format!(
                "actuator '{}': {m}; set it or compute the actuator constants",
                self.name
            )))
        };
        for c in self.muscle_curves().iter().flatten() {
            if !(self.length_range.iter().all(|v| v.is_finite())
                && self.length_range[0] < self.length_range[1])
            {
                return bad("muscles need a length range with low < high");
            }
            if c.force < 0.0 && !(self.acc0 > 0.0 && self.acc0.is_finite()) {
                return bad("a scaled muscle force needs acc0 > 0");
            }
        }
        Ok(())
    }

    /// Check parameters against the model.
    pub fn validate(&self, model: &Model) -> Result<()> {
        let bad = |m: String| Err(Error::Build(format!("actuator '{}': {m}", self.name)));
        for r in [self.ctrl_range, self.force_range, self.act_range]
            .into_iter()
            .flatten()
        {
            if !(r[0].is_finite() && r[1].is_finite() && r[0] <= r[1]) {
                return bad("ranges must be finite with low <= high".into());
            }
        }
        if self.gear.iter().any(|g| !g.is_finite()) {
            return bad("gear must be finite".into());
        }
        match self.dynamics {
            ActuatorDynamics::Filter { tau } | ActuatorDynamics::FilterExact { tau }
                if !tau.is_finite() || tau <= 0.0 =>
            {
                return bad("filter time constant must be positive".into());
            }
            ActuatorDynamics::Muscle {
                tau_act,
                tau_deact,
                tau_smooth,
            } if !(tau_act > 0.0 && tau_deact > 0.0 && tau_smooth >= 0.0) => {
                return bad("muscle time constants must be positive".into());
            }
            ActuatorDynamics::IntegralError { ki, imax }
                if !(ki.is_finite() && ki >= 0.0 && imax > 0.0) =>
            {
                return bad("integral gain must be nonnegative and imax positive".into());
            }
            _ => {}
        }
        if let Err(m) = self.limit.validate() {
            return bad(m.into());
        }
        for c in self.muscle_curves().iter().flatten() {
            if !((c.force > 0.0 || (c.force < 0.0 && c.scale > 0.0))
                && c.range[0] < c.range[1]
                && c.lmin < 1.0
                && c.lmax > 1.0
                && c.vmax > 0.0)
            {
                return bad("muscle curve needs force > 0 or force < 0 with scale > 0, \
                     range low < high, lmin < 1 < lmax"
                    .into());
            }
        }
        let joint_ok = |j: JointId| j.index() < model.joint_count;
        let site_ok = |s: SiteId| s.index() < model.layer.sites.len();
        match self.transmission {
            Transmission::Joint(j) | Transmission::JointInParent(j) => {
                if !joint_ok(j) {
                    return bad(format!("unknown joint {}", j.0));
                }
            }
            Transmission::SliderCrank {
                crank_site,
                slider_site,
                rod_length,
            } => {
                if !(site_ok(crank_site) && site_ok(slider_site)) {
                    return bad("unknown slider-crank site".into());
                }
                if !rod_length.is_finite() || rod_length <= 0.0 {
                    return bad("slider-crank rod length must be positive".into());
                }
            }
            Transmission::Tendon(t) => {
                if t.index() >= model.layer.tendons.len() {
                    return bad(format!("unknown tendon {}", t.0));
                }
            }
            Transmission::Site { site, ref_site } => {
                if !site_ok(site) || ref_site.is_some_and(|r| !site_ok(r)) {
                    return bad("unknown site".into());
                }
            }
            Transmission::Body(b) => {
                if b.index() >= model.body_count {
                    return bad(format!("unknown body {}", b.0));
                }
            }
        }
        Ok(())
    }

    /// Clamp a control to `ctrl_range`.
    #[must_use]
    pub fn clamp_ctrl(&self, ctrl: Real) -> Real {
        match self.ctrl_range {
            Some([lo, hi]) => ctrl.clamp(lo, hi),
            None => ctrl,
        }
    }

    /// Control after the delay line, pushing `ctrl` into it.
    pub fn delay_ctrl(&mut self, ctrl: Real) -> Real {
        if self.delay == 0 {
            self.history.clear();
            return ctrl;
        }
        let out = self.history.front().copied().unwrap_or(ctrl);
        self.history.push_back(ctrl);
        while self.history.len() > self.delay {
            self.history.pop_front();
        }
        out
    }

    /// Activation rate for a clamped control at `length`.
    #[must_use]
    pub fn activation_rate(&self, ctrl: Real, length: Real) -> Real {
        let a = self.activation;
        match self.dynamics {
            ActuatorDynamics::None => 0.0,
            ActuatorDynamics::Integrator => ctrl,
            ActuatorDynamics::Filter { tau } | ActuatorDynamics::FilterExact { tau } => {
                (ctrl - a) / tau.max(MINVAL)
            }
            ActuatorDynamics::Muscle {
                tau_act,
                tau_deact,
                tau_smooth,
            } => muscle_activation_rate(ctrl, a, tau_act, tau_deact, tau_smooth),
            ActuatorDynamics::IntegralError { .. } => ctrl - length,
        }
    }

    /// Activation after one step of `dt` at rate `act_dot`, clamped.
    #[must_use]
    pub fn next_activation(&self, act_dot: Real, dt: Real) -> Real {
        let a = self.activation;
        let next = match self.dynamics {
            ActuatorDynamics::None => return a,
            ActuatorDynamics::FilterExact { tau } => a + act_dot * tau * (1.0 - (-dt / tau).exp()),
            _ => a + act_dot * dt,
        };
        match (self.act_range, self.dynamics) {
            (Some([lo, hi]), _) => next.clamp(lo, hi),
            (None, ActuatorDynamics::Muscle { .. }) => next.clamp(0.0, 1.0),
            (None, ActuatorDynamics::IntegralError { imax, .. }) => next.clamp(-imax, imax),
            _ => next,
        }
    }

    /// Actuator force for a clamped control at `length`, `velocity`, before the step.
    #[must_use]
    pub fn force(&self, ctrl: Real, length: Real, velocity: Real, dt: Real) -> Real {
        let act = if self.act_early {
            self.next_activation(self.activation_rate(ctrl, length), dt)
        } else {
            self.activation
        };
        let (input, integral) = match self.dynamics {
            ActuatorDynamics::None => (ctrl, 0.0),
            ActuatorDynamics::IntegralError { ki, .. } => (ctrl, ki * act),
            _ => (act, 0.0),
        };
        let gain = match self.gain {
            ActuatorGain::Fixed(g) => g,
            ActuatorGain::Affine(p) => p[0] + p[1] * length + p[2] * velocity,
            ActuatorGain::Muscle(c) => {
                muscle_gain(&c.resolved(self.acc0), length, velocity, self.length_range)
            }
        };
        let bias = match self.bias {
            ActuatorBias::None => 0.0,
            ActuatorBias::Affine(p) => p[0] + p[1] * length + p[2] * velocity,
            ActuatorBias::Muscle(c) => {
                muscle_bias(&c.resolved(self.acc0), length, self.length_range)
            }
        };
        let f = gain * input + bias + integral;
        let f = match self.force_range {
            Some([lo, hi]) => f.clamp(lo, hi),
            None => f,
        };
        self.limit.apply(f, length, velocity)
    }
}

/// Length, velocity and moment of one transmission.
#[derive(Clone, Debug, PartialEq)]
pub struct ActuatorTransmission {
    /// Actuator length.
    pub length: Real,
    /// Actuator velocity.
    pub velocity: Real,
    /// Generalized force of a unit actuator force (`dlength/dq` transposed).
    pub moment: GeneralizedForce,
    /// Contacts used by a body transmission.
    pub contacts: usize,
}

/// Rotation vector of `a · b⁻¹` expressed in `b`'s frame (MuJoCo `mju_subQuat`).
fn sub_quat(a: Quat, b: Quat) -> Vec3 {
    rotvec(b.conjugate() * a)
}

/// Evaluate the transmission of `actuator`.
///
/// `tendons` holds the kinematics of every model tendon (needed for tendon
/// transmissions); `contacts` is needed for body transmissions.
pub fn actuator_transmission(
    kin: &PointKinematics<'_>,
    actuator: &GeneralActuator,
    tendons: &[TendonKinematics],
    contacts: Option<&Contacts>,
) -> Result<ActuatorTransmission> {
    let model = kin.model();
    let mut moment = GeneralizedForce::zeros(model);
    let mut length = 0.0;
    let mut used = 0;
    let gear = actuator.gear;
    let g_lin = Vec3::new(gear[0], gear[1], gear[2]);
    let g_ang = Vec3::new(gear[3], gear[4], gear[5]);
    match actuator.transmission {
        Transmission::Joint(j) | Transmission::JointInParent(j) => {
            let in_parent = matches!(actuator.transmission, Transmission::JointInParent(_));
            let c = model.joint_coord_offset.host()?[j.index()] as usize;
            let v = model.joint_dof_offset.host()?[j.index()] as usize;
            let q = kin.joint_q();
            match joint_type_from_u32(model.joint_type.host()?[j.index()]) {
                JointType::Revolute | JointType::Prismatic => {
                    length = q[c] * gear[0];
                    moment.joint[v] = gear[0];
                }
                JointType::Ball => {
                    let rot = Quat::from_xyzw(q[c], q[c + 1], q[c + 2], q[c + 3]).normalize();
                    let axis = if in_parent { g_lin } else { rot * g_lin };
                    length = rotvec(rot).dot(axis);
                    for k in 0..3 {
                        moment.joint[v + k] = axis[k];
                    }
                }
                JointType::Free | JointType::D6 | JointType::Distance => {
                    let rot = Quat::from_xyzw(q[c + 3], q[c + 4], q[c + 5], q[c + 6]).normalize();
                    let axis = if in_parent { g_ang } else { rot * g_ang };
                    for k in 0..3 {
                        moment.joint[v + k] = g_lin[k];
                        moment.joint[v + 3 + k] = axis[k];
                    }
                }
                _ => {
                    return Err(Error::Solver(format!(
                        "actuator '{}': joint transmission needs a revolute, prismatic, ball or free joint",
                        actuator.name
                    )));
                }
            }
        }
        Transmission::SliderCrank {
            crank_site,
            slider_site,
            rod_length,
        } => {
            let crank = model.site(crank_site)?;
            let slider = model.site(slider_site)?;
            let pc = kin.body_pose(crank.body).compose(&crank.local);
            let ps = kin.body_pose(slider.body).compose(&slider.local);
            let axis = ps.rotation * Vec3::Z;
            let vec = pc.position - ps.position;
            let av = vec.dot(axis);
            let det = av * av + rod_length * rod_length - vec.dot(vec);
            let (dlda, dldv);
            if det <= 0.0 {
                length = av;
                dlda = vec;
                dldv = axis;
            } else {
                let sdet = det.sqrt();
                length = av - sdet;
                dldv = axis * (1.0 - av / sdet) + vec / sdet;
                dlda = vec * (1.0 - av / sdet);
            }
            length *= gear[0];
            kin.add_wrench(
                crank.body,
                pc.position,
                dldv * gear[0],
                Vec3::ZERO,
                &mut moment,
            );
            kin.add_wrench(
                slider.body,
                ps.position,
                -dldv * gear[0],
                axis.cross(dlda) * gear[0],
                &mut moment,
            );
        }
        Transmission::Tendon(t) => {
            let tk = tendons.get(t.index()).ok_or_else(|| {
                Error::Solver(format!(
                    "actuator '{}': missing tendon kinematics",
                    actuator.name
                ))
            })?;
            length = tk.length * gear[0];
            tk.generalized_force(kin, gear[0], &mut moment);
        }
        Transmission::Site { site, ref_site } => {
            let s = model.site(site)?;
            let ps = kin.body_pose(s.body).compose(&s.local);
            match ref_site {
                None => {
                    let rs = Mat3::from_quat(ps.rotation);
                    kin.add_wrench(s.body, ps.position, rs * g_lin, rs * g_ang, &mut moment);
                }
                Some(r) => {
                    let rsite = model.site(r)?;
                    let pr = kin.body_pose(rsite.body).compose(&rsite.local);
                    let rr = Mat3::from_quat(pr.rotation);
                    let rel = rr.transpose() * (ps.position - pr.position);
                    length = rel.dot(g_lin) + sub_quat(ps.rotation, pr.rotation).dot(g_ang);
                    let (f, t) = (rr * g_lin, rr * g_ang);
                    kin.add_wrench(s.body, ps.position, f, t, &mut moment);
                    kin.add_wrench(rsite.body, pr.position, -f, -t, &mut moment);
                    clear_common_ancestors(kin, s.body, rsite.body, &mut moment);
                }
            }
        }
        Transmission::Body(body) => {
            let contacts = contacts.ok_or_else(|| {
                Error::Solver(format!(
                    "actuator '{}': body transmission needs contacts",
                    actuator.name
                ))
            })?;
            used = adhesion_moment(kin, body, None, contacts, &mut moment)?;
        }
    }
    let velocity = moment_velocity(kin, &moment);
    Ok(ActuatorTransmission {
        length,
        velocity,
        moment,
        contacts: used,
    })
}

fn clear_common_ancestors(
    kin: &PointKinematics<'_>,
    a: BodyId,
    b: BodyId,
    moment: &mut GeneralizedForce,
) {
    let (da, la) = kin.ancestors(a);
    let (db, lb) = kin.ancestors(b);
    for dof in da.iter().filter(|d| db.contains(d)) {
        moment.joint[*dof] = 0.0;
    }
    if let (Some(x), Some(y)) = (la, lb)
        && x == y
    {
        moment.body[x] = SpatialVector::ZERO;
    }
}

/// `momentᵀ q̇` from the kinematic view.
fn moment_velocity(kin: &PointKinematics<'_>, moment: &GeneralizedForce) -> Real {
    let mut v: Real = moment
        .joint
        .iter()
        .zip(kin.joint_qd())
        .map(|(m, qd)| m * qd)
        .sum();
    for (b, w) in moment.body.iter().enumerate() {
        if *w != SpatialVector::ZERO {
            let t = kin.body_twist(BodyId::from_index(b));
            v += w.linear.dot(t.linear) + w.angular.dot(t.angular);
        }
    }
    v
}

/// Moment of an adhesion on `body`: minus the mean normal Jacobian of its contacts.
fn adhesion_moment(
    kin: &PointKinematics<'_>,
    body: BodyId,
    shape: Option<ShapeId>,
    contacts: &Contacts,
    moment: &mut GeneralizedForce,
) -> Result<usize> {
    let pairs = adhesion_contacts(body, shape, contacts)?;
    if pairs.is_empty() {
        return Ok(0);
    }
    let scale = 1.0 / pairs.len() as Real;
    for (a, b, point, normal) in &pairs {
        kin.add_wrench(*b, *point, -*normal * scale, Vec3::ZERO, moment);
        kin.add_wrench(*a, *point, *normal * scale, Vec3::ZERO, moment);
    }
    Ok(pairs.len())
}

/// Contacts touching `body` (and `shape` when given): `(a, b, point, normal a->b)`.
pub fn adhesion_contacts(
    body: BodyId,
    shape: Option<ShapeId>,
    contacts: &Contacts,
) -> Result<Vec<(BodyId, BodyId, Vec3, Vec3)>> {
    let n = contacts.count as usize;
    let a_index = contacts.a_index.host()?;
    let b_index = contacts.b_index.host()?;
    let a_shape = contacts.a_shape.host()?;
    let b_shape = contacts.b_shape.host()?;
    let points = contacts.point.host()?;
    let normals = contacts.normal.host()?;
    let id = |v: u32| {
        if v == u32::MAX {
            BodyId::NONE
        } else {
            BodyId(v)
        }
    };
    let mut out = Vec::new();
    for i in 0..n {
        let (a, b) = (id(a_index[i]), id(b_index[i]));
        let touches = |side_body: BodyId, side_shape: u32| {
            side_body == body && shape.is_none_or(|s| s.0 == side_shape)
        };
        if touches(a, a_shape[i]) || touches(b, b_shape[i]) {
            out.push((a, b, points[i], normals[i]));
        }
    }
    Ok(out)
}

/// Force, transmission and activation of one actuator after an evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ActuatorState {
    /// Actuator length.
    pub length: Real,
    /// Actuator velocity.
    pub velocity: Real,
    /// Actuator force after clamping.
    pub force: Real,
    /// Activation after the step.
    pub activation: Real,
}

/// Evaluate `actuators` with controls `ctrl`, add `momentᵀ force` to `out` and advance activations by `dt`.
pub fn evaluate_actuators(
    kin: &PointKinematics<'_>,
    actuators: &mut [GeneralActuator],
    ctrl: &[Real],
    tendons: &[TendonKinematics],
    contacts: Option<&Contacts>,
    dt: Real,
    out: &mut GeneralizedForce,
) -> Result<Vec<ActuatorState>> {
    if ctrl.len() != actuators.len() {
        return Err(Error::Solver(format!(
            "actuators: {} controls for {} actuators",
            ctrl.len(),
            actuators.len()
        )));
    }
    if !(dt.is_finite() && dt > 0.0) {
        return Err(Error::Solver("actuators: dt must be positive".into()));
    }
    for actuator in actuators.iter() {
        actuator.check_constants()?;
    }
    let bad = ctrl.iter().any(|u| !u.is_finite());
    let mut states = Vec::with_capacity(actuators.len());
    for (actuator, &u) in actuators.iter_mut().zip(ctrl) {
        let u = actuator.delay_ctrl(if bad { 0.0 } else { actuator.clamp_ctrl(u) });
        let trn = actuator_transmission(kin, actuator, tendons, contacts)?;
        let act_dot = actuator.activation_rate(u, trn.length);
        let force = actuator.force(u, trn.length, trn.velocity, dt);
        out.add_scaled(&trn.moment, force);
        actuator.activation = actuator.next_activation(act_dot, dt);
        states.push(ActuatorState {
            length: trn.length,
            velocity: trn.velocity,
            force,
            activation: actuator.activation,
        });
    }
    Ok(states)
}

/// Host-side set of actuators that are not compiled into the model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GeneralActuatorBank {
    /// Actuators with their activation state.
    pub actuators: Vec<GeneralActuator>,
}

impl GeneralActuatorBank {
    /// Bank holding `actuators`.
    #[must_use]
    pub fn new(actuators: Vec<GeneralActuator>) -> Self {
        Self { actuators }
    }

    /// Bank driving the actuators compiled into `model`, with their initial state.
    #[must_use]
    pub fn from_model(model: &Model) -> Self {
        Self::new(model.actuators().to_vec())
    }

    /// Add `momentᵀ force` of every actuator into `control` and advance activations.
    pub fn apply(
        &mut self,
        model: &Model,
        state: &State,
        ctrl: &[Real],
        dt: Real,
        control: &mut Control,
    ) -> Result<Vec<ActuatorState>> {
        self.apply_with_contacts(model, state, None, ctrl, dt, control)
    }

    /// [`Self::apply`] with contacts for body (adhesion) transmissions.
    pub fn apply_with_contacts(
        &mut self,
        model: &Model,
        state: &State,
        contacts: Option<&Contacts>,
        ctrl: &[Real],
        dt: Real,
        control: &mut Control,
    ) -> Result<Vec<ActuatorState>> {
        for a in &self.actuators {
            a.validate(model)?;
        }
        let kin = PointKinematics::new(model, state)?;
        let tendons = if self
            .actuators
            .iter()
            .any(|a| matches!(a.transmission, Transmission::Tendon(_)))
        {
            crate::tendon::all_tendon_kinematics(model, &kin)?
        } else {
            Vec::new()
        };
        let mut out = GeneralizedForce::zeros(model);
        let states = evaluate_actuators(
            &kin,
            &mut self.actuators,
            ctrl,
            &tendons,
            contacts,
            dt,
            &mut out,
        )?;
        out.add_to_control(control)?;
        Ok(states)
    }
}

/// Suction cup or electro-adhesion pad on a body (MuJoCo `adhesion` shortcut).
///
/// The control in `[0, 1]` scales `gain`; the force is shared equally among
/// the contacts of the body (optionally only those of one shape) and pulls
/// both sides of each contact together along its normal.
#[derive(Clone, Debug, PartialEq)]
pub struct AdhesionActuator {
    /// Actuator name.
    pub name: String,
    /// Body carrying the pad.
    pub body: BodyId,
    /// Restrict to contacts of this shape.
    pub shape: Option<ShapeId>,
    /// Total adhesion force at full control (N).
    pub gain: Real,
}

impl AdhesionActuator {
    /// Adhesion pad on `body` with total force `gain`.
    #[must_use]
    pub fn new(name: &str, body: BodyId, gain: Real) -> Self {
        Self {
            name: name.to_owned(),
            body,
            shape: None,
            gain,
        }
    }

    /// Only contacts of `shape` adhere.
    #[must_use]
    pub fn with_shape(mut self, shape: ShapeId) -> Self {
        self.shape = Some(shape);
        self
    }

    /// Add the adhesion wrenches into `state.body_f`; returns the number of contacts used.
    pub fn apply(
        &self,
        model: &Model,
        contacts: &Contacts,
        ctrl: Real,
        state: &mut State,
    ) -> Result<usize> {
        if self.body.index() >= model.body_count {
            return Err(Error::Solver(format!(
                "adhesion '{}': unknown body",
                self.name
            )));
        }
        if !(self.gain.is_finite() && self.gain >= 0.0) {
            return Err(Error::Solver(format!(
                "adhesion '{}': gain must be nonnegative",
                self.name
            )));
        }
        let pairs = adhesion_contacts(self.body, self.shape, contacts)?;
        let u = if ctrl.is_finite() {
            ctrl.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if pairs.is_empty() || u == 0.0 {
            return Ok(0);
        }
        let f = self.gain * u / pairs.len() as Real;
        let com = model.body_com.host()?.to_vec();
        let poses = state.body_q.host()?.to_vec();
        let wrenches = state.body_f.host_mut()?;
        let mut push = |body: BodyId, point: Vec3, force: Vec3| {
            if body == BodyId::NONE {
                return;
            }
            let c = poses[body.index()].transform_point(com[body.index()]);
            let w = &mut wrenches[body.index()];
            *w = *w + SpatialVector::new(force, (point - c).cross(force));
        };
        for (a, b, point, normal) in &pairs {
            push(*a, *point, *normal * f);
            push(*b, *point, -*normal * f);
        }
        Ok(pairs.len())
    }
}

impl ModelBuilder {
    /// Compile an actuator into the model; it is checked at build.
    pub fn add_actuator(&mut self, actuator: GeneralActuator) -> Result<molla_core::ActuatorId> {
        if self.layer.actuators.iter().any(|a| a.name == actuator.name) {
            return Err(Error::Build(format!(
                "duplicate actuator '{}'",
                actuator.name
            )));
        }
        self.layer.actuators.push(actuator);
        Ok(molla_core::ActuatorId::from_index(
            self.layer.actuators.len() - 1,
        ))
    }
}

impl Model {
    /// Actuators compiled into the model, in id order.
    #[must_use]
    pub fn actuators(&self) -> &[GeneralActuator] {
        &self.layer.actuators
    }

    /// Compiled actuators, for setting their constants.
    pub fn actuators_mut(&mut self) -> &mut [GeneralActuator] {
        &mut self.layer.actuators
    }
}
