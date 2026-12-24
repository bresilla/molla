//! Host driver for the actuators compiled into a model.

use molla_core::{Error, Result};
use molla_math::Real;
use molla_sim::actuator::evaluate_actuators;
use molla_sim::tendon::all_tendon_kinematics;
use molla_sim::{
    ActuatorState, Contacts, Control, GeneralizedForce, Model, PointKinematics, State, Transmission,
};

/// Controls and activations of a model's actuators.
#[derive(Clone, Debug, PartialEq)]
pub struct Actuation {
    /// Control per actuator.
    pub ctrl: Vec<Real>,
    /// Activation per actuator.
    pub activation: Vec<Real>,
}

impl Actuation {
    /// Zero controls and the initial activation of every model actuator.
    #[must_use]
    pub fn new(model: &Model) -> Self {
        Self {
            ctrl: vec![0.0; model.actuators().len()],
            activation: model.actuators().iter().map(|a| a.activation).collect(),
        }
    }
}

/// Evaluate the model's actuators at `state`, add their generalized force into
/// `control` and advance `actuation.activation` by `dt`. Body transmissions
/// read `contacts`.
pub fn apply_actuation_cpu(
    model: &Model,
    state: &State,
    actuation: &mut Actuation,
    contacts: Option<&Contacts>,
    dt: Real,
    control: &mut Control,
) -> Result<Vec<ActuatorState>> {
    let n = model.actuators().len();
    if actuation.ctrl.len() != n || actuation.activation.len() != n {
        return Err(Error::Solver(format!(
            "actuation: sized for {} actuators, model has {n}",
            actuation.ctrl.len()
        )));
    }
    let mut actuators = model.actuators().to_vec();
    for (a, &act) in actuators.iter_mut().zip(&actuation.activation) {
        a.activation = act;
    }
    let kin = PointKinematics::new(model, state)?;
    let tendons = if actuators
        .iter()
        .any(|a| matches!(a.transmission, Transmission::Tendon(_)))
    {
        all_tendon_kinematics(model, &kin)?
    } else {
        Vec::new()
    };
    let mut out = GeneralizedForce::zeros(model);
    let states = evaluate_actuators(
        &kin,
        &mut actuators,
        &actuation.ctrl,
        &tendons,
        contacts,
        dt,
        &mut out,
    )?;
    out.add_to_control(control)?;
    for (act, a) in actuation.activation.iter_mut().zip(&actuators) {
        *act = a.activation;
    }
    Ok(states)
}
