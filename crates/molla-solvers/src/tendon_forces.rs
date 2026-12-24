//! Host-side tendon forces: passive spring and damper of every tendon plus a
//! commanded pull, mapped through the tendon Jacobian into joint efforts and
//! body wrenches.

use molla_core::{Error, Result};
use molla_math::Real;
use molla_sim::tendon::evaluate;
use molla_sim::{
    Control, GeneralizedForce, Model, PointKinematics, State, Tendon, TendonProperties,
    TendonState, eval_body_velocities, eval_fk,
};

/// Spring (with a dead band between the two spring lengths) and damping force
/// of a tendon at `length` and `velocity`; positive lengthens the tendon.
#[must_use]
pub fn tendon_passive_force(properties: &TendonProperties, length: Real, velocity: Real) -> Real {
    let [low, high] = properties.spring_length;
    let spring = if length > high {
        properties.stiffness * (high - length)
    } else if length < low {
        properties.stiffness * (low - length)
    } else {
        0.0
    };
    spring - properties.damping * velocity
}

/// Tendon states and the generalized force of every tendon of `model`:
/// passive force minus a pulling tension. `fixed_pull` and `spatial_pull`
/// hold one tension per fixed and spatial tendon in id order, or are empty.
pub fn tendon_forces(
    model: &Model,
    state: &State,
    fixed_pull: &[Real],
    spatial_pull: &[Real],
) -> Result<(Vec<TendonState>, Vec<TendonState>, GeneralizedForce)> {
    let tendons = model.tendons();
    let count = |spatial: bool| {
        tendons
            .iter()
            .filter(|t| matches!(t, Tendon::Spatial(_)) == spatial)
            .count()
    };
    for (pull, n, kind) in [
        (fixed_pull, count(false), "fixed"),
        (spatial_pull, count(true), "spatial"),
    ] {
        if !(pull.is_empty() || pull.len() == n) {
            return Err(Error::Solver(format!(
                "tendon forces: {} pulls for {n} {kind} tendons",
                pull.len()
            )));
        }
        if pull.iter().any(|p| !p.is_finite()) {
            return Err(Error::Solver(format!(
                "tendon forces: non-finite {kind} pull"
            )));
        }
    }
    let kin = PointKinematics::new(model, state)?;
    let mut out = GeneralizedForce::zeros(model);
    let (mut fixed, mut spatial) = (Vec::new(), Vec::new());
    for tendon in tendons {
        let k = evaluate(model, &kin, tendon)?;
        let (list, pulls) = match tendon {
            Tendon::Fixed(_) => (&mut fixed, fixed_pull),
            Tendon::Spatial(_) => (&mut spatial, spatial_pull),
        };
        let pull = pulls.get(list.len()).copied().unwrap_or(0.0);
        let force = tendon_passive_force(tendon.properties(), k.length, k.velocity) - pull;
        k.generalized_force(&kin, force, &mut out);
        list.push(TendonState {
            length: k.length,
            velocity: k.velocity,
            force,
        });
    }
    Ok((fixed, spatial, out))
}

/// Refresh the state's body poses and velocities, then add [`tendon_forces`]
/// into `control`. Returns the fixed and spatial tendon states.
pub fn apply_tendon_forces_cpu(
    model: &Model,
    state: &mut State,
    fixed_pull: &[Real],
    spatial_pull: &[Real],
    control: &mut Control,
) -> Result<(Vec<TendonState>, Vec<TendonState>)> {
    eval_fk(model, state)?;
    eval_body_velocities(model, state)?;
    let (fixed, spatial, forces) = tendon_forces(model, state, fixed_pull, spatial_pull)?;
    forces.add_to_control(control)?;
    Ok((fixed, spatial))
}
