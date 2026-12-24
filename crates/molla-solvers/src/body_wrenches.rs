use molla_core::{Error, Result};
use molla_math::{Mat3, Quat, Real, SpatialVector};
use molla_sim::{BodyFlags, Control, Model, State};

/// Damping rate `d / (1 + d dt)`: one explicit step under `-rate v` scales `v` by `1 / (1 + d dt)`.
fn damping_rate(damping: Real, dt: Real) -> Real {
    if damping > 0.0 {
        1.0 / (1.0 / damping + dt)
    } else {
        0.0
    }
}

/// Wrench at the COM damping a body's COM velocity and spin with coefficients in 1/s.
#[allow(clippy::too_many_arguments)]
pub(crate) fn damping(
    mass: Real,
    inertia: Mat3,
    rotation: Quat,
    velocity: SpatialVector,
    linear: Real,
    angular: Real,
    dt: Real,
) -> SpatialVector {
    let rotation = Mat3::from_quat(rotation);
    SpatialVector::new(
        velocity.linear * -(mass * damping_rate(linear, dt)),
        (rotation * inertia * rotation.transpose()) * velocity.angular * -damping_rate(angular, dt),
    )
}

/// Adds the model's global linear and angular damping to every dynamic body.
pub(crate) fn add_global_damping(
    model: &Model,
    state: &State,
    dt: Real,
    forces: &mut [SpatialVector],
) -> Result<()> {
    let (linear, angular) = (model.linear_damping, model.angular_damping);
    if !(linear >= 0.0 && linear.is_finite() && angular >= 0.0 && angular.is_finite()) {
        return Err(Error::Solver(
            "global body damping must be finite and nonnegative".into(),
        ));
    }
    if linear == 0.0 && angular == 0.0 {
        return Ok(());
    }
    let masses = model.body_mass.host()?;
    let inertias = model.body_inertia.host()?;
    let flags = model.body_flags.host()?;
    let poses = state.body_q.host()?;
    let velocities = state.body_qd.host()?;
    for (i, force) in forces.iter_mut().enumerate() {
        if masses[i] <= 0.0 || flags[i] & (BodyFlags::IMMOVABLE | BodyFlags::KINEMATIC_DRIVEN) != 0
        {
            continue;
        }
        *force = *force
            + damping(
                masses[i],
                inertias[i],
                poses[i].rotation,
                velocities[i],
                linear,
                angular,
                dt,
            );
    }
    Ok(())
}

pub(crate) fn add_control(control: &Control, forces: &mut [SpatialVector]) -> Result<()> {
    if control.body_external_f.is_empty() {
        return Ok(());
    }
    let supplied = control.body_external_f.host()?;
    if supplied.len() != forces.len() {
        return Err(Error::Solver(
            "control body wrench count does not match bodies".into(),
        ));
    }
    for (total, applied) in forces.iter_mut().zip(supplied) {
        *total = *total + *applied;
        if !total.linear.is_finite() || !total.angular.is_finite() {
            return Err(Error::Solver("non-finite total body wrench".into()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use molla_math::Vec3;
    use molla_storage::{Buffer, BufferUsage};

    #[test]
    fn body_control_addition_is_optional_and_keeps_authored_inputs() {
        let persistent = SpatialVector::new(Vec3::X, Vec3::Z);
        let mut forces = [persistent];
        let mut control = Control::empty();
        add_control(&control, &mut forces).unwrap();
        assert_eq!(forces[0], persistent);
        let supplied = SpatialVector::new(Vec3::Y * 2., Vec3::X * 3.);
        control.body_external_f = Buffer::from_vec(vec![supplied], BufferUsage::Storage);
        add_control(&control, &mut forces).unwrap();
        assert_eq!(forces[0], persistent + supplied);
        assert_eq!(control.body_external_f.host().unwrap(), &[supplied]);
    }

    #[test]
    fn body_control_addition_rejects_mismatched_or_nonfinite_inputs() {
        let mut control = Control::empty();
        control.body_external_f =
            Buffer::from_vec(vec![SpatialVector::ZERO; 2], BufferUsage::Storage);
        assert!(add_control(&control, &mut [SpatialVector::ZERO]).is_err());
        for value in [f64::NAN, f64::INFINITY, f64::MAX] {
            control.body_external_f = Buffer::from_vec(
                vec![SpatialVector::new(Vec3::X * value, Vec3::ZERO)],
                BufferUsage::Storage,
            );
            assert!(
                add_control(
                    &control,
                    &mut [SpatialVector::new(Vec3::X * f64::MAX, Vec3::ZERO)]
                )
                .is_err()
            );
        }
    }
}
