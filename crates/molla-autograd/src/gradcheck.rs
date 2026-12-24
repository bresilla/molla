//! Finite-difference gradient checking, shared by every adjoint.
//!
//! Derivatives use the fourth-order central stencil
//! `(8 (f(x+h) - f(x-h)) - (f(x+2h) - f(x-2h))) / 12h` with
//! `h = step · max(1, |x|)`. Mismatches are measured as
//! `|a - n| / max(|a|, |n|, floor · scale)`, where `scale` is the largest
//! numeric derivative checked in the same call.

use molla_core::{Error, Result};
use molla_math::Real;
use molla_sim::{Contacts, Control, Model, State};

use crate::differentiable::{
    ControlField, Differentiable, ModelField, StateField, StateGrad, TrajectoryGrads, backward,
    final_seeds, rollout,
};

/// Step and tolerance floor of a check.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GradCheckConfig {
    /// Relative finite-difference step.
    pub step: Real,
    /// Relative-error denominator floor, as a fraction of the largest derivative.
    pub floor: Real,
}

impl Default for GradCheckConfig {
    fn default() -> Self {
        Self {
            step: 1e-4,
            floor: 1e-6,
        }
    }
}

/// Derivative of `f` at `x` by the fourth-order central stencil.
pub fn derivative(mut f: impl FnMut(Real) -> Result<Real>, x: Real, step: Real) -> Result<Real> {
    let h = step * x.abs().max(1.0);
    let near = f(x + h)? - f(x - h)?;
    let far = f(x + 2.0 * h)? - f(x - 2.0 * h)?;
    Ok((8.0 * near - far) / (12.0 * h))
}

/// Gradient of a scalar function of a vector.
pub fn fd_gradient(
    mut f: impl FnMut(&[Real]) -> Result<Real>,
    x: &[Real],
    step: Real,
) -> Result<Vec<Real>> {
    let mut probe = x.to_vec();
    let mut out = vec![0.0; x.len()];
    for i in 0..x.len() {
        out[i] = derivative(
            |value| {
                probe[i] = value;
                f(&probe)
            },
            x[i],
            step,
        )?;
        probe[i] = x[i];
    }
    Ok(out)
}

/// Jacobian of a vector function, row-major `m × n` with `m = f(x).len()`.
pub fn fd_jacobian(
    mut f: impl FnMut(&[Real]) -> Result<Vec<Real>>,
    x: &[Real],
    step: Real,
) -> Result<Vec<Real>> {
    let n = x.len();
    let m = f(x)?.len();
    let mut jac = vec![0.0; m * n];
    let mut probe = x.to_vec();
    for j in 0..n {
        let h = step * x[j].abs().max(1.0);
        let mut eval = |offset: Real| -> Result<Vec<Real>> {
            probe[j] = x[j] + offset;
            let out = f(&probe)?;
            if out.len() != m {
                return Err(Error::Solver("fd_jacobian: output length changed".into()));
            }
            Ok(out)
        };
        let (p1, m1, p2, m2) = (eval(h)?, eval(-h)?, eval(2.0 * h)?, eval(-2.0 * h)?);
        probe[j] = x[j];
        for i in 0..m {
            jac[i * n + j] = (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * h);
        }
    }
    Ok(jac)
}

/// `|a - n| / max(|a|, |n|, floor)`.
#[must_use]
pub fn relative_error(analytic: Real, numeric: Real, floor: Real) -> Real {
    let denom = analytic.abs().max(numeric.abs()).max(floor);
    if denom == 0.0 {
        0.0
    } else {
        (analytic - numeric).abs() / denom
    }
}

/// An input array a trajectory gradient is checked against.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Input {
    /// An array of the initial state.
    State(StateField),
    /// An array of every step's control.
    Control(ControlField),
    /// A model parameter array.
    Model(ModelField),
}

/// The worst entry of a check.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Mismatch {
    pub input: Input,
    /// Step of a control input.
    pub step: Option<usize>,
    /// Scalar index inside the array.
    pub index: usize,
    pub analytic: Real,
    pub numeric: Real,
    pub relative_error: Real,
}

/// Outcome of a check.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GradCheckReport {
    /// Scalars compared.
    pub checked: usize,
    /// Largest relative error.
    pub max_relative_error: Real,
    /// Entry with the largest relative error.
    pub worst: Option<Mismatch>,
    /// Largest numeric derivative.
    pub scale: Real,
}

impl GradCheckReport {
    /// `Ok` when the largest relative error is at most `tolerance`.
    pub fn require(&self, tolerance: Real) -> Result<()> {
        if self.checked == 0 {
            return Err(Error::Solver("gradcheck compared no entries".into()));
        }
        if self.max_relative_error <= tolerance {
            Ok(())
        } else {
            Err(Error::Solver(format!(
                "gradcheck: relative error {:.3e} > {tolerance:.1e} at {:?}",
                self.max_relative_error, self.worst
            )))
        }
    }
}

/// Linear loss `Σ weights · x_T` on the final state of a rollout.
pub fn linear_loss(state: &State, weights: &StateGrad) -> Result<Real> {
    let mut loss = 0.0;
    for &field in StateField::ALL {
        let w = weights.get(field);
        if w.is_empty() {
            continue;
        }
        let x = field.read(state)?;
        if x.len() != w.len() {
            return Err(Error::Solver(format!(
                "loss weights for {field:?}: {} scalars, state has {}",
                w.len(),
                x.len()
            )));
        }
        loss += x.iter().zip(w).map(|(a, b)| a * b).sum::<Real>();
    }
    Ok(loss)
}

/// Loss of a fresh rollout, stepping the same solver object.
fn rollout_loss<D: Differentiable>(
    solver: &mut D,
    model: &Model,
    initial: &State,
    controls: &[Control],
    contacts: &Contacts,
    dt: Real,
    weights: &StateGrad,
) -> Result<Real> {
    let mut a = initial.clone_host()?;
    let mut b = initial.clone_host()?;
    for control in controls {
        solver.forward(model, &a, control, contacts, dt, &mut b)?;
        std::mem::swap(&mut a, &mut b);
    }
    linear_loss(&a, weights)
}

/// Analytic gradients of `Σ weights · x_T` through `controls.len()` steps.
pub fn rollout_gradients<D: Differentiable>(
    solver: &mut D,
    model: &Model,
    initial: &State,
    controls: &[Control],
    contacts: &Contacts,
    dt: Real,
    weights: &StateGrad,
) -> Result<TrajectoryGrads> {
    let run = rollout(solver, model, initial, controls, contacts, dt)?;
    backward(
        solver,
        model,
        &run,
        &final_seeds(controls.len(), weights.clone()),
    )
}

/// Compare the adjoint gradient of `Σ weights · x_T` with finite differences
/// over every scalar of `inputs`, re-stepping the same solver object.
pub fn check_rollout<D: Differentiable>(
    solver: &mut D,
    model: &mut Model,
    initial: &State,
    controls: &mut [Control],
    contacts: &Contacts,
    dt: Real,
    weights: &StateGrad,
    inputs: &[Input],
    config: GradCheckConfig,
) -> Result<GradCheckReport> {
    let grads = rollout_gradients(solver, model, initial, controls, contacts, dt, weights)?;
    let mut pairs: Vec<(Input, Option<usize>, usize, Real, Real)> = Vec::new();
    for &input in inputs {
        match input {
            Input::State(field) => {
                let base = field.read(initial)?;
                let analytic = grads.initial.get(field);
                let mut probe = initial.clone_host()?;
                for i in 0..base.len() {
                    let numeric = derivative(
                        |value| {
                            let mut values = base.clone();
                            values[i] = value;
                            field.write(&mut probe, &values)?;
                            rollout_loss(solver, model, &probe, controls, contacts, dt, weights)
                        },
                        base[i],
                        config.step,
                    )?;
                    pairs.push((input, None, i, entry(analytic, i), numeric));
                }
            }
            Input::Control(field) => {
                for t in 0..controls.len() {
                    let base = field.read(&controls[t])?;
                    let analytic = grads.controls[t].get(field).to_vec();
                    for i in 0..base.len() {
                        let numeric = derivative(
                            |value| {
                                let mut values = base.clone();
                                values[i] = value;
                                field.write(&mut controls[t], &values)?;
                                let loss = rollout_loss(
                                    solver, model, initial, controls, contacts, dt, weights,
                                );
                                field.write(&mut controls[t], &base)?;
                                loss
                            },
                            base[i],
                            config.step,
                        )?;
                        pairs.push((input, Some(t), i, entry(&analytic, i), numeric));
                    }
                }
            }
            Input::Model(field) => {
                let base = field.read(model)?;
                let analytic = grads.model.get(field).to_vec();
                for i in 0..base.len() {
                    let numeric = derivative(
                        |value| {
                            let mut values = base.clone();
                            values[i] = value;
                            field.write(model, &values)?;
                            let loss = rollout_loss(
                                solver, model, initial, controls, contacts, dt, weights,
                            );
                            field.write(model, &base)?;
                            loss
                        },
                        base[i],
                        config.step,
                    )?;
                    pairs.push((input, None, i, entry(&analytic, i), numeric));
                }
            }
        }
    }
    Ok(report(&pairs, config.floor))
}

fn entry(values: &[Real], i: usize) -> Real {
    values.get(i).copied().unwrap_or(0.0)
}

fn report(pairs: &[(Input, Option<usize>, usize, Real, Real)], floor: Real) -> GradCheckReport {
    let scale = pairs.iter().fold(0.0_f64, |m, p| m.max(p.4.abs()));
    let mut out = GradCheckReport {
        checked: pairs.len(),
        scale,
        ..GradCheckReport::default()
    };
    for &(input, step, index, analytic, numeric) in pairs {
        let error = relative_error(analytic, numeric, floor * scale);
        if out.worst.is_none() || error > out.max_relative_error {
            out.max_relative_error = error;
            out.worst = Some(Mismatch {
                input,
                step,
                index,
                analytic,
                numeric,
                relative_error: error,
            });
        }
    }
    out
}

/// Compare an analytic Jacobian with [`fd_jacobian`] of `f` at `x`.
pub fn check_jacobian(
    analytic: &[Real],
    f: impl FnMut(&[Real]) -> Result<Vec<Real>>,
    x: &[Real],
    config: GradCheckConfig,
) -> Result<(Real, usize)> {
    let numeric = fd_jacobian(f, x, config.step)?;
    if numeric.len() != analytic.len() {
        return Err(Error::Solver(format!(
            "check_jacobian: analytic has {} entries, numeric {}",
            analytic.len(),
            numeric.len()
        )));
    }
    let scale = numeric.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut worst = (0.0, 0);
    for (i, (&a, &n)) in analytic.iter().zip(&numeric).enumerate() {
        let error = relative_error(a, n, config.floor * scale);
        if error > worst.0 {
            worst = (error, i);
        }
    }
    Ok(worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivative_is_fourth_order_accurate() {
        let exact = 3.0_f64.cos() * 2.0 * 1.5_f64.exp();
        let numeric = derivative(|x| Ok(x.sin() * 2.0 * 1.5_f64.exp()), 3.0, 1e-3).unwrap();
        assert!((numeric - exact).abs() < 1e-9, "{numeric} vs {exact}");
    }

    #[test]
    fn fd_jacobian_matches_closed_form() {
        let x = [0.4, -1.3];
        let jac = fd_jacobian(
            |v| Ok(vec![v[0] * v[1], v[0].exp(), v[1].powi(3)]),
            &x,
            1e-4,
        )
        .unwrap();
        let exact = [x[1], x[0], x[0].exp(), 0.0, 0.0, 3.0 * x[1] * x[1]];
        for (a, b) in jac.iter().zip(exact) {
            assert!((a - b).abs() < 1e-10, "{jac:?}");
        }
    }

    #[test]
    fn relative_error_uses_the_floor() {
        assert_eq!(relative_error(1.0, 1.0, 0.0), 0.0);
        assert!((relative_error(1.0, 1.1, 0.0) - 0.1 / 1.1).abs() < 1e-15);
        assert!((relative_error(1e-12, 0.0, 1.0) - 1e-12).abs() < 1e-24);
    }
}
