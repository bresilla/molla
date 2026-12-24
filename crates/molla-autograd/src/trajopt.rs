//! iLQR on the step Jacobians of a [`Differentiable`].
//!
//! The state `x` packs chosen `State` arrays and the control `u` chosen
//! `Control` arrays. Every rollout steps the given solver object; every
//! linearisation comes from its adjoint.

use std::cell::RefCell;

use molla_core::{Error, Result};
use molla_math::Real;
use molla_optim::{IlqrConfig, IlqrLinearization, IlqrResult, IlqrSolver, IlqrTerminal};
use molla_sim::{Contacts, Control, Model, State};

use crate::differentiable::{
    ControlField, Differentiable, StateField, clone_control, pack_state, unpack_control,
    unpack_state,
};

/// Diagonal quadratic tracking cost on the packed state and control.
#[derive(Clone, Debug, PartialEq)]
pub struct QuadraticCost {
    /// Target packed state.
    pub target: Vec<Real>,
    /// Running state weights.
    pub state_weight: Vec<Real>,
    /// Running control weights.
    pub control_weight: Vec<Real>,
    /// Terminal state weights.
    pub terminal_weight: Vec<Real>,
}

impl QuadraticCost {
    fn stage(&self, x: &[Real], u: &[Real]) -> Real {
        let state: Real = (0..x.len())
            .map(|i| self.state_weight[i] * (x[i] - self.target[i]).powi(2))
            .sum();
        let control: Real = (0..u.len())
            .map(|i| self.control_weight[i] * u[i] * u[i])
            .sum();
        0.5 * (state + control)
    }

    fn terminal(&self, x: &[Real]) -> Real {
        0.5 * (0..x.len())
            .map(|i| self.terminal_weight[i] * (x[i] - self.target[i]).powi(2))
            .sum::<Real>()
    }

    fn diagonal(weights: &[Real]) -> Vec<Real> {
        let n = weights.len();
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            out[i * n + i] = weights[i];
        }
        out
    }
}

/// A trajectory optimisation problem over a solver.
pub struct Problem<'a> {
    pub model: &'a Model,
    /// Initial state; arrays outside `x` are taken from it at every step.
    pub initial: &'a State,
    /// Control template; arrays outside `u` are taken from it at every step.
    pub control: &'a Control,
    pub contacts: &'a Contacts,
    pub dt: Real,
    pub x: &'a [StateField],
    pub u: &'a [ControlField],
    pub cost: &'a QuadraticCost,
    /// Box bounds on `u`.
    pub bounds: Option<(&'a [Real], &'a [Real])>,
}

struct Stepper<'p, 'a, D: Differentiable> {
    solver: &'p mut D,
    problem: &'p Problem<'a>,
    input: State,
    output: State,
    control: Control,
    error: Option<Error>,
}

impl<D: Differentiable> Stepper<'_, '_, D> {
    fn load(&mut self, x: &[Real], u: &[Real]) -> Result<()> {
        unpack_state(&mut self.input, self.problem.x, x)?;
        unpack_control(&mut self.control, self.problem.u, u)
    }

    fn step(&mut self, x: &[Real], u: &[Real]) -> Result<(Vec<Real>, D::Record)> {
        self.load(x, u)?;
        let p = self.problem;
        let record = self.solver.forward(
            p.model,
            &self.input,
            &self.control,
            p.contacts,
            p.dt,
            &mut self.output,
        )?;
        Ok((pack_state(&self.output, p.x)?, record))
    }

    fn linearize(&mut self, x: &[Real], u: &[Real]) -> Result<(Vec<Real>, Vec<Real>)> {
        let (_, record) = self.step(x, u)?;
        let p = self.problem;
        let lin = self
            .solver
            .linearize(p.model, &record, &self.output, &self.control, p.x, p.u)?;
        Ok((lin.fx, lin.fu))
    }

    fn fail(&mut self, error: Error, len: usize) -> Vec<Real> {
        self.error.get_or_insert(error);
        vec![Real::NAN; len]
    }
}

/// Minimise `problem.cost` from `u_init` with iLQR on the solver's adjoint.
pub fn ilqr<D: Differentiable>(
    solver: &mut D,
    problem: &Problem<'_>,
    u_init: &[Vec<Real>],
    config: &IlqrConfig,
) -> Result<IlqrResult> {
    let x0 = pack_state(problem.initial, problem.x)?;
    let nx = x0.len();
    let cost = problem.cost;
    let nu = u_init.first().map_or(0, Vec::len);
    if [
        cost.target.len(),
        cost.state_weight.len(),
        cost.terminal_weight.len(),
    ] != [nx; 3]
        || cost.control_weight.len() != nu
    {
        return Err(Error::Solver(
            "ilqr: cost sizes do not match x and u".into(),
        ));
    }
    let stepper = RefCell::new(Stepper {
        solver,
        problem,
        input: problem.initial.clone_host()?,
        output: problem.initial.clone_host()?,
        control: clone_control(problem.control)?,
        error: None,
    });
    let result = IlqrSolver::solve(
        &x0,
        u_init,
        problem.bounds,
        config,
        |x, u, _| {
            let mut s = stepper.borrow_mut();
            match s.step(x, u) {
                Ok((next, _)) => next,
                Err(e) => s.fail(e, nx),
            }
        },
        |x, u, _| cost.stage(x, u),
        |x| cost.terminal(x),
        |x, u, _| {
            let mut s = stepper.borrow_mut();
            let (fx, fu) = match s.linearize(x, u) {
                Ok(lin) => lin,
                Err(e) => (s.fail(e, nx * nx), vec![Real::NAN; nx * nu]),
            };
            IlqrLinearization {
                fx,
                fu,
                lx: (0..nx)
                    .map(|i| cost.state_weight[i] * (x[i] - cost.target[i]))
                    .collect(),
                lu: (0..nu).map(|i| cost.control_weight[i] * u[i]).collect(),
                lxx: QuadraticCost::diagonal(&cost.state_weight),
                lux: vec![0.0; nu * nx],
                luu: QuadraticCost::diagonal(&cost.control_weight),
            }
        },
        |x| IlqrTerminal {
            lx: (0..nx)
                .map(|i| cost.terminal_weight[i] * (x[i] - cost.target[i]))
                .collect(),
            lxx: QuadraticCost::diagonal(&cost.terminal_weight),
        },
    );
    if let Some(error) = stepper.into_inner().error {
        return Err(error);
    }
    Ok(result)
}
