# Differentiable stepping

`molla-autograd` defines one contract for differentiating a solver step,
`Differentiable`:

```rust
pub trait Differentiable {
    type Record;
    fn forward(&mut self, model: &Model, state_in: &State, control: &Control,
               contacts: &Contacts, dt: Real, state_out: &mut State)
        -> Result<Self::Record>;
    fn vjp(&mut self, model: &Model, record: &Self::Record, adjoint: &StateGrad)
        -> Result<StepGrads>;
    fn linearize(/* ... */) -> Result<Linearization>; // provided: one VJP per row
}
```

`forward` is the solver's own step, so a rollout through a `Differentiable`
produces the same states, bit for bit, as stepping the solver directly.
`vjp` takes the gradient of a loss with respect to the output state and
returns the gradients with respect to the input state, the control and the
model parameters (`StepGrads { state, control, model }`).

## Gradient layout

Gradients are flat `Vec<Real>` arrays named after the arrays they
differentiate (`StateGrad::joint_q`, `ControlGrad::body_external_f`,
`ModelGrad::body_inertia`, ...). Element layouts:

| element | scalars |
|---|---|
| `Transform` (`body_q`) | position xyz, rotation quaternion xyzw |
| `SpatialVector` (`body_qd`, `body_f`) | linear xyz, angular xyz |
| `Mat3` (`body_inertia`) | column-major |

An empty array means the adjoint does not differentiate that input.
`StateField`, `ControlField` and `ModelField` name the arrays and read or
write them as flat scalars.

## Trajectories

```rust
let run = rollout(&mut solver, &model, &state0, &controls, &contacts, dt)?;
let grads = backward(&mut solver, &model, &run, &final_seeds(steps, dl_dxt))?;
// grads.initial, grads.controls[t], grads.model
```

## Gradient checking

`gradcheck::check_rollout` compares the adjoint gradient of the linear loss
`Σ w · x_T` with finite differences of the same solver object, over every
scalar of the chosen inputs (initial state arrays, every step's control
arrays, model parameter arrays). It uses the fourth-order central stencil
with `h = 1e-4 · max(1, |x|)` and reports the largest relative error
`|a - n| / max(|a|, |n|, 1e-6 · scale)`. `fd_gradient`, `fd_jacobian` and
`check_jacobian` cover functions outside a rollout. Every adjoint in molla is
checked with these helpers; no crate carries its own finite-difference code.

## Semi-implicit rigid bodies

`semi_implicit::{record, vjp}` is the adjoint of `SemiImplicitSolver`'s step
(Newton's `integrate_rigid_body`). It differentiates the output poses and
twists with respect to the input poses, twists and wrenches, the external
body wrenches of the control, and the model's COM offsets, inertia, inverse
inertia, inverse mass, gravity and angular damping. The test suite checks it
against Warp's tape over Newton's integrator (to 1e-12) and against finite
differences through 40 solver steps.

## Trajectory optimisation

`trajopt::ilqr` runs `molla_optim::IlqrSolver` on a `Differentiable`: every
rollout steps the solver, every linearisation comes from its adjoint. The
state packs chosen `StateField`s and the control chosen `ControlField`s; the
cost is a diagonal quadratic tracking cost (`QuadraticCost`).
