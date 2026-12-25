# Featherstone adjoint

`FeatherstoneSolver` implements [`Differentiable`](./differentiable.md)
(`crates/molla-autograd/src/featherstone.rs`). `forward` calls the solver's own
`step`, one recorded call per substep, so a differentiable rollout produces the
same states, bit for bit, as plain stepping.

## What is differentiated

Per substep the CPU step computes

```text
q̈  = M(q)⁻¹ (τ(q, q̇, u) − ID(q, q̇, 0; g, f_ext))
q̇' = cap((q̇ + q̈ dt) · max(0, 1 − d dt))
q'  = q + q̇' dt
```

and the VJP walks it backwards:

- `M` (with armature) and `ID` are evaluated by a world-frame RNEA built from
  the model's joint frames. `∂ID/∂q` and `∂ID/∂q̇` come from forward-mode
  tangents of that RNEA. Under `δq_k` every body below joint `k` moves by the
  twist `S_k`. Motion columns change as `S_k × S_j` and inertias as
  `S_k ×* I − I (S_k × ·)`. Gravity and external wrenches pick up the moment
  arm `δc × F`. Then `∂q̈ = M⁻¹ (∂τ − ∂ID)`, following Carpentier and Mansard
  (2018).
- `τ` is `joint_force` plus the explicit PD or effort drive, minus viscous
  friction `μ q̇`. The motor cap and the effort cap zero the derivative while
  they clamp.
- Output seeds on `body_q` (pose) and `body_qd` (COM twist) are mapped back to
  joint seeds through forward kinematics.

## Gradients returned

| group | arrays |
|---|---|
| state | `joint_q`, `joint_qd`, `body_f` (`body_q`, `body_qd` inputs are overwritten by FK, so their gradient is zero) |
| control | `joint_force`, `joint_target_pos`, `joint_target_vel`, `body_external_f` |
| model | `gravity`, `joint_armature`, `joint_friction` |

## Supported features

Revolute, prismatic and fixed joints; substeps; explicit drives
in every target mode; motor and effort caps; velocity caps; world-frame body
wrenches.

`forward` returns an error for:

- contacts, the GPU backend, RK4, symplectic Euler and implicit gyroscopic integration, and
  stable motor feedback;
- multi-DoF and cable joints, reversed and disabled joints, finite joint limits;
- equality constraints (connect, weld, joint), muscles, joint compliance;
- kinematic or fixed bodies, and bodies without a joint;
- acceleration motors, brakes and global body damping.

## Tests

`crates/molla-autograd/tests/featherstone_adjoint.rs` (lane `make test-autograd`):

- gradient checks (relative error under `1e-5`) through the solver object itself,
  on a pendulum, a cartpole and a 7-DoF arm with a fixed tool body, over every
  array in the table above;
- a substepped gradient check;
- bitwise equality of `rollout` and plain `step`;
- the rejection of unsupported features;
- an iLQR swing-up of the cartpole through `trajopt::ilqr`, with the pole
  actuator held at zero torque.
