# Analysis queries

`molla_solvers::analysis` gathers the queries a controller asks of a model
in its current state, over the whole model's joint space (`joint_dof_total`
columns, every articulation at once). They read `state` and never step it.

| query | MuJoCo | returns |
|-------|--------|---------|
| `point_jacobian(model, state, body, p)` | `mj_jac` | `Jacobian` of a world point moving with `body` |
| `body_jacobian`, `body_com_jacobian` | `mj_jacBody`, `mj_jacBodyCom` | the same at the frame origin or the COM |
| `site_jacobian` | `mj_jacSite` | the same at a site |
| `point_jacobian_dot`, `site_jacobian_dot` | `mj_jacDot` | `J̇` at the state's `q̇` |
| `full_mass_matrix(model, state)` | `mj_fullM` | `M(q)` with armature, `n × n` row-major |
| `bias_forces(model, state)` | `qfrc_bias` | `c(q, q̇)`: Coriolis, centrifugal and gravity |
| `inverse(model, state, control, q̈)` | `mj_inverse` | `InverseDynamics { total, passive, applied }` |
| `integrate_coords`, `differentiate_coords` | `mj_integratePos`, `mj_differentiatePos` | coordinates moved by `q̇ dt`, and back |

## Jacobians

A `Jacobian` holds `linear` (`jacp`) and `angular` (`jacr`), each
`3 × dofs` row-major. `mul(q̇)` gives the point velocity and the angular
velocity; `transpose_mul(f, τ)` gives the joint forces of a world force at
the point plus a world torque. Columns follow `eval_body_velocities`, so
`J q̇` equals the body twists exactly. A jointless dynamic body moves with
its own world dofs, outside joint space, and contributes no columns.

```rust,ignore
use molla_solvers::analysis::{site_jacobian, site_jacobian_dot};

let j = site_jacobian(&model, &state, tool)?;
let jd = site_jacobian_dot(&model, &state, tool)?;
let (v, w) = j.mul(state.joint_qd.host()?);
```

## Inverse dynamics

```text
total   = M q̈ + c − passive
passive = springs + gravity compensation + fluid − (joint_friction + control.joint_damping) q̇
applied = Jᵀ (state.body_f + control.body_external_f)
```

`total` is MuJoCo's `qfrc_inverse`: every non-passive joint force the
motion needs. `actuation()` is `total − applied`, the effort left for
actuators and `control.joint_force`. Drives, limits, contacts and equality
constraints are not included.

## Articulation view

`ArticulationView` is Newton's batched view: one row per articulation that
owns a joint matching a name pattern (`*` any run, `?` one character), in
world order. Every row must match the same joint types, body count and
actuator count.

```rust,ignore
use molla_solvers::analysis::ArticulationView;

let arms = ArticulationView::new(&model, "*/arm/j*")?
    .with_bodies(&model, "*/arm/hand")?
    .with_actuators(&model, "*/arm/motor*")?;
arms.set_joint_q(&mut state, &q_rows)?;
let hands = arms.body_poses(&state)?;
arms.scatter_ctrl(&ctrl_rows, &mut ctrl)?;
```

Values are row-major, one row per articulation. Writing coordinates does
not refresh body poses; run `eval_fk` afterwards. Names come from
`ModelBuilder::set_body_name` and `set_joint_name`; actuators use their
own names.

## Checks

`crates/molla-solvers/tests/analysis.rs` (`make test-model-layer`) checks
these queries on:

- a 7-dof arm;
- a free-base quadruped with a ball-jointed head;
- a model with prismatic, ball, reversed hinge, D6 and cable joints.

The checks are:

- Jacobians against central differences of forward kinematics (1e-7);
- `J̇` against differences of `J` along `q̇` (1e-6);
- `½ q̇ᵀ M q̇` against the kinetic energy of the bodies;
- `inverse(forward(τ)) = τ` against Featherstone to 1e-9, with armature,
  friction, springs and wrenches;
- the batched view across worlds.
