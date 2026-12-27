# Joint mimic

A **joint equality** couples two 1-DoF joints (`Revolute` or
`Prismatic`) so the **driven** joint follows a quartic polynomial of the
**driver** joint. It is one row of the equality table, next to the
`Connect` and `Weld` rows, with type `EqualityType::Joint`:

```text
q[driven] = c0 + c1·q[driver] + c2·q[driver]² + c3·q[driver]³ + c4·q[driver]⁴
```

The coupling works both ways: a torque on either joint moves both, and
the driver carries the driven joint's inertia through the polynomial's
slope, like a gear train.

## API

```rust,ignore
// ModelBuilder
pub fn add_equality_joint(
    &mut self,
    driven: JointId,      // coordinate that follows the polynomial
    driver: JointId,      // coordinate the polynomial is taken of
    polycoef: [Real; 5],  // [c0, c1, c2, c3, c4]
) -> Result<usize>;       // equality row index

// RigidScene; `None` removes the coupling
pub fn set_joint_equality(
    &mut self,
    driven: JointHandle,
    equality: Option<JointEquality>, // { driver, polycoef }
) -> Result<()>;
```

`add_equality_joint` returns an error when a joint id is out of range,
both ids are the same joint, either joint is not `Revolute`/`Prismatic`,
or a coefficient is not finite. The row's world is the driven joint's
world. A joint drives any number of others, and a driven joint may
drive further joints in a chain. `set_joint_equality` also refuses a
coupling whose driver chain leads back to the driven joint, with an
error naming the cycle.

Storage on `Model` (one entry per equality row; `-1` and zeros for
`Connect`/`Weld` rows):

```rust,ignore
pub equality_type:         Buffer<u32>,   // EqualityType::Joint == 2
pub equality_enabled:      Buffer<u32>,
pub equality_world:        Buffer<i32>,
pub equality_joint_driver: Buffer<i32>,
pub equality_joint_driven: Buffer<i32>,
pub equality_polycoef:     Buffer<Real>,  // 5 per row
```

## Which joint gives way

The **driven** joint always gives way. A `RigidScene` places every driven
joint on its driver, coordinate and rate, when the scene is built, a
coupling is set or changed, or a write (`import_state`, body poses and
rates, `set_generalized_velocities_with_wake`) moves either of its
joints. Writes to other bodies leave a held coupling as the solver left it:

```text
q[driven]  = poly(q[driver])
qd[driven] = poly'(q[driver]) · qd[driver]
```

So a start gap is closed at build, not over the first step, and changing
the polynomial of a running coupling moves the driven joint at once
without a jolt. When a write gives both joints values that contradict
the coupling, the driver's values stay and the driven joint's are
replaced. Chains are placed drivers first. Solver steps are never placed;
they hold the coupling themselves.

## Solver support

`RigidWorld` holds each coupling as an exact bilateral row in its
common constraint solve, with the row
`qd[driven] - poly'(q[driver]) · qd[driver]`, so the reaction reaches
the driver and the coupling does no work. After every step the
coordinates satisfy the polynomial to round-off. For a curved polynomial
(degree two and up) the solve repeats with the predicted driver rate
until the gap left after the step is below `1e-12` of
`1 + |q[driven]| + |poly|`; the driven rate is then the secant of the
polynomial over the last substep, which differs from the tangent
`poly'(q[driver]) · qd[driver]` by a term of order `h · poly'' · qd²`.
An Euler step cannot keep both; the coordinate is the one kept.

Couplings bring the common solve into every substep of a scene that
holds one. `ConvexConstraintSolver` holds `Joint` rows softly. Every
other `Solver::step` (plain `FeatherstoneSolver` CPU and GPU, XPBD,
semi-implicit, VBD, barrier) and the GPU `RigidWorld` return an error
naming the row when the model holds an enabled `Joint` row.

## Examples

| Use case | `polycoef` |
|----------|------------|
| Identity `q_b = q_a` | `[0, 1, 0, 0, 0]` |
| Linear with bias `c0 + c1·q` | `[c0, c1, 0, 0, 0]` |
| Antiparallel gripper fingers | `[0, -1, 0, 0, 0]` |
| Gear ratio 2:1 | `[0, 2, 0, 0, 0]` |
| 4-bar linkage (quadratic fit) | `[0, 1.0, -0.05, 0, 0]` |
| Differential side gear on the carrier, `±k` of the spider | `[0, ±k, 0, 0, 0]` |

For a tendon-driven hand, use a [CABLE joint](./joints_cable.md) or
model the tendon explicitly as particles.
