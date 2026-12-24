# Joint mimic

A **joint equality** couples two 1-DoF joints (`Revolute` or
`Prismatic`) so the **driven** joint follows a quartic polynomial of the
**driver** joint. It is one row of the equality table, next to the
`Connect` and `Weld` rows, with type `EqualityType::Joint`:

```text
q[driven] = c0 + c1·q[driver] + c2·q[driver]² + c3·q[driver]³ + c4·q[driver]⁴
```

## API

```rust,ignore
pub fn add_equality_joint(
    &mut self,
    driven: JointId,      // coordinate that is overwritten
    driver: JointId,      // coordinate that is read
    polycoef: [Real; 5],  // [c0, c1, c2, c3, c4]
) -> Result<usize>;       // equality row index
```

It returns an error when a joint id is out of range, both ids are the same
joint, either joint is not `Revolute`/`Prismatic`, or a coefficient is
not finite. The row's world is the driven joint's world.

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

## Solver support

Only the CPU `FeatherstoneSolver` integrates `Joint` rows. Every other
`Solver::step` (XPBD, semi-implicit, VBD, barrier, GPU Featherstone)
returns an error when the model holds an enabled `Joint` row.

Featherstone applies the rows in row order before and after each
integration step, so every output state satisfies the coupling exactly:

```text
for each enabled Joint row r:
    x = q[driver]
    q[driven]  = poly(x)
    qd[driven] = poly'(x) · qd[driver]
```

The driver receives no reaction force, and the driven joint follows the
polynomial even past its own limits. With island activation
(`step_active_articulations`) a row whose two joints fall in different
activation states is rejected.

## Examples

| Use case | `polycoef` |
|----------|------------|
| Identity `q_b = q_a` | `[0, 1, 0, 0, 0]` |
| Linear with bias `c0 + c1·q` | `[c0, c1, 0, 0, 0]` |
| Antiparallel gripper fingers | `[0, -1, 0, 0, 0]` |
| Gear ratio 2:1 | `[0, 2, 0, 0, 0]` |
| 4-bar linkage (quadratic fit) | `[0, 1.0, -0.05, 0, 0]` |

For a tendon-driven hand, use a [CABLE joint](./joints_cable.md) or
model the tendon explicitly as particles.
