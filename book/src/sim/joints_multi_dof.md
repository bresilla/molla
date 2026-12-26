# Ball / D6 / Distance

The three multi-DoF joint types are full reduced-coordinate citizens
of [Featherstone ABA](./featherstone.md): the same forward dynamics
that drives a chain of revolutes handles a 3-DoF ball or a 6-DoF D6,
with the motion subspace `S` growing to 3 or 6 columns and the per-
joint `D = Sᵀ I^A S` matrix becoming 3×3 or 6×6.

Each multi-DoF joint solves its `D` block by dense Cholesky, which keeps
the coupling of non-diagonal inertia (Free joints with COM offsets). The
distance constraint uses a velocity-level Lagrange multiplier, toggleable
per solver:

```rust,ignore
let solver = FeatherstoneSolver::new_cpu()
    .with_rigorous_distance(true);       // multiplier (vs hard clamp)
```

## Ball joint

```rust,ignore
JointType::Ball = 2   // (4 coords, 3 dofs)
b.add_joint_ball(parent, child, x_p, x_c) -> Result<JointId>;
```

3-DoF spherical joint — pure rotation, **no translation**. Coords are
a unit quaternion `(qx, qy, qz, qw)`; DoFs are body-frame angular
velocity `(ω_x, ω_y, ω_z)`. Joint-local transform:

```text
J(q) = R(quat(qx, qy, qz, qw))
```

Motion subspace (3 columns):

```text
        ┌ 0  0  0 ┐                ex, ey, ez = the world-axis frame
S_ang = │ ex ey ez│                  expressed in joint-world (one
        └         ┘                  column per angular DoF)
```

Featherstone integrates the quaternion via the same small-rotation
update as Free joints. Per-step quaternion re-normalisation keeps
drift bounded.

**Limits**: per-DoF lower / upper bounds in `joint_limit_lower / upper`
mean **per-axis angle limits** in the joint-local frame, applied as
projective clamps after the integration step. Set them via
`set_joint_limits(joint, [lo_x, lo_y, lo_z], [hi_x, hi_y, hi_z])`.

**Fast spins**: a step turns the joint by the Cayley rotation of its
end rate, `2·atan(|ω|·dt/2)`, which stays under half a turn however
fast the joint spins. A spin whose rate covers more than half a turn
per step, `|ω|·dt > π`, is beyond what one step resolves. When such a
step ends on a rotation the limits also allow through another Euler
chart, the stop does not fire and the joint passes its limit. With
`x` and `y` free and `z` limited to `±0.3`, for example, a rotation of
`π − 0.3` about `z` also reads as `(π, π, −0.3)`, so at `dt = 0.01` a
spin about `z` above `1323` rad/s passes the limit. Every such step at
a joint with angular limits is counted in `RowSolveStats::aliased`
(`RigidWorld::row_stats()`). Keep `|ω|·dt` under `π`, with smaller
steps or more substeps, wherever the limits must hold.

**Scaled stops**: a stop solve that still misses the limits, or ends
with more kinetic energy than the rates it started from, gives way to
a feasible scaling of those rates. Each such step is counted in
`RowSolveStats::scaled_stops`, and in `drastic_stop_scalings` when the
scaling keeps less than a thousandth of the rates. Rates that would
turn a limited joint more than `2/ε` in one step, where the Cayley
rotation lies within one ulp of a half turn, are an error instead: a
diverging integrator reaches them, and no scaling of them is a step.

**Use case**: humanoid shoulders, hips, wrists; closed-chain robotic
fingers. The Stage-17 humanoid demo uses Ball joints throughout the
spine and limbs and a single `Free` joint at the pelvis.

```rust,ignore
let humerus  = b.add_body(...);
let shoulder = b.add_joint_ball(torso, humerus, x_p, x_c)?;
b.set_joint_limits(shoulder,
    &[-PI/2.0, -PI/3.0, -PI/4.0],
    &[ PI/2.0,  PI/3.0,  PI/4.0])?;
```

## Distance joint

```rust,ignore
JointType::Distance = 5   // (7 coords, 6 dofs)
b.add_joint_distance(parent, child, x_p, x_c) -> Result<JointId>;
```

A 6-DoF "soft" pin between two anchor points with a `[min_distance,
max_distance]` constraint. Storage matches `Free` (7 coords, 6 dofs)
so the kinematics is identical; the **limit** is what makes it a
distance joint.

Limits live in the first per-DoF slot pair:

```rust,ignore
b.set_joint_limits(j, &[min_dist, ...], &[max_dist, ...])?;
//                     │                  │
//                     └──────────────────┴── first slot = anchor distance
```

The other 5 slots are normally unlimited (`NaN`).

The Stage-17.1 polish replaced the original "hard-clamp" projection
(`p ← p · L_target / ‖p‖` plus radial-velocity zeroing) with a
**velocity-level Lagrange multiplier** that satisfies the constraint
exactly to within solver tolerance. The hard clamp remains as a
fallback when the multiplier is numerically degenerate (collinear
anchors). The behaviour is toggleable via `with_rigorous_distance(bool)`
for A/B parity testing.

**Use case**: rope-like rigid links (a ball on a string with a
rigid-body ball), suspension bridge segments. For elastic ropes use
[CABLE joints](./joints_cable.md) or distance constraints between
particles.

## D6 joint

```rust,ignore
JointType::D6 = 6   // (7 coords, 6 dofs)
b.add_joint_d6(parent, child, x_p, x_c) -> Result<JointId>;
```

The "Swiss army knife" 6-DoF joint with **per-axis lock / limit**.
Coord layout matches `Free` / `Distance` (`[tx, ty, tz, qx, qy, qz, qw]`).
A locked DoF is encoded by setting `lower == upper == 0` in the
per-DoF limit arrays — no separate "lock" flag is needed.

```text
                  lower  upper       state
                  ─────  ─────       ─────
locked       :     0      0          DoF disabled (S column = 0)
unlimited    :    NaN    NaN         free motion
soft-limited :   -π/4    π/4         clamp + spring restoring force
```

The motion-subspace builder reads the limit pair and produces an
effective DoF count `≤ 6`. Locked DoFs are not integrated and don't
contribute to the per-joint `D` matrix.

D6 covers every joint pattern you'd otherwise need a fixed library
for:

|         | locked axes | unlocked axes | equivalent |
|---------|-------------|---------------|------------|
| Revolute (Z) | tx, ty, tz, ωx, ωy | ωz | `add_joint_revolute` |
| Prismatic (X) | ty, tz, ωx, ωy, ωz | tx | `add_joint_prismatic` |
| Universal | tx, ty, tz, ωz | ωx, ωy | (no dedicated type) |
| Cylindrical | tx, ty, ωy, ωz | tz, ωx | (no dedicated type) |
| Planar | tz, ωx, ωy | tx, ty, ωz | (no dedicated type) |

The Stage-17 multi-DoF Featherstone runs the same Cholesky on the
effective `D` matrix regardless of how many axes are locked. The
dedicated Revolute / Prismatic types remain in the API for clarity, but
mechanically D6 covers them.

## Reduced-coordinate dynamics

The Featherstone backward pass handles a joint with `n` DoFs as one
block:

```text
U   = I^A · S                          (6 × n)
D   = Sᵀ · U                           (n × n)
I^a = I^A − U · D⁻¹ · Uᵀ               (dense Cholesky on D)
```

After processing a joint, `I^a` is propagated to the parent. The
forward pass solves `D · q̈ = u − Uᵀ · a_p` with the same factor. A
single-DoF joint reduces to the scalar rank-1 update. Keeping the full
`D` block preserves the off-diagonal entries that couple linear and
angular DoFs, such as a Free joint with a COM offset.
