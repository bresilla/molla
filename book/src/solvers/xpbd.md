# XPBD

[`XpbdSolver`](https://docs.rs/molla/latest/molla/solvers/struct.XpbdSolver.html)
is molla's **eXtended Position-Based Dynamics** solver — the workhorse
for rigid contacts, distance / bending constraints, equality
constraints (`CONNECT` / `WELD`), particles, and ropes.

Reference: Müller, Macklin, Chentanez, Jakob, Kim,
*Detailed Rigid Body Simulation with Extended Position-Based Dynamics*
(Eurographics 2020).

```rust,ignore
use molla::solvers::{XpbdSolver, Solver};

let mut solver = XpbdSolver::new_cpu()                  // or new_gpu(&engine, body_count)
    .with_iterations(4)        // position iterations per substep
    .with_substeps(1);

pipeline.collide(&mut contacts, &state, &model)?;
solver.step(&model, &state_in, &control, &contacts, dt, &mut state_out)?;
```

## Algorithm

Each substep:

1. **Predict** positions + rotations from velocities + gravity
   (semi-implicit-ish, like [SemiImplicit](./semi_implicit.md)).
2. **Position projection** — for every constraint, project the
   predicted state toward feasibility:
   - Rigid contacts (per-body Jacobi).
   - Distance constraints (cloth edges, rope segments).
   - Spring strain limits (post-soft non-linear clamp).
   - Equality constraints (`CONNECT` / `WELD`).
   - Cable bending hinges.
   - Particle self-collision via spatial hash.
3. **Velocity recovery** — linear from `(p_new − p_old) / dt`, angular
   from the rotation vector of the quaternion delta.
4. **Velocity projection** — restitution along contact normals, then
   sliding, rolling and torsional friction on the last sweep.

## Per-body Jacobi projection

The rigid-body contact projection is the central novelty over plain
PBD. For each contact `(a, b, p, n, depth)`:

```text
# Lever arms from each body's COM in world to the contact point:
r_a = p − (body_q[a].pos + body_q[a].rot · body_com[a])
r_b = p − (body_q[b].pos + body_q[b].rot · body_com[b])

# Generalised inverse mass: linear + (r × n)ᵀ I⁻¹ (r × n) angular.
w_a = inv_mass_a + (r_a × n)ᵀ · I⁻¹_a · (r_a × n)
w_b = inv_mass_b + (r_b × n)ᵀ · I⁻¹_b · (r_b × n)
λ   = -depth / (w_a + w_b)

# Linear push apart:
body_q[a].pos −= n · (λ · inv_mass_a)
body_q[b].pos += n · (λ · inv_mass_b)

# Angular correction via small-rotation update:
Δθ_a = I⁻¹_a · (r_a × n) · λ
Δθ_b = I⁻¹_b · (r_b × n) · λ
body_q[a].rot = small_rot_apply(body_q[a].rot, Δθ_a)
body_q[b].rot = small_rot_apply(body_q[b].rot, Δθ_b)
```

The `(r × n)` term is the **angular Jacobian** of the contact
constraint. Without it, contacts wouldn't transmit torque — a ball
landing off-centre on a box wouldn't make the box rotate.

### Why "Jacobi" (not Gauss-Seidel)?

The GPU kernel iterates contacts **per body** in parallel: each thread
writes to its own body's pose. Two contacts that share a body would
write-race in Gauss-Seidel; Jacobi avoids this by accumulating
position / orientation deltas across all of a body's contacts in a
per-thread accumulator before committing. This sacrifices the per-
iteration convergence of Gauss-Seidel but is **fully parallel** on
GPU.

The CSR `body_contact_offsets` + `body_contact_indices` (built by the
collision pipeline) gives each body O(1) access to its contact list,
with the sign-bit trick `B_SIDE_BIT = 0x8000_0000` distinguishing the
`a` / `b` side without per-body lookups.

### Contact points between narrow phases

A contact is found once and then used in every iteration and substep, so
its point has to move with the shapes. How it moves depends on the shape:

- **Hulls, boxes, meshes:** the point is fixed in the body.
- **Balls and capsules:** the nearest point of the core (centre or axis
  segment) moves with the body; the surface lies its distance further
  along the contact normal. Spin does not carry the point around.
- **Cylinders and cones:** the point follows the swing of the axis, not
  the spin about it.

A ball that spins at 40 rad/s on a frictionless floor keeps its spin for
10 s to 1e-9 of it.

### Friction

A contact that sticks is held in the position pass by the two body points
that touched first. The rest happens in the velocity pass: sliding,
rolling and torsional friction, each at most its coefficient times the
push that the contact took in the position pass, `λ_n / dt`. A ball
pressed to the floor with three times its weight is braked four times as
hard as by its weight alone.

#### Known limits of friction

**Hits.** At a hit the position pass takes only part of the falling
speed, up to the surface. The velocity pass takes the rest as
restitution, and no friction goes with that part. The published method
has the same gap: its dynamic friction is bounded by the normal force of
the position pass (Müller et al. 2020, eq. 30), and restitution follows
as an impulse of its own (eq. 34). A smaller step does not close it.
One body, one hit, no restitution, 12 iterations, 1/1920 s, against the
exact impulse:

| hit | spin off by | speed off by (of the speed before) |
|-----|-------------|------------------------------------|
| ball grips | 10.4 % | 1.6 % |
| ball slides | 49.8 % | 4.3 % |
| smooth box edge | 0.2 % | 0.3 % |
| box edge grips | 11.7 % | 18.1 % |
| box edge, slanted, trailing | 0.5 % | 6.6 % |
| box edge, slanted, leading | 298 % | 47.5 % |
| box edge slides | 1.0 % | 8.5 % |
| box edge, spinning | 5.7 % | 1.7 % |

Where the spin or path after a hit matters, use `RigidWorld`.

**Creep.** A box pushed with 98 % of what friction can hold creeps by
146 mm in 2 s (8 iterations, 1/240 s).
Two boxes piled on a 20 degree slope with friction 0.5 slide up to 0.87 m
in 5 s, where one box alone stays to 0.1 µm.

**Turning bodies.** A kinematic body drags and pushes with its linear
velocity only. A box on a turntable of 1 rad/s stays where it is while the
table turns under it.

**Momentum.** The share of a push is worked out per body, so two bodies
that touch several others do not get equal and opposite parts. A free
pile of eight cubes loses 6 to 10 % of its momentum.

**Leaving a wall.** Overlap that is left when a press ends is pushed out
in the next step. A 1 kg box pressed to a wall with 40 N and then pulled
off is 8.4 mm ahead of free flight after 0.2 s at 4 iterations and
1/240 s, 0.9 mm at 8.

## Distance, spring, cable bending

For each spring `(a, b, rest, α, max_stretch)`:

```text
d = |p_b − p_a|; n = (p_b − p_a) / d
C = d − rest
λ = −C / (w_a + w_b + α / dt²)               (XPBD time-step rescaling)
Δp_a = -λ · w_a · n
Δp_b = +λ · w_b · n
```

The XPBD compliance `α` (m/N) replaces the iteration-dependent
"effective stiffness" of plain PBD: same `α` → same physical
stiffness regardless of iteration count.

**Strain limit**: after the soft pass, a separate non-linear projection
caps `|d − rest| ≤ rest · max_stretch`. Setting `max_stretch = 0`
makes the spring perfectly inextensible regardless of `α`.

**Bending hinges** (cable polyline, Stage 20.2): a per-triple
`(v_prev, v_mid, v_next)` discrete hinge energy
`E_b = ½ · k_b · (2·sin(θ/2))²` is folded in via the per-vertex CSR
`vertex_cable_bending_*`.

## Equality (CONNECT / WELD)

```text
CONNECT: 3 positional constraints between two anchor points.
WELD:    6 constraints — position + orientation.
```

The post-substep equality pass solves them via XPBD compliance: stiff
default (`α ≈ 1e-7`) for the rigid case, softer for breakable welds.
The GPU `XpbdEqualityKernel` runs the projection.

## Particle self-collision

For dense particle clouds (cloth, gels) the solver runs a
**spatial-hash broad phase** over particles each substep, then
projects pairs whose centre distance is below `2 · radius`:

```text
For each particle pair (i, j) with |p_i − p_j| < r_i + r_j:
    pen = r_i + r_j − |p_i − p_j|
    n = (p_j − p_i) / |...|
    Δp_i = -pen · w_i / (w_i + w_j) · n
    Δp_j = +pen · w_j / (w_i + w_j) · n
```

The spatial-hash grid resolution matches the median particle radius;
particles with `ParticleFlags::ACTIVE = 0` are skipped. The
[`crate::geometry::SpatialHash`](../geometry/spatial_hash.md) is the
shared primitive (also used by MPM and the soft VT contact pipeline).

## Configuration

```rust,ignore
pub struct XpbdSolver {
    pub position_iterations: usize,    // default 4
    pub substeps: usize,               // default 1
    backend: XpbdBackend,
}

impl XpbdSolver {
    pub fn new_cpu() -> Self;
    pub fn new_gpu(engine: &Engine, body_count: u32) -> Result<Self>;
    pub fn with_iterations(self, n: usize) -> Self;
    pub fn with_substeps(self, n: usize) -> Self;
    pub fn is_gpu(&self) -> bool;
}
```

- `position_iterations`: more iterations stiffen multi-body stacks
  (each iter pushes one contact-graph hop further apart). Default 4
  works for ~5-high stacks; raise to 8–12 for tall stacks.
- `substeps`: internal substep count. **Limitation**: the contact set
  is fixed across all substeps (no re-collision). For high-rate
  contact workloads, the external substep loop is the right pattern
  (see [overview](./overview.md#sub-stepping-pattern)).

## GPU kernels

| kernel | shader | role |
|--------|--------|------|
| `XpbdKernel` | [`xpbd.wgsl`](https://github.com/molla/molla/blob/main/crates/molla-kernels/shaders/xpbd.wgsl) | rigid-body predict + per-body Jacobi contact projection + velocity recovery |
| `XpbdEqualityKernel` | [`xpbd_equality.wgsl`](https://github.com/molla/molla/blob/main/crates/molla-kernels/shaders/xpbd_equality.wgsl) | CONNECT / WELD post-step projection |
| `XpbdParticlesKernel` | [`xpbd_particles.wgsl`](https://github.com/molla/molla/blob/main/crates/molla-kernels/shaders/xpbd_particles.wgsl) | particles + springs + strain limit + plane collision + velocity recovery |

The particle kernel is **lazily constructed** on the first step that
has particles, so rigid-only models pay no compile cost. Inside the
particle kernel the spring colour passes are dispatched serially
(one pass per colour class), with the within-colour parallel reads /
writes that the colouring guarantees are race-free.

## Substepping

`with_substeps(n)` runs `n` inner substeps of `dt/n`, ping-ponging
between `state_out` and a host-side scratch state. Each substep uses
the same caller-supplied contact set — fine for slow-contact
workloads (a Free-flying body on a static floor), and the forces of the
input state act in every one of them. For fast-
contact stacks the right pattern is external (collide + step in a
loop). See `tests/xpbd_boxes.rs::external_substeps_box_stack` for the
recommended pattern.

## Differentiability

`XpbdSolver` has no adjoint. The solvers that do are listed in
[Differentiable stepping](../autograd/differentiable.md).
