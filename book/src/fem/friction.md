# Coulomb friction (Stage 50)

Stage 50 is the follow-up to [Stage 49 Signorini contact](./signorini.md):
once the **normal** force \\( \lambda_n \\) is known via Lagrange
multipliers, **tangential** friction follows a Coulomb law that
constrains the friction force to lie inside a per-contact friction
disc.

The FEM-side implementation extends `crates/molla-fem/src/signorini.rs`
with `solve_augmented_system_with_friction` + `ContactPair` (carrying
the slave DoF, master normal, and an orthonormal tangent basis). Stage 50 v2
also exposes `FrictionState` plus separate static/kinetic coefficients
(`μ_s`, `μ_k`), while `with_friction(μ)` keeps the old `μ_s == μ_k` behaviour.
The 3-component multiplier per pair (1 normal + 2 tangents) shares a single
projected-Uzawa loop with the Stage 49 normal-only path. Particle/cloth-
side Coulomb friction has separate implementations in
`crates/molla-solvers/src/vbd_soft_contact.rs` and
`crates/molla-kernels/src/soft_vt_contact.rs` (position-form analogue
on different state types).

## The Coulomb friction model

For each active contact pair with normal multiplier \\( \lambda_n \ge 0 \\),
static friction coefficient \\( \mu_s \ge 0 \\), and kinetic friction coefficient
\\( \mu_k \ge 0 \\):

- **Sticking** (no slip):
  \\( |\boldsymbol\lambda_t| \le \mu_s \lambda_n \\) with the tangential
  velocity \\( v_t = 0 \\).
- **Sliding** (kinetic):
  \\( |\boldsymbol\lambda_t| = \mu_k \lambda_n \\) and
  \\( \boldsymbol\lambda_t = -\mu_k \lambda_n \, \hat v_t \\) (opposes
  motion).

The friction force lies inside the **Coulomb friction cone** of the
contact:

```text
                            λ_n
                            ↑
                            │
                            │   ─── static cone (μ_s slope)
                            │  /
                            │ /
                            │/_______________→
                                                |λ_t|
            (λ_t, λ_n) feasible iff
            |λ_t| ≤ μ_s · λ_n  (stick)
            |λ_t| = μ_k · λ_n  (slip)
```

For an FEM contact with 3D normal \\( \mathbf{n} \\) and two
orthonormal in-plane tangents \\( \mathbf{t}_1, \mathbf{t}_2 \\), the
constraint becomes: \\( (\lambda_{t_1}, \lambda_{t_2}) \\) lies inside
the **static disc** of radius \\( \mu_s \lambda_n \\), or on the kinetic
boundary \\( \mu_k \lambda_n \\) once it slips.

## Algorithmic plan

The textbook semi-smooth Newton recipe (Wriggers, §6.5):

### 1. Tangent constraint matrix

In addition to the normal-direction constraint matrix
\\( C_n \\) (one row per active pair), build the **tangent constraint
matrix** \\( C_t \\) with **two rows per active pair** — one for each
tangent direction:

```text
C_t[2k    , slave_dof+0..+2] = (t1.x, t1.y, t1.z)
C_t[2k + 1, slave_dof+0..+2] = (t2.x, t2.y, t2.z)
```

The tangents \\( (\mathbf{t}_1, \mathbf{t}_2) \\) are picked
deterministically: \\( \mathbf{t}_1 \\) is a fixed projection of
\\( \mathbf{e}_x \\) onto the plane orthogonal to \\( \mathbf{n} \\)
(or \\( \mathbf{e}_y \\) if \\( \mathbf{n} \approx \pm \mathbf{e}_x \\)),
and \\( \mathbf{t}_2 = \mathbf{n} \times \mathbf{t}_1 \\).

### 2. Augmented system

\\[
\begin{pmatrix} K & -C_n^T & -C_t^T \\ C_n & 0 & 0 \\ C_t & 0 & 0 \end{pmatrix}
\begin{pmatrix} u \\ \boldsymbol\lambda_n \\ \boldsymbol\lambda_t \end{pmatrix} =
\begin{pmatrix} f \\ g_n \\ g_t \end{pmatrix}
\\]

with \\( g_t = 0 \\) for the sticking case (zero tangential slip).

### 3. Augmented Uzawa with friction-cone projection

Each Uzawa outer iteration:

1. Inner primal: \\( K u = f + C_n^T \boldsymbol\lambda_n + C_t^T \boldsymbol\lambda_t \\)
   via CG.
2. Normal dual update: \\( \lambda_n \leftarrow \max(0, \lambda_n + \rho_n (g_n - C_n u)) \\)
   — same as Signorini.
3. Tangent dual update: \\( \boldsymbol\lambda_t \leftarrow \boldsymbol\lambda_t + \rho_t (g_t - C_t u) \\),
   then **project onto the friction disc** using the static/kinetic rule:

   \\[
   \boldsymbol\lambda_t \leftarrow
   \begin{cases}
   \boldsymbol\lambda_t & \text{if } |\boldsymbol\lambda_t| \le \mu_s \lambda_n \\
   \mu_k \lambda_n \cdot \dfrac{\boldsymbol\lambda_t}{|\boldsymbol\lambda_t|} & \text{otherwise}
   \end{cases}
   \\]

4. Loop until both primal and dual residuals are below tolerance.

The friction-disc projection is what makes the scheme **semi-smooth**
— it's continuous but not differentiable on the disc boundary, which
is why classical Newton fails but Uzawa's projected gradient works.

### 4. Static vs kinetic friction

Static and kinetic friction coefficients differ in practice
(\\( \mu_s > \mu_k \\) — it takes more force to *start* slipping than
to *sustain* it). The textbook model treats this as two regimes:

- **Stick** (no slip): \\( |\boldsymbol\lambda_t| \le \mu_s \lambda_n \\),
  any value inside the disc is admissible. The projection step uses
  \\( \mu_s \\).
- **Slip** (kinetic): \\( |\boldsymbol\lambda_t| = \mu_k \lambda_n \\),
  opposing the slip velocity. The projection step uses \\( \mu_k \\).

A per-contact `FrictionState` records the final projection regime
(`Inactive`, `Stick`, or `Slip`). The current implementation classifies
directly from the projected dual update; it does not yet add a
velocity-threshold hysteresis loop.

## Expected API

When the module lands, the signatures will look like:

```rust
pub struct ContactPair {
    pub slave_dof: u32,
    pub normal: Vec3,
    pub tangent_u: Vec3,
    pub tangent_v: Vec3,
    pub target_gap: Real,
}

pub struct SignoriniContact {
    pub active_pairs: Vec<ContactPair>,
    pub friction_static_coeff: Real,
    pub friction_kinetic_coeff: Real,
}

pub fn solve_augmented_system_with_friction(
    k_global: &BsrMatrix,
    contact: &SignoriniContact,
    f: &[Real],
    max_iters: usize,
    tol: Real,
) -> Result<FrictionUzawaResult>;

pub fn solve_active_set_signorini_with_friction(
    k_global: &BsrMatrix,
    candidates: &SignoriniContactCandidates,
    f: &[Real],
    friction_static_coeff: Real,
    friction_kinetic_coeff: Real,
    max_outer_iters: usize,
    gap_tol: Real,
    inner_max_iters: usize,
    inner_tol: Real,
) -> Result<ActiveSetFrictionResult>;
```

The result returns both \\( u \\), \\( \boldsymbol\lambda_n \\), and
\\( \boldsymbol\lambda_t \\) (the projected tangential forces),
plus the per-pair stick/slip flag for diagnostics.

The active-set variant is the coupled Stage 49/50 path: the PDAS loop
discovers the current normal active set, and each inner solve uses the
stacked normal+tangent Coulomb system. Released contacts zero their
normal multiplier, tangent multipliers, and `FrictionState` in one
outer iteration, so friction is no longer a post-pass over a
preselected contact set.

## Rate-and-state friction

For advanced tribology / geology workloads, the FEM crate also exposes
the Dieterich-Ruina aging law as reusable per-contact helpers:

```rust
pub struct RateStateFrictionParams {
    pub mu0: Real,
    pub a: Real,
    pub b: Real,
    pub v0: Real,
    pub dc: Real,
}

pub struct RateStateFrictionState {
    pub theta: Real,
}

pub fn rate_state_friction_coeff(
    params: RateStateFrictionParams,
    state: RateStateFrictionState,
    slip_rate: Real,
) -> Real;

pub fn advance_rate_state_friction(
    params: RateStateFrictionParams,
    state: RateStateFrictionState,
    slip_rate: Real,
    dt: Real,
) -> (RateStateFrictionState, Real);
```

The coefficient is
`μ = μ0 + a ln(v/v0) + b ln(θ v0 / dc)`, and the state evolves with
the aging law `dθ/dt = 1 - vθ/dc`. The helpers are intentionally
solver-agnostic: Signorini, VBD, or particle contact pipelines can
own the state vector and feed the updated coefficient into their
existing friction-cone projection.

## What's already in the codebase

Friction is implemented (and tested) for these non-FEM paths:

| Module                                    | Friction model |
|-------------------------------------------|----------------|
| `solvers/vbd_soft_contact.rs`             | Position-form Coulomb friction inside VBD substep |
| `kernels/soft_vt_contact.rs`              | Position-form Coulomb friction for soft-vs-tri contact |
| `geometry/hydroelastic.rs`                | Default `μ` per hydroelastic patch |
| `sim/model.rs`, `sim/builder.rs`          | Per-shape `μ` storage + builders |
| `granular/shaders/granular.wgsl`          | Coulomb friction for grains on walls and colliders |

These all live at the **rigid / particle / cloth** layer; the
FEM-multiplier version is the missing piece that will unify the
contact-friction story across all body types.

### Rigid contacts: cap rounds

`solvers/contact_friction.rs` solves each contact island in
`rigid_rows` as backward-Euler normal rows plus a Coulomb disk per
contact. The disk caps are \\( \mu_s \lambda_n \\) (sticking) or
\\( \mu_d \lambda_n \\) (sliding):

1. Solve the island with normal rows only.
2. Re-solve the whole island with the caps taken from the latest normal
   impulses.
3. Repeat step 2, up to `CAP_ROUNDS = 8` solves.
4. Solve the last caps once more to the exact tolerance.

Rounds after the first in step 2 keep the island's prepared rows and
change only the disk radii. Each one starts its Newton solve from the
joint rates the previous round ended at, and its proximal passes from
the force the previous round ended at instead of zero. Redundant
contacts, whose tangent split the rows do not pin, so keep the split
nearest the previous round's rather than the one nearest zero. Neither
split is unique: a cold solve already moves it when its input rates
change by \\( 10^{-15} \\) of their largest value.

The proximal passes of a round stop early: the first round's at a
residual of `LOOSE = 1e-4`, each later round's at `LOOSENESS = 0.1`
times the cap change that called for it. Once the caps settle or the
rounds run out, step 4 solves the same caps to the exact residual of
\\( 10^{-10} \\), from the force the last round ended at. Where the caps
settle, the result keeps the rates, normal impulses and flags of cold
exact rounds to \\( 10^{-8} \\) of their largest value. Where the rounds
run out with caps still moving by \\( 10^{-2} \\), the tests saw them
differ by up to \\( 2 \cdot 10^{-5} \\).

Slow passes scale the regularization `R` of the hard disk rows down to
as little as \\( 10^{-4} \\) of its prepared value. A solve that ends on
such sharpened rows still meets the row targets with its rates to its
residual, but its forces carry the rounding of each row's force law
\\( D (a_{ref} + R f - J a) \\) at the sharpened \\( D \\), about
\\( \varepsilon D |J a| \\) per row, and that reaches the velocities
through the row-space matrix. In the cap-round test, at coupling 0.1,
seed 4, round 6, the warm answer's rates are within
\\( 5.7 \cdot 10^{-12} \\) of an unsharpened reference, while the
velocities of the warm and cold forces differ by
\\( 1.3 \cdot 10^{-8} \\). The test bounds the rates by the two solves'
residuals and the forces of each row by that rounding at each solve's
own \\( D \\) and \\( |J a| \\), and prints the peak ratio for sharpened
and unsharpened rounds separately. Random pressed problems rarely
sharpen, so the test adds two sticking contacts whose tangent rows differ
by \\( 6 \cdot 10^{-4} \\): their gram eigenvalue of about
\\( 1.8 \cdot 10^{-7} \\) lies below the prepared \\( R \\), every pass
at that \\( R \\) is slow, and the test fails if no round of that case
sharpens.

A row whose force is below \\( 10^{-8} \\) of the largest is measured
against that floor. Started from the last round's force, such a row
can keep a force of rounding size, and its residual stays near
\\( 10^{-8} \\) from pass to pass. The polish then stops as stalled,
which the passes accept up to \\( 10^{-7} \\). In the resting
ten-row pyramid this happens in 1 of 3899 solves, at
\\( 1.3 \cdot 10^{-8} \\).

The pushed crate stacks check every step against the rounding of that
floor, \\( 10^{-6} / 10^{-8} \cdot \varepsilon \cdot 10^{6} = 2.2 \cdot 10^{-8} \\):
their redundant contact rows are held definite only by \\( R = 10^{-6} \\)
of each row's mass response, a condition of \\( 10^{6} \\) for any sink,
push or number of crates. The strict bound is larger by
\\( \lambda_{max} / \mathrm{diag} \\) of the rows' mass response; the test
holds the smaller number. No tolerance between \\( 10^{-24} \\) and
\\( 10^{-16} \\) for Newton or \\( 10^{-10} \\) and \\( 10^{-8} \\) for the
passes moves the worst residual of these stacks past
\\( 2.2 \cdot 10^{-8} \\): solves that miss the tolerance stop on the stall
rule near \\( 10^{-9} \\). What those changes move is how many pushes
stall there, so the sweep of 30 pushes allows at most 14 above
\\( 10^{-9} \\). That count takes a rate of 0.25 per push, above the 7 of
30 measured here and the 6 of 52 and 7 of 50 of wider push series, and
15 starts its \\( 10^{-3} \\) binomial tail. The pushes are fixed cases,
not random draws, so the tail measures the spread rather than proving
anything; the looser tolerances put 19 to 27 of 30 there.

The stall near \\( 10^{-9} \\) is a floor, not an early stop. A probe ran
32 more passes at the same sharpness after every stalled solve and kept
measuring the residual against the forces the solve stalled with. In 210
of the 225 stalled solves of the pushed stacks, and in 6018 of 7843 on
the loop rows, which stall between \\( 10^{-10} \\) and \\( 10^{-7} \\),
those passes take no Newton step: the rates do not move at
all and the residual on the held scale stays the same to
\\( 10^{-12} \\) of itself. Only the forces drift, by up to 5 times that
scale on the stacks and 15 times on the loops, and the residual a solve
reports falls only because the drift raises the force in its
denominator. Where the extra passes do take Newton steps, 2 of the 15
stack solves and 17 of the 1825 loop solves reach \\( 10^{-10} \\) on
the held scale, and 1610 of those loop solves end above where they
stalled. A tolerance below the stall therefore buys drift, not accuracy.

On the brick-wall debris islands the kept rates cut the Newton
iterations per round by about two thirds. The kept force and the early
stops halve what is left: from the strike to 4 s the cap rounds take
1.12 million Newton iterations instead of 2.27 million.

A disk binds when its tangent impulse reaches its cap. The rounds stop
when no binding cap moves by more than `CAP_TOLERANCE = 1e-7` times
the island's largest binding cap.

Small islands settle after one or two rounds, and a sliding box gets
its kinetic friction to \\( 10^{-9} \\). Large islands may end on
round 8's caps instead. In the debris window of the brick-wall scene
(islands of 150 rows or more), the largest normal change left after
round 8 was:

| Percentile | Change, relative to the island's largest normal |
|------------|------------------------------------------------|
| Median     | \\( 1.2 \times 10^{-7} \\)                      |
| p90        | \\( 1.5 \times 10^{-6} \\)                      |
| Max        | \\( 7.0 \times 10^{-5} \\)                      |

#### Known limit: robots on several feet with high friction

A robot standing on several feet often does not settle in 8 rounds. The
caps change which feet slip, and that changes the caps again, so some
islands jump between two answers. The step then uses the last one.

A probe drew 6000 random robots for each friction value: a floating body,
six legs of three driven hinges, five feet on the ground, joint motors near
their limits. It runs the same rounds in 64-bit arithmetic, outside the
library. The torque of each motor stays fixed during the rounds, as on the
GPU. The number is the change of a foot's velocity between the last two
rounds, for the foot that changes most, whichever direction it moves in. Caps
count as not settled when one still moves by more than \\( 10^{-5} \\) of the
largest.

| Friction | Caps not settled | Foot off by more than 2 mm/s | More than 1 cm/s | Worst |
|----------|------------------|------------------------------|------------------|----------|
| 0.3      | 21 %             | 0.4 %                        | 0.03 %           | 0.013 m/s |
| 0.6      | 58 %             | 6.3 %                        | 1.8 %            | 0.87 m/s |
| 1.0      | 70 %             | 22.9 %                       | 11.8 %           | 1.1 m/s |

Without motors the third column is 0.2, 3.8 and 15.9 %. With 16 rounds
instead of 8, and the torques fixed, it is 0.02, 1.1 and 9.6 %, so more
rounds help but do not remove the problem.

This is speed left over in one step, not the distance a foot slides. Later
steps can cancel it or add to it, and how far a standing foot really moves
is not measured yet. The robots are drawn at random, with slopes and loads
that vary widely; a particular robot can do better or worse. On the CPU,
`row_stats().unsettled_caps` counts the islands whose caps still moved by more
than \\( 10^{-3} \\) of the largest.

### GPU disk gap without a fused multiply-add

`relative_disk_gap` in `coulomb_disk.wgsl` measures
\\( (r^2 - x^2 - y^2) / r^2 \\) with error-free products: `fma(a, a, -a * a)`
recovers the rounding error of each square. WGSL does not promise that
`fma` is fused. Its accuracy is "inherited from x * y + z" (WGSL §15.7.4),
and §17.5.32 allows an ordinary multiply followed by an ordinary addition.
On such a device the three product errors are lost, and the gap is good
only to \\( u (r^2 + x^2 + y^2) / r^2 + 3 u |g| \\) with
\\( u = 2^{-24} \\), about \\( 2u = 1.19 \cdot 10^{-7} \\) at the disk
boundary, instead of \\( 10^{-13} \\).

Mesa lavapipe computes `fma` unfused. For a point one ulp inside a disk of
radius \\( 7.85 \cdot 10^{-16} \\) it returns \\( 1.5266667 \cdot 10^{-7} \\)
against the exact \\( 1.3490473 \cdot 10^{-7} \\), bit for bit the value of
the same f32 steps with an unfused `fma`. The gap probe test accepts that
bound on software adapters and keeps \\( 10^{-13} \\) on hardware. An
error-free product without `fma` is no way out: §15.7.5 lets a compiler
reassociate and fuse, which undoes a Veltkamp split unless every
intermediate passes the rounding barrier.

`radial_gap` in `runtime_distance.wgsl` measures distance-row gaps the
same way, \\( (b^2 - |d|^2) / (b + |d|) \\) with error-free squares and an
`fma` remainder. On lavapipe a distance of 1.0001 to a bound of 1 exports
the gap \\( 1.00011595 \cdot 10^{-4} \\) instead of
\\( 1.00016594 \cdot 10^{-4} \\), bit for bit the unfused emulation, so
its test takes \\( u (b^2 + |d|^2) / (b + |d|) + 3 u |g| \\) on software
adapters and keeps exact equality on hardware. On a software adapter the
compensation terms are zero anyway, so a loss in them shows only in the
hardware run; a green lavapipe run of this test does not cover it.

## Why this is non-trivial

Three reasons it isn't a simple copy-paste from particles:

1. **Direction-dependent tangent basis.** Picking
   \\( \mathbf{t}_1, \mathbf{t}_2 \\) consistently across active pairs
   matters when neighbouring contacts share slave nodes — a
   stick-to-slip transition shouldn't flip basis on you.
2. **The friction-disc projection is non-smooth.** Classical Newton
   needs semi-smooth or smoothed variants; Uzawa's projected gradient
   handles it natively but converges sub-linearly near the disc
   boundary.
3. **Coupling with normal dual update.** The friction limit
   \\( \mu \lambda_n \\) moves every time \\( \lambda_n \\) updates,
   so the tangent projection sees a moving target — the convergence
   analysis needs both updates to descend in lockstep.

The reference implementation in
[`xtra/newton/newton/solvers/`](https://github.com/NVIDIA/Newton)
(particle-side friction) and the textbook chapter in Wriggers cover
these details; the FEM-side port is a self-contained extension that
slots into the existing
[Signorini machinery](./signorini.md).

## Cross-references

- [Signorini](./signorini.md) — the normal-only contact this layers
  on top of.
- [Nonconforming](./nonconforming.md) — penalty-contact precursor for
  small-displacement bodies.
- [Solvers](./solvers.md) — the augmented-system solver framework
  the friction extension will plug into.
