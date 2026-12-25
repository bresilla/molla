# Articulation (Featherstone ABA)

[`FeatherstoneSolver`](https://docs.rs/molla/latest/molla/solvers/struct.FeatherstoneSolver.html)
is molla's full **Articulated Body Algorithm** (ABA) per Featherstone
(2008) ch. 7 — the reduced-coordinate forward dynamics solver of
choice for serial chains and trees of revolute / prismatic / ball /
free / D6 / distance / cable joints.

It is a direct port of the structure in Newton's
`solvers/featherstone/kernels.py`, with spatial-vector primitives
borrowed from Warp's `_src/math.py` / `builtins.py`. The CPU path is
the reference oracle; the GPU path (WGSL kernel
[`featherstone.wgsl`](https://github.com/molla/molla/blob/main/crates/molla-kernels/shaders/featherstone.wgsl))
implements the identical three-pass algorithm one workgroup per
articulation.

```rust,ignore
use molla::solvers::{FeatherstoneSolver, Solver};

let mut solver = FeatherstoneSolver::new_cpu()        // or new_gpu(engine, &model)
    .with_substeps(4)
    .with_rigorous_distance(true);                     // multiplier on Distance

solver.step(&model, &state_in, &control, &contacts, dt, &mut state_out)?;
```

## The three passes

Each substep walks the articulation three times. Notation: `S_ik` =
the `k`-th column of joint `i`'s motion subspace (in world frame),
`v_i`, `a_i` = body spatial velocity / acceleration, `I^A_i` =
articulated body inertia, `p^A_i` = articulated bias force, `c_i` =
Coriolis term, `f_grav_i` = gravity bias.

### Pass 1 — forward kinematics + body kinematics (root → leaf)

For each joint in declaration order:

```text
1. Compute child world pose from parent + joint's local transform.
2. Build the world-frame motion subspace S_i (1, 2, 3, or 6 columns).
3. Body spatial velocity:        v_i = v_p + Σ_k S_ik · q̇_ik
4. Coriolis term:                c_i = v_i × (Σ_k S_ik · q̇_ik)
5. Body spatial inertia (world): I_i (transform body-frame Mat3 + mass)
6. Bias force:                   p^A_i = v_i ×* (I_i · v_i) − f_grav_i
```

The `×` and `×*` are Featherstone's spatial cross-product operators
(see [Spatial algebra](../math/spatial.md)).

### Pass 2 — articulated inertia accumulation (leaf → root)

For each joint, processed in reverse declaration order:

```text
For each DoF column S_k of joint i:
    U_k  = I^A_i · S_k
    D_k  = S_kᵀ · U_k
    u_k  = τ_drive_k + τ_ff_k + τ_friction_k + τ_cable_k
                                                          [− muscle_k]
    u_k -= S_kᵀ · p^A_i

    # Single-DoF joint (multi-DoF joints deflate with the dense D block):
    I^A_i := I^A_i − U_k U_kᵀ / D_k
    p^A_i := p^A_i + U_k · u_k / D_k

# Propagate to parent in parent frame:
I^A_p += transform(I^A_i)
p^A_p += transform(p^A_i)
```

Single-DoF joints use the scalar rank-1 update. Multi-DoF joints build
the full per-joint matrix `D = Sᵀ I^A S` and solve `D · q̈ = u_τ` by
dense Cholesky, so the off-diagonal entries that couple linear and
angular DoFs (a Free joint with a COM offset) are kept.

### Pass 3 — forward acceleration solve (root → leaf)

```text
For each joint i:
    For each DoF column S_k:
        q̈_k = (u_k − U_kᵀ · a_p) / D_k
    a_i = a_p + Σ_k S_k · q̈_k + c_i
```

### Pass 4 — integration

```text
q̇_new = q̇_old + dt · q̈
q_new  = q_old + dt · q̇_new        (or quaternion update for Ball/Free)
```

The default is semi-implicit Euler: the rate is updated before the
coordinate. It is first order, and on chains whose mass matrix depends
on `q` (a double pendulum) its energy error shrinks linearly with `dt`.
`with_integrator(Integrator::Rk4)` runs the classic fourth-order
Runge-Kutta scheme instead: four dynamics evaluations per substep, each
stage starting from the substep's coordinates moved by the previous
stage rate. The GPU backend runs Euler only.

### Pass 5 — refresh body poses

After integration, a final FK pass writes `state_out.body_q` from the
new `joint_q` so downstream consumers (sensors, contact pipeline,
renderers) see consistent body world transforms.

## Choosing an integrator

`FeatherstoneSolver::with_integrator` selects how the CPU substep is
integrated. The GPU backend and the differentiable step run Euler only;
they return an error for the other two.

| `Integrator` | Per substep | Order |
|---|---|---|
| `Euler` (default) | one forward-dynamics evaluation | 1 |
| `Rk4` | four forward-dynamics evaluations | 4 |
| `SymplecticEuler` | one Euler evaluation plus a quasi-Newton momentum solve | 1 |

### Cost

Cost per step: release build, median of 20000 steps after 200 warm-up
steps. The whipping chain was timed over its first 0.5 s (760 steps).
The host had a load average near 80 on 24 cores, so treat these as ratios
rather than absolute times.

| Scene | Euler | RK4 | SymplecticEuler |
|---|---|---|---|
| double pendulum | 3.1 µs | 14.4 µs | 13.8 µs |
| cartpole | 2.9 µs | 13.2 µs | 11.7 µs |
| 32-link chain, 0.02 rad swing | 24.9 µs | 110.1 µs | 223.1 µs |
| 32-link chain, 0.2 rad swing (tail whips) | 24.7 µs | 110.6 µs | 1512 µs |

### Energy and momentum

Over 100 s at `h = 1/1920` s, with no damping and no contacts, the
largest relative energy error is:

| Scene | Euler | RK4 | SymplecticEuler |
|---|---|---|---|
| double pendulum | 15.7 %, drifting | 1.6e-8 % | 0.33 %, bounded |
| cartpole | 11.5 %, drifting | 1.3e-9 % | 0.075 %, bounded |
| spherical double pendulum | 8.1 %, drifting | 7.2e-5 % | 0.14 %, bounded |

SymplecticEuler conserves momenta to rounding, about 1e-14 relative,
at every step:

- cyclic momenta, such as the cartpole's horizontal momentum and the
  vertical angular momentum of a chain on ball joints;
- a free body's world angular momentum.

On a free body spinning near its intermediate axis (100 s at `1/240` s),
the relative error of the world angular momentum is:

- Euler: 2.9e-2;
- RK4: 3.1e-6;
- SymplecticEuler: 7e-15.

On the whipping 32-link chain, whose tail reaches 100-270 rad/s, both
first-order schemes leave their regime:

- After 1 s, Euler has gained 110 % energy and SymplecticEuler 4.8 %,
  against 8.7e-5 % for RK4.
- Euler goes to NaN within 5 s.

SymplecticEuler pays for this regime twice:

- **The per-substep solve needs halvings.** Over the first 1 s the 1920
  substeps took 4904 solves and 1492 halvings. Over 5 s, 26047 halvings
  and 414 substeps that fell back to Euler.
- **Cost.** It costs 1512 µs per step (p90 4376 µs), against 24.7 µs for
  Euler and 110.6 µs for RK4.
- **Energy is no longer bounded.** Its energy error peaks at −106.6 % at
  t = 2.82 s, during a run of substeps that fell back to Euler, and is
  −68.2 % at 5 s. RK4's largest error over the same 5 s is 0.037 %.

The halvings make the step variable, and the energy bound of a
symplectic scheme holds only at a fixed step:

- **On this chain.** The halvings start at t = 0.27 s, when the fastest
  joint turns at 3.8 rad/s and the solver's near-root check starts
  rejecting solutions. Euler fallbacks follow from t = 2.5 s, at
  59 rad/s.
- **At a fixed step.** The calm 32-link chain never halves, and its
  energy error stays at 1.8e-4 over 20 s.

Use RK4 for fast, large-amplitude chains like this one.

### Which to pick

- **Euler** is the default and the fastest. Use it for control loops and
  short horizons where a few percent of energy drift does not matter.
- **RK4** costs about 4.5 times Euler and is by far the most accurate
  over short and medium horizons. Use it for stiff or fast chains such as
  the whipping chain above.
- **SymplecticEuler** costs about the same as RK4 on small systems and
  2 times RK4 on a calm 32-link chain. Use it for very long rollouts,
  where energy must stay bounded rather than merely small, and for
  systems whose cyclic or angular momenta must not drift.

An explicit momentum-form step was also tried: carry `p = M(q)·q̇` and
take the rates from `M(q_n)⁻¹·p_{n+1}` without solving the implicit
equation. It keeps the cartpole's horizontal momentum exact, but its
energy error still grows secularly:

- in a scalar reference model of the same scenes, 8.3 % for the cartpole
  and 27 % for the double pendulum after 100 s;
- that is no better than Euler.

Do not use it in place of the implicit solve.

### The SymplecticEuler scheme

It is the variational integrator of the left-point discrete Lagrangian
`L_d = h·L(q_n, ξ)`.

- **Rates.**
  - On scalar and translation coordinates, `ξ = (q_{n+1} − q_n)/h`.
  - On ball and free rotations, `ξ = log(R_{n+1}·R_nᵀ)/h`, a Lie-group
    update by the exponential map.
- **Each substep solves**
  `M(q_n)·ξ = D(ξ)·(p_n + h·(∂L/∂q(q_n, ξ) + f_n))`.
  - `D` is `dexp_{h·ω}ᵀ` on each rotation and the identity elsewhere.
  - Applied and constraint forces `f_n` come from one Euler evaluation at
    the start of the substep.
- **Stored rates.** It stores `q̇_{n+1} = M(q_{n+1})⁻¹·p_{n+1}`.
- **Classification.** This is the `α = 0` member of the discrete
  Lagrangian family in Marsden and West, "Discrete mechanics and
  variational integrators", Acta Numerica 10 (2001) 357-514,
  Example 2.3.2; the forced form follows their Example 2.4.2. Lie-group
  variational integrators for multibody systems are treated by Lee, Liu,
  Park and Srinivasa, WAFR 2016 (arXiv:1609.02898).

**The solve.**
- It starts from the explicit momentum predictor and corrects with
  `M(q_n)` as the Jacobian, which is the fixed-point iteration.
- It switches to a forward-difference Jacobian when the corrections stop
  shrinking by a factor of 10.
- It converges when the kinetic-energy norm of the last correction,
  relative to that of the rates, is below `tolerance` (1e-12).
- `FeatherstoneSolver::symplectic` holds the controls (`max_iterations`
  16, `tolerance`, `max_halvings` 3). `symplectic_stats()` reports
  solves, iterations, Jacobians, halvings, rejections and fallbacks.

**When it does not converge.** A substep whose solve does not converge,
or converges to a root far from the predictor, is split into two half
steps, up to `max_halvings` times. If that still fails, the substep takes
the Euler result, which was already computed for `f_n`.

- The solver counts each such substep in `fallbacks` and never returns
  an error for non-convergence.
- Non-finite rates or an indefinite mass matrix take the same Euler
  fallback.

## Multi-DoF joint support (Stage 17)

```text
joint type   coords  dofs    motion subspace S
─────────── ──────  ────    ───────────────────────────────
Revolute      1      1       (0; axis_w)
Prismatic     1      1       (axis_w; 0)
Fixed         0      0       — (skipped)
Ball          4      3       (0; ex_w, ey_w, ez_w)
Free          7      6       (I_3, 0; 0, I_3)
Distance      7      6       same as Free (limit applied post-step)
D6            7      6       same as Free, locked columns zeroed
Cable         2      2       (z_w; 0), (0; x_w)
```

The Stage 17 work generalised the backward pass from a 1-DoF rank-1
update to a per-DoF column rank-1 deflation — the same algorithm
sequence, just looped over `dof_count(joint)` columns. Multi-DoF joints
solve their `D` block densely; the Distance constraint uses a
velocity-level Lagrange multiplier (`with_rigorous_distance`).

## Joint drives, limits, friction

Each per-DoF `u_k` (the right-hand side of the backward pass) is the
sum of:

```text
u_k = τ_drive_k + τ_ff_k + τ_friction_k + τ_cable_k + τ_muscle_k
```

- `τ_drive_k` — from `Control.joint_target_mode`:
  - `Position`        → `kp·(q_target − q) + kd·(0 − qd)`
  - `Velocity`        → `kd·(qd_target − qd)`
  - `PositionVelocity` → `kp·(q_target − q) + kd·(qd_target − qd)`
  - `Effort`          → `q_target`  (interpreted as direct torque)
- `τ_ff_k` — `Control.joint_force[k]` (feed-forward).
- `τ_friction_k = −Model.joint_friction[k] · q̇_k` — Coulomb damping.
- `τ_cable_k = −k_l q_l − c_l q̇_l` / `−k_b q_b − c_b q̇_b` for cable joints.
- `τ_muscle_k` — Hill-type muscle force on a CABLE linear DoF
  (Stage 42; pre-computed by the muscle kernel into a per-DoF accumulator).

After `u_k` is assembled, **effort clamping** applies:

```text
u_k := clamp(u_k, −effort_limit_k, +effort_limit_k)    (NaN limit = unlimited)
```

After integration, **velocity clamping** applies:

```text
qd_k := clamp(qd_k, −velocity_limit_k, +velocity_limit_k)
```

Joint **position limits** (`joint_limit_lower / upper`) are enforced
inside the Featherstone step as one-sided stops. XPBD has no joint
model and rejects every joint type except `Free`.

## Substepping

```rust,ignore
let solver = FeatherstoneSolver::new_cpu().with_substeps(4);
```

Each outer `step(dt)` advances `n` inner substeps of `dt/n`, with the
contact set (rare in Featherstone — typically empty) reused. The
implementation ping-pongs `state_out` with a host-side scratch
`state` to avoid intermediate allocations.

For most articulation workloads `substeps = 1` is fine — Featherstone
is **second-order accurate** and stable at large `dt`. Increase
substepping when:

- A joint hits its effort limit and the limit clamp introduces
  high-frequency content.
- A Distance-joint constraint produces stiff oscillation at the
  multiplier-update frequency.
- Coupling with an XPBD contact pass that runs at higher rate.

## Contact impacts

On the CPU, `RigidWorld` answers each new contact with an impact: a
velocity response with the contact's restitution, solved together with
the joint, limit and distance rows of the articulations it reaches, and
then a position correction that moves them out of the contact. Once the
contact is no longer new, its springs carry it.

An impact whose velocity or position response does not converge is not
applied. Its articulations restart that substep from the integrator's
end state and are corrected by the resting rows (joints, limits,
distance ties and contact friction), together with every other
articulation. The impact's restitution is lost, and the contact gets no
normal response on that substep. Each such substep is counted in
`RowSolveStats::stalled_impacts` (`RigidWorld::row_stats()`).

## GPU port

The WGSL kernel `featherstone.wgsl` implements all three passes inline
per workgroup (one workgroup = one articulation). Spatial-vector and
spatial-matrix operations live as inline helpers using `vec4<f32>` and
`mat3x3<f32>`. The kernel reads:

- `Model.joint_*`, `Model.body_*`, `Model.gravity`, `Model.articulation_start`
- `State.joint_q`, `State.joint_qd`, `State.body_q`, `State.body_qd`
- `Control.joint_target_mode/pos/vel/kp/kd/force`, `Control.body_external_f`
- Optional muscle torque buffer (Stage 42 GPU port — see
  [muscle](../actuators/muscle.md))

and writes the next-step `joint_q`, `joint_qd`, `body_q`, `body_qd`
into `state_out`. The CPU and GPU paths agree to roundoff on every
joint type — verified by the parity tests in
`tests/featherstone_gpu_parity*.rs`.

The Stage 42 v3 GPU path also runs a **muscle kernel pre-pass**
(`MuscleKernel::dispatch_torque_sum`) that fills a per-DoF muscle
torque buffer from current activations; Featherstone reads from it in
pass 2.

## Differentiable Featherstone

`FeatherstoneSolver` implements `molla_autograd::Differentiable`: its own
`step` is the forward and the VJP differentiates the step through RNEA tangents.
See [Featherstone adjoint](../autograd/featherstone.md).

## Forward kinematics shortcut

When you only need world poses (not forward dynamics) — IK targets,
contact-pipeline setup, sensor placement — call `crate::sim::eval_fk`
directly:

```rust,ignore
use molla::sim::eval_fk;
eval_fk(&model, &mut state)?;       // writes body_q from joint_q
```

`eval_fk` is the pose-only kinematics subset of Featherstone's pass 1
— no velocities, no inertia, no dynamics. Multi-branch trees work as
long as joints are listed in topological order (parent-before-child),
which is what `ModelBuilder` produces by construction.
