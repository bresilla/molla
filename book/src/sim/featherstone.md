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
stage rate. Ball and free joints turn by the exact rotation of a rate.
Turns do not commute, so two commutators of the stage rates correct it,
which keeps rotations fourth order too: halving the step cuts their error
to about a sixteenth. This is the Runge-Kutta-Munthe-Kaas scheme in
section 2 of Celledoni, Marthinsen and Owren, "An introduction to Lie
group integrators" (2012). Earlier versions were only second order for
rotations, lower than the name says. The GPU backend runs Euler only.

### Refined substeps

Semi-implicit Euler takes the centripetal, Coriolis and gyroscopic terms
at the rates the substep starts with. On a fast chain that error adds
energy, the energy raises the rates, and the run diverges. `RigidWorld`
therefore checks every Euler substep of every articulation and
integrates the ones whose error is too large with controlled
Runge-Kutta steps:

- **Setting:** `FeatherstoneSolver::refine_above` is a rate in rad/s,
  20 in a `RigidWorld`. A bare `FeatherstoneSolver` has `None` and stays
  plain Euler. `with_refine_above(Some(rate))` turns it on, `None` off.
- **Meaning:** a substep of length `h` is refined when its rate error
  exceeds `(rate · h)²` of the rates, measured in kinetic energy. That is
  the error a hinge chain makes when it turns at `rate`.
- **Calm scenes:** a cheap bound on the error settles most substeps. While
  nothing exceeds the tolerance, results are bit-identical to plain Euler.
- **Held within the substep:** joint torques and body wrenches. Joint
  stops act once, at the pose the substep ends at.
- **Cap:** 64 tried steps per substep. If they run out, or a ball or free
  joint turns more than half a turn in the substep, the Euler substep
  is kept and counted.
- **Contact:** contacts are solved once, after the substep, from the velocity
  the refined substep ends with. While a contact loads the articulation, a
  [second condition](#refinement-while-a-contact-holds) has to be met too.
- **Counters:** `FeatherstoneSolver::refine_stats()` returns the substeps
  checked, refined and `exhausted`. A nonzero `exhausted` means part of
  the run is still plain Euler at rates it cannot follow: use a shorter
  step.
- **Not covered:** the GPU backend runs plain Euler and ignores the
  setting. The differentiable step returns an error when it is set.

A 32-link hinge chain dropped from horizontal, 10 s without limits,
largest energy error over the chain's weight times its length:

| Steps per second (8 substeps each) | plain Euler | refined above 20 rad/s |
|---|---|---|
| 60 | diverges | 2.1 % |
| 120 | diverges | 0.8 % |
| 240 | diverges | 0.4 % |
| 480 | diverges | 0.2 % |

Every fast substep has to be refined, because the plain ones in between feed
the chain. An 8-link chain at 240 steps per second, 5 s, with the refinement
switched by hand and no contact:

| Substeps refined | Most energy gained, of weight times length |
|---|---|
| all | 0.7 % |
| every other one | 19 % |
| none | 206 % |

The same holds in contact. A 24-link chain whips over a frictionless floor for
6 s at 240 steps per second, with the floor at 80 heights between 0.60 and
0.87 of the chain's length below the pivot. In units of weight times length:

| | Refined in contact too | Plain Euler while in contact |
|---|---|---|
| Runs that end above their start by more than 1 % | 0 of 80 | 8 of 80 |
| Most energy gained | 0.2 % | 222 % |
| Mean of the largest rise in a run | 0.6 % | 15 % |
| Largest rise | 3.1 % | 253 % |

Both columns leave out the change of velocity in
[impacts](../solvers/impacts.md#velocity-of-a-turning-contact). With it the
largest rise in the first column is 2.5 %.

`refine_above = None` is for slow scenes. Without the refinement, a chain that
whips gains energy and can diverge. Exact contacts do not help: of 81 drops
of the `chain_stairs` chain with plain Euler, 12 gain more than 3 J of its
250 J on the way, up to 7.6 J, and 20 sink more than 10 mm into a step.

#### Refinement while a contact holds

The check sees the acceleration before the contacts are solved. For a leg that
pushes against the floor this is not how the leg moves: without the floor its
light links would swing through at once. Refining that swing gives wrong
results, because the floor then has to undo it. So the rule is:

- **A loaded contact holds the articulation:** the substep is refined only if
  the error is also too large for the acceleration that comes from the motion
  itself, the centripetal, Coriolis and gyroscopic terms. Loaded means that the
  contact pushes at the start of the substep. A chain that glides above the
  floor is not held.
- **No loaded contact:** the full acceleration counts. It is the real one.

A first strike belongs to the second case, since no contact is loaded before
it. That matters: of 80 floors under the whipping chain, one gains 1.7 % of
weight times length in the substep of the first strike when only the motion's
own acceleration counts, and 0.2 % with the rule above.

A leg of two links of 0.1 kg with 60 N m at the knee, at 1920 substeps per
second:

| | full acceleration only | with the rule | no refinement |
|---|---|---|---|
| Knee work over energy gained, pushing 10 kg up | 18.3 % | 3.1 % | 3.1 % |
| Turn of the knee in 1.5 s, trunk fixed | 0.298 rad | 0.014 rad | 0.014 rad |

In the `robot_leap` example the motor work in the push is off by 5.6 % with
the full acceleration only, and by 0.11 % with the rule. At half and a quarter
of the step it is 0.13 % and 0.14 %.

The rule changes nothing for a chain with free joints, and a lot where joint
torques act. Substeps of single articulations in three examples:

| | Error too large for the full acceleration | of these with a loaded contact | of these not refined |
|---|---|---|---|
| `chain_stairs` | 5,090 | 4,993 | 0 |
| `ragdoll_stairs` | 853 | 562 | 470 |
| `robot_leap` | 581 | 552 | 552 |

A likely reason, not tested separately: no torque acts in the chain's joints,
so its fast motion is its own and both accelerations give nearly the same
error. The ragdoll's joints have friction, the leap's have motors, and these
torques make most of the error there.

Known limits:

- **A refined articulation that is held** does not move by exactly the substep
  times its corrected velocity, as its contact rows assume. For a foot on a
  slide with two links whirling on it, the difference is up to 86 % of the
  substep times the change of velocity, 0.01 mm at 960 substeps per second. On
  the 81 heights of `chain_stairs` it is 0.03 mm per contact and substep on
  average and 1.2 mm at most. In `robot_leap` no substep is refined while a
  foot is loaded, so there it is zero.
- **Joint stops and loops** hold an articulation as well, but do not count as
  contacts here: the full acceleration decides. A strongly driven link that
  pushes against a joint stop or in a loop can therefore still show the wrong
  work of the first column.

### Velocity in a contact row

A contact row holds back the velocity of two bodies at a point. molla solves
it at the poses the substep starts with, from the velocities the substep ends
with. The point turns with its body in between, so its velocity changes by
`h·J̇·q̇` even at constant joint rates, and the row adds that change:

- **Normal row:** the damper sees the change over the whole substep, the
  spring half of it, which is the way the point really covers.
- **Friction rows:** all contacts of a pair of colliders take the change at
  their common centre. Taken point by point, the change includes the stretch
  `ω²·r` across the pair, which no sticking contact can follow, and the solve
  stalls.
- **Round shapes:** on a sphere, a capsule or the side of a cylinder the
  change is that of the centre or axis, because the contact of a rolling body
  travels along with it.

A rod turning at 40 rad/s whose tip dips into a soft floor shows the error of
the row's velocity:

| Substep | With the change | Without |
|---|---|---|
| 1 ms | 0.0075 m/s | 0.71 m/s |
| 0.125 ms | 0.00012 m/s | 0.088 m/s |
| Order | 2 | 1 |

In a stack of crates the change is about 5e-9 m/s. At the tip of a whipping chain
it reaches 0.8 to 1.4 m/s.

MuJoCo and Drake leave this change out of their contact rows. MuJoCo adds it to
its connect and weld constraints only, and names the complexity of differentiating
the contact frame as the reason; Drake holds the contact Jacobian over the
step. molla does not differentiate the contact frame either: it holds the
normal, and the turn of the bodies gives the rest. The difference shows where
a chain's tip whips into something.

A normal that turns within the substep, as on a sharp edge, is still seen only
at the next one.

**Known limits of the GPU rigid runtime:**

- It leaves this change out. For a foot turning at 7.8 rad/s on springs its
  contacts push about 2 % harder than on the CPU in one substep of 2 ms.
- Its friction can be too low where two contacts of a body move almost alike: the
  solve gets stuck, there with 1 mm/s of slip left, and the result is accepted
  because the stop is 2 mm/s. In one substep the heel of such a
  foot gives 0.239 N s along the foot and counts as sticking, where it should
  slide at its limit of 0.364 N s.
- Its friction caps still take their whole changes, as described in the next section
  for the CPU, so some groups keep turning back and forth.

### Friction caps of a contact group

Friction may give at most the coefficient times the normal impulse, but both
come out of the same solve. molla solves a group of contacts without friction
first, takes the friction caps from those normal impulses, solves again and
moves the caps to the new normal impulses, for up to eight rounds.

A cap that takes its whole change can overshoot and turn back and forth without
coming to rest. From the second turn on it goes where the line through its last
two changes puts it at rest, at least a tenth of the way. This is
the CPU; the GPU does not do it yet. A group whose caps never
turn twice gives the same bits as with whole changes.

Share of groups in which one more round still changes a contact speed by more
than 2 mm/s, after eight rounds, the first without friction:

| Groups | Whole changes | molla |
|---|---|---|
| 5,000 single feet, fixed ankle torque | 4.1 % | 0.02 % |
| 5,000 single feet, motor in the ankle | 2.7 % | 0 % |
| four-legged bodies, friction 1 | 11.5 to 17.5 % | 0 to 1.5 % |
| four-legged bodies, friction 0.6 | 4 to 8.5 % | 0 to 2.5 % |

With whole changes 0.5 to 5 % of the bodies stay so even after 64 rounds; with
the shortened ones none does. All of these are drawn at random and harder than
most scenes: with whole changes, one more round moved a cap by over 0.1 % in no
group of `gripper_pick`, 0.1 % of those of `quadruped_walk` and 3.6 % of those of
`domino_run`.

Better settled caps can make overlaps smaller, but not every single knock softer:
in seven repeated hits of a drum on pea pods, four of them separate, the deepest
overlap fell every time, and the hardest knock on a pea rose in three.

**Known limit:** caps that all creep one way gain nothing from this. The body
`legssteep_221` in `contact_friction_cases.rs` keeps 0.093 m/s after eight rounds
and needs 35. `row_stats().unsettled_caps` counts the groups whose last round
still moved a cap by more than 0.1 %.

### Pass 5 — refresh body poses

After integration, a final FK pass writes `state_out.body_q` from the
new `joint_q` so downstream consumers (sensors, contact pipeline,
renderers) see consistent body world transforms.

## Choosing an integrator

`FeatherstoneSolver::with_integrator` selects how the CPU substep is
integrated. The GPU backend and the differentiable step run Euler only;
they return an error for the others.

| `Integrator` | Per substep | Order |
|---|---|---|
| `Euler` (default) | one forward-dynamics evaluation | 1 |
| `Rk4` | four forward-dynamics evaluations | 4 on hinges and sliders, 2 with ball or free joints |
| `SymplecticEuler` | one Euler evaluation plus a quasi-Newton momentum solve | 1 |
| `ImplicitGyroscopic` | one forward-dynamics evaluation plus a Newton solve on the velocity products | 1 |

In a `RigidWorld` with momentum transport, a floating articulation whose
end rates the stops, contacts or runtime corrections changed moves its
centre of mass by its end momentum, as the corrections move its joints.
Under RK4, an articulation the corrections leave alone moves along the
stages. A block resting on the ground keeps its speed under 1e-13 m/s
after 480 steps under all four integrators, with contacts solved in each
stage or deferred to the common solve.

### Contacts under RK4

Collision detection runs once per substep. Each later RK4 stage moves the
contacts it found:

- **Point:** it moves with the body. On a sphere, a capsule or the side of a
  cylinder it moves with the centre or axis instead, because the contact of
  a rolling body travels along with it.
- **Depth:** it follows the motion of the bodies along the normal. A contact
  that an impact takes in this substep (`Contacts::impacting`) keeps its depth
  of zero, so no spring brakes the body before the impact.
- **Normal:** it is held over the substep.

The point matters most. If it stays where the substep found it, the normal
force acts beside the centre of a moving ball, and turns it. Measured at 120
steps per second:

| | Point held | Point moved |
|---|---|---|
| Ball rolling at 1 m/s on a level floor, change of speed after 1 s | +0.37 m/s | -0.0009 m/s |
| Ball on a rod sliding down a smooth slope, false spin | 13 rad/s | 4e-7 rad/s |
| The same ball, deepest point in the slope | 4.8 mm | 0.08 mm |

MuJoCo detects collisions again in every stage. molla moves the contacts,
because the solver is handed a finished contact set and has no collision
pipeline of its own, and one detection per substep is cheaper than four. The
price is that contacts which appear, vanish or turn within a substep are seen
at the next one. Shapes with other curved surfaces, such as ellipsoids and
signed distance fields, carry the point fixed in the body.

One limit remains, for every integrator: a body that comes to a surface
between two detections falls freely until the next one. The same ball, started
just touching the slope, sinks this deep:

| Steps per second | Euler | RK4 |
|---|---|---|
| 120 | 0.558 mm | 0.586 mm |
| 240 | 0.145 mm | 0.186 mm |
| 480 | 0.081 mm | 0.083 mm |
| 960 | 0.081 mm | 0.081 mm |

At rest it sits 0.081 mm deep.

A contact lowers the order, because each stage solves an implicit contact row
over the whole substep, which is first order. The error is small.

Ball and free joints lower it as well: a stage turns them by a normalised
linear quaternion step, which falls short of the angle `ω·h` by about
`(ω·h)³/12`. A rod swinging on a ball joint for 1 s at 120 steps per second is
off by 1.7e-4 rad, against 3e-8 rad on a hinge.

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
- Euler goes to NaN within 5 s. These columns are plain Euler, without
  [refined substeps](#refined-substeps).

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

- **Euler** is the default and the fastest, and in a `RigidWorld` it
  refines the substeps it cannot follow. Use it for control loops and
  short horizons where a few percent of energy drift does not matter.
- **RK4** costs about 4.5 times Euler and is by far the most accurate
  over short and medium horizons. Use it when a fast chain such as
  the whipping chain above has to keep its energy to better than a percent.
- **SymplecticEuler** costs about the same as RK4 on small systems and
  2 times RK4 on a calm 32-link chain. Use it for very long rollouts,
  where energy must stay bounded rather than merely small, and for
  systems whose cyclic or angular momenta must not drift.
- **ImplicitGyroscopic** costs about 2 times Euler on small systems and
  about as much as RK4 on the 32-link chain. Use it for fast multi-axis
  spins of a single body, on a fixed-base joint or a free joint, when
  losing spin and precession energy is acceptable. There Euler gains
  energy and RK4 fails above `|ω|·h` near 2.8.
  - It dissipates: a tumbling body loses about a fifth of its energy in
    10 s at `|ω|·h = 0.05` on a `Model`, and a heavy top falls. In a
    `RigidWorld` it keeps a free body's angular momentum exactly and
    relaxes it toward its major axis instead. Use RK4 or SymplecticEuler
    when precession or tumbling must be accurate.
  - It buys nothing over RK4 on chains. It keeps the whipping chain from
    diverging only by damping it, at RK4's cost. Use RK4 for chains.

An explicit momentum-form step was also tried: carry `p = M(q)·q̇` and
take the rates from `M(q_n)⁻¹·p_{n+1}` without solving the implicit
equation. It keeps the cartpole's horizontal momentum exact, but its
energy error still grows secularly:

- in a scalar reference model of the same scenes, 8.3 % for the cartpole
  and 27 % for the double pendulum after 100 s;
- that is no better than Euler.

Do not use it in place of the implicit solve.

### Bodies that spin freely for long

A free body that spins near its middle axis turns over again and again,
and the time between two flips depends strongly on its energy. A small
drift in energy therefore changes the number of flips over many turns.
A `RigidWorld` as it comes has such a drift. Set its integrator for a
long free spin:

```rust
world.solver.integrator = Integrator::SymplecticEuler;
```

The measurement is one wing nut with principal moments 1 : 3.45 : 4.01.
It spins at 3.1 turns a second, 5° off its middle axis, and by the exact
formula turns over 38 times in 24 s. The errors are the largest ones over
the run.

| Runtime | Integrator | Steps a second | Flips | Energy | Angular momentum |
|---|---|---|---|---|---|
| `RigidWorld`, as it comes | Euler | 960, 8 substeps | 70 | 11 % | 9e-14 |
| `RigidWorld`, as it comes | Euler | 1920, 8 substeps | 60 | 6.5 % | 3e-13 |
| `RigidWorld`, as it comes | Euler | 3840, 8 substeps | 51 | 3.3 % | 3e-13 |
| `RigidWorld` | SymplecticEuler | 960, 8 substeps | 38 | 1.8e-7 | 4e-14 |
| `FeatherstoneSolver` | SymplecticEuler | 960 | 38 | 1.2e-5 | 3e-14 |
| `FeatherstoneSolver` | RK4 | 960 | 38 | 2.9e-5 | 2.9e-5 |

- Euler in a `RigidWorld` keeps the angular momentum to rounding, but its
  energy error only halves with half the step.
- After 24 s the nut is 2e-5 of a flip off in a `RigidWorld` with
  SymplecticEuler, 1.6e-3 in the bare solver with it and 1.5e-2 with RK4.
- The error shows for spins near the middle axis over many turns. How much
  it matters elsewhere has not been measured.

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

### Fast spins: the ImplicitGyroscopic step

The velocity-product bias `C(q, q̇)·q̇` collects the Coriolis, centrifugal
and gyroscopic terms. Each body contributes `I·a + v ×* (I·v)`, where `a`
is its acceleration from the joint velocities alone. Euler takes it at
the start-of-substep rates. For a body spinning off a principal axis, that
multiplies the spin's kinetic energy by about `1 + (Ω·h)²` per substep,
where `Ω` is the rate at which the bias turns the rate vector.

The struck-link scene in `tests/implicit_gyroscopic.rs` shows the effect.
A 1 kg link sits on a world ball joint, with rotation about two axes
limited to ±0.5 rad, and a 100 kg ball strikes it at 50 m/s in zero
gravity, with 4 substeps of 2.5 ms:

- Under Euler, kinetic energy rises above its start from step 42 and
  peaks at 6.6e101 times its start at step 78. Step 79 fails with
  non-finite mixed joint limits at the incoming rates.
- With the limits removed, it reaches 1.2e52 times its start at step 307
  and fails at step 308.
- Under `ImplicitGyroscopic`, it never exceeds 0.989 of the start over
  1000 steps.

**The step.** `Integrator::ImplicitGyroscopic` runs Euler with that bias
taken at the end-of-substep rates. Each substep solves, per articulation,

`M(q_n)·(q̇⁺ − q̇*) + h·Σᵢ Sᵢᵀ·(Iᵢ·aᵢ⁺ + vᵢ⁺ ×* Iᵢ·vᵢ⁺) = 0`

- `q̇*` is the Euler rate without the bias.
- `Sᵢ` maps joint rates to body `i`'s spatial velocity.
- `Iᵢ` is body `i`'s spatial inertia at `q_n`.
- `aᵢ⁺` is body `i`'s acceleration at the rates `q̇⁺` with zero joint
  accelerations. It sums the joint velocity products `vᵢ × v_J` down the
  tree, plus `−ω × ṫ` on free, D6 and distance joints, where `ṫ` is the
  joint's translation rate.

Newton iteration solves it with the exact Jacobian, built one column per
rate by forward differentiation of the recursive Newton–Euler pass.

- **Energy.** From the step equation,
  `|q̇⁺|²_M = |q̇*|²_M − |q̇⁺ − q̇*|²_M − 2h·q̇⁺ᵀ·C(q̇⁺)·q̇⁺`. Since
  `vᵀ·(v ×* I·v) = 0`, only the joint velocity products can do work.
  - They do none on a single body on a fixed-base hinge, slider or ball
    joint, or on a body on a free joint whose centre of mass sits at the
    joint. There the step cannot add kinetic energy.
  - On chains, and on free bodies whose centre of mass is off the joint,
    there is no such bound. The energy error per step is `O(h²)`, as with
    Euler.
  - These hold for `FeatherstoneSolver::step` on a `Model`. Momentum
    transport in a `RigidWorld` changes them for floating bases, below.
- **Momentum on a `Model`.** `FeatherstoneSolver::step` never applies
  momentum transport, and neither does a `RigidWorld` with
  `momentum_transport` off.
  - A body on a free joint whose centre of mass sits at the joint keeps
    its linear momentum to rounding: the linear parts of `I·a` and
    `v ×* I·v` cancel at the same rates. Its angular momentum shrinks
    and turns with its energy.
  - On floating chains the step changes world momentum by `O(h²)` per
    step, as Euler does. The free-floating two-body articulation of
    `tests/floating_momentum.rs` (root spin (0.5, 0.3, 0) rad/s, hinge at
    6 rad/s, 300 steps of 0.01 s) drifts by 6.4e-2 of its linear momentum
    and 1.0e-1 of its angular momentum with one substep, and by 1.6e-2
    and 2.6e-2 with four.
- **Momentum in a `RigidWorld`.** With `momentum_transport` on, the
  default, each unrestricted floating articulation moves to its start
  momentum plus the substep's external impulses.
  - The step records its rates without the bias, `q̇*`, and the rates its
    solve ends at. The external wrench is the root row of
    `M(q_n)·(q̇* − q̇_n)/h`, evaluated at zero velocity. Every rate change
    after the solve, from stops, contacts or runtime corrections, counts
    as an impulse.
  - Halvings and fallbacks change only the rates the solve ends at, so
    this holds through them.
  - The two-body articulation keeps both momenta to 2.2e-14 with one or
    four substeps, through its joint stops too.
- **A free asymmetric body in a `RigidWorld`** keeps its world angular
  momentum exactly but loses energy and relaxes toward its major axis,
  like a body with internal damping. This is numerical dissipation, not
  torque-free physics, which keeps the energy too.
  - Central moments (0.01, 0.02, 0.025), tumbling about (3, 5, 8), 10 s
    at `h = 1/240` s, with world angular momentum kept to 2.5e-13:

    | `\|ω\|·h` | kinetic energy after 10 s |
    |---|---|
    | 0.0125 | −1.2 % |
    | 0.05 | −6.7 % |
    | 0.3 | −7.0 % |

    At 0.05 and 0.3 the body ends on its major axis, where the energy is
    `|L|²/(2·I_max)`, 0.930 of the start.
  - The T-handle below, in a `RigidWorld` for 60 s at `1/240` s, keeps
    its angular momentum to 2.2e-14 and ends on its major axis at 0.667
    of its start energy.
  - No step raised the kinetic energy through `|ω|·h = 0.3`. The largest
    single-step rise over the three 10 s tumbles above was 3.3e-15 of the
    start energy. The T-handle over 60 s, and the same body tumbling at
    30 rad/s for 300 steps of 0.01 s (`|ω|·h = 0.3`), rose at no step.
  - Above about 1 rad per step (`|ω|·h > 1`) the step does not resolve
    the rotation. Lower the step size where that motion matters.
  - The energy is bounded by `|L|²/(2·I_min)`, not by its start. One step
    of 0.01 s of the body of central moments (1, 1.3, 0.7) about
    (1, 1, 1) gains 18 % at 1e3 rad/s (3 halvings), 1.1 % at 1e4 rad/s
    and 26 % at 1e5 rad/s (8 fallbacks), against a bound of 51 %. On a
    `Model` the same steps lose 50 % and 61 %, and keep the energy at
    1e5 rad/s, where every piece falls back.
- **Convergence.** A solve converges when the kinetic-energy norm of its
  Newton correction is at most 1e-12 of that of the rates.
- **Retries and fallback.**
  - A solve that does not converge in 16 iterations, or meets a singular
    Newton matrix or a non-finite correction, retries as two half steps,
    up to three deep.
  - A piece of the deepest retry that still fails keeps its starting
    rates, dropping the velocity-product bias over that piece, and counts
    as a fallback. A substep whose every piece fails keeps `q̇*`.
  - The step never returns an error for non-convergence.
  - A body of central moments (1, 1.3, 0.7) spinning about (1, 1, 1) for
    one step of 0.01 s halves 3 times at 1e3 rad/s. At 1e5 rad/s, all 8
    pieces fall back and the rate is kept.
- **Skips.** Articulations whose bias is negligible at the start skip the
  solve. Examples are a wheel spinning on its axis and a sphere spinning
  as it flies.
- **Counters.** `implicit_stats()` reports solves, skips, iterations,
  factorizations, halvings and fallbacks.
- **Where it runs.** The GPU backend and the differentiable step reject
  it.

**Cost.** These use the same scenes and method as the cost table above,
over 4000 steps, from a separate run with the load average near 100.
None of them halved or fell back.

| Scene | Euler | ImplicitGyroscopic | Newton iterations per solve | RK4 |
|---|---|---|---|---|
| double pendulum | 3.3 µs | 6.8 µs | 2.98 | 14.9 µs |
| cartpole | 3.2 µs | 6.6 µs | 2.78 | 14.8 µs |
| 32-link chain, 0.02 rad swing | 27.4 µs | 114.8 µs | 3.00 | 118.0 µs |
| 32-link chain, 0.2 rad swing, first 0.5 s | 28.6 µs | 126.0 µs | 3.62 | 127.6 µs |
| struck link, per substep | 6.6e101 × start energy at step 78 | 30.2 µs | 4.72 | 44.0 µs |

In the struck link the ball's bias is exactly zero, so about half the
articulation substeps skip the solve.

**Two shortcuts that fail.**

- **One Newton step is not enough.** Catto (GDC 2015), Box3D and Bullet
  take one Newton step on each body's couple `ω × I·ω`. A standalone
  sweep of that update over 200 random inertias and spin directions,
  20000 steps each at fixed `|ω|·h`, shows that it gains energy:
  - at `|ω|·h = 0.3`, up to +25 % (33 steps gained), and +629 % on
    another seed;
  - at `|ω|·h = 1`, 272 steps gained, up to +2e4 %.

  The converged solution never gained energy at `|ω|·h ≤ 1`, and it
  took at most 6 iterations at 0.3.
- **The couple alone is not enough in reduced coordinates.**
  - The struck link's inertia about its centre of mass,
    (0.01, 0.013, 0.007), is nearly isotropic. Its inertia about the
    pivot, (1.01, 0.013, 1.007), is not.
  - Taking only `ω × I_c·ω` implicitly still fails at step 99.
  - The whole bias at the joint holds the scene.

**What it costs in energy.** Implicit Euler removes energy from spin and
precession at about the rate explicit Euler adds it. On a `Model`, at
`h = 1/240` s unless stated:

| Scene | Euler | ImplicitGyroscopic | RK4 | SymplecticEuler |
|---|---|---|---|---|
| wheel spinning on its axis, 10 s | 0 | 0 (skipped) | 0 | 0 |
| near-axisymmetric wheel, 0.5 rad/s wobble on 10 rad/s, 10 s | +7.3 % | −0.12 % | 7e-7 | 2e-9 |
| asymmetric body tumbling at `\|ω\|·h = 0.05`, 10 s | +100 % | −18.8 % | 6e-5 | 1e-5 |
| free body near its intermediate axis, `\|ω\|·h = 0.0125`, 100 s | +15.8 % | −12.8 % | 5e-6 | 4e-6 |
| thin rod on a pivot, `\|ω\|·h = 0.42`, 5 s | diverges | −27.8 % | 2.4 % | 1e-13 |

**Heavy symmetric top.** The top sits on a fixed ball pivot:

- mass 1 kg, centre of mass 0.05 m up the axis;
- central moments (5e-4, 5e-4, 1e-3) kg·m²;
- tilted 30°, spinning at 100 rad/s, started on the slow steady
  precession of 5.769964 rad/s.

At `h = 1/2000` s (`|ω|·h = 0.05`), over 10 s:

| | Euler | ImplicitGyroscopic | RK4 | SymplecticEuler |
|---|---|---|---|---|
| precession rate error | ×204, energy ×2e5 | −15.7 % | +3.2e-5 | +1.3e-5 |
| mean tilt | 64.5° | 94.6° (falls) | 30.0° | 30.0° |

The implicit step damps precession as pivot friction would, and the top
falls.

**Dzhanibekov T-handle.** Principal moments (1, 2, 3)e-3 kg·m², spun at
(0.5, 10, 0.5) rad/s for 60 s at `h = 1/240` s on a `Model`. The
closed-form interval between flips (Landau and Lifshitz, *Mechanics*,
§37) is 1.3953 s.

| | flips | mean interval error | energy at 60 s |
|---|---|---|---|
| Euler | 42 | −9.9 % | ×1.9e7 |
| ImplicitGyroscopic | 37 | +0.96 % | 24 % of start |
| RK4 | 43 | −0.87 % | +1.8e-4 |
| SymplecticEuler | 43 | +2.4e-5 | −5e-9 |

**Limits of every scheme at very fast spins.** These are one step of
`h = 0.01` s on inertia diag(1, 1.3, 0.7), spinning about (1, 1, 1):

| start | Euler | ImplicitGyroscopic | RK4 | SymplecticEuler |
|---|---|---|---|---|
| 1e2 rad/s | 102 | 96.8 | 98.9 | 98.9 |
| 1e3 rad/s | 2721 | 656 | 6074 | 2721 |
| 1e4 rad/s (`\|ω\|·h = 100`) | 2.57e5 | 6256 | 3.75e19 | 2.57e5 |

- RK4 is accurate while `|ω|·h` stays well below its stability limit
  near 2.8. It gains 6 times the rate at 1e3 rad/s and blows up at
  1e4 rad/s.
- SymplecticEuler's momentum solve does not converge at these rates, so
  it falls back to the Euler update.

**On chains it buys nothing over RK4.** These run at `h = 1/1920` s under
gravity, with no damping. The ball chain's energy change is relative to
its starting kinetic energy, the 32-link chains' to `0.5·g·n·l`
(15.7 J):

| Scene | | Euler | ImplicitGyroscopic | RK4 |
|---|---|---|---|---|
| ball chain, 100 s | largest rise | +8.1 % | +0.072 % | 5.9e-7 |
| | at the end | +8.1 % | −6.8 % | −1.1e-7 |
| 32-link chain, 0.02 rad swing, 20 s | largest rise | +0.065 % | +0.018 % | 7e-15 |
| | at the end | +0.058 % | −0.056 % | −1.6e-11 |
| 32-link chain, 0.2 rad swing, 5 s | largest rise | diverges at 0.88 s | none | +0.037 % |
| | at the end | | −649 % | +0.013 % |

- On the whipping chain the step never halves and the energy never rises
  above its start. It loses 102 J, 44 % of the 232 J the chain holds
  above hanging at rest, in 5 s.
- It costs about as much as RK4 on the 32-link chain, and RK4 stays
  accurate. Use RK4 for chains.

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

On the CPU, `RigidWorld` answers each new contact with an impact, and an
impact that does not converge falls back to the resting rows; see
[Rigid impacts](../solvers/impacts.md).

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
`tests/featherstone_gpu_parity*.rs` — with one known exception:

- A ball joint whose three axes are all limited, hitting its limits fast, can trail the CPU. In
  `tests/featherstone_joint_shape_gpu.rs` a ball with limits (±0.2, ±0.15, ±0.25) rad and start rate
  (6, −5, 9) rad/s in a chain of 31 limited revolutes ends 6.18e-3 rad from the CPU after 40 steps
  at 1/240 s, where f32 rounding of the start moves the CPU result by under 1e-5. The compiled-out
  and full GPU modules agree bit for bit, so the gap is between the GPU and CPU ball-limit solves.
  `one_ball_among_revolutes_matches_cpu` stays ignored, and `make test-featherstone-shapes-gpu`
  skips it, until they agree.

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
