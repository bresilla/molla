# Rigid impacts

When a contact first closes faster than the onset speed, the CPU articulated
step (`FeatherstoneSolver`) runs a velocity impact over the island of that
contact, then a position projection. `rigid_impact::ImpactCache::apply`
collects the rows, `rigid_impulse::apply_impact` assembles the response, and
`impact_constraints` solves for the impulses.

## Impact law

| Row | Law |
|---|---|
| contact normal | Newton restitution: `λ_n ≥ 0 ⊥ v_n⁺ + e·min(v_n⁻, 0) ≥ 0` |
| contact tangents | Coulomb disk of radius `μ (base + λ_n)`, maximum dissipation against the average velocity `(v_t⁻ + v_t⁺)/2` |
| `Bilateral` | `v⁺ = 0` |
| `Nonnegative` | `λ ≥ 0 ⊥ v⁺ ≥ 0` |
| `Interval` | `λ ∈ [lower, upper]`, bounded drives with their response diagonal added |

`μ` is the static coefficient for contacts that were not moving at onset and
the dynamic coefficient otherwise. The midpoint friction is the same
symmetric problem with the onset tangent velocity added to the free one.

## Drives in an impact

The solved drives and brakes of the impacting articulations meet the impact
with their laws (`apply_impact_with_drives`). A holding drive adds its
impedance to its joint inertia and pushes with its bias. A drive the impact
pushes past its bounds yields and pushes with that bound, and the impact is
solved again.

These loads change the free velocities `v⁺` is measured from. The contacts
keep the values from before the loads:

- the active set (contacts approaching or at rest),
- the incoming normal speeds `v_n⁻`,
- the onset slip that picks `μ`,
- the `v_t⁻` of the midpoint friction.

A contact at rest that the loads push apart gets no impulse. If the impact
drives it closed again, it gets the impulse that keeps `v_n⁺ ≥ 0`. Each
contact's work is then at most zero. The kinetic energy changes by that work
plus the drives' impulses times the mean of their joint rates before and
after.

## Onset

An impact starts at a point that closes faster than 0.2 m/s
(`IMPACT_ONSET_SPEED`) and did not touch at the substep before:

- **A pair that starts touching** meets the impact at all its points at
  once. Each point's spring then starts from the deepest point's depth,
  and the position projection removes that depth.
- **A pair that already touches** meets one at each point that is new, or
  was apart at the substep before. Examples are the far edge of a box
  tipping over and the next corner of a rolling polygon. That point gets
  its own restitution and projection, and its spring starts from its own
  depth. The pair's other points join the same solve as constraints with
  restitution 0, so the impact neither pushes them in nor kicks them out.

Every touching point of the impact's islands takes part as a contact with
friction. A point that separates before the impact takes no restitution: its
normal impulse is zero unless the impact would drive it closed, and then it
holds its normal speed at zero. Its friction is capped by mu times that
impulse, so a point the impact leaves alone gets no friction either. A box
that lands on its far edge while the near edge still springs back keeps that
edge from being driven into the ground, and the edge grips the floor with the
impulse that holds it. A resting point's normal speed is rounding noise of
either sign, so a rule that left separating points out would drop about half
of all resting points from an impact at random.

A point is the same as one of the substep before when it lies within 0.1 of
the collider's half diagonal of it in the frame of every moving body of the
pair. A static side's frame is left out, so a box that slides over the
ground keeps its points. A box sliding over a moving platform does change
its points in the platform's frame every substep. That only starts an
impact if such a point also closes faster than the onset speed. On a fine
hull, neighbouring corners lie within that distance, so a rolling 64-sided
prism meets its next corner with the resting rows, not with an impact.

## Velocity of a turning contact

An impact is solved at the pose the substep starts with, from the velocities
it ends with. Each contact adds the change its velocity makes over the substep
at constant joint rates, as the
[contact rows](../sim/featherstone.md#velocity-in-a-contact-row) do. An impact
stops every contact of its chain at once, so this also reaches the links that
rest elsewhere. A rod that spins at 80 rad/s on the end of a rod lying on the
floor shows it, in one substep of 1/1920 s with a light strike at the other
end. The lying rod should leave the floor at 0.062 m/s:

| | Speed of the lying rod | Energy gained |
|---|---|---|
| with the change | 0.114 m/s | -0.037 J |
| without | 0.402 m/s | +0.028 J |

The rest of the error is first order. The change is taken at the rates before
the impact, and the impact alters them.

## Solve

- `validate` checks sizes, finiteness, domains, symmetry and the
  Cauchy-Schwarz bound of every entry. The public `solve` and
  `solve_midpoint` also factor the unit-diagonal scaled Gram with a pivoted
  `L D Lᵀ` and reject it when the Schur complement left over has Frobenius
  norm above `1e-10` (lowest eigenvalue below `-1e-10`). Rank-deficient Grams
  from redundant contacts pass.
- The runtime path calls `solve_midpoint_assembled`, which skips that
  factorization: its Gram is a sum of `Bᵀ B` products of articulation mass
  factors plus a nonnegative diagonal.
- Projected block Gauss-Seidel from zero impulses. Each contact block is
  solved exactly (regula falsi on the normal, Newton on the disk radius);
  scalar rows are projected.
- The scaled residual is evaluated after every sweep. The solve stops at
  `1e-10`, or after 256 sweeps without halving the best residual; a stalled
  solve is kept when its residual is at most `1e-4`. A stalled problem with
  at most 8 unilateral blocks tries the exact sticking active set first.
- A static contact whose friction-law slip exceeds `1e-4` is promoted to
  dynamic. When a promoted contact changes its friction coefficient the
  iteration resumes from the current impulses; otherwise the pass is final.
- A pass that stalls above `1e-4` keeps sweeping. It is kept as soon as it
  stalls at or below `1e-4`. It fails after 4096 sweeps in the pass, or
  earlier when its largest impulse reaches twice its value at that first
  stall. A failed solve returns "coupled impact response did not converge";
  the impact is then not applied (see below).
- A pass that uses the whole budget costs 4096 sweeps. On the largest
  `brick_wall` problem (`n = 804`, 268 contacts) that is 1.0 to 1.2 s on one
  core, 0.25 to 0.29 ms a sweep.

## Position projection

After the velocity response the bodies move once so that each new point opens
by its depth. The touching points of the impact's islands take part as rows
that may open but not deepen (`ImpactCache::position_rows`). Without them a
new point's depth would be split between the two neighbours, whose springs
throw the bodies back: three cubes on the ground at 60 Hz then meet a new
impact every other step.

The new points come first in the sweep and the touching ones after them. When
there is no room, a new point's push and a touching point's hold contradict
each other. A small conflict stalls below `1e-4` and is kept: the touching
point holds and the rest of the depth stays with the new point's spring. A
larger one fails to converge and the substep takes the path below.

### Momentum over the projection

The projection moves bodies, not momentum. At fixed joint rates the momentum of
an articulation depends on its pose, so `rigid_momentum` sets the root rates of
each free-floating articulation after an impact:

1. Each articulation keeps its linear momentum and its spin about its own centre
   of mass (`carry`). A single body keeps its velocity.
2. Pushing two passing bodies apart still changes their common angular momentum,
   by the way of each centre times its momentum. When an impact group touches
   nothing immovable, the whole group turns rigidly about its centre of mass
   until that change is gone (`turn_groups`). A rigid turn leaves every contact
   speed and every joint rate as it was.

The turn gives every body of the group the same small spin. Two frictionless
balls of radius 0.05 m that meet at 5 m/s down and 5 m/s across, at 240 Hz with 8
substeps and no restitution:

| | without the turn | with it | exact |
|---|---|---|---|
| angular momentum lost | 0.14 % | 1e-15 | 0 |
| spin of each ball | 0 | 0.097 rad/s | 0 |
| speed across after the hit | 5.0135 m/s | 5.0039 m/s | 5 m/s |
| energy after the hit | 18.784 J | 18.760 J | 18.75 J |

A body that rolls at 5 m/s spins at 100 rad/s.

Flat faces pay for the turn with sliding speed. Two frictionless boxes of 0.1 m
that meet with the same speeds, 0.03 m off centre:

| | without the turn | with it | exact |
|---|---|---|---|
| 1 substep: speed across | 5.000 m/s | 4.691 m/s | 5 m/s |
| 1 substep: spin | -38.2 rad/s | -34.6 rad/s | -30.6 rad/s |
| 1 substep: energy | 21.064 J | 19.836 J | 19.898 J |
| 8 substeps: speed across | 5.000 m/s | 4.993 m/s | 5 m/s |
| 8 substeps: spin | -30.79 rad/s | -30.71 rad/s | -30.61 rad/s |
| 8 substeps: energy | 19.915 J | 19.891 J | 19.898 J |

The error comes from the overlap at the hit: the impulse acts where the bodies are
then, not where they first touched. It grows with the overlap, here 18.5 mm with one
substep and 0.27 mm with 8. A hit overlaps by at most its closing speed times the
substep, so choose substeps that keep this below 1 % of the smaller body's size.

## Contacts at depth zero

The position projection leaves many resting points at a depth of exactly
zero. A point without depth has no spring force yet, but it can still be
pressed in within the substep. It therefore gets its normal row and its
friction when both of these hold:

- its pair already touched in the previous substep, and
- the impact did not take the point as a new one.

A new point must not have a row. Its spring would brake the body before the
impact, which would then return the restitution of too small a speed.

Without this rule only the points that round to a depth above zero carry the
load, off the middle of the face. A stack of five 10 kg cubes then creeps
sideways at 60 Hz by 0.055 mm in 4 s, and one of eight by 3.3 mm. With it,
both stay within 1e-9 m. On the GPU, `publish_rows` in
`shaders/impact_episodes.wgsl` marks such rows as loaded.

## Stalled impacts

When the velocity response or the position projection of an impact does not
converge, the substep keeps neither. The impacting articulations restart that
substep from the integrator's end state and are corrected by the resting rows
(joints, limits, distance ties and contact friction), together with every
other articulation. The impact's restitution is lost, and the contact gets no
normal response on that substep: contact normals are springs, outside the
resting rows. Each such substep is counted in
`RowSolveStats::stalled_impacts` (`RigidWorld::row_stats()`).

## Stalls above `1e-4` on tall stacks

Block Gauss-Seidel stalls on tall, sliding stacks. The `brick_wall` scene has
59 pieces in a running-bond wall, hit by a 60 kg ball at 2.0 s. Between 2.0
and 2.5 s it solves 102 velocity impacts. With a 256-sweep stall window and
no budget, 7 of them stalled above `1e-4` and fell back to the resting rows:

| Frame ending (s) | Rows `n` | Contacts | Residual at 256 sweeps | Residual kept | Sweeps |
|---|---|---|---|---|---|
| 2.033 | 501 | 167 | 2.7e-4 | 4.3e-6 | 1384 |
| 2.067 | 126 | 42 | 5.1e-4 | 6.7e-6 | 994 |
| 2.067 | 255 | 85 | 1.0e-3 | 7.9e-7 | 782 |
| 2.133 | 315 | 105 | 1.0e-3 | 3.1e-6 | 935 |
| 2.133 | 333 | 111 | 9.3e-4 | 2.0e-5 | 1063 |
| 2.133 | 363 | 121 | 5.3e-4 | 6.7e-5 | 1753 |
| 2.167 | 471 | 157 | 5.9e-4 | 1.0e-5 | 1417 |

All 7 carry restitution 0 and friction 0.7 or 0.55, and every contact is
approaching. On each one the residual rises for a few hundred sweeps, then
falls. Their largest impulse grows to at most 1.34 times its value at the
first stall, below the doubling that fails a pass. With the budget all 7 are
kept, and a full `brick_wall` run drops no impact.

What is left:

- Stalled solves are kept at residuals up to `1e-4`, not `1e-10`. 51 of the
  102 stall below `1e-4` within 256 sweeps.
- Two other solvers were tried on the 7 and did not reach `1e-10` either:
  - The associated (convex) cone relaxation also stalls under block
    Gauss-Seidel, and it lifts sliding contacts off by `μ |v_t|`.
  - The Acary-Cadoux fixed point on the normal shift ends at `1.6e-7` to
    `1.7e-6`, at 40 to 130 times the cost.
- Some generated walls still fail. One example is `falling_wall` with 4
  columns by 7 courses and sliding speed 1 (`n = 552`).
- With friction mode promotions, each pass can use the whole budget.

## Known limits

- The GPU impact path (`impact_constraints_gpu`, fed by
  `contact_response_gpu`) leaves out the articulations' drives and brakes.
  On the GPU they neither resist an impact nor yield to it, so a driven
  articulation can come off an impact with different joint rates than on
  the CPU.
- The GPU impact step (`shaders/impact_episodes.wgsl`, `classify`) still
  starts impacts per pair: a pair that already touches meets no impact at
  a new point, which then lands on the contact spring alone.
- The GPU position projection takes the new points alone, so it can press a
  new point's depth into the contacts beside it.
- On the GPU a separating point of an onset pair carries no friction: the
  impact's active set (`shaders/contact_response.wgsl`) keeps only points
  that approach or rest, so a separating point takes neither normal impulse
  nor friction, and the impact can drive it into the ground.
