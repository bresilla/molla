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
symmetric problem with the tangent free velocity doubled.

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
