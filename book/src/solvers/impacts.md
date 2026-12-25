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
- A solve that stalls above `1e-4` returns "coupled impact response did not
  converge"; the impact is then not applied (see below).

## Stalled impacts

When the velocity response or the position projection of an impact does not
converge, the substep keeps neither. The impacting articulations restart that
substep from the integrator's end state and are corrected by the resting rows
(joints, limits, distance ties and contact friction), together with every
other articulation. The impact's restitution is lost, and the contact gets no
normal response on that substep: contact normals are springs, outside the
resting rows. Each such substep is counted in
`RowSolveStats::stalled_impacts` (`RigidWorld::row_stats()`).

## Known gap: dropped debris impacts

Block Gauss-Seidel stalls on tall, sliding stacks. In the `brick_wall`
scene (59 pieces in a running-bond wall, hit by a 60 kg ball at 2.0 s), 7 of
the 197 velocity impacts solved between 2.0 and 2.5 s stall above `1e-4`.
Those 7 fall back to the resting rows:

| Frame ending (s) | Rows `n` | Contacts | Stalled residual |
|---|---|---|---|
| 2.033 | 501 | 167 | 2.7e-4 |
| 2.067 | 126 | 42 | 5.1e-4 |
| 2.067 | 255 | 85 | 1.0e-3 |
| 2.133 | 315 | 105 | 1.0e-3 |
| 2.133 | 333 | 111 | 9.3e-4 |
| 2.133 | 363 | 121 | 5.3e-4 |
| 2.167 | 471 | 157 | 5.9e-4 |

All 7 carry restitution 0 and friction 0.7 or 0.55, and every contact is
approaching. 51 more of the 197 stall below `1e-4` and are kept. The unit
test helper `falling_wall` builds the same kind of problem; 4 columns by 7
courses with sliding bricks (`n = 552`) stalls at `4.8e-4`.
