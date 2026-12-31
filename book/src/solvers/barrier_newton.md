# Barrier-Newton contact (IPC-family)

The penetration-free contact backend (roadmap C0): interpenetration is
*mathematically impossible at every Newton iterate*, not just at
convergence. Designed after the comparison with ZOZO's
`ppf-contact-solver`; molla targets the same invariant at interactive scale
(10k–50k vertices) rather than the 180M-contact offline regime.

## Formulation

Each step minimizes the incremental potential

```text
E(x) = ½‖x − x̃‖²_M + h²·[ elastic(x) + Σ barrier(d_c(x)) + strain(x) ] + friction(x)
x̃    = x_prev + h·v + h²·(g + f/m)
```

with the **cubic compact-support barrier** `b(d) = κ(d̂−d)³/(3d̂²)` — C²
at d̂, convex, zero outside the activation band (no log singularity, no
global κ tuning). κ is per-contact and **elasticity-inclusive** by
default: `κ = scale·(m + h²·Σk_incident)/h²`, the TOG 43.6 scheme — a
stiff material meets a proportionally stiff barrier (the 1 kN
elastic-press oracle holds 11.4× more band margin than mass-only κ).
Damped Newton with PCG (3×3 vertex-block preconditioner; the CPU
assembles the Hessian once per solve, the GPU works matrix-free,
**warm-started** from the previous direction with blocked early exit),
and the piece that carries the guarantee: a **CCD-truncated line
search** — step length capped at 0.9×TOI *before* Armijo backtracking,
so no trial state ever crosses a surface.

On the GPU every Hessian term is projected to be positive definite:
compression-clamped springs, convex-part barriers, Gauss-part tet
volumes, positive-slope friction. The CPU projects contact pairs and
friction always, and springs and membranes only when the solve needs it
(see Newton convergence below).

## What it covers

- **Loads**: gravity comes from the model and is one vector for every
  world; a model whose worlds differ is refused. `State::particle_f`
  acts as a constant force over the step on the CPU and is carried to
  the output state, as Featherstone carries `body_f`; the GPU refuses
  forces that are not zero.
- **Air**: `with_air(Air::new(wind))` adds the drag of `VbdSolver` to
  the triangles of the model's cloth membranes, on the CPU. It enters
  the potential as `h³·D((c(x) − c₀)/h − wind)` with
  `D(u) = ρA/6·(C_n|u_n|³ + C_t|u_t|³)`, the normal, area and centroid
  taken at the start of the step, so it is implicit: silk of 60 g/m² in
  a 5 m/s wind loses its relative speed at about 120 per second, which
  an explicit force overshoots at 60 steps a second. The air's own
  inertia is not modelled.
- **Obstacles**: analytic half-space + sphere contacts.
- **Self-collision**: non-adjacent vertex-triangle and edge-edge pairs
  with clamped closest-point weights; on the CPU, edge-edge barriers
  are mollified as nearly parallel edges approach alignment (see
  below).
  The gradient and Hessian take the pairs within 3·d̂ at each iterate.
  The CPU line search takes every pair within d̂ plus the spread of the
  iterate's vertex steps, and bounds each pair's closing by the largest
  difference between a step on one side and one on the other, so no
  pair reaches contact unseen and a body or sheet moving as a whole is
  never truncated: a box falling past cloth keeps free fall to 1e-6
  over 1.5 s and cloth thrown at 25 m/s takes one Newton iteration a
  step. The GPU still caps every vertex at `α·|p| ≤ d̂` per iterate,
  which with its 12-iteration budget limits a step's travel to 12·d̂:
  0.72 m/s at 60 steps a second. Open.
- **Convergence report**: `last_residual` holds the final ‖∇E‖∞ over
  the Newton scale on both backends. On the GPU every step that ends
  with its residual above the tolerance is counted in
  `BarrierSolver::unconverged_steps`, whether it reached the iteration
  cap or its line search stalled, and `stalled_steps` counts the stalls
  apart. The GPU also ends a solve when an accepted step changes the
  energy by less than `GpuNewton::settle_energy` (1e-5) of itself, after
  taking the residual at the new iterate; above the tolerance that is a
  stall. On the CPU a solve that stops above the tolerance, at the cap
  or in a stalled line search, is split (see Newton convergence below)
  and counted in `split_steps`, or accepted at its rounding floor and
  counted in `floor_steps`.

  **Distance from the origin on the GPU.** Positions are absolute 32-bit
  numbers, so contacts lose accuracy away from the origin. Cloth with
  contacts belongs within about 1 m of it, and 1 m is already at the
  limit. A CPU model of 400 vertex-triangle contacts at `d̂` = 1 mm,
  pressed 20 µm and 200 µm past the contact distance, gives the residual
  that rounding the exact solution leaves, against a tolerance of 10 µm:

  | Offset on every axis | Median, 20 / 200 µm | Largest, 20 / 200 µm |
  |---|---|---|
  | 0 | 0.3 / 0.8 µm | 1.2 / 4.0 µm |
  | 1 m | 9 / 28 µm | 26 / 71 µm |
  | 10 m | 20 / 188 µm | 511 / 943 µm |

  **Choosing the tolerance on the GPU.** A tighter `GpuNewton::tol`
  alone does not reliably bring the GPU closer to the exact motion; the energy
  exit has to be off as well. A swinging triangle of `QuarticStretch`
  material with 1 m edges, 60 steps of 0.02 s, is this far from a 64-bit
  solution at the worst moment, with the steps that reach the tolerance:

  | `tol` | Default energy exit | `settle_energy = 0` |
  |---|---|---|
  | 1e-2 (default) | 3.5 mm, 58 of 60 | 3.5 mm, 58 of 60 |
  | 1e-3 | 2.0 mm, 46 of 60 | 1.6 mm, 53 of 60 |
  | 1e-4 | 3.2 mm, 26 of 60 | 0.4 mm, 39 of 60 |

  The line search, not the tolerance, stops the remaining steps, so the
  distances scatter: without the warm start the same six runs lie between
  0.3 and 5.5 mm. For errors under a millimetre use the CPU backend.
  `BarrierSolver::unconverged_steps` counts the steps that fell short.

  **The GPU barrier is not converged at its defaults.** On a limp
  0.2 m sheet clamped along one edge (8 by 8 nodes, 1 MPa, 0.5 mm,
  120 steps a second), 953 of 960 steps end above `GpuNewton::tol`
  (1e-2). 927 stall at the energy exit, with a median residual of
  2.7e-2, one in ten above 9.9e-2 and the worst at 0.40; 26 reach the
  12-iteration cap. The sheet comes to rest where the CPU's does (a
  drop of 0.1713 m against 0.1711 m over the last 2 s of 8 s), but it
  swings ahead of it: 0.5 s in, its free edge has dropped 0.148 m
  against the CPU's 0.113 m. Given 60 iterations to 1e-3 with the
  energy exit off, it drops 0.1127 m at 0.5 s and 0.1419 m at 0.25 s,
  against 0.113 m and 0.142 m, at about 11 times the default's 5.5
  iterations a step; even then every step ends between 5e-3 and 6e-2.
  Near the solution an f32 line search cannot see the energy fall.

  **Self-contact pairs on the GPU.** `BarrierSolver::gpu_pairs` selects
  the search, a hash grid by default or a bounding volume tree, and the
  pairs its buffers hold for each vertex and mesh edge. A step that
  finds more is refused before it changes the state, and the error names
  the settings that help. At the default of 32 the pairs of a cloth grid
  take 21 MB per 1,000 vertices, 23 MB with the tree, in proportion to
  the setting. The tree widens its boxes by `d̂` for every Newton
  iteration allowed, so on a fine mesh it needs more pairs than the grid.
- **Volumetric tets**: `½k_v(V−V₀)²` with exact volume gradients.
- **Cloth shells**: the model's cloth membranes run as constitutive
  elements, and its dihedral hinges as `½ Σ K_ij (θ_i − θ̄_i)(θ_j − θ̄_j)`
  with the Gauss-Newton tangent `Jᵀ K J` (PSD since `K` is), coupled
  as the builder makes them. A sheet clamped at one edge rests within
  1.37 times the `qL⁴/8D` of a beam at 7 intervals (1.21 at 11, 1.15
  at 15) and its drop scales as `1/D`. Hinges run on the CPU; the GPU
  refuses them by name.
- **Preconditioning**: conjugate gradients on exact 3×3 vertex blocks
  (springs, elements, hinges, barriers, friction) and 12×12 affine-body
  blocks `Jᵀ H J`, on the CPU and the GPU (vertex blocks).
- **Known limit for fine cloth**: a preconditioner of vertex blocks does
  not carry a correction across the sheet, so the iterations of conjugate
  gradients per Newton step grow with the mesh. A nylon flag (threads of
  1320 N/m, `cg_tol` 1e-3, 1/240 s) takes about 180 at 36 by 24 nodes and
  about 300 at 80 by 50, where they are 47% of the time of a step. Coarser
  levels in the preconditioner (multigrid) would hold that number down;
  molla does not have them.
- **Hard strain limiting**: each spring carries the log barrier
  `−(κ_s/d̂)(g − d̂)² ln(g/d̂)` of its gap `g` to the limit, over the
  last 20% of the allowed over-strain `d̂`, with κ_s = scale·k·rest²;
  it is infinite at the limit. On the CPU the line search stops at 0.9
  of the step at which a spring first reaches its limit length, solved
  exactly from `|d + αq| = limit·rest`. An unlimited 15.8× stretch
  holds at 1.0460 < 1.05 (see Newton convergence below).
- **Lagged IPC friction with a true μ_s/μ_k split**: normal force and
  frame frozen at step start; C¹ mollifier (stick well to μ_s·λ, blend,
  kinetic plateau μ_k·λ). The discriminating incline (tan θ between
  μ_k and μ_s) sticks at 0.83 mm creep vs 0.44 m slide — the oracle
  velocity-level friction cannot pass in principle. Pair (cloth-on-
  cloth) friction uses the same recipe on the relative stencil slip.
- **Friction from the model**: every vertex and obstacle carries a
  friction group and μ comes from a symmetric group table built from
  the shapes, combined as VBD combines them: a shape pair by its
  contact materials' rule, a particle against a shape by the shape's
  coefficient, two soft surfaces by the geometric mean. A box at
  μ 0.6 averaged with a plane at 0.2 holds at 15° and slides within
  6% of Coulomb at 30°; cloth on a 0.4 plane does the same.
- **True pinning**: DoF removal (x̃ = x, zero gradient row, identity
  Hessian row). A huge mass does NOT pin under an incremental
  potential — the predictor free-falls independently of mass.
- **Rigid coupling, two ways**: WEAK (`BarrierSolver`) — obstacles
  follow body poses, third-law-exact reaction wrenches, and a
  rigid-side TOI that closes the tunneling hole; and STRONG (ABD) —
  bodies as 12-DOF affine transforms INSIDE the Newton solve via
  proxy vertices (`add_affine_body`), one line search protecting
  everything, momentum machine-exact (5e-15) with no exchange
  approximation.

## Newton convergence

The CPU solve takes three measures so that every step it accepts has
converged.

**The contact pair Hessian.** The barrier acts on the distance between a
point and a triangle, or between two edges, measured to the closest point.
When the iterate moves, the closest point slides along the primitives.
The Hessian of the pair is that of this distance with the closest point
free, found by eliminating the one or two closest-point parameters (a
Schur complement), and it has two parts: `(b'' − b'/d)·∇d∇dᵀ` and
`(b'/d)·H`, where `H` is the curvature of the distance. Each pair's 12×12
block is projected onto its positive part by a Jacobi eigen-solve, as in
IPC (Li et al. 2020). The GPU keeps only `b''·∇d∇dᵀ`, with the closest
point frozen.

**The energy of the line search.** The line search measures each pair's
barrier at the closest points of the trial iterate. The gradient already
took them anew at every iterate, so the solution does not change; but with
the closest points frozen at the start of the iteration, a contact that
slides makes the measured energy curve the wrong way and the line search
stalls. Tests check the unprojected Hessian of pairs, springs and pressed
membranes against central differences of the gradient (to 1.5e-10 of its
scale), and the measured energy against the Hessian along a direction
(2.816319e6 against 2.816341e6).

**Nearly parallel edges.** The distance between two edges is not
differentiable where they are parallel: the closest point jumps along
them as the angle changes sign. Two patches on the same grid, one laid on
the other, keep hundreds of such pairs. Dropping one onto the other
without friction, the line search stalled with the energy change at
1e-15 J, the rounding of the energy itself, and the step failed after four
halvings. As in IPC, each edge-edge barrier is multiplied by the
mollifier `m = (2 − c/ε)·c/ε` while `c = |e₁ × e₂|²` is below
`ε = 1e-3·|ē₁|²|ē₂|²`, with `ē` the edges' rest vectors. It takes the barrier
of nearly parallel edges smoothly to zero, where the point-triangle pairs
of the same contact carry it, and the friction of the pair is scaled by
the same `m`. A test turns one patch 0.01 rad against the other and
checks the gradient against central differences of the energy
(−951.3779061 against −951.3779136) and the Hessian against central
differences of the gradient (to 2.6e-8 of its scale).

**Projection on demand.** A membrane or a spring under compression has
directions of negative curvature, which projection removes. Close to the
solution of a step in which a box presses a canvas, the projected model
gave 4 to 8 times the true curvature along the Newton step, so each
iteration took only about a fifth of the remaining distance. The solve now
uses the unprojected tangents of membranes and springs, as in
Project-on-Demand Newton (Longva et al. 2023, "Pitfalls of Projection").
An iteration switches to projected tangents when its conjugate gradients
meet negative curvature, or when the direction does not go downhill, and
keeps them for three more iterations. It also takes projected tangents
after a step shorter than the full Newton step. Contact pair blocks follow
the same rule; friction stays projected. Two sheets closing head on show
why the pairs need it: with their blocks always projected, the residual
fell by only a factor of 0.68 an iteration, the trial slope came out 1.33
times the predicted one, and the step failed four halvings down at a
residual of 1.5e-6.

**Accepting a line-search step.** A trial step is accepted when the
energy falls by the Armijo margin, or, as in the approximate Wolfe
conditions of Hager and Zhang (2005), when the energy rises by no more
than 1e-10 of itself and the slope along the direction at the trial point
lies between 0.9 and −0.9998 times the slope at the start. Near the solution of
a stiff step the energy change sinks under its own rounding: a clamped
cantilever at `h` = 0.25 s stopped at a residual of 1.0e-3 with the slope
along the Newton step at −1.2e-19 and the energy change at +1.7e-17,
against an energy rounding of 1.5e-17. The largest relative rounding of
the energy measured in the suites is 6e-13.

**Strain limits.** With a cubic strain barrier, which is finite at the
limit, a load past the barrier's largest force puts the minimum of the
step on the limit itself, where the gradient does not vanish. A strip
swinging down under 40 times heavier tip vertices did that: the solve
crept along at steps of 1% of the Newton step against a bound that
over-estimated each spring's stretch rate, and with the exact bound it
reached the limit to within rounding, which validation rejects. The log
barrier, as in C-IPC (Li et al. 2021), is infinite there, so the minimum
of every step lies inside the limit and the solve converges to it.

**Splitting a stopped step.** A step whose Newton solve stops at
`max_newton_iters` or in a stalled line search is undone, and its time is
covered by two steps of half the size, each split again if it stops, down
to `MAX_STEP_SPLITS` (4) halvings. Past that the step fails with an error
that names the residual and the step size. The parts keep the barrier
stiffness of the whole step: `κ` is proportional to `1/h²`, and taking it
at the part's own step size would make the barrier four times stiffer at
each halving, changing the potential under the split. A test drops a patch
without friction onto another and checks that the total energy, barrier
included, falls at every step: it does, while taking `κ` at the part's own
step made it rise by 4.0e-8 J at exactly the split steps.

**The tolerance.** The steps of the hammock duel that still stop end at a
residual of 1e-6 to 1e-5, just over the default `newton_tol` of 1e-6.
Moving every coordinate by one unit in the last place changes the residual
by 1e-13 to 8e-13 at these steps, so they stop six to seven orders of
magnitude above the rounding floor, and the tolerance stays.

**Stopping on the rounding floor.** Some steps cannot reach `newton_tol`
at all. A cloth patch starting on a 15° incline inside the barrier band
stopped at a residual of 3.5e-5 where one-ulp moves change the gradient by
2.3e-5; split in halves, its first step launched the patch off the plane,
and it crept 6.1 cm. Where a solve stops, the solver now measures that
floor: it moves every free coordinate and every body pose entry by one
unit in the last place in four random sign patterns and takes the largest
change of the gradient. A solve whose residual is within 10 times its
floor, and whose projected Newton step left (the gradient's 2-norm over
the smallest inertia) is under 1e-3 of `d̂`, is accepted as converged and
counted in `floor_steps`, with that bound in metres in
`last_floor_reach`. The test patch stops at a residual of 5.0e-6 after
40 iterations with less than 1.1e-8 m of Newton step left, and is
accepted whole.

The barrier side of the hammock duel (a 1 kg box dropped into a 24 by 24
canvas of membranes, 2 s at 240 steps a second) measures each change:

| solve | Newton iterations a step | steps accepted unconverged | steps split | worst stretch | kinetic and gravitational energy change |
|---|---|---|---|---|---|
| projected, pair Hessian `b''·∇d∇dᵀ` | 15.94 | 51 | - | 4.265% | −4.3977 J |
| full pair Hessian, energy at the closest points | 14.59 | 29 | - | 4.209% | −4.3912 J |
| and projection on demand | 8.39 | 18 | - | 4.209% | −4.3913 J |
| and splitting | 9.61 | 0 | 11 | 4.600% | −4.3818 J |

No step failed. The worst stretch rises with splitting because the steps
it splits are those of the impact, now solved in halves: the first 0.5 s
at 480 steps a second reach 5.21%, with no step stopped or split.

**A silk sheet landing on the floor.** A 1.8 m sheet of 58 g/m² with a
thread stiffness of 160 N/m slides off a ball of 0.4 m radius, 120 steps a
second. Three runs that had stopped at 1.61 to 1.64 s with a false crossing
at shared corners now go on:

| nodes | `newton_tol` | old stop | now | worst thread stretch to 1.3 s | after the landing |
|---|---|---|---|---|---|
| 21 by 21 | 1e-2 | 1.61 s | through 4 s | under 1.9% | 3.44% |
| 21 by 21 | 1e-3 | 1.64 s | through 4 s | under 1.9% | 4.34% |
| 41 by 41 | 1e-2 | 1.62 s | ended by hand at 1.7 s | 1.84% | 6.20% |

A pull runs through these threads at 52 m/s and the fastest node moves at
3.8 m/s, so a landing can stretch a thread by up to about 7%. The 6.20% is
not shown to be real: it sits in single sharp folds, 4 of 3280 threads are
over 3%, and it grew with the finer mesh. A third mesh has not been run.

**A box swinging in slack canvas.** A 3 kg box thrown at 1.6 m/s into a
61 by 36 canvas between two bars, 4 s at 240 steps a second, swings 0.27 m to
one side and 0.22 m to the other with a worst edge stretch of 6.3%. Its
energy change over the start is at most −0.0028 J. That counts motion and
height only, not what the stretched canvas stores, so it can show a gain but
does not prove that none occurs.

**ZOZO's `ppf-contact-solver`** handles the same questions differently.
It projects every element Hessian (`eiganalysis-eps` 1e-2 guards the
eigen-analysis when singular values are close), and has no residual
tolerance on the Newton loop: it ends when the accumulated time of impact
reaches `target-toi` (0.25), with at least `min-newton-steps` (0, raised
to 16 or more for friction) and at most `max-newton-steps` (2048)
iterations, and then shortens the step to the fraction of time the line
searches covered. Its line search extends the CCD time of impact by
`line-search-max-t` (1.25), caps the direction at `max-dx` (1.0), and its
conjugate gradients stop at a relative `cg-tol` of 1e-3 or after
`cg-max-iter` (10000). molla ends a step on the gradient, `newton_tol`
1e-6 of the Newton scale (the inertia of moving the heaviest free vertex
by `d̂`), with conjugate gradients at `cg_tol` 1e-10, and covers a stopped
step in halves.

**Open.** The GPU still keeps the first part of the pair Hessian only,
measures the energy with the closest points frozen, projects every term,
does not split a stopped step or accept one at its rounding floor, and
bounds strain with the cubic barrier and a conservative stretch rate.

## API

CPU f64 oracle: `molla_solvers::barrier_contact::BarrierShell`
(`new` → `with_triangles` / `with_tets` / `pin_vertices`, `step`,
invariants `min_gap` / `max_strain`). The step's own `min_gap` looks for self gaps
within 3 d̂ only and is infinite when nothing is nearer. GPU f32:
`molla_kernels::BarrierNewtonGpu` (`new` / `new_with_mesh` /
`new_full`), host-driven Newton over device gradient/Hessian/PCG/TOI
with 4-byte scalar readbacks and the f32 convergence freeze.

Pair discovery runs on device through Teschner-hash uniform grids
(cell ≥ primitive extent + 3d̂ ⇒ single-ring probes are complete; hash
collisions only add candidates; bucket overflow is a hard error), or —
for adversarial primitive-size distributions — through a
step-granularity **LBVH broad phase** (`use_lbvh`): AABBs inflated by
the travel-cap bound keep the candidate set a superset for the whole
step, and per-iterate filter kernels do the exact tests.

Pair (cloth-on-cloth) friction runs on BOTH backends: the device
freezes the pair set, frames, λ and anchors at step start
(`pair_friction_lag`) — the layer-on-layer discriminator lands the
same 0.62 mm hold on GPU as the f64 oracle.

Runs with cloth touching cloth do not repeat exactly on the GPU. Two sheets
of 8 by 8 cells falling onto a ball, run four times, agree to the bit for
11 steps of 1/240 s, until they press on each other; after 24 steps (0.1 s)
two runs lie up to 4 mm apart. The order in which the GPU lists the contact
pairs is not the only cause: with the pairs sorted, runs still drift apart.

## PPF fail examples

The `fail-examples/` gallery of `st-tech/ppf-contact-solver` is mirrored in
`crates/molla-solvers/tests/barrier_fail_examples.rs`: the solver REFUSES
intersecting starts — distance scan plus a Möller edge–triangle PIERCING
scan, since two crossed sheets report a positive closest distance — and
refuses nonsense parameters (`BarrierParams::validate`), with an explicit
opt-out (`reject_intersecting_start = false`) whose recovery mode lets the
barrier push out of violation (CCD skips already-violated contacts).
`plastic.ipynb` (yield) is unsupported and `walkthrough.ipynb` maps to this
chapter.

Two rod-modelling facts: explicit collision edges carry chain-run provenance
and near-neighbours (≤ 3 hops) are excluded from EE pairing — and an EXACTLY
straight chain is degenerate anyway (all segments mutually colinear at
distance zero), so strand setups need natural curvature, as real yarn has.

## Parity philosophy

f32-vs-f64 drapes are *non-unique equilibria*: the GPU drop test gates
on ENERGY (the f32 drape found a 13% deeper minimum than the oracle),
plus the invariant, the resting-gap band, and — for self-collision —
a **host-side** exact intersection scan on read-back positions. Every
test in `barrier_*.rs` ends with an explicit intersection scan.
