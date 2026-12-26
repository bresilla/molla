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
x̃    = x_prev + h·v + h²·g
```

with the **cubic compact-support barrier** `b(d) = κ(d̂−d)³/(3d̂²)` — C²
at d̂, convex, zero outside the activation band (no log singularity, no
global κ tuning). κ is per-contact and **elasticity-inclusive** by
default: `κ = scale·(m + h²·Σk_incident)/h²`, the TOG 43.6 scheme — a
stiff material meets a proportionally stiff barrier (the 1 kN
elastic-press oracle holds 11.4× more band margin than mass-only κ).
Damped Newton with matrix-free PCG (block mass-diagonal preconditioner,
**warm-started** from the previous direction with blocked early exit on
the GPU), and the piece that carries the guarantee: a **CCD-truncated
line search** — step length capped at 0.9×TOI *before* Armijo
backtracking, so no trial state ever crosses a surface.

Every Hessian term follows one projection discipline (SPD only):
compression-clamped springs, convex-part barriers, Gauss-part tet
volumes, positive-slope friction.

## What it covers

- **Obstacles**: analytic half-space + sphere contacts.
- **Self-collision**: non-adjacent vertex-triangle and edge-edge pairs
  with clamped closest-point weights (exact-a.e. gradients; the
  measure-zero kinks at aligned-grid degeneracies are documented).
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
- **Convergence report**: every step that ends with its residual above
  the tolerance is counted in `BarrierSolver::unconverged_steps`,
  whether it reached the iteration cap or its line search stalled, and
  `stalled_steps` counts the stalls apart. `last_residual` holds the
  final ‖∇E‖∞ over the Newton scale on both backends. The GPU also ends
  a solve when an accepted step changes the energy by less than
  `GpuNewton::settle_energy` (1e-5) of itself, after taking the residual
  at the new iterate; above the tolerance that is a stall.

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
- **Hard strain limiting**: the bound comes from *line-search
  truncation* (a limit crossing is a TOI); the strain barrier
  (κ_s = scale·k·rest², elasticity-derived) only keeps springs off the
  wall. An unlimited 15.8× stretch holds at 1.0486 < 1.05.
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

## API

CPU f64 oracle: `molla_solvers::barrier_contact::BarrierShell`
(`new` → `with_triangles` / `with_tets` / `pin_vertices`, `step`,
invariants `min_gap` / `max_strain`). GPU f32:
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
