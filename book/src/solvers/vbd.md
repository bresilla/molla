# VBD

[`VbdSolver`](https://docs.rs/molla/latest/molla/solvers/struct.VbdSolver.html)
is molla's **Vertex Block Descent** soft-body solver — a true
implicit-Euler step solved by per-vertex 3×3 Newton blocks in a
graph-coloured Gauss-Seidel sweep. Stage 20 onward.

References:

- Chen, Liu, Yang, Yuksel (2024). *Vertex Block Descent.* SIGGRAPH.
- Giles, Diaz, Yuksel (2025). *Augmented Vertex Block Descent.*
  ACM Trans. Graph. 44(4).
- Chen, Hsu, Ayman, Macklin (2026). *Divide and Truncate.*
  arXiv:2604.15513.
- Harmon, Vouga, Tamstorf, Grinspun (2008). *Robust Treatment of
  Simultaneous Collisions.* SIGGRAPH.
- Bridson, Fedkiw, Anderson (2002). *Robust Treatment of Collisions,
  Contact and Friction for Cloth Animation.* SIGGRAPH.
- Provot (1997). *Collision and Self-Collision Handling in Cloth Model
  Dedicated to Design Garments.*

```rust,ignore
use molla::solvers::{VbdSolver, VbdMode, Solver};

let mut solver = VbdSolver::default()                  // CPU
    // .new_gpu(&engine, particle_count, spring_count)?
    .with_iterations(8)
    .with_substeps(2)
    .with_mode(VbdMode::Soft)
    .with_contact_stiffness(1.0e5);

solver.step(&model, &state_in, &control, &contacts, dt, &mut state_out)?;
```

## Algorithm

Implicit Euler on the soft-body equations of motion: each substep
solves

```text
(M/dt² + Σ_e H_e(x)) · Δx = M/dt² · (y − x) + Σ_e f_e(x)
```

where:

- `M` is the lumped mass matrix.
- `y = x_n + dt·(v_n + dt·g)` is the inertial target.
- `H_e`, `f_e` are the per-element Hessian + force contributions
  (spring elasticity, tet Neo-Hookean, cable bending, …).

VBD's trick is to do this with **per-vertex Gauss-Seidel sweeps**: at
each outer iteration, every vertex assembles the 3×3 row of the
Hessian + residual that it owns, inverts the 3×3 block locally, and
writes back `x_v ← x_v + H_v⁻¹ · g_v`. Within a graph-coloured
class, no two vertices share a constraint, so the sweep is **race-free
in WGSL**.

```text
for outer_iter in 0..iterations:
    for colour in 0..particle_color_count:
        parallel for vertex v in particles_in_colour(colour):
            (H_v, g_v) = (zero, zero)
            # springs adjacent to v
            for spring in vertex_adjacent_springs[v]:
                accumulate (H, g) from spring elasticity
            # tets adjacent to v
            for (tet, v_order) in vertex_adjacent_tets[v]:
                accumulate (H, g) from Neo-Hookean Ψ
            # cable bending hinges adjacent to v
            for entry in vertex_cable_bending[v]:
                accumulate (H, g) from discrete hinge energy
            # inertial target
            H_v += M_v / dt²
            g_v += M_v / dt² · (y_v − x_v)
            x_v += H_v⁻¹ · g_v
```

## Why VBD vs XPBD or Style3D

|                 | XPBD                 | VBD                    | Style3D (Newton ref) |
|-----------------|----------------------|------------------------|----------------------|
| Step type       | position projection  | implicit Euler         | projective dynamics  |
| Stiffness scale | non-physical (iters → stiffer) | **physical** | physical             |
| Cloth + soft    | cloth, particle      | cloth + tet            | cloth only           |
| Rigid coupling  | rigid-via-equality   | AVBD (soft / hard)     | none                 |
| GPU port        | mature               | mature                 | not ported in molla  |
| Cable joint     | particle polyline    | particle + bend hinges | n/a                  |

molla picked **VBD** over Style3D in Stage 20 because:

1. AVBD coupling unlocks soft-on-rigid demos (cloth wrapping a
   kinematic sphere, jelly resting on a box) that Style3D can't do.
2. The vertex-block structure ports naturally onto WGSL — every
   vertex is a small 3×3 Newton block dispatched in colour passes
   that mirror the existing XPBD particles kernel.
3. The CABLE joint roadmap (Stage 20.1–20.2) needs the bending
   energy infrastructure VBD already has.

## Cloth + spring elasticity

VBD reuses the **same** spring storage as XPBD — `Model.spring_*` with
compliance `α = 1/k` — and the **same** per-vertex CSR
(`vertex_adjacent_springs`). The energy is

```text
Ψ(x) = ½ · k · (|x_b − x_a| − rest)²
```

with `k = 1 / max(α, ε)`, capped at `solver.max_spring_stiffness` to
avoid pathological Hessian conditioning. The per-vertex 3×3 Hessian
contribution is

```text
H_aa = k · (n̂·n̂ᵀ + (1 − rest/d) · (I − n̂·n̂ᵀ))
H_ab = -H_aa
g_a  = k · (d − rest) · n̂
```

with `d = |x_b − x_a|` and `n̂ = (x_b − x_a) / d`.

## Fabric: caps, air and self-contact

The cloth examples take their fabric from areal density with the ratios
of the ZOZO PPF solver: a membrane of 5.5 kN/m per kg/m² (825 N/m for
cotton at 150 g/m²) and bending near 1e-5 N m, both set through
`ClothMaterial::neo_hookean(..).with_bending(..)`.
The `flags` example runs on [`BarrierSolver`](./barrier_newton.md) and
takes 22 kN/m per kg/m². Clothing fabrics without elastane, pulled to
490 N/m, give about 19 to 150 (Petrak et al., Materials 14, 2021, 6259).

**Stretch at a held corner.** Where a held edge meets a free one, elastic
theory gives a stretch that grows without end towards the corner, like
`r^-0.26` at Poisson 0.35. The first edge of a mesh therefore stretches
more with every finer mesh. A 0.8 by 0.5 m flag of 60 g/m² and 1320 N/m,
held along its short edge and hanging still, solved with `BarrierSolver`:

| cell | first edge at the corner | mean over the first 9 cm |
|---:|---:|---:|
| 47 mm | 0.198 % | 0.172 % |
| 23 mm | 0.244 % | 0.181 % |
| 15 mm | 0.272 % | 0.183 % |
| 10 mm | 0.300 % | 0.184 % |

The mean over a fixed length settles, so it says something about the cloth
and the single edge does not. The `flags` example checks both that mean,
along the cloth and across the cells, and the worst edge elsewhere against
the same limit. Its flags carry a canvas patch on both corners, as real
ones do.

**Stretch caps.** `with_max_stretch(c)` caps every cloth edge at
`rest (1 + c)`. On both backends the cap holds inside the vertex solve
as an augmented-Lagrangian inequality: each edge carries a tension
`λ ≥ 0` and a penalty between `m/dt²` and `300 m/dt²` that doubles
while the edge is over its cap. After every iteration, `λ` gains a
tenth of the penalty force. The penalty returns to `m/dt²` once the
edge is slack. An overstretch present at the start of a substep is held
to 70% of itself for that substep. `with_stretch_limit_sweeps(0)` turns
off the projection after the solve.

A cap the solve does not meet is reported, not hidden. `read_stats()`
returns the share of its cap by which the worst capped edge ended the
last substep past the cap (`cap_excess`), the largest such share since
the last read (`max_cap_excess`), and the substeps that ended more than
`CAP_SLACK` (0.5% of the cap) past it (`cap_violations`). A 1 m sheet
of a 100 N/m membrane capped at 5% and hung by two corners ends 230 of
240 substeps past its cap at one iteration a substep, at most 7.2%
over it, and none at 12 iterations.

**Air.** `with_air(Air::new(wind))` adds quadratic drag
`−½ ρ A (C_n |u_n| u_n n + C_t |u_t| u_t)` on every triangle, where `u`
is its mean velocity relative to the wind. The drag enters the solve the
way gravity does, as an external acceleration in the inertial target.
A force added as a velocity kick between steps instead gives equilibria
that depend on the iteration count, so a wrong shape when the solve does
not converge. A 2.5 kN/m panel that should hang at 25.7° in the wind
hangs at 37.3° with a kick and at 25.7° with `with_air`, both with 60
iterations per step of 1/240 s. `read_stats` flags every substep of the
kicked run at a tolerance of 0.1 m/s².

**Self-contact rings.** By default a self-colliding surface keeps
primitives one edge apart out of contact only when the contact margin
reaches the rest distance between them, which is half a cell diagonal
on a grid. Under that distance only incident primitives are dropped. A
fold tighter than two cells then cannot pass through itself.
`ModelBuilder::set_soft_self_contact_rings` fixes the rings instead.

**Division planes.** On the CPU, every soft-contact pair found at a
detection gets a plane between its closest points [Chen 2026]. Each
displacement stops at 85% of its distance to its planes, so the two
sides of a pair cannot meet before the next detection. Neither side may
come within 1 µm of the plane. A displacement cut by the travel bound,
or by the plane of a pair that was outside the contact margin, detects
the pairs again, from where the particles stopped toward where the solve
put them, and carries on, up to `MAX_DETECTIONS` (16) detections per
substep. A cut by a pair inside the margin, where the contact force
acts, stands until the next detection. At the cap the rest of the motion
is lost, and `read_stats()` says so: it counts `detections`,
displacements cut by a plane (`plane_cuts`), those of pairs inside the
margin (`contact_cuts`), cuts by the travel bound (`bound_cuts`),
substeps that reached the cap (`detection_caps`), and particles left
short of their solved position (`short_particles`), with the largest and
the mean share of their step they lost (`max_lost`, `mean_lost`).

**Planes that fly along.** A plane that stands still brakes everything
that flies through it, also two layers that fly or fall side by side and
never come closer. The planes therefore move during the step, each side
with its particles' own predicted steps, and cut only what the solve
adds to them. Where the predicted steps would leave a pair less than
half its gap, or less than 2 µm, its four particles share their
mass-weighted mean step instead. This is checked again in each of 4
passes, so the sharing reaches four pairs far. If a pair still falls
short, all particles connected to it by pairs are drawn toward one
common step, the mean of the group, until every pair keeps its gap. One
common step leaves every gap as it is, so this always succeeds. A group
with a pinned particle has the common step zero.

The plane divides the gap that is left after this motion. For a pair
predicted inside the contact margin it stands at the middle, otherwise
each side gets a share in proportion to how far the rest of its step
closes toward the other, at least 5% each.

The same scene moves the same way at rest and carried along at 3 or
30 m/s, up to round-off. Where a step turns on a yes or no, round-off
can tip it: in a pile of four layers, start speeds changed by
1e-15 m/s moved single nodes by about a millimetre.

What this changes, against planes that stand still at the middle. That
column is provisional: it was measured with a switch in a trial version
of the solver.

| scene | standing planes | flying planes |
| --- | --- | --- |
| two equal free patches hit at 30 m/s, one at rest: common speed off by | 14.5 of 15 m/s | 0.12 m/s |
| four free layers 8 mm apart, one half falls at 10 m/s: braked by | 459 mm in 12 steps | 0.10 mm |
| free fold, 10 / 20 / 40 iterations: momentum gained, share of a half's | 9.2 / 7.9 / 5.5% | 6.6 / 2.8 / 1.2% |

**Processor and GPU differ here.** Flying planes exist on the CPU
backend only. On the GPU the planes still stand still at the middle of
the gap, so the losses in the table above under "standing planes" apply
there, and the same scene comes out differently on the two. Of the
example films with VBD, `silk_over_sphere`, `cloth_table`, `flags` and
the cable lab run on the GPU. The others run on the CPU: `cloth_snap`,
`cloth_fold`, `cloth_swing`, `trampoline`, `hammock`, `net_catch`,
`cord_fringe`, `cantilever_beams`, `vbd_cable`, `soft_drop`,
`soft_gripper`, `jelly_cube`, `jelly_stairs`, `twisted_bar` and
`sensor_field`.

*Limit: layers that already touch.* A cut inside the contact margin
stands, so parts of a pile that touch and move apart from each other
drag each other along. With four layers 5 mm apart, margin 6 mm and
steps of 1/240 s, the resting half stays put up to 2 m/s. At 3 m/s the
falling half moves it by 6.5 mm in 12 steps and is itself held back by
17 mm, at 10 m/s by about 170 and 200 mm. Standing planes leave the
resting half alone but hold the falling one back by about 120 and
470 mm.

*Limit: stiffness lost far away.* Contacts grow stiffer with every
iteration they stay penetrated. A repeated detection takes all of them,
in the whole model, back to the stiffness they had at the start of the
step. So a pile that lies still loses the stiffness it has just built up
whenever anything else is stopped, however far away. Layers 5 mm apart,
margin 6 mm, move by up to 2.9 mm in 12 steps of 1/240 s when half of
another pile, 5 m away, falls at 10 m/s. The seven other cases tried
(gaps of 5 and 8 mm, 3 and 10 m/s, second pile free or partly pinned)
move by nothing.

Keeping the stiffness cures the pile but costs the free fold, because
the first iterations of an impact are deep and stiffen the contacts
before anything has settled. The momentum the fold gains, here as a share
of half the cloth's mass at 1 m/s:

| on a repeated detection | 10 / 20 / 40 / 80 / 160 iterations | pile moves by |
| --- | --- | --- |
| all contacts go back (in use) | 5.9 / 2.5 / 1.1 / 1.5 / 0.9% | 2.9 mm |
| all keep their stiffness | 3.3 / 1.3 / 5.6 / 1.8 / 1.5% | 0 |
| all keep 99% of it | 2.9 / 1.5 / 3.3 / 1.4 / 1.2% | 0.04 mm |
| all keep 95% of it | 4.1 / 2.1 / 3.4 / 2.8 / 2.3% | 0.22 mm |
| back only where a particle was cut | 5.0 / 3.3 / 1.1 / 1.7 / 0.8% | 0 |
| the same, cut by over 5% of the margin | 5.3 / 3.3 / 1.1 / 1.3 / 0.9% | 0 |
| the same, by over 25% | 3.5 / 3.1 / 3.1 / 1.2 / 1.3% | 0 |
| the same, by over 100% | 3.3 / 1.1 / 2.9 / 2.9 / 2.0% | 0 |

None was as good as the first at every number of iterations, to a tenth.
All go the same way in the end: at 1000 iterations the first gains 0.18%
and the second 0.32%. In steps of 1/480 s instead of 1/120 s both gain
the same, 0.68% at 20 iterations.

Going back only where a particle was cut does protect the pile: next to
one that was shaken for 2 s, none of its contacts lost its stiffness.

The groups matter for the same scene. If the whole model moved with one
common step instead of each connected group with its own, the pile at
rest would move by 72 mm where the second one falls free at 10 m/s.

*Open: more momentum gained in very small steps.* The same fold in steps
of 1/1920 s gains 9.3% at 20 iterations and 3.7% at 80, against 0.68% and
0.02% in steps of 1/480 s. Almost all of it comes in the two steps in
which the halves meet. No particle is cut in them and one detection is
enough, but the solve ends far from balance. More iterations do not help:
8·10⁴ m/s² are left over after 20 and after 80 of them, while in the
steps around them the rest falls a hundredfold. In every iteration some
node still moves by about 0.8 mm, nearly as far as the halves close in
one step, and the deepest penetration goes up and down. The solve circles
instead of settling.
The guess was that a contact of 1000 N/m is too soft for so small a step,
since that number caps a stiffness that otherwise starts at mass over dt².
It is wrong: at 4000 N/m the cap no longer matters, 16 000 N/m gives the
same result, and the fold still gains 7.8% and 5.1% in the same two
steps. Why the solve circles is not known.

*Limit: a node between two driven surfaces.* A node pinched between two
surfaces whose particles are moved from outside has no position that
satisfies both. The cut then holds it at its planes. [Harmon 2008] names
the same case for its impact zones; the idea of moving a group as one
goes back to [Provot 1997] and [Bridson 2002].

The paper's Eq. 11 measures the plane from the vertex as
`δ_t / (δ_t + δ_v)` of the gap. Read literally, that gives the larger
share to the side that closes less. Newton's `place_dat_division_plane`
gives it to the side that closes more, and molla follows Newton's code.

The middle plane for pairs about to touch matters at stiff contacts. A
sheet dropped onto a pinned one at 1e5 N/m comes 7.2 mm deep into the
10 mm margin during the 20 iterations of the impact step when a standing
plane leaves it 95% of the gap, and 0.48 mm with that plane at the
middle. From 7.2 mm the iterations do not find back: the sheet ends up
2.2 mm to the side, where symmetry allows no sideways motion. With the
planes as described above it moves less than 0.1 µm to the side.

Self-collision makes a sheet's own primitives within four margins count
for its travel bound and its pairs. A sheet dropped flat onto a pinned
one lands the same with self-collision on or off, at 1e3 and at 1e5 N/m,
and one mesh holding both sheets lands as two meshes do.

The halves of a free fold thrown together at 1 m/s gain momentum as
the iterations stop short of the solution. A step changes the momentum
by minus the impulse of the net forces left at its end positions,
inertia included, and a unit test holds the two together to round-off.
The gain shrinks as the iterations grow:

| largest momentum, share of a half's | 10 iterations | 20 | 40 |
| --- | --- | --- | --- |
| planes standing at the middle | 9.15% | 7.94% | 5.51% |
| as described above | 6.63% | 2.82% | 1.20% |

`soft_self_collision` holds the order of the last row and each of its
values within a quarter. Where the planes stand and how they move is
guarded by the flights in `vbd_dat_truncation`, by the moving frames and
the half-falling pile in `vbd_moving_frame`, by the stiff landing in
`soft_self_collision`, and by random motions of three sheets of which no
two primitives may meet on the way.

Repeated detections cost time where motion is cut outside the contact
margin. Step times on one thread, against standing planes without new
detections:

| scene | median before | now | mean before | now | 95th percentile before | now |
| --- | --- | --- | --- | --- | --- | --- |
| ribbon piling up, 10 iterations, 1/240 s | 32 ms | 33 ms | 29 ms | 43 ms | 42 ms | 117 ms |
| free fold, 20 iterations, 1/120 s | 22 ms | 30 ms | 24 ms | 30 ms | 35 ms | 41 ms |
| free sheet of 25 by 25 nodes flying flat on, 8 iterations, 1/240 s | 300 ms | 125 ms | 300 ms | 125 ms | 320 ms | 133 ms |

A live simulation has to fit its slow steps into the frame, so for the
ribbon the 95th percentile counts, not the median.

**Stiff fabrics under impact.** A Gauss-Seidel sweep moves a correction
about one vertex per iteration. A 1 kg box dropped 0.45 m into a
25 kN/m canvas hammock of 64 by 64 nodes (4 substeps of 1/240 s)
stretches its worst edge by:

| iterations | plain | Chebyshev ρ 0.9 | Chebyshev ρ 0.95 |
|-----------:|------:|----------------:|-----------------:|
| 10 | 12.7% | 11.0% | 10.4% |
| 20 | 10.4% | 9.2% | 9.1% |
| 40 | 8.8% | | 9.5% |
| 80 | 8.0% | | |

The edge cap makes no difference here, and neither does Chebyshev
acceleration of the iterations [Wang 2015]. The acceleration also raises
the stretch of the cloth once it rests, from 2.8% to 8.5% at 40
iterations. When a fabric this stiff has to hold a strain limit under
impact, solve each step to convergence with Newton, as
[`BarrierSolver`](./barrier_newton.md) does. It carries the
same membrane and bending hinges; on the GPU it refuses the hinges.

**Swinging: small steps before many iterations.** An iteration moves one
vertex at a time, so the slow sideways swing of a whole sheet takes many
of them to arrive. A solve that stops early swings too slowly, and the
cloth looks stiff. The measure here is a limp strip of 20 by 5 cm at
149 g/m², held along its upper edge and let go at 4° in vacuum. It should
swing at `1.2024 √(g/L) / 2π` = 1.340 Hz. VBD on the CPU gives, in Hz:

| substeps × iterations per 1/60 s | 110 N/m, 2.5 cm cells | 1100 N/m, 2.5 cm | 110 N/m, 1 cm | 1100 N/m, 1 cm |
|---:|---:|---:|---:|---:|
| 6 × 12 | 0.92 | 0.35 | 0.43 | none |
| 12 × 6 | 1.11 | 0.48 | 0.59 | none |
| 24 × 3 | 1.23 | 0.63 | 0.77 | 0.29 |
| 36 × 2 | 1.27 | 0.73 | 0.88 | 0.35 |
| 72 × 1 | 1.27 | 0.90 | 1.02 | 0.57 |
| 72 × 2 | 1.34 | 1.11 | 1.20 | 0.62 |
| 144 × 1 | 1.33 | 1.16 | 1.23 | 0.78 |

"None" means that the strip does not cross the middle twice in 3 s. For
the same number of sweeps, more substeps with fewer iterations come
closer. Softer threads and coarser cells help as well: the work grows with
`k dt² / (w h²)`, with thread stiffness `k`, areal density `w` and cell
size `h`. [`BarrierSolver`](./barrier_newton.md) solves for the whole
sheet at once and gives 1.330 to 1.344 Hz for 1100 and 7000 N/m on both
meshes, at steps of 1/60 to 1/360 s.

An early stop can also add energy. A 1.3 m tablecloth of 64 by 64 nodes
(1100 N/m, 200 g/m²) falls over a round table. At 6 × 12 without air it
gains 0.114 J on the CPU, and its hem springs back up by 29 cm. At 36 × 2
in still air it gains 0.0001 J and springs back by 9 cm.

**Against measured cloth.** Both of these are hanging strips, not a
tablecloth.

- Y. Morikawa, "Measuring the Local Oscillation Properties of a
  Rod-Supported Cotton Fabric Strip in Free Damped Swing", Sen'i
  Gakkaishi 51 (1995), p. 333: the cotton strip above swings in air at
  1.18 ± 0.01 Hz. Its swing falls at 0.48 per second in the first 2 to 3 s
  and at 0.16 per second after that.
- Kim Jongjun, "A Study on the Dynamic Bending Properties of Textile Fabrics",
  Journal of Fashion Business 15(3) (2011), pp. 84–96: a hemp strip with a
  period of 0.54 s has a damping ratio of 0.213. Each swing is about a
  quarter of the one before.

The gap between 1.340 and 1.18 Hz is the air that the strip carries along,
which `with_air` leaves out: it models drag only. An exact solution for a
flat plate gives 0.042 kg/m² of air for the swinging strip, and with it
1.185 Hz. Implicit Euler damps a swing of angular frequency `ω` by
`ω² dt / 2` per second, here 0.29 at 1/120 s. That is about the size of
the measured decay by accident, not a match: the friction inside the cloth
is not modelled.

## Tet Neo-Hookean (Stage 20.2)

Per tet, the deformation gradient is `F = D_s · D_m⁻¹` with `D_s` the
current basis (`[x1−x0 | x2−x0 | x3−x0]`) and `D_m⁻¹` pre-inverted at
build time. The energy density is co-rotated Neo-Hookean:

```text
Ψ(F) = μ · (‖F‖² − 3) − 2μ · log J + ½ · λ · log² J     (J = det F)
```

Per-vertex contributions are scattered via the
`vertex_adjacent_tets` CSR (one `(tet_id, v_order)` pair per
adjacency) so the kernel fetches the right column of `D_m⁻¹` (the
gradient direction `m` for that vertex) and assembles the 3×3 block
without branches.

### Plasticity (Stage 20.3 + 20.4)

Multiplicative split `F = F_e · F_p` with **von Mises return mapping**:

- If `‖dev(τ_trial)‖ ≤ σ_y(ε_p)` → elastic, `F_p` unchanged.
- Otherwise → return-map onto the yield surface; accumulate `ε_p`;
  update `F_p`.

`σ_y(ε_p) = σ_y0 + H · ε_p` is the linear isotropic hardening rule.
**Kinematic hardening** (Stage 20.4) adds a per-tet back-stress
tensor `α` via the Prager / Ziegler evolution

```text
Δα = c · (2/3) · n̂ · Δγ
```

producing the **Bauschinger effect** (reverse-yield drop after
forward yielding) under cyclic loading. State lives on `State`:

```rust,ignore
pub tet_f_plastic:      Buffer<Mat3>,     // F_p, identity at start
pub tet_plastic_strain: Buffer<Real>,     // ε_p accumulator
pub tet_back_stress:    Buffer<Mat3>,     // α, zero at start
```

## Augmented VBD: soft + hard contact

```rust,ignore
pub enum VbdMode {
    /// Quadratic penalty `½ · k_c · pen²` per contact.
    Soft,
    /// Augmented-Lagrangian dual update — drives penetration → 0
    /// independent of contact stiffness.
    Hard,
}
```

**Soft mode** folds a per-contact penalty force / Hessian into the
per-vertex block. Cheap, allows ~1 mm steady-state penetration at
typical stiffness `k_c = 1 × 10⁵ N/m`.

**Hard mode** adds an augmented-Lagrangian dual variable `λ` per
particle. Each outer iteration:

```text
λ_v ← max(0, λ_v + k_c · pen_v)
g_v += λ_v · n
```

This drives `pen → 0` regardless of `k_c`. The cost is one extra
per-particle scratch buffer + a residual-evaluation pass per outer
iteration. **Use Hard mode when**:

- No-penetration is critical (a sealed cloth on a rigid body —
  fingertip grasp).
- Contact stiffness is too low for soft mode to keep penetration in
  spec.

## SDF-backed rigid contact (Stage 20.4)

For arbitrary-mesh rigid colliders, the VBD pipeline accepts a
**baked SDF backing volume**:

```rust,ignore
solver.with_sdf_grid(arc_sdf, world_transform);          // dense 3D texture
solver.with_sparse_sdf(arc_sparse_sdf, world_transform); // sparse NanoVDB-style
```

The post-substep fixup pass projects every soft-body vertex out of
any registered SDF surface, using the SDF's analytic normal +
distance. Stage 20.5 will wire this into the GPU contact kernel
directly via a dedicated `tet_sdf_contact` pipeline.

## Cross-mesh soft contact (Stage 33)

Two-way soft–soft VT (vertex–triangle) + EE (edge–edge) contact
between separately-registered soft surfaces (cloth + tet boundary
tris). The pipeline:

1. **Build** the cross-mesh BVH over `soft_surface_tris` (lazily,
   refit per substep, rebuilt on topology change).
2. **Gather** VT and EE candidate pairs via BVH traversal.
3. **Project** penetrating pairs in `vt_contact_sweeps` Jacobi sweeps
   per substep.

Per-surface `self_collision` toggles whether a vertex can collide
with triangles on its own surface (CSR `soft_vertex_incident_tris`
filters out the trivial "vertex is one of the triangle's corners"
cases).

Stage 33.4 adds **CCD pre-substep** for cloth–cloth pairs travelling
faster than `vt_contact_margin / dt`.

## Cable bending (Stage 20.2)

Per-vertex CSR `vertex_cable_bending_*` stores
`(v_prev, v_mid, v_next, role)` triples for every interior cable
particle. The discrete hinge energy

```text
E_b = ½ · k_b · (2·sin(θ/2))²       (θ = angle at v_mid)
```

contributes to the per-vertex Hessian + gradient. Setting
`set_cable_bending_stiffness(cable_id, 0)` (the default) disables
bending and the cable behaves as a pure stretch polyline.

## GPU port

| kernel | shader | role |
|--------|--------|------|
| `VbdClothKernel` | [`vbd_cloth.wgsl`](https://github.com/molla/molla/blob/main/crates/molla-kernels/shaders/vbd_cloth.wgsl) | per-vertex Newton block sweep |
| `SoftBvhGpu` | (BVH refit shader) | cross-mesh BVH refit |
| `SoftVtContactKernel` | (VT/EE pipelines) | cross-mesh contact gather + project |

All three are lazily constructed — scenes without soft surfaces pay
zero overhead. The vertex-block sweep iterates one colour pass per
dispatch, with within-colour parallel vertex updates.

## Configuration

```rust,ignore
pub struct VbdSolver {
    pub iterations: usize,           // outer Newton iters (default 8)
    pub substeps: usize,             // (default 1)
    pub contact_stiffness: f64,      // N/m (default 1e5)
    pub max_spring_stiffness: f64,
    pub vbd_mode: VbdMode,           // Soft / Hard
    pub vt_contact_margin: Real,
    pub vt_contact_sweeps: usize,
    pub sdf_backings: Vec<VbdSdfBacking>,
    /* … */
}
```

`iterations = 4` is the absolute minimum (visible jelly behaviour);
`8–12` is comfortable; `20+` is overkill outside research.

## Differentiability

`VbdSolver` has no adjoint. The solvers that do are listed in
[Differentiable stepping](../autograd/differentiable.md).
