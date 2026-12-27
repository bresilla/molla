# VBD

[`VbdSolver`](https://docs.rs/molla/latest/molla/solvers/struct.VbdSolver.html)
is molla's **Vertex Block Descent** soft-body solver — a true
implicit-Euler step solved by per-vertex 3×3 Newton blocks in a
graph-coloured Gauss-Seidel sweep. Stage 20 onward.

References:

- Chen, Liu, Yang, Yuksel (2024). *Vertex Block Descent.* SIGGRAPH.
- Giles, Diaz, Yuksel (2025). *Augmented Vertex Block Descent.*
  ACM Trans. Graph. 44(4).
- [Baraff 1998] Baraff, Witkin (1998). *Large Steps in Cloth
  Simulation.* SIGGRAPH.
- [Kim 2020] Kim (2020). *A Finite Element Formulation of Baraff-Witkin
  Cloth.* Computer Graphics Forum 39(8), SCA.
- Chen, Hsu, Ayman, Macklin (2026). *Divide and Truncate.*
  arXiv:2604.15513.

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

**Woven fabric.** `ClothMaterial::woven(warp, weft, shear, thickness,
areal_density)` takes the stiffness per unit width (N/m) along the warp,
along the weft and in shear, as fabric tests such as KES-F and FAST
report them. With `u` and `v` the deformed warp and weft thread
directions of a triangle, the energy per unit area is

```text
ψ = warp/2 (|u| − 1)² + weft/2 (|v| − 1)² + shear/2 (u · v)²
```

which is the stretch and shear of Baraff and Witkin [Baraff 1998] with
a stiffness for each thread. The threads come from the mesh:
`add_cloth_sheet` lays the warp along its first axis, and
`add_cloth_mesh_with_threads` takes `ClothThreads::Warp(direction)` or
the (u, v) coordinates of every triangle corner (`ClothThreads::Corners`).
Every triangle projects the warp onto its rest plane and puts the weft
at a right angle to it in that plane, so the two triangles of a square
share their frame whatever their corner order or the mesh's diagonal
pattern. A woven membrane without thread directions is a build error.

The vertex solve takes the positive part of each term's tangent in
closed form [Kim 2020]. A thread contributes
`k (d dᵀ + max(1 − 1/|f|, 0) (I − d dᵀ))` along its direction `d`. The
shear tangent `g gᵀ + (u·v) H` on `[u; v]`, with `g = [v; u]` and `H` the
swap of the two columns, has the eigenvalue
`(|u|² + |v|² + √((|u|² + |v|²)² + 12 (u·v)²)) / 2` in the span of `g`,
a negative one beside it, and `±u·v` twice each on the halves of the
columns' sum and difference. Only the positive ones are kept. A test
checks each projected term `P` against its raw tangent `H`: `P` positive
semi-definite, `H − P` negative semi-definite and `P (H − P) = 0`.
Woven membranes run on the CPU VBD solve and on both `BarrierSolver`
backends; the GPU VBD solve refuses them for now.

The shear term has no locking angle. Real fabric jams past a shear angle
of about 30 to 50°, and its shear stiffness then rises steeply. This
model keeps the same stiffness at any angle.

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
sides of a pair cannot meet before the next detection. The plane leaves
each side a share of the gap in proportion to how far its predicted
step closes toward the other, at least 5% each, and half when neither
side closes. Neither side may come within 1 µm of the plane. A node
trailing a primitive of its own sheet in free flight thus keeps 95% of
the gap ahead of it, not half. A displacement cut by the travel bound,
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

The paper's Eq. 11 measures the plane from the vertex as
`δ_t / (δ_t + δ_v)` of the gap. Read literally, that gives the larger
share to the side that closes less. Newton's `place_dat_division_plane`
gives it to the side that closes more, and molla follows Newton's code.

With planes at the middle of the gap, as before, a patch flying at a
pinned sheet at 30 to 90 m/s lost 54 to 56% of its speed in the last
step before the contact margin. Two patches of mass ratio 10 flying at
each other changed their total momentum by up to 76% of the lighter
one's before they met. With the planes placed by how far each side
closes, both keep their flight to round-off until the margin.

Self-collision makes a sheet's own primitives within four margins count
for its travel bound and its pairs. A sheet dropped onto a pinned one at
a contact stiffness of 1e5 N/m therefore lands up to 1.05 mm from where
it lands with self-collision off on both sheets. Two self-rings of
exclusion still leave 0.42 mm, and at 1e3 N/m the two runs agree. One
mesh holding both sheets lands exactly as two self-colliding meshes do.

The halves of a free fold thrown together at 1 m/s gain momentum as
the iterations stop short of the solution. A step changes the momentum
by minus the impulse of the net forces left at its end positions,
inertia included, and a unit test holds the two together to round-off.
Cuts inside the iterations slow the
solve at contact, and after contact runs with different iteration
counts take different paths, so the drift does not shrink steadily with
more iterations:

| largest momentum, share of a half's | 10 iterations | 20 | 40 |
| --- | --- | --- | --- |
| planes at the middle | 9.15% | 7.94% | 5.51% |
| planes by approach | 6.89% | 2.11% | 3.71% |

Repeated detections cost time where motion is cut outside the contact
margin. On one thread, a ribbon piling up at 10 iterations and 1/240 s
takes 40 ms a step against 28 ms with planes at the middle. A free fold
at 20 iterations takes 26 ms against 24, and a sheet spinning in its
own plane 22 ms against 27. At 36 substeps of 2 iterations the ribbon
costs the same per substep and the fold 3% more; at 6 substeps of 12
the ribbon costs 11% less and the fold 2% more. A free
sheet flying along its own plane at 10 and 20 m/s costs 3.6 and 6.7
times as much as before, because it no longer loses its speed.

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
[`BarrierSolver`](./barrier_newton.md) does. It carries cloth as
springs, not as the FEM membrane.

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
