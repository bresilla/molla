# Narrow phase

The narrow phase consumes the broad-phase pair list and produces
real contacts. Entry point is `pair_contact` in
`crates/molla-geometry/src/narrow_phase.rs:48`:

```rust
pub fn pair_contact(
    model:               &Model,
    state:               &State,
    pair:                ShapePair,
    default_friction:    Real,
    default_restitution: Real,
    out:                 &mut Vec<ContactManifold>,
);

pub struct ContactManifold {
    pub a_shape:             u32,
    pub b_shape:             u32,
    pub point:               Vec3,
    pub normal:              Vec3, // unit, points A → B
    pub depth:               Real, // ≥ 0 on output
    pub friction:            Real,
    pub rolling_friction:    Real,
    pub torsional_friction:  Real,
    pub restitution:         Real,
}

pub const MAX_MANIFOLD_POINTS: usize = 4;
```

The contact normal points from `a` toward `b`. Solvers correct
`b += depth * normal` and `a -= depth * normal`. `depth > 0` is the
overlap; values arrive non-negative.

## Per-pair material rule

`pair_material` (`narrow_phase.rs:382`) combines per-shape friction
/ restitution / rolling / torsional values via `max`, matching
Newton's pair rule. The shape arrays are guaranteed finite at this
point — the builder substitutes the `NaN` "use default" sentinels
with the configured defaults at finalize time. Pairs that exceed
the array (which would indicate an upstream bug) fall back to the
caller-supplied `default_*`.

## Dispatch table

`pair_contact` is one giant `match` on `(geom_a, geom_b)`. The
order matters: special primitives (`Plane`, `TriMesh`,
`Heightfield`, `Sdf`) are dispatched **before** the generic GJK +
EPA arm because GJK is not well-defined against unbounded /
discontinuous supports.

### Fast paths (closed-form)

* `Sphere`–`Sphere` → `sphere_sphere`
* `Sphere`–`Plane` → `sphere_plane` (with `flip_manifold` reverse)
* `Sphere`–`Box` → `sphere_box`
* `Box`–`Plane` → `box_plane` (up to 4 manifold points — keep four
  deepest corners)
* `Box`–`Box` → `box_box_sat` (15-axis SAT with face/edge/face-edge
  manifold extraction, `narrow_phase.rs:594`)
* `Sphere`–`Capsule` → `sphere_capsule`
* `Capsule`–`Plane` → `capsule_plane` (up to 2 manifold points,
  one per cap)
* `Capsule`–`Capsule` → `capsule_capsule` via
  `closest_segment_segment`
* `Sphere`–`Ellipsoid` → `ellipsoid_sphere`
* `Plane`–`Ellipsoid` → `ellipsoid_plane`

Each routine has a "reversed" sibling that calls into the canonical
form then maps the output via `flip_manifold` so the `a`/`b` order
on the input pair is preserved on the output.

### Plane fallbacks

* `Cylinder`–`Plane` → `cylinder_plane_fallback`
* `Cone`–`Plane` → `cone_plane_fallback`
* `ConvexHull`–`Plane` → `hull_plane_fallback`

These exist because plane is a half-space — GJK can't terminate
against it (the support function is unbounded). The fallback
walks the convex shape's "lowest" support points along the plane
normal directly.

### Mesh / heightfield / SDF (priority-routed)

`(TriMesh, _)` / `(_, TriMesh)` → `trimesh_pair`. The mesh-side
[BVH](./bvh.md) is walked: query the mesh BVH with the other
shape's world AABB, recover the triangle list, dispatch
per-triangle narrow phase.

`(Heightfield, _)` / `(_, Heightfield)` → `heightfield_pair`.
Expands the AABB into the grid coordinate system, generates
touching triangles on the fly (two per quad cell), routes through
the same triangle-based GJK+EPA path as TriMesh.

`(Sdf, _)` / `(_, Sdf)` → `sdf_pair`. Ball-marches against the
analytic SDF gradient. (Voxelised SDF grids go through the
[hydroelastic](./hydroelastic.md) path instead, since they're the
"soft body has a pressure field" use case.)

### GJK + EPA

Everything else (capsule-box, cylinder-cylinder, ellipsoid-box,
triangle-\*, cone-\*, hull-\*) routes through
`gjk_epa_pair_with_hulls` (`narrow_phase.rs:1385`). [GJK](./gjk.md)
either returns "disjoint" (no contact) or hands its 4-vertex
simplex to [EPA](./epa.md) for the penetration-depth pass. The
`hulls` parameter resolves `ShapeGeometry::ConvexHull { hull_id }`
support queries against the model's hull table.

## `NarrowPhaseBackend` (Stage 28.1 v2)

The backend is selectable at runtime via
`CollisionPipeline::set_narrow_phase_backend`:

```rust
pub enum NarrowPhaseBackend {
    Gjk,    // (default) CPU GJK + EPA via pair_contact
    MprCpu, // CPU MPR portal refinement (geometry/mpr.rs)
    MprGpu, // GPU MPR batch dispatch (kernels/mpr.rs)
}
```

* **`Gjk`** — the default. Best general-purpose choice; no GPU
  dependency, exhaustive shape-type support.
* **`MprCpu`** — prefer when EPA's polytope expansion stalls (deep
  penetration scenes — cloth reset states, MPM coupling). MPR
  returns depth + normal in one algorithm.
* **`MprGpu`** — batches all eligible convex pairs through one
  dispatch on the [`MprKernel`](./mpr.md). Wins on pair counts ≥
  256 where the per-dispatch overhead amortizes.

Pairs the chosen backend cannot resolve (Plane, TriMesh,
Heightfield, SDF, Triangle on either side, or GPU `FALLBACK`
status) fall through to the CPU GJK + EPA path transparently —
callers always get a complete manifold set.

When the full GPU narrow phase is enabled
(`CollisionPipeline::enable_gpu_full_narrow_phase`), it takes
precedence over the MPR backend choice. Both run on the GPU but
only one at a time — they're alternative implementations of the
same convex-pair contract.

## Output contract

`pair_contact` pushes 0..N `ContactManifold` entries onto `out`,
where `N ≤ MAX_MANIFOLD_POINTS = 4`. Box–box and box–plane can
produce 4; cylinder–plane / capsule–plane up to 2; everything else
0 or 1. The material fields (`friction`, `rolling_friction`,
`torsional_friction`, `restitution`) are stamped on every emitted
manifold by the post-loop at `narrow_phase.rs:368-374` — the
geometry routines themselves don't touch them.

### Depth of a clipped manifold

For polytope pairs, `feature_points` (`manifold.rs`) takes the face of
each shape that is most aligned with the contact normal. The face better
aligned with the normal is the reference face. The other shape's face is
clipped to the prism of the reference face, and each clipped point is
measured against the reference plane. The incident shape's deepest point
along the normal is also clipped and measured as one more candidate.
That face does not always contain this point: for a tumbling hull, the
most aligned face can miss the vertex that reaches deepest.

When a face normal is the separating axis, the deepest unreduced point
then equals the exact separating-axis depth.
`face_separated_polytope_pairs_reach_their_exact_depth` checks this on
random box and hull pairs in both shape orders, and
`face_separated_box_pairs_reach_their_exact_depth_on_device` checks it on
the GPU.

`reduce_points` then cuts the manifold to four points. It treats depths
within a thousandth of the patch spread (the largest distance of a
contact from the patch centroid) as tied. Among tied points it keeps the
one farthest from the centroid, so a resting stack does not switch its
points with roundoff tilt. The WGSL `reduce_contacts` uses the same tie.
The guarantee is therefore: the deepest point is kept to within
`1e-3 × spread`. On a contact patch a metre wide, the reported depth can
be up to a millimetre short of the deepest point.

## Known gap: position residues on Mesa software Vulkan

The resident GPU narrow phase can take each body's position as an f32 high
part plus an f32 residue (`plane_position_residues`). It adds the residue
with compensated f32 sums in `narrow_epa.wgsl` (`plane_sum`, `plane_add`,
`plane_round`). On an NVIDIA RTX 4080 the residue survives. On llvmpipe
(Mesa lavapipe, LLVM 21.1.8) the residue is lost, and three resident tests
fail:

| test | device depth | expected |
|---|---|---|
| `sphere_sphere_contacts_preserve_depth_symmetry_and_halted_status`, pair 2 | 6.347894668579102e-4 | 6.34765625e-4 |
| `sphere_box_analytic_contacts_cover_faces_edges_inside_and_low_translation_bits`, pair 0 | 0 | 9.765625808011436e-13 |
| `resident_plane_depths_consume_sub_ulp_body_translation_residues`, pair 0 | 0 | 9.536742894344983e-16 |

In each case the error equals the dropped residue: 2.384e-8 for the
sphere pair, and the whole sub-ulp depth for the other two. WGSL has no
qualifier that stops a compiler from simplifying `(a + b) - a`, so the
residue path is only exact on drivers that keep the atomic round trip in
`plane_round` as a rounding barrier.

## Known limit: host contacts for hulls, meshes and heightfields

The resident GPU narrow phase only handles the kinds listed in
`Model::shape_geom_kind`: sphere, plane, box, capsule, cylinder, cone and
ellipsoid. `ModelBuilder` gives ConvexHull, TriMesh, Heightfield, Sdf and
RoundCylinder the kind `0xff`, and the GPU kernels skip those shapes.
A GPU rigid world that contains a hull, mesh, heightfield or round cylinder
therefore detects its contacts on the CPU every step. `upload_host_contacts`
(`rigid_contacts_gpu.rs`) packs them into the GPU buffers, and the later
stages run on the GPU. These are the full CPU manifolds, so a hull resting
on a face keeps up to four points. What it costs is a host narrow phase and
an upload every step.
