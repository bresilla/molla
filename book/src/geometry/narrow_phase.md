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
produce 4; cylinder–plane / capsule–plane up to 2; two round sides up
to 3; everything else 0 or 1. The material fields (`friction`, `rolling_friction`,
`torsional_friction`, `restitution`) are stamped on every emitted
manifold by the post-loop at `narrow_phase.rs:368-374` — the
geometry routines themselves don't touch them.

### Contact along a round side

A cylinder lying on a cylinder, a capsule on a cylinder, or a cone on its side
touches along a line. `round_side_ends` (`manifold.rs`) reports both ends of the stretch where
the two sides overlap. The sides curve apart from each other, so an end that
lies sideways by `s` is higher by about `s² / 2R`, with `R` the sum of the
radii. Each end is read on both real surfaces along the normal (`round_exit`),
so its points lie on both shapes and its depth never exceeds the overlap. The
sideways way is shared between the shapes by their radii, and an end moves
inwards when it would pass a flat cap. Places on the two lines are matched
along their mean direction, so the pair gives the same contacts in either
order. `tests/either_order.rs` checks this for 25 pairs of shapes,
turned freely and nearly parallel.

When the axes turn apart, both ends rise and fade out. A third point at the
lowest place of the line then takes over, with only the depth by which it
exceeds the two ends together. The sum of the depths passes from twice the
overlap for parallel axes to once the overlap for crossed ones, without a
jump. Beside the ends, the depth of the middle point is therefore its share
and not the full overlap.
`contacts_on_a_roller_fade_without_a_jump_as_the_axes_turn_apart` turns a
wheel and a capsule in small steps and checks the sum of the depths and their
moment. `a_wheel_on_a_roller_keeps_both_ends_through_tiny_turns_on_device`
checks the ends on the GPU.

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

Corners that stick out of the prism by less than a rounding tolerance are kept.
A point where an edge crosses the prism's side always lies between the edge's two
corners. Computed without that bound, an edge with one corner just inside the
tolerance and one just outside gave a point up to 36 m away from two 40 cm cubes,
and real corners were dropped in its place.

When an edge pair is the separating axis, the clipped face points are
not the deepest: the deepest point is where the two edges cross, which
is the GJK/EPA witness. Clipping counts as exact only when the reference
face separates the pair as well as the witness normal does, within
`FACE_TIE` of the smaller shape. Otherwise the witness joins the clipped
points whenever it is deeper. Before this rule, a clipped point within
the look-ahead `max_dist` was enough to leave the witness out, so an
edge-edge overlap could be reported as a speculative gap. In
`collision_pour` (seed 104), two hulls overlapping by 5.84 mm were
reported 8.3 mm apart. `overlapping_hulls_of_the_pour_report_their_exact_depth`
keeps that pose.
`shallow_polytope_overlaps_report_their_exact_depth` pushes 2000 random
box and hull pairs 0.01 to 10 mm into each other along random directions.
It runs both shape orders with a 2 cm look-ahead and checks that the
deepest point is the exact separating-axis depth.
`shallow_box_pairs_reach_their_exact_depth_on_device` checks the same on
the GPU for boxes. On the apart poses, the same test checks that every
GJK `Disjoint` carries a proof: the support along the final direction,
`v·w/|v|`, is positive and matches the reported distance to 1e-9 of the
shape size.
`crossing_box_ridges_turning_toward_parallel_keep_their_loaded_contacts`
turns one box ridge across another in 0.05° steps. It checks that no
point carrying a fifth of the depth enters or leaves the manifold or
changes its contact id between steps.

`separating_axis` moves the witness normal onto a supporting face when
that face separates the pair as well as the separation bound (below),
within `FACE_TIE` (1e-3) of the smaller shape. A face that is up to that
margin deeper than the separating axis therefore still gives the normal,
and a box lying nearly flat keeps its face and four points from step to
step. When the points clipped along that face reach deeper than the
bound, they are raised together until the deepest one sits at the bound
(`lift_points`, and `lift_contacts` in WGSL).
Points that are not that deep are left alone. This happens when the
incident shape's deepest point lies outside the reference face, so the
clipping never reaches it. Before this change the manifold reported the
face's depth instead, up to 0.4 mm too deep on 40 cm boxes, and the
depth jumped by that much where the rule changed from the face to the
separating axis. With a tie of 1e-9 and no lift, the normal switched
between the two faces of a stack, and
`stacked_crates_keep_one_face_across_tiny_tilts` failed.
`a_box_lying_on_a_box_keeps_its_face_through_tiny_tilts` and its device
twin tilt a 40 cm box on another by 0 to 1e-3 rad about five axes. In
every pose and both orders, the manifold must keep four points on a face
normal, and that normal may turn no further than the tilt between
neighbouring poses.
`the_deepest_point_holds_where_the_face_rule_changes_sides` and its
device twin turn a 120 cm plank about its low edge, which rests 5 cm
deep on a 40 cm post. The turn passes through the tilt where the normal
leaves the post's face for the plank's. Between neighbouring tilts, the
deepest separation may change only as far as the turn moves the plank.
Without the lift it jumps by the tie, 0.4 mm.

The separation bound comes from separating-axis theory. Along any unit
axis, the overlap of the two shapes' projections is at least the
penetration depth, so the separation measured along an axis can only be
too deep, never too shallow. `separating_axis` measures the witness
normal, the two supporting faces along it (A's along the normal, B's
against it), and the axis of every edge pair of those two faces. The
bound is the largest of these separations. An edge pair counts only when
its own edges lie on the shapes' supports along its axis, within the
tie. Otherwise a ridge parallel to the touching one gives the same axis
at the wrong place. On two crossed box ridges, the face that a contact
starts from holds both the touching ridge and a side ridge 14 cm away,
and without this condition the contact landed on the side ridge.
`edge_contacts_take_the_touching_ridges_over_parallel_ones` and its
device twin require every loaded point to lie within √2 times the depth
of both touching ridges, the farthest the overlap of the two ridge wedges
reaches, and the CPU test also requires both edges to lie on the shapes'
supports.
A cheap test on the two faces' own vertices skips most pairs before the
support of the whole shape is taken. A pair is skipped when its edges
are not extreme within their faces, which the support condition would
reject anyway. It is also skipped when the gap between its edges, which
the separation cannot exceed, does not beat the face or the witness.
Neither skip changes the result.
The axis of an edge pair is the cross product of the edges. Its part
along the edges' mean direction is removed, which cancels the rounding
along the edges in f32. When the sine between the edges is below
`EDGE_CROSS_FLOOR` (1e-5), the axis is the offset between the edges'
closest points, without its part along the first edge. Faces with more
than `FEATURE_EDGES` (8) edges keep the 8 that reach farthest along the
normal.

When an edge pair beats both the face and the witness by more than the
tie, it gives an edge contact (`edge_points`, and `edge_contacts` in
WGSL). The contact has a point where the two edges cross, at the bound.
At each end of the edges' overlap there is one more point: the vertex of
whichever edge ends there, with its real gap to the other shape along
the axis. On the CPU that gap is a ray entry through the other shape's
face planes, and on the GPU a slab test on the box. Choosing the vertex
by where the overlap ends makes the contact the same in both shape
orders.
Without the bound, the device could keep a face normal far deeper than
the separating axis. On slot 42 of the shallow-box test, the device
normal was a box face 38.96 mm deep, while the separating axis, an edge
pair, was 5.85 mm.
The device EPA can stop before it converges. A box pair then starts from
whichever is shallowest: the centre direction, a face normal or one of
the nine edge-pair axes (`box_start` in WGSL). Other pairs start from the
centre direction.
`equal_boxes_stacked_in_line_are_held_level_on_both_backends` stacks equal
boxes whose sides lie in one plane, turned by up to 1e-3 rad. Rounding
can leave the CPU and the device with different corners there. Every point
must still have the stack's depth and normal, and the points must reach
as far around the upper box's centre as the shared face does.
`near_parallel_box_ridges_reach_the_separating_axis_depth` and its device
twin cross 10 m box ridges at 0 to 0.1 rad, 1 mm deep and shallower. In
both orders, and from the GJK/EPA contact, the centre direction and the
best face, the deepest point must be the exact separating-axis depth to
0.02 mm.
`crossing_box_ridges_push_alike_in_both_orders` checks that both orders
reach the same depth. Wherever an edge contact is taken, it also checks
that both orders push and turn the boxes alike, and that every point
lies on both boxes.
`deep_crossing_box_ridges_load_the_whole_overlap` checks that the end
points carry the wedge depth across the whole overlap.
`a_box_lying_beside_a_ridge_crossing_is_not_held_level` puts a 1 m box
20 cm beside the crossing. Its loaded points must all lie on one side of
its centre, so the box can tip.

`reduce_points` then cuts the manifold to four points. It treats depths
within a thousandth of the patch spread (the largest distance of a
contact from the patch centroid) as tied. Among tied points it keeps the
one farthest from the centroid, so a resting stack does not switch its
points with roundoff tilt. The WGSL `reduce_contacts` uses the same tie.
The guarantee is therefore: the deepest point is kept to within
`1e-3 × spread`. On a contact patch a metre wide, the reported depth can
be up to a millimetre short of the deepest point.

## Touching faces

Two faces that touch exactly have a separation of zero plus rounding, and
the rounding differs from corner to corner. A strict test against the
detection distance keeps some corners and drops others, or drops the whole
pair. Two flat-faced shapes therefore count as touching up to a small
tolerance beyond their margin:

- on the CPU, `TOUCH` (1e-9) of the larger shape's size;
- on the device, 1e-6 of that size, plus 4.8e-7 of the shapes' distance
  from the origin, because world positions are `f32` there.

The tolerance is added to the detection distance in `pair_contact` and in
`pair_skin` (`narrow_common.wgsl`), so every test inside the manifold code
sees the same one. The broad phase inflates its bounds by the same rule.
A contact in this band keeps its true `separation`, and its `depth` is
zero instead of a negative rounding error. Boxes, triangles
and hulls are flat-faced, and so are planes, height fields and meshes, which
have no size of their own: the shape resting on them sets the tolerance, and
two meshes have none. On the device it applies to boxes and planes. Round
shapes, cylinders and cones included, keep the strict test.

`box_faces_touching_to_rounding_give_four_points` and its device twin
place box pairs 1e-12 m apart, touching, and 1e-12 m deep, at four places
and in four orientations, and require four points from each.
`every_pair_of_a_touching_stack_is_found_with_four_points` runs both
phases on stacks of twelve cubes along each axis, touching or 1e-12 m apart.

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
