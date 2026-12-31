# GJK

Gilbert–Johnson–Keerthi finds whether two convex shapes overlap.
On overlap it yields the 4-vertex Minkowski-difference simplex that
[EPA](./epa.md) needs for the penetration-depth pass. On
disjoint inputs it additionally returns the closest points on each
shape and the distance between them.

References:

* Ericson, *Real-Time Collision Detection* (2005), §9.5.
* van den Bergen, *A Fast and Robust GJK Implementation* (1999).

CPU implementation: `crates/molla-geometry/src/gjk.rs`. GPU
boolean-overlap port: `crates/molla-geometry/shaders/gjk.wgsl` (Stage 15).

## Public API

```rust
pub struct GjkDistance {
    pub point_a:  Vec3,
    pub point_b:  Vec3,
    pub distance: Real,
}

pub enum GjkResult {
    Disjoint(GjkDistance),
    Overlap(GjkSimplex),
}

pub struct GjkSimplex {
    pub points: Vec<SupportPoint>,
}

pub struct SupportPoint {
    pub w: Vec3, // support_A(d) − support_B(−d)  (Minkowski-diff)
    pub a: Vec3, // support_A(d)                 (world)
    pub b: Vec3, // support_B(−d)                (world)
}

pub fn gjk(
    geom_a: ShapeGeometry, xf_a: &Transform,
    geom_b: ShapeGeometry, xf_b: &Transform,
) -> GjkResult;

pub fn gjk_with_hulls(
    geom_a: ShapeGeometry, xf_a: &Transform,
    geom_b: ShapeGeometry, xf_b: &Transform,
    hulls:  &[Vec<Vec3>],
) -> GjkResult;
```

`SupportPoint` keeps the per-shape support points alongside the
Minkowski-difference vertex. That lets the disjoint-case path
recover world-space closest points on the originals via the
simplex's barycentric weights without re-running the support map.

## Algorithm

GJK walks a simplex (up to 4 vertices) through Minkowski-difference
space, searching toward the origin. Each iteration:

1. Compute `v` = closest point on the current simplex to the
   origin in Minkowski space.
2. Search direction is `-v`. Take a new support point along that
   direction in the Minkowski difference.
3. Termination check: if the new support is no closer to the
   origin than `v` already is, the simplex has converged → return
   `Disjoint`.
4. Otherwise add the new point and reduce the simplex to the
   smallest sub-feature (vertex / edge / triangle / tetrahedron)
   containing the origin's projection.
5. If the tetrahedron contains the origin → return `Overlap`.

The termination criterion (Ericson §9.5) is

```text
v·v - v·w ≤ ε · v·v        where w is the new support point.
```

i.e. the new support cannot push the closest point closer to the
origin than the current `v`.

```rust
// gjk.rs:111-128 (excerpt)
let v_dot_v = v.length_squared();
let new_pt  = compute_support(geom_a, xf_a, geom_b, xf_b, hulls, -v);
let v_dot_w = v.dot(new_pt.w);
if v_dot_v - v_dot_w <= 1e-10 * v_dot_v {
    let (pa, pb, dist) = closest_on_simplex_with_points(&simplex);
    return GjkResult::Disjoint(GjkDistance { point_a: pa, point_b: pb, distance: dist });
}
```

The distance is only as good as the simplex. On a floor 120 m wide GJK could
report a gap for a wheel that stood up to 0.4 um in it. The contact search
(`closest_contact`) therefore believes a gap only when the supports of both
shapes lie apart along the line between the closest points, which proves it.
Otherwise it looks for the depth (`a_body_in_a_wide_floor_always_touches_it`).

A round body that lies along a long edge gives triangles a metre long and less
than a millimetre high. Rounding spoils the plane of such a triangle, and with it
the closest point, by up to half a metre. When its height is below a thousandth of
its longest side, `bary_triangle` therefore tries its three edges as well and takes
the nearest result.

For curved shapes `refine` moves B clear along the direction found so far and reads
the closest points there. If a try turns the direction, B stood too far to the side,
and the point belongs to that place and not to the pair. The contact search keeps a
point only when the distance between the closest points agrees with the depth, and
otherwise reads it again along the final direction. `round_on_edge.rs` checks wheels,
rolls, capsules and cones along a log and along the edge of a step: every point lies
on both shapes to 0.01 mm (`contacts_along_an_edge_lie_on_both_shapes`).

## Simplex update

`reduce_simplex` replaces the simplex by the vertices that carry its point
closest to the origin:

* **2 vertices.** The origin is projected onto the segment and clamped to
  its ends.
* **3 vertices.** `closest_on_triangle` takes the region of the triangle
  (corner, edge or inside) the origin projects to, by Ericson's tests. In a
  thin triangle rounding can pick the wrong region. The answer is therefore
  checked: no corner may lie nearer to the origin along the direction found.
  If one does, the nearest of the three edges and the inside is taken.
* **4 vertices.** Each face with the origin on its outer side is treated as
  a triangle and the closest one is kept. With no such face, the tetrahedron
  contains the origin.

Long shapes that touch along a line, such as a capsule lying along a roller,
produce thin triangles all the time. Without the check, GJK stopped early
there and reported too large a distance: a capsule 0.1 mm deep in a roller
counted as separate in some poses. The test
`the_distance_is_the_gap_along_the_line_between_the_closest_points` turns a
wheel over a roller through small angles and compares the distance with the
gap between the supports.

## Closest-point recovery

When GJK terminates `Disjoint` with 1, 2, or 3 simplex vertices,
`closest_on_simplex_with_points` projects the origin onto the
simplex sub-feature, recovers barycentric weights, and combines
the per-shape `a`/`b` support points by the same weights:

```rust
// gjk.rs:350-373 (excerpt)
fn closest_on_simplex_with_points(s: &[SupportPoint]) -> (Vec3, Vec3, Real) {
    match s.len() {
        1 => (s[0].a, s[0].b, s[0].w.length()),
        2 => {
            let t  = project_t_onto_segment(s[0].w, s[1].w);
            let pa = s[0].a + (s[1].a - s[0].a) * t;
            let pb = s[0].b + (s[1].b - s[0].b) * t;
            (pa, pb, ((s[0].w + (s[1].w - s[0].w) * t).length()))
        }
        3 => /* barycentric on triangle */,
        4 => /* should be Overlap; fall back to closest face */,
    }
}
```

This is what makes GJK *useful* for non-contact queries
(distance-to-shape pickers, swept tests, IK reachability): the
"disjoint" branch is genuinely informative, not just a no-overlap
flag.

## Iteration cap

`MAX_ITERS = 64` (`gjk.rs:90`). On adversarially-shaped inputs
(numerically near-tangent surfaces) the no-progress termination
fails to trigger and GJK can spin. The cap means it bails out and
treats the situation as "touching" — handing off whatever closest
points the current simplex produces. Empirically the cap is hit
only on synthetic stress tests; production scenes converge in
≤ 8 iterations.

## GPU port (Stage 15)

`shaders/gjk.wgsl` runs the boolean overlap variant — one thread
per shape pair from the broad phase. The per-pair output is a
`u32` flag (0 = disjoint, 1 = overlap). When the host has bound a
real simplex output buffer the kernel additionally writes the
4-vertex Minkowski-difference simplex into
`gjk_simplex[i]` (12 × `vec4<f32>` per pair: 4 vertices × 3 vec3
each for `w`, `a`, `b`) for EPA to bootstrap from.

The overlap search takes at most 32 rounds. In single precision it can come back
to the same simplices when the shapes touch along a face or an edge. If the
nearest simplex is then closer than the rounding of the positions, the pair counts
as touching. Any other pair is undecided: it keeps the direction along which
the shapes overlapped least, and the narrow phase refines that direction into a
contact. `RigidWorld::gpu_contact_searches` counts them, together with the pairs that
overlap but found no place for a contact, and those whose direction still moved
when the 48 rounds of the refinement ran out.

A wheel, roll or capsule on a log or on the edge of a step gets a contact that lies on
both shapes to 0.01 mm, along the direction the processor finds to half a degree. Boxes on
boxes or on a floor keep their contacts to 5 um in place and 0.04 um in depth; a recorded
run with boxes on the card therefore does not repeat bit by bit across this change.
Two tests measure this over 48 000 poses and 32 rolling bodies:
`contacts_along_an_edge_lie_on_both_shapes_on_device` and
`round_bodies_over_a_step_end_as_on_the_processor`. No example scene rolls a round body
over an edge on the card, so these tests alone carry the proof.

What the card does not get right:

- **A cone on a step edge.** In 337 of 4000 poses the direction is more than half a degree
  from the processor's. All but two of them are less than 4 um deeper, the worst is
  0.15 mm deeper. Three contacts lie more than 0.1 mm off a shape, the worst 0.85 mm.
- **The axis inside a box.** When the axis of a wheel, roll, capsule or cone lies inside a
  box, as after a very hard blow, the card may push it out along a way that is not the
  shortest, in up to 7 % of the tested poses and by up to 16 mm more.
  `gpu_contact_searches()` counts searches that did not settle; it finds only part of
  these cases.
- **A blow at an edge.** When a round body strikes the edge of a box while it rests on the
  floor, card and processor share the blow differently. Its speed can then differ by
  about 25 mm/s for a while, and by 73 mm/s for a capsule exactly parallel to the edge; the
  way differs by less than 0.2 %.

On the processor, a wheel, roll or capsule parallel to the edge of a box to within a
millionth of a radian often gets one contact point instead of two. It is then held at one
end until the other touches.

The kernel inlines support functions for Sphere / Box / Capsule /
Cylinder / Cone / Ellipsoid. `ConvexHull` and `TriMesh` stay on
CPU — they would need additional storage for hull vertex tables
and per-mesh BVH traversal that's not worth the per-pair-kernel
complexity at current pair counts. Plane is also CPU-handled
because GJK doesn't terminate against half-spaces.

This kernel feeds the [GPU prefilter](./narrow_phase.md) — its
job is to rapidly cull non-overlapping pairs and pass only the
overlapping ones to the full GPU EPA pass.
