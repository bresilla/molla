# Contact reduction and contact ids

A box resting on a box touches over a whole face, a capsule lying on
a mesh touches several triangles, and a shape on a heightfield can
overlap many cells. The narrow phase turns each shape pair into at
most four contacts (`MAX_MANIFOLD_POINTS`) and the collision
pipeline gives every contact an id that persists while the contact
stays put.

## Per-pair reduction

Every pair's candidate points (clipped face corners, triangle
contacts, signed-distance samples) go through
`manifold::reduce_points`:

1. Of repeated points the deepest stays: those within 1e-4 of the smaller shape's size of an
   earlier one, with a normal within 4.5e-5 rad of its. Neighbouring triangles report the
   same place of an edge mostly within 1e-5 of the size, and every point that stays has
   a spring of its own. Points at one place with different normals, as from both walls of
   a groove, all stay.
2. Past four points, `contact_reduction::spread_indices` keeps the
   ones that span the widest area across the deepest contact's
   normal:
   * the point farthest from the centroid among those within a small
     tolerance of the greatest depth,
   * the point farthest from it,
   * the point making the largest triangle with those two,
   * the point adding the most area outside that triangle.

Ties go to the deeper, then the earlier point, so the result does
not depend on hash order.

## Stiffness per point

`ContactMaterial::stiffness` and `damping` belong to one contact point,
not to a pair or an area. A box resting flat on four points is four times
as stiff as on one. A pair of shapes has at most four points, but a body
made of several shapes gets up to four for each touching pair, so a shape
cut into more pieces makes a harder contact. Choose the stiffness for the
number of points that share the load.

## Contact ids

`CollisionPipeline::collide` writes `Contacts::id` next to each
contact. For every shape pair it keeps the previous step's contacts
in shape A's frame; a new contact takes the id of the nearest unused
previous contact whose normal is within about 25 degrees and whose
point lies within 0.5 mm, and a fresh id otherwise. A box resting on
a box keeps the same four ids step after step; a contact that slides
away gets a new one.

The stateless `collide` function numbers contacts from zero.

## Slice reducer

`contact_reduction` also offers a reducer over a flat list, for
callers that collect contacts themselves:

```rust
pub struct Contact {
    pub a_shape: u32,
    pub b_shape: u32,
    pub id:      u64, // preserved on output
    pub point:   Vec3,
    pub normal:  Vec3,
    pub depth:   Real,
}

pub fn reduce_contacts(contacts: &[Contact], max_per_pair: usize) -> Vec<Contact>;
pub fn reduce_with_history(
    prev: &[Contact], current: &[Contact],
    max_per_pair: usize, match_radius: Real,
) -> Vec<Contact>;
```

`reduce_contacts` groups by `(a_shape, b_shape)` and reduces each
group with `spread_indices`. `reduce_with_history` then gives each
reduced contact the id of the closest unclaimed previous contact of
the same pair within `match_radius`.

## Graph-coloring partitioning

`crates/molla-math/src/coloring.rs` provides the
constraint-graph coloring utility used by the XPBD
distance-constraint pass:

```rust
pub fn greedy_color(adjacency: &[Vec<u32>]) -> Vec<u32>;
pub fn mcs_color(adjacency: &[Vec<u32>]) -> Vec<u32>; // chordal-optimal
pub fn color_constraints(constraint_verts: &[Vec<u32>]) -> Vec<u32>;
pub fn group_by_color(colors: &[u32]) -> Vec<Vec<usize>>;
```

`color_constraints` builds the line graph (constraints sharing a
vertex are adjacent) and returns a per-constraint color via maximum
cardinality search. `group_by_color` slices the result into batches
whose constraints act on disjoint vertex sets.
