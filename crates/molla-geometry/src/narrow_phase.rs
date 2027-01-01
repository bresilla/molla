//! Narrow phase: contacts for candidate shape pairs.
//!
//! Convex shapes, convex shapes against planes, and the triangles of
//! meshes and height fields go through [`crate::manifold`]; mesh against
//! mesh or height field pairs vertices with the faces in front of them;
//! signed-distance shapes are searched over the other shape's surface. A
//! pair reports contacts out to its detection distance, the larger margin
//! plus the larger gap of its two shapes, with `depth = margin − separation`.
//! Speculative distance passed by the pipeline extends that detection
//! distance without changing `depth`'s reference. Two flat-faced shapes touch up
//! to `TOUCH` of the larger one's size beyond the margin: their contacts there
//! keep their separation and have zero depth.

use molla_math::{Real, Transform, Vec3};
use molla_sim::{Heightfield, Model, ShapeGeometry, State, TriMesh};

use crate::aabb::TOUCH;
use crate::broad_phase::ShapePair;
use crate::manifold::{
    ContactPoint, Convex, Polytope, convex_manifold, edge_is_active, mesh_active_edges,
    plane_manifold, point_triangle_contact, reduce_points, sdf_manifold, sdf_triangle_contact,
    triangle_manifold,
};
use crate::mesh_bvh::MeshBvh;
use crate::mesh_cache::ShapeCache;
use crate::shape_world::shape_world_transform;

pub use crate::manifold::MAX_MANIFOLD_POINTS;

/// One contact of a shape pair. The normal points from `a` to `b`.
#[derive(Copy, Clone, Debug)]
pub struct ContactManifold {
    pub a_shape: u32,
    pub b_shape: u32,
    /// World-space contact point, midway between the two surfaces.
    pub point: Vec3,
    /// Unit normal from `a` toward `b`.
    pub normal: Vec3,
    /// `margin − separation`: positive contacts are active, negative ones
    /// lie in the gap and carry no force.
    pub depth: Real,
    /// Signed distance between the surfaces, negative while overlapping.
    pub separation: Real,
    pub friction: Real,
    /// Rolling friction, opposing angular velocity across the normal.
    pub rolling_friction: Real,
    /// Torsional friction, opposing angular velocity about the normal.
    pub torsional_friction: Real,
    pub restitution: Real,
}

/// Contact margin and gap of a shape pair: the larger of each.
#[must_use]
pub fn pair_margin_gap(model: &Model, a: usize, b: usize) -> (Real, Real) {
    let get = |values: &[Real], i: usize| values.get(i).copied().unwrap_or(0.0);
    (
        get(&model.shape_margin, a).max(get(&model.shape_margin, b)),
        get(&model.shape_gap, a).max(get(&model.shape_gap, b)),
    )
}

/// Contacts of one candidate pair, appended to `out`.
pub fn pair_contact(
    model: &Model,
    state: &State,
    pair: ShapePair,
    _default_friction: Real,
    default_restitution: Real,
    out: &mut Vec<ContactManifold>,
) {
    pair_contact_cached(model, state, pair, default_restitution, 0.0, out, None);
}

/// [`pair_contact`] with cached mesh and hull data and `speculative`
/// extra detection distance.
pub(crate) fn pair_contact_cached(
    model: &Model,
    state: &State,
    pair: ShapePair,
    default_restitution: Real,
    speculative: Real,
    out: &mut Vec<ContactManifold>,
    cache: Option<&ShapeCache>,
) {
    let (ia, ib) = (pair.a as usize, pair.b as usize);
    let (margin, gap) = pair_margin_gap(model, ia, ib);
    let mut context = Context {
        model,
        cache,
        max_dist: margin + gap + speculative.max(0.0),
    };
    let side = |index: usize| Side {
        geom: model.shape_geometry[index],
        xf: shape_world_transform(model, state, index),
    };
    let (a, b) = (side(ia), side(ib));
    let touch = context.touch(&a, &b);
    context.max_dist += touch;
    let mut points = Vec::new();
    context.collide(&a, &b, &mut points);
    if points.is_empty() {
        return;
    }
    let friction = model
        .combined_shape_friction(ia, ib)
        .expect("shape friction material");
    let restitution = pair_material(
        model.shape_restitution.host().expect("shape_restitution"),
        ia,
        ib,
        default_restitution,
    );
    let rolling_friction = pair_material(
        model
            .shape_rolling_friction
            .host()
            .expect("shape_rolling_friction"),
        ia,
        ib,
        0.0,
    );
    let torsional_friction = pair_material(
        model
            .shape_torsional_friction
            .host()
            .expect("shape_torsional_friction"),
        ia,
        ib,
        0.0,
    );
    out.extend(points.into_iter().map(|c| ContactManifold {
        a_shape: pair.a,
        b_shape: pair.b,
        point: c.midpoint(),
        normal: c.normal,
        depth: touching_depth(margin - c.separation, touch),
        separation: c.separation,
        friction,
        rolling_friction,
        torsional_friction,
        restitution,
    }));
}

/// `depth`, or zero when it is negative by at most `touch`.
fn touching_depth(depth: Real, touch: Real) -> Real {
    if depth < 0.0 && depth >= -touch {
        0.0
    } else {
        depth
    }
}

/// Pair rule for per-shape materials: the larger of the two.
fn pair_material(arr: &[Real], a: usize, b: usize, default: Real) -> Real {
    let ma = arr.get(a).copied().unwrap_or(default);
    let mb = arr.get(b).copied().unwrap_or(default);
    debug_assert!(ma.is_finite() && mb.is_finite(), "pair_material: {ma} {mb}");
    ma.max(mb)
}

/// A shape posed in the world.
#[derive(Copy, Clone, Debug)]
struct Side {
    geom: ShapeGeometry,
    xf: Transform,
}

struct Context<'a> {
    model: &'a Model,
    cache: Option<&'a ShapeCache>,
    max_dist: Real,
}

/// Dispatch order: the side with the higher rank is handled as `b`.
fn rank(geom: ShapeGeometry) -> u8 {
    match geom {
        ShapeGeometry::TriMesh { .. } => 1,
        ShapeGeometry::Heightfield { .. } => 2,
        ShapeGeometry::Sdf { .. } => 3,
        ShapeGeometry::Plane { .. } => 4,
        _ => 0,
    }
}

impl Context<'_> {
    fn collide(&self, a: &Side, b: &Side, out: &mut Vec<ContactPoint>) {
        let start = out.len();
        if rank(a.geom) > rank(b.geom) {
            self.collide(b, a, out);
            for c in &mut out[start..] {
                *c = c.flipped();
            }
            return;
        }
        match b.geom {
            ShapeGeometry::Plane { normal } => {
                self.against_plane(a, b.xf.position, b.xf.rotation * normal, out);
            }
            ShapeGeometry::Sdf { sdf_id } => self.against_sdf(a, sdf_id, &b.xf, out),
            ShapeGeometry::Heightfield { field_id } => {
                self.against_heightfield(a, field_id, &b.xf, out);
            }
            ShapeGeometry::TriMesh { mesh_id } => self.against_mesh(a, mesh_id, &b.xf, out),
            _ => self.with_convex(a, |ca| {
                self.with_convex(b, |cb| convex_manifold(ca, cb, self.max_dist, out));
            }),
        }
        if out.len() > start + 1 {
            reduce_points(out, start, self.size(a).min(self.size(b)));
        }
    }

    /// Extent of a shape; planes, fields and distance fields have none.
    fn size(&self, side: &Side) -> Real {
        match side.geom {
            ShapeGeometry::Plane { .. }
            | ShapeGeometry::Heightfield { .. }
            | ShapeGeometry::Sdf { .. } => Real::INFINITY,
            ShapeGeometry::TriMesh { mesh_id } => self
                .with_mesh(mesh_id, |_, bvh, _| {
                    let (lo, hi) = bvh.root_aabb();
                    (hi - lo).max_element()
                })
                .unwrap_or(Real::INFINITY),
            _ => self.with_convex(side, |c| c.scale()),
        }
    }

    /// Separation beyond the margin up to which the sides touch: `TOUCH` of the
    /// larger extent of two flat-faced shapes, else zero. Planes, fields and
    /// meshes count as flat-faced without an extent.
    fn touch(&self, a: &Side, b: &Side) -> Real {
        let size = |side: &Side| match side.geom {
            ShapeGeometry::Box { .. }
            | ShapeGeometry::Triangle { .. }
            | ShapeGeometry::ConvexHull { .. } => Some(self.with_convex(side, |c| c.scale())),
            ShapeGeometry::Plane { .. }
            | ShapeGeometry::TriMesh { .. }
            | ShapeGeometry::Heightfield { .. } => Some(0.0),
            _ => None,
        };
        size(a).zip(size(b)).map_or(0.0, |(a, b)| TOUCH * a.max(b))
    }

    fn with_convex<R>(&self, side: &Side, f: impl FnOnce(&Convex) -> R) -> R {
        let owned;
        let polytope = match side.geom {
            ShapeGeometry::ConvexHull { hull_id } => {
                match self.cache.and_then(|cache| cache.hull(hull_id as usize)) {
                    Some(polytope) => Some(polytope),
                    None => {
                        owned = self
                            .model
                            .hulls
                            .get(hull_id as usize)
                            .map(|hull| Polytope::new(hull));
                        owned.as_ref()
                    }
                }
            }
            _ => None,
        };
        f(&Convex::new(
            side.geom,
            side.xf,
            &self.model.hulls,
            polytope,
        ))
    }

    fn with_mesh<R>(
        &self,
        mesh_id: u32,
        f: impl FnOnce(&TriMesh, &MeshBvh, &[u8]) -> R,
    ) -> Option<R> {
        let mesh = self.model.meshes.get(mesh_id as usize)?;
        if let Some((bvh, edges)) = self
            .cache
            .and_then(|cache| cache.prepared(mesh_id as usize))
        {
            return Some(f(mesh, bvh, edges));
        }
        let bvh = MeshBvh::build(&mesh.vertices, &mesh.indices, 4);
        let edges = mesh_active_edges(&mesh.vertices, &mesh.indices);
        Some(f(mesh, &bvh, &edges))
    }

    fn against_plane(&self, a: &Side, point: Vec3, normal: Vec3, out: &mut Vec<ContactPoint>) {
        match a.geom {
            ShapeGeometry::Plane { .. }
            | ShapeGeometry::Heightfield { .. }
            | ShapeGeometry::Sdf { .. } => {}
            ShapeGeometry::TriMesh { mesh_id } => {
                let Some(mesh) = self.model.meshes.get(mesh_id as usize) else {
                    return;
                };
                for &v in &mesh.vertices {
                    let w = a.xf.transform_point(v);
                    let separation = (w - point).dot(normal);
                    if separation <= self.max_dist {
                        out.push(ContactPoint {
                            point_a: w,
                            point_b: w - normal * separation,
                            normal: -normal,
                            separation,
                        });
                    }
                }
            }
            _ => self.with_convex(a, |c| plane_manifold(c, point, normal, self.max_dist, out)),
        }
    }

    fn against_sdf(&self, a: &Side, sdf_id: u32, sdf_xf: &Transform, out: &mut Vec<ContactPoint>) {
        let Some(&sdf) = self.model.sdfs.get(sdf_id as usize) else {
            return;
        };
        let distance = |q: Vec3| sdf.signed_distance(sdf_xf.inverse_transform_point(q));
        let gradient = |q: Vec3| sdf_xf.rotation * sdf.normal(sdf_xf.inverse_transform_point(q));
        match a.geom {
            ShapeGeometry::Heightfield { .. } | ShapeGeometry::Sdf { .. } => {}
            ShapeGeometry::TriMesh { mesh_id } => {
                let Some(mesh) = self.model.meshes.get(mesh_id as usize) else {
                    return;
                };
                for t in &mesh.indices {
                    let tri = t.map(|i| a.xf.transform_point(mesh.vertices[i as usize]));
                    out.extend(sdf_triangle_contact(
                        tri,
                        &distance,
                        &gradient,
                        self.max_dist,
                    ));
                }
            }
            _ => self.with_convex(a, |c| {
                sdf_manifold(c, &distance, &gradient, self.max_dist, out);
            }),
        }
    }

    fn against_heightfield(
        &self,
        a: &Side,
        field_id: u32,
        field_xf: &Transform,
        out: &mut Vec<ContactPoint>,
    ) {
        let Some(field) = self.model.heightfields.get(field_id as usize) else {
            return;
        };
        if field.nx < 2 || field.nz < 2 || !(field.cell_size > 0.0) || !(field.cell_size_z > 0.0) {
            return;
        }
        let world_tri = |tri: [Vec3; 3]| tri.map(|p| field_xf.transform_point(p));
        match a.geom {
            ShapeGeometry::Heightfield { .. } => {}
            ShapeGeometry::TriMesh { mesh_id } => {
                self.with_mesh(mesh_id, |mesh, bvh, _| {
                    let (lo, hi) = bvh.root_aabb();
                    let depth = 0.25 * (hi - lo).length();
                    let reach = self.max_dist + depth;
                    for &v in &mesh.vertices {
                        let w = a.xf.transform_point(v);
                        let local = field_xf.inverse_transform_point(w);
                        let Some((height, up)) = field.height_and_normal(local.x, local.z) else {
                            continue;
                        };
                        let separation = (local.y - height) * up.y;
                        if separation <= self.max_dist && separation >= -depth {
                            let normal = field_xf.rotation * up;
                            out.push(ContactPoint {
                                point_a: w,
                                point_b: w - normal * separation,
                                normal: -normal,
                                separation,
                            });
                        }
                    }
                    let mesh_bounds = frame_bounds(lo, hi, &a.xf, reach);
                    for (i, j) in cells(field, local_bounds(mesh_bounds.0, mesh_bounds.1, field_xf))
                    {
                        for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let w = field_xf.transform_point(field.vertex(i + di, j + dj));
                            let near = (w - Vec3::splat(reach), w + Vec3::splat(reach));
                            let best = mesh_candidates(bvh, near, &a.xf)
                                .into_iter()
                                .filter_map(|t| {
                                    let tri = mesh.indices[t as usize]
                                        .map(|k| a.xf.transform_point(mesh.vertices[k as usize]));
                                    point_triangle_contact(w, &tri, self.max_dist, depth)
                                })
                                .max_by(|x, y| x.separation.total_cmp(&y.separation));
                            out.extend(best.map(ContactPoint::flipped));
                        }
                    }
                });
            }
            _ => self.with_convex(a, |convex| {
                let (lo, hi) = convex.bounds(self.max_dist);
                for (i, j) in cells(field, local_bounds(lo, hi, field_xf)) {
                    let Some(tris) = field.cell_triangles(i, j) else {
                        continue;
                    };
                    for (upper, tri) in tris.into_iter().enumerate() {
                        let edges = heightfield_edges(field, i, j, upper);
                        triangle_manifold(convex, world_tri(tri), edges, self.max_dist, out);
                    }
                }
            }),
        }
    }

    fn against_mesh(
        &self,
        a: &Side,
        mesh_id: u32,
        mesh_xf: &Transform,
        out: &mut Vec<ContactPoint>,
    ) {
        match a.geom {
            ShapeGeometry::TriMesh { mesh_id: other } => {
                self.with_mesh(other, |mesh_a, bvh_a, _| {
                    self.with_mesh(mesh_id, |mesh_b, bvh_b, _| {
                        let a_side = (mesh_a, bvh_a, &a.xf);
                        let b_side = (mesh_b, bvh_b, mesh_xf);
                        let (la, ha) = bvh_a.root_aabb();
                        let (lb, hb) = bvh_b.root_aabb();
                        let depth = 0.25 * (ha - la).length().min((hb - lb).length());
                        self.vertices_against_mesh(a_side, b_side, depth, out, false);
                        self.vertices_against_mesh(b_side, a_side, depth, out, true);
                    });
                });
            }
            _ => self.with_convex(a, |convex| {
                self.with_mesh(mesh_id, |mesh, bvh, edges| {
                    for t in mesh_candidates(bvh, convex.bounds(self.max_dist), mesh_xf) {
                        let tri = mesh.indices[t as usize]
                            .map(|i| mesh_xf.transform_point(mesh.vertices[i as usize]));
                        triangle_manifold(convex, tri, edges[t as usize], self.max_dist, out);
                    }
                });
            }),
        }
    }

    /// Contacts of the vertices of mesh `points` against the fronts of
    /// mesh `surface`, each vertex over the face nearest in front of it and
    /// at most `depth` behind; `flip` turns them to the surface's view.
    fn vertices_against_mesh(
        &self,
        points: (&TriMesh, &MeshBvh, &Transform),
        surface: (&TriMesh, &MeshBvh, &Transform),
        depth: Real,
        out: &mut Vec<ContactPoint>,
        flip: bool,
    ) {
        let (mesh, _, xf) = points;
        let (target, bvh, target_xf) = surface;
        let reach = self.max_dist + depth;
        let (lo, hi) = bvh.root_aabb();
        let (lo, hi) = frame_bounds(lo, hi, target_xf, reach);
        for &v in &mesh.vertices {
            let w = xf.transform_point(v);
            if w.cmplt(lo).any() || w.cmpgt(hi).any() {
                continue;
            }
            let near = (w - Vec3::splat(reach), w + Vec3::splat(reach));
            let best = mesh_candidates(bvh, near, target_xf)
                .into_iter()
                .filter_map(|t| {
                    let tri = target.indices[t as usize]
                        .map(|k| target_xf.transform_point(target.vertices[k as usize]));
                    point_triangle_contact(w, &tri, self.max_dist, depth)
                })
                .max_by(|x, y| x.separation.total_cmp(&y.separation));
            out.extend(best.map(|c| if flip { c.flipped() } else { c }));
        }
    }
}

/// Triangles of `bvh` (posed by `xf`) whose boxes meet world box `bounds`.
fn mesh_candidates(bvh: &MeshBvh, bounds: (Vec3, Vec3), xf: &Transform) -> Vec<u32> {
    let (lo, hi) = local_bounds(bounds.0, bounds.1, xf);
    let mut candidates = Vec::new();
    bvh.triangles_overlapping_aabb(lo, hi, &mut candidates);
    candidates
}

fn box_corners(lo: Vec3, hi: Vec3) -> [Vec3; 8] {
    std::array::from_fn(|k| {
        Vec3::new(
            if k & 1 == 0 { lo.x } else { hi.x },
            if k & 2 == 0 { lo.y } else { hi.y },
            if k & 4 == 0 { lo.z } else { hi.z },
        )
    })
}

/// World box `lo..hi` seen in the frame `xf` places in the world.
fn local_bounds(lo: Vec3, hi: Vec3, xf: &Transform) -> (Vec3, Vec3) {
    if !lo.is_finite() || !hi.is_finite() {
        return (Vec3::splat(Real::NEG_INFINITY), Vec3::splat(Real::INFINITY));
    }
    box_corners(lo, hi).iter().fold(
        (Vec3::splat(Real::INFINITY), Vec3::splat(Real::NEG_INFINITY)),
        |(l, h), &c| {
            let p = xf.inverse_transform_point(c);
            (l.min(p), h.max(p))
        },
    )
}

/// Local box `lo..hi` of frame `xf` seen in the world, grown by `margin`.
fn frame_bounds(lo: Vec3, hi: Vec3, xf: &Transform, margin: Real) -> (Vec3, Vec3) {
    let (l, h) = box_corners(lo, hi).iter().fold(
        (Vec3::splat(Real::INFINITY), Vec3::splat(Real::NEG_INFINITY)),
        |(l, h), &c| {
            let p = xf.transform_point(c);
            (l.min(p), h.max(p))
        },
    );
    (l - Vec3::splat(margin), h + Vec3::splat(margin))
}

/// Cells of `field` under the local box `lo..hi`.
fn cells(field: &Heightfield, (lo, hi): (Vec3, Vec3)) -> impl Iterator<Item = (u32, u32)> {
    let span = |lo: Real, hi: Real, origin: Real, size: Real, count: u32| {
        let first = ((lo - origin) / size).floor().max(0.0);
        let last = ((hi - origin) / size).floor() + 1.0;
        let first = if first.is_finite() {
            first.min(count as Real) as u32
        } else {
            0
        };
        let last = if last.is_finite() {
            last.clamp(0.0, count as Real) as u32
        } else {
            count
        };
        first..last
    };
    let xs = span(lo.x, hi.x, field.origin.x, field.cell_size, field.nx - 1);
    let zs = span(lo.z, hi.z, field.origin.z, field.cell_size_z, field.nz - 1);
    zs.flat_map(move |j| xs.clone().map(move |i| (i, j)))
}

/// Active-edge bits of triangle `upper` of cell `(i, j)`, from the
/// neighbouring triangles across each edge.
fn heightfield_edges(field: &Heightfield, i: u32, j: u32, upper: usize) -> u8 {
    let vertex = |di: i64, dj: i64| {
        let (x, z) = (i as i64 + di, j as i64 + dj);
        (x >= 0 && z >= 0 && x < field.nx as i64 && z < field.nz as i64)
            .then(|| field.vertex(x as u32, z as u32))
    };
    let Some(tris) = field.cell_triangles(i, j) else {
        return 0b111;
    };
    let tri = tris[upper];
    let opposite = if upper == 0 {
        [vertex(-1, 1), vertex(1, 1), vertex(1, -1)]
    } else {
        [vertex(0, 2), vertex(2, 0), vertex(0, 0)]
    };
    let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize_or_zero();
    let corners = if upper == 0 {
        [(0, 0), (0, 1), (1, 0)]
    } else {
        [(0, 1), (1, 1), (1, 0)]
    };
    let mut bits = 0;
    for k in 0..3 {
        let (a, b) = (tri[k], tri[(k + 1) % 3]);
        let active = opposite[k]
            .is_none_or(|w| edge_is_active(normal, a, (a - b).cross(w - b).normalize_or_zero(), w));
        if active {
            bits |= 1 << k;
        }
        let (x, z) = (i + corners[k].0, j + corners[k].1);
        if x == 0 || z == 0 || x + 1 == field.nx || z + 1 == field.nz {
            bits |= 8 << k;
        }
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;
    use molla_math::Quat;

    fn collide(
        model: &Model,
        a: (ShapeGeometry, Transform),
        b: (ShapeGeometry, Transform),
        max_dist: Real,
    ) -> Vec<ContactPoint> {
        let context = Context {
            model,
            cache: None,
            max_dist,
        };
        let mut out = Vec::new();
        context.collide(
            &Side { geom: a.0, xf: a.1 },
            &Side { geom: b.0, xf: b.1 },
            &mut out,
        );
        out
    }

    fn pose(position: Vec3) -> Transform {
        Transform::from_translation(position)
    }

    fn cube(half: Real) -> ShapeGeometry {
        ShapeGeometry::Box {
            half_extents: Vec3::splat(half),
        }
    }

    fn sphere(radius: Real) -> ShapeGeometry {
        ShapeGeometry::Sphere { radius }
    }

    fn capsule(half_height: Real, radius: Real) -> ShapeGeometry {
        ShapeGeometry::Capsule {
            half_height,
            radius,
        }
    }

    const UP: ShapeGeometry = ShapeGeometry::Plane { normal: Vec3::Y };

    #[test]
    fn spheres_overlap_and_separate() {
        let model = Model::empty();
        let c = collide(
            &model,
            (sphere(1.0), Transform::IDENTITY),
            (sphere(1.0), pose(Vec3::X * 1.5)),
            0.0,
        );
        assert_eq!(c.len(), 1);
        assert!((c[0].separation + 0.5).abs() < 1e-12);
        assert!((c[0].normal - Vec3::X).length() < 1e-12);
        assert!(
            collide(
                &model,
                (sphere(1.0), Transform::IDENTITY),
                (sphere(1.0), pose(Vec3::X * 3.0)),
                0.0
            )
            .is_empty()
        );
        let near = collide(
            &model,
            (sphere(1.0), Transform::IDENTITY),
            (sphere(1.0), pose(Vec3::X * 2.2)),
            0.25,
        );
        assert!((near[0].separation - 0.2).abs() < 1e-12);
    }

    #[test]
    fn sphere_and_plane_in_either_order() {
        let model = Model::empty();
        assert!(
            collide(
                &model,
                (sphere(0.5), pose(Vec3::Y)),
                (UP, Transform::IDENTITY),
                0.0
            )
            .is_empty()
        );
        let c = collide(
            &model,
            (sphere(0.5), pose(Vec3::Y * 0.3)),
            (UP, Transform::IDENTITY),
            0.0,
        );
        assert!((c[0].separation + 0.2).abs() < 1e-12);
        assert!((c[0].normal + Vec3::Y).length() < 1e-12);
        let flipped = collide(
            &model,
            (UP, Transform::IDENTITY),
            (sphere(0.5), pose(Vec3::Y * 0.3)),
            0.0,
        );
        assert!((flipped[0].normal - Vec3::Y).length() < 1e-12);
        assert!((flipped[0].point_a.y).abs() < 1e-12 && (flipped[0].point_b.y + 0.2).abs() < 1e-12);
    }

    #[test]
    fn sphere_box_exact_touch_keeps_zero_separation_only() {
        let model = Model::empty();
        for scale in [1. / 1024., 1., 1024.] {
            let radius = 0.5 * scale;
            let center = Vec3::Y * (scale + radius);
            let touch = collide(
                &model,
                (sphere(radius), pose(center)),
                (cube(scale), Transform::IDENTITY),
                0.0,
            );
            assert_eq!(touch.len(), 1);
            assert_eq!(touch[0].separation, 0.0);
            assert!((touch[0].normal + Vec3::Y).length() < 1e-12);
            for offset in [-1e-9, 1e-9] {
                let c = collide(
                    &model,
                    (sphere(radius), pose(center + Vec3::Y * (offset * scale))),
                    (cube(scale), Transform::IDENTITY),
                    0.0,
                );
                assert_eq!(
                    c.len(),
                    usize::from(offset < 0.),
                    "scale={scale} offset={offset}"
                );
            }
        }
    }

    #[test]
    fn sphere_box_contact_is_the_surface_witness_midpoint_in_world_space() {
        let model = Model::empty();
        let xf = Transform::new(Vec3::new(2., -3., 4.), Quat::from_rotation_z(0.7));
        for (center, closest) in [
            (Vec3::new(0.2, 1.4, -0.3), Vec3::new(0.2, 1., -0.3)),
            (Vec3::new(1.2, 1.2, 0.1), Vec3::new(1., 1., 0.1)),
            (Vec3::new(0.2, 0.9, -0.3), Vec3::new(0.2, 1., -0.3)),
        ] {
            let center = xf.transform_point(center);
            let c = collide(&model, (sphere(0.5), pose(center)), (cube(1.0), xf), 0.0);
            let sphere_witness = center + c[0].normal * 0.5;
            assert!((c[0].point_a - sphere_witness).length() < 1e-12);
            assert!((c[0].point_b - xf.transform_point(closest)).length() < 1e-12);
        }
    }

    #[test]
    fn box_on_plane_makes_four_corners() {
        let model = Model::empty();
        let c = collide(
            &model,
            (cube(1.0), pose(Vec3::Y * 0.9)),
            (UP, Transform::IDENTITY),
            0.0,
        );
        assert_eq!(c.len(), 4);
        for p in &c {
            assert!((p.separation + 0.1).abs() < 1e-12);
            assert!((p.normal + Vec3::Y).length() < 1e-12);
        }
    }

    #[test]
    fn triangle_rests_on_a_plane() {
        let model = Model::empty();
        let tri = ShapeGeometry::Triangle {
            v0: Vec3::new(0.0, 0.0, 0.0),
            v1: Vec3::new(1.0, 0.0, 0.0),
            v2: Vec3::new(0.0, 0.0, 1.0),
        };
        let c = collide(
            &model,
            (tri, pose(Vec3::Y * -0.01)),
            (UP, Transform::IDENTITY),
            0.0,
        );
        assert_eq!(c.len(), 3);
        assert!(c.iter().all(|p| (p.separation + 0.01).abs() < 1e-12));
    }

    #[test]
    fn hull_contact_survives_small_pose_changes_on_wide_thin_ground() {
        let mut model = Model::empty();
        let mut points = Vec::new();
        for x in [-0.28, 0.28] {
            for y in [-3.68, -1.70] {
                for z in [0.59, 0.90] {
                    points.push(Vec3::new(x, y, z));
                }
            }
        }
        model.hulls.push(points);
        let hull = ShapeGeometry::ConvexHull { hull_id: 0 };
        let ground = ShapeGeometry::Box {
            half_extents: Vec3::new(10_000.0, 0.02, 10_000.0),
        };
        let floor = pose(Vec3::new(0.0, -0.02, 0.0));
        for i in 0..100 {
            let xf = Transform {
                position: Vec3::new(0.0, -0.23 + i as Real * 0.0001, -0.11),
                rotation: Quat::from_rotation_x(-std::f64::consts::FRAC_PI_2 + 0.13)
                    * Quat::from_rotation_y(1e-5)
                    * Quat::from_rotation_z(i as Real * 1e-6),
            };
            let depth = -model.hulls[0]
                .iter()
                .map(|p| xf.transform_point(*p).y)
                .fold(Real::INFINITY, Real::min);
            assert!(depth > 0.1);
            for (a, b, up) in [
                ((hull, xf), (ground, floor), -Vec3::Y),
                ((ground, floor), (hull, xf), Vec3::Y),
            ] {
                let c = collide(&model, a, b, 0.0);
                let deepest = c
                    .iter()
                    .map(|p| -p.separation)
                    .fold(Real::NEG_INFINITY, Real::max);
                assert!((deepest - depth).abs() < 1e-6, "sample {i}: {c:?}");
                assert!(c.iter().all(|p| p.normal.dot(up) > 1.0 - 1e-8));
            }
            let lifted = Transform {
                position: xf.position + Vec3::Y,
                ..xf
            };
            assert!(collide(&model, (hull, lifted), (ground, floor), 0.0).is_empty());
        }
    }

    fn sat_overlap(a: &Transform, ha: Vec3, b: &Transform, hb: Vec3) -> bool {
        let axes_a = [
            a.rotation * Vec3::X,
            a.rotation * Vec3::Y,
            a.rotation * Vec3::Z,
        ];
        let axes_b = [
            b.rotation * Vec3::X,
            b.rotation * Vec3::Y,
            b.rotation * Vec3::Z,
        ];
        let mut axes = axes_a.to_vec();
        axes.extend(axes_b);
        for u in axes_a {
            for v in axes_b {
                let c = u.cross(v);
                if c.length() > 1e-9 {
                    axes.push(c.normalize());
                }
            }
        }
        let t = b.position - a.position;
        axes.iter().all(|&n| {
            let ra: Real = (0..3).map(|k| (axes_a[k].dot(n) * ha[k]).abs()).sum();
            let rb: Real = (0..3).map(|k| (axes_b[k].dot(n) * hb[k]).abs()).sum();
            t.dot(n).abs() <= ra + rb
        })
    }

    #[test]
    fn hull_contacts_agree_with_box_separating_axes() {
        let half = Vec3::new(0.28, 0.99, 0.155);
        let mut model = Model::empty();
        model.hulls.push(
            (0..8)
                .map(|i| {
                    Vec3::new(
                        if i & 1 == 0 { -half.x } else { half.x },
                        if i & 2 == 0 { -half.y } else { half.y },
                        if i & 4 == 0 { -half.z } else { half.z },
                    )
                })
                .collect(),
        );
        let hull = ShapeGeometry::ConvexHull { hull_id: 0 };
        let mut seed = 0x52d07751a31u64;
        let mut sample = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 11) as Real / ((1u64 << 53) as Real) * 2.0 - 1.0
        };
        let (mut overlaps, mut separated) = (0, 0);
        for i in 0..1000 {
            let shift = if i % 2 == 0 {
                Vec3::ZERO
            } else {
                Vec3::new(30_000.0, -4000.0, 2000.0)
            };
            let a = Transform {
                position: shift + Vec3::new(sample(), sample() * 1.5, sample()),
                rotation: Quat::from_rotation_x(sample() * 3.0)
                    * Quat::from_rotation_y(sample() * 3.0)
                    * Quat::from_rotation_z(sample() * 3.0),
            };
            let b = Transform {
                position: shift,
                rotation: Quat::from_rotation_x(sample()) * Quat::from_rotation_z(sample()),
            };
            let other_half = match i % 3 {
                0 => Vec3::new(10_000.0, 0.02, 10_000.0),
                1 => Vec3::new(1.0, 0.4, 0.8),
                _ => Vec3::new(0.1, 0.2, 0.12),
            };
            let other = ShapeGeometry::Box {
                half_extents: other_half,
            };
            let expected = sat_overlap(&a, half, &b, other_half);
            if expected {
                overlaps += 1;
            } else {
                separated += 1;
            }
            for (x, y) in [((hull, a), (other, b)), ((other, b), (hull, a))] {
                let c = collide(&model, x, y, 0.0);
                assert_eq!(
                    !c.is_empty(),
                    expected,
                    "case={i} a={a:?} b={b:?} contacts={c:?}"
                );
            }
        }
        assert!(overlaps > 100 && separated > 100);
    }

    #[test]
    fn box_face_contacts_are_midpoints_of_surface_witnesses() {
        let model = Model::empty();
        for rotation in [
            Quat::IDENTITY,
            Quat::from_rotation_z(0.43) * Quat::from_rotation_x(-0.27),
        ] {
            for shift in [Vec3::ZERO, Vec3::new(300.0, -40.0, 20.0)] {
                for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                    for sign in [-1.0, 1.0] {
                        let normal = rotation * axis * sign;
                        let a = Transform {
                            position: shift,
                            rotation,
                        };
                        let b = Transform {
                            position: shift + normal * 1.9,
                            rotation,
                        };
                        for (first, second, direction) in [(a, b, normal), (b, a, -normal)] {
                            let c = collide(&model, (cube(1.0), first), (cube(1.0), second), 0.0);
                            assert_eq!(c.len(), 4);
                            for p in c {
                                assert!((p.separation + 0.1).abs() < 1e-9);
                                assert!((p.normal - direction).length() < 1e-9);
                                assert!(((p.midpoint() - shift).dot(normal) - 0.95).abs() < 1e-9);
                                assert!(
                                    ((p.point_a - first.position).dot(direction) - 1.0).abs()
                                        < 1e-9
                                );
                                assert!(
                                    ((p.point_b - second.position).dot(-direction) - 1.0).abs()
                                        < 1e-9
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tilted_box_ground_contacts_reconstruct_the_reference_plane() {
        let model = Model::empty();
        let xf = Transform {
            position: Vec3::new(0.0, 0.9, 0.0),
            rotation: Quat::from_rotation_z(0.1),
        };
        let floor = (
            ShapeGeometry::Box {
                half_extents: Vec3::new(4.0, 0.02, 4.0),
            },
            pose(Vec3::Y * -0.02),
        );
        for reversed in [false, true] {
            let c = if reversed {
                collide(&model, floor, (cube(1.0), xf), 0.0)
            } else {
                collide(&model, (cube(1.0), xf), floor, 0.0)
            };
            assert_eq!(c.len(), 2);
            for p in c {
                let (on_floor, on_box) = if reversed {
                    (p.point_a, p.point_b)
                } else {
                    (p.point_b, p.point_a)
                };
                assert!(on_floor.y.abs() < 1e-12);
                let local = xf.inverse_transform_point(on_box);
                assert!((local.abs() - Vec3::ONE).length() < 1e-12);
            }
        }
    }

    #[test]
    fn capsules_against_spheres_planes_and_capsules() {
        let model = Model::empty();
        let side = collide(
            &model,
            (sphere(0.3), pose(Vec3::X * 0.5)),
            (capsule(1.0, 0.3), Transform::IDENTITY),
            0.0,
        );
        assert!(
            (side[0].separation + 0.1).abs() < 1e-12 && (side[0].normal + Vec3::X).length() < 1e-12
        );
        let end = collide(
            &model,
            (sphere(0.3), pose(Vec3::Y * 1.4)),
            (capsule(1.0, 0.3), Transform::IDENTITY),
            0.0,
        );
        assert!(
            (end[0].separation + 0.2).abs() < 1e-12 && (end[0].normal + Vec3::Y).length() < 1e-12
        );
        let lying = Transform::new(
            Vec3::Y * 0.2,
            Quat::from_rotation_z(std::f64::consts::FRAC_PI_2),
        );
        let mut c = collide(
            &model,
            (capsule(1.0, 0.3), lying),
            (UP, Transform::IDENTITY),
            0.0,
        );
        assert_eq!(c.len(), 2);
        c.sort_by(|p, q| p.point_a.x.total_cmp(&q.point_a.x));
        for (p, x) in c.iter().zip([-1.0, 1.0]) {
            assert!((p.separation + 0.1).abs() < 1e-12);
            assert!((p.midpoint() - Vec3::new(x, -0.05, 0.0)).length() < 1e-12);
        }
        let crossing = Transform::new(
            Vec3::Z * 0.5,
            Quat::from_rotation_z(std::f64::consts::FRAC_PI_2),
        );
        let x = collide(
            &model,
            (capsule(1.0, 0.3), Transform::IDENTITY),
            (capsule(1.0, 0.3), crossing),
            0.0,
        );
        assert_eq!(x.len(), 1);
        assert!((x[0].separation + 0.1).abs() < 1e-12 && (x[0].normal - Vec3::Z).length() < 1e-12);
        assert!((x[0].midpoint() - Vec3::Z * 0.25).length() < 1e-12);
    }

    #[test]
    fn parallel_capsules_keep_their_overlap_span_under_exchange_and_scale() {
        let model = Model::empty();
        for scale in [1e-3, 1.0, 1e3] {
            for reverse in [false, true] {
                for shift in [0.0, 0.5] {
                    let a = Transform::IDENTITY;
                    let b = Transform::new(
                        Vec3::new(0.15, shift, 0.0) * scale,
                        if reverse {
                            Quat::from_rotation_x(std::f64::consts::PI)
                        } else {
                            Quat::IDENTITY
                        },
                    );
                    for (first, second, sign) in [(a, b, 1.0), (b, a, -1.0)] {
                        let shape = capsule(scale, 0.1 * scale);
                        let mut c = collide(&model, (shape, first), (shape, second), 0.0);
                        assert_eq!(c.len(), 2, "scale={scale} shift={shift} reverse={reverse}");
                        c.sort_by(|p, q| p.midpoint().y.total_cmp(&q.midpoint().y));
                        for (p, y) in c.iter().zip([shift - 1.0, 1.0]) {
                            assert!((p.normal - Vec3::X * sign).length() < 1e-10);
                            assert!((p.separation / scale + 0.05).abs() < 1e-10);
                            assert!(
                                (p.midpoint() / scale - Vec3::new(0.075, y, 0.0)).length() < 1e-10
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn near_parallel_capsules_keep_their_span() {
        let model = Model::empty();
        for angle in [-0.01, -1e-4, 0.0, 1e-4, 0.01] {
            let b = Transform::new(Vec3::X * 0.15, Quat::from_rotation_z(angle));
            let c = collide(
                &model,
                (capsule(1.0, 0.1), Transform::IDENTITY),
                (capsule(1.0, 0.1), b),
                0.0,
            );
            assert!(
                (2..=MAX_MANIFOLD_POINTS).contains(&c.len()),
                "angle={angle}: {c:?}"
            );
            let ys: Vec<Real> = c.iter().map(|p| p.midpoint().y).collect();
            let span = ys.iter().copied().fold(Real::NEG_INFINITY, Real::max)
                - ys.iter().copied().fold(Real::INFINITY, Real::min);
            assert!(span > 1.9, "angle={angle}: {c:?}");
            assert!(c.iter().all(|p| (-0.07..0.0).contains(&p.separation)));
        }
    }

    #[test]
    fn curved_shapes_grazing_a_tilted_plane() {
        let model = Model::empty();
        for normal in [Vec3::ONE.normalize(), Vec3::new(1.0, 0.0, 1.0).normalize()] {
            for (geom, border) in [
                (
                    ShapeGeometry::Cylinder {
                        half_height: 0.7,
                        radius: 0.3,
                    },
                    0.0,
                ),
                (
                    ShapeGeometry::Cone {
                        half_height: 0.7,
                        radius: 0.3,
                    },
                    0.0,
                ),
                (
                    ShapeGeometry::RoundCylinder {
                        half_height: 0.7,
                        radius: 0.3,
                        border_radius: 0.2,
                    },
                    0.2,
                ),
            ] {
                let reach = 0.7 * normal.y
                    + 0.3 * (normal.x * normal.x + normal.z * normal.z).sqrt()
                    + border;
                let plane = ShapeGeometry::Plane { normal };
                let c = collide(
                    &model,
                    (geom, pose(normal * (reach - 0.01))),
                    (plane, Transform::IDENTITY),
                    0.0,
                );
                let cylinder = !matches!(geom, ShapeGeometry::Cone { .. });
                assert_eq!(
                    c.len(),
                    if cylinder && normal.y == 0.0 { 2 } else { 1 },
                    "{geom:?}"
                );
                for p in &c {
                    assert!((p.separation + 0.01).abs() < 1e-12);
                    assert!((p.normal + normal).length() < 1e-12);
                    assert!((p.midpoint().dot(normal) + 0.005).abs() < 1e-12);
                }
            }
        }
    }

    const FLOOR: [Vec3; 3] = [
        Vec3::new(-4., 0., -4.),
        Vec3::new(0., 0., 4.),
        Vec3::new(4., 0., -4.),
    ];

    /// Curved shapes sunk `sink` into the floor at `x, z`: a tyre lying across
    /// X, a ball, a capsule lying along Z and an upright cylinder.
    fn resting(sink: Real, x: Real, z: Real) -> [(ShapeGeometry, Transform); 4] {
        let at =
            |lift: Real, rotation: Quat| Transform::new(Vec3::new(x, lift - sink, z), rotation);
        [
            (
                ShapeGeometry::RoundCylinder {
                    half_height: 0.1,
                    radius: 0.22,
                    border_radius: 0.03,
                },
                at(0.25, Quat::from_rotation_z(std::f64::consts::FRAC_PI_2)),
            ),
            (sphere(0.3), at(0.3, Quat::IDENTITY)),
            (
                capsule(0.4, 0.1),
                at(0.1, Quat::from_rotation_x(std::f64::consts::FRAC_PI_2)),
            ),
            (
                ShapeGeometry::Cylinder {
                    half_height: 0.2,
                    radius: 0.15,
                },
                at(0.2, Quat::IDENTITY),
            ),
        ]
    }

    fn floor_model() -> Model {
        let mut model = Model::empty();
        model.meshes.push(TriMesh {
            vertices: vec![FLOOR[0], FLOOR[1], FLOOR[2], Vec3::new(0., 0., -12.)],
            indices: vec![[0, 1, 2], [0, 2, 3]],
        });
        model
    }

    #[test]
    fn curved_shapes_rest_on_a_floor_mesh_through_its_face() {
        let model = floor_model();
        let mesh = ShapeGeometry::TriMesh { mesh_id: 0 };
        for (geom, xf) in resting(0.004, 0.3, -1.0) {
            for (a, b, up) in [
                ((geom, xf), (mesh, Transform::IDENTITY), -Vec3::Y),
                ((mesh, Transform::IDENTITY), (geom, xf), Vec3::Y),
            ] {
                let c = collide(&model, a, b, 0.0);
                assert!(!c.is_empty() && c.len() <= MAX_MANIFOLD_POINTS, "{geom:?}");
                for p in &c {
                    assert!((p.normal - up).length() < 1e-9, "{geom:?}: {p:?}");
                    assert!((p.separation + 0.004).abs() < 1e-9, "{geom:?}: {p:?}");
                    assert!((p.midpoint().y + 0.002).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn shapes_clear_of_the_floor_mesh_have_no_contact() {
        let model = floor_model();
        let mesh = ShapeGeometry::TriMesh { mesh_id: 0 };
        for (geom, xf) in resting(-0.01, 0.3, -1.0)
            .into_iter()
            .chain(resting(-0.01, 9.0, 0.0))
        {
            assert!(
                collide(&model, (geom, xf), (mesh, Transform::IDENTITY), 0.0).is_empty(),
                "{geom:?}"
            );
        }
    }

    #[test]
    fn a_box_across_the_mesh_seam_keeps_its_four_corners() {
        let model = floor_model();
        let mesh = (ShapeGeometry::TriMesh { mesh_id: 0 }, Transform::IDENTITY);
        let xf = Transform::new(Vec3::new(0.0, 0.29, -4.0), Quat::from_rotation_y(0.4));
        let c = collide(&model, (cube(0.3), xf), mesh, 0.0);
        assert_eq!(c.len(), 4, "{c:?}");
        for p in &c {
            assert!((p.separation + 0.01).abs() < 1e-12);
            let local = xf.inverse_transform_point(p.point_a);
            assert!(
                (local.abs() - Vec3::splat(0.3)).length() < 1e-12,
                "{local:?}"
            );
        }
    }

    #[test]
    fn heightfield_edges_are_inactive_on_flat_ground_and_active_on_a_ridge() {
        let flat = Heightfield {
            nx: 4,
            nz: 4,
            cell_size: 1.0,
            cell_size_z: 1.0,
            origin: Vec3::ZERO,
            heights: vec![0.0; 16],
        };
        for upper in 0..2 {
            let bits = heightfield_edges(&flat, 1, 1, upper);
            assert_eq!(bits, 0, "upper={upper}");
        }
        let mut ridge = flat.clone();
        for j in 0..4 {
            ridge.heights[j * 4 + 2] = 1.0;
        }
        assert_ne!(heightfield_edges(&ridge, 1, 1, 1) & 0b010, 0);
        assert_eq!(heightfield_edges(&flat, 0, 0, 0) & 0b001, 0b001);
    }

    #[test]
    fn a_ball_on_a_heightfield_takes_the_face_normal_at_inner_edges() {
        let mut model = Model::empty();
        model.heightfields.push(Heightfield {
            nx: 5,
            nz: 5,
            cell_size: 1.0,
            cell_size_z: 1.0,
            origin: Vec3::ZERO,
            heights: vec![0.0; 25],
        });
        let field = (
            ShapeGeometry::Heightfield { field_id: 0 },
            Transform::IDENTITY,
        );
        for at in [
            Vec3::new(2.0, 0.25, 2.0),
            Vec3::new(1.5, 0.25, 1.5),
            Vec3::new(2.3, 0.25, 1.0),
        ] {
            let c = collide(&model, (sphere(0.3), pose(at)), field, 0.0);
            assert!(!c.is_empty());
            for p in c {
                assert!((p.normal + Vec3::Y).length() < 1e-12, "{at:?}: {p:?}");
                assert!((p.separation + 0.05).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn mesh_against_mesh_and_heightfield_meets_face_to_face() {
        let mut model = floor_model();
        model.meshes.push(TriMesh {
            vertices: vec![
                Vec3::new(-0.5, 0.0, -0.5),
                Vec3::new(0.5, 0.0, -0.5),
                Vec3::new(-0.5, 0.0, 0.5),
                Vec3::new(0.5, 0.0, 0.5),
            ],
            indices: vec![[0, 1, 2], [2, 1, 3]],
        });
        model.heightfields.push(Heightfield {
            nx: 5,
            nz: 5,
            cell_size: 1.0,
            cell_size_z: 1.0,
            origin: Vec3::new(-2.0, 0.0, -2.0),
            heights: vec![0.0; 25],
        });
        let plate = (
            ShapeGeometry::TriMesh { mesh_id: 1 },
            pose(Vec3::new(0.2, -0.01, -1.0)),
        );
        for floor in [
            (ShapeGeometry::TriMesh { mesh_id: 0 }, Transform::IDENTITY),
            (
                ShapeGeometry::Heightfield { field_id: 0 },
                Transform::IDENTITY,
            ),
        ] {
            let c = collide(&model, plate, floor, 0.0);
            assert_eq!(c.len(), 4, "{floor:?}: {c:?}");
            assert!(
                c.iter().all(|p| (p.separation + 0.01).abs() < 1e-12
                    && (p.normal + Vec3::Y).length() < 1e-12)
            );
        }
    }

    #[test]
    fn sdf_contacts_come_from_surface_samples() {
        let mut model = Model::empty();
        model.sdfs.push(molla_sim::SdfShape::Sphere { r: 1.0 });
        let sdf = (ShapeGeometry::Sdf { sdf_id: 0 }, Transform::IDENTITY);
        let ball = collide(&model, (sphere(0.2), pose(Vec3::Y * 1.1)), sdf, 0.0);
        assert_eq!(ball.len(), 1);
        assert!(
            (ball[0].separation + 0.1).abs() < 1e-9 && (ball[0].normal + Vec3::Y).length() < 1e-6
        );
        let block = collide(&model, (cube(0.2), pose(Vec3::Y * 1.15)), sdf, 0.0);
        assert!(!block.is_empty());
        let deepest = block
            .iter()
            .map(|p| p.separation)
            .fold(Real::INFINITY, Real::min);
        assert!((deepest + 0.05).abs() < 1e-9, "{block:?}");
        assert!(collide(&model, (cube(0.2), pose(Vec3::Y * 1.3)), sdf, 0.0).is_empty());
    }
}
