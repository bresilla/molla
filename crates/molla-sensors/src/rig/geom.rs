//! Smallest signed distance between shape sets for the distance, normal and fromto sensors.

use molla_core::{Result, ShapeId};
use molla_geometry::broad_phase::ShapePair;
use molla_geometry::epa::epa_with_hulls;
use molla_geometry::gjk::{GjkResult, gjk_with_hulls};
use molla_geometry::narrow_phase::pair_contact;
use molla_geometry::shape_world::shape_world_transform;
use molla_geometry::support::support_with_hulls;
use molla_math::{Real, Transform, Vec3};
use molla_sim::ShapeGeometry;

use super::GeomSet;
use super::eval::Context;

#[derive(Clone, Copy, Debug)]
pub(super) struct Closest {
    /// Signed distance, negative when the shapes overlap.
    pub distance: Real,
    /// Unit vector from `point_a` to `point_b` (flipped for overlaps so it still runs a to b surfaces).
    pub normal: Vec3,
    pub point_a: Vec3,
    pub point_b: Vec3,
}

fn shapes(ctx: &Context<'_, '_>, set: GeomSet) -> Vec<ShapeId> {
    match set {
        GeomSet::Shape(s) => vec![s],
        GeomSet::Body(b) => ctx.topo.shapes_of(b).to_vec(),
    }
}

/// Closest pair between the sets, or `None` when every pair is farther than `cutoff`.
pub(super) fn closest(
    ctx: &Context<'_, '_>,
    a: GeomSet,
    b: GeomSet,
    cutoff: Real,
) -> Result<Option<Closest>> {
    let mut best: Option<Closest> = None;
    for sa in shapes(ctx, a) {
        for sb in shapes(ctx, b) {
            if sa == sb {
                continue;
            }
            if let Some(c) = pair(ctx, sa, sb)?
                && c.distance <= cutoff
                && best.is_none_or(|b| c.distance < b.distance)
            {
                best = Some(c);
            }
        }
    }
    Ok(best)
}

fn convex(g: &ShapeGeometry) -> bool {
    matches!(
        g,
        ShapeGeometry::Sphere { .. }
            | ShapeGeometry::Box { .. }
            | ShapeGeometry::Capsule { .. }
            | ShapeGeometry::Cylinder { .. }
            | ShapeGeometry::RoundCylinder { .. }
            | ShapeGeometry::Cone { .. }
            | ShapeGeometry::Ellipsoid { .. }
            | ShapeGeometry::ConvexHull { .. }
    )
}

fn oriented(distance: Real, point_a: Vec3, point_b: Vec3, fallback: Vec3) -> Closest {
    let d = point_b - point_a;
    let normal = if d.length_squared() > 1e-24 {
        d.normalize()
    } else {
        fallback
    };
    Closest {
        distance,
        normal,
        point_a,
        point_b,
    }
}

fn pair(ctx: &Context<'_, '_>, sa: ShapeId, sb: ShapeId) -> Result<Option<Closest>> {
    let model = ctx.frame.model;
    let state = ctx.frame.state;
    let ga = model.shape_geometry[sa.index()];
    let gb = model.shape_geometry[sb.index()];
    let xa = shape_world_transform(model, state, sa.index());
    let xb = shape_world_transform(model, state, sb.index());
    let hulls = &model.hulls;
    if let ShapeGeometry::Plane { normal } = ga
        && convex(&gb)
    {
        return Ok(Some(plane_pair(normal, &xa, gb, &xb, hulls, false)));
    }
    if let ShapeGeometry::Plane { normal } = gb
        && convex(&ga)
    {
        return Ok(Some(plane_pair(normal, &xb, ga, &xa, hulls, true)));
    }
    if convex(&ga) && convex(&gb) {
        match gjk_with_hulls(ga, &xa, gb, &xb, hulls) {
            GjkResult::Disjoint(d) => {
                return Ok(Some(oriented(
                    d.distance,
                    d.point_a,
                    d.point_b,
                    xb.position - xa.position,
                )));
            }
            GjkResult::Overlap(simplex) => {
                if let Some(e) = epa_with_hulls(ga, &xa, gb, &xb, &simplex, hulls) {
                    return Ok(Some(oriented(-e.depth, e.point_a, e.point_b, -e.normal)));
                }
            }
        }
    }
    let mut manifolds = Vec::new();
    pair_contact(
        model,
        state,
        ShapePair {
            a: sa.index() as u32,
            b: sb.index() as u32,
        },
        model.default_friction,
        model.default_restitution,
        &mut manifolds,
    );
    Ok(manifolds
        .iter()
        .max_by(|x, y| x.depth.total_cmp(&y.depth))
        .map(|m| {
            let normal = if m.a_shape == sa.index() as u32 {
                m.normal
            } else {
                -m.normal
            };
            let half = normal * (0.5 * m.depth);
            oriented(-m.depth, m.point + half, m.point - half, -normal)
        }))
}

/// Plane against a convex shape; `swapped` puts the plane second.
fn plane_pair(
    local_normal: Vec3,
    plane: &Transform,
    other: ShapeGeometry,
    xf: &Transform,
    hulls: &[Vec<Vec3>],
    swapped: bool,
) -> Closest {
    let n = (plane.rotation * local_normal).normalize();
    let deepest = support_with_hulls(other, xf, -n, hulls);
    let distance = n.dot(deepest - plane.position);
    let on_plane = deepest - n * distance;
    let away = if distance >= 0.0 { n } else { -n };
    if swapped {
        oriented(distance, deepest, on_plane, -away)
    } else {
        oriented(distance, on_plane, deepest, away)
    }
}
