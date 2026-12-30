//! Gilbert-Johnson-Keerthi distance between convex sets given by their
//! support maps. Disjoint sets return their closest points; overlapping
//! sets return the simplex that seeds EPA.
//!
//! The sub-simplex search projects the origin onto the current simplex
//! through its Voronoi regions (Ericson, *Real-Time Collision Detection*,
//! 5.1.5 and 5.1.6), which keeps the closest points exact for polytopes
//! and lets curved sets converge to a relative tolerance of 1e-14.

use molla_math::{Real, Transform, Vec3};
use molla_sim::ShapeGeometry;

use crate::support::{Placed, SupportMap};

/// Result of a successful GJK distance query on disjoint shapes.
#[derive(Copy, Clone, Debug)]
pub struct GjkDistance {
    /// World-space closest point on shape A.
    pub point_a: Vec3,
    /// World-space closest point on shape B.
    pub point_b: Vec3,
    /// Distance between `point_a` and `point_b` (positive).
    pub distance: Real,
}

/// What GJK found. `Overlap` carries the final simplex so EPA can
/// pick up where GJK left off.
#[derive(Clone, Debug)]
pub enum GjkResult {
    /// Shapes are disjoint; closest points and distance are valid.
    Disjoint(GjkDistance),
    /// Shapes overlap or touch; the simplex encloses the origin or
    /// passes within rounding of it.
    Overlap(GjkSimplex),
}

/// A GJK simplex of up to 4 points, with the per-point support data
/// needed to recover closest-points on the originals.
#[derive(Clone, Debug, Default)]
pub struct GjkSimplex {
    /// Up to 4 vertices in Minkowski-difference space.
    pub points: Vec<SupportPoint>,
}

/// One simplex vertex: the Minkowski-difference point plus the
/// individual support points on each shape that produced it.
#[derive(Copy, Clone, Debug)]
pub struct SupportPoint {
    /// `support_A(d) − support_B(−d)` in world frame.
    pub w: Vec3,
    /// `support_A(d)` in world frame.
    pub a: Vec3,
    /// `support_B(−d)` in world frame.
    pub b: Vec3,
}

/// Run GJK on two convex shapes positioned by `xf_a` and `xf_b`.
pub fn gjk(
    geom_a: ShapeGeometry,
    xf_a: &Transform,
    geom_b: ShapeGeometry,
    xf_b: &Transform,
) -> GjkResult {
    gjk_with_hulls(geom_a, xf_a, geom_b, xf_b, &[])
}

/// `gjk` resolving `ShapeGeometry::ConvexHull` through `hulls`.
pub fn gjk_with_hulls(
    geom_a: ShapeGeometry,
    xf_a: &Transform,
    geom_b: ShapeGeometry,
    xf_b: &Transform,
    hulls: &[Vec<Vec3>],
) -> GjkResult {
    gjk_maps(
        &Placed {
            geom: geom_a,
            xf: *xf_a,
            hulls,
        },
        &Placed {
            geom: geom_b,
            xf: *xf_b,
            hulls,
        },
    )
}

/// Support point of the Minkowski difference `A − B` along `dir`.
pub fn support_point<A: SupportMap + ?Sized, B: SupportMap + ?Sized>(
    a: &A,
    b: &B,
    dir: Vec3,
) -> SupportPoint {
    let pa = a.support(dir);
    let pb = b.support(-dir);
    SupportPoint {
        w: pa - pb,
        a: pa,
        b: pb,
    }
}

const MAX_ITERS: usize = 128;
const RELATIVE_TOLERANCE: Real = 1e-14;
/// Height of a triangle over its longest side below which it is thin.
const THIN: Real = 1e-3;

/// GJK on two support maps.
pub fn gjk_maps<A: SupportMap + ?Sized, B: SupportMap + ?Sized>(a: &A, b: &B) -> GjkResult {
    let mut dir = b.centre() - a.centre();
    if !(dir.length_squared() > 0.0) || !dir.is_finite() {
        dir = Vec3::X;
    }
    let first = support_point(a, b, dir);
    let scale =
        (first.a - a.centre()).length() + (first.b - b.centre()).length() + first.w.length();
    let touching = (1e-12 * scale).powi(2);
    let mut simplex = vec![first];
    let mut weights = [1.0, 0.0, 0.0, 0.0];
    let mut v = first.w;
    for _ in 0..MAX_ITERS {
        let vv = v.length_squared();
        if vv <= touching {
            return GjkResult::Overlap(GjkSimplex { points: simplex });
        }
        let next = support_point(a, b, -v);
        if vv - v.dot(next.w) <= RELATIVE_TOLERANCE * vv || simplex.iter().any(|p| p.w == next.w) {
            break;
        }
        simplex.push(next);
        match reduce_simplex(&mut simplex, &mut weights) {
            None => return GjkResult::Overlap(GjkSimplex { points: simplex }),
            Some(closest) => {
                let progress = closest.length_squared() < vv;
                v = closest;
                if !progress {
                    break;
                }
            }
        }
    }
    let mut point_a = Vec3::ZERO;
    let mut point_b = Vec3::ZERO;
    for (p, &w) in simplex.iter().zip(&weights) {
        point_a += p.a * w;
        point_b += p.b * w;
    }
    GjkResult::Disjoint(GjkDistance {
        point_a,
        point_b,
        distance: v.length(),
    })
}

/// Shrink `simplex` to the sub-simplex nearest the origin, writing its
/// barycentric weights. `None` when a tetrahedron encloses the origin.
fn reduce_simplex(simplex: &mut Vec<SupportPoint>, weights: &mut [Real; 4]) -> Option<Vec3> {
    match simplex.len() {
        1 => {
            *weights = [1.0, 0.0, 0.0, 0.0];
            Some(simplex[0].w)
        }
        2 => {
            let (p, w) = closest_on_segment(simplex[0].w, simplex[1].w);
            keep(simplex, weights, &[0, 1], &[w[0], w[1]]);
            Some(p)
        }
        3 => {
            let w = bary_triangle(simplex[0].w, simplex[1].w, simplex[2].w, Vec3::ZERO);
            let p = simplex[0].w * w.0 + simplex[1].w * w.1 + simplex[2].w * w.2;
            keep(simplex, weights, &[0, 1, 2], &[w.0, w.1, w.2]);
            Some(p)
        }
        _ => {
            let pts = [simplex[0].w, simplex[1].w, simplex[2].w, simplex[3].w];
            let edge = (1..4)
                .map(|i| (pts[i] - pts[0]).length())
                .fold(0.0, Real::max);
            let degenerate = 1e-12 * edge * edge * edge;
            let mut best: Option<(Real, [usize; 3], (Real, Real, Real), Vec3)> = None;
            for (face, opposite) in [
                ([0, 1, 2], 3),
                ([0, 1, 3], 2),
                ([0, 2, 3], 1),
                ([1, 2, 3], 0),
            ] {
                let [i, j, k] = face;
                let normal = (pts[j] - pts[i]).cross(pts[k] - pts[i]);
                let origin_side = normal.dot(-pts[i]);
                let opposite_side = normal.dot(pts[opposite] - pts[i]);
                if origin_side * opposite_side >= 0.0 && opposite_side.abs() > degenerate {
                    continue;
                }
                let w = bary_triangle(pts[i], pts[j], pts[k], Vec3::ZERO);
                let p = pts[i] * w.0 + pts[j] * w.1 + pts[k] * w.2;
                let d = p.length_squared();
                if best.as_ref().is_none_or(|b| d < b.0) {
                    best = Some((d, face, w, p));
                }
            }
            let (_, face, w, p) = best?;
            keep(simplex, weights, &face, &[w.0, w.1, w.2]);
            Some(p)
        }
    }
}

/// Keep the simplex vertices `indices` whose weight is positive.
fn keep(simplex: &mut Vec<SupportPoint>, weights: &mut [Real; 4], indices: &[usize], w: &[Real]) {
    let mut kept = Vec::with_capacity(4);
    let mut kept_w = [0.0; 4];
    for (&i, &wi) in indices.iter().zip(w) {
        if wi > 0.0 {
            kept_w[kept.len()] = wi;
            kept.push(simplex[i]);
        }
    }
    if kept.is_empty() {
        kept.push(simplex[indices[0]]);
        kept_w[0] = 1.0;
    }
    *simplex = kept;
    *weights = kept_w;
}

/// Closest point to the origin on segment `ab`, with its weights.
fn closest_on_segment(a: Vec3, b: Vec3) -> (Vec3, [Real; 2]) {
    let ab = b - a;
    let len_sq = ab.length_squared();
    let t = if len_sq > 0.0 {
        ((-a).dot(ab) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (a + ab * t, [1.0 - t, t])
}

/// Barycentric coordinates of the point of triangle `abc` closest to `p`.
/// Rounding spoils the plane of a thin triangle, so its edges are tried as well.
pub(crate) fn bary_triangle(a: Vec3, b: Vec3, c: Vec3, p: Vec3) -> (Real, Real, Real) {
    let inside = bary_plane(a, b, c, p);
    let (ab, ac, bc) = (b - a, c - a, c - b);
    let long = (ab.length_squared())
        .max(ac.length_squared())
        .max(bc.length_squared());
    if ab.cross(ac).length_squared() > (THIN * long).powi(2) {
        return inside;
    }
    let along = |s: Vec3, e: Vec3| closest_on_segment(s - p, e - p).1;
    let ([a0, b0], [a1, c1], [b2, c2]) = (along(a, b), along(a, c), along(b, c));
    let off = |w: (Real, Real, Real)| (a * w.0 + b * w.1 + c * w.2 - p).length_squared();
    let mut best = (off(inside), inside);
    for edge in [(a0, b0, 0.0), (a1, 0.0, c1), (0.0, b2, c2)] {
        let now = off(edge);
        if now < best.0 {
            best = (now, edge);
        }
    }
    best.1
}

/// Barycentric coordinates of the point of triangle `abc` closest to `p`, from its plane.
fn bary_plane(a: Vec3, b: Vec3, c: Vec3, p: Vec3) -> (Real, Real, Real) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (1.0, 0.0, 0.0);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (0.0, 1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (1.0 - v, v, 0.0);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (0.0, 0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (0.0, 1.0 - w, w);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (1.0 - v - w, v, w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use molla_math::Quat;

    #[test]
    fn tetra_reduction_uses_closest_exterior_face_for_every_ordering() {
        let points = [
            Vec3::new(-9999.719990700014, 0.13484077099753794, -9998.347861554801),
            Vec3::new(10000.280016359986, 0.1855493556080049, 10003.655617578956),
            Vec3::new(10000.280009299986, 0.13484077099753794, -9998.347861554801),
            Vec3::new(-9999.719986740014, -0.12183483142821039, 10003.615430994745),
        ];
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    for d in 0..4 {
                        let order = [a, b, c, d];
                        if (0..4).any(|i| order[i + 1..].contains(&order[i])) {
                            continue;
                        }
                        let mut simplex: Vec<_> = order
                            .iter()
                            .map(|&i| SupportPoint {
                                w: points[i],
                                a: points[i],
                                b: Vec3::ZERO,
                            })
                            .collect();
                        let mut weights = [0.0; 4];
                        let closest = reduce_simplex(&mut simplex, &mut weights)
                            .expect("origin lies outside this tetrahedron");
                        assert!(closest.length() < 0.007, "order={order:?}");
                        assert!(simplex.len() < 4);
                    }
                }
            }
        }
    }

    #[test]
    fn gjk_two_separated_spheres_distance() {
        let xf_a = Transform::IDENTITY;
        let xf_b = Transform::from_translation(Vec3::new(3.0, 0.0, 0.0));
        let res = gjk(
            ShapeGeometry::Sphere { radius: 1.0 },
            &xf_a,
            ShapeGeometry::Sphere { radius: 0.5 },
            &xf_b,
        );
        match res {
            GjkResult::Disjoint(d) => {
                assert!((d.distance - 1.5).abs() < 1e-12, "distance {}", d.distance);
                assert!((d.point_a - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-12);
                assert!((d.point_b - Vec3::new(2.5, 0.0, 0.0)).length() < 1e-12);
            }
            GjkResult::Overlap(_) => panic!("expected disjoint"),
        }
    }

    #[test]
    fn gjk_overlapping_spheres_returns_overlap() {
        let xf_a = Transform::IDENTITY;
        let xf_b = Transform::from_translation(Vec3::new(1.5, 0.0, 0.0));
        let res = gjk(
            ShapeGeometry::Sphere { radius: 1.0 },
            &xf_a,
            ShapeGeometry::Sphere { radius: 1.0 },
            &xf_b,
        );
        assert!(matches!(res, GjkResult::Overlap(_)));
    }

    #[test]
    fn gjk_box_box_separated() {
        let xf_a = Transform::IDENTITY;
        let xf_b = Transform::from_translation(Vec3::new(3.0, 0.0, 0.0));
        let cube = ShapeGeometry::Box {
            half_extents: Vec3::splat(1.0),
        };
        match gjk(cube, &xf_a, cube, &xf_b) {
            GjkResult::Disjoint(d) => assert!((d.distance - 1.0).abs() < 1e-12, "{}", d.distance),
            GjkResult::Overlap(_) => panic!("expected disjoint"),
        }
    }

    #[test]
    fn gjk_box_box_overlapping() {
        let xf_a = Transform::IDENTITY;
        let xf_b = Transform::from_translation(Vec3::new(1.5, 0.0, 0.0));
        let cube = ShapeGeometry::Box {
            half_extents: Vec3::splat(1.0),
        };
        assert!(matches!(
            gjk(cube, &xf_a, cube, &xf_b),
            GjkResult::Overlap(_)
        ));
    }

    #[test]
    fn gjk_capsule_box_separated_distance() {
        let xf_a = Transform::IDENTITY;
        let xf_b = Transform::from_translation(Vec3::new(2.0, 0.0, 0.0));
        let res = gjk(
            ShapeGeometry::Capsule {
                half_height: 0.5,
                radius: 0.3,
            },
            &xf_a,
            ShapeGeometry::Box {
                half_extents: Vec3::splat(0.5),
            },
            &xf_b,
        );
        match res {
            GjkResult::Disjoint(d) => assert!((d.distance - 1.2).abs() < 1e-12, "{}", d.distance),
            GjkResult::Overlap(_) => panic!("expected disjoint"),
        }
    }

    #[test]
    fn gjk_curved_distance_converges_to_full_precision() {
        let xf_a = Transform::IDENTITY;
        let xf_b = Transform::new(Vec3::new(1.3, 0.2, 0.0), Quat::from_rotation_x(0.4));
        let res = gjk(
            ShapeGeometry::Cylinder {
                half_height: 1.0,
                radius: 0.5,
            },
            &xf_a,
            ShapeGeometry::Cylinder {
                half_height: 1.0,
                radius: 0.5,
            },
            &xf_b,
        );
        match res {
            GjkResult::Disjoint(d) => {
                assert!((d.distance - 0.3).abs() < 1e-9, "{}", d.distance);
                let n = (d.point_b - d.point_a) / d.distance;
                assert!((n - Vec3::X).length() < 1e-6, "{n:?}");
            }
            GjkResult::Overlap(_) => panic!("expected disjoint"),
        }
    }

    #[test]
    fn gjk_cylinder_cylinder_perpendicular_overlap() {
        let xf_a = Transform::IDENTITY;
        let xf_b = Transform::new(
            Vec3::new(0.0, 0.5, 0.0),
            Quat::from_rotation_z(-std::f64::consts::FRAC_PI_2),
        );
        let res = gjk(
            ShapeGeometry::Cylinder {
                half_height: 1.0,
                radius: 0.4,
            },
            &xf_a,
            ShapeGeometry::Cylinder {
                half_height: 1.0,
                radius: 0.4,
            },
            &xf_b,
        );
        assert!(matches!(res, GjkResult::Overlap(_)));
    }

    #[test]
    fn resting_boxes_overlapping_by_microns_overlap() {
        let cube = ShapeGeometry::Box {
            half_extents: Vec3::splat(0.1),
        };
        let lower = Transform::new(
            Vec3::new(
                -0.4400117052964188,
                1.2248957879632992e-11,
                0.6989876802714853,
            ),
            Quat::from_xyzw(
                2.9554800693617216e-12,
                -3.651953225078582e-5,
                -2.6736944327236317e-11,
                0.9999999993331619,
            )
            .normalize(),
        );
        let upper = Transform::new(
            Vec3::new(
                -0.550015230636229,
                1.4721112895391516e-11,
                0.8989647354055819,
            ),
            Quat::from_xyzw(
                2.2373613381744432e-11,
                5.329536896429985e-5,
                -4.691696515081553e-11,
                0.9999999985798018,
            )
            .normalize(),
        );
        let res = gjk(cube, &lower, cube, &upper);
        assert!(matches!(res, GjkResult::Overlap(_)), "{res:?}");
    }

    #[test]
    fn support_depends_on_direction_only() {
        let cube = ShapeGeometry::Box {
            half_extents: Vec3::splat(0.1),
        };
        let xf = Transform::from_translation(Vec3::new(1.0, 2.0, 3.0));
        for len in [1.0, 1.0e-13, 1.0e-200] {
            let p = crate::support::support(cube, &xf, Vec3::new(0.0, -len, 0.0));
            assert!((p.y - 1.9).abs() < 1e-12, "length {len}: {p:?}");
        }
    }
}
