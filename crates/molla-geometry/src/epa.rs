//! Expanding Polytope Algorithm: given a GJK simplex that encloses the
//! origin, grow a polytope inside the Minkowski difference until the
//! face nearest the origin lies on its boundary. That face gives the
//! penetration depth and normal.
//!
//! Reference: van den Bergen, *Proximity Queries and Penetration
//! Depth Computation on 3D Game Objects* (2001).

use molla_math::{Real, Transform, Vec3};
use molla_sim::ShapeGeometry;

use crate::gjk::{GjkSimplex, SupportPoint, bary_triangle, support_point};
use crate::support::{Placed, SupportMap};

/// Result of EPA: the penetration depth and the contact normal
/// (pointing from A into B), plus closest points on each shape.
#[derive(Copy, Clone, Debug)]
pub struct EpaContact {
    /// Witness point on shape A (world frame).
    pub point_a: Vec3,
    /// Witness point on shape B (world frame).
    pub point_b: Vec3,
    /// Unit normal pointing from A into B.
    pub normal: Vec3,
    /// Penetration depth (positive).
    pub depth: Real,
}

#[derive(Copy, Clone, Debug)]
struct Face {
    /// Vertex indices wound so `(b−a)×(c−a)` points out of the polytope.
    indices: [usize; 3],
    normal: Vec3,
    distance: Real,
}

/// Run EPA on two placed shapes.
pub fn epa(
    geom_a: ShapeGeometry,
    xf_a: &Transform,
    geom_b: ShapeGeometry,
    xf_b: &Transform,
    simplex: &GjkSimplex,
) -> Option<EpaContact> {
    epa_with_hulls(geom_a, xf_a, geom_b, xf_b, simplex, &[])
}

/// `epa` resolving convex hulls through `hulls`.
pub fn epa_with_hulls(
    geom_a: ShapeGeometry,
    xf_a: &Transform,
    geom_b: ShapeGeometry,
    xf_b: &Transform,
    simplex: &GjkSimplex,
    hulls: &[Vec<Vec3>],
) -> Option<EpaContact> {
    epa_maps(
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
        simplex,
    )
}

const MAX_ITERS: usize = 128;
/// Difference in direction, and in place as a fraction of the polytope's size, up to which two faces
/// lie in one plane.
const SAME_PLANE: Real = 1e-9;

/// EPA on two support maps; `None` when the polytope degenerates before
/// the support stops gaining on its nearest face.
pub fn epa_maps<A: SupportMap + ?Sized, B: SupportMap + ?Sized>(
    a: &A,
    b: &B,
    simplex: &GjkSimplex,
) -> Option<EpaContact> {
    match epa_search(a, b, simplex)? {
        EpaSearch::Finished(contact) => Some(contact),
        EpaSearch::Degenerate(_) => None,
    }
}

/// Outcome of the polytope expansion.
pub(crate) enum EpaSearch {
    /// Contact of the nearest face, as [`epa_maps`] reports it.
    Finished(EpaContact),
    /// The polytope degenerated; contact of the face along whose normal the shapes
    /// overlap least so far. Other directions may separate them over a shorter way.
    Degenerate(EpaContact),
}

/// The expansion of [`epa_maps`]; `None` when there is no starting polytope.
pub(crate) fn epa_search<A: SupportMap + ?Sized, B: SupportMap + ?Sized>(
    a: &A,
    b: &B,
    simplex: &GjkSimplex,
) -> Option<EpaSearch> {
    let mut vertices: Vec<SupportPoint> = simplex.points.clone();
    let mut faces = initial_faces(&mut vertices, a, b)?;
    let scale = vertices.iter().map(|v| v.w.length()).fold(0.0, Real::max);
    let tolerance = 1e-12 * scale.max(Real::MIN_POSITIVE);

    let mut best: Option<(Real, Face)> = None;
    let degenerate = |vertices: &[SupportPoint], faces: &[Face], best: Option<(Real, Face)>| {
        best.map(|(_, face)| EpaSearch::Degenerate(extract_contact(vertices, faces, &face)))
    };
    for _ in 0..MAX_ITERS {
        let Some(face_idx) = nearest_face(&faces) else {
            return degenerate(&vertices, &faces, best);
        };
        let face = faces[face_idx];
        let new = support_point(a, b, face.normal);
        let overlap = new.w.dot(face.normal);
        if best.as_ref().is_none_or(|(least, _)| overlap < *least) {
            best = Some((overlap, face));
        }
        if overlap - face.distance <= tolerance {
            return Some(EpaSearch::Finished(extract_contact(
                &vertices, &faces, &face,
            )));
        }
        let new_idx = vertices.len();
        vertices.push(new);
        if !expand(&mut faces, &vertices, new_idx, scale, tolerance) {
            return degenerate(&vertices, &faces, best);
        }
    }
    let idx = nearest_face(&faces)?;
    Some(EpaSearch::Finished(extract_contact(
        &vertices,
        &faces,
        &faces[idx],
    )))
}

/// Replaces the faces that see the vertex `new_idx` by a fan from their outline to it;
/// false when that would leave a degenerate polytope.
fn expand(
    faces: &mut Vec<Face>,
    vertices: &[SupportPoint],
    new_idx: usize,
    scale: Real,
    tolerance: Real,
) -> bool {
    let new = &vertices[new_idx];
    let mut directed: Vec<(usize, usize)> = Vec::new();
    let mut visible = Vec::new();
    for (i, f) in faces.iter().enumerate() {
        if f.normal.dot(new.w - vertices[f.indices[0]].w) > -tolerance {
            visible.push(i);
            for k in 0..3 {
                let (s, e) = (f.indices[k], f.indices[(k + 1) % 3]);
                if let Some(p) = directed.iter().position(|&(x, y)| x == e && y == s) {
                    directed.swap_remove(p);
                } else {
                    directed.push((s, e));
                }
            }
        }
    }
    if visible.is_empty() {
        return false;
    }
    let mut added = Vec::with_capacity(directed.len());
    for (s, e) in directed {
        let (vs, ve, vn) = (vertices[s].w, vertices[e].w, vertices[new_idx].w);
        let raw = (ve - vs).cross(vn - vs);
        let len = raw.length();
        if !(len > 1e-12 * scale * scale) {
            return false;
        }
        let normal = raw / len;
        if vs.dot(normal) < -tolerance {
            return false;
        }
        added.push(Face {
            indices: [s, e, new_idx],
            normal,
            distance: vs.dot(normal).max(0.0),
        });
    }
    for &i in visible.iter().rev() {
        faces.swap_remove(i);
    }
    faces.extend(added);
    !faces.is_empty()
}

/// The starting tetrahedron: the GJK simplex padded to four points, or
/// four diagonal supports when padding cannot enclose the origin.
fn initial_faces<A: SupportMap + ?Sized, B: SupportMap + ?Sized>(
    vertices: &mut Vec<SupportPoint>,
    a: &A,
    b: &B,
) -> Option<Vec<Face>> {
    if pad_to_tetra(vertices, a, b)
        && let Some(faces) = tetra_faces(vertices)
    {
        let scale = vertices.iter().map(|v| v.w.length()).fold(0.0, Real::max);
        let inside = faces
            .iter()
            .all(|f| vertices[f.indices[0]].w.dot(f.normal) >= -1e-12 * scale);
        if inside {
            return Some(faces);
        }
    }
    vertices.clear();
    for d in [
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(-1.0, -1.0, 1.0),
        Vec3::new(-1.0, 1.0, -1.0),
        Vec3::new(1.0, -1.0, -1.0),
    ] {
        vertices.push(support_point(a, b, d));
    }
    tetra_faces(vertices)
}

/// Pad a 1-, 2- or 3-point simplex to a tetrahedron with supports
/// along directions orthogonal to its span.
fn pad_to_tetra<A: SupportMap + ?Sized, B: SupportMap + ?Sized>(
    vs: &mut Vec<SupportPoint>,
    a: &A,
    b: &B,
) -> bool {
    if vs.is_empty() {
        return false;
    }
    if vs.len() == 1 {
        for d in [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y, -Vec3::Z] {
            let p = support_point(a, b, d);
            if (p.w - vs[0].w).length_squared() > 0.0 {
                vs.push(p);
                break;
            }
        }
        if vs.len() < 2 {
            return false;
        }
    }
    if vs.len() == 2 {
        let seg = vs[1].w - vs[0].w;
        let perp = seg.normalize().any_orthonormal_vector();
        let p_pos = support_point(a, b, perp);
        let p_neg = support_point(a, b, -perp);
        let pick = if (p_pos.w - vs[0].w).dot(perp) >= (p_neg.w - vs[0].w).dot(-perp) {
            p_pos
        } else {
            p_neg
        };
        if (pick.w - vs[0].w).cross(seg).length_squared() <= 0.0 {
            return false;
        }
        vs.push(pick);
    }
    if vs.len() == 3 {
        let raw = (vs[1].w - vs[0].w).cross(vs[2].w - vs[0].w);
        if !(raw.length_squared() > 0.0) {
            return false;
        }
        let n = raw.normalize();
        let origin_side = -vs[0].w.dot(n);
        let toward = if origin_side > 0.0 { -n } else { n };
        let mut p = support_point(a, b, toward);
        if (p.w - vs[0].w).dot(toward) <= 0.0 {
            p = support_point(a, b, -toward);
            if (p.w - vs[0].w).dot(n).abs() <= 0.0 {
                return false;
            }
        }
        vs.push(p);
    }
    vs.len() >= 4
}

fn nearest_face(faces: &[Face]) -> Option<usize> {
    faces
        .iter()
        .enumerate()
        .min_by(|x, y| x.1.distance.total_cmp(&y.1.distance))
        .map(|(i, _)| i)
}

/// Four outward faces of a tetrahedron; `None` when it is flat.
fn tetra_faces(vertices: &[SupportPoint]) -> Option<Vec<Face>> {
    if vertices.len() < 4 {
        return None;
    }
    let mut faces = Vec::with_capacity(4);
    for (mut idx, opp) in [
        ([0, 1, 2], 3),
        ([0, 2, 3], 1),
        ([0, 3, 1], 2),
        ([1, 3, 2], 0),
    ] {
        let v0 = vertices[idx[0]].w;
        let mut n = (vertices[idx[1]].w - v0).cross(vertices[idx[2]].w - v0);
        let len = n.length();
        if !(len > 0.0) {
            return None;
        }
        n /= len;
        if n.dot(vertices[opp].w - v0) > 0.0 {
            n = -n;
            idx.swap(1, 2);
        }
        faces.push(Face {
            indices: idx,
            normal: n,
            distance: v0.dot(n).max(0.0),
        });
    }
    Some(faces)
}

/// Normal and depth of the nearest face, with the witness points where its plane is closest to the
/// origin. Several triangles can share that plane, as on the side of a box; the witness comes from the
/// one that holds this point.
fn extract_contact(vertices: &[SupportPoint], faces: &[Face], nearest: &Face) -> EpaContact {
    let Face {
        normal, distance, ..
    } = *nearest;
    let foot = normal * distance;
    let scale = vertices.iter().map(|v| v.w.length()).fold(0.0, Real::max);
    let witness = |face: &Face| {
        let [i, j, k] = face.indices.map(|i| vertices[i]);
        let (u, v, w) = bary_triangle(i.w, j.w, k.w, foot);
        let point_a = i.a * u + j.a * v + k.a * w;
        let point_b = i.b * u + j.b * v + k.b * w;
        (point_a, point_b, (point_a - point_b - foot).length())
    };
    let mut best = witness(nearest);
    if best.2 > SAME_PLANE * scale {
        for face in faces {
            let level = face.normal.dot(foot) - face.distance;
            if face.normal.dot(normal) > 1.0 - SAME_PLANE && level.abs() <= SAME_PLANE * scale {
                let other = witness(face);
                if other.2 < best.2 {
                    best = other;
                }
            }
        }
    }
    EpaContact {
        point_a: best.0,
        point_b: best.1,
        normal,
        depth: distance.max(0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::super::gjk::{GjkResult, gjk};
    use super::*;

    fn overlap(
        geom_a: ShapeGeometry,
        xf_a: &Transform,
        geom_b: ShapeGeometry,
        xf_b: &Transform,
    ) -> EpaContact {
        let GjkResult::Overlap(simplex) = gjk(geom_a, xf_a, geom_b, xf_b) else {
            panic!("expected overlap");
        };
        epa(geom_a, xf_a, geom_b, xf_b, &simplex).expect("epa")
    }

    #[test]
    fn epa_two_overlapping_spheres() {
        let c = overlap(
            ShapeGeometry::Sphere { radius: 1.0 },
            &Transform::IDENTITY,
            ShapeGeometry::Sphere { radius: 1.0 },
            &Transform::from_translation(Vec3::new(1.5, 0.0, 0.0)),
        );
        assert!((c.depth - 0.5).abs() < 1e-8, "depth {}", c.depth);
        assert!(
            (c.normal - Vec3::X).length() < 1e-4,
            "normal {:?}",
            c.normal
        );
    }

    #[test]
    fn epa_box_box_overlap_axis_aligned() {
        let cube = ShapeGeometry::Box {
            half_extents: Vec3::splat(1.0),
        };
        let c = overlap(
            cube,
            &Transform::IDENTITY,
            cube,
            &Transform::from_translation(Vec3::new(1.5, 0.0, 0.0)),
        );
        assert!((c.depth - 0.5).abs() < 1e-12, "depth {}", c.depth);
        assert!(
            (c.normal - Vec3::X).length() < 1e-12,
            "normal {:?}",
            c.normal
        );
    }

    #[test]
    fn epa_capsule_box_overlap() {
        let c = overlap(
            ShapeGeometry::Capsule {
                half_height: 0.5,
                radius: 0.4,
            },
            &Transform::IDENTITY,
            ShapeGeometry::Box {
                half_extents: Vec3::splat(0.5),
            },
            &Transform::from_translation(Vec3::new(0.5, 0.0, 0.0)),
        );
        assert!((c.depth - 0.4).abs() < 1e-10, "depth {}", c.depth);
        assert!(c.normal.x > 1.0 - 1e-12, "normal {:?}", c.normal);
    }

    #[test]
    fn nearly_coplanar_expansion_keeps_the_resting_face() {
        let cube = ShapeGeometry::Box {
            half_extents: Vec3::splat(0.1),
        };
        let lower = Transform::new(
            Vec3::new(
                -0.2200010153530778,
                -4.517363296582449e-22,
                0.29994383094110555,
            ),
            molla_math::Quat::from_xyzw(
                -4.6269341300105096e-21,
                2.48049864746491e-6,
                1.0572498061124474e-20,
                0.9999999999969236,
            ),
        );
        let upper = Transform::new(
            Vec3::new(
                -0.11000031976372884,
                1.7666228076823944e-21,
                0.49991897121026013,
            ),
            molla_math::Quat::from_xyzw(
                5.631885991048849e-21,
                2.105706781405672e-6,
                7.402274631641615e-21,
                0.999999999997783,
            ),
        );
        let c = overlap(cube, &lower, cube, &upper);
        assert!(c.normal.z > 1.0 - 1e-9, "normal {:?}", c.normal);
        assert!(
            (c.depth - 2.4388978498e-5).abs() < 1e-12,
            "depth {}",
            c.depth
        );
    }
}
