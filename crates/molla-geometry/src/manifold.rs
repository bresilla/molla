//! Contact manifolds between convex shapes.
//!
//! GJK measures the distance between the shapes' cores; EPA followed by a
//! shift-and-remeasure refinement finds the direction of least penetration.
//! The supporting features of both shapes along that direction are then
//! clipped against each other, and the result is reduced to at most
//! [`MAX_MANIFOLD_POINTS`] points.

use std::collections::HashMap;

use molla_math::{Real, Transform, Vec3};
use molla_sim::ShapeGeometry;

use crate::contact_reduction::spread_indices;
use crate::epa::{EpaSearch, epa_search};
use crate::gjk::{GjkDistance, GjkResult, bary_triangle, gjk_maps};
use crate::hull::convex_hull;
use crate::support::{Placed, Shifted, SupportMap, support_extent};

/// Most points kept per shape pair.
pub const MAX_MANIFOLD_POINTS: usize = 4;
/// Points of a pair closer than this share of its smaller shape's size are one contact when
/// their normals differ by at most `COPY_TURN`.
const COPY: Real = 1e-4;
/// One less the cosine of 4.5e-5 rad.
const COPY_TURN: Real = 1e-9;

const REFINE_ITERS: usize = 48;
const FEATURE_SPLIT: Real = std::f64::consts::FRAC_1_SQRT_2 as Real;
const ACTIVE_EDGE_COS: Real = 0.996_194_698_091_745_5;
const SDF_ITERS: usize = 40;
/// Separation margin, as a fraction of the smaller shape's size, within
/// which two axes separate a pair equally well: B's face must beat A's by
/// more to give the manifold normal, and a face within it of the witness
/// normal replaces that normal: 1 mm on a 1 m box.
const FACE_TIE: Real = 1e-3;
/// Depth, as a fraction of the pair's size, that a face axis must save over
/// the current normal to replace it.
const FACE_PASS: Real = 1e-9;
/// Distance, as a fraction of the pair's size, that the closest points of the shifted shapes may lie
/// off the depth along the normal.
const WITNESS_OFF: Real = 1e-6;
/// Clearances, in those of the first try, at which a point too far off is read again.
const REREAD: [Real; 4] = [1.0, 10.0, 100.0, 0.1];
/// Most edges of one supporting feature loop paired with the other's for
/// separating axes; a box face has four.
const FEATURE_EDGES: usize = 8;
/// Sine between two edges below which their cross product gives way to the
/// offset between them as their separating axis.
const EDGE_CROSS_FLOOR: Real = 1e-5;

/// One contact between two shapes: a point on each surface, the unit
/// normal from A toward B, and the signed separation along it (negative
/// while the shapes overlap). `point_b = point_a + normal * separation`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ContactPoint {
    pub point_a: Vec3,
    pub point_b: Vec3,
    pub normal: Vec3,
    pub separation: Real,
}

impl ContactPoint {
    /// The same contact seen from B.
    #[must_use]
    pub fn flipped(self) -> Self {
        Self {
            point_a: self.point_b,
            point_b: self.point_a,
            normal: -self.normal,
            separation: self.separation,
        }
    }

    /// Point halfway between the two surfaces.
    #[must_use]
    pub fn midpoint(&self) -> Vec3 {
        (self.point_a + self.point_b) * 0.5
    }
}

/// Faces of a convex hull with coplanar triangles merged into polygons.
#[derive(Clone, Debug, Default)]
pub struct Polytope {
    vertices: Vec<Vec3>,
    faces: Vec<(Vec3, Vec<u32>)>,
}

impl Polytope {
    /// Hull faces of `points` in their own frame.
    #[must_use]
    pub fn new(points: &[Vec3]) -> Self {
        let mesh = convex_hull(points);
        let mut faces: Vec<(Vec3, Vec<u32>)> = Vec::new();
        for tri in &mesh.faces {
            let [a, b, c] = tri.map(|i| mesh.vertices[i as usize]);
            let raw = (b - a).cross(c - a);
            let len = raw.length();
            if !(len > 0.0) {
                continue;
            }
            let normal = raw / len;
            match faces
                .iter_mut()
                .find(|face| face.0.dot(normal) > 1.0 - 1e-9)
            {
                Some(face) => face.1.extend_from_slice(tri),
                None => faces.push((normal, tri.to_vec())),
            }
        }
        for (normal, ring) in &mut faces {
            ring.sort_unstable();
            ring.dedup();
            let centre = ring
                .iter()
                .map(|&i| mesh.vertices[i as usize])
                .sum::<Vec3>()
                / ring.len() as Real;
            let u = (mesh.vertices[ring[0] as usize] - centre).normalize_or_zero();
            let v = normal.cross(u);
            let angle = |i: &u32| {
                let d = mesh.vertices[*i as usize] - centre;
                d.dot(v).atan2(d.dot(u))
            };
            ring.sort_by(|i, j| angle(i).total_cmp(&angle(j)));
        }
        Self {
            vertices: mesh.vertices,
            faces,
        }
    }

    /// Number of merged faces.
    #[must_use]
    pub fn face_count(&self) -> usize {
        self.faces.len()
    }

    /// Vertices of the face whose outward normal is closest to `dir`.
    fn face_toward(&self, dir: Vec3) -> Vec<Vec3> {
        self.faces
            .iter()
            .max_by(|x, y| x.0.dot(dir).total_cmp(&y.0.dot(dir)))
            .map(|face| face.1.iter().map(|&i| self.vertices[i as usize]).collect())
            .unwrap_or_default()
    }
}

#[derive(Copy, Clone, Debug)]
enum Core<'a> {
    Point(Vec3),
    Segment(Vec3, Vec3),
    Shape(Placed<'a>),
}

impl SupportMap for Core<'_> {
    fn support(&self, dir: Vec3) -> Vec3 {
        match self {
            Core::Point(p) => *p,
            Core::Segment(a, b) => {
                if (*b - *a).dot(dir) > 0.0 {
                    *b
                } else {
                    *a
                }
            }
            Core::Shape(s) => s.support(dir),
        }
    }

    fn centre(&self) -> Vec3 {
        match self {
            Core::Point(p) => *p,
            Core::Segment(a, b) => (*a + *b) * 0.5,
            Core::Shape(s) => s.centre(),
        }
    }
}

/// A convex shape posed in the world: a core, a rounding radius around
/// it, and merged hull faces when the shape is a hull.
#[derive(Copy, Clone, Debug)]
pub struct Convex<'a> {
    core: Core<'a>,
    radius: Real,
    polytope: Option<&'a Polytope>,
}

impl<'a> Convex<'a> {
    /// `geom` at world pose `xf`; hulls resolve through `hulls`, and their
    /// faces through `polytope`.
    #[must_use]
    pub fn new(
        geom: ShapeGeometry,
        xf: Transform,
        hulls: &'a [Vec<Vec3>],
        polytope: Option<&'a Polytope>,
    ) -> Self {
        let placed = |geom| Core::Shape(Placed { geom, xf, hulls });
        match geom {
            ShapeGeometry::Sphere { radius } => Self {
                core: Core::Point(xf.position),
                radius,
                polytope: None,
            },
            ShapeGeometry::Capsule {
                half_height,
                radius,
            } => {
                let axis = xf.rotation * Vec3::Y * half_height;
                Self {
                    core: Core::Segment(xf.position - axis, xf.position + axis),
                    radius,
                    polytope: None,
                }
            }
            ShapeGeometry::RoundCylinder {
                half_height,
                radius,
                border_radius,
            } => Self {
                core: placed(ShapeGeometry::Cylinder {
                    half_height,
                    radius,
                }),
                radius: border_radius,
                polytope: None,
            },
            _ => Self {
                core: placed(geom),
                radius: 0.0,
                polytope,
            },
        }
    }

    /// A world-space triangle.
    #[must_use]
    pub fn triangle(tri: [Vec3; 3]) -> Self {
        Self {
            core: Core::Shape(Placed {
                geom: ShapeGeometry::Triangle {
                    v0: tri[0],
                    v1: tri[1],
                    v2: tri[2],
                },
                xf: Transform::IDENTITY,
                hulls: &[],
            }),
            radius: 0.0,
            polytope: None,
        }
    }

    /// Farthest surface point along `dir`.
    #[must_use]
    pub fn surface_support(&self, dir: Vec3) -> Vec3 {
        self.core.support(dir) + dir.normalize_or_zero() * self.radius
    }

    /// World bounds grown by `margin`.
    #[must_use]
    pub fn bounds(&self, margin: Real) -> (Vec3, Vec3) {
        let lo = Vec3::new(
            self.surface_support(-Vec3::X).x,
            self.surface_support(-Vec3::Y).y,
            self.surface_support(-Vec3::Z).z,
        );
        let hi = Vec3::new(
            self.surface_support(Vec3::X).x,
            self.surface_support(Vec3::Y).y,
            self.surface_support(Vec3::Z).z,
        );
        (lo - Vec3::splat(margin), hi + Vec3::splat(margin))
    }

    pub(crate) fn scale(&self) -> Real {
        support_extent(&self.core) + 2.0 * self.radius
    }

    /// Points spread over the core's surface (corners, rims, face centres,
    /// hull vertices), and the radius around them.
    #[must_use]
    pub fn surface_samples(&self) -> (Vec<Vec3>, Real) {
        let points = match self.core {
            Core::Point(p) => vec![p],
            Core::Segment(a, b) => (0..=8).map(|k| a + (b - a) * (k as Real / 8.0)).collect(),
            Core::Shape(s) => {
                let mut points: Vec<Vec3> = match s.geom {
                    ShapeGeometry::ConvexHull { hull_id } => s
                        .hulls
                        .get(hull_id as usize)
                        .map(|hull| hull.iter().map(|&v| s.xf.transform_point(v)).collect())
                        .unwrap_or_default(),
                    _ => Vec::new(),
                };
                let tolerance = (1e-9 * self.scale()).powi(2);
                for k in 0..27 {
                    let local = Vec3::new(
                        (k % 3) as Real - 1.0,
                        ((k / 3) % 3) as Real - 1.0,
                        (k / 9) as Real - 1.0,
                    );
                    if local == Vec3::ZERO {
                        continue;
                    }
                    let feature = self.feature((s.xf.rotation * local).normalize());
                    let centre = feature.iter().copied().sum::<Vec3>() / feature.len() as Real;
                    for p in feature.into_iter().chain([centre]) {
                        if !points
                            .iter()
                            .any(|q| (*q - p).length_squared() <= tolerance)
                        {
                            points.push(p);
                        }
                    }
                }
                points
            }
        };
        (points, self.radius)
    }

    /// Outward world normals of the core's flat faces: a box's six, or a
    /// hull's merged faces when its polytope is known.
    fn face_normals(&self) -> Vec<Vec3> {
        let Core::Shape(s) = self.core else {
            return Vec::new();
        };
        let local = match s.geom {
            ShapeGeometry::Box { .. } => {
                vec![Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y, -Vec3::Z]
            }
            ShapeGeometry::ConvexHull { .. } => self
                .polytope
                .map(|p| p.faces.iter().map(|face| face.0).collect())
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        local.into_iter().map(|n| s.xf.rotation * n).collect()
    }

    fn curved(&self) -> bool {
        match self.core {
            Core::Point(_) | Core::Segment(..) => false,
            Core::Shape(s) => !matches!(
                s.geom,
                ShapeGeometry::Box { .. }
                    | ShapeGeometry::ConvexHull { .. }
                    | ShapeGeometry::Triangle { .. }
            ),
        }
    }

    /// Radius of the round side of a cylinder core, that of a cone halfway up, 0 for other
    /// cores.
    fn side_radius(&self) -> Real {
        match self.core {
            Core::Shape(Placed {
                geom: ShapeGeometry::Cylinder { radius, .. },
                ..
            }) => radius,
            Core::Shape(Placed {
                geom:
                    ShapeGeometry::Cone {
                        radius,
                        half_height,
                    },
                ..
            }) => 0.5 * radius * (0.5 * radius / half_height).hypot(1.0),
            _ => 0.0,
        }
    }

    /// Radius of the round side beside `p`, with the radius around the core.
    fn radius_beside(&self, p: Vec3) -> Real {
        let side = match self.core {
            Core::Shape(Placed {
                geom: ShapeGeometry::Cone { half_height, .. },
                xf,
                ..
            }) => {
                let height = (p - xf.position).dot(xf.rotation * Vec3::Y);
                self.side_radius() * (1.0 - height / half_height).max(0.0)
            }
            _ => self.side_radius(),
        };
        self.radius + side
    }

    /// Supporting feature of the core along unit `dir`: one point, a
    /// segment, or a polygon loop.
    fn feature(&self, dir: Vec3) -> Vec<Vec3> {
        match self.core {
            Core::Point(p) => vec![p],
            Core::Segment(a, b) => segment_feature(a, b, dir),
            Core::Shape(s) => {
                let local = s.xf.rotation.conjugate() * dir;
                let points = match s.geom {
                    ShapeGeometry::Box { half_extents } => box_face(half_extents, local),
                    ShapeGeometry::Cylinder {
                        half_height,
                        radius,
                    } => cylinder_feature(half_height, radius, local),
                    ShapeGeometry::Cone {
                        half_height,
                        radius,
                    } => cone_feature(half_height, radius, local),
                    ShapeGeometry::Triangle { v0, v1, v2 } => vec![v0, v1, v2],
                    ShapeGeometry::ConvexHull { .. } => self
                        .polytope
                        .map(|p| p.face_toward(local))
                        .unwrap_or_default(),
                    _ => Vec::new(),
                };
                if points.is_empty() {
                    vec![s.support(dir)]
                } else {
                    points
                        .into_iter()
                        .map(|p| s.xf.transform_point(p))
                        .collect()
                }
            }
        }
    }
}

fn segment_feature(a: Vec3, b: Vec3, dir: Vec3) -> Vec<Vec3> {
    let axis = (b - a).normalize_or_zero();
    let along = axis.dot(dir);
    if axis == Vec3::ZERO || along.abs() > FEATURE_SPLIT {
        vec![if along > 0.0 { b } else { a }]
    } else {
        vec![a, b]
    }
}

fn box_face(h: Vec3, d: Vec3) -> Vec<Vec3> {
    let abs = d.abs();
    let (k, u, v) = if abs.x >= abs.y && abs.x >= abs.z {
        (0, 1, 2)
    } else if abs.y >= abs.z {
        (1, 2, 0)
    } else {
        (2, 0, 1)
    };
    let axes = [Vec3::X * h.x, Vec3::Y * h.y, Vec3::Z * h.z];
    let centre = axes[k] * d[k].signum();
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .iter()
        .map(|&(su, sv)| centre + axes[u] * su + axes[v] * sv)
        .collect()
}

fn disk(radius: Real, y: Real) -> Vec<Vec3> {
    (0..8)
        .map(|k| {
            let angle = k as Real * std::f64::consts::FRAC_PI_4 as Real;
            Vec3::new(radius * angle.cos(), y, radius * angle.sin())
        })
        .collect()
}

fn cylinder_feature(half_height: Real, radius: Real, d: Vec3) -> Vec<Vec3> {
    let radial = Vec3::new(d.x, 0.0, d.z);
    if d.y.abs() > FEATURE_SPLIT || radial == Vec3::ZERO {
        return disk(radius, half_height * d.y.signum());
    }
    let rim = radial.normalize() * radius;
    vec![rim + Vec3::Y * half_height, rim - Vec3::Y * half_height]
}

fn cone_feature(half_height: Real, radius: Real, d: Vec3) -> Vec<Vec3> {
    let radial = Vec3::new(d.x, 0.0, d.z).normalize_or_zero();
    let side = (radial * (2.0 * half_height) + Vec3::Y * radius).normalize_or_zero();
    if -d.y >= d.dot(side) || radial == Vec3::ZERO {
        if d.y < 0.0 {
            return disk(radius, -half_height);
        }
        return vec![Vec3::Y * half_height];
    }
    vec![
        Vec3::Y * half_height,
        radial * radius - Vec3::Y * half_height,
    ]
}

/// Whether the supports of `a` and `b` lie apart along the line between the closest points `d`.
fn apart<A: SupportMap, B: SupportMap>(a: &A, b: &B, d: &GjkDistance) -> bool {
    let normal = (d.point_b - d.point_a) / d.distance;
    (b.support(-normal) - a.support(normal)).dot(normal) > 0.0
}

/// Closest or deepest contact between `a` and `b`, if they are within
/// `max_dist` of each other.
#[must_use]
pub fn closest_contact(a: &Convex, b: &Convex, max_dist: Real) -> Option<ContactPoint> {
    let scale = a.scale().max(b.scale()).max(Real::MIN_POSITIVE);
    let rounding = a.radius + b.radius;
    let start = match gjk_maps(&a.core, &b.core) {
        GjkResult::Disjoint(d) if d.distance > 1e-10 * scale && apart(&a.core, &b.core, &d) => {
            let separation = d.distance - rounding;
            if separation > max_dist {
                return None;
            }
            let normal = (d.point_b - d.point_a) / d.distance;
            let point_a = d.point_a + normal * a.radius;
            return Some(ContactPoint {
                point_a,
                point_b: point_a + normal * separation,
                normal,
                separation,
            });
        }
        GjkResult::Disjoint(d) if d.distance > 0.0 => {
            ((d.point_b - d.point_a) / d.distance, d.point_a)
        }
        GjkResult::Disjoint(d) => (b.core.centre() - a.core.centre(), d.point_a),
        GjkResult::Overlap(simplex) => match epa_search(&a.core, &b.core, &simplex) {
            Some(EpaSearch::Finished(c) | EpaSearch::Degenerate(c)) => (c.normal, c.point_a),
            None => (b.core.centre() - a.core.centre(), a.core.centre()),
        },
    };
    let mut normal = start.0.normalize_or_zero();
    if !normal.is_finite() || normal == Vec3::ZERO {
        normal = Vec3::Y;
    }
    let mut witness = start.1;
    let depth_along = |n: Vec3| (a.core.support(n) - b.core.support(-n)).dot(n);
    let towards = b.core.centre() - a.core.centre();
    let mut candidates = vec![-normal, towards.normalize_or_zero()];
    if let (Core::Segment(a0, a1), Core::Segment(b0, b1)) = (a.core, b.core) {
        let across = (a1 - a0).cross(b1 - b0).normalize_or_zero();
        candidates.push(if across.dot(towards) < 0.0 {
            -across
        } else {
            across
        });
    }
    for candidate in candidates {
        let depth = depth_along(candidate);
        if candidate != Vec3::ZERO && depth < depth_along(normal) {
            normal = candidate;
            witness =
                witness_along(&a.core, &b.core, candidate, depth, 1e-3 * scale).unwrap_or(witness);
        }
    }
    (normal, witness) = face_pass(a, b, normal, witness, scale);
    let (normal, depth, witness) = if a.curved() || b.curved() {
        refine(&a.core, &b.core, normal, witness, scale)
    } else {
        (normal, depth_along(normal), witness)
    };
    let separation = -depth - rounding;
    if separation > max_dist {
        return None;
    }
    let point_a = witness + normal * a.radius;
    Some(ContactPoint {
        point_a,
        point_b: point_a + normal * separation,
        normal,
        separation,
    })
}

/// `normal`, or the face normal of `a`, or the reversed face normal of `b`,
/// along which the pair overlaps least, with its witness on `a`.
fn face_pass(a: &Convex, b: &Convex, normal: Vec3, witness: Vec3, scale: Real) -> (Vec3, Vec3) {
    let depth_along = |n: Vec3| (a.core.support(n) - b.core.support(-n)).dot(n);
    let margin = FACE_PASS * scale;
    let (mut best, mut least, mut witness) = (normal, depth_along(normal), witness);
    let faces = a.face_normals().into_iter();
    for axis in faces.chain(b.face_normals().into_iter().map(|n| -n)) {
        let depth = depth_along(axis);
        if depth < least - margin {
            witness = witness_along(&a.core, &b.core, axis, depth, 1e-3 * scale).unwrap_or(witness);
            (best, least) = (axis, depth);
        }
    }
    (best, witness)
}

/// Point of `a` closest to `b` once `b` is moved clear of it along `n`.
fn witness_along<A: SupportMap, B: SupportMap>(
    a: &A,
    b: &B,
    n: Vec3,
    depth: Real,
    clearance: Real,
) -> Option<Vec3> {
    let shifted = Shifted {
        inner: b,
        shift: n * (depth.max(0.0) + clearance),
    };
    match gjk_maps(a, &shifted) {
        GjkResult::Disjoint(d) if d.distance > 0.0 => Some(d.point_a),
        _ => None,
    }
}

/// Direction of least penetration near `normal`: shift B clear along the
/// current direction, take the direction of the closest points, repeat. The
/// point must belong to the shapes where they stand, else it is read again
/// along the direction found.
fn refine<A: SupportMap, B: SupportMap>(
    a: &A,
    b: &B,
    mut normal: Vec3,
    witness: Vec3,
    scale: Real,
) -> (Vec3, Real, Vec3) {
    let depth_along = |n: Vec3| (a.support(n) - b.support(-n)).dot(n);
    let mut best = (normal, depth_along(normal), witness);
    let mut off = Real::INFINITY;
    let aside = |d: &GjkDistance, shift: Vec3, touch: Vec3| {
        (d.point_a - d.point_b + shift - touch).length()
    };
    let clearance = 1e-3 * scale;
    for _ in 0..REFINE_ITERS {
        let depth = depth_along(normal);
        let shifted = Shifted {
            inner: b,
            shift: normal * (depth.max(0.0) + clearance),
        };
        let GjkResult::Disjoint(d) = gjk_maps(a, &shifted) else {
            break;
        };
        if !(d.distance > 0.0) {
            break;
        }
        let next = (d.point_b - d.point_a) / d.distance;
        if !next.is_finite() {
            break;
        }
        let step = (next - normal).length();
        normal = next;
        let next_depth = depth_along(normal);
        if next_depth <= best.1 {
            best = (normal, next_depth, d.point_a);
            off = aside(&d, shifted.shift, normal * next_depth);
        }
        if step < 1e-13 {
            break;
        }
    }
    let (normal, depth, _) = best;
    for wide in REREAD {
        if off <= WITNESS_OFF * scale {
            break;
        }
        let shift = normal * (depth.max(0.0) + wide * clearance);
        if let GjkResult::Disjoint(d) = gjk_maps(a, &Shifted { inner: b, shift }) {
            let now = aside(&d, shift, normal * depth);
            if now < off {
                (off, best.2) = (now, d.point_a);
            }
        }
    }
    best
}

/// Contacts between `a` and `b` within `max_dist`, reduced to at most
/// [`MAX_MANIFOLD_POINTS`], appended to `out`.
pub fn convex_manifold(a: &Convex, b: &Convex, max_dist: Real, out: &mut Vec<ContactPoint>) {
    if let Some(witness) = closest_contact(a, b, max_dist) {
        witness_manifold(a, b, witness, max_dist, out);
    }
}

/// Reduced manifold of a convex pair already known to touch at `witness`,
/// as [`convex_manifold`] builds it from the GJK/EPA contact, taken along
/// the axis that `separating_axis` picks.
pub fn witness_manifold(
    a: &Convex,
    b: &Convex,
    witness: ContactPoint,
    max_dist: Real,
    out: &mut Vec<ContactPoint>,
) {
    let start = out.len();
    witness_points(a, b, witness, max_dist, out);
    reduce_points(out, start, a.scale().min(b.scale()));
}

/// Unreduced points of [`witness_manifold`]: the edge contact of the edge
/// pair that `separating_axis` picks, or the clipped features along its
/// normal raised to the pair's separation bound.
fn witness_points(
    a: &Convex,
    b: &Convex,
    witness: ContactPoint,
    max_dist: Real,
    out: &mut Vec<ContactPoint>,
) {
    let start = out.len();
    match separating_axis(a, b, witness) {
        Axis::Edge(edge) => edge_points(a, b, &edge, max_dist, out),
        Axis::Along(witness, bound) => {
            if witness.separation <= max_dist {
                feature_points(a, b, witness, max_dist, out);
                if let Some(depth) = bound {
                    lift_points(out, start, depth, max_dist);
                }
            }
        }
    }
}

/// Raise the points in `out[start..]` together until the deepest separation
/// is `depth`, when it is deeper, and drop the points that end beyond
/// `max_dist`.
fn lift_points(out: &mut Vec<ContactPoint>, start: usize, depth: Real, max_dist: Real) {
    let deepest = out[start..]
        .iter()
        .map(|c| c.separation)
        .fold(Real::INFINITY, Real::min);
    let lift = depth - deepest;
    if !(lift > 0.0) {
        return;
    }
    let mut i = start;
    while i < out.len() {
        let c = &mut out[i];
        c.separation += lift;
        c.point_b = c.point_a + c.normal * c.separation;
        if c.separation > max_dist {
            out.remove(i);
        } else {
            i += 1;
        }
    }
}

/// Where a manifold is taken from.
enum Axis {
    /// Along this contact's normal, raised to the separation bound if any.
    Along(ContactPoint, Option<Real>),
    /// At this edge pair, along its axis.
    Edge(EdgeAxis),
}

/// An edge of A and an edge of B with the unit axis between them, from A
/// toward B, and the pair's separation along it.
struct EdgeAxis {
    normal: Vec3,
    separation: Real,
    a: (Vec3, Vec3),
    b: (Vec3, Vec3),
}

/// The axis a polytope pair's manifold is taken along, from the supporting
/// features of A along the witness normal and of B against it. Each face
/// normal and edge-pair axis of the features bounds the separation from
/// below; the bound is the largest of them and the witness's. The face,
/// A's unless B's is better by more than [`FACE_TIE`] of the smaller shape,
/// gives the normal when it reaches the bound within that margin; else an
/// edge pair that beats the witness by more than the margin gives an edge
/// contact; else the witness stays. Edge pairs count only when their edges
/// lie on the shapes' supports along their axis, within the margin. Other
/// pairs keep the witness unbounded.
fn separating_axis(a: &Convex, b: &Convex, witness: ContactPoint) -> Axis {
    let n = witness.normal;
    let (fa, fb) = (a.feature(n), b.feature(-n));
    if a.curved() || b.curved() || fa.len() < 3 || fb.len() < 3 {
        return Axis::Along(witness, None);
    }
    let separation = |m: Vec3| separation_along(a, b, m);
    let (face_a, face_b) = (polygon_normal(&fa, n), -polygon_normal(&fb, -n));
    let (sep_a, sep_b) = (separation(face_a), separation(face_b));
    let tolerance = FACE_TIE * a.scale().min(b.scale());
    let (normal, separation) = if sep_b > sep_a + tolerance {
        (face_b, sep_b)
    } else {
        (face_a, sep_a)
    };
    let floor = separation.max(witness.separation);
    let edge = edge_bound(a, b, &fa, &fb, n, floor, tolerance);
    let bound = (edge.as_ref())
        .map_or(separation, |e| e.separation.max(separation))
        .max(witness.separation);
    if separation >= bound - tolerance {
        let face = ContactPoint {
            point_a: witness.point_a,
            point_b: witness.point_a + normal * separation,
            normal,
            separation,
        };
        return Axis::Along(face, Some(bound));
    }
    match edge {
        Some(edge) if edge.separation > witness.separation + tolerance => Axis::Edge(edge),
        _ => Axis::Along(witness, Some(bound)),
    }
}

/// Separation of the rounded shapes along unit `m`, from A toward B.
fn separation_along(a: &Convex, b: &Convex, m: Vec3) -> Real {
    -(a.core.support(m) - b.core.support(-m)).dot(m) - a.radius - b.radius
}

/// The edge pair of the feature loops `fa` of A and `fb` of B whose axis,
/// in the orientation that separates better, separates the pair best and
/// better than `floor`, among the pairs whose edges lie within `tolerance`
/// of the shapes' supports along that axis.
fn edge_bound(
    a: &Convex,
    b: &Convex,
    fa: &[Vec3],
    fb: &[Vec3],
    n: Vec3,
    floor: Real,
    tolerance: Real,
) -> Option<EdgeAxis> {
    let mut best: Option<EdgeAxis> = None;
    let edges_b = feature_edges(fb, -n);
    let reach = |feature: &[Vec3], m: Vec3| {
        (feature.iter())
            .map(|v| v.dot(m))
            .fold(Real::NEG_INFINITY, Real::max)
    };
    for ea in feature_edges(fa, n) {
        for &eb in &edges_b {
            let Some(axis) = edge_axis(ea, eb) else {
                continue;
            };
            let (qa, qb) = closest_segments(ea, eb);
            for normal in [axis, -axis] {
                let least = best.as_ref().map_or(floor, |e| e.separation);
                let gap = (qb - qa).dot(normal) - a.radius - b.radius;
                let beyond =
                    (reach(fa, normal) - qa.dot(normal)).max(qb.dot(normal) + reach(fb, -normal));
                if gap <= least || beyond > tolerance {
                    continue;
                }
                let separation = separation_along(a, b, normal);
                if gap - separation > tolerance || separation <= least {
                    continue;
                }
                best = Some(EdgeAxis {
                    normal,
                    separation,
                    a: ea,
                    b: eb,
                });
            }
        }
    }
    best
}

/// Edges of a feature loop: all of them up to [`FEATURE_EDGES`], else that
/// many reaching farthest along `toward`.
fn feature_edges(feature: &[Vec3], toward: Vec3) -> Vec<(Vec3, Vec3)> {
    let k = feature.len();
    let mut edges: Vec<(Vec3, Vec3)> = (0..k).map(|i| (feature[i], feature[(i + 1) % k])).collect();
    if edges.len() > FEATURE_EDGES {
        let reach = |e: &(Vec3, Vec3)| e.0.dot(toward).max(e.1.dot(toward));
        edges.sort_by(|x, y| reach(y).total_cmp(&reach(x)));
        edges.truncate(FEATURE_EDGES);
    }
    edges
}

/// Unit axis across two edges: their cross product without its part along
/// the edges' mean direction, or, when the sine between the edges is below
/// [`EDGE_CROSS_FLOOR`], the offset between their closest points without
/// its part along edge `a`. None when that vanishes.
fn edge_axis(a: (Vec3, Vec3), b: (Vec3, Vec3)) -> Option<Vec3> {
    let (da, db) = (
        (a.1 - a.0).normalize_or_zero(),
        (b.1 - b.0).normalize_or_zero(),
    );
    if da == Vec3::ZERO || db == Vec3::ZERO {
        return None;
    }
    let cross = da.cross(db);
    let axis = if cross.length() > EDGE_CROSS_FLOOR {
        let mean = (da + db * da.dot(db).signum()).normalize_or_zero();
        cross - mean * cross.dot(mean)
    } else {
        let (qa, qb) = closest_segments(a, b);
        let offset = qb - qa;
        offset - da * offset.dot(da)
    };
    let axis = axis.normalize_or_zero();
    (axis.is_finite() && axis != Vec3::ZERO).then_some(axis)
}

/// Closest points of segments `a` and `b`, the one on `a` first.
fn closest_segments(a: (Vec3, Vec3), b: (Vec3, Vec3)) -> (Vec3, Vec3) {
    let (d1, d2, r) = (a.1 - a.0, b.1 - b.0, a.0 - b.0);
    let (aa, ee, f) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
    if !(aa > 0.0) && !(ee > 0.0) {
        return (a.0, b.0);
    }
    let (s, t) = if !(aa > 0.0) {
        (0.0, (f / ee).clamp(0.0, 1.0))
    } else if !(ee > 0.0) {
        ((-d1.dot(r) / aa).clamp(0.0, 1.0), 0.0)
    } else {
        let (c, bb) = (d1.dot(r), d1.dot(d2));
        let across = d1.cross(d2);
        let denominator = across.dot(across);
        let s = if denominator > 0.0 {
            (d2.cross(r).dot(across) / denominator).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let t = (bb * s + f) / ee;
        if t < 0.0 {
            ((-c / aa).clamp(0.0, 1.0), 0.0)
        } else if t > 1.0 {
            (((bb - c) / aa).clamp(0.0, 1.0), 1.0)
        } else {
            (s, t)
        }
    };
    (a.0 + d1 * s, b.0 + d2 * t)
}

/// Contact of an edge pair along its axis: the closest points of the edges
/// at the pair's separation, and at each end of the edges' overlap the
/// vertex of the edge ending there with its gap to the other shape along
/// the axis.
fn edge_points(
    a: &Convex,
    b: &Convex,
    edge: &EdgeAxis,
    max_dist: Real,
    out: &mut Vec<ContactPoint>,
) {
    let n = edge.normal;
    let mut push = |point_a: Vec3, separation: Real| {
        if separation <= max_dist {
            out.push(ContactPoint {
                point_a,
                point_b: point_a + n * separation,
                normal: n,
                separation,
            });
        }
    };
    let (qa, _) = closest_segments(edge.a, edge.b);
    push(qa, edge.separation);
    let (a0, a1) = edge.a;
    let length = (a1 - a0).length();
    let axis = (a1 - a0) / length;
    let along = |p: Vec3| (p - a0).dot(axis);
    let (b_low, b_high) = if along(edge.b.0) <= along(edge.b.1) {
        edge.b
    } else {
        (edge.b.1, edge.b.0)
    };
    if !(along(b_high).min(length) > along(b_low).max(0.0)) {
        return;
    }
    let ends = [
        (a0, b_low, along(b_low) <= 0.0),
        (a1, b_high, along(b_high) >= length),
    ];
    for (vertex_a, vertex_b, on_a) in ends {
        let end = if on_a {
            entry_along(b, vertex_a, n).map(|t| (vertex_a, t))
        } else {
            entry_along(a, vertex_b, -n).map(|t| (vertex_b - n * t, t))
        };
        if let Some((point_a, t)) = end {
            push(point_a, t.max(edge.separation));
        }
    }
}

/// Distance along unit `m` from `p` to where the line through it enters
/// the flat-faced core of `shape`, negative when `p` lies inside; none when
/// the line misses it or the shape has no known faces.
fn entry_along(shape: &Convex, p: Vec3, m: Vec3) -> Option<Real> {
    let faces = shape.face_normals();
    if faces.is_empty() {
        return None;
    }
    let (mut enter, mut leave) = (Real::NEG_INFINITY, Real::INFINITY);
    for f in faces {
        let room = (shape.core.support(f) - p).dot(f);
        let rate = f.dot(m);
        if rate == 0.0 {
            if room < 0.0 {
                return None;
            }
        } else if rate < 0.0 {
            enter = enter.max(room / rate);
        } else {
            leave = leave.min(room / rate);
        }
    }
    (enter <= leave && enter.is_finite()).then_some(enter)
}

/// The clipped feature contacts of a pair already known to touch at
/// `witness`, with the incident shape's deepest point along `n` measured
/// against the reference face like any clipped point. The witness joins
/// them when clipping finds nothing, or when it is deeper and the clipping
/// is not exact: the features are segments or curved approximations, or
/// the reference face separates the pair by less than the witness normal
/// does, beyond [`FACE_TIE`] of the smaller shape. Beside the ends of a round
/// side the witness takes only the depth by which it exceeds theirs together.
fn feature_points(
    a: &Convex,
    b: &Convex,
    mut witness: ContactPoint,
    max_dist: Real,
    out: &mut Vec<ContactPoint>,
) {
    let start = out.len();
    let n = witness.normal;
    let fa = a.feature(n);
    let fb = b.feature(-n);
    let radii = (a.radius, b.radius);
    let mut exact = false;
    let mut held = 0.0;
    match (fa.len(), fb.len()) {
        (2, 2) => {
            let bend = a.side_radius() + b.side_radius();
            if bend > 0.0 {
                let lowest = round_side_ends((a, &fa), (b, &fb), n, bend, max_dist, out);
                let deepest = witness.separation;
                held = (out[start..].iter())
                    .map(|c| (-c.separation).max(0.0))
                    .sum::<Real>();
                if held > 0.0 {
                    let left = witness.separation + held;
                    witness.separation = left.min(0.0);
                    exact = left >= 0.0;
                }
                match lowest {
                    Some(place) => witness.point_a = place.shared(n, witness.separation),
                    None => witness.point_a += n * (0.5 * (deepest - witness.separation)),
                }
                witness.point_b = witness.point_a + n * witness.separation;
            } else {
                parallel_segments(&fa, &fb, n, radii, max_dist, out);
            }
        }
        (na, nb) if (na >= 3 && nb >= 2) || (nb >= 3 && na >= 2) => {
            let normal_a = polygon_normal(&fa, n);
            let normal_b = polygon_normal(&fb, -n);
            let a_reference = if na >= 3 && nb >= 3 {
                normal_a.dot(n) >= -normal_b.dot(n) - 1e-6
            } else {
                na >= 3
            };
            let reference = if a_reference {
                let deepest = [b.core.support(-n)];
                clip_against(&fb, &fa, normal_a, n, radii, max_dist, false, out);
                clip_against(&deepest, &fa, normal_a, n, radii, max_dist, false, out);
                normal_a
            } else {
                let deepest = [a.core.support(n)];
                clip_against(&fa, &fb, normal_b, n, radii, max_dist, true, out);
                clip_against(&deepest, &fb, normal_b, n, radii, max_dist, true, out);
                -normal_b
            };
            let tie = FACE_TIE * a.scale().min(b.scale());
            exact = na >= 3
                && nb >= 3
                && !a.curved()
                && !b.curved()
                && separation_along(a, b, reference) >= witness.separation - tie;
        }
        _ => {}
    }
    let tolerance = 1e-9 * a.scale().max(b.scale());
    let deepest = out[start..]
        .iter()
        .map(|c| c.separation)
        .fold(Real::INFINITY, Real::min);
    if out.len() == start || (!exact && (held > 0.0 || witness.separation < deepest - tolerance)) {
        out.push(witness);
    }
}

/// Clip `incident` to the prism of `reference` along `n` and measure each
/// survivor's separation to the reference plane along `n`. `incident_is_a`
/// tells which shape the incident polygon belongs to.
#[allow(clippy::too_many_arguments)]
fn clip_against(
    incident: &[Vec3],
    reference: &[Vec3],
    reference_normal: Vec3,
    n: Vec3,
    radii: (Real, Real),
    max_dist: Real,
    incident_is_a: bool,
    out: &mut Vec<ContactPoint>,
) {
    let along = n.dot(reference_normal);
    if along.abs() < 1e-6 {
        return;
    }
    let origin = reference[0];
    for q in clip_to_prism(incident, reference, n) {
        let t = (q - origin).dot(reference_normal) / along;
        let (core_a, gap) = if incident_is_a {
            (q, -t)
        } else {
            (q - n * t, t)
        };
        let separation = gap - radii.0 - radii.1;
        if separation <= max_dist {
            let point_a = core_a + n * radii.0;
            out.push(ContactPoint {
                point_a,
                point_b: point_a + n * separation,
                normal: n,
                separation,
            });
        }
    }
}

/// Part of `subject` inside the prism swept by `clip` along `n`.
fn clip_to_prism(subject: &[Vec3], clip: &[Vec3], n: Vec3) -> Vec<Vec3> {
    let centre = clip.iter().copied().sum::<Vec3>() / clip.len() as Real;
    let size = clip
        .iter()
        .map(|p| (*p - centre).length())
        .fold(0.0, Real::max);
    let tolerance = 1e-12 * size;
    let mut poly = subject.to_vec();
    for i in 0..clip.len() {
        let p = clip[i];
        let q = clip[(i + 1) % clip.len()];
        let mut side = (q - p).cross(n).normalize_or_zero();
        if side == Vec3::ZERO {
            continue;
        }
        if (centre - p).dot(side) < 0.0 {
            side = -side;
        }
        poly = if poly.len() == 2 {
            clip_segment(&poly, p, side, tolerance)
        } else {
            clip_polygon(&poly, p, side, tolerance)
        };
        if poly.is_empty() {
            break;
        }
    }
    poly
}

/// Where the segment from `a` to `b`, at the signed distances `da` and `db` from a
/// plane, meets the plane, or its end nearer to the plane when both lie on one side.
fn plane_crossing(a: Vec3, b: Vec3, da: Real, db: Real) -> Vec3 {
    a + (b - a) * (da / (da - db)).clamp(0.0, 1.0)
}

fn clip_segment(seg: &[Vec3], p: Vec3, side: Vec3, tolerance: Real) -> Vec<Vec3> {
    let (a, b) = (seg[0], seg[1]);
    let (da, db) = ((a - p).dot(side), (b - p).dot(side));
    match (da >= -tolerance, db >= -tolerance) {
        (true, true) => vec![a, b],
        (false, false) => Vec::new(),
        (true, false) => vec![a, plane_crossing(a, b, da, db)],
        (false, true) => vec![plane_crossing(a, b, da, db), b],
    }
}

fn clip_polygon(poly: &[Vec3], p: Vec3, side: Vec3, tolerance: Real) -> Vec<Vec3> {
    let mut out = Vec::with_capacity(poly.len() + 1);
    let mut prev = poly[poly.len() - 1];
    let mut prev_d = (prev - p).dot(side);
    for &cur in poly {
        let cur_d = (cur - p).dot(side);
        if cur_d >= -tolerance {
            if prev_d < -tolerance {
                out.push(plane_crossing(prev, cur, prev_d, cur_d));
            }
            out.push(cur);
        } else if prev_d >= -tolerance {
            out.push(plane_crossing(prev, cur, prev_d, cur_d));
        }
        prev = cur;
        prev_d = cur_d;
    }
    out
}

/// Unit normal of a planar loop, oriented toward `toward`.
fn polygon_normal(points: &[Vec3], toward: Vec3) -> Vec3 {
    let mut sum = Vec3::ZERO;
    for i in 0..points.len() {
        let (p, q) = (points[i], points[(i + 1) % points.len()]);
        sum += (p - points[0]).cross(q - points[0]);
    }
    let normal = sum.normalize_or_zero();
    if normal == Vec3::ZERO {
        return toward;
    }
    if normal.dot(toward) < 0.0 {
        -normal
    } else {
        normal
    }
}

/// Way along `n` from `w` to where the ball of radius `r` about the origin ends, or the circle
/// when both vectors lie in one plane. `None` where the line misses it.
fn leave_round(w: Vec3, n: Vec3, r: Real) -> Option<(Real, Real)> {
    leave_quadric(n.length_squared(), w.dot(n), w.length_squared() - r * r)
}

/// The place where `square * t^2 + 2 * along * t + over` rises through zero, and the way it
/// was below zero before.
fn leave_quadric(square: Real, along: Real, over: Real) -> Option<(Real, Real)> {
    if !(square > 0.0) {
        return None;
    }
    let root = (along * along - square * over).sqrt();
    let way = if along > 0.0 {
        -over / (along + root)
    } else {
        (root - along) / square
    };
    way.is_finite().then_some((way, 2.0 * root / square))
}

/// Surface of a round body met along a direction: the way to it, how far that place lies past
/// a flat cap, along the axis, and how far the body reaches back from it.
#[derive(Clone, Copy)]
struct RoundExit {
    way: Real,
    past: Vec3,
    room: Real,
}

/// The surface of a round body along unit `n` from `p`. The body is a cone, a cylinder with rounded edges, or the
/// straight `line` grown by the shape's radius; without a radius it ends at `p`. `None`
/// where the way misses it.
fn round_exit(shape: &Convex, line: &[Vec3], p: Vec3, n: Vec3) -> Option<RoundExit> {
    let flush = |way, room| RoundExit {
        way,
        past: Vec3::ZERO,
        room,
    };
    let mut taper = 0.0;
    let (centre, axis, half, rim) = match shape.core {
        Core::Shape(Placed {
            geom:
                ShapeGeometry::Cone {
                    radius,
                    half_height,
                },
            xf,
            ..
        }) => {
            taper = 0.5 * radius / half_height;
            (xf.position, xf.rotation * Vec3::Y, half_height, 0.0)
        }
        Core::Shape(Placed {
            geom:
                ShapeGeometry::Cylinder {
                    radius,
                    half_height,
                },
            xf,
            ..
        }) => (xf.position, xf.rotation * Vec3::Y, half_height, radius),
        _ if shape.radius > 0.0 => {
            let (middle, along) = (0.5 * (line[0] + line[1]), line[1] - line[0]);
            let length = along.length();
            (middle, along / length, 0.5 * length, 0.0)
        }
        _ => return Some(flush(0.0, 0.0)),
    };
    let w = p - centre;
    let (height, rise) = (w.dot(axis), n.dot(axis));
    let (out, aside) = (w - axis * height, n - axis * rise);
    if taper > 0.0 && (half - height).max(out.length()) <= 1e-9 * half {
        return Some(flush(0.0, 0.0));
    }
    let (mut way, through) = if taper > 0.0 {
        let (room, square) = (half - height, taper * taper);
        leave_quadric(
            aside.length_squared() - square * rise * rise,
            out.dot(aside) + square * room * rise,
            out.length_squared() - square * room * room,
        )?
    } else {
        leave_round(out, aside, rim + shape.radius)?
    };
    let past = height + way * rise;
    let over = (past.abs() - half).max(0.0);
    let inner = past.clamp(-half, half);
    let room = if shape.radius > 0.0 {
        shape.radius
    } else if rise == 0.0 {
        through
    } else {
        through.min((inner + half.copysign(rise)) / rise)
    };
    if over == 0.0 {
        return Some(flush(way, room));
    }
    let end = half.copysign(past);
    if shape.radius > 0.0 {
        for _ in 0..if rim > 0.0 { 4 } else { 1 } {
            let there = w + n * way;
            let out = (there - axis * there.dot(axis)).normalize_or_zero();
            way = leave_round(w - axis * end - out * rim, n, shape.radius)?.0;
        }
        return Some(flush(way, room));
    }
    Some(RoundExit {
        way,
        past: axis * over.copysign(past),
        room,
    })
}

/// A place along two round sides: both surfaces there, the step back from a flat cap that it
/// would pass, and how far each body reaches back from its surface along the normal.
#[derive(Clone, Copy)]
struct SideEnd {
    point_a: Vec3,
    point_b: Vec3,
    back: Real,
    rooms: [Real; 2],
}

impl SideEnd {
    /// The point of the first shape for a contact here that carries only `separation`: both
    /// surfaces draw back alike, neither farther than its body reaches.
    fn shared(&self, n: Vec3, separation: Real) -> Vec3 {
        let way = separation - (self.point_b - self.point_a).dot(n);
        let [room_a, room_b] = self.rooms;
        let least = way - room_b;
        let half = 0.5 * way;
        let drawn = 0.5 * (half.max(least).min(room_a) + half.min(room_a).max(least));
        self.point_a - n * drawn
    }
}

/// Where in `0..=length` the gap `rise * t + |aside + turn * t|^2 / 2r` between two round sides
/// is least, for a radius `r` that grows from the first number of `round` at the rate of the
/// second; the middle when it is the same everywhere.
fn lowest_side(
    rise: Real,
    aside: Vec3,
    turn: Vec3,
    (round, growth): (Real, Real),
    length: Real,
) -> Real {
    let bend = 2.0 * rise * growth + turn.length_squared();
    let start = 2.0 * round * (rise * round + aside.dot(turn)) - growth * aside.length_squared();
    if start == 0.0 {
        return if bend > 0.0 || growth != 0.0 {
            0.0
        } else {
            0.5 * length
        };
    }
    if !(bend > 0.0) {
        return if start > 0.0 { 0.0 } else { length };
    }
    let first = round * bend;
    let root = (first * first - growth * bend * start).max(0.0).sqrt();
    (-start / (first + root)).clamp(0.0, length)
}

/// Ends of the overlap of two segments lying on round sides, or one on a round side and
/// one straight, each read on both surfaces along `n`. Its place between the segments
/// shares the sideways way by the radii, and moves inwards from a flat cap that it would
/// pass. Places on both segments are matched along their mean direction across `n`. `bend`
/// is the sum of the side radii. Returns the place where the sides come nearest along `n`.
fn round_side_ends(
    (a, fa): (&Convex, &[Vec3]),
    (b, fb): (&Convex, &[Vec3]),
    n: Vec3,
    bend: Real,
    max_dist: Real,
    out: &mut Vec<ContactPoint>,
) -> Option<SideEnd> {
    let (a0, b0) = (fa[0], fb[0]);
    let (da, db) = (fa[1] - a0, fb[1] - b0);
    let across = |v: Vec3| v - n * v.dot(n);
    let [flat_a, flat_b] = [da, db].map(|v| across(v).normalize_or_zero());
    let way = flat_a + flat_b * flat_a.dot(flat_b).signum();
    let (step_a, step_b) = (da.dot(way), db.dot(way));
    if !(step_a.abs() > 0.0 && step_b.abs() > 0.0) {
        return None;
    }
    let (first, slope) = ((a0 - b0).dot(way) / step_b, step_a / step_b);
    let (start, change) = (b0 + db * first - a0, db * slope - da);
    let (start_aside, turn) = (across(start), across(change));
    let (mut lo, mut hi) = (0.0, 1.0);
    if slope != 0.0 {
        let (t0, t1) = (-first / slope, (1.0 - first) / slope);
        lo = t0.min(t1).max(lo);
        hi = t0.max(t1).min(hi);
    }
    if !(hi - lo > 1e-9) {
        return None;
    }
    let reach = a.radius + b.radius + bend;
    let pace = da + turn * ((a.radius + a.side_radius()) / reach);
    let read = |t: Real| {
        let qa = a0 + da * t;
        let offset = b0 + db * (first + slope * t).clamp(0.0, 1.0) - qa;
        let (round_a, round_b) = (a.radius_beside(qa), b.radius_beside(qa + offset));
        let round = round_a + round_b;
        let share = if round > 0.0 { round_a / round } else { 0.5 };
        let on_a = qa + across(offset) * share;
        let on_b = qa + offset - across(offset) * (1.0 - share);
        let exits = [round_exit(a, fa, on_a, n)?, round_exit(b, fb, on_b, -n)?];
        let [back_a, back_b] = exits
            .map(|exit| exit.past)
            .map(|past| match past == Vec3::ZERO {
                true => 0.0,
                false => past.length_squared() / pace.dot(past),
            });
        let back = if back_a.abs() > back_b.abs() {
            back_a
        } else {
            back_b
        };
        let [way_a, way_b] = exits.map(|exit| exit.way);
        Some(SideEnd {
            point_a: on_a + n * way_a,
            point_b: on_b - n * way_b,
            back,
            rooms: exits.map(|exit| exit.room),
        })
    };
    let settle = |mut t: Real| {
        let mut place = read(t)?;
        for _ in 0..4 {
            if place.back == 0.0 {
                break;
            }
            t = (t - place.back).clamp(lo, hi);
            place = read(t)?;
        }
        Some(place)
    };
    for t in [lo, hi] {
        let Some(SideEnd {
            point_a, point_b, ..
        }) = settle(t)
        else {
            continue;
        };
        let separation = (point_b - point_a).dot(n);
        if separation <= max_dist {
            out.push(ContactPoint {
                point_a,
                point_b: point_a + n * separation,
                normal: n,
                separation,
            });
        }
    }
    let round_at =
        |t: Real| a.radius_beside(a0 + da * t) + b.radius_beside(b0 + db * (first + slope * t));
    let round = round_at(lo);
    let growth = (round_at(hi) - round) / (hi - lo);
    let aside = start_aside + turn * lo;
    let lowest = lowest_side(change.dot(n), aside, turn, (round, growth), hi - lo);
    settle(lo + lowest)
}

/// Two points spanning the overlap of near-parallel segments, each kept
/// only where the segments pass within reach of each other and separated
/// along `n` by the gap between the spheres swept along them.
fn parallel_segments(
    fa: &[Vec3],
    fb: &[Vec3],
    n: Vec3,
    radii: (Real, Real),
    max_dist: Real,
    out: &mut Vec<ContactPoint>,
) {
    let (a0, a1, b0, b1) = (fa[0], fa[1], fb[0], fb[1]);
    let (da, db) = (a1 - a0, b1 - b0);
    let (la, lb) = (da.length(), db.length());
    if !(la > 0.0 && lb > 0.0) || da.cross(db).length() > 0.02 * la * lb {
        return;
    }
    let axis = da / la;
    let across = |v: Vec3| v - n * v.dot(n);
    let (flat_a, flat_b) = (across(axis), across(db));
    let (wide_a, wide_b) = (flat_a.length_squared(), flat_b.length_squared());
    if !(wide_a > 0.0 && wide_b > 0.0) {
        return;
    }
    let [t0, t1] = [b0, b1].map(|p| (p - a0).dot(flat_a) / wide_a);
    let lo = t0.min(t1).max(0.0);
    let hi = t0.max(t1).min(la);
    if hi - lo <= 1e-9 * la {
        return;
    }
    for t in [lo, hi] {
        let qa = a0 + axis * t;
        let s = ((qa - b0).dot(flat_b) / wide_b).clamp(0.0, 1.0);
        let qb = b0 + db * s;
        let offset = qb - qa;
        let along = offset.dot(n);
        let lateral = (offset - n * along).length();
        let reach = radii.0 + radii.1;
        if lateral > reach + 1e-9 * la {
            continue;
        }
        let separation = along - (reach * reach - lateral * lateral).max(0.0).sqrt();
        if separation <= max_dist {
            let point_a = qa + n * radii.0;
            out.push(ContactPoint {
                point_a,
                point_b: point_a + n * separation,
                normal: n,
                separation,
            });
        }
    }
}

/// Of repeated points of a pair in `out[start..]`, whose smaller shape has the extent `size`, keep
/// the deepest, and of the rest at most [`MAX_MANIFOLD_POINTS`] spanning the widest area around
/// the deepest.
pub fn reduce_points(out: &mut Vec<ContactPoint>, start: usize, size: Real) {
    let near = (COPY * size).powi(2);
    let mut i = start + 1;
    while i < out.len() {
        let c = out[i];
        let copied = out[start..i].iter().position(|k| {
            (k.midpoint() - c.midpoint()).length_squared() <= near
                && k.normal.dot(c.normal) >= 1.0 - COPY_TURN
        });
        if let Some(k) = copied {
            if c.separation < out[start + k].separation {
                out[start + k] = c;
            }
            out.remove(i);
        } else {
            i += 1;
        }
    }
    if out.len() - start <= MAX_MANIFOLD_POINTS {
        return;
    }
    let points: Vec<Vec3> = out[start..].iter().map(ContactPoint::midpoint).collect();
    let depths: Vec<Real> = out[start..].iter().map(|c| -c.separation).collect();
    let deepest = depths
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.total_cmp(y.1))
        .map_or(0, |(i, _)| i);
    let normal = out[start + deepest].normal;
    let centroid = points.iter().copied().sum::<Vec3>() / points.len() as Real;
    let spread = points
        .iter()
        .map(|p| (*p - centroid).length())
        .fold(0.0, Real::max);
    let keep = spread_indices(&points, &depths, normal, MAX_MANIFOLD_POINTS, 1e-3 * spread);
    let kept: Vec<ContactPoint> = keep.iter().map(|&i| out[start + i]).collect();
    out.truncate(start);
    out.extend(kept);
}

/// Contacts between `a` and the half-space `normal · (x − point) ≤ 0`.
pub fn plane_manifold(
    a: &Convex,
    point: Vec3,
    normal: Vec3,
    max_dist: Real,
    out: &mut Vec<ContactPoint>,
) {
    let n = -normal;
    let start = out.len();
    let contact = |q: Vec3| {
        let separation = (q - point).dot(normal) - a.radius;
        let point_a = q + n * a.radius;
        ContactPoint {
            point_a,
            point_b: point_a + n * separation,
            normal: n,
            separation,
        }
    };
    let witness = contact(a.core.support(n));
    if witness.separation > max_dist {
        return;
    }
    out.extend(
        a.feature(n)
            .into_iter()
            .map(contact)
            .filter(|c| c.separation <= max_dist),
    );
    let deepest = out[start..]
        .iter()
        .map(|c| c.separation)
        .fold(Real::INFINITY, Real::min);
    if witness.separation < deepest - 1e-9 * a.scale() {
        out.push(witness);
    }
    reduce_points(out, start, a.scale());
}

/// Contacts between `a` and the front of triangle `tri`, whose outward
/// side follows its winding. Bit `k` of `active_edges` marks edge
/// `(tri[k], tri[k+1])` and bit `3 + k` vertex `tri[k]` as features that
/// may push along their own direction;
/// contacts on inactive edges, vertices and the face take the face normal,
/// measured at the shape's deepest point when that lies over the triangle
/// and along the closest points otherwise. Points are appended unreduced.
pub fn triangle_manifold(
    a: &Convex,
    tri: [Vec3; 3],
    active_edges: u8,
    max_dist: Real,
    out: &mut Vec<ContactPoint>,
) {
    let raw = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
    let len = raw.length();
    if !(len > 0.0) {
        return;
    }
    let face = raw / len;
    if (a.surface_support(-face) - tri[0]).dot(face) > max_dist
        || (a.surface_support(face) - tri[0]).dot(face) < 0.0
    {
        return;
    }
    let t = Convex::triangle(tri);
    let Some(mut contact) = closest_contact(a, &t, max_dist) else {
        return;
    };
    if !touches_active(&tri, contact.point_b, active_edges) {
        let core = a.core.support(-face);
        let height = (core - tri[0]).dot(face);
        let (point_a, separation) = if over_triangle(&tri, core - face * height, face, len) {
            (core - face * a.radius, height - a.radius)
        } else if contact.normal.dot(face) < 0.0 {
            (
                contact.point_a,
                (contact.point_b - contact.point_a).dot(-face),
            )
        } else {
            return;
        };
        if separation > max_dist {
            return;
        }
        contact = ContactPoint {
            point_a,
            point_b: point_a - face * separation,
            normal: -face,
            separation,
        };
    }
    if contact.normal.dot(face) > 0.0 {
        return;
    }
    feature_points(a, &t, contact, max_dist, out);
}

/// Contact of point `p` with the front of triangle `tri` when `p` lies over
/// the triangle, at most `max_dist` in front of its plane and `depth`
/// behind it. The normal points from the point toward the triangle.
#[must_use]
pub fn point_triangle_contact(
    p: Vec3,
    tri: &[Vec3; 3],
    max_dist: Real,
    depth: Real,
) -> Option<ContactPoint> {
    let raw = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
    let len = raw.length();
    if !(len > 0.0) {
        return None;
    }
    let n = raw / len;
    let separation = (p - tri[0]).dot(n);
    if !(separation <= max_dist && separation >= -depth) {
        return None;
    }
    let foot = p - n * separation;
    if !over_triangle(tri, foot, n, len) {
        return None;
    }
    Some(ContactPoint {
        point_a: p,
        point_b: foot,
        normal: -n,
        separation,
    })
}

/// Whether `p`, in the plane of `tri` with unit normal `n` and doubled
/// area `area2`, lies inside the triangle or on its border.
fn over_triangle(tri: &[Vec3; 3], p: Vec3, n: Vec3, area2: Real) -> bool {
    (0..3).all(|k| (tri[(k + 1) % 3] - tri[k]).cross(p - tri[k]).dot(n) >= -1e-12 * area2)
}

/// Contacts between `a` and a signed-distance field: the shape's surface
/// samples, plus the point found by descending the field over the
/// supporting features of the shape. The normal points into the field.
pub fn sdf_manifold(
    a: &Convex,
    distance: &dyn Fn(Vec3) -> Real,
    gradient: &dyn Fn(Vec3) -> Vec3,
    max_dist: Real,
    out: &mut Vec<ContactPoint>,
) {
    let start = out.len();
    let (mut samples, radius) = a.surface_samples();
    let first = samples
        .iter()
        .copied()
        .min_by(|p, q| distance(*p).total_cmp(&distance(*q)));
    if let Some(mut x) = first {
        for _ in 0..SDF_ITERS {
            let feature = a.feature(-gradient(x));
            let next = if feature.len() == 1 {
                feature[0]
            } else {
                descend_on_feature(&feature, x, distance, gradient)
            };
            if !(distance(next) < distance(x)) {
                break;
            }
            x = next;
        }
        samples.push(x);
    }
    for q in samples {
        let separation = distance(q) - radius;
        if !(separation <= max_dist) {
            continue;
        }
        let normal = -gradient(q);
        let point_a = q + normal * radius;
        out.push(ContactPoint {
            point_a,
            point_b: point_a + normal * separation,
            normal,
            separation,
        });
    }
    reduce_points(out, start, a.scale());
}

/// Deepest point of triangle `tri` in a signed-distance field, when it
/// lies within `max_dist` of the field's surface.
#[must_use]
pub fn sdf_triangle_contact(
    tri: [Vec3; 3],
    distance: &dyn Fn(Vec3) -> Real,
    gradient: &dyn Fn(Vec3) -> Vec3,
    max_dist: Real,
) -> Option<ContactPoint> {
    let centre = (tri[0] + tri[1] + tri[2]) / 3.0;
    let reach = tri
        .iter()
        .map(|p| (*p - centre).length())
        .fold(0.0, Real::max);
    if distance(centre) - reach > max_dist {
        return None;
    }
    let x = descend_on_feature(&tri, centre, distance, gradient);
    let separation = distance(x);
    if !(separation <= max_dist) {
        return None;
    }
    let normal = -gradient(x);
    Some(ContactPoint {
        point_a: x,
        point_b: x + normal * separation,
        normal,
        separation,
    })
}

/// Point of `feature` (a segment or convex polygon) where `distance` is
/// smallest, by projected descent with a halving step from `start`.
fn descend_on_feature(
    feature: &[Vec3],
    start: Vec3,
    distance: &dyn Fn(Vec3) -> Real,
    gradient: &dyn Fn(Vec3) -> Vec3,
) -> Vec3 {
    let size = feature
        .iter()
        .map(|p| (*p - feature[0]).length())
        .fold(0.0, Real::max);
    let mut x = closest_on_feature(feature, start);
    let mut dx = distance(x);
    let mut step = size;
    for _ in 0..SDF_ITERS {
        let g = gradient(x);
        let mut moved = false;
        while step > 1e-12 * size {
            let y = closest_on_feature(feature, x - g * step);
            let dy = distance(y);
            if dy < dx {
                (x, dx, moved) = (y, dy, true);
                step = (step * 2.0).min(size);
                break;
            }
            step *= 0.5;
        }
        if !moved {
            break;
        }
    }
    x
}

fn closest_on_segment(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if !(len2 > 0.0) {
        return a;
    }
    a + ab * ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
}

/// Point of a point, segment or convex polygon loop closest to `p`.
fn closest_on_feature(feature: &[Vec3], p: Vec3) -> Vec3 {
    let k = feature.len();
    match k {
        0 => p,
        1 => feature[0],
        2 => closest_on_segment(feature[0], feature[1], p),
        _ => {
            let normal = (0..k)
                .map(|i| feature[i].cross(feature[(i + 1) % k]))
                .sum::<Vec3>()
                .normalize_or_zero();
            let q = p - normal * (p - feature[0]).dot(normal);
            let inside = normal != Vec3::ZERO
                && (0..k).all(|i| {
                    (feature[(i + 1) % k] - feature[i])
                        .cross(q - feature[i])
                        .dot(normal)
                        >= 0.0
                });
            if inside {
                return q;
            }
            (0..k)
                .map(|i| closest_on_segment(feature[i], feature[(i + 1) % k], p))
                .min_by(|x, y| {
                    (*x - p)
                        .length_squared()
                        .total_cmp(&(*y - p).length_squared())
                })
                .unwrap_or(p)
        }
    }
}

fn touches_active(tri: &[Vec3; 3], p: Vec3, active: u8) -> bool {
    let (u, v, w) = bary_triangle(tri[0], tri[1], tri[2], p);
    let eps = 1e-6;
    let on = [w <= eps, u <= eps, v <= eps];
    if !on.contains(&true) {
        return true;
    }
    let vertex = [on[2] && on[0], on[0] && on[1], on[1] && on[2]];
    (0..3).any(|k| (on[k] && active & (1 << k) != 0) || (vertex[k] && active & (8 << k) != 0))
}

/// Whether the edge from `a` shared with a neighbour, whose outward normal
/// is `other_normal` and whose third vertex is `other_opposite`, bends the
/// surface outward by more than about five degrees.
#[must_use]
pub fn edge_is_active(normal: Vec3, a: Vec3, other_normal: Vec3, other_opposite: Vec3) -> bool {
    let bends_out = (other_opposite - a).dot(normal) < 0.0;
    bends_out && normal.dot(other_normal) < ACTIVE_EDGE_COS
}

/// Active-feature bits for every triangle of a mesh: bit `k` for edge
/// `k`, bit `3 + k` for vertex `k`. Open and non-manifold edges and their
/// vertices are active.
#[must_use]
pub fn mesh_active_edges(vertices: &[Vec3], indices: &[[u32; 3]]) -> Vec<u8> {
    let normal = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|i| vertices[i as usize]);
        (b - a).cross(c - a).normalize_or_zero()
    };
    let mut edges: HashMap<(u32, u32), Vec<(usize, usize)>> = HashMap::new();
    for (ti, t) in indices.iter().enumerate() {
        for k in 0..3 {
            let (p, q) = (t[k], t[(k + 1) % 3]);
            edges.entry((p.min(q), p.max(q))).or_default().push((ti, k));
        }
    }
    let mut bits = vec![0u8; indices.len()];
    let mut open = std::collections::HashSet::new();
    for (&(p, q), shared) in &edges {
        if shared.len() != 2 {
            open.extend([p, q]);
        }
    }
    for (ti, t) in indices.iter().enumerate() {
        for k in 0..3 {
            if open.contains(&t[k]) {
                bits[ti] |= 8 << k;
            }
        }
    }
    for shared in edges.values() {
        if shared.len() != 2 {
            for &(ti, k) in shared {
                bits[ti] |= 1 << k;
            }
            continue;
        }
        for (this, other) in [(shared[0], shared[1]), (shared[1], shared[0])] {
            let t = &indices[this.0];
            let o = &indices[other.0];
            let opposite = vertices[o[(other.1 + 2) % 3] as usize];
            if edge_is_active(normal(t), vertices[t[this.1] as usize], normal(o), opposite) {
                bits[this.0] |= 1 << this.1;
            }
        }
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::epa::epa_maps;
    use molla_math::Quat;
    use std::f64::consts::PI;

    fn convex(geom: ShapeGeometry, xf: Transform) -> Convex<'static> {
        Convex::new(geom, xf, &[], None)
    }

    /// Squares and segments that stick out of a clipping plane by about its tolerance: no
    /// clipped point leaves their span.
    #[test]
    fn clipping_stays_within_the_clipped_shape() {
        let tolerance = 1e-12;
        for inner in [0.9, 0.999, 1.0] {
            for outer in [1.0 + 1e-9, 1.001, 1.5, 1e6] {
                let y = [-tolerance * inner, -tolerance * outer];
                for (first, second) in [(y[0], y[1]), (y[1], y[0])] {
                    let square = [
                        Vec3::new(0.0, first, 0.0),
                        Vec3::new(1.0, second, 0.0),
                        Vec3::new(1.0, 1.0, 0.0),
                        Vec3::new(0.0, 1.0, 0.0),
                    ];
                    let clipped = clip_polygon(&square, Vec3::ZERO, Vec3::Y, tolerance);
                    let segment = clip_segment(&square[..2], Vec3::ZERO, Vec3::Y, tolerance);
                    assert!(clipped.len() >= 4 && segment.len() == 2);
                    for q in clipped.iter().chain(&segment) {
                        assert!((0.0..=1.0).contains(&q.x) && q.y <= 1.0, "{q:?}");
                    }
                }
            }
        }
    }

    /// Uniform numbers in [0, 1) from a fixed seed.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> Real {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as Real / (1u64 << 53) as Real
        }

        fn range(&mut self, lo: Real, hi: Real) -> Real {
            lo + (hi - lo) * self.next()
        }

        fn direction(&mut self) -> Vec3 {
            loop {
                let v = Vec3::new(
                    self.range(-1.0, 1.0),
                    self.range(-1.0, 1.0),
                    self.range(-1.0, 1.0),
                );
                if v.length() > 0.1 && v.length() <= 1.0 {
                    return v.normalize();
                }
            }
        }

        fn rotation(&mut self) -> Quat {
            let axis = self.direction();
            Quat::from_axis_angle(axis, self.range(0.0, std::f64::consts::TAU))
        }
    }

    /// A posed polytope as separating-axis candidates: world vertices, face
    /// normals and edge directions.
    struct Solid {
        points: Vec<Vec3>,
        faces: Vec<Vec3>,
        edges: Vec<Vec3>,
    }

    impl Solid {
        fn placed(polytope: &Polytope, xf: Transform) -> Self {
            let mut edges = Vec::new();
            for (_, ring) in &polytope.faces {
                for k in 0..ring.len() {
                    let (i, j) = (ring[k] as usize, ring[(k + 1) % ring.len()] as usize);
                    edges.push(xf.rotation * (polytope.vertices[j] - polytope.vertices[i]));
                }
            }
            Self {
                points: polytope
                    .vertices
                    .iter()
                    .map(|&p| xf.transform_point(p))
                    .collect(),
                faces: polytope
                    .faces
                    .iter()
                    .map(|(n, _)| xf.rotation * *n)
                    .collect(),
                edges,
            }
        }

        /// Penetration depth against `other` over every separating axis, and
        /// whether a face normal reaches it with each edge-pair axis more
        /// than `margin` deeper.
        fn depth(&self, other: &Self, margin: Real) -> (Real, bool) {
            let overlap = |axis: Vec3| {
                let d = axis.normalize();
                let span = |points: &[Vec3]| {
                    let along = points.iter().map(|p| p.dot(d));
                    along.fold((Real::INFINITY, Real::NEG_INFINITY), |(lo, hi), x| {
                        (lo.min(x), hi.max(x))
                    })
                };
                let ((la, ha), (lb, hb)) = (span(&self.points), span(&other.points));
                (ha - lb).min(hb - la)
            };
            let face = (self.faces.iter().chain(&other.faces))
                .map(|&f| overlap(f))
                .fold(Real::INFINITY, Real::min);
            let edge = (self.edges.iter())
                .flat_map(|u| other.edges.iter().map(move |v| u.cross(*v)))
                .filter(|c| c.length() > 1e-9)
                .map(overlap)
                .fold(Real::INFINITY, Real::min);
            (face.min(edge), face + margin < edge)
        }
    }

    /// A box or a hull of 6 to 15 points, 3 to 30 cm across each axis, with
    /// its vertices.
    fn random_polytope(rng: &mut Lcg) -> (ShapeGeometry, Vec<Vec3>) {
        if rng.next() < 0.5 {
            let half = Vec3::new(
                rng.range(0.03, 0.3),
                rng.range(0.03, 0.3),
                rng.range(0.03, 0.3),
            );
            let corners = (0..8)
                .map(|i| {
                    let s = |bit: usize| if i >> bit & 1 == 1 { 1.0 } else { -1.0 };
                    Vec3::new(s(0) * half.x, s(1) * half.y, s(2) * half.z)
                })
                .collect();
            (ShapeGeometry::Box { half_extents: half }, corners)
        } else {
            let stretch = Vec3::new(
                rng.range(0.05, 0.3),
                rng.range(0.05, 0.3),
                rng.range(0.05, 0.3),
            );
            let count = 6 + (rng.next() * 10.0) as usize;
            let points = (0..count).map(|_| rng.direction() * stretch).collect();
            (ShapeGeometry::ConvexHull { hull_id: 0 }, points)
        }
    }

    /// Look-ahead the manifold property tests pass, wide enough to keep the
    /// clipped points of an edge-edge contact as speculative points.
    const LOOK_AHEAD: Real = 0.02;

    /// Random box and hull pairs pushed 0.01 to 10 mm into each other along
    /// a random direction, and the same pairs 1 mm apart, in both orders.
    /// GJK reports every apart pose disjoint with a positive lower bound
    /// `v·w/|v|` that its distance matches, and every overlapping pose as an
    /// overlap; the manifold's deepest unreduced point is the exact
    /// separating-axis depth, and no point of an apart pose overlaps.
    #[test]
    fn shallow_polytope_overlaps_report_their_exact_depth() {
        let mut rng = Lcg(0x005e_ed0f_5a11);
        let (mut tested, mut wrong) = (0, Vec::new());
        for case in 0..2000 {
            let (geom_a, points_a) = random_polytope(&mut rng);
            let (geom_b, points_b) = random_polytope(&mut rng);
            let (poly_a, poly_b) = (Polytope::new(&points_a), Polytope::new(&points_b));
            let (rot_a, rot_b, toward) = (rng.rotation(), rng.rotation(), rng.direction());
            let target = rng.range(1e-5, 1e-2);
            let depth_at = |t: Real| {
                let xf_b = Transform::new(toward * t, rot_b);
                let sa = Solid::placed(&poly_a, Transform::new(Vec3::ZERO, rot_a));
                sa.depth(&Solid::placed(&poly_b, xf_b), 0.0).0
            };
            if !(depth_at(0.0) > 2.0 * target) {
                continue;
            }
            let bisect = |depth: Real| {
                let (mut near, mut far) = (0.0, 2.0);
                for _ in 0..200 {
                    let mid = 0.5 * (near + far);
                    if depth_at(mid) > depth {
                        near = mid;
                    } else {
                        far = mid;
                    }
                }
                (near, far)
            };
            let hull = |g: ShapeGeometry| matches!(g, ShapeGeometry::ConvexHull { .. });
            let (hulls_a, hulls_b) = (vec![points_a], vec![points_b]);
            let xf_a = Transform::new(Vec3::ZERO, rot_a);
            let a = Convex::new(geom_a, xf_a, &hulls_a, hull(geom_a).then_some(&poly_a));
            for (t, overlapping) in [(bisect(-1e-3).1, false), (bisect(target).0, true)] {
                let xf_b = Transform::new(toward * t, rot_b);
                let b = Convex::new(geom_b, xf_b, &hulls_b, hull(geom_b).then_some(&poly_b));
                let (depth, scale) = (depth_at(t), a.scale().max(b.scale()));
                for (x, y) in [(&a, &b), (&b, &a)] {
                    tested += 1;
                    let gjk = match gjk_maps(&x.core, &y.core) {
                        GjkResult::Disjoint(d) => {
                            let v = d.point_a - d.point_b;
                            let w = x.core.support(-v) - y.core.support(v);
                            let bound = v.dot(w) / v.length();
                            if bound > 0.0 && d.distance - bound <= 1e-9 * scale {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        GjkResult::Overlap(_) => Some(true),
                    };
                    let (raw, _) = raw_and_reduced(x, y, LOOK_AHEAD);
                    let found = deepest(&raw);
                    let exact = if overlapping {
                        (found - depth).abs() <= 1e-9 * scale
                    } else {
                        found < 0.0
                    };
                    if gjk != Some(overlapping) || !exact {
                        wrong.push((case, overlapping, gjk, depth, found));
                    }
                }
            }
        }
        assert!(tested >= 6000, "{tested}");
        assert!(wrong.is_empty(), "{} of {tested}: {wrong:?}", wrong.len());
    }

    /// Unreduced and reduced manifold of `a` against `b`, built as
    /// [`convex_manifold`] builds it.
    fn raw_and_reduced(
        a: &Convex,
        b: &Convex,
        max_dist: Real,
    ) -> (Vec<ContactPoint>, Vec<ContactPoint>) {
        let mut raw = Vec::new();
        if let Some(witness) = closest_contact(a, b, max_dist) {
            witness_points(a, b, witness, max_dist, &mut raw);
        }
        let mut reduced = raw.clone();
        reduce_points(&mut reduced, 0, a.scale().min(b.scale()));
        (raw, reduced)
    }

    /// Whether the incident shape's deepest point along `n` lies in the
    /// prism of the reference face that `feature_points` clips against.
    fn support_over_reference(a: &Convex, b: &Convex, n: Vec3) -> bool {
        let (fa, fb) = (a.feature(n), b.feature(-n));
        let (normal_a, normal_b) = (polygon_normal(&fa, n), polygon_normal(&fb, -n));
        let a_reference = if fa.len() >= 3 && fb.len() >= 3 {
            normal_a.dot(n) >= -normal_b.dot(n) - 1e-6
        } else {
            fa.len() >= 3
        };
        let (reference, deepest) = if a_reference {
            (fa, b.core.support(-n))
        } else {
            (fb, a.core.support(n))
        };
        !clip_to_prism(&[deepest], &reference, n).is_empty()
    }

    fn deepest(points: &[ContactPoint]) -> Real {
        -points
            .iter()
            .map(|c| c.separation)
            .fold(Real::INFINITY, Real::min)
    }

    /// Random box and hull pairs in both orders whose depth a face normal
    /// decides: the unreduced manifold reaches the exact separating-axis
    /// depth, and the reduction keeps its deepest point up to the depth
    /// tie `reduce_points` allows.
    #[test]
    fn face_separated_polytope_pairs_reach_their_exact_depth() {
        let mut rng = Lcg(0x005e_ed0f_face);
        let (mut tested, mut over, mut off, mut dropped) = (0, Vec::new(), Vec::new(), Vec::new());
        let mut reduced_away = 0;
        for case in 0..3000 {
            let (geom_a, points_a) = random_polytope(&mut rng);
            let (geom_b, points_b) = random_polytope(&mut rng);
            let (poly_a, poly_b) = (Polytope::new(&points_a), Polytope::new(&points_b));
            let reach = |points: &[Vec3]| points.iter().map(|p| p.length()).fold(0.0, Real::max);
            let xf_a = Transform::new(Vec3::ZERO, rng.rotation());
            let gap = rng.range(0.3, 0.95) * (reach(&points_a) + reach(&points_b));
            let xf_b = Transform::new(rng.direction() * gap, rng.rotation());
            let (hulls_a, hulls_b) = (vec![points_a], vec![points_b]);
            let hull = |g: ShapeGeometry| matches!(g, ShapeGeometry::ConvexHull { .. });
            let a = Convex::new(geom_a, xf_a, &hulls_a, hull(geom_a).then_some(&poly_a));
            let b = Convex::new(geom_b, xf_b, &hulls_b, hull(geom_b).then_some(&poly_b));
            let scale = a.scale().max(b.scale());
            let (sa, sb) = (Solid::placed(&poly_a, xf_a), Solid::placed(&poly_b, xf_b));
            let (depth, face) = sa.depth(&sb, 1e-6 * scale);
            if !face || depth < 1e-4 * scale {
                continue;
            }
            for (x, y) in [(&a, &b), (&b, &a)] {
                tested += 1;
                let (raw, reduced) = raw_and_reduced(x, y, LOOK_AHEAD);
                let found = deepest(&raw);
                if (found - depth).abs() > 1e-9 * scale {
                    let n = raw.first().map_or(Vec3::ZERO, |c| c.normal);
                    let entry = (case, depth, found);
                    if raw.is_empty() || support_over_reference(x, y, n) {
                        over.push(entry);
                    } else {
                        off.push(entry);
                    }
                }
                let mids: Vec<Vec3> = raw.iter().map(ContactPoint::midpoint).collect();
                let centre = mids.iter().copied().sum::<Vec3>() / mids.len().max(1) as Real;
                let spread = mids
                    .iter()
                    .map(|m| (*m - centre).length())
                    .fold(0.0, Real::max);
                let kept = deepest(&reduced);
                if kept < found - 1e-12 * scale {
                    reduced_away += 1;
                }
                if kept < found - 1e-3 * spread - 1e-12 * scale {
                    dropped.push((case, found, kept, spread));
                }
            }
        }
        eprintln!(
            "{tested} tested, {} short with the deepest point over the reference face, {} short with it off the face, {reduced_away} reduced within the depth tie",
            over.len(),
            off.len()
        );
        assert!(tested >= 1000, "{tested}");
        assert!(over.is_empty(), "{} of {tested}: {over:?}", over.len());
        assert!(off.is_empty(), "{} of {tested}: {off:?}", off.len());
        assert!(
            dropped.is_empty(),
            "{} of {tested}: {dropped:?}",
            dropped.len()
        );
    }

    /// A 40 cm box lying on another, tilted about several axes by 0 to
    /// 1e-3 rad with its lowest corner 1 mm deep, centred and offset, in
    /// both orders: every manifold has four points on a face normal of the
    /// pair, and the normal turns between neighbouring tilts by no more
    /// than the tilt does.
    #[test]
    fn a_box_lying_on_a_box_keeps_its_face_through_tiny_tilts() {
        let half = Vec3::splat(0.2);
        let geometry = ShapeGeometry::Box { half_extents: half };
        let lower = convex(geometry, Transform::IDENTITY);
        let tilts = [0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3];
        let axes = [
            Vec3::X,
            Vec3::Z,
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(0.3, 0.0, -1.0),
            Vec3::new(0.6, 0.2, 0.8),
        ];
        let mut wrong = Vec::new();
        for axis in axes {
            for offset in [Vec3::ZERO, Vec3::new(0.05, 0.0, 0.03)] {
                let mut last = [None::<(usize, Vec3, Real)>; 2];
                for tilt in tilts {
                    let rotation = Quat::from_axis_angle(axis.normalize(), tilt);
                    let low: Real = [Vec3::X, Vec3::Y, Vec3::Z]
                        .iter()
                        .map(|&e| 0.2 * (rotation * e).y.abs())
                        .sum();
                    let centre = offset + Vec3::Y * (half.y + low - 1e-3);
                    let upper = convex(geometry, Transform::new(centre, rotation));
                    let faces = [Vec3::Y, rotation * Vec3::Y];
                    for (k, (a, b, sign)) in [(&lower, &upper, 1.0), (&upper, &lower, -1.0)]
                        .into_iter()
                        .enumerate()
                    {
                        let mut out = Vec::new();
                        convex_manifold(a, b, 0.0, &mut out);
                        let n = out.first().map_or(Vec3::ZERO, |c| c.normal);
                        let on_face = faces.iter().any(|f| (n - *f * sign).length() < 1e-12);
                        let shared = out.iter().all(|c| c.normal == n);
                        let turned = last[k].is_some_and(|(count, normal, at)| {
                            let turn = n.cross(normal).length().atan2(n.dot(normal));
                            count != out.len() || turn > tilt - at + 1e-12
                        });
                        if out.len() != 4 || !on_face || !shared || turned {
                            wrong.push((axis, offset, tilt, k, out.len(), n));
                        }
                        last[k] = Some((out.len(), n, tilt));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{} wrong: {wrong:?}", wrong.len());
    }

    /// A 40 cm post under a 120 cm plank whose low edge lies 5 cm deep and
    /// 1 mm inside the post's top face, the plank turned about that edge
    /// through the tilt where the manifold normal leaves the post's face
    /// for the plank's: the deepest separation changes between neighbouring
    /// tilts by no more than the turn moves the plank.
    #[test]
    fn the_deepest_point_holds_where_the_face_rule_changes_sides() {
        let post = convex(
            ShapeGeometry::Box {
                half_extents: Vec3::splat(0.2),
            },
            Transform::IDENTITY,
        );
        let half = Vec3::new(0.15, 0.05, 0.6);
        let edge = Vec3::new(0.0, 0.15, -0.199);
        let manifold = |tilt: Real| {
            let rotation = Quat::from_rotation_x(-tilt);
            let centre = edge - rotation * Vec3::new(0.0, -half.y, -half.z);
            let plank = convex(
                ShapeGeometry::Box { half_extents: half },
                Transform::new(centre, rotation),
            );
            let mut out = Vec::new();
            convex_manifold(&post, &plank, 0.0, &mut out);
            out
        };
        let on_post = |tilt: Real| {
            manifold(tilt)
                .first()
                .is_some_and(|c| (c.normal - Vec3::Y).length() < 1e-12)
        };
        let (mut low, mut high) = (0.1, 0.25);
        assert!(on_post(low) && !on_post(high));
        for _ in 0..60 {
            let mid = 0.5 * (low + high);
            if on_post(mid) {
                low = mid;
            } else {
                high = mid;
            }
        }
        let (step, reach) = (1e-6, 2.0 * half.length());
        let (mut last, mut jumps) = (None::<Real>, Vec::new());
        for k in -200..=200 {
            let tilt = low + k as Real * step;
            let deepest = manifold(tilt)
                .iter()
                .map(|c| c.separation)
                .fold(Real::INFINITY, Real::min);
            if last.is_some_and(|before| (deepest - before).abs() > reach * step) {
                jumps.push((tilt, last, deepest));
            }
            last = Some(deepest);
        }
        assert!(jumps.is_empty(), "switch at {low}: {jumps:?}");
    }

    /// Two hulls of the collision pour (seed 104) overlapping by 5.84 mm, with
    /// the pair's posed hulls as the pipeline builds them.
    fn seed_104_hulls() -> [(Vec<Vec3>, Transform); 2] {
        let hull51 = vec![
            Vec3::new(0.0883007057407307, 0.09614954943737954, 0.09892331791951149),
            Vec3::new(
                -0.0872447604306982,
                -0.1303139535636466,
                0.03018097682687358,
            ),
            Vec3::new(
                -0.19110231079311188,
                -0.04717110871011882,
                0.036207103838117,
            ),
            Vec3::new(
                -0.15750308912725533,
                -0.10499617482397411,
                -0.03341635249064058,
            ),
            Vec3::new(
                -0.10176354075340975,
                -0.05109326283159697,
                -0.135606411414037,
            ),
            Vec3::new(
                -0.03174605996839877,
                0.17323245910351937,
                0.014138336632969463,
            ),
            Vec3::new(
                -0.1189256945638421,
                0.055556638961697775,
                0.09987633829897528,
            ),
            Vec3::new(0.13319958776806043, 0.09157815474673556, 0.0474794445924782),
            Vec3::new(
                0.12346711157705781,
                -0.09207002933261692,
                0.1166267487418973,
            ),
            Vec3::new(
                -0.061915826773128256,
                -0.15716205018353419,
                -0.06302479096918501,
            ),
            Vec3::new(
                0.17370907809985778,
                0.000252547350341999,
                -0.09988792964596337,
            ),
            Vec3::new(
                0.08616575762370181,
                0.11307574081568451,
                -0.09985427503149014,
            ),
            Vec3::new(
                -0.04079794954000462,
                -0.10723879184713432,
                0.09033735039814704,
            ),
            Vec3::new(
                0.06845426381490229,
                -0.12600848755542352,
                0.08715124752590724,
            ),
            Vec3::new(
                -0.08418160371416919,
                0.1732145749043854,
                0.004609370736688972,
            ),
            Vec3::new(0.16944965941655915, 0.02176865375009404, 0.0432903539153852),
        ];
        let hull57 = vec![
            Vec3::new(
                0.05070789448716346,
                0.15246063478461425,
                -0.017351108557181926,
            ),
            Vec3::new(
                -0.10431360125026926,
                -0.09336615003593055,
                0.12587613558896388,
            ),
            Vec3::new(
                -0.007347137424869597,
                0.11223524090976354,
                -0.0935450311803258,
            ),
            Vec3::new(
                0.12322883616174438,
                0.021969289331369962,
                -0.07481176540956964,
            ),
            Vec3::new(
                -0.15662610649979994,
                0.059417049972217396,
                -0.05172250249741277,
            ),
            Vec3::new(
                0.1032018801043418,
                -0.035357539405857834,
                -0.10765768525983276,
            ),
            Vec3::new(
                0.11083699029572197,
                -0.09057007615718402,
                0.08214128450890441,
            ),
            Vec3::new(
                0.06078972271466923,
                -0.0803618253635997,
                -0.15691492066384252,
            ),
            Vec3::new(
                0.13609917851376557,
                0.04407435854835152,
                0.09281409714223472,
            ),
            Vec3::new(
                -0.03681158101338455,
                -0.05646701138167762,
                -0.13825600802670196,
            ),
            Vec3::new(
                0.0010690534932043002,
                -0.12686259134321784,
                0.11058762330144169,
            ),
            Vec3::new(
                0.10612623797140656,
                -0.16194126864673086,
                0.017523937995208565,
            ),
            Vec3::new(
                -0.11676212703172896,
                0.05777284297759958,
                0.10713947931054121,
            ),
            Vec3::new(
                -0.12216271152439687,
                0.08938627684337262,
                0.10306455882892632,
            ),
            Vec3::new(
                -0.12743056083781412,
                -0.00035634905288017826,
                -0.11437835041684291,
            ),
            Vec3::new(
                0.021692420759419608,
                0.17191965342260748,
                -0.020522828283506298,
            ),
        ];
        let pose51 = Transform::new(
            Vec3::new(1.3931320865182824, 0.47072729921169487, 0.29316169574029677),
            Quat::from_xyzw(
                -0.04649362855830494,
                0.5141050025077957,
                -0.4908818072204956,
                -0.7018329147595475,
            ),
        );
        let pose57 = Transform::new(
            Vec3::new(1.2398305520759, 0.7325372430207822, 0.23160471538127506),
            Quat::from_xyzw(
                0.09160488211303724,
                0.7686190726203441,
                -0.21788033557316913,
                0.5944421133700254,
            ),
        );
        [(hull51, pose51), (hull57, pose57)]
    }

    #[test]
    fn overlapping_hulls_of_the_pour_report_their_exact_depth() {
        let [(points_a, xf_a), (points_b, xf_b)] = seed_104_hulls();
        let (poly_a, poly_b) = (Polytope::new(&points_a), Polytope::new(&points_b));
        let (depth, _) = Solid::placed(&poly_a, xf_a).depth(&Solid::placed(&poly_b, xf_b), 0.0);
        assert!((depth - 0.005841).abs() < 1e-6, "{depth}");
        let (hulls_a, hulls_b) = (vec![points_a], vec![points_b]);
        let hull = ShapeGeometry::ConvexHull { hull_id: 0 };
        let a = Convex::new(hull, xf_a, &hulls_a, Some(&poly_a));
        let b = Convex::new(hull, xf_b, &hulls_b, Some(&poly_b));
        for (x, y) in [(&a, &b), (&b, &a)] {
            let mut out = Vec::new();
            convex_manifold(x, y, 0.02, &mut out);
            let found = deepest(&out);
            assert!((found - depth).abs() < 1e-9, "{found} {depth} {out:?}");
        }
    }

    /// Box and tumbling hull of the collision pour (seed 66) caught with the
    /// hull's deepest vertex off the hull face that meets the box face.
    #[test]
    fn a_hull_vertex_off_its_incident_face_sets_the_depth() {
        let half = Vec3::new(0.1596543276235177, 0.13336664902037743, 0.13066232870304564);
        let box_xf = Transform::new(
            Vec3::new(1.5712299904111289, 0.5332662397783183, 0.5045711636806772),
            Quat::from_xyzw(
                0.11708825716838646,
                -0.9790652360009259,
                0.06030299053793141,
                0.15519392069247875,
            ),
        );
        let hull_xf = Transform::new(
            Vec3::new(1.567737197318791, 0.7722189093814315, 0.45956261866053516),
            Quat::from_xyzw(
                0.032291531258638526,
                -0.12974828325841814,
                -0.12735180686200895,
                -0.9828042314161287,
            ),
        );
        let points = vec![
            Vec3::new(
                0.14723257692933822,
                -0.08017361011887167,
                -0.08784524572388999,
            ),
            Vec3::new(
                0.024717388615685454,
                0.11890209344515057,
                -0.06616349511632444,
            ),
            Vec3::new(
                0.0984608756368689,
                -0.09628134374400438,
                -0.041407032165922064,
            ),
            Vec3::new(
                0.054841949570865606,
                -0.10693429567912136,
                0.03417523931687681,
            ),
            Vec3::new(
                -0.024567246881269968,
                0.09297557642617768,
                0.15467411217031296,
            ),
            Vec3::new(
                0.08040782539907876,
                -0.051932385722298975,
                -0.1404019477839601,
            ),
            Vec3::new(
                -0.08102756332013727,
                0.015569479540692242,
                -0.13156748461212672,
            ),
            Vec3::new(
                0.12258433718031597,
                0.021706395346289944,
                -0.14014015904909427,
            ),
            Vec3::new(
                0.014217366309891271,
                -0.1140381020549685,
                0.11304606568517452,
            ),
            Vec3::new(
                0.10507418361275006,
                -0.09154732518739236,
                -0.08040959344390598,
            ),
            Vec3::new(
                -0.0035574378268626583,
                -0.03695392674934422,
                0.20552573555403475,
            ),
            Vec3::new(
                -0.11691050756161447,
                0.03214672206361333,
                0.14890457321842349,
            ),
            Vec3::new(
                -0.08566679681602515,
                0.08013021251353081,
                0.1058499838107737,
            ),
            Vec3::new(
                -0.09275305759286781,
                -0.05552632643191401,
                -0.08188532282511739,
            ),
            Vec3::new(
                0.08425254366830612,
                0.07781292375885998,
                -0.13120589024742402,
            ),
            Vec3::new(
                -0.01742162111823188,
                0.07892648033087918,
                -0.1387929362028562,
            ),
        ];
        let corners: Vec<Vec3> = (0..8)
            .map(|i| {
                let s = |bit: usize| if i >> bit & 1 == 1 { 1.0 } else { -1.0 };
                Vec3::new(s(0) * half.x, s(1) * half.y, s(2) * half.z)
            })
            .collect();
        let (box_poly, hull_poly) = (Polytope::new(&corners), Polytope::new(&points));
        let (depth, face) =
            Solid::placed(&box_poly, box_xf).depth(&Solid::placed(&hull_poly, hull_xf), 1e-6);
        assert!(face && (depth - 0.017003).abs() < 1e-6, "{depth}");
        let hulls = vec![points];
        let a = convex(ShapeGeometry::Box { half_extents: half }, box_xf);
        let b = Convex::new(
            ShapeGeometry::ConvexHull { hull_id: 0 },
            hull_xf,
            &hulls,
            Some(&hull_poly),
        );
        let mut out = Vec::new();
        convex_manifold(&a, &b, 0.0, &mut out);
        let deepest = -out
            .iter()
            .map(|c| c.separation)
            .fold(Real::INFINITY, Real::min);
        assert!((deepest - depth).abs() < 1e-9, "{deepest} {depth} {out:?}");
    }

    #[test]
    fn hull_faces_merge_coplanar_triangles() {
        let cube: Vec<Vec3> = (0..8)
            .map(|i| {
                Vec3::new(
                    (i & 1) as Real,
                    ((i >> 1) & 1) as Real,
                    ((i >> 2) & 1) as Real,
                )
            })
            .collect();
        let polytope = Polytope::new(&cube);
        assert_eq!(polytope.face_count(), 6);
        let top = polytope.face_toward(Vec3::Y);
        assert_eq!(top.len(), 4);
        assert!(top.iter().all(|p| p.y == 1.0));
    }

    #[test]
    fn box_resting_on_box_gives_four_corners_at_the_exact_depth() {
        let cube = ShapeGeometry::Box {
            half_extents: Vec3::splat(0.5),
        };
        let small = ShapeGeometry::Box {
            half_extents: Vec3::new(0.3, 0.5, 0.2),
        };
        let a = convex(cube, Transform::IDENTITY);
        let b = convex(
            small,
            Transform::new(Vec3::new(0.05, 0.97, -0.1), Quat::from_rotation_y(0.3)),
        );
        let mut out = Vec::new();
        convex_manifold(&a, &b, 0.0, &mut out);
        assert_eq!(out.len(), 4, "{out:?}");
        for c in &out {
            assert!((c.separation + 0.03).abs() < 1e-12, "{c:?}");
            assert!((c.normal - Vec3::Y).length() < 1e-12);
        }
    }

    #[test]
    fn boxes_overlapping_by_microns_keep_the_face_normal() {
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
        let mut out = Vec::new();
        convex_manifold(&convex(cube, lower), &convex(cube, upper), 0.0, &mut out);
        assert_eq!(out.len(), 4, "{out:?}");
        for c in &out {
            assert!(c.normal.z > 0.9999, "{c:?}");
            assert!((-1.0e-4..=0.0).contains(&c.separation), "{c:?}");
        }
    }

    #[test]
    fn offset_boxes_with_coplanar_supports_keep_the_face_normal() {
        let pyramid = (
            0.1,
            Transform::new(
                Vec3::new(0.11, 0.0, 0.09999337162162163),
                Quat::from_xyzw(0.0, 2.2783753502001184e-20, 0.0, 1.0),
            ),
            Vec3::new(0.0, 0.0, 0.29975475000000007),
            Vec3::Z,
        );
        let scaled = (
            0.5,
            Transform::IDENTITY,
            Vec3::new(-0.55, 0.0, 0.9988068918918921),
            Vec3::Z,
        );
        for (half, lower, upper, up) in [pyramid, scaled] {
            let cube = ShapeGeometry::Box {
                half_extents: Vec3::splat(half),
            };
            let a = convex(cube, lower);
            let b = convex(cube, Transform::from_translation(upper));
            let depth = 2.0 * half - (upper - lower.position).dot(up);
            let GjkResult::Overlap(simplex) = gjk_maps(&a.core, &b.core) else {
                panic!("{half}: disjoint");
            };
            let epa = epa_maps(&a.core, &b.core, &simplex).unwrap();
            assert!((epa.normal - up).length() < 1e-12, "{epa:?}");
            assert!((epa.depth - depth).abs() < 1e-12, "{epa:?}");
            let mut out = Vec::new();
            convex_manifold(&a, &b, 0.0, &mut out);
            assert_eq!(out.len(), 4, "{half}: {out:?}");
            for c in &out {
                assert!((c.normal - up).length() < 1e-12, "{c:?}");
                assert!((c.separation + depth).abs() < 1e-12, "{c:?}");
            }
        }
    }

    #[test]
    fn aligned_running_bond_bricks_touch_along_their_shared_face() {
        let brick = ShapeGeometry::Box {
            half_extents: Vec3::new(0.075, 0.075, 0.15),
        };
        let lower = convex(
            brick,
            Transform::new(
                Vec3::new(
                    0.07500000000003135,
                    0.22476183298349633,
                    -0.9119999999999999,
                ),
                Quat::from_xyzw(
                    1.3051054451335665e-17,
                    -6.95803197090839e-19,
                    -7.405418377942286e-13,
                    1.0,
                ),
            ),
        );
        let upper = convex(
            brick,
            Transform::new(
                Vec3::new(0.07499999999998126, 0.37470423114780455, -0.76),
                Quat::from_xyzw(
                    2.65962412567396e-17,
                    4.659300738079981e-19,
                    1.0746916389927715e-12,
                    1.0,
                ),
            ),
        );
        let depth = 0.22476183298349633 + 0.15 - 0.37470423114780455;
        assert_touching_along_y(&lower, &upper, depth);
    }

    #[test]
    fn identical_boxes_with_coplanar_ends_touch_along_their_shared_face() {
        let block = ShapeGeometry::Box {
            half_extents: Vec3::new(0.08070698762676039, 0.06293510587005902, 0.2520927933153329),
        };
        let lower = convex(
            block,
            Transform::new(
                Vec3::new(0.41013051384805, 1.88647308961548, 0.02881887648770043),
                Quat::from_xyzw(
                    -7.761909412469666e-13,
                    -1.0777721614723876e-12,
                    -6.771833697690972e-13,
                    1.0,
                ),
            ),
        );
        let upper = convex(
            block,
            Transform::new(
                Vec3::new(0.5117937045156633, 2.0121920983563144, 0.02881887648770043),
                Quat::from_xyzw(
                    -4.325444193624883e-13,
                    -2.421095612718244e-13,
                    -1.267111311707908e-13,
                    1.0,
                ),
            ),
        );
        let depth = 2.0 * 0.06293510587005902 - (2.0121920983563144 - 1.88647308961548);
        assert_touching_along_y(&lower, &upper, depth);
    }

    /// Asserts that EPA from `lower` to `upper` claims nothing or +Y, and
    /// that both orders give four contacts along Y at most `depth` deep,
    /// the closest at `depth`.
    fn assert_touching_along_y(lower: &Convex, upper: &Convex, depth: Real) {
        let GjkResult::Overlap(simplex) = gjk_maps(&lower.core, &upper.core) else {
            panic!("disjoint");
        };
        let epa = epa_maps(&lower.core, &upper.core, &simplex);
        assert!(
            epa.is_none_or(|c| (c.normal - Vec3::Y).length() < 1e-9),
            "{epa:?}"
        );
        for (a, b, up) in [(lower, upper, Vec3::Y), (upper, lower, -Vec3::Y)] {
            let closest = closest_contact(a, b, 0.0).unwrap();
            assert!((closest.normal - up).length() < 1e-9, "{closest:?}");
            assert!((closest.separation + depth).abs() < 1e-12, "{closest:?}");
            let mut out = Vec::new();
            convex_manifold(a, b, 0.0, &mut out);
            assert_eq!(out.len(), 4, "{out:?}");
            for c in &out {
                assert!((c.normal - up).length() < 1e-9, "{c:?}");
                assert!(c.separation > -depth - 1e-12, "{c:?}");
            }
        }
    }

    fn tipped_cube_on_a_slab() -> (Convex<'static>, Convex<'static>, Real) {
        let tilt = Quat::from_rotation_z(0.6) * Quat::from_rotation_x(0.3);
        let half = Vec3::splat(0.1);
        let low = (0..8)
            .map(|k| {
                let corner = Vec3::new(
                    if k & 1 == 0 { -half.x } else { half.x },
                    if k & 2 == 0 { -half.y } else { half.y },
                    if k & 4 == 0 { -half.z } else { half.z },
                );
                (tilt * corner).y
            })
            .fold(Real::INFINITY, Real::min);
        let sink = 1e-3;
        let cube = convex(
            ShapeGeometry::Box { half_extents: half },
            Transform::new(Vec3::new(0.2, 0.1 - low - sink, -0.1), tilt),
        );
        let slab = convex(
            ShapeGeometry::Box {
                half_extents: Vec3::new(1.0, 0.1, 1.0),
            },
            Transform::IDENTITY,
        );
        (cube, slab, sink)
    }

    #[test]
    fn face_pass_takes_the_face_of_either_shape_that_overlaps_least() {
        let (cube, slab, sink) = tipped_cube_on_a_slab();
        let start = Vec3::new(1.0, -1.0, 0.0).normalize();
        let scale = cube.scale().max(slab.scale());
        let depth =
            |a: &Convex, b: &Convex, n: Vec3| (a.core.support(n) - b.core.support(-n)).dot(n);
        for (a, b, toward) in [(&cube, &slab, -Vec3::Y), (&slab, &cube, Vec3::Y)] {
            let (normal, witness) = face_pass(a, b, start, a.core.centre(), scale);
            assert!((normal - toward).length() < 1e-12, "{normal:?}");
            assert!((depth(a, b, normal) - sink).abs() < 1e-12);
            assert!(
                (witness - a.core.support(normal)).dot(normal).abs() < 1e-9,
                "{witness:?}"
            );
        }
    }

    #[test]
    fn face_pass_keeps_a_normal_within_its_margin_of_a_face() {
        let (cube, slab, _) = tipped_cube_on_a_slab();
        let start = Quat::from_rotation_x(1e-10) * -Vec3::Y;
        let scale = cube.scale().max(slab.scale());
        let witness = cube.core.centre();
        assert_eq!(
            face_pass(&cube, &slab, start, witness, scale),
            (start, witness)
        );
    }

    #[test]
    fn face_pass_reverses_the_hull_faces_of_b() {
        let (cube, _, sink) = tipped_cube_on_a_slab();
        let hulls = vec![vec![
            Vec3::new(-3.0, 0.1, -3.0),
            Vec3::new(3.0, 0.1, -3.0),
            Vec3::new(0.0, 0.1, 3.0),
            Vec3::new(0.0, -1.0, 0.0),
        ]];
        let polytope = Polytope::new(&hulls[0]);
        let tetra = Convex::new(
            ShapeGeometry::ConvexHull { hull_id: 0 },
            Transform::IDENTITY,
            &hulls,
            Some(&polytope),
        );
        let start = Vec3::new(1.0, -1.0, 0.0).normalize();
        let scale = cube.scale().max(tetra.scale());
        let (normal, _) = face_pass(&cube, &tetra, start, cube.core.centre(), scale);
        assert!((normal + Vec3::Y).length() < 1e-12, "{normal:?}");
        let depth = (cube.core.support(normal) - tetra.core.support(-normal)).dot(normal);
        assert!((depth - sink).abs() < 1e-12, "{depth}");
    }

    fn lying_capsule(radius: Real, xf: Transform) -> Convex<'static> {
        let lying = xf.rotation * Quat::from_rotation_z(std::f64::consts::FRAC_PI_2);
        convex(
            ShapeGeometry::Capsule {
                half_height: 0.5,
                radius,
            },
            Transform::new(xf.position, lying),
        )
    }

    #[test]
    fn a_capsule_leaning_past_an_inner_triangle_edge_keeps_its_closest_point() {
        let (top, low) = (Vec3::new(0.3, 0.3, 0.3), Vec3::new(-0.3, 0.1, 0.3));
        let axis = top - low;
        let capsule = convex(
            ShapeGeometry::Capsule {
                half_height: 0.5 * axis.length(),
                radius: 0.05,
            },
            Transform::new(
                0.5 * (top + low),
                Quat::from_rotation_arc(Vec3::Y, axis.normalize()),
            ),
        );
        let mut out = Vec::new();
        triangle_manifold(&capsule, [Vec3::ZERO, Vec3::Z, Vec3::X], 0, 0.2, &mut out);
        let nearest = out
            .iter()
            .map(|c| c.separation)
            .fold(Real::INFINITY, Real::min);
        let gap = 0.18 * (1.0 - 0.05 / 0.036_f64.sqrt());
        assert!((nearest - gap).abs() < 1e-9, "{out:?}");
        assert!(
            out.iter().all(|c| (c.normal + Vec3::Y).length() < 1e-12),
            "{out:?}"
        );
    }

    #[test]
    fn thin_crossing_capsules_touch_only_at_the_crossing() {
        let a = lying_capsule(1e-3, Transform::IDENTITY);
        let b = lying_capsule(
            1e-3,
            Transform::new(Vec3::new(0.0, 1.5e-3, 0.0), Quat::from_rotation_y(0.01)),
        );
        for max_dist in [0.0, 2e-3] {
            let mut out = Vec::new();
            convex_manifold(&a, &b, max_dist, &mut out);
            assert_eq!(out.len(), 1, "{max_dist}: {out:?}");
            assert!((out[0].separation + 5e-4).abs() < 1e-12, "{out:?}");
            assert!(out[0].point_a.x.abs() < 1e-9, "{out:?}");
        }
    }

    #[test]
    fn near_parallel_capsule_ends_measure_the_offset_spheres() {
        let a = lying_capsule(0.05, Transform::IDENTITY);
        let b = lying_capsule(
            0.05,
            Transform::new(Vec3::new(0.0, 0.09, 0.0), Quat::from_rotation_y(0.01)),
        );
        let mut out = Vec::new();
        convex_manifold(&a, &b, 0.0, &mut out);
        let ends: Vec<_> = out.iter().filter(|c| c.point_a.x.abs() > 0.4).collect();
        assert_eq!(ends.len(), 2, "{out:?}");
        for c in ends {
            assert!(
                (c.point_a.x.abs() - 0.5 * 0.01_f64.cos()).abs() < 1e-12,
                "{c:?}"
            );
            let lateral = 0.5 * 0.01_f64.cos() * 0.01_f64.sin();
            let expected = 0.09 - (0.01 - lateral * lateral).sqrt();
            assert!((c.separation - expected).abs() < 1e-9, "{c:?} {expected}");
        }
    }

    #[test]
    fn cylinder_on_its_side_touches_a_box_along_a_line() {
        let a = convex(
            ShapeGeometry::Box {
                half_extents: Vec3::new(2.0, 0.5, 2.0),
            },
            Transform::IDENTITY,
        );
        let b = convex(
            ShapeGeometry::Cylinder {
                half_height: 0.6,
                radius: 0.25,
            },
            Transform::new(
                Vec3::new(0.0, 0.74, 0.0),
                Quat::from_rotation_z(std::f64::consts::FRAC_PI_2),
            ),
        );
        let mut out = Vec::new();
        convex_manifold(&a, &b, 0.0, &mut out);
        assert_eq!(out.len(), 2, "{out:?}");
        for c in &out {
            assert!((c.separation + 0.01).abs() < 1e-9, "{c:?}");
        }
        assert!((out[0].midpoint().x - out[1].midpoint().x).abs() > 1.1);
    }

    /// A wheel lying on a roller, turned out of parallel by up to where one of its ends lifts
    /// off: two points at the wheel's ends, each as deep as the two circles there overlap,
    /// in either order.
    #[test]
    fn a_wheel_on_a_roller_keeps_both_ends_through_tiny_turns() {
        let (wheel, half_width, roller) = (0.35, 0.1, 0.6);
        let depth = 1e-4;
        let cylinder = |half_height, radius, at, turn: Quat| {
            let geom = ShapeGeometry::Cylinder {
                half_height,
                radius,
            };
            let pose = Transform::new(at, turn * Quat::from_rotation_x(0.5 * PI));
            convex(geom, pose)
        };
        let below = cylinder(2.0, roller, Vec3::ZERO, Quat::IDENTITY);
        let middle = Vec3::new(0.0, wheel + roller - depth, 0.8);
        for angle in [
            0.0, 1e-15, 1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 5e-4, 9e-4,
        ] {
            for axis in [Vec3::X, Vec3::Y, Vec3::new(0.6, 0.8, 0.0)] {
                let turn = Quat::from_axis_angle(axis, angle);
                let above = cylinder(half_width, wheel, middle, turn);
                let across = turn * Vec3::Z * half_width;
                let gaps = [1.0, -1.0].map(|side| {
                    let centre = middle + across * side;
                    centre.x.hypot(centre.y) - wheel - roller
                });
                for (a, b) in [(&below, &above), (&above, &below)] {
                    let mut points = Vec::new();
                    convex_manifold(a, b, 0.0, &mut points);
                    assert_eq!(points.len(), 2, "{angle:e} {axis}: {points:?}");
                    for (side, gap) in [1.0, -1.0].into_iter().zip(gaps) {
                        let nearest = (points.iter())
                            .min_by(|p, q| {
                                let off = |c: &ContactPoint| {
                                    (c.point_a.z - middle.z - across.z * side).abs()
                                };
                                off(p).total_cmp(&off(q))
                            })
                            .unwrap();
                        let off = (nearest.point_a.z - middle.z - across.z * side).abs();
                        assert!(off < 1e-3, "{angle:e} {axis}: {points:?}");
                        assert!(
                            (nearest.separation - gap).abs() < 1e-6,
                            "{angle:e} {axis}: {gap:e} {points:?}"
                        );
                    }
                }
            }
        }
    }

    /// Two poses of a wheel on a turning roller, 1/3840 s apart, with the axes parallel to
    /// rounding: both ends of the wheel hold in both orders, at the same depth.
    #[test]
    fn a_wheel_on_a_turning_roller_keeps_both_ends_in_either_order() {
        let wheel = ShapeGeometry::Cylinder {
            half_height: 0.5 * 0.2,
            radius: 0.3,
        };
        let roller = ShapeGeometry::Cylinder {
            half_height: 2.0,
            radius: 0.24,
        };
        let at = |x, y, z, turn| Transform::new(Vec3::new(x, y, z), Quat::from_array(turn));
        let poses = [
            (
                at(
                    -0.00043438605779450024,
                    0.5604196850984817,
                    0.8,
                    [
                        0.2636772351455066,
                        -0.6561054150561639,
                        -0.656105415056164,
                        0.26367723514550667,
                    ],
                ),
                at(
                    -0.03930541785665637,
                    0.021910822145999886,
                    0.0,
                    [
                        0.1778667126334216,
                        0.6843708296946764,
                        0.6843708296946766,
                        0.17786671263342163,
                    ],
                ),
                9.005e-5,
            ),
            (
                at(
                    -0.00043440989003362684,
                    0.5603926693475709,
                    0.8,
                    [
                        0.2634897522500345,
                        -0.656180730027342,
                        -0.6561807300273421,
                        0.2634897522500345,
                    ],
                ),
                at(
                    -0.03931975003659637,
                    0.021885092119056315,
                    0.0,
                    [
                        0.17764274328306048,
                        0.6844289997938929,
                        0.684428999793893,
                        0.1776427432830605,
                    ],
                ),
                9.0303466553e-5,
            ),
        ];
        for (at_wheel, at_roller, depth) in poses {
            let (a, b) = (convex(wheel, at_wheel), convex(roller, at_roller));
            for (first, second) in [(&a, &b), (&b, &a)] {
                let mut points = Vec::new();
                convex_manifold(first, second, 0.0, &mut points);
                assert_eq!(points.len(), 2, "{points:?}");
                points.sort_by(|p, q| p.point_a.z.total_cmp(&q.point_a.z));
                for (point, z) in points.iter().zip([0.7, 0.9]) {
                    assert!((point.point_a.z - z).abs() < 1e-6, "{points:?}");
                    assert!((point.separation + depth).abs() < 1e-8, "{points:?}");
                }
            }
        }
    }

    /// A wheel and a capsule held 0.1 mm deep on a roller and turned out of
    /// parallel about four axes in small steps: the sum of the depths and their
    /// moment about the middle of the wheel change a little at each turn, never at once.
    #[test]
    fn contacts_on_a_roller_fade_without_a_jump_as_the_axes_turn_apart() {
        let depth = 1e-4;
        let lying = Quat::from_rotation_x(0.5 * PI);
        let roller = ShapeGeometry::Cylinder {
            half_height: 2.0,
            radius: 0.6,
        };
        let below = convex(roller, Transform::new(Vec3::ZERO, lying));
        let wheel = ShapeGeometry::Cylinder {
            half_height: 0.1,
            radius: 0.35,
        };
        let capsule = ShapeGeometry::Capsule {
            half_height: 0.1,
            radius: 0.35,
        };
        let ways = [
            Vec3::X,
            Vec3::Y,
            Vec3::new(0.6, 0.8, 0.0),
            Vec3::new(0.02, 1.0, 0.0),
        ];
        for (name, geom, pose) in [("wheel", wheel, lying), ("capsule", capsule, lying)] {
            for axis in ways {
                let load = |angle: Real| -> (Real, Vec3) {
                    let turn = Quat::from_axis_angle(axis.normalize(), angle) * pose;
                    let still = convex(geom, Transform::new(Vec3::ZERO, turn));
                    let low = still.surface_support(-Vec3::Y).y;
                    let middle = Vec3::new(0.0, 0.6 - depth - low, 0.8);
                    let above = convex(geom, Transform::new(middle, turn));
                    let mut points = Vec::new();
                    convex_manifold(&below, &above, 0.0, &mut points);
                    points.iter().fold((0.0, Vec3::ZERO), |(sum, moment), c| {
                        let push = c.normal * (-c.separation);
                        (
                            sum - c.separation,
                            moment + (c.midpoint() - middle).cross(push),
                        )
                    })
                };
                let mut before = load(1e-9);
                assert!(
                    (before.0 / depth - 2.0).abs() < 1e-3,
                    "{name} {axis}: {before:?}"
                );
                let mut angle: Real = 1e-9;
                let mut largest: (Real, Real) = (0.0, 0.0);
                while angle < 0.7 {
                    let now = load(angle);
                    let step = (now.0 - before.0).abs() / depth;
                    let turn = (now.1 - before.1).length() / (0.1 * depth);
                    largest = (largest.0.max(step), largest.1.max(turn));
                    assert!(
                        step < 0.05 && turn < 0.05,
                        "{name} {axis} at {angle:e}: {before:?} to {now:?}"
                    );
                    before = now;
                    angle += (0.01 * angle).min(2e-3);
                }
                println!("FADE {name} {axis}: {largest:?}, last {before:?}");
            }
        }
    }

    /// Unit directions spread evenly over the sphere, then around the z axis.
    fn scan_directions() -> Vec<Vec3> {
        let turn = PI * (3.0 - (5.0 as Real).sqrt());
        let over = (0..4000).map(|i| {
            let z = 1.0 - (2 * i + 1) as Real / 4000.0;
            let (sin, cos) = (turn * i as Real).sin_cos();
            Vec3::new(cos, sin, 0.0) * (1.0 - z * z).sqrt() + Vec3::Z * z
        });
        let around = (0..4000).map(|i| {
            let (sin, cos) = (2.0 * PI * i as Real / 4000.0).sin_cos();
            Vec3::new(cos, sin, 0.0)
        });
        over.chain(around).chain([Vec3::Z, -Vec3::Z]).collect()
    }

    /// Thin plates, arched shells and boxes caught on the rim of a drum, and the plates and
    /// shells on the edge of a blade, 0.01 to 2 mm deep: no scanned direction frees a pair
    /// over a shorter way than the reported one, in either order.
    #[test]
    fn thin_shapes_on_a_rim_take_the_shortest_way_out() {
        let mut rng = Lcg(3);
        let directions = scan_directions();
        let (radius, half_height) = (0.09, 0.0409);
        let drum = convex(
            ShapeGeometry::Cylinder {
                half_height,
                radius,
            },
            Transform::new(Vec3::ZERO, Quat::from_rotation_x(0.5 * PI)),
        );
        let blade_half = Vec3::new(0.029, 0.0015, 0.0409);
        let blade = convex(
            ShapeGeometry::Box {
                half_extents: blade_half,
            },
            Transform::IDENTITY,
        );
        let arch: Vec<_> = (0..=8)
            .flat_map(|k| {
                let x = 0.0276 * (k as Real / 4.0 - 1.0);
                let sag = 0.003 * (1.0 - (x / 0.0276).powi(2));
                [-1.0, 1.0].map(|side| [0.0, 0.001].map(|z| Vec3::new(x, side * 0.012, sag + z)))
            })
            .flatten()
            .collect();
        let arch_faces = Polytope::new(&arch);
        let arch = [arch];
        let names = [
            "plate, drum",
            "shell, drum",
            "box, drum",
            "plate, blade",
            "shell, blade",
        ];
        let mut found = names.map(|_| (0, 0, 0.0 as Real));
        for slot in 0..2000 {
            let kind = slot % 5;
            let flat = rng.next() < 0.5;
            let turn = Quat::from_rotation_z(2.0 * PI * rng.next());
            let turn = if flat { turn } else { rng.rotation() };
            let half = if kind == 2 {
                Vec3::new(rng.next(), rng.next(), rng.next()) * 0.03 + Vec3::splat(0.0005)
            } else {
                Vec3::new(0.0276, 0.01215, 0.0005)
            };
            let placed = |at: Vec3| {
                let pose = Transform::new(at, turn);
                if kind % 3 == 1 {
                    let hull = ShapeGeometry::ConvexHull { hull_id: 0 };
                    Convex::new(hull, pose, &arch, Some(&arch_faces))
                } else {
                    convex(ShapeGeometry::Box { half_extents: half }, pose)
                }
            };
            let around = 2.0 * PI * rng.next();
            let (sin, cos) = (0.5 * PI * rng.next()).sin_cos();
            let (base, side, rim) = if kind < 3 {
                let side = Vec3::new(around.cos(), around.sin(), 0.0);
                (&drum, side, side * radius + Vec3::Z * half_height)
            } else {
                let y = blade_half.y * (2.0 * rng.next() - 1.0);
                (&blade, Vec3::X, Vec3::new(blade_half.x, y, half_height))
            };
            let out = side * cos + Vec3::Z * sin;
            let depth = 1e-5 * 200_f64.powf(rng.next());
            let nearest = placed(Vec3::ZERO).core.support(-out);
            let other = placed(rim - nearest - out * depth);
            for (a, b) in [(base, &other), (&other, base)] {
                let Some(contact) = closest_contact(a, b, 0.0) else {
                    continue;
                };
                let shortest = (directions.iter())
                    .map(|&d| -separation_along(a, b, d))
                    .fold(Real::INFINITY, Real::min);
                let excess = -contact.separation - shortest;
                let (pairs, wrong, most) = &mut found[kind];
                *pairs += 1;
                *wrong += usize::from(excess > 1e-9);
                *most = most.max(excess);
            }
        }
        for (name, (pairs, wrong, most)) in names.iter().zip(found) {
            println!("{name}: {wrong} of {pairs} too deep, by up to {most:.2e} m");
        }
        assert!(
            found
                .iter()
                .all(|&(pairs, wrong, _)| pairs > 300 && wrong == 0)
        );
    }

    /// Two capsules side by side along Z, each half over the other, the upper one leaning: its
    /// lower end and the end of the other one carry, at their own places, in either order.
    #[test]
    fn staggered_capsules_touch_at_their_ends_in_either_order() {
        let (half, radius, lean, depth) = (0.1, 0.12, 0.003, 1e-3);
        let lying = Quat::from_rotation_x(0.5 * PI);
        let geom = ShapeGeometry::Capsule {
            half_height: half,
            radius,
        };
        let below = convex(geom, Transform::new(Vec3::Z * half, lying));
        let turn = Quat::from_rotation_x(lean);
        let low = (turn * Vec3::Z * half).y;
        let at = Vec3::Y * (2.0 * radius - depth - low);
        let above = convex(geom, Transform::new(at, turn * lying));
        for (a, b) in [(&below, &above), (&above, &below)] {
            let mut points = Vec::new();
            convex_manifold(a, b, 0.0, &mut points);
            points.sort_by(|p, q| p.midpoint().z.total_cmp(&q.midpoint().z));
            assert_eq!(points.len(), 2, "{points:?}");
            for (point, z) in points.iter().zip([0.0, half * lean.cos()]) {
                assert!((point.midpoint().z - z).abs() < 1e-5, "{points:?}");
            }
            assert!((points[1].separation + depth).abs() < 1e-6, "{points:?}");
            let raised = half * lean.sin();
            assert!(
                (points[0].separation + depth - raised).abs() < 1e-5,
                "{points:?}"
            );
        }
    }

    /// A wheel with a round tread, tilted on a roller, touches where its round edge is lowest,
    /// in either order.
    #[test]
    fn a_tilted_round_tread_touches_below_its_rim_in_either_order() {
        let (rim, edge, roller, half) = (0.3, 0.12, 0.3, 1e-4);
        let lying = Quat::from_rotation_x(0.5 * PI);
        let drum = ShapeGeometry::Cylinder {
            half_height: 0.17,
            radius: roller,
        };
        let tread = ShapeGeometry::RoundCylinder {
            half_height: half,
            radius: rim,
            border_radius: edge,
        };
        let below = convex(drum, Transform::from_rotation(lying));
        for tilt in [0.0, 1e-3, 0.02, 0.077, 0.3_f64] {
            for depth in [1e-5, 1e-3] {
                let low = rim * tilt.cos() + edge + half * tilt.sin();
                let at = Vec3::Y * (roller + low - depth);
                let above = convex(
                    tread,
                    Transform::new(at, Quat::from_rotation_x(-tilt) * lying),
                );
                for (a, b) in [(&below, &above), (&above, &below)] {
                    let mut points = Vec::new();
                    convex_manifold(a, b, 0.0, &mut points);
                    assert!(!points.is_empty());
                    for c in &points {
                        let off = (c.midpoint().z - rim * tilt.sin()).abs();
                        assert!(off < 1.1 * half, "{tilt} {depth:e}: {points:?}");
                        assert!((c.separation + depth).abs() < 1e-4, "{points:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn curved_penetration_matches_the_analytic_direction() {
        let a = convex(
            ShapeGeometry::Ellipsoid {
                half_axes: Vec3::new(1.0, 0.5, 0.7),
            },
            Transform::IDENTITY,
        );
        for (x, separation) in [(1.2, -0.1), (0.9, -0.4)] {
            let b = convex(
                ShapeGeometry::Sphere { radius: 0.3 },
                Transform::new(Vec3::new(x, 0.0, 0.0), Quat::from_rotation_y(0.2)),
            );
            let c = closest_contact(&a, &b, 0.0).expect("overlap");
            assert!((c.separation - separation).abs() < 1e-9, "{c:?}");
            assert!((c.normal - Vec3::X).length() < 1e-6, "{c:?}");
        }
    }

    #[test]
    fn inactive_internal_edges_push_along_the_face() {
        let floor = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 0.0),
        ];
        let ball = convex(
            ShapeGeometry::Sphere { radius: 0.1 },
            Transform::from_translation(Vec3::new(0.55, 0.05, 0.55)),
        );
        let mut active = Vec::new();
        triangle_manifold(&ball, floor, 0b111, 0.0, &mut active);
        assert_eq!(active.len(), 1);
        assert!(active[0].normal.y > -0.9, "{active:?}");
        let mut inactive = Vec::new();
        triangle_manifold(&ball, floor, 0, 0.0, &mut inactive);
        assert_eq!(inactive.len(), 1);
        assert!(
            (inactive[0].normal + Vec3::Y).length() < 1e-12,
            "{inactive:?}"
        );
        let along_closest = 0.05 - 0.1 / 3f64.sqrt();
        assert!(
            (inactive[0].separation - along_closest).abs() < 1e-9,
            "{inactive:?}"
        );
        let over = convex(
            ShapeGeometry::Sphere { radius: 0.1 },
            Transform::from_translation(Vec3::new(0.48, 0.05, 0.48)),
        );
        let mut inside = Vec::new();
        triangle_manifold(&over, floor, 0, 0.0, &mut inside);
        assert_eq!(inside.len(), 1);
        assert!((inside[0].separation + 0.05).abs() < 1e-12, "{inside:?}");
    }

    /// A plank dipping past an inactive edge, its low end over the lower
    /// neighbour and its part over this triangle clear of it, reports a
    /// positive separation no larger than its clearance at the triangle's
    /// corner, not its low end measured against the extended plane.
    #[test]
    fn overhanging_shapes_are_not_measured_against_the_extended_plane() {
        let floor = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 0.0),
        ];
        let tilt = Quat::from_rotation_z(-0.2);
        let half = Vec3::new(0.3, 0.05, 0.05);
        let centre = Vec3::new(0.95, 0.07, 0.02);
        let (axis, down) = (tilt * Vec3::X, tilt * Vec3::NEG_Y * half.y);
        let clearance = centre.y + down.y + axis.y * (1.0 - centre.x - down.x) / axis.x;
        assert!(clearance > 0.008 && (centre + down + axis * half.x).y < -0.03);
        let plank = convex(
            ShapeGeometry::Box { half_extents: half },
            Transform::new(centre, tilt),
        );
        let mut out = Vec::new();
        triangle_manifold(&plank, floor, 0, 0.05, &mut out);
        let deepest = out
            .iter()
            .map(|c| c.separation)
            .fold(f64::INFINITY, f64::min);
        assert!(
            deepest > 0.0 && deepest <= clearance + 1e-9,
            "{clearance}: {out:?}"
        );
        assert!(
            out.iter().all(|c| (c.normal + Vec3::Y).length() < 1e-12),
            "{out:?}"
        );
    }

    #[test]
    fn a_flat_grid_has_only_open_edges_active() {
        let vertices = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
        ];
        let indices = vec![[0, 2, 1], [2, 3, 1]];
        let bits = mesh_active_edges(&vertices, &indices);
        assert_eq!(bits[0] & 0b010, 0);
        assert_eq!(bits[1] & 0b100, 0);
        assert_eq!(
            (bits[0] & 0b111).count_ones() + (bits[1] & 0b111).count_ones(),
            4
        );
        assert_eq!(bits[0] >> 3, 0b111);
        assert_eq!(bits[1] >> 3, 0b111);
    }

    /// A post standing beside the open border of a sloped 2x2 grid, near a
    /// triangle that meets the border only at one vertex, is not measured
    /// against that triangle's plane extended under its foot.
    #[test]
    fn border_vertices_of_open_meshes_are_active() {
        let vertex = |x: u32, z: u32| Vec3::new(x as Real, 0.3 * x as Real, z as Real);
        let vertices: Vec<Vec3> = (0..9).map(|k| vertex(k % 3, k / 3)).collect();
        let index = |x: u32, z: u32| z * 3 + x;
        let mut indices = Vec::new();
        for j in 0..2 {
            for i in 0..2 {
                indices.push([index(i, j), index(i, j + 1), index(i + 1, j)]);
                indices.push([index(i, j + 1), index(i + 1, j + 1), index(i + 1, j)]);
            }
        }
        let bits = mesh_active_edges(&vertices, &indices);
        let target = 6;
        assert_eq!(indices[target], [index(1, 1), index(1, 2), index(2, 1)]);
        assert_eq!(
            bits[target] & 0b111,
            0,
            "the target's own edges are internal"
        );
        assert_ne!(
            bits[target] & (8 << 2),
            0,
            "its third vertex lies on the border"
        );
        let tri = indices[target].map(|i| vertices[i as usize]);
        let post = convex(
            ShapeGeometry::Box {
                half_extents: Vec3::new(0.05, 0.31, 0.01),
            },
            Transform::from_translation(Vec3::new(2.07, 0.31, 1.02)),
        );
        let mut out = Vec::new();
        triangle_manifold(&post, tri, bits[target], 0.05, &mut out);
        assert!(out.iter().all(|c| c.separation >= 0.0), "{out:?}");
    }

    /// Normals and points of EPA contacts captured on the loaded-incline box,
    /// at step 1, substep 3 and in a planar-lever run: each the box's own face
    /// normal, about 2.4e-5 rad off the ground's.
    const CAPTURED: [(Vec3, Vec3); 2] = [
        (
            Vec3::new(-0.295544, 0.955329, 0.0),
            Vec3::new(-0.477296, -0.148982, -0.5),
        ),
        (
            Vec3::new(-0.295543, 0.955329, 0.0),
            Vec3::new(-0.477308, -0.148941, 0.5),
        ),
    ];

    /// The 200 m ground cuboid of that test sloped 0.3 rad, the unit box
    /// turned onto `normal` with its deepest corner 6.3e-5 into the ground,
    /// the ground's up axis, and the box's bottom corners.
    fn loaded_incline(normal: Vec3) -> (Convex<'static>, Convex<'static>, Vec3, [Vec3; 4]) {
        let frame = Quat::from_rotation_z(0.3);
        let up = frame * Vec3::Y;
        let ground = convex(
            ShapeGeometry::Box {
                half_extents: Vec3::new(100.0, 0.1, 100.0),
            },
            Transform::new(-up * 0.1, frame),
        );
        let tilt = Quat::from_rotation_arc(up, normal.normalize()) * frame;
        let bottom = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .map(|(x, z)| tilt * Vec3::new(0.5 * x, -0.5, 0.5 * z));
        let low = bottom
            .iter()
            .map(|c| c.dot(up))
            .fold(Real::INFINITY, Real::min);
        let centre = up * (-6.3e-5 - low);
        let cube = convex(
            ShapeGeometry::Box {
                half_extents: Vec3::splat(0.5),
            },
            Transform::new(centre, tilt),
        );
        (ground, cube, up, bottom.map(|c| c + centre))
    }

    /// The contact EPA reports along unit `normal` at `point`, its depth the
    /// overlap of the supports along that normal.
    fn epa_witness(a: &Convex, b: &Convex, normal: Vec3, point: Vec3) -> ContactPoint {
        let depth = (a.core.support(normal) - b.core.support(-normal)).dot(normal);
        ContactPoint {
            point_a: point,
            point_b: point - normal * depth,
            normal,
            separation: -depth,
        }
    }

    /// Every corner has one point at its own signed height above the ground
    /// plane, and nothing else is in the manifold.
    fn assert_corners(out: &[ContactPoint], corners: &[Vec3; 4], up: Vec3, tolerance: Real) {
        assert_eq!(out.len(), 4, "{out:?}");
        for corner in corners {
            let hit = out
                .iter()
                .find(|c| (c.midpoint() - corner).length() < 1e-4)
                .unwrap_or_else(|| panic!("corner {corner:?} dropped: {out:?}"));
            assert!(
                (hit.separation - corner.dot(up)).abs() < tolerance,
                "{corner:?}: {hit:?}"
            );
        }
    }

    #[test]
    fn a_tilted_epa_normal_on_a_huge_ground_keeps_four_exact_corners() {
        let (normal, point) = CAPTURED[0];
        let (ground, cube, _, _) = loaded_incline(normal);
        let first = epa_witness(&ground, &cube, normal.normalize(), point);
        assert!((first.separation + 2.5544e-3).abs() < 2e-5, "{first:?}");
        let tolerance = 1e3 * Real::EPSILON * 200.0;
        for ((normal, point), flip) in CAPTURED.into_iter().flat_map(|c| [(c, false), (c, true)]) {
            let (ground, cube, up, corners) = loaded_incline(normal);
            let witness = epa_witness(&ground, &cube, normal.normalize(), point);
            assert!(witness.separation < -2e-3, "{witness:?}");
            let (a, b, w) = if flip {
                (&cube, &ground, witness.flipped())
            } else {
                (&ground, &cube, witness)
            };
            let mut out = Vec::new();
            feature_points(a, b, w, 0.0, &mut out);
            reduce_points(&mut out, 0, cube.scale());
            assert!(out.iter().all(|c| c.normal == w.normal), "{flip}: {out:?}");
            assert_corners(&out, &corners, up, tolerance);
            assert!(
                (out.iter().map(|c| c.separation).fold(1.0, Real::min) + 6.3e-5).abs() < tolerance
            );
        }
    }

    #[test]
    fn clipped_triangle_faces_leave_out_a_falsely_deep_witness() {
        let (normal, point) = CAPTURED[0];
        let (ground, cube, up, corners) = loaded_incline(normal);
        let Core::Shape(placed) = ground.core else {
            unreachable!()
        };
        let tri = [(-100.0, -100.0), (-100.0, 300.0), (300.0, -100.0)]
            .map(|(x, z)| placed.xf.transform_point(Vec3::new(x, 0.1, z)));
        let floor = Convex::triangle(tri);
        let witness = epa_witness(&cube, &floor, -normal.normalize(), point);
        assert!(witness.separation < -2e-3, "{witness:?}");
        let mut out = Vec::new();
        feature_points(&cube, &floor, witness, 0.0, &mut out);
        reduce_points(&mut out, 0, cube.scale());
        assert_corners(&out, &corners, up, 1e3 * Real::EPSILON * 400.0);
    }

    #[test]
    fn faces_that_clip_to_nothing_leave_the_witness() {
        let cube = ShapeGeometry::Box {
            half_extents: Vec3::splat(0.5),
        };
        let lower = convex(cube, Transform::IDENTITY);
        let upper = convex(
            cube,
            Transform::from_translation(Vec3::new(1.2, 0.999, 0.0)),
        );
        let witness = ContactPoint {
            point_a: Vec3::new(0.5, 0.5, 0.0),
            point_b: Vec3::new(0.5, 0.499, 0.0),
            normal: Vec3::Y,
            separation: -1e-3,
        };
        let mut out = Vec::new();
        feature_points(&lower, &upper, witness, 0.0, &mut out);
        assert_eq!(out.len(), 1, "{out:?}");
        assert_eq!(out[0].point_a, witness.point_a);
        assert_eq!(out[0].separation, witness.separation);
    }

    #[test]
    fn a_tilted_epa_normal_on_a_huge_ground_turns_onto_the_ground_face() {
        let tolerance = 1e3 * Real::EPSILON * 200.0;
        for ((normal, point), flip) in CAPTURED.into_iter().flat_map(|c| [(c, false), (c, true)]) {
            let (ground, cube, up, corners) = loaded_incline(normal);
            let witness = epa_witness(&ground, &cube, normal.normalize(), point);
            let (a, b, w, toward) = if flip {
                (&cube, &ground, witness.flipped(), -up)
            } else {
                (&ground, &cube, witness, up)
            };
            let mut out = Vec::new();
            witness_manifold(a, b, w, 0.0, &mut out);
            assert!(
                out.iter().all(|c| (c.normal - toward).length() < 1e-15),
                "{flip}: {out:?}"
            );
            assert_corners(&out, &corners, up, tolerance);
            assert!(
                (out.iter().map(|c| c.separation).fold(1.0, Real::min) + 6.3e-5).abs() < tolerance
            );
        }
    }

    fn crates(lower: Transform, upper: Transform) -> (Convex<'static>, Convex<'static>) {
        let half = Vec3::new(0.06, 0.03, 0.06);
        let geom = ShapeGeometry::Box { half_extents: half };
        (convex(geom, lower), convex(geom, upper))
    }

    #[test]
    fn stacked_crates_keep_one_face_across_tiny_tilts() {
        for k in -20..=20 {
            let tilt = k as Real * 1e-5;
            let upper = Transform::new(
                Vec3::new(0.004, 0.06 - 1e-4, -0.008),
                Quat::from_rotation_x(tilt) * Quat::from_rotation_z(0.3 * tilt),
            );
            let (lower, upper_box) = crates(Transform::IDENTITY, upper);
            for (a, b, face) in [
                (&lower, &upper_box, Vec3::Y),
                (&upper_box, &lower, upper.rotation * -Vec3::Y),
            ] {
                let mut out = Vec::new();
                convex_manifold(a, b, 0.0, &mut out);
                assert!(!out.is_empty(), "{tilt}");
                assert!(
                    out.iter().all(|c| (c.normal - face).length() < 1e-15),
                    "{tilt}: {face:?} {out:?}"
                );
            }
        }
    }

    #[test]
    fn a_clearly_better_face_of_b_is_the_reference() {
        let slab = convex(
            ShapeGeometry::Box {
                half_extents: Vec3::new(1.0, 0.05, 1.0),
            },
            Transform::IDENTITY,
        );
        let rotation = Quat::from_rotation_z(0.4) * Quat::from_rotation_x(0.3);
        let half = Vec3::splat(0.1);
        let low = (0..8)
            .map(|i| {
                let s = Vec3::new(
                    if i & 1 == 0 { -1.0 } else { 1.0 },
                    if i & 2 == 0 { -1.0 } else { 1.0 },
                    if i & 4 == 0 { -1.0 } else { 1.0 },
                );
                (rotation * (half * s)).y
            })
            .fold(Real::INFINITY, Real::min);
        let cube = convex(
            ShapeGeometry::Box { half_extents: half },
            Transform::new(Vec3::new(0.0, 0.05 - 1e-3 - low, 0.0), rotation),
        );
        for (a, b, toward) in [(&cube, &slab, -Vec3::Y), (&slab, &cube, Vec3::Y)] {
            let mut out = Vec::new();
            convex_manifold(a, b, 0.0, &mut out);
            assert_eq!(out.len(), 1, "{out:?}");
            assert!((out[0].normal - toward).length() < 1e-15, "{out:?}");
            assert!((out[0].separation + 1e-3).abs() < 1e-12, "{out:?}");
        }
    }

    #[test]
    fn crossed_box_edges_keep_the_edge_normal() {
        let depth = 1e-3;
        let cube = ShapeGeometry::Box {
            half_extents: Vec3::splat(0.5),
        };
        let quarter = std::f64::consts::FRAC_PI_4;
        let lower = convex(
            cube,
            Transform::from_rotation(Quat::from_rotation_x(quarter)),
        );
        let upper = convex(
            cube,
            Transform::new(
                Vec3::new(0.0, 2f64.sqrt() - depth, 0.0),
                Quat::from_rotation_y(0.5) * Quat::from_rotation_z(quarter),
            ),
        );
        for (a, b, toward) in [(&lower, &upper, Vec3::Y), (&upper, &lower, -Vec3::Y)] {
            let mut out = Vec::new();
            convex_manifold(a, b, 0.0, &mut out);
            assert_eq!(out.len(), 1, "{out:?}");
            assert!((out[0].normal - toward).length() < 1e-9, "{out:?}");
            assert!((out[0].separation + depth).abs() < 1e-12, "{out:?}");
            let crossing = Vec3::new(0.0, 0.5 * 2f64.sqrt() - 0.5 * depth, 0.0);
            assert!((out[0].midpoint() - crossing).length() < 1e-9, "{out:?}");
        }
    }

    /// Two boxes of half extents `(length, 0.1, 0.1)` rolled 45 degrees
    /// about x, B's bottom ridge `depth` below A's top ridge and turned by
    /// `angle` about y around the point where they cross, at x = `cross`.
    struct Ridges {
        a: Convex<'static>,
        b: Convex<'static>,
        /// Full separating-axis depth of the pair.
        exact: Real,
        /// Centre of B.
        centre_b: Vec3,
        /// Direction of B's ridge.
        along_b: Vec3,
    }

    /// [`Ridges`] with A's and B's half lengths, and B's centre `offset`
    /// from the crossing along its ridge.
    fn ridges(
        angle: Real,
        depth: Real,
        lengths: (Real, Real),
        cross: Real,
        offset: Real,
    ) -> Ridges {
        let roll = Quat::from_rotation_x(std::f64::consts::FRAC_PI_4);
        let turn = Quat::from_rotation_y(angle);
        let along_b = turn * Vec3::X;
        let top = 0.1 * 2f64.sqrt();
        let centre_b = Vec3::new(cross, 2.0 * top - depth, 0.0) + along_b * offset;
        let (xf_a, xf_b) = (
            Transform::from_rotation(roll),
            Transform::new(centre_b, turn * roll),
        );
        let half = |length: Real| Vec3::new(length, 0.1, 0.1);
        let solid = |length: Real, xf: Transform| {
            let corners: Vec<Vec3> = (0..8)
                .map(|i| {
                    let s = |bit: usize| if i >> bit & 1 == 1 { 1.0 } else { -1.0 };
                    Vec3::new(s(0), s(1), s(2)) * half(length)
                })
                .collect();
            Solid::placed(&Polytope::new(&corners), xf)
        };
        let geometry = |length: Real| ShapeGeometry::Box {
            half_extents: half(length),
        };
        Ridges {
            a: convex(geometry(lengths.0), xf_a),
            b: convex(geometry(lengths.1), xf_b),
            exact: solid(lengths.0, xf_a).depth(&solid(lengths.1, xf_b), 0.0).0,
            centre_b,
            along_b,
        }
    }

    /// The contact the device starts from when its EPA fails: the centre
    /// direction, or the box face along which the pair overlaps less; with
    /// `away`, the face along which it overlaps least.
    fn centre_witness(a: &Convex, b: &Convex, away: bool) -> ContactPoint {
        let scale = a.scale().max(b.scale());
        let towards = (b.core.centre() - a.core.centre()).normalize();
        let start = if away { -towards } else { towards };
        let (normal, point_a) = face_pass(a, b, start, a.core.centre(), scale);
        let separation = separation_along(a, b, normal);
        ContactPoint {
            point_a,
            point_b: point_a + normal * separation,
            normal,
            separation,
        }
    }

    /// The GJK/EPA contact of `a` against `b`, the centre-direction contact
    /// and the best-face contact.
    fn path_witnesses(a: &Convex, b: &Convex) -> [Option<ContactPoint>; 3] {
        [
            closest_contact(a, b, LOOK_AHEAD),
            Some(centre_witness(a, b, false)),
            Some(centre_witness(a, b, true)),
        ]
    }

    /// Manifolds of `a` against `b` from the GJK/EPA contact, from the
    /// centre direction and from the best face, unreduced or reduced.
    fn both_paths(a: &Convex, b: &Convex, reduced: bool) -> [Vec<ContactPoint>; 3] {
        path_witnesses(a, b).map(|witness| {
            let mut out = Vec::new();
            if let Some(witness) = witness {
                witness_points(a, b, witness, LOOK_AHEAD, &mut out);
            }
            if reduced {
                reduce_points(&mut out, 0, a.scale().min(b.scale()));
            }
            out
        })
    }

    /// Sum of the loaded points' normals weighted by their depth, and its
    /// moment about the origin.
    fn push_and_turn(points: &[ContactPoint]) -> (Vec3, Vec3) {
        let loaded = points.iter().filter(|c| c.separation < 0.0);
        loaded.fold((Vec3::ZERO, Vec3::ZERO), |(push, turn), c| {
            let f = c.normal * -c.separation;
            (push + f, turn + c.midpoint().cross(f))
        })
    }

    /// Largest signed distance of `p` past the face planes of a box.
    fn past_faces(shape: &Convex, p: Vec3) -> Real {
        (shape.face_normals().into_iter())
            .map(|f| (p - shape.core.support(f)).dot(f))
            .fold(Real::NEG_INFINITY, Real::max)
    }

    /// Box ridges 10 m long crossing at 0 to 0.1 rad, 1 mm deep and, near
    /// parallel, shallow enough that the edge pair is the separating axis,
    /// in both orders, from GJK/EPA, the centre direction and the best
    /// face: the deepest unreduced point is the full separating-axis depth
    /// within 0.02 mm.
    #[test]
    fn near_parallel_box_ridges_reach_the_separating_axis_depth() {
        let mut wrong = Vec::new();
        for angle in [0.0, 1e-5, 1e-4, 1e-3, 0.019, 0.021, 0.1] {
            let shallow = 0.2 * 5.0 * Real::sin(angle);
            let depths = if shallow > 0.0 && shallow < 1e-3 {
                vec![1e-3, shallow]
            } else {
                vec![1e-3]
            };
            for depth in depths {
                let r = ridges(angle, depth, (5.0, 5.0), 0.0, 0.0);
                for (x, y) in [(&r.a, &r.b), (&r.b, &r.a)] {
                    for (path, raw) in both_paths(x, y, false).iter().enumerate() {
                        let found = deepest(raw);
                        if !((found - r.exact).abs() <= 2e-5) {
                            wrong.push((angle, depth, path, r.exact, found));
                        }
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    /// Box ridges 1 mm deep crossing at 0 to 0.1 rad: equal lengths, a
    /// 10 m ridge under a 40 cm one, 2 m ridges whose overlap starts in the
    /// middle of both, and a 1 m box 20 cm beside the crossing. From
    /// GJK/EPA, the centre direction and the best face, the reduced
    /// manifolds of both orders reach the same depth within 0.02 mm. Where
    /// either order takes an edge contact, both push the boxes apart equally
    /// and turn them equally, and every point lies on both boxes.
    #[test]
    fn crossing_box_ridges_push_alike_in_both_orders() {
        let shapes = [
            ((5.0, 5.0), 0.0, 0.0),
            ((5.0, 0.2), 0.0, 0.0),
            ((1.0, 1.0), 0.5, 0.5),
            ((5.0, 0.5), 0.0, 0.2),
        ];
        let (mut unequal, mut off, mut edges) = (Vec::new(), Vec::new(), 0);
        for (lengths, cross, offset) in shapes {
            for angle in [0.0, 1e-4, 1e-3, 0.01, 0.019, 0.021, 0.1] {
                let r = ridges(angle, 1e-3, lengths, cross, offset);
                let reach = lengths.0.max(lengths.1) + cross.abs() + offset.abs();
                let orders = [(&r.a, &r.b), (&r.b, &r.a)];
                let [forward, backward] = orders.map(|(x, y)| both_paths(x, y, true));
                let [axes_forward, axes_backward] = orders.map(|(x, y)| {
                    path_witnesses(x, y).map(|w| w.map(|w| separating_axis(x, y, w)))
                });
                for path in 0..3 {
                    let (push, turn) = push_and_turn(&forward[path]);
                    let (back, back_turn) = push_and_turn(&backward[path]);
                    let depth = (deepest(&forward[path]), deepest(&backward[path]));
                    let mut edge = false;
                    for ((x, y), axis) in orders
                        .into_iter()
                        .zip([&axes_forward[path], &axes_backward[path]])
                    {
                        let Some(Axis::Edge(e)) = axis else {
                            continue;
                        };
                        edge = true;
                        edges += 1;
                        let mut out = Vec::new();
                        edge_points(x, y, e, LOOK_AHEAD, &mut out);
                        for c in out {
                            let gaps = (past_faces(x, c.point_a), past_faces(y, c.point_b));
                            if gaps.0.abs().max(gaps.1.abs()) > 1e-9 * reach {
                                off.push((lengths, angle, path, c, gaps));
                            }
                        }
                    }
                    let pushed =
                        (push + back).length() > 2e-5 || (turn + back_turn).length() > 2e-5 * reach;
                    if !((depth.0 - depth.1).abs() <= 2e-5) || (edge && pushed) {
                        unequal.push((lengths, angle, path, depth, push, back, turn, back_turn));
                    }
                }
            }
        }
        assert!(unequal.is_empty(), "{unequal:?}");
        assert!(off.is_empty(), "{off:?}");
        assert!(edges >= 12, "{edges} edge contacts");
    }

    /// A 1 m box rolled onto its edge across a 10 m ridge at 0.01 rad, 1 mm
    /// deep, its centre 20 cm beside the crossing along its ridge, in both
    /// orders, from GJK/EPA, the centre direction and the best face: the
    /// loaded points of the reduced manifold all lie on one side of the
    /// box's centre, so the contact lets the box tip as it does on the real
    /// crossing.
    #[test]
    fn a_box_lying_beside_a_ridge_crossing_is_not_held_level() {
        let r = ridges(0.01, 1e-3, (5.0, 0.5), 0.0, 0.2);
        for (x, y) in [(&r.a, &r.b), (&r.b, &r.a)] {
            for (path, out) in both_paths(x, y, true).iter().enumerate() {
                let along: Vec<Real> = (out.iter())
                    .filter(|c| c.separation < 0.0)
                    .map(|c| (c.midpoint() - r.centre_b).dot(r.along_b))
                    .collect();
                let low = along.iter().copied().fold(Real::INFINITY, Real::min);
                let high = along.iter().copied().fold(Real::NEG_INFINITY, Real::max);
                assert!(
                    !along.is_empty() && (high < 0.0 || low > 0.0),
                    "path {path}: {out:?}"
                );
            }
        }
    }

    /// Box ridges 2 m long crossing at 7e-3 rad, 8 mm deep, so that their
    /// wedges still overlap at the ends, from the best face in both orders:
    /// the edge pair gives the normal, and the loaded points of the reduced
    /// manifold span the whole overlap at the depth of the wedges there.
    #[test]
    fn deep_crossing_box_ridges_load_the_whole_overlap() {
        let r = ridges(7e-3, 8e-3, (1.0, 1.0), 0.0, 0.0);
        for (x, y) in [(&r.a, &r.b), (&r.b, &r.a)] {
            let witness = centre_witness(x, y, true);
            assert!(matches!(separating_axis(x, y, witness), Axis::Edge(_)));
            let mut out = Vec::new();
            witness_manifold(x, y, witness, LOOK_AHEAD, &mut out);
            let loaded: Vec<&ContactPoint> = out.iter().filter(|c| c.separation < 0.0).collect();
            let along: Vec<Real> = loaded.iter().map(|c| c.midpoint().x).collect();
            let low = along.iter().copied().fold(Real::INFINITY, Real::min);
            let high = along.iter().copied().fold(Real::NEG_INFINITY, Real::max);
            assert!(low < -0.99 && high > 0.99, "{out:?}");
            for c in loaded {
                let wedge = 8e-3 - c.midpoint().x.abs() * Real::sin(7e-3);
                assert!((-c.separation - wedge).abs() < 2e-5, "{c:?} vs {wedge}");
            }
        }
    }

    /// Two 2 m box ridges crossing at 0.1 rad, 1 mm deep, their overlap
    /// starting in the middle of both, and two at 7e-3 rad, 8 mm deep. The
    /// faces the contacts start from also hold side ridges 14 cm from the
    /// touching ones and parallel to them, with the same edge axis. In both
    /// orders and from GJK/EPA, the centre direction and the best face, every
    /// edge contact takes the touching ridges: both edges lie on their
    /// shapes' supports along the normal, and every loaded point lies within
    /// √2 times the depth of both ridges, as far as the overlap of the two
    /// ridge wedges reaches.
    #[test]
    fn edge_contacts_take_the_touching_ridges_over_parallel_ones() {
        let top = 0.1 * 2f64.sqrt();
        let mut edges = 0;
        for ((angle, depth), cross, offset) in [((0.1, 1e-3), 0.5, 0.5), ((7e-3, 8e-3), 0.0, 0.0)] {
            let r = ridges(angle, depth, (1.0, 1.0), cross, offset);
            let reach = depth * 2f64.sqrt() + 1e-9;
            let lines = [
                (Vec3::new(0.0, top, 0.0), Vec3::X),
                (Vec3::new(cross, top - depth, 0.0), r.along_b),
            ];
            let apart = |p: Vec3, (o, d): (Vec3, Vec3)| ((p - o) - d * (p - o).dot(d)).length();
            for (x, y) in [(&r.a, &r.b), (&r.b, &r.a)] {
                for witness in path_witnesses(x, y).into_iter().flatten() {
                    let Axis::Edge(e) = separating_axis(x, y, witness) else {
                        continue;
                    };
                    edges += 1;
                    let n = e.normal;
                    let below = [e.a.0, e.a.1].map(|p| (x.core.support(n) - p).dot(n));
                    let above = [e.b.0, e.b.1].map(|p| (p - y.core.support(-n)).dot(n));
                    assert!(
                        below.iter().chain(&above).all(|g| g.abs() < 1e-9),
                        "{below:?} {above:?}"
                    );
                    let mut out = Vec::new();
                    witness_manifold(x, y, witness, LOOK_AHEAD, &mut out);
                    for c in out.iter().filter(|c| c.separation < 0.0) {
                        let far = lines.map(|line| apart(c.midpoint(), line));
                        assert!(far.iter().all(|d| *d <= reach), "{far:?} {c:?}");
                    }
                }
            }
        }
        assert!(edges >= 2, "{edges} edge contacts");
    }

    /// Two ridges of the near-parallel sweep, 2 m long and 1 mm deep, turned
    /// from 0.015 to 0.025 rad in 1e-4 rad steps from the best face in both
    /// orders: between neighbouring turns the push and turn of the
    /// reduced manifold change by no more than a step moves the ridge ends.
    #[test]
    fn crossing_box_ridges_push_steadily_through_near_parallel_turns() {
        let mut jumps = Vec::new();
        for order in 0..2 {
            let mut before: Option<(Vec3, Vec3)> = None;
            for k in 0..=100 {
                let angle = 0.015 + k as Real * 1e-4;
                let r = ridges(angle, 1e-3, (1.0, 1.0), 0.0, 0.0);
                let (x, y) = if order == 0 {
                    (&r.a, &r.b)
                } else {
                    (&r.b, &r.a)
                };
                let mut out = Vec::new();
                witness_manifold(x, y, centre_witness(x, y, true), LOOK_AHEAD, &mut out);
                let now = push_and_turn(&out);
                if let Some(last) = before
                    && ((now.0 - last.0).length() > 2e-4 || (now.1 - last.1).length() > 2e-4)
                {
                    jumps.push((order, angle, last, now));
                }
                before = Some(now);
            }
        }
        assert!(jumps.is_empty(), "{jumps:?}");
    }
}
