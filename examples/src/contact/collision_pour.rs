use crate::harness::prelude::*;
use crate::render::draw::Triangle;
use molla_core::BodyId;
use molla_geometry::{CollisionPipeline, convex_hull};
use molla_math::SpatialInertia;
use molla_sim::{BodyParams, Contacts, Control, Heightfield, Model, ModelBuilder, State, TriMesh};
use molla_solvers::{Solver, XpbdSolver};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "collision_pour",
    about: "Sixty mixed shapes pour onto uneven ground and pile up. Dots mark the live contact points.",
    look_for: "nothing sinks or tunnels and the pile comes to rest; dots are live contacts \
               (yellow to red by overlap, with a normal tick), rings are speculative ones.",
    view: View::Orbit {
        start: camera([0.0, 0.7, 0.0], 7.8, -0.95, 0.5),
        rate: 0.05,
    },
    seconds: 12.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const SUBSTEPS: usize = 8;
const ITERATIONS: usize = 8;
const FRICTION: Real = 0.8;
const ROLLING: Real = 0.05;
const RESTITUTION: Real = 0.05;
const MARGIN: Real = 0.01;
const DENSITY: Real = 800.0;
const HALF_X: Real = 4.0;
const HALF_Z: Real = 2.0;
const MESH_CELLS: (u32, u32) = (24, 24);
const FIELD_CELLS: (u32, u32) = (32, 24);
/// Height of both terrains above the gallery floor (m).
const LIFT: Real = 0.25;
/// Window at the end of the run over which the pile must be at rest (s).
const REST_WINDOW: Real = 2.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Hull,
    Capsule,
    Cylinder,
    Box,
    Sphere,
}

const CYCLE: [Kind; 10] = [
    Kind::Hull,
    Kind::Capsule,
    Kind::Box,
    Kind::Cylinder,
    Kind::Hull,
    Kind::Capsule,
    Kind::Box,
    Kind::Cylinder,
    Kind::Hull,
    Kind::Sphere,
];

impl Kind {
    fn color(self) -> Color32 {
        match self {
            Self::Hull => Color32::from_rgb(206, 124, 70),
            Self::Capsule => Color32::from_rgb(58, 196, 188),
            Self::Cylinder => Color32::from_rgb(160, 122, 238),
            Self::Box => Color32::from_rgb(82, 146, 238),
            Self::Sphere => Color32::from_rgb(238, 228, 210),
        }
    }
}

struct Rng(u64);

impl Rng {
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
        Vec3::new(
            self.range(-1.0, 1.0),
            self.range(-1.0, 1.0),
            self.range(-1.0, 1.0),
        )
        .normalize_or(Vec3::Y)
    }
}

enum Geometry {
    Hull(Vec<Vec3>, Vec<[u32; 3]>),
    Capsule(Real, Real),
    Cylinder(Real, Real),
    Box(Vec3),
    Sphere(Real),
}

impl Geometry {
    fn random(kind: Kind, rng: &mut Rng) -> Result<Self> {
        Ok(match kind {
            Kind::Hull => {
                let radii = Vec3::new(
                    rng.range(0.15, 0.23),
                    rng.range(0.11, 0.18),
                    rng.range(0.15, 0.23),
                );
                let cloud: Vec<Vec3> = (0..16)
                    .map(|_| rng.direction() * radii * rng.range(0.85, 1.1))
                    .collect();
                let hull = convex_hull(&cloud);
                if hull.is_empty() {
                    return Err("degenerate rock hull".into());
                }
                let (_, centroid, _) = hull_mass(&hull.vertices, &hull.faces);
                let vertices = hull.vertices.iter().map(|v| *v - centroid).collect();
                Self::Hull(vertices, hull.faces)
            }
            Kind::Capsule => Self::Capsule(rng.range(0.12, 0.19), rng.range(0.07, 0.10)),
            Kind::Cylinder => Self::Cylinder(rng.range(0.06, 0.14), rng.range(0.10, 0.16)),
            Kind::Box => Self::Box(Vec3::new(
                rng.range(0.08, 0.17),
                rng.range(0.08, 0.17),
                rng.range(0.08, 0.17),
            )),
            Kind::Sphere => Self::Sphere(rng.range(0.10, 0.14)),
        })
    }

    fn inertia(&self) -> SpatialInertia {
        let (mass, inertia) = match self {
            Self::Hull(vertices, faces) => {
                let (volume, _, unit) = hull_mass(vertices, faces);
                (DENSITY * volume, unit * DENSITY)
            }
            Self::Capsule(h, r) => {
                let (h, r) = (*h, *r);
                let tube = DENSITY * PI * r * r * 2.0 * h;
                let caps = DENSITY * 4.0 / 3.0 * PI * r * r * r;
                let axial = tube * r * r / 2.0 + caps * 0.4 * r * r;
                let across = tube * (r * r / 4.0 + h * h / 3.0)
                    + caps * (0.4 * r * r + h * h + 0.75 * h * r);
                (
                    tube + caps,
                    Mat3::from_diagonal(Vec3::new(across, axial, across)),
                )
            }
            Self::Cylinder(h, r) => {
                let m = DENSITY * PI * r * r * 2.0 * h;
                let across = m * (3.0 * r * r + 4.0 * h * h) / 12.0;
                (
                    m,
                    Mat3::from_diagonal(Vec3::new(across, m * r * r / 2.0, across)),
                )
            }
            Self::Box(half) => {
                let m = DENSITY * 8.0 * half.x * half.y * half.z;
                let s = *half * *half;
                (
                    m,
                    Mat3::from_diagonal(Vec3::new(s.y + s.z, s.x + s.z, s.x + s.y) * (m / 3.0)),
                )
            }
            Self::Sphere(r) => {
                let m = DENSITY * 4.0 / 3.0 * PI * r * r * r;
                (m, Mat3::from_diagonal(Vec3::splat(0.4 * m * r * r)))
            }
        };
        SpatialInertia {
            mass,
            com: Vec3::ZERO,
            inertia,
        }
    }

    fn attach(&self, builder: &mut ModelBuilder, body: BodyId) -> Result<u32> {
        let local = Transform::IDENTITY;
        let shape = match self {
            Self::Hull(vertices, _) => {
                let hull = builder.add_hull(vertices.clone());
                builder.add_shape_convex_hull(body, hull, local)?
            }
            Self::Capsule(h, r) => builder.add_shape_capsule(body, *h, *r, local)?,
            Self::Cylinder(h, r) => builder.add_shape_cylinder(body, *h, *r, local)?,
            Self::Box(half) => builder.add_shape_box(body, *half, local)?,
            Self::Sphere(r) => builder.add_shape_sphere(body, *r, local)?,
        };
        builder.set_shape_margin(shape, MARGIN)?;
        builder.set_shape_friction_modes(shape, ROLLING, ROLLING)?;
        Ok(shape.0)
    }

    fn draw(&self, canvas: &mut Canvas, pose: Transform, color: Color32) {
        match self {
            Self::Hull(vertices, faces) => {
                for face in faces {
                    canvas.triangles.push(Triangle {
                        p: face.map(|i| pose.transform_point(vertices[i as usize])),
                        color,
                        material: 0.0,
                        surface: None,
                    });
                }
            }
            Self::Capsule(h, r) => canvas.capsule_frame(pose, *h, *r, color),
            Self::Cylinder(h, r) => {
                let axis = pose.rotation * Vec3::Y * *h;
                canvas.cylinder(pose.position - axis, pose.position + axis, *r, color);
            }
            Self::Box(half) => canvas.cuboid(pose, *half, color),
            Self::Sphere(r) => canvas.ball(pose.position, *r, color),
        }
    }
}

/// Volume, centroid and unit-density inertia about the centroid of a closed CCW-outward mesh.
fn hull_mass(vertices: &[Vec3], faces: &[[u32; 3]]) -> (Real, Vec3, Mat3) {
    let outer = |a: Vec3, b: Vec3| Mat3::from_cols(a * b.x, a * b.y, a * b.z);
    let origin = vertices.iter().copied().sum::<Vec3>() / vertices.len().max(1) as Real;
    let mut volume = 0.0;
    let mut first = Vec3::ZERO;
    let mut second = Mat3::ZERO;
    for face in faces {
        let [a, b, c] = face.map(|i| vertices[i as usize] - origin);
        let v = a.dot(b.cross(c)) / 6.0;
        let s = a + b + c;
        volume += v;
        first += s * (v / 4.0);
        second += (outer(a, a) + outer(b, b) + outer(c, c) + outer(s, s)) * (v / 20.0);
    }
    let centroid = first / volume;
    let central = second - outer(centroid, centroid) * volume;
    let trace = central.x_axis.x + central.y_axis.y + central.z_axis.z;
    (
        volume,
        origin + centroid,
        Mat3::from_diagonal(Vec3::splat(trace)) - central,
    )
}

fn bowl(x: Real, z: Real) -> Real {
    let (u, w) = (x / HALF_X, z / HALF_Z);
    0.30 * u.powi(4) + 0.25 * w.powi(4) + 0.45 * (u.powi(8) + w.powi(8))
}

/// Weight that fades both terrains' own relief to zero at the x = 0 seam.
fn seam(x: Real) -> Real {
    let t = (x.abs() / 1.2).min(1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mesh_height(x: Real, z: Real) -> Real {
    let hills = 0.12 * (1.3 * x + 0.3).sin() * (1.1 * z).cos() + 0.04 * (2.0 * x - 1.1 * z).cos();
    bowl(x, z) + seam(x) * hills
}

fn field_height(x: Real, z: Real) -> Real {
    let bump = |dx: Real, dz: Real, s: Real| (-(dx * dx + dz * dz) / s).exp();
    let relief = 0.22 * bump(x - 2.1, z - 0.7, 0.50) + 0.16 * bump(x - 3.0, z + 0.8, 0.35)
        - 0.10 * bump(x - 1.4, z + 0.6, 0.50)
        + 0.02 * (5.0 * x).sin() * (4.0 * z).sin();
    bowl(x, z) + seam(x) * relief
}

fn grid(cells: (u32, u32), x0: Real, height: fn(Real, Real) -> Real) -> Heightfield {
    let (nx, nz) = (cells.0 + 1, cells.1 + 1);
    let cell_size = HALF_X / Real::from(cells.0);
    let cell_size_z = 2.0 * HALF_Z / Real::from(cells.1);
    let heights = (0..nz)
        .flat_map(|j| {
            (0..nx).map(move |i| {
                height(
                    x0 + Real::from(i) * cell_size,
                    -HALF_Z + Real::from(j) * cell_size_z,
                )
            })
        })
        .collect();
    Heightfield {
        nx,
        nz,
        cell_size,
        cell_size_z,
        origin: Vec3::new(x0, LIFT, -HALF_Z),
        heights,
    }
}

/// Triangle mesh over the same samples and with the same split as `Heightfield::cell_triangles`.
fn grid_mesh(field: &Heightfield) -> TriMesh {
    let nx = field.nx;
    let vertices = (0..field.nz)
        .flat_map(|j| (0..nx).map(move |i| field.vertex(i, j)))
        .collect();
    let mut indices = Vec::new();
    for j in 0..field.nz - 1 {
        for i in 0..nx - 1 {
            let k = |di: u32, dj: u32| (j + dj) * nx + i + di;
            indices.push([k(0, 0), k(0, 1), k(1, 0)]);
            indices.push([k(0, 1), k(1, 1), k(1, 0)]);
        }
    }
    TriMesh { vertices, indices }
}

fn terrain_color(base: Color32, i: u32, j: u32, half: usize, p: &[Vec3; 3]) -> Color32 {
    let lift = p.iter().map(|q| q.y).sum::<Real>() / 3.0 - LIFT;
    let checker = if (i + j).is_multiple_of(2) { 1.0 } else { 0.9 };
    let split = if half == 0 { 1.0 } else { 0.95 };
    let f = checker * split * (0.82 + 0.4 * lift);
    let s = |v: u8| (Real::from(v) * f).clamp(0.0, 255.0) as u8;
    Color32::from_rgb(s(base.r()), s(base.g()), s(base.b()))
}

/// Largest value of the concave `f` on the segment from `a` to `b`.
fn deepest_on(a: Vec3, b: Vec3, f: impl Fn(Vec3) -> Real) -> Real {
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..40 {
        let (m1, m2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
        if f(a.lerp(b, m1)) < f(a.lerp(b, m2)) {
            lo = m1;
        } else {
            hi = m2;
        }
    }
    f(a.lerp(b, 0.5 * (lo + hi))).max(f(a)).max(f(b))
}

/// Distance from `p` to the closest point of triangle `t`.
fn triangle_distance(p: Vec3, t: [Vec3; 3]) -> Real {
    let [a, b, c] = t;
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length();
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (p - (a + ab * (d1 / (d1 - d3)))).length();
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (p - (a + ac * (d2 / (d2 - d6)))).length();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length();
    }
    let scale = 1.0 / (va + vb + vc);
    (p - (a + ab * (vb * scale) + ac * (vc * scale))).length()
}

/// Distance from `p` to the closest point of the segment from `a` to `b`.
fn segment_distance(p: Vec3, a: Vec3, b: Vec3) -> Real {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
    (p - (a + ab * t)).length()
}

/// A piece's surface for overlap measurement, in body coordinates: the vertices and
/// edges that, swept by `radius`, bound the shape, and the face planes of a box or hull.
struct Surface {
    points: Vec<Vec3>,
    edges: Vec<[Vec3; 2]>,
    radius: Real,
    bound: Real,
    planes: Vec<(Vec3, Real)>,
}

impl Surface {
    fn new(geometry: &Geometry) -> Self {
        let mut surface = Self {
            points: Vec::new(),
            edges: Vec::new(),
            radius: 0.0,
            bound: 0.0,
            planes: Vec::new(),
        };
        match geometry {
            Geometry::Sphere(r) => {
                surface.points.push(Vec3::ZERO);
                surface.radius = *r;
            }
            Geometry::Capsule(h, r) => {
                surface.edges.push([Vec3::NEG_Y * *h, Vec3::Y * *h]);
                surface.radius = *r;
            }
            Geometry::Box(half) => {
                let corner = |k: usize| {
                    let s = |bit: usize| if k >> bit & 1 == 1 { 1.0 } else { -1.0 };
                    Vec3::new(s(0) * half.x, s(1) * half.y, s(2) * half.z)
                };
                surface.points = (0..8).map(corner).collect();
                for (axis, extent) in [(Vec3::X, half.x), (Vec3::Y, half.y), (Vec3::Z, half.z)] {
                    surface.planes.extend([(axis, extent), (-axis, extent)]);
                }
                for k in 0..8 {
                    for bit in 0..3 {
                        if k >> bit & 1 == 0 {
                            surface.edges.push([corner(k), corner(k | 1 << bit)]);
                        }
                    }
                }
            }
            Geometry::Cylinder(h, r) => {
                let rim = |k: usize, y: Real| {
                    let angle = TAU * k as Real / 96.0;
                    Vec3::new(r * angle.cos(), y, r * angle.sin())
                };
                for k in 0..96 {
                    surface.points.extend([rim(k, -*h), rim(k, *h)]);
                    surface.edges.push([rim(k, -*h), rim(k, *h)]);
                    for y in [-*h, *h] {
                        surface.edges.push([rim(k, y), rim(k + 1, y)]);
                    }
                }
            }
            Geometry::Hull(vertices, faces) => {
                surface.points = vertices.clone();
                for f in faces {
                    for k in 0..3 {
                        let (i, j) = (f[k], f[(k + 1) % 3]);
                        if i < j {
                            surface
                                .edges
                                .push([vertices[i as usize], vertices[j as usize]]);
                        }
                    }
                    let [a, b, c] = f.map(|i| vertices[i as usize]);
                    let n = (b - a).cross(c - a).normalize();
                    surface.planes.push((n, n.dot(a)));
                }
            }
        }
        surface.bound = surface
            .points
            .iter()
            .chain(surface.edges.iter().flatten())
            .map(|q| q.length())
            .fold(0.0, Real::max)
            + surface.radius;
        surface
    }
}

impl Geometry {
    /// Signed distance from `p`, in body coordinates, to the surface. Exact inside, and
    /// outside wherever it is below `reach`; past `reach` a hull reports a lower bound.
    /// Convex in `p` for every shape when `reach` is infinite or zero.
    fn signed_distance(&self, surface: &Surface, p: Vec3, reach: Real) -> Real {
        match self {
            Self::Sphere(r) => p.length() - r,
            Self::Capsule(h, r) => (p - Vec3::new(0.0, p.y.clamp(-h, *h), 0.0)).length() - r,
            Self::Cylinder(h, r) => {
                let (dx, dy) = (Real::hypot(p.x, p.z) - r, p.y.abs() - h);
                dx.max(dy).min(0.0) + Real::hypot(dx.max(0.0), dy.max(0.0))
            }
            Self::Box(half) => {
                let q = p.abs() - *half;
                q.max(Vec3::ZERO).length() + q.x.max(q.y).max(q.z).min(0.0)
            }
            Self::Hull(vertices, faces) => {
                let plane = surface
                    .planes
                    .iter()
                    .map(|(n, d)| n.dot(p) - d)
                    .fold(Real::NEG_INFINITY, Real::max);
                if plane <= 0.0 || plane >= reach {
                    return plane;
                }
                faces
                    .iter()
                    .map(|f| triangle_distance(p, f.map(|i| vertices[i as usize])))
                    .fold(Real::INFINITY, Real::min)
            }
        }
    }
}

/// Depth of `p` swept by `radius` below the terrain surface under it.
fn terrain_depth(grids: &[Heightfield; 2], p: Vec3, radius: Real) -> Option<Real> {
    let field = &grids[usize::from(p.x >= 0.0)];
    let (height, _) = field.height_and_normal(p.x, p.z)?;
    if p.y - height > 2.0 * radius {
        return None;
    }
    let reach = if p.y < height { height - p.y } else { radius };
    let i = ((p.x - field.origin.x) / field.cell_size).floor() as i64;
    let j = ((p.z - field.origin.z) / field.cell_size_z).floor() as i64;
    let span = (reach / field.cell_size.min(field.cell_size_z)).ceil() as i64;
    let mut nearest = Real::INFINITY;
    for cj in (j - span).max(0)..=j + span {
        for ci in (i - span).max(0)..=i + span {
            for t in field
                .cell_triangles(ci as u32, cj as u32)
                .into_iter()
                .flatten()
            {
                nearest = nearest.min(triangle_distance(p, t));
            }
        }
    }
    Some(radius + if p.y < height { nearest } else { -nearest })
}

/// Deepest overlap between `piece` at `pose` and the terrain: its vertices and core below
/// the surface, and terrain edges inside it.
fn terrain_overlap(grids: &[Heightfield; 2], piece: &Piece, pose: Transform) -> Real {
    let surface = &piece.surface;
    let mut deepest = Real::NEG_INFINITY;
    let mut below = |p: Vec3| {
        if let Some(depth) = terrain_depth(grids, pose.transform_point(p), surface.radius) {
            deepest = deepest.max(depth);
        }
    };
    surface.points.iter().for_each(|p| below(*p));
    for [a, b] in &surface.edges {
        if surface.radius > 0.0 {
            (0..=32).for_each(|k| below(a.lerp(*b, k as Real / 32.0)));
        }
    }
    let field = &grids[usize::from(pose.position.x >= 0.0)];
    let reach = Vec3::splat(surface.bound);
    let (lo, hi) = (
        pose.position - reach - field.origin,
        pose.position + reach - field.origin,
    );
    let cell = |x: Real, size: Real| (x / size).floor().max(0.0) as u32;
    let inverse = pose.inverse();
    let inside = |x: Vec3| -piece.geometry.signed_distance(surface, x, 0.0);
    for j in cell(lo.z, field.cell_size_z)..=cell(hi.z, field.cell_size_z) {
        for i in cell(lo.x, field.cell_size)..=cell(hi.x, field.cell_size) {
            for [a, b, c] in field.cell_triangles(i, j).into_iter().flatten() {
                for (p, q) in [(a, b), (b, c), (c, a)] {
                    let (p, q) = (inverse.transform_point(p), inverse.transform_point(q));
                    if segment_distance(Vec3::ZERO, p, q) < surface.bound {
                        deepest = deepest.max(deepest_on(p, q, inside));
                    }
                }
            }
        }
    }
    deepest
}

/// Deepest overlap of `from` at `a` into `to` at `b`: its vertices and edges, swept by its
/// radius, against the exact distance to the other surface.
fn body_overlap(from: &Piece, a: Transform, to: &Piece, b: Transform) -> Real {
    let local = b.inverse().compose(&a);
    let radius = from.surface.radius;
    let reach = if radius > 0.0 { Real::INFINITY } else { 0.0 };
    let depth = |p: Vec3| radius - to.geometry.signed_distance(&to.surface, p, reach);
    let near = to.surface.bound + radius;
    let mut deepest = Real::NEG_INFINITY;
    for p in &from.surface.points {
        let p = local.transform_point(*p);
        if p.length() < near {
            deepest = deepest.max(depth(p));
        }
    }
    for [p, q] in &from.surface.edges {
        let (p, q) = (local.transform_point(*p), local.transform_point(*q));
        if segment_distance(Vec3::ZERO, p, q) < near {
            deepest = deepest.max(deepest_on(p, q, depth));
        }
    }
    deepest
}

/// Exact penetration depth of two convex polytopes: the least overlap of their projections
/// over the face normals of both and the cross products of their edge directions.
fn polytope_depth(a: &Surface, ta: Transform, b: &Surface, tb: Transform) -> Real {
    let world = |s: &Surface, t: Transform| -> (Vec<Vec3>, Vec<Vec3>) {
        let points = s.points.iter().map(|&p| t.transform_point(p)).collect();
        let edges = s
            .edges
            .iter()
            .map(|[p, q]| t.rotation * (*q - *p))
            .collect();
        (points, edges)
    };
    let ((pa, ea), (pb, eb)) = (world(a, ta), world(b, tb));
    let faces = (a.planes.iter().map(|(n, _)| ta.rotation * *n))
        .chain(b.planes.iter().map(|(n, _)| tb.rotation * *n));
    let crossed = ea.iter().flat_map(|u| eb.iter().map(move |v| u.cross(*v)));
    let span = |points: &[Vec3], d: Vec3| {
        points
            .iter()
            .map(|p| p.dot(d))
            .fold((Real::INFINITY, Real::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            })
    };
    faces
        .chain(crossed)
        .filter(|axis| axis.length() > 1e-12)
        .map(|axis| {
            let d = axis.normalize();
            let ((la, ha), (lb, hb)) = (span(&pa, d), span(&pb, d));
            (ha - lb).min(hb - la)
        })
        .fold(Real::INFINITY, Real::min)
}

/// Deepest overlap of two pieces: the exact penetration depth when both are polytopes and
/// overlap, otherwise the deepest point of either surface inside the other.
fn pair_overlap(a: &Piece, ta: Transform, b: &Piece, tb: Transform) -> Real {
    let points = body_overlap(a, ta, b, tb).max(body_overlap(b, tb, a, ta));
    let polytope = |s: &Surface| !s.planes.is_empty() && s.radius == 0.0;
    if points > 0.0 && polytope(&a.surface) && polytope(&b.surface) {
        polytope_depth(&a.surface, ta, &b.surface, tb)
    } else {
        points
    }
}

struct Piece {
    body: usize,
    shape: u32,
    geometry: Geometry,
    surface: Surface,
    color: Color32,
}

struct Pour {
    model: Model,
    pieces: Vec<Piece>,
    terrain: Vec<([Vec3; 3], Color32)>,
    grids: [Heightfield; 2],
    current: State,
    next: State,
    control: Control,
    contacts: Contacts,
    pipeline: CollisionPipeline,
    solver: XpbdSolver,
    time: Real,
    energy_scale: Real,
    deepest_terrain: Real,
    deepest_body: Real,
    sunk: usize,
    rest_speed: Real,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut builder = ModelBuilder::new();
    builder.set_default_friction(FRICTION)?;
    builder.set_default_restitution(RESTITUTION)?;

    let mesh_grid = grid(MESH_CELLS, -HALF_X, mesh_height);
    let field = grid(FIELD_CELLS, 0.0, field_height);
    let mesh = grid_mesh(&mesh_grid);
    let mut terrain = Vec::new();
    let sand = Color32::from_rgb(190, 152, 104);
    for (t, tri) in mesh.indices.iter().enumerate() {
        let cell = (t / 2) as u32;
        let p = tri.map(|k| mesh.vertices[k as usize]);
        let color = terrain_color(sand, cell % MESH_CELLS.0, cell / MESH_CELLS.0, t % 2, &p);
        terrain.push((p, color));
    }
    let moss = Color32::from_rgb(112, 152, 126);
    for j in 0..field.nz - 1 {
        for i in 0..field.nx - 1 {
            if let Some(tris) = field.cell_triangles(i, j) {
                for (half, p) in tris.into_iter().enumerate() {
                    terrain.push((p, terrain_color(moss, i, j, half, &p)));
                }
            }
        }
    }
    let mesh_id = builder.add_mesh(mesh);
    let mesh_shape = builder.add_shape_trimesh(BodyId::NONE, mesh_id, Transform::IDENTITY)?;
    let field_id = builder.add_heightfield(field.clone());
    let field_shape = builder.add_shape_heightfield(BodyId::NONE, field_id, Transform::IDENTITY)?;
    builder.set_shape_margin(mesh_shape, MARGIN)?;
    builder.set_shape_margin(field_shape, MARGIN)?;

    let mut rng = Rng(0x5eed_c011_1de5);
    let mut pieces = Vec::new();
    let mut energy_scale = 0.0;
    for zone in 0..2 {
        let cx = if zone == 0 { -2.0 } else { 2.0 };
        for layer in 0..5 {
            let y = 1.6 + 1.0 * layer as Real;
            let (sx, sz) = if layer % 2 == 0 {
                (-0.1, -0.08)
            } else {
                (0.22, 0.16)
            };
            for slot in 0..6 {
                let kind = CYCLE[(layer * 6 + slot + 3 * zone) % CYCLE.len()];
                let position = Vec3::new(
                    cx + 0.62 * ((slot % 3) as Real - 1.0) + sx + rng.range(-0.05, 0.05),
                    y + rng.range(-0.1, 0.1),
                    0.7 * ((slot / 3) as Real - 0.5) + sz + rng.range(-0.05, 0.05),
                );
                let rotation = Quat::from_axis_angle(rng.direction(), rng.range(0.0, TAU));
                let geometry = Geometry::random(kind, &mut rng)?;
                let inertia = geometry.inertia();
                energy_scale += inertia.mass * 9.81 * position.y;
                let body = builder.add_body(
                    BodyParams::new()
                        .with_spatial_inertia(inertia)
                        .with_pose(Transform::new(position, rotation)),
                );
                let shape = geometry.attach(&mut builder, body)?;
                pieces.push(Piece {
                    body: body.index(),
                    shape,
                    surface: Surface::new(&geometry),
                    geometry,
                    color: palette::mix(kind.color(), Color32::BLACK, rng.range(-0.08, 0.18)),
                });
            }
        }
    }

    let model = builder.build()?;
    let current = model.state()?;
    let next = model.state()?;
    let control = model.control();
    let mut pipeline = CollisionPipeline::new();
    pipeline.set_speculative_time(1.0 / (30.0 * SUBSTEPS as Real));
    Ok(Box::new(Pour {
        model,
        pieces,
        terrain,
        grids: [mesh_grid, field],
        current,
        next,
        control,
        contacts: Contacts::with_capacity(1024),
        pipeline,
        solver: XpbdSolver::new_cpu().with_iterations(ITERATIONS),
        time: 0.0,
        energy_scale,
        deepest_terrain: 0.0,
        deepest_body: 0.0,
        sunk: 0,
        rest_speed: 0.0,
    }))
}

impl Pour {
    /// Terrain height directly below `p`, if `p` lies over either terrain.
    fn ground(&self, p: Vec3) -> Option<Real> {
        self.grids[usize::from(p.x >= 0.0)]
            .height_and_normal(p.x, p.z)
            .map(|(h, _)| h)
    }

    /// Deepest overlap of the current poses, measured from the shapes' own surfaces
    /// rather than from the contacts: terrain pairs, body pairs.
    fn overlaps(&self) -> Result<(Real, Real)> {
        let poses = self.current.body_q.host()?;
        let mut deepest: (Real, Real) = (0.0, 0.0);
        for piece in &self.pieces {
            let pose = poses[piece.body];
            let low = self.ground(pose.position).is_some_and(|h| {
                pose.position.y - piece.surface.bound - h < 2.0 * piece.surface.radius
            });
            if low {
                deepest.0 = deepest.0.max(terrain_overlap(&self.grids, piece, pose));
            }
        }
        for (i, a) in self.pieces.iter().enumerate() {
            for b in &self.pieces[i + 1..] {
                let (ta, tb) = (poses[a.body], poses[b.body]);
                if (ta.position - tb.position).length() < a.surface.bound + b.surface.bound {
                    deepest.1 = deepest.1.max(pair_overlap(a, ta, b, tb));
                }
            }
        }
        Ok(deepest)
    }

    fn poses(&self) -> Vec<Transform> {
        self.current
            .body_q
            .host()
            .map(<[Transform]>::to_vec)
            .unwrap_or_default()
    }

    /// Bodies whose centre has left the footprint of both terrains.
    fn over_edge(&self) -> usize {
        let poses = self.poses();
        self.pieces
            .iter()
            .filter(|p| {
                poses
                    .get(p.body)
                    .is_some_and(|q| self.ground(q.position).is_none())
            })
            .count()
    }

    /// Fastest linear speed of the bodies over either terrain.
    fn top_speed(&self) -> Real {
        let poses = self.poses();
        self.current.body_qd.host().map_or(Real::NAN, |qd| {
            self.pieces
                .iter()
                .filter(|p| {
                    poses
                        .get(p.body)
                        .is_some_and(|q| self.ground(q.position).is_some())
                })
                .map(|p| qd[p.body].linear.length())
                .fold(0.0, Real::max)
        })
    }

    fn energy(&self) -> Result<Real> {
        let (q, qd) = (self.current.body_q.host()?, self.current.body_qd.host()?);
        let mass = self.model.body_mass.host()?;
        let inertia = self.model.body_inertia.host()?;
        Ok(self
            .pieces
            .iter()
            .map(|p| {
                let (pose, v, m) = (q[p.body], qd[p.body], mass[p.body]);
                let world = Mat3::from_quat(pose.rotation)
                    * inertia[p.body]
                    * Mat3::from_quat(pose.rotation).transpose();
                0.5 * m * v.linear.length_squared()
                    + 0.5 * v.angular.dot(world * v.angular)
                    + m * 9.81 * pose.position.y
            })
            .sum())
    }

    /// Camera-facing contact marker, pulled towards the camera so it shows over the bodies.
    fn marker(canvas: &mut Canvas, eye: Vec3, p: Vec3, normal: Vec3, color: Color32, ring: bool) {
        let to_eye = (eye - p).normalize_or(Vec3::Y);
        let q = p + to_eye * 0.25;
        let right = Vec3::Y.cross(to_eye).normalize_or(Vec3::X);
        let up = to_eye.cross(right);
        let mut quad = |a: Vec3, b: Vec3, c: Vec3, d: Vec3| {
            for p in [[a, b, c], [a, c, d]] {
                let facing = (p[1] - p[0]).cross(p[2] - p[0]).dot(to_eye) > 0.0;
                canvas.triangles.push(Triangle {
                    p: if facing { p } else { [p[0], p[2], p[1]] },
                    color,
                    material: 14.0,
                    surface: None,
                });
            }
        };
        let around = |k: usize, r: Real| {
            let t = TAU * k as Real / 8.0;
            q + (right * t.cos() + up * t.sin()) * r
        };
        if ring {
            for k in 0..8 {
                quad(
                    around(k, 0.022),
                    around(k + 1, 0.022),
                    around(k + 1, 0.03),
                    around(k, 0.03),
                );
            }
            return;
        }
        for k in 0..8 {
            quad(q, around(k, 0.028), around(k + 1, 0.028), q);
        }
        let up_normal = if normal.y < 0.0 { -normal } else { normal };
        let tip = p + up_normal * 0.08;
        let tip = tip + (eye - tip).normalize_or(Vec3::Y) * 0.25;
        let side = (tip - q).cross(to_eye).normalize_or(Vec3::X) * 0.006;
        quad(q - side, tip - side, tip + side, q + side);
    }
}

impl Scene for Pour {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as Real;
        for _ in 0..SUBSTEPS {
            self.pipeline
                .collide(&self.model, &self.current, &mut self.contacts)?;
            self.solver.step(
                &self.model,
                &self.current,
                &self.control,
                &self.contacts,
                h,
                &mut self.next,
            )?;
            std::mem::swap(&mut self.current, &mut self.next);
            self.time += h;
            let (terrain, body) = self.overlaps()?;
            self.deepest_terrain = self.deepest_terrain.max(terrain);
            self.deepest_body = self.deepest_body.max(body);
        }
        let poses = self.poses();
        let sunk = self
            .pieces
            .iter()
            .filter(|p| {
                let at = poses[p.body].position;
                self.ground(at).is_some_and(|h| at.y < h)
            })
            .count();
        self.sunk = self.sunk.max(sunk);
        if self.time > SPEC.seconds - REST_WINDOW {
            self.rest_speed = self.rest_speed.max(self.top_speed());
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (p, color) in &self.terrain {
            canvas.triangles.push(Triangle {
                p: *p,
                color: *color,
                material: 10.0,
                surface: None,
            });
        }
        let poses = self.poses();
        for piece in &self.pieces {
            piece.geometry.draw(canvas, poses[piece.body], piece.color);
        }
        let view = SPEC.view.at(self.time);
        let forward = Vec3::new(
            view.yaw.sin() * view.pitch.cos(),
            view.pitch.sin(),
            view.yaw.cos() * view.pitch.cos(),
        );
        let eye = view.target + forward * view.distance;
        let (mut active, mut speculative) = (0, 0);
        if let (Ok(point), Ok(normal), Ok(depth)) = (
            self.contacts.point.host(),
            self.contacts.normal.host(),
            self.contacts.depth.host(),
        ) {
            for c in 0..self.contacts.count as usize {
                if depth[c] >= 0.0 {
                    active += 1;
                    let overlap = -self.contacts.dist.get(c).copied().unwrap_or(0.0);
                    let heat = (overlap / 0.004).clamp(0.0, 1.0);
                    let color = palette::mix(
                        Color32::from_rgb(255, 230, 96),
                        Color32::from_rgb(255, 58, 46),
                        heat,
                    );
                    Self::marker(canvas, eye, point[c], normal[c], color, false);
                } else {
                    speculative += 1;
                    let color = Color32::from_rgb(110, 150, 186);
                    Self::marker(canvas, eye, point[c], normal[c], color, true);
                }
            }
        }
        canvas.text(format!(
            "contacts       {active:5} active {speculative:5} speculative"
        ));
        canvas.text(format!("top speed      {:8.3} m/s", self.top_speed()));
        canvas.text(format!("over the edge  {:5} bodies", self.over_edge()));
        canvas.text(format!(
            "deepest overlap {:7.2} mm terrain {:6.2} mm body",
            self.deepest_terrain * 1e3,
            self.deepest_body * 1e3
        ));
        canvas.text(format!(
            "step 1/{:.0} s, {ITERATIONS} iterations, mu {FRICTION}, margin {:.0} mm",
            30.0 * SUBSTEPS as Real,
            MARGIN * 1e3
        ));
    }

    fn sample(&self) -> Result<Sample> {
        let poses = self.poses();
        let finite = poses.len() == self.model.body_count
            && poses
                .iter()
                .all(|p| p.position.is_finite() && p.rotation.is_finite());
        let (terrain, _) = self.overlaps()?;
        Ok(Sample {
            finite,
            energy: Some(Energy {
                total: self.energy()?,
                scale: self.energy_scale,
            }),
            clearance: (self.contacts.count > 0).then_some(-terrain),
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_most(
                "deepest terrain overlap",
                self.deepest_terrain * 1e3,
                10.0,
                "mm",
            ),
            Check::at_most("deepest body overlap", self.deepest_body * 1e3, 10.0, "mm"),
            Check::at_most("centres below the terrain", self.sunk as f64, 0.0, ""),
            Check::at_most("top speed over the last 2 s", self.rest_speed, 0.1, "m/s"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(geometry: Geometry) -> Piece {
        Piece {
            body: 0,
            shape: 0,
            surface: Surface::new(&geometry),
            geometry,
            color: Color32::WHITE,
        }
    }

    fn cube_hull(half: Real) -> Geometry {
        let corners: Vec<Vec3> = (0..8)
            .map(|k| {
                let s = |bit: usize| if k >> bit & 1 == 1 { half } else { -half };
                Vec3::new(s(0), s(1), s(2))
            })
            .collect();
        let hull = convex_hull(&corners);
        Geometry::Hull(hull.vertices, hull.faces)
    }

    /// Flat terrain at height zero over x and z in [-1, 1], its sample at the origin raised
    /// by `spike`.
    fn flat(spike: Real) -> [Heightfield; 2] {
        let mut heights = vec![0.0; 21 * 21];
        heights[10 * 21 + 10] = spike;
        let field = Heightfield {
            nx: 21,
            nz: 21,
            cell_size: 0.1,
            cell_size_z: 0.1,
            origin: Vec3::new(-1.0, 0.0, -1.0),
            heights,
        };
        [field.clone(), field]
    }

    fn close(a: Real, b: Real) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn triangle_distance_covers_face_edge_and_vertex() {
        let t = [Vec3::ZERO, Vec3::X, Vec3::Z];
        assert!(close(triangle_distance(Vec3::new(0.2, 0.5, 0.2), t), 0.5));
        assert!(close(triangle_distance(Vec3::new(0.5, 0.0, -0.3), t), 0.3));
        assert!(close(triangle_distance(Vec3::new(2.0, 0.0, 0.0), t), 1.0));
        assert!(close(
            triangle_distance(Vec3::new(1.0, 0.0, 1.0), t),
            0.5_f64.sqrt()
        ));
    }

    #[test]
    fn signed_distance_is_exact_inside_and_near_every_shape() {
        let at = |g: Geometry, p: Vec3, reach: Real| g.signed_distance(&Surface::new(&g), p, reach);
        let corner = (0.02_f64).sqrt();
        assert!(close(
            at(
                Geometry::Box(Vec3::new(0.1, 0.2, 0.3)),
                Vec3::new(0.05, 0.0, 0.0),
                0.0
            ),
            -0.05
        ));
        assert!(close(
            at(
                Geometry::Box(Vec3::new(0.1, 0.2, 0.3)),
                Vec3::new(0.2, 0.3, 0.0),
                0.0
            ),
            corner
        ));
        assert!(close(
            at(Geometry::Sphere(0.1), Vec3::new(0.04, 0.0, 0.0), 0.0),
            -0.06
        ));
        assert!(close(
            at(Geometry::Capsule(0.2, 0.1), Vec3::new(0.03, 0.15, 0.0), 0.0),
            -0.07
        ));
        assert!(close(
            at(Geometry::Capsule(0.2, 0.1), Vec3::new(0.0, 0.35, 0.0), 0.0),
            0.05
        ));
        assert!(close(
            at(
                Geometry::Cylinder(0.2, 0.1),
                Vec3::new(0.0, 0.15, 0.08),
                0.0
            ),
            -0.02
        ));
        assert!(close(
            at(Geometry::Cylinder(0.2, 0.1), Vec3::new(0.2, 0.3, 0.0), 0.0),
            corner
        ));
        assert!(close(
            at(cube_hull(0.1), Vec3::new(0.06, 0.0, 0.0), 0.0),
            -0.04
        ));
        assert!(close(
            at(cube_hull(0.1), Vec3::new(0.2, 0.2, 0.0), Real::INFINITY),
            corner
        ));
        assert!(close(
            at(cube_hull(0.1), Vec3::new(0.2, 0.2, 0.0), 0.0),
            0.1
        ));
    }

    #[test]
    fn body_overlap_measures_a_sunk_face_and_crossed_edges() {
        let cube = piece(Geometry::Box(Vec3::splat(0.1)));
        let shifted = Transform::from_translation(Vec3::new(0.197, 0.05, 0.03));
        assert!(close(
            body_overlap(&cube, Transform::IDENTITY, &cube, shifted),
            0.003
        ));
        let hull = piece(cube_hull(0.1));
        assert!(close(
            body_overlap(&cube, Transform::IDENTITY, &hull, shifted),
            0.003
        ));
        let ridge = Transform::new(Vec3::ZERO, Quat::from_rotation_z(0.25 * PI));
        let crossed = Transform::new(
            Vec3::new(0.0, 0.2 * 2.0_f64.sqrt() - 0.004, 0.0),
            Quat::from_rotation_x(0.25 * PI),
        );
        let depth = body_overlap(&cube, ridge, &cube, crossed);
        assert!(close(depth, 0.004 / 2.0_f64.sqrt()), "{depth}");
        let depth = pair_overlap(&cube, ridge, &hull, crossed);
        assert!(close(depth, 0.004), "{depth}");
        let depth = pair_overlap(&cube, Transform::IDENTITY, &hull, shifted);
        assert!(close(depth, 0.003), "{depth}");
        let ball = piece(Geometry::Sphere(0.1));
        let near_edge = Transform::from_translation(Vec3::new(0.17, 0.17, 0.0));
        let depth = body_overlap(&ball, near_edge, &hull, Transform::IDENTITY);
        assert!(close(depth, 0.1 - 0.07 * 2.0_f64.sqrt()), "{depth}");
    }

    #[test]
    fn terrain_overlap_finds_sunk_points_and_a_spike_inside() {
        let ground = flat(0.0);
        let ball = piece(Geometry::Sphere(0.1));
        let sunk = Transform::from_translation(Vec3::new(0.03, 0.096, 0.02));
        assert!(close(terrain_overlap(&ground, &ball, sunk), 0.004));
        let cube = piece(Geometry::Box(Vec3::splat(0.1)));
        let edge_down = Transform::new(
            Vec3::new(0.03, 0.1 * 2.0_f64.sqrt() - 0.003, 0.02),
            Quat::from_rotation_z(0.25 * PI),
        );
        assert!(close(terrain_overlap(&ground, &cube, edge_down), 0.003));
        let resting = Transform::from_translation(Vec3::new(0.05, 0.101, 0.05));
        let depth = terrain_overlap(&flat(0.005), &cube, resting);
        assert!(close(depth, 0.004), "{depth}");
    }
}
