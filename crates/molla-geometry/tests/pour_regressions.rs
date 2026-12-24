//! Contacts of shape pairs traced from a 60-body pour onto a triangle mesh
//! and a heightfield must be no deeper than the shapes overlap: a cylinder
//! against a convex hull, a capsule and a box just above the mesh, and a
//! hull beside the heightfield's edge. Each state runs at its traced pose
//! and at poses jittered inside the six-decimal rounding of the trace.
//! Overlap and clearance bounds come from support functions written here,
//! not from the library.

use std::f64::consts::PI;

use molla_core::BodyId;
use molla_geometry::{ContactManifold, ShapePair, pair_contact};
use molla_math::{Mat3, Quat, Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Heightfield, Model, ModelBuilder, TriMesh};

const TOLERANCE: Real = 1e-4;
const MARGIN: Real = 0.01;
const GAP: Real = 0.03;
const JITTER: Real = 5e-7;
const POSES: usize = 16;
const SAMPLES: usize = 4000;
const CROP: Real = 0.6;
const BELOW_SLACK: Real = 0.01;

/// Half height and radius of cylinder #7.
const CYLINDER_7: (Real, Real) = (0.0816711363039094, 0.13902409897745382);
/// Half height and radius of capsule #21.
const CAPSULE_21: (Real, Real) = (0.15877995720606855, 0.095578692086179);
/// Half extents of box #43.
const BOX_43: [Real; 3] = [0.1437828042568287, 0.1630066478491396, 0.1085749294722076];
/// Vertices of hull #20 in its body frame.
const HULL_20: [[Real; 3]; 15] = [
    [
        0.040412243258178465,
        0.02770292926415436,
        0.17776243894944932,
    ],
    [
        -0.11350797820895386,
        0.04028984087130948,
        -0.12106775223164803,
    ],
    [
        0.09771943026235941,
        -0.06638510643270534,
        0.05242246340006286,
    ],
    [
        0.08123383127477624,
        0.09278489495288605,
        -0.08604807518583926,
    ],
    [
        -0.12954818102290352,
        -0.0804330350248901,
        -0.08556106472584804,
    ],
    [
        0.12927173116723625,
        -0.07094741565660576,
        -0.08065161982540871,
    ],
    [
        0.06254826794313204,
        -0.12451900267042802,
        0.03578721389835359,
    ],
    [-0.0974073779384127, 0.087346822414596, 0.07459160674402068],
    [
        -0.12277110222502105,
        0.0436046121034073,
        0.051902791916912716,
    ],
    [
        0.06157113924213336,
        -0.09269558731195064,
        0.11206664796363358,
    ],
    [0.07934511057121596, 0.06178457780483592, 0.1026142628139095],
    [
        -0.007644845505255464,
        0.05339287928179985,
        0.13970827786955142,
    ],
    [
        -0.0672440292230615,
        0.09466635915359058,
        -0.052213516729957436,
    ],
    [
        0.0758301991214066,
        -0.08965066236280227,
        0.08660219744984599,
    ],
    [
        -0.07061111936480799,
        0.07505056438408234,
        0.11295342612319985,
    ],
];
/// Vertices of hull #41 in its body frame.
const HULL_41: [[Real; 3]; 15] = [
    [
        0.1464585011153634,
        0.012502733328313574,
        -0.1177538130657709,
    ],
    [
        -0.032115577961913264,
        0.07580596523242615,
        0.15154548365114198,
    ],
    [
        -0.08951251321197257,
        0.0331549164564942,
        0.11403414454973772,
    ],
    [
        -0.08548716088285577,
        -0.06177403527925223,
        -0.010722145928551315,
    ],
    [
        0.04316136319447113,
        0.06468559763493235,
        0.15194067806214698,
    ],
    [
        -0.12049105468980761,
        0.05817689551419306,
        -0.05724147970153723,
    ],
    [
        0.026602271669469546,
        -0.11153298748756708,
        -0.0179717894245389,
    ],
    [
        0.0511597802577234,
        -0.09576742840991537,
        -0.14563252005913868,
    ],
    [
        -0.0774148946077596,
        -0.013535918187360498,
        0.1080359425535214,
    ],
    [0.06704281899668471, 0.099454028668488, 0.11480925397748286],
    [
        -0.04839300527623399,
        0.11203092122366548,
        0.007696081420701672,
    ],
    [
        0.0005180234253645277,
        -0.11749452133725378,
        0.06909441243237702,
    ],
    [
        -0.01807938046512217,
        -0.08216160323413761,
        -0.12459879085376852,
    ],
    [
        0.08021493593235228,
        -0.09513500498114938,
        -0.09825627967823129,
    ],
    [
        -0.055680982797394245,
        -0.08202418163110277,
        -0.11012091424222223,
    ],
];

#[derive(Clone, Debug)]
enum Solid {
    Cylinder(Real, Real),
    Capsule(Real, Real),
    Cuboid(Vec3),
    Hull(Vec<Vec3>),
    Triangle([Vec3; 3]),
}

/// Largest projection of the posed solid on the unit direction `d`.
fn support(solid: &Solid, pose: &Transform, d: Vec3) -> Real {
    let axis = pose.rotation * Vec3::Y;
    let centre = pose.position.dot(d);
    let farthest = |points: &mut dyn Iterator<Item = Vec3>| {
        points.map(|p| p.dot(d)).fold(Real::NEG_INFINITY, Real::max)
    };
    match solid {
        Solid::Cylinder(h, r) => {
            let along = axis.dot(d);
            centre + h * along.abs() + r * (1.0 - along * along).max(0.0).sqrt()
        }
        Solid::Capsule(h, r) => centre + h * axis.dot(d).abs() + r,
        Solid::Cuboid(half) => {
            let local = pose.rotation.inverse() * d;
            centre + half.x * local.x.abs() + half.y * local.y.abs() + half.z * local.z.abs()
        }
        Solid::Hull(vertices) => farthest(&mut vertices.iter().map(|&v| pose.transform_point(v))),
        Solid::Triangle(p) => farthest(&mut p.iter().map(|&v| pose.transform_point(v))),
    }
}

fn sphere_directions() -> Vec<Vec3> {
    let golden = PI * (3.0 - Real::sqrt(5.0));
    (0..SAMPLES)
        .map(|k| {
            let y = 1.0 - 2.0 * (k as Real + 0.5) / SAMPLES as Real;
            let r = (1.0 - y * y).sqrt();
            let phi = golden * k as Real;
            Vec3::new(r * phi.cos(), y, r * phi.sin())
        })
        .collect()
}

/// Pattern search on the unit sphere from `d`, lowering `f`.
fn refine(f: &dyn Fn(Vec3) -> Real, mut value: Real, mut d: Vec3) -> (Real, Vec3) {
    let mut step = 0.05;
    for _ in 0..400 {
        if step < 1e-9 {
            break;
        }
        let (u, v) = d.any_orthonormal_pair();
        let trials = [u, -u, v, -v, u + v, u - v, v - u, -u - v];
        let best = trials
            .iter()
            .map(|&t| (d + t * step).normalize())
            .map(|t| (f(t), t))
            .min_by(|x, y| x.0.total_cmp(&y.0))
            .expect("trials");
        if best.0 < value {
            (value, d) = best;
        } else {
            step *= 0.5;
        }
    }
    (value, d)
}

/// Smallest `support_a(d) + support_b(-d)` over unit `d`, and that `d`.
/// Positive: an upper bound on the penetration depth, with `d` the axis
/// from `a` to `b`. Negative: minus a lower bound on the clearance.
fn min_overlap(a: &Solid, pa: &Transform, b: &Solid, pb: &Transform) -> (Real, Vec3) {
    let f = |d: Vec3| support(a, pa, d) + support(b, pb, -d);
    let mut samples: Vec<(Real, Vec3)> =
        sphere_directions().into_iter().map(|d| (f(d), d)).collect();
    samples.sort_by(|x, y| x.0.total_cmp(&y.0));
    samples
        .iter()
        .take(3)
        .map(|&(value, d)| refine(&f, value, d))
        .min_by(|x, y| x.0.total_cmp(&y.0))
        .expect("samples")
}

fn bowl(x: Real, z: Real) -> Real {
    0.45 * (x / 4.0).powi(4) + 0.55 * (z / 2.0).powi(4)
}

fn seam(x: Real) -> Real {
    let t = (x.abs() / 0.6).min(1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Terrain height of the pour's triangle-mesh half.
fn mesh_height(x: Real, z: Real) -> Real {
    let hills = 0.16 * (1.5 * x + 0.3).sin() * (1.2 * z).cos() + 0.06 * (2.4 * x - 1.1 * z).cos();
    bowl(x, z) + seam(x) * hills
}

/// The pour's terrain grid: `cells` over 4 m in x from `x0` and over
/// z in [-2, 2], sampled from `height`.
fn grid(cells: (u32, u32), x0: Real, height: fn(Real, Real) -> Real) -> Heightfield {
    let (nx, nz) = (cells.0 + 1, cells.1 + 1);
    let cell_size = 4.0 / Real::from(cells.0);
    let cell_size_z = 4.0 / Real::from(cells.1);
    let heights = (0..nz)
        .flat_map(|j| {
            (0..nx).map(move |i| {
                height(
                    x0 + Real::from(i) * cell_size,
                    -2.0 + Real::from(j) * cell_size_z,
                )
            })
        })
        .collect();
    Heightfield {
        nx,
        nz,
        cell_size,
        cell_size_z,
        origin: Vec3::new(x0, 0.0, -2.0),
        heights,
    }
}

/// Mesh of the cells of `field` whose centre lies within `CROP` of
/// `centre` in x and z, wound like the pour's terrain.
fn terrain_crop(field: &Heightfield, centre: Vec3) -> TriMesh {
    let nx = field.nx;
    let mut local = vec![u32::MAX; (nx * field.nz) as usize];
    let mut vertices = Vec::new();
    let mut index = |i: u32, j: u32| {
        let k = (j * nx + i) as usize;
        if local[k] == u32::MAX {
            local[k] = vertices.len() as u32;
            vertices.push(field.vertex(i, j));
        }
        local[k]
    };
    let mut indices = Vec::new();
    for j in 0..field.nz - 1 {
        for i in 0..nx - 1 {
            let mid = (field.vertex(i, j) + field.vertex(i + 1, j + 1)) * 0.5;
            if (mid.x - centre.x).hypot(mid.z - centre.z) > CROP {
                continue;
            }
            let (k00, k01, k10, k11) = (
                index(i, j),
                index(i, j + 1),
                index(i + 1, j),
                index(i + 1, j + 1),
            );
            indices.push([k00, k01, k10]);
            indices.push([k01, k11, k10]);
        }
    }
    TriMesh { vertices, indices }
}

/// Height of the piecewise-planar surface of `field` at (x, z), split
/// across each cell's x-max/z-min to x-min/z-max diagonal; `None` off it.
fn surface(field: &Heightfield, x: Real, z: Real) -> Option<Real> {
    let fi = (x - field.origin.x) / field.cell_size;
    let fj = (z - field.origin.z) / field.cell_size_z;
    let (cx, cz) = (Real::from(field.nx - 1), Real::from(field.nz - 1));
    if !(0.0..=cx).contains(&fi) || !(0.0..=cz).contains(&fj) {
        return None;
    }
    let (i, j) = (fi.floor().min(cx - 1.0), fj.floor().min(cz - 1.0));
    let (u, v) = (fi - i, fj - j);
    let h = |di: u32, dj: u32| {
        field.origin.y + field.heights[((j as u32 + dj) * field.nx + i as u32 + di) as usize]
    };
    Some(if u + v <= 1.0 {
        h(0, 0) + u * (h(1, 0) - h(0, 0)) + v * (h(0, 1) - h(0, 0))
    } else {
        h(1, 1) + (1.0 - u) * (h(0, 1) - h(1, 1)) + (1.0 - v) * (h(1, 0) - h(1, 1))
    })
}

/// Points on the surface of the posed solid: corners, edges and faces of a
/// polytope, or spheres swept along a capsule's axis.
fn surface_points(solid: &Solid, pose: &Transform) -> Vec<Vec3> {
    let corners: Vec<Vec3> = match solid {
        Solid::Hull(vertices) => vertices.clone(),
        Solid::Cuboid(half) => (0..8)
            .map(|k| {
                Vec3::new(
                    if k & 1 == 0 { -half.x } else { half.x },
                    if k & 2 == 0 { -half.y } else { half.y },
                    if k & 4 == 0 { -half.z } else { half.z },
                )
            })
            .collect(),
        Solid::Capsule(h, r) => {
            let mut out = Vec::new();
            for s in -10..=10 {
                let axis = Vec3::Y * (*h * Real::from(s) / 10.0);
                out.extend(
                    sphere_directions()
                        .into_iter()
                        .step_by(4)
                        .map(|d| pose.transform_point(axis + d * *r)),
                );
            }
            return out;
        }
        Solid::Cylinder(..) | Solid::Triangle(_) => unreachable!("no terrain case uses this solid"),
    };
    let w: Vec<Vec3> = corners.iter().map(|&v| pose.transform_point(v)).collect();
    let mut out = w.clone();
    for a in 0..w.len() {
        for b in a + 1..w.len() {
            out.extend((1..40).map(|s| w[a].lerp(w[b], Real::from(s) / 40.0)));
            for c in b + 1..w.len() {
                for s in 1..20 {
                    for t in 1..20 - s {
                        let (s, t) = (Real::from(s) / 20.0, Real::from(t) / 20.0);
                        out.push(w[a] * (1.0 - s - t) + w[b] * s + w[c] * t);
                    }
                }
            }
        }
    }
    out
}

/// How far the posed solid reaches below the terrain surface over the
/// terrain's footprint; negative when it lies wholly above.
fn depth_below(field: &Heightfield, solid: &Solid, pose: &Transform) -> Real {
    surface_points(solid, pose)
        .into_iter()
        .filter_map(|p| surface(field, p.x, p.z).map(|h| h - p.y))
        .fold(Real::NEG_INFINITY, Real::max)
}

/// Terrain height of the pour's later heightfield half.
fn field_height(x: Real, z: Real) -> Real {
    let bump = |dx: Real, dz: Real, s: Real| (-(dx * dx + dz * dz) / s).exp();
    let relief = 0.22 * bump(x - 2.1, z - 0.7, 0.50) + 0.16 * bump(x - 3.0, z + 0.8, 0.35)
        - 0.10 * bump(x - 1.4, z + 0.6, 0.50)
        + 0.02 * (5.0 * x).sin() * (4.0 * z).sin();
    let bowl = 0.30 * (x / 4.0).powi(4) + 0.25 * (z / 2.0).powi(4);
    let t = (x.abs() / 1.2).min(1.0);
    bowl + t * t * (3.0 - 2.0 * t) * relief
}

fn pose(position: [Real; 3], rotation: [Real; 4]) -> Transform {
    Transform::new(
        Vec3::from_array(position),
        Quat::from_array(rotation).normalize(),
    )
}

/// Deterministic poses within `JITTER` of `base` per component, `base` first.
fn jittered(base: Transform) -> Vec<Transform> {
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        JITTER * (2.0 * ((seed >> 11) as Real / (1u64 << 53) as Real) - 1.0)
    };
    let mut out = vec![base];
    for _ in 1..POSES {
        let position = base.position + Vec3::new(next(), next(), next());
        let r = base.rotation;
        let rotation = Quat::from_xyzw(r.x + next(), r.y + next(), r.z + next(), r.w + next());
        out.push(Transform::new(position, rotation.normalize()));
    }
    out
}

#[derive(Copy, Clone, Debug)]
struct Skin {
    margin: Real,
    gap: Real,
}

const BARE: Skin = Skin {
    margin: 0.0,
    gap: 0.0,
};
const MARGINED: Skin = Skin {
    margin: MARGIN,
    gap: 0.0,
};
const GAPPED: Skin = Skin {
    margin: 0.0,
    gap: GAP,
};

/// Static terrain standing in for one side of a pair: a cropped mesh with
/// the grid it was cut from, or a whole heightfield.
#[derive(Clone)]
enum Ground {
    Mesh(TriMesh, Heightfield),
    Field(Heightfield),
}

impl Ground {
    fn triangles(&self) -> Vec<[Vec3; 3]> {
        match self {
            Self::Mesh(mesh, _) => mesh
                .indices
                .iter()
                .map(|t| t.map(|k| mesh.vertices[k as usize]))
                .collect(),
            Self::Field(field) => (0..field.nz - 1)
                .flat_map(|j| (0..field.nx - 1).map(move |i| (i, j)))
                .filter_map(|(i, j)| field.cell_triangles(i, j))
                .flatten()
                .collect(),
        }
    }

    fn grid(&self) -> &Heightfield {
        match self {
            Self::Mesh(_, field) | Self::Field(field) => field,
        }
    }
}

/// Adds `solid` on a body at `pose`, or `ground` as a static shape.
fn add(builder: &mut ModelBuilder, solid: &Solid, ground: Option<Ground>, pose: Transform) -> u32 {
    match ground {
        Some(Ground::Mesh(mesh, _)) => {
            let id = builder.add_mesh(mesh);
            return builder
                .add_shape_trimesh(BodyId::NONE, id, pose)
                .expect("trimesh")
                .0;
        }
        Some(Ground::Field(field)) => {
            let id = builder.add_heightfield(field);
            return builder
                .add_shape_heightfield(BodyId::NONE, id, pose)
                .expect("heightfield")
                .0;
        }
        None => {}
    }
    let body = builder.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia {
                mass: 1.0,
                com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(0.01)),
            })
            .with_pose(pose),
    );
    let local = Transform::IDENTITY;
    let shape = match solid {
        Solid::Cylinder(h, r) => builder.add_shape_cylinder(body, *h, *r, local),
        Solid::Capsule(h, r) => builder.add_shape_capsule(body, *h, *r, local),
        Solid::Cuboid(half) => builder.add_shape_box(body, *half, local),
        Solid::Hull(vertices) => {
            let hull = builder.add_hull(vertices.clone());
            builder.add_shape_convex_hull(body, hull, local)
        }
        Solid::Triangle(_) => unreachable!("triangles come in a mesh"),
    };
    shape.expect("shape").0
}

/// One side of a traced pair: its solid, optional terrain standing in for
/// it, and its pose.
struct Side {
    solid: Solid,
    ground: Option<Ground>,
    pose: Transform,
}

/// Contacts of `first` against `second` and of `second` against `first`,
/// with `skin` on the moving shape (`second` when `first` is the terrain).
fn contacts(first: &Side, second: &Side, skin: Skin) -> [Vec<ContactManifold>; 2] {
    let mut builder = ModelBuilder::new();
    let a = add(&mut builder, &first.solid, first.ground.clone(), first.pose);
    let b = add(
        &mut builder,
        &second.solid,
        second.ground.clone(),
        second.pose,
    );
    let moving = if first.ground.is_some() { b } else { a };
    builder
        .set_shape_margin(molla_core::ShapeId(moving), skin.margin)
        .expect("margin");
    builder
        .set_shape_gap(molla_core::ShapeId(moving), skin.gap)
        .expect("gap");
    let model: Model = builder.build().expect("model");
    let state = model.state().expect("state");
    [ShapePair { a, b }, ShapePair { a: b, b: a }].map(|pair| {
        let mut out = Vec::new();
        pair_contact(&model, &state, pair, 0.5, 0.0, &mut out);
        out
    })
}

/// Distance from the shape origin to its farthest point.
fn reach_of(solid: &Solid) -> Real {
    match solid {
        Solid::Cylinder(h, r) => h.hypot(*r),
        Solid::Capsule(h, r) => h + r,
        Solid::Cuboid(half) => half.length(),
        Solid::Hull(vertices) => vertices.iter().map(|v| v.length()).fold(0.0, Real::max),
        Solid::Triangle(p) => p.iter().map(|v| v.length()).fold(0.0, Real::max),
    }
}

/// Signed bound and axis from `first` to `second`: the largest overlap
/// against any triangle within 5 cm of `second` when `first` is terrain.
fn bound(first: &Side, second: &Side) -> (Real, Vec3) {
    let centre = second.pose.position;
    let reach = reach_of(&second.solid) + 0.05;
    match &first.ground {
        Some(ground) => ground
            .triangles()
            .into_iter()
            .filter(|p| {
                let mid = (p[0] + p[1] + p[2]) / 3.0;
                let spread = p.iter().map(|v| v.distance(mid)).fold(0.0, Real::max);
                mid.distance(centre) - spread < reach
            })
            .map(|p| {
                min_overlap(
                    &Solid::Triangle(p),
                    &first.pose,
                    &second.solid,
                    &second.pose,
                )
            })
            .max_by(|x, y| x.0.total_cmp(&y.0))
            .expect("triangles"),
        None => min_overlap(&first.solid, &first.pose, &second.solid, &second.pose),
    }
}

/// Checks every contact of the pair against `overlap`, the signed bound,
/// or, when the body reaches `below` under a terrain surface, against that.
fn check(
    label: &str,
    found: &[ContactManifold],
    skin: Skin,
    (overlap, axis): (Real, Vec3),
    below: Option<Real>,
    strict_axis: bool,
) {
    let reach = skin.margin + skin.gap;
    let sunk = below.filter(|&v| v > 0.0);
    for c in found {
        let what = format!("{label} {skin:?}: contact {c:?}");
        assert!(
            c.point.is_finite() && c.normal.is_finite() && c.separation.is_finite(),
            "{what}: not finite"
        );
        assert!(
            (c.normal.length() - 1.0).abs() < 1e-9,
            "{what}: normal not unit"
        );
        if let Some(v) = sunk {
            let allowed = v / c.normal.y.abs().max(0.2) + BELOW_SLACK;
            assert!(
                -c.separation <= allowed,
                "{what}: {:.6} m deep, but the body reaches only {v:.6} m below the surface ({allowed:.6} m along this normal)",
                -c.separation,
            );
        } else {
            assert!(
                c.separation >= -overlap - TOLERANCE,
                "{what}: separation {:.6} m deeper than the bound {:.6} m allows",
                c.separation,
                -overlap,
            );
        }
        assert!(
            c.separation <= reach + 1e-12,
            "{what}: beyond the detection distance {reach}"
        );
        assert!(
            (c.depth - (skin.margin - c.separation)).abs() <= 1e-12,
            "{what}: depth {} != margin {} - separation {}",
            c.depth,
            skin.margin,
            c.separation,
        );
        if strict_axis {
            assert!(
                c.normal.dot(axis) > 0.9,
                "{what}: normal {:?} disagrees with axis {axis:?}",
                c.normal
            );
        } else if sunk.is_none() {
            assert!(
                c.normal.dot(axis) > 0.0,
                "{what}: normal {:?} points against {axis:?}",
                c.normal
            );
        }
    }
    if overlap > -reach + TOLERANCE && (strict_axis || overlap < 0.0) {
        assert!(
            !found.is_empty(),
            "{label} {skin:?}: no contact, but the bound {overlap:.6} m lies within reach"
        );
    }
}

fn run(label: &str, first: Side, second: Side, strict_axis: bool) {
    let (base_a, base_b) = (first.pose, second.pose);
    let poses_b = jittered(base_b);
    for (k, (pa, pb)) in jittered(base_a).into_iter().zip(poses_b).enumerate() {
        let first = Side {
            pose: if first.ground.is_some() { base_a } else { pa },
            ..clone_side(&first)
        };
        let second = Side {
            pose: pb,
            ..clone_side(&second)
        };
        let (overlap, axis) = bound(&first, &second);
        let below = first
            .ground
            .as_ref()
            .map(|g| depth_below(g.grid(), &second.solid, &second.pose));
        for skin in [BARE, MARGINED, GAPPED] {
            for (found, swap) in contacts(&first, &second, skin)
                .into_iter()
                .zip([false, true])
            {
                let axis = if swap { -axis } else { axis };
                check(
                    &format!("{label} pose {k} swap {swap}"),
                    &found,
                    skin,
                    (overlap, axis),
                    below,
                    strict_axis,
                );
                if k == 0 {
                    let deepest = found
                        .iter()
                        .map(|c| c.separation)
                        .fold(Real::INFINITY, Real::min);
                    println!(
                        "{label} swap {swap} {skin:?}: bound {:+.4} mm, below surface {:+.3} mm, {} contacts, smallest separation {:+.4} mm",
                        -1000.0 * overlap,
                        1000.0 * below.unwrap_or(Real::NAN),
                        found.len(),
                        1000.0 * deepest,
                    );
                }
            }
        }
    }
}

fn clone_side(side: &Side) -> Side {
    Side {
        solid: side.solid.clone(),
        ground: side.ground.clone(),
        pose: side.pose,
    }
}

fn terrain(centre: Vec3) -> Side {
    let field = grid((24, 24), -4.0, mesh_height);
    Side {
        solid: Solid::Triangle([Vec3::ZERO; 3]),
        ground: Some(Ground::Mesh(terrain_crop(&field, centre), field)),
        pose: Transform::IDENTITY,
    }
}

/// Hull #41 beside the heightfield's x = 4 edge at t = 1.7542 s in the
/// margin-0 pour, its side 15 mm into the field and 131 mm under the
/// surface there: no contact may reach deeper than that.
#[test]
fn hull_over_heightfield_edge_reports_no_false_depth() {
    let hull = Side {
        solid: Solid::Hull(HULL_41.iter().map(|&v| Vec3::from_array(v)).collect()),
        ground: None,
        pose: pose(
            [4.095631791948467, 0.29627979096716067, 0.5131780736327496],
            [
                -0.40017169446871165,
                -0.01658731246110048,
                -0.28833066699107723,
                0.8697430094481003,
            ],
        ),
    };
    let ground = Side {
        solid: Solid::Triangle([Vec3::ZERO; 3]),
        ground: Some(Ground::Field(grid((32, 24), 0.0, field_height))),
        pose: Transform::IDENTITY,
    };
    let (overlap, axis) = bound(&ground, &hull);
    let below = depth_below(
        ground.ground.as_ref().expect("field").grid(),
        &hull.solid,
        &hull.pose,
    );
    println!(
        "hull #41: heightfield sheet overlap {:.4} mm along {axis:.4?}, reaches {:.3} mm below the surface",
        1000.0 * overlap,
        1000.0 * below,
    );
    assert!(
        below > 0.12 && below < 0.14,
        "traced hull no longer ~131 mm under the field's edge: {below}"
    );
    run("heightfield / hull #41", ground, hull, false);
}

/// Box just outside the heightfield's x = 4 border and above the height of
/// border vertex (4, 0), which the cell's first triangle meets only at that
/// vertex: no contact may be closer than the box's clearance to the field.
#[test]
fn box_beside_heightfield_border_vertex_keeps_its_clearance() {
    let height = field_height(4.0, 0.0);
    let cuboid = Side {
        solid: Solid::Cuboid(Vec3::new(0.1, 0.1, 0.03)),
        ground: None,
        pose: pose([4.104, height + 0.104, 0.0], [0.0, 0.0, 0.0, 1.0]),
    };
    let ground = Side {
        solid: Solid::Triangle([Vec3::ZERO; 3]),
        ground: Some(Ground::Field(grid((32, 24), 0.0, field_height))),
        pose: Transform::IDENTITY,
    };
    let (overlap, axis) = bound(&ground, &cuboid);
    println!(
        "box beside the border: clearance {:.4} mm along {axis:.4?}",
        -1000.0 * overlap
    );
    assert!(
        overlap < -0.004 && overlap > -0.006,
        "box no longer 4-6 mm clear of the field's border: {overlap}"
    );
    run("heightfield / box beside the border", ground, cuboid, false);
}

/// Cylinder #7 against hull #20 at t = 1.8292 s, overlapping 0.02 mm: the
/// depth stays within that overlap and the normal points from cylinder to hull.
#[test]
fn cylinder_against_hull_keeps_sat_depth_and_sign() {
    let cylinder = Side {
        solid: Solid::Cylinder(CYLINDER_7.0, CYLINDER_7.1),
        ground: None,
        pose: pose(
            [-1.071766, -0.085497, -0.326503],
            [-0.088381, 0.364662, -0.054129, -0.925354],
        ),
    };
    let hull = Side {
        solid: Solid::Hull(HULL_20.iter().map(|&v| Vec3::from_array(v)).collect()),
        ground: None,
        pose: pose(
            [-1.234856, 0.089247, -0.306402],
            [0.714370, -0.191766, -0.050768, -0.671062],
        ),
    };
    let (overlap, axis) = bound(&cylinder, &hull);
    println!(
        "cylinder #7 / hull #20: SAT overlap {:.4} mm along {axis:.4?}",
        1000.0 * overlap
    );
    assert!(
        overlap > 0.0 && overlap < 1e-4,
        "traced state no longer overlaps by ~0.02 mm: {overlap}"
    );
    run("cylinder #7 / hull #20", cylinder, hull, true);
}

/// Capsule #21 14.65 mm above the mesh at t = 2.3250 s: no contact may be
/// closer than that clearance.
#[test]
fn capsule_above_mesh_reports_no_false_depth() {
    let position = [-0.567601, 0.034411, 0.405953];
    let capsule = Side {
        solid: Solid::Capsule(CAPSULE_21.0, CAPSULE_21.1),
        ground: None,
        pose: pose(position, [-0.602962, 0.079123, 0.500767, 0.615962]),
    };
    let ground = terrain(Vec3::from_array(position));
    let (overlap, _) = bound(&ground, &capsule);
    println!("capsule #21: clearance {:.4} mm", -1000.0 * overlap);
    assert!(
        overlap < -0.014 && overlap > -0.017,
        "traced capsule no longer ~15.5 mm clear: {overlap}"
    );
    run("mesh / capsule #21", ground, capsule, false);
}

/// Box #43 0.61 mm above the mesh at t = 2.9083 s (pour without
/// cylinders): no contact may be closer than that clearance.
#[test]
fn box_above_mesh_reports_no_false_depth() {
    let position = [-0.373344, 0.142130, 0.318947];
    let cuboid = Side {
        solid: Solid::Cuboid(Vec3::from_array(BOX_43)),
        ground: None,
        pose: pose(position, [-0.008715, 0.008066, -0.681531, 0.731693]),
    };
    let ground = terrain(Vec3::from_array(position));
    let (overlap, _) = bound(&ground, &cuboid);
    println!("box #43: clearance {:.4} mm", -1000.0 * overlap);
    assert!(
        overlap < -0.0003 && overlap > -0.001,
        "traced box no longer ~0.61 mm clear: {overlap}"
    );
    run("mesh / box #43", ground, cuboid, false);
}
