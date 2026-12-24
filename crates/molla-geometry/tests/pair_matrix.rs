//! Every pair of shape kinds: a half-size shape sunk a known depth into
//! the top of a full-size one must give that depth and a vertical normal.

use molla_core::BodyId;
use molla_geometry::{ContactManifold, ShapePair, pair_contact};
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sim::{Heightfield, Model, ModelBuilder, SdfShape, TriMesh};

const SINK: Real = 0.01;
const TOLERANCE: Real = 1e-6;

#[derive(Copy, Clone, Debug, PartialEq)]
enum Kind {
    Sphere,
    Plane,
    Box,
    Capsule,
    Cylinder,
    RoundCylinder,
    Triangle,
    TriMesh,
    ConvexHull,
    Cone,
    Heightfield,
    Sdf,
    Ellipsoid,
}

const KINDS: [Kind; 13] = [
    Kind::Sphere,
    Kind::Plane,
    Kind::Box,
    Kind::Capsule,
    Kind::Cylinder,
    Kind::RoundCylinder,
    Kind::Triangle,
    Kind::TriMesh,
    Kind::ConvexHull,
    Kind::Cone,
    Kind::Heightfield,
    Kind::Sdf,
    Kind::Ellipsoid,
];

/// Height of the shape's top above its origin at full size; the bottom
/// lies as far below.
fn reach(kind: Kind) -> Real {
    match kind {
        Kind::Plane | Kind::Triangle | Kind::Heightfield => 0.0,
        Kind::Sphere => 0.3,
        Kind::Capsule | Kind::Sdf => 0.35,
        Kind::ConvexHull | Kind::Ellipsoid => 0.2,
        Kind::Box | Kind::Cylinder | Kind::RoundCylinder | Kind::TriMesh | Kind::Cone => 0.25,
    }
}

fn box_mesh(h: Vec3) -> TriMesh {
    let vertices = (0..8)
        .map(|i| {
            Vec3::new(
                if i & 1 == 0 { -h.x } else { h.x },
                if i & 2 == 0 { -h.y } else { h.y },
                if i & 4 == 0 { -h.z } else { h.z },
            )
        })
        .collect();
    let indices = vec![
        [0, 4, 6],
        [0, 6, 2],
        [1, 3, 7],
        [1, 7, 5],
        [0, 1, 5],
        [0, 5, 4],
        [2, 6, 7],
        [2, 7, 3],
        [0, 2, 3],
        [0, 3, 1],
        [4, 5, 7],
        [4, 7, 6],
    ];
    TriMesh { vertices, indices }
}

fn frustum(s: Real) -> Vec<Vec3> {
    let mut points = Vec::new();
    for (y, h) in [(-0.2, 0.4), (0.2, 0.25)] {
        for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            points.push(Vec3::new(x * h, y, z * h) * s);
        }
    }
    points
}

/// Add `kind` at size `s` with its origin at `pose`.
fn add(b: &mut ModelBuilder, kind: Kind, s: Real, pose: Transform) {
    let none = BodyId::NONE;
    match kind {
        Kind::Sphere => b.add_shape_sphere(none, 0.3 * s, pose),
        Kind::Plane => b.add_shape_plane(none, Vec3::Y, pose),
        Kind::Box => b.add_shape_box(none, Vec3::new(0.4, 0.25, 0.35) * s, pose),
        Kind::Capsule => b.add_shape_capsule(none, 0.2 * s, 0.15 * s, pose),
        Kind::Cylinder => b.add_shape_cylinder(none, 0.25 * s, 0.3 * s, pose),
        Kind::RoundCylinder => b.add_shape_round_cylinder(none, 0.2 * s, 0.25 * s, 0.05 * s, pose),
        Kind::Triangle => b.add_shape_triangle(
            none,
            Vec3::new(-0.5, 0.0, -0.3) * s,
            Vec3::new(0.0, 0.0, 0.6) * s,
            Vec3::new(0.5, 0.0, -0.3) * s,
            pose,
        ),
        Kind::TriMesh => {
            let mesh = b.add_mesh(box_mesh(Vec3::new(0.5, 0.25, 0.5) * s));
            b.add_shape_trimesh(none, mesh, pose)
        }
        Kind::ConvexHull => {
            let hull = b.add_hull(frustum(s));
            b.add_shape_convex_hull(none, hull, pose)
        }
        Kind::Cone => b.add_shape_cone(none, 0.25 * s, 0.3 * s, pose),
        Kind::Heightfield => {
            let field = b.add_heightfield(Heightfield {
                nx: 5,
                nz: 5,
                cell_size: 0.55 * s,
                cell_size_z: 0.55 * s,
                origin: Vec3::new(-1.1, 0.0, -1.1) * s,
                heights: vec![0.0; 25],
            });
            b.add_shape_heightfield(none, field, pose)
        }
        Kind::Sdf => {
            let sdf = b.add_sdf(SdfShape::Sphere { r: 0.35 * s });
            b.add_shape_sdf(none, sdf, pose)
        }
        Kind::Ellipsoid => b.add_shape_ellipsoid(none, Vec3::new(0.4, 0.2, 0.3) * s, pose),
    }
    .unwrap();
}

/// Shape 0: `upper` at half size, its bottom `SINK` below y = 0; one-sided
/// surfaces face down. Shape 1: `lower` at full size, its top at y = 0.
fn scene(upper: Kind, lower: Kind) -> Model {
    let mut b = ModelBuilder::new();
    let flip = matches!(upper, Kind::Plane | Kind::Heightfield);
    let rotation = if flip {
        Quat::from_rotation_x(std::f64::consts::PI)
    } else {
        Quat::IDENTITY
    };
    let up = Vec3::Y * (0.5 * reach(upper) - SINK);
    add(&mut b, upper, 0.5, Transform::new(up, rotation));
    add(
        &mut b,
        lower,
        1.0,
        Transform::from_translation(-Vec3::Y * reach(lower)),
    );
    b.build().unwrap()
}

/// Pairs with no defined contact: two unbounded or implicit surfaces, and
/// a lone triangle, which has no inside, against another surface without one.
fn unsupported(x: Kind, y: Kind) -> bool {
    let implicit = |k| matches!(k, Kind::Plane | Kind::Heightfield | Kind::Sdf);
    let hollow = |k| matches!(k, Kind::TriMesh | Kind::Heightfield | Kind::Triangle);
    (implicit(x) && implicit(y))
        || (x == Kind::Triangle && hollow(y))
        || (y == Kind::Triangle && hollow(x))
}

fn contacts(model: &Model, a: u32, b: u32) -> Vec<ContactManifold> {
    let state = model.state().unwrap();
    let mut out = Vec::new();
    pair_contact(model, &state, ShapePair { a, b }, 0.5, 0.0, &mut out);
    out
}

fn check(found: &[ContactManifold], normal: Vec3) -> Result<(), String> {
    if found.is_empty() || found.len() > 4 {
        return Err(format!("{} contacts", found.len()));
    }
    let deepest = found
        .iter()
        .map(|c| c.separation)
        .fold(Real::INFINITY, Real::min);
    if (deepest + SINK).abs() > TOLERANCE {
        return Err(format!("deepest separation {deepest}"));
    }
    for c in found {
        if (c.normal - normal).length() > TOLERANCE {
            return Err(format!("normal {:?}", c.normal));
        }
        if c.separation > TOLERANCE || c.separation < -SINK - TOLERANCE {
            return Err(format!("separation {}", c.separation));
        }
        if (c.depth + c.separation).abs() > 1e-15 {
            return Err(format!("depth {} without margin", c.depth));
        }
    }
    Ok(())
}

#[test]
fn every_supported_pair_reports_the_sink_depth_along_the_vertical() {
    let mut failures = Vec::new();
    let mut checked = 0;
    for upper in KINDS {
        for lower in KINDS {
            if unsupported(upper, lower) {
                continue;
            }
            let model = scene(upper, lower);
            for (a, b, normal) in [(0, 1, -Vec3::Y), (1, 0, Vec3::Y)] {
                if let Err(why) = check(&contacts(&model, a, b), normal) {
                    failures.push(format!("{upper:?} on {lower:?} (a = {a}): {why}"));
                }
                checked += 1;
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {checked} failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert_eq!(checked, 2 * (13 * 13 - 9 - 5));
}

#[test]
fn lifting_the_upper_shape_clears_every_pair() {
    for upper in KINDS {
        for lower in KINDS {
            if unsupported(upper, lower) {
                continue;
            }
            let mut model = scene(upper, lower);
            let pose = &mut model.shape_transform.host_mut().unwrap()[0];
            pose.position.y += 2.0 * SINK;
            assert!(contacts(&model, 0, 1).is_empty(), "{upper:?} on {lower:?}");
            assert!(contacts(&model, 1, 0).is_empty(), "{upper:?} on {lower:?}");
        }
    }
}
