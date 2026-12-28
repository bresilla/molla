//! Round bodies that just touch a wide floor.

use molla_geometry::{ContactPoint, Convex, GjkResult, convex_manifold, epa, gjk};
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sim::ShapeGeometry;
use std::f64::consts::{FRAC_PI_2, TAU};

/// Half widths of the floors (m).
const SIZES: [Real; 4] = [0.8, 5.0, 60.0, 1000.0];

/// A ball, a capsule, a wheel, a thin roll, a slanted roller and a cone.
fn bodies() -> [(&'static str, ShapeGeometry); 6] {
    let cylinder = |radius, half_height| ShapeGeometry::Cylinder {
        radius,
        half_height,
    };
    let capsule = ShapeGeometry::Capsule {
        radius: 0.05,
        half_height: 0.2,
    };
    let ellipsoid = ShapeGeometry::Ellipsoid {
        half_axes: Vec3::new(0.028, 0.0718, 0.028),
    };
    let cone = ShapeGeometry::Cone {
        radius: 0.1,
        half_height: 0.1,
    };
    [
        ("sphere", ShapeGeometry::Sphere { radius: 0.2 }),
        ("capsule", capsule),
        ("wheel", cylinder(0.2, 0.06)),
        ("thin roll", cylinder(0.02, 0.3)),
        ("ellipsoid", ellipsoid),
        ("cone", cone),
    ]
}

/// Height of the middle of `geom`, turned by `turn`, when it stands on the ground, and the radius of
/// a ball round it.
fn height_and_reach(geom: ShapeGeometry, turn: Quat) -> (Real, Real) {
    let up = turn.inverse() * Vec3::Y;
    let side = up.x.hypot(up.z);
    match geom {
        ShapeGeometry::Sphere { radius } => (radius, radius),
        ShapeGeometry::Capsule {
            radius,
            half_height,
        } => (radius + half_height * up.y.abs(), radius + half_height),
        ShapeGeometry::Cylinder {
            radius,
            half_height,
        } => (
            radius * side + half_height * up.y.abs(),
            radius.hypot(half_height),
        ),
        ShapeGeometry::Ellipsoid { half_axes } => {
            ((half_axes * up).length(), half_axes.max_element())
        }
        ShapeGeometry::Cone {
            radius,
            half_height,
        } => (
            (radius * side + half_height * up.y).max(-half_height * up.y),
            radius.hypot(half_height),
        ),
        _ => unreachable!(),
    }
}

fn floor(size: Real) -> (ShapeGeometry, Transform) {
    let geom = ShapeGeometry::Box {
        half_extents: Vec3::new(size, 0.5, size),
    };
    (geom, Transform::from_translation(Vec3::NEG_Y * 0.5))
}

/// Poses of `geom` on a floor, upright, lying, tilted a little and at any angle, with the height of
/// its lowest point: `side` times 1e-8 to 1e-3 m. Two of three stand anywhere, the third within 1 um
/// to 0.1 m of one of the floor's diagonals, on either side of it.
fn poses(geom: ShapeGeometry, size: Real, side: Real) -> impl Iterator<Item = (Real, Transform)> {
    (1..=3000_usize).map(move |i| {
        let part = |k: Real| (i as Real * k).fract();
        let (lying, spread) = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.1), (1.0, 1.6)][i % 4];
        let tilt = lying * FRAC_PI_2 + spread * (2.0 * part(0.414_214) - 1.0);
        let turn = Quat::from_rotation_y(TAU * part(0.618_034))
            * Quat::from_rotation_z(tilt)
            * Quat::from_rotation_y(TAU * part(0.732_051));
        let gap = side * 1e-8 * (1e5 as Real).powf(part(0.236_068));
        let at = |k| 0.6 * size * (2.0 * part(k) - 1.0);
        let (x, mut z) = (at(0.259_921), at(0.442_25));
        if i % 3 == 0 {
            let [across, beside] = [i / 3, i / 6].map(|k| if k % 2 == 0 { 1.0 } else { -1.0 });
            z = across * x + beside * 1e-6 * (1e5 as Real).powf(part(0.645_751));
        }
        let height = height_and_reach(geom, turn).0 + gap;
        (gap, Transform::new(Vec3::new(x, height, z), turn))
    })
}

/// Contacts within `margin` of `geom` at `pose` and the floor, in both orders of the pair.
fn contacts(
    geom: ShapeGeometry,
    pose: Transform,
    size: Real,
    margin: Real,
) -> [Vec<ContactPoint>; 2] {
    let (ground, at) = floor(size);
    let ground = Convex::new(ground, at, &[], None);
    let body = Convex::new(geom, pose, &[], None);
    [(&ground, &body), (&body, &ground)].map(|(a, b)| {
        let mut points = Vec::new();
        convex_manifold(a, b, margin, &mut points);
        points
    })
}

/// Contact points lie on the body, wherever it stands in the floor.
#[test]
fn contacts_with_a_wide_floor_lie_on_the_body() {
    let mut wrong = Vec::new();
    for (name, geom) in bodies() {
        for size in SIZES {
            let (mut count, mut most) = (0, 0.0 as Real);
            for (_, pose) in poses(geom, size, -1.0) {
                let reach = height_and_reach(geom, pose.rotation).1;
                for points in contacts(geom, pose, size, 0.0) {
                    let far = points
                        .iter()
                        .map(|p| (p.midpoint() - pose.position).length() - reach)
                        .fold(0.0, Real::max);
                    count += usize::from(far > 1e-3);
                    most = most.max(far);
                }
            }
            if count > 0 {
                wrong.push(format!(
                    "{name} on +-{size} m: {count} of 6000, by up to {most:.2} m"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "off the body:\n{}", wrong.join("\n"));
}

/// The two witness points of the depth search lie one depth apart along the normal.
#[test]
fn witnesses_of_the_depth_search_face_each_other() {
    let mut wrong = Vec::new();
    for (name, geom) in bodies() {
        for size in SIZES {
            let (ground, at) = floor(size);
            let (mut count, mut found, mut most) = (0, 0, 0.0 as Real);
            for (_, pose) in poses(geom, size, -1.0) {
                let GjkResult::Overlap(simplex) = gjk(ground, &at, geom, &pose) else {
                    continue;
                };
                let Some(c) = epa(ground, &at, geom, &pose, &simplex) else {
                    continue;
                };
                let miss = (c.point_a - c.point_b - c.normal * c.depth).length();
                found += 1;
                count += usize::from(miss > 1e-6);
                most = most.max(miss);
            }
            if count > 0 {
                wrong.push(format!(
                    "{name} on +-{size} m: {count} of {found}, by up to {most:.2} m"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "not opposite:\n{}", wrong.join("\n"));
}

/// A body that stands in the floor touches it, however shallow.
#[test]
fn a_body_in_a_wide_floor_always_touches_it() {
    let mut wrong = Vec::new();
    for (name, geom) in bodies() {
        for size in SIZES {
            let (mut count, mut deepest) = (0, 0.0 as Real);
            for (gap, pose) in poses(geom, size, -1.0) {
                for points in contacts(geom, pose, size, 0.0) {
                    if points.is_empty() {
                        count += 1;
                        deepest = deepest.max(-gap);
                    }
                }
            }
            if count > 0 {
                wrong.push(format!(
                    "{name} on +-{size} m: {count} of 6000, up to {deepest:.1e} m deep"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "no contact:\n{}", wrong.join("\n"));
}

/// A body above the floor does not touch it, however close.
#[test]
fn a_body_above_a_wide_floor_never_touches_it() {
    for (name, geom) in bodies() {
        for size in SIZES {
            for (gap, pose) in poses(geom, size, 1.0) {
                for points in contacts(geom, pose, size, 0.0) {
                    assert!(points.is_empty(), "{name} on +-{size} m, {gap:e} m above");
                }
            }
        }
    }
}
