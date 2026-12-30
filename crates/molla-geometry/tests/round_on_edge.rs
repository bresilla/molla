//! Round bodies whose line of touch runs along a log or along the edge of a step.

use molla_geometry::{ContactPoint, Convex, convex_manifold};
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sim::ShapeGeometry;
use std::f64::consts::FRAC_PI_2;

const LOG: ShapeGeometry = ShapeGeometry::Cylinder {
    radius: 0.09,
    half_height: 0.95,
};
const STEP: ShapeGeometry = ShapeGeometry::Box {
    half_extents: Vec3::new(1.0, 0.28, 0.25),
};
const WHEEL: ShapeGeometry = ShapeGeometry::Cylinder {
    radius: 0.2,
    half_height: 0.05,
};
/// Farthest a contact point may lie outside either shape (m).
const OUTSIDE: Real = 1e-5;

/// Distance of `p` outside `geom` at `xf`, at most zero inside.
fn outside(geom: ShapeGeometry, xf: &Transform, p: Vec3) -> Real {
    let q = xf.inverse_transform_point(p);
    let ring = q.x.hypot(q.z);
    match geom {
        ShapeGeometry::Box { half_extents } => (q.abs() - half_extents).max_element(),
        ShapeGeometry::Cylinder {
            radius,
            half_height,
        } => (ring - radius).max(q.y.abs() - half_height),
        ShapeGeometry::Capsule {
            radius,
            half_height,
        } => ring.hypot((q.y.abs() - half_height).max(0.0)) - radius,
        ShapeGeometry::Cone {
            radius,
            half_height,
        } => {
            let slope = 2.0 * half_height * ring + radius * (q.y - half_height);
            (slope / radius.hypot(2.0 * half_height)).max(-half_height - q.y)
        }
        _ => unreachable!(),
    }
}

/// Distance from the middle of `geom` to its lowest point along unit `up`, both in its frame.
fn reach(geom: ShapeGeometry, up: Vec3) -> Real {
    let ring = up.x.hypot(up.z);
    match geom {
        ShapeGeometry::Cylinder {
            radius,
            half_height,
        } => radius * ring + half_height * up.y.abs(),
        ShapeGeometry::Capsule {
            radius,
            half_height,
        } => radius + half_height * up.y.abs(),
        ShapeGeometry::Cone {
            radius,
            half_height,
        } => (radius * ring + half_height * up.y).max(-half_height * up.y),
        _ => unreachable!(),
    }
}

/// The contacts of the pair in one order, each as its point on `under`, its point on `body` and
/// its depth.
fn touch(
    under: (ShapeGeometry, Transform),
    body: (ShapeGeometry, Transform),
    under_first: bool,
) -> Vec<(Vec3, Vec3, Real)> {
    let [low, high] = [under, body].map(|(geom, xf)| Convex::new(geom, xf, &[], None));
    let mut points: Vec<ContactPoint> = Vec::new();
    if under_first {
        convex_manifold(&low, &high, 0.0, &mut points);
    } else {
        convex_manifold(&high, &low, 0.0, &mut points);
    }
    let ends = |c: &ContactPoint| match under_first {
        true => (c.point_a, c.point_b, -c.separation),
        false => (c.point_b, c.point_a, -c.separation),
    };
    points.iter().map(ends).collect()
}

#[test]
fn a_wheel_along_a_log_is_touched_on_the_wheel() {
    let log = Transform::new(
        Vec3::new(7.3696604805002455, 0.546, -0.095075731041522),
        Quat::from_xyzw(
            -0.1265930254023352,
            -0.12659302540233522,
            0.695682546798095,
            0.6956825467980952,
        ),
    );
    let wheel = Transform::new(
        Vec3::new(7.794865283199615, 0.8164796102590959, -0.05355687937912141),
        Quat::from_xyzw(
            -0.6523275359829309,
            -0.6333966414744865,
            -0.2939102534017989,
            0.29477829518566895,
        ),
    );
    let points = touch((LOG, log), (WHEEL, wheel), true);
    assert!(!points.is_empty());
    for (on_log, on_wheel, depth) in points {
        let far = outside(WHEEL, &wheel, on_wheel).max(outside(LOG, &log, on_log));
        assert!(far <= OUTSIDE, "{far} m outside");
        assert!((depth - 1.943904e-3).abs() < 1e-8, "depth {depth}");
    }
}

#[test]
fn contacts_along_an_edge_lie_on_both_shapes() {
    let bodies = [
        ("wheel", WHEEL),
        (
            "roll",
            ShapeGeometry::Cylinder {
                radius: 0.08,
                half_height: 0.4,
            },
        ),
        (
            "capsule",
            ShapeGeometry::Capsule {
                radius: 0.08,
                half_height: 0.3,
            },
        ),
        (
            "cone",
            ShapeGeometry::Cone {
                radius: 0.12,
                half_height: 0.2,
            },
        ),
    ];
    let (mut missed, mut gone) = (0, 0);
    for (name, geom) in bodies {
        for (under, ground) in [("log", LOG), ("step", STEP)] {
            let (mut off, mut lost, mut worst, mut deep) = (0, 0, 0.0_f64, 0.0_f64);
            for i in 1..=6000 {
                let part = |k: Real| (i as Real * k).fract();
                let both = |k: Real| 2.0 * part(k) - 1.0;
                let tilt = [0.0, 1e-9, 1e-6, 1e-4, 1e-2, 0.2][i % 6];
                let (along, lean) = (
                    Quat::from_rotation_y(0.5 * both(0.618_034)),
                    0.7 * both(0.414_214),
                );
                let (stand, edge) = match ground {
                    ShapeGeometry::Box { half_extents: h } => {
                        (Quat::IDENTITY, Vec3::new(0.0, h.y, h.z * lean.signum()))
                    }
                    _ => (
                        Quat::from_rotation_z(FRAC_PI_2),
                        Quat::from_rotation_x(lean) * Vec3::Y * 0.09,
                    ),
                };
                let level = match geom {
                    ShapeGeometry::Cone {
                        radius,
                        half_height,
                    } => (0.5 * radius / half_height).atan(),
                    _ => 0.0,
                };
                let turn = along
                    * Quat::from_rotation_x(lean)
                    * Quat::from_rotation_y(tilt * both(0.732_051))
                    * Quat::from_rotation_z(FRAC_PI_2 + level + tilt * both(0.236_068))
                    * Quat::from_rotation_y(3.0 * both(0.259_921));
                let up = along * Quat::from_rotation_x(lean) * Vec3::Y;
                let depth = 10_f64.powf(-7.0 + 5.0 * part(0.442_25));
                let place = along * (edge + Vec3::X * 0.5 * both(0.316_625))
                    + up * (reach(geom, turn.inverse() * up) - depth);
                let low = Transform::new(Vec3::ZERO, along * stand);
                let high = Transform::new(place, turn);
                for under_first in [true, false] {
                    let points = touch((ground, low), (geom, high), under_first);
                    // Bodies this level overlap by the wanted depth.
                    lost += usize::from(points.is_empty() && tilt <= 1e-6);
                    let most = points.iter().map(|p| p.2).fold(0.0, Real::max);
                    deep = deep.max(most - depth);
                    let far = (points.iter())
                        .map(|&(p, q, _)| outside(ground, &low, p).max(outside(geom, &high, q)))
                        .fold(0.0, Real::max);
                    off += usize::from(far > OUTSIDE);
                    worst = worst.max(far);
                }
            }
            println!(
                "{name} on a {under}: {off} off a shape, worst {worst:e} m, {lost} lost, {deep:e} m too deep"
            );
            missed += off + usize::from(deep > OUTSIDE);
            gone += lost;
        }
    }
    assert_eq!(gone, 0, "overlapping pairs without a contact");
    assert_eq!(missed, 0, "contacts off a shape or too deep");
}
