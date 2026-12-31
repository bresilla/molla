//! A pair of shapes gives the same contact in either order, only mirrored. Points that carry
//! less than 0.01 % of the load of their pair are left out.

use molla_geometry::{ContactPoint, Convex, convex_manifold};
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sim::ShapeGeometry;
use std::f64::consts::PI;

/// Allowed difference of the normals (rad), depths and points (m), for shapes of about 0.3 m.
const NORMAL: Real = 1e-4;
const DEPTH: Real = 1e-6;
const POINT: Real = 1e-4;
/// Share of the summed depths below which a point is left out.
const UNLOADED: Real = 1e-4;
/// Poses per pair and way of placing.
const POSES: usize = 1000;

struct Dice(u64);

impl Dice {
    fn next(&mut self) -> Real {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as Real / (1u64 << 53) as Real
    }

    fn direction(&mut self) -> Vec3 {
        let z = 2.0 * self.next() - 1.0;
        let (sin, cos) = (2.0 * PI * self.next()).sin_cos();
        Vec3::new(cos, sin, 0.0) * (1.0 - z * z).sqrt() + Vec3::Z * z
    }

    fn turn(&mut self) -> Quat {
        let axis = self.direction();
        Quat::from_axis_angle(axis, 2.0 * PI * self.next())
    }
}

fn shapes() -> [(&'static str, ShapeGeometry); 7] {
    [
        (
            "round tread",
            ShapeGeometry::RoundCylinder {
                half_height: 1e-4,
                radius: 0.3,
                border_radius: 0.12,
            },
        ),
        (
            "round wheel",
            ShapeGeometry::RoundCylinder {
                half_height: 0.1,
                radius: 0.22,
                border_radius: 0.03,
            },
        ),
        (
            "cylinder",
            ShapeGeometry::Cylinder {
                half_height: 0.17,
                radius: 0.3,
            },
        ),
        (
            "capsule",
            ShapeGeometry::Capsule {
                half_height: 0.25,
                radius: 0.1,
            },
        ),
        (
            "cone",
            ShapeGeometry::Cone {
                half_height: 0.2,
                radius: 0.2,
            },
        ),
        (
            "box",
            ShapeGeometry::Box {
                half_extents: Vec3::new(0.3, 0.2, 0.25),
            },
        ),
        (
            "blade",
            ShapeGeometry::Box {
                half_extents: Vec3::new(0.3, 0.2, 0.0015),
            },
        ),
    ]
}

/// The contacts seen from the other shape.
fn mirrored(points: &[ContactPoint]) -> Vec<ContactPoint> {
    (points.iter())
        .map(|c| ContactPoint {
            point_a: c.point_b,
            point_b: c.point_a,
            normal: -c.normal,
            separation: c.separation,
        })
        .collect()
}

/// The contacts that carry a load, for forces that grow with the depth.
fn loaded(points: &[ContactPoint]) -> Vec<ContactPoint> {
    let sum: Real = points.iter().map(|c| (-c.separation).max(0.0)).sum();
    (points.iter().copied())
        .filter(|c| -c.separation > UNLOADED * sum)
        .collect()
}

/// Largest differences between two sets of contacts: normals, greatest depths, and the way
/// from a point to the nearest one of the other set.
fn differences(a: &[ContactPoint], b: &[ContactPoint]) -> [Real; 3] {
    if a.is_empty() || b.is_empty() {
        let lost = if a.len() == b.len() {
            0.0
        } else {
            Real::INFINITY
        };
        return [lost; 3];
    }
    let deepest = |set: &[ContactPoint]| {
        (set.iter())
            .map(|c| -c.separation)
            .fold(Real::NEG_INFINITY, Real::max)
    };
    let mut worst = [0.0, (deepest(a) - deepest(b)).abs(), 0.0];
    for (from, to) in [(a, b), (b, a)] {
        for c in from {
            let near = (to.iter())
                .min_by(|p, q| {
                    let way = |k: &ContactPoint| (k.midpoint() - c.midpoint()).length();
                    way(p).total_cmp(&way(q))
                })
                .unwrap();
            worst[0] = worst[0].max((near.normal - c.normal).length());
            worst[2] = worst[2].max((near.midpoint() - c.midpoint()).length());
        }
    }
    worst
}

/// Every pair with a round shape, 0.01 to 10 mm deep: turned freely, and with both axes
/// parallel but for up to 0.1 rad.
#[test]
fn a_round_pair_touches_alike_in_either_order() {
    let mut dice = Dice(7);
    let shapes = shapes();
    let mut faults = Vec::new();
    println!("pair: poses off in normal, depth, point; largest differences (rad, m, m)");
    for (i, &(first, one)) in shapes.iter().enumerate() {
        for &(second, other) in &shapes[i..] {
            if i >= 5 {
                continue;
            }
            for (way, aligned) in [("free", false), ("near parallel", true)] {
                let (mut off, mut most) = ([0usize; 3], [0.0 as Real; 3]);
                let mut example = String::new();
                for _ in 0..POSES {
                    let base = dice.turn();
                    let turn = if aligned {
                        let lean = Quat::from_axis_angle(dice.direction(), 0.1 * dice.next());
                        lean * base * Quat::from_rotation_y(2.0 * PI * dice.next())
                    } else {
                        dice.turn()
                    };
                    let out = dice.direction();
                    let depth = 1e-5 * (1000.0 as Real).powf(dice.next());
                    let a = Convex::new(one, Transform::new(Vec3::ZERO, base), &[], None);
                    let still = Convex::new(other, Transform::new(Vec3::ZERO, turn), &[], None);
                    let aside = {
                        let v = dice.direction() * 0.1 * dice.next();
                        v - out * v.dot(out)
                    };
                    let reach = a.surface_support(out) - still.surface_support(-out);
                    let at = out * (reach.dot(out) - depth) + aside;
                    let b = Convex::new(other, Transform::new(at, turn), &[], None);
                    let (mut there, mut back) = (Vec::new(), Vec::new());
                    convex_manifold(&a, &b, 0.0, &mut there);
                    convex_manifold(&b, &a, 0.0, &mut back);
                    let found = differences(&loaded(&there), &loaded(&mirrored(&back)));
                    let bad = [found[0] > NORMAL, found[1] > DEPTH, found[2] > POINT];
                    if bad.contains(&true) && example.is_empty() {
                        example = format!("{base:?} | {turn:?} | {at:?}\n  {there:?}\n  {back:?}");
                    }
                    for k in 0..3 {
                        off[k] += usize::from(bad[k]);
                        most[k] = most[k].max(found[k]);
                    }
                }
                println!(
                    "{first}, {second}, {way}: {off:?} of {POSES}; {:.1e} {:.1e} {:.1e}",
                    most[0], most[1], most[2]
                );
                if off != [0; 3] {
                    faults.push(format!("{first}, {second}, {way}: {off:?}"));
                    println!("EXAMPLE {example}");
                }
            }
        }
    }
    assert!(
        faults.is_empty(),
        "poses off in normal, depth, point: {faults:#?}"
    );
}
