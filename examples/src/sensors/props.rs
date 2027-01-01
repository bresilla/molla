//! Set pieces shared by the sensor scenes.

use crate::harness::prelude::*;
use std::f64::consts::PI;

/// Sand bed inside a low steel frame, drawn only; `half` is its extent along x and z.
pub fn sand_bed(canvas: &mut Canvas, centre: Vec3, half: (f64, f64), sand: Color32) {
    const RIM: f64 = 0.12;
    let at = |x: f64, y: f64, z: f64| Transform::from_translation(centre + Vec3::new(x, y, z));
    canvas.cuboid(at(0.0, 0.01, 0.0), Vec3::new(half.0, 0.01, half.1), sand);
    for side in [-1.0, 1.0] {
        canvas.cuboid(
            at(side * (half.0 + RIM), 0.06, 0.0),
            Vec3::new(RIM, 0.06, half.1 + 2.0 * RIM),
            palette::STEEL,
        );
        canvas.cuboid(
            at(0.0, 0.06, side * (half.1 + RIM)),
            Vec3::new(half.0, 0.06, RIM),
            palette::STEEL,
        );
    }
}

/// Wheels and windows, drawn only, on a box-shaped car driving along its local x axis.
pub fn car_trim(canvas: &mut Canvas, pose: Transform, half: Vec3) {
    let radius = 0.42 * half.y;
    let floor = -pose.position.y;
    for (x, side) in [(-0.6, -1.0), (-0.6, 1.0), (0.6, -1.0), (0.6, 1.0)] {
        let hub = |z: f64| {
            pose.transform_point(Vec3::new(x * half.x, floor + radius, side * (half.z + z)))
        };
        canvas.cylinder(hub(-0.14), hub(0.03), radius, palette::GRAPHITE);
        canvas.cylinder(hub(0.0), hub(0.04), 0.5 * radius, palette::STEEL);
    }
    let window = Transform::new(
        pose.transform_point(Vec3::new(-0.1 * half.x, 0.45 * half.y, 0.0)),
        pose.rotation,
    );
    let glass = Vec3::new(0.62 * half.x, 0.26 * half.y, half.z + 0.01);
    canvas.cuboid(window, glass, palette::GRAPHITE);
}

/// Painted road along x: solid lines at both `z` edges and a dashed line at `middle`.
pub fn lanes(canvas: &mut Canvas, x: (f64, f64), z: (f64, f64), middle: Option<f64>) {
    let mut paint = |from: f64, to: f64, z: f64, half: f64, colour: Color32| {
        let at = Transform::from_translation(Vec3::new(0.5 * (from + to), 0.004, z));
        canvas.cuboid(at, Vec3::new(0.5 * (to - from), 0.004, half), colour);
    };
    for edge in [z.0, z.1] {
        paint(x.0, x.1, edge, 0.08, palette::AMBER);
    }
    if let Some(middle) = middle {
        let mut from = x.0 + 1.0;
        while from + 2.0 <= x.1 {
            paint(from, from + 2.0, middle, 0.06, palette::TEAL);
            from += 4.0;
        }
    }
}

/// Half extents and world poses of the boxes of a sunken ship lying at `pose`: hull, bow,
/// deckhouse and mast.
pub fn wreck(pose: Transform) -> [(Vec3, Transform); 4] {
    [
        (Vec3::new(0.0, 0.45, 0.0), Vec3::new(3.0, 0.45, 0.9), 0.0),
        (
            Vec3::new(3.0, 0.4, 0.0),
            Vec3::new(0.64, 0.4, 0.64),
            0.25 * PI,
        ),
        (Vec3::new(-1.7, 1.2, 0.0), Vec3::new(0.7, 0.32, 0.6), 0.0),
        (Vec3::new(0.9, 1.5, 0.0), Vec3::new(0.06, 0.62, 0.06), 0.0),
    ]
    .map(|(at, half, turn)| {
        let part = Transform::new(at, Quat::from_rotation_y(turn));
        (half, pose.compose(&part))
    })
}

/// Survey vehicle heading along its local x axis: hull, tail cap, fins and side transducers.
pub fn survey_vehicle(canvas: &mut Canvas, pose: Transform) {
    let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y, z));
    canvas.capsule(at(-0.9, 0.0, 0.0), at(0.9, 0.0, 0.0), 0.26, palette::TEAL);
    canvas.cylinder(
        at(-1.35, 0.0, 0.0),
        at(-1.2, 0.0, 0.0),
        0.2,
        palette::GRAPHITE,
    );
    let mut part = |x: f64, y: f64, z: f64, half: Vec3, colour: Color32| {
        canvas.cuboid(Transform::new(at(x, y, z), pose.rotation), half, colour);
    };
    for s in [-1.0, 1.0] {
        let (flat, upright) = (Vec3::new(0.14, 0.02, 0.18), Vec3::new(0.14, 0.18, 0.02));
        part(-1.05, 0.0, 0.36 * s, flat, palette::AMBER);
        part(-1.05, 0.36 * s, 0.0, upright, palette::AMBER);
        let strip = Vec3::new(0.45, 0.05, 0.03);
        part(0.2, -0.12, 0.22 * s, strip, palette::GRAPHITE);
    }
}
