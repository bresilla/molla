//! Box pairs whose faces touch to rounding, shared by the CPU and device tests.

use molla_core::ShapeId;
use molla_math::{Quat, Transform, Vec3};
use molla_sim::{BodyParams, ModelBuilder};

/// Two boxes, the second lying on the first's top face `gap` apart.
pub struct Touching {
    pub label: String,
    pub shapes: [ShapeId; 2],
    pub gap: f64,
}

/// Equal cubes, a small box on a large one and a turned box, `gap` apart in every case, at
/// the origin and away from it, upright and rotated, in both body orders.
pub fn touching_boxes(builder: &mut ModelBuilder, gaps: &[f64]) -> Vec<Touching> {
    let half = Vec3::splat(0.2);
    let sizes = [
        ("equal", half, half, 0.0),
        ("small on large", Vec3::new(2.0, 0.5, 2.0), half, 0.0),
        ("turned", half, half, 0.3),
        ("shifted", half, Vec3::new(0.3, 0.1, 0.2), 0.0),
    ];
    let turns = [
        ("upright", Quat::IDENTITY),
        ("yawed", Quat::from_rotation_y(0.7)),
        (
            "tilted",
            Quat::from_rotation_x(0.4) * Quat::from_rotation_z(1.1),
        ),
        (
            "on its side",
            Quat::from_rotation_z(std::f64::consts::FRAC_PI_2),
        ),
    ];
    let places = [
        Vec3::ZERO,
        Vec3::new(0.1, 0.6, -0.3),
        Vec3::new(-3.7, 1.8, 2.3),
        Vec3::new(31.4, 27.1, -14.2),
    ];
    let mut out = Vec::new();
    for (size, lower, upper, yaw) in sizes {
        for (turn, rotation) in turns {
            for place in places {
                for &gap in gaps {
                    for swapped in [false, true] {
                        let shift = if size == "shifted" { 0.15 } else { 0.0 };
                        let offset = Vec3::new(shift, lower.y + upper.y + gap, 0.0);
                        let mut boxes = [
                            (lower, Transform::new(place, rotation)),
                            (
                                upper,
                                Transform::new(
                                    place + rotation * offset,
                                    rotation * Quat::from_rotation_y(yaw),
                                ),
                            ),
                        ];
                        if swapped {
                            boxes.reverse();
                        }
                        let shapes = boxes.map(|(half, pose)| {
                            let body = builder.add_body(BodyParams::new().with_pose(pose));
                            builder
                                .add_shape_box(body, half, Transform::IDENTITY)
                                .unwrap()
                        });
                        out.push(Touching {
                            label: format!("{size} {turn} {place:?} gap {gap:e} swapped {swapped}"),
                            shapes,
                            gap,
                        });
                    }
                }
            }
        }
    }
    out
}
