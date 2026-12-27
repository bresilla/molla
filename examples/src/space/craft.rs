//! Parts shared by the free-floating spacecraft scenes.

use crate::harness::prelude::*;
use crate::robots::kit;

/// Gold thermal foil.
pub const FOIL: Color32 = Color32::from_rgb(222, 164, 62);
/// Solar cells and the gaps between them.
pub const CELLS: Color32 = Color32::from_rgb(38, 78, 158);

/// Solar panel in the X-Y plane of `pose`: a frame in `rim`, blue cells on the +Z face and a pale back.
pub fn solar_panel(canvas: &mut Canvas, pose: Transform, half: Vec3, rim: Color32) {
    kit::rounded_box(canvas, pose, half, 0.4 * half.z, kit::PAINT, rim);
    let edge = 0.035;
    let (w, h) = (half.x - edge, half.y - edge);
    let columns = (w / 0.09).round().max(1.0) as usize;
    let rows = (h / 0.09).round().max(1.0) as usize;
    let (dx, dy) = (w / columns as f64, h / rows as f64);
    for i in 0..columns {
        for j in 0..rows {
            let at = Vec3::new(
                -w + dx * (2 * i + 1) as f64,
                -h + dy * (2 * j + 1) as f64,
                0.0,
            );
            let corner = |x: f64, y: f64| {
                pose.transform_point(
                    at + Vec3::new(x * (dx - 0.004), y * (dy - 0.004), half.z + 0.0015),
                )
            };
            let shade = palette::mix(CELLS, palette::SKY, 0.12 * ((i + j) % 2) as f64);
            canvas.quad(
                [
                    corner(-1.0, -1.0),
                    corner(1.0, -1.0),
                    corner(1.0, 1.0),
                    corner(-1.0, 1.0),
                ],
                pose.position,
                shade,
            );
        }
    }
    let back = |x: f64, y: f64| pose.transform_point(Vec3::new(x * w, y * h, -half.z - 0.0015));
    canvas.quad(
        [
            back(-1.0, -1.0),
            back(1.0, -1.0),
            back(1.0, 1.0),
            back(-1.0, 1.0),
        ],
        pose.position,
        palette::IVORY,
    );
}

/// Box-shaped satellite body: a coloured shell with foil panels, corner posts and a nozzle on -X.
pub fn bus(canvas: &mut Canvas, pose: Transform, half: Vec3, tint: Color32) {
    kit::rounded_box(canvas, pose, half, 0.03, kit::PAINT, tint);
    let place = |at: Vec3| Transform::new(pose.transform_point(at), pose.rotation);
    for s in [-1.0, 1.0] {
        kit::rounded_box(
            canvas,
            place(Vec3::Z * s * half.z),
            Vec3::new(0.74 * half.x, 0.74 * half.y, 0.012),
            0.008,
            kit::METAL,
            FOIL,
        );
        kit::rounded_box(
            canvas,
            place(Vec3::Y * s * half.y),
            Vec3::new(0.8 * half.x, 0.012, 0.8 * half.z),
            0.008,
            kit::PAINT,
            palette::IVORY,
        );
        for t in [-1.0, 1.0] {
            let at = Vec3::new(s * half.x, 0.0, t * half.z);
            kit::rounded_box(
                canvas,
                place(at * 0.985),
                Vec3::new(0.03, 1.02 * half.y, 0.03),
                0.01,
                kit::PAINT,
                palette::GRAPHITE,
            );
        }
    }
    let back = |x: f64| pose.transform_point(Vec3::NEG_X * (half.x + x));
    kit::hub(
        canvas,
        back(0.03),
        pose.rotation * Vec3::X,
        0.03,
        0.42 * half.y,
        kit::PAINT,
        palette::GRAPHITE,
    );
    kit::loft(
        canvas,
        kit::along(back(0.05), back(1.0), pose.rotation * Vec3::Z),
        &[
            kit::ring(0.0, 0.10 * half.y, 0.10 * half.y),
            kit::ring(0.10, 0.17 * half.y, 0.17 * half.y),
            kit::ring(0.20, 0.30 * half.y, 0.30 * half.y),
        ],
        2.0,
        kit::METAL,
        kit::ALLOY,
    );
}

/// Dish antenna on a short mast at `foot`, looking along `axis`.
pub fn dish(canvas: &mut Canvas, foot: Vec3, axis: Vec3, radius: f64) {
    let axis = axis.normalize();
    let hub = foot + axis * 0.5 * radius;
    canvas.capsule(foot, hub, 0.07 * radius, palette::STEEL);
    let frame = kit::along(hub, hub + axis, axis.any_orthonormal_vector());
    let rings: Vec<_> = (0..=6)
        .map(|k| {
            let r = radius * (f64::from(k) / 6.0).max(0.08);
            kit::ring(0.35 * r * r / radius, r, r)
        })
        .collect();
    kit::loft(canvas, frame, &rings, 2.0, kit::PAINT, palette::IVORY);
    canvas.capsule(
        hub,
        hub + axis * 0.75 * radius,
        0.03 * radius,
        palette::STEEL,
    );
    canvas.ball(hub + axis * 0.75 * radius, 0.09 * radius, palette::GRAPHITE);
}
