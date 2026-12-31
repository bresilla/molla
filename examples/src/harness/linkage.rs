//! Drawing of wheel suspensions: arms, upright, rods, coil spring with damper.

use super::look::{Canvas, palette};
use eframe::egui::Color32;
use molla_math::Vec3;
use molla_solvers::suspension::{CornerPoints, RubberPoints};
use std::f64::consts::TAU;

/// Radius of a bump rubber (m).
const RUBBER: f64 = 0.0216;
/// Length of the rod's end above the upper plate (m).
const NECK: f64 = 0.04;
/// Length of the sleeve between the upper plate and the rubber (m).
const SLEEVE: f64 = 0.03;

/// Colours of the parts of a suspension.
#[derive(Clone, Copy)]
pub struct Paint {
    pub arms: Color32,
    pub upright: Color32,
    pub rods: Color32,
    pub coil: Color32,
}

impl Default for Paint {
    fn default() -> Self {
        Self {
            arms: palette::CORAL,
            upright: palette::SKY,
            rods: palette::VIOLET,
            coil: palette::AMBER,
        }
    }
}

/// Everything of a suspension but its wheel, in tubes `size` thick.
pub fn draw(canvas: &mut Canvas, points: &CornerPoints, size: f64, paint: Paint) {
    for [a, b, joint] in &points.arms {
        for bushing in [a, b] {
            canvas.capsule(*bushing, *joint, 0.5 * size, paint.arms);
        }
        let axis = (*a - *b).normalize_or_zero() * size;
        for bushing in [a, b] {
            canvas.cylinder(*bushing - axis, *bushing + axis, 0.8 * size, palette::STEEL);
        }
        canvas.ball(*joint, 0.85 * size, palette::STEEL);
    }
    for [a, b] in &points.rods {
        canvas.capsule(*a, *b, 0.35 * size, paint.rods);
        canvas.ball(*a, 0.55 * size, palette::STEEL);
        canvas.ball(*b, 0.55 * size, palette::STEEL);
        // Steering arm from the kingpin to the rod.
        let [low, high] = points.kingpin;
        let along = high - low;
        let foot = ((*b - low).dot(along) / along.length_squared()).clamp(0.0, 1.0);
        canvas.capsule(low + along * foot, *b, 0.45 * size, paint.upright);
    }
    let [low, high] = points.kingpin;
    canvas.capsule(low, high, 0.65 * size, paint.upright);
    canvas.cylinder(0.5 * (low + high), points.hub, size, paint.upright);
    coil(canvas, points.spring, points.rubber, size, paint.coil);
}

/// Damper with a coil around it between its upper and lower end, and the rubber on its rod.
pub fn coil(
    canvas: &mut Canvas,
    ends: [Vec3; 2],
    rubber: Option<RubberPoints>,
    size: f64,
    colour: Color32,
) {
    const TURNS: f64 = 7.0;
    const PIECES: usize = 112;
    let [top, foot] = ends;
    let axis = top - foot;
    let u = axis.cross(Vec3::X).normalize_or(Vec3::Z);
    let v = axis.normalize_or(Vec3::Y).cross(u);
    // The rubber hangs on a sleeve below the upper plate, where it can be seen.
    let down = -axis.normalize_or(Vec3::Y);
    let drop = down * (NECK + SLEEVE);
    let tube = rubber.map_or(foot + axis * 0.55, |r| r.tube + drop);
    let seat = rubber.map_or(foot + axis * 0.9, |_| top + down * NECK);
    canvas.cylinder(foot, tube, 0.75 * size, palette::GRAPHITE);
    if let Some(rubber) = rubber {
        canvas.cylinder(seat, top + drop, 0.5 * size, palette::STEEL);
        // Squeezed rubber bulges by its volume.
        let radius = RUBBER / (1.0 - 0.5 * rubber.squeeze).sqrt();
        canvas.cylinder(
            rubber.ends[0] + drop,
            rubber.ends[1] + drop,
            radius,
            palette::ROSE,
        );
    }
    canvas.cylinder(foot, top, 0.35 * size, palette::IVORY);
    for centre in [foot + axis * 0.12, seat] {
        let half = axis.normalize_or(Vec3::Y) * (0.12 * size);
        canvas.cylinder(centre - half, centre + half, 1.75 * size, palette::GRAPHITE);
    }
    let low = foot + axis * 0.14;
    let point = |k: usize| {
        let s = k as f64 / PIECES as f64;
        let angle = TAU * TURNS * s;
        low.lerp(seat, s) + (u * angle.cos() + v * angle.sin()) * (1.4 * size)
    };
    for k in 0..PIECES {
        canvas.capsule(point(k), point(k + 1), 0.24 * size, colour);
    }
    canvas.ball(foot, 0.6 * size, palette::STEEL);
    canvas.ball(top, 0.6 * size, palette::STEEL);
}
