//! Tiled ground beyond the level studio floor, chase cameras and machine parts.
//!
//! The studio lays pale tiles at y = 0, four by four in groups with a thicker line around each.
//! `canvas.tile = Some(tile::VEHICLE)` sets the group size, [`slab`] and [`patch`] lay the tiles
//! over terrain and paint them, and `tiled(canvas, |canvas| canvas.cuboid(..))` puts them on
//! steps, ramps and banks. `canvas.relief = true` leaves out the level floor.

use super::look::{Canvas, palette};
use crate::render::draw::{Camera, Triangle};
use crate::render::studio::{TILED, TILES};
use eframe::egui::Color32;
use molla_math::{Transform, Vec3};
use std::f64::consts::TAU;

/// Plain tiles, without paint.
pub const TILE: Color32 = Color32::WHITE;
pub const GRASS: Color32 = TILE;
pub const EARTH: Color32 = TILE;
pub const ASPHALT: Color32 = TILE;
pub const CONCRETE: Color32 = TILE;
pub const STRAW: Color32 = Color32::from_rgb(214, 180, 96);
pub const RUBBER: Color32 = Color32::from_rgb(38, 40, 44);
pub const GLASS: Color32 = Color32::from_rgb(70, 104, 128);

/// Camera target that follows a moving point smoothly, without trailing one at steady speed.
pub struct Chase {
    pub at: Vec3,
    pub lag: f64,
    last: Option<Vec3>,
    velocity: Vec3,
}

impl Chase {
    pub fn new(at: Vec3, lag: f64) -> Self {
        Self {
            at,
            lag,
            last: None,
            velocity: Vec3::ZERO,
        }
    }

    pub fn follow(&mut self, target: Vec3, dt: f64) {
        let gain = 1.0 - (-dt / self.lag).exp();
        let moved = (target - self.last.unwrap_or(target)) / dt;
        self.last = Some(target);
        self.velocity += (moved - self.velocity) * gain;
        let ahead = target + self.velocity * dt * (1.0 / gain - 1.0);
        self.at += (ahead - self.at) * gain;
    }
}

/// Draw the frame from `camera`.
pub fn frame(canvas: &mut Canvas, camera: Camera) {
    canvas.camera = Some(camera);
}

/// Ground triangle of tiles painted `color`, seen from above. It receives shadows, casts none.
pub fn slab(canvas: &mut Canvas, mut p: [Vec3; 3], color: Color32) {
    if (p[1] - p[0]).cross(p[2] - p[0]).y < 0.0 {
        p.swap(1, 2);
    }
    canvas.triangles.push(Triangle {
        p,
        color,
        material: TILES,
        surface: None,
    });
}

/// Everything `draw` adds carries the tiles, painted its own colour, and casts shadows.
pub fn tiled(canvas: &mut Canvas, draw: impl FnOnce(&mut Canvas)) {
    let first = canvas.triangles.len();
    draw(canvas);
    for t in &mut canvas.triangles[first..] {
        t.material = TILED;
    }
}

pub fn soil(canvas: &mut Canvas, p: [Vec3; 3], color: Color32) {
    slab(canvas, p, color);
}

/// Horizontal rectangle of tiles painted `color` between two corners, at the height of `a`.
pub fn patch(canvas: &mut Canvas, a: Vec3, b: Vec3, color: Color32) {
    let (c, d) = (Vec3::new(b.x, a.y, a.z), Vec3::new(a.x, a.y, b.z));
    let b = b.with_y(a.y);
    slab(canvas, [a, c, b], color);
    slab(canvas, [a, b, d], color);
}

pub fn ground(_: &mut Canvas, _: Vec3, _: f64, _: Color32) {}

/// Convex side profile in the local XY plane of `pose`, extruded over +-`half_width` along Z.
pub fn prism(
    canvas: &mut Canvas,
    pose: Transform,
    profile: &[[f64; 2]],
    half_width: f64,
    color: Color32,
) {
    let n = profile.len();
    let mean = profile
        .iter()
        .fold(Vec3::ZERO, |s, p| s + Vec3::new(p[0], p[1], 0.0))
        / n as f64;
    let inside = pose.transform_point(mean);
    let at = |i: usize, side: f64| {
        let p = profile[i % n];
        pose.transform_point(Vec3::new(p[0], p[1], side * half_width))
    };
    for i in 0..n {
        canvas.quad(
            [at(i, -1.0), at(i + 1, -1.0), at(i + 1, 1.0), at(i, 1.0)],
            inside,
            color,
        );
    }
    for side in [-1.0, 1.0] {
        for i in 1..n - 1 {
            let [a, b, c] = [at(0, side), at(i, side), at(i + 1, side)];
            canvas.quad([a, b, c, c], inside, color);
        }
    }
}

/// Box of half extents `half` centred at `at` in the frame `pose`.
pub fn block(canvas: &mut Canvas, pose: Transform, at: Vec3, half: Vec3, color: Color32) {
    canvas.cuboid(pose.compose(&Transform::from_translation(at)), half, color);
}

/// Tyre with a dished rim, hub and wheel bolts, spinning about the local Z axis of `pose`.
pub fn wheel(canvas: &mut Canvas, pose: Transform, radius: f64, width: f64, rim: Color32) {
    let axle = pose.rotation * Vec3::Z;
    let half = axle * (0.5 * width);
    let at = pose.position;
    canvas.cylinder(at - half, at + half, radius, RUBBER);
    canvas.cylinder(at - half * 1.03, at + half * 1.03, 0.62 * radius, rim);
    canvas.cylinder(
        at - half * 1.08,
        at + half * 1.08,
        0.2 * radius,
        palette::GRAPHITE,
    );
    for i in 0..5 {
        let angle = TAU * i as f64 / 5.0;
        let spoke = pose.rotation * Vec3::new(angle.cos(), angle.sin(), 0.0) * (0.42 * radius);
        canvas.cylinder(
            at + spoke - half * 1.05,
            at + spoke + half * 1.05,
            0.09 * radius,
            palette::GRAPHITE,
        );
    }
}

/// Lugs across the tread of a [`wheel`].
pub fn lugs(canvas: &mut Canvas, pose: Transform, radius: f64, width: f64, count: usize) {
    for i in 0..count {
        let angle = TAU * i as f64 / count as f64;
        let turn = molla_math::Quat::from_rotation_z(angle);
        let bar = pose.compose(&Transform::new(turn * (Vec3::X * radius), turn));
        canvas.cuboid(
            bar,
            Vec3::new(0.03 * radius, 0.045 * radius, 0.5 * width),
            RUBBER,
        );
    }
}

/// Self-lit ball.
pub fn glow(canvas: &mut Canvas, at: Vec3, radius: f64, color: Color32) {
    let first = canvas.triangles.len();
    canvas.ball(at, radius, color);
    for t in &mut canvas.triangles[first..] {
        t.material = 14.0;
    }
}

/// Traffic cone standing at `base`.
pub fn cone(canvas: &mut Canvas, base: Vec3, height: f64) {
    let foot = Vec3::new(0.24, 0.02, 0.24) * (height / 0.7);
    canvas.cuboid(
        Transform::from_translation(base + Vec3::Y * foot.y),
        foot,
        palette::GRAPHITE,
    );
    let orange = Color32::from_rgb(236, 102, 38);
    let radius = |s: f64| (0.17 - 0.13 * s) * (height / 0.7);
    let segments = 20;
    for (low, high, color) in [
        (0.0, 0.45, orange),
        (0.45, 0.68, palette::IVORY),
        (0.68, 1.0, orange),
    ] {
        let ring = |s: f64, j: usize| {
            let a = TAU * j as f64 / segments as f64;
            base + Vec3::new(radius(s) * a.cos(), 0.04 + s * height, radius(s) * a.sin())
        };
        for j in 0..segments {
            canvas.quad(
                [
                    ring(low, j),
                    ring(low, j + 1),
                    ring(high, j + 1),
                    ring(high, j),
                ],
                base + Vec3::Y * (0.5 * (low + high) * height),
                color,
            );
        }
    }
    let top = base + Vec3::Y * (0.04 + height);
    canvas.cylinder(top - Vec3::Y * 0.01, top, radius(1.0), orange);
}

/// Convex hull of `points`, counter-clockwise (monotone chain).
fn hull(mut points: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let turn = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let half = |points: &mut dyn Iterator<Item = [f64; 2]>| {
        let mut chain: Vec<[f64; 2]> = Vec::new();
        for p in points {
            while chain.len() > 1 && turn(chain[chain.len() - 2], chain[chain.len() - 1], p) <= 0.0
            {
                chain.pop();
            }
            chain.push(p);
        }
        chain.pop();
        chain
    };
    let mut lower = half(&mut points.iter().copied());
    lower.extend(half(&mut points.iter().rev().copied()));
    lower
}

/// Belt stretched around circles `(centre, radius)` in the local XY plane at `z`, its shoes
/// carried forward along the top by `travel` metres.
pub fn belt(
    canvas: &mut Canvas,
    pose: Transform,
    circles: &[([f64; 2], f64)],
    z: f64,
    width: f64,
    travel: f64,
) {
    const SHOES: usize = 46;
    let rim = circles.iter().flat_map(|&(c, r)| {
        (0..32).map(move |k| {
            let a = TAU * k as f64 / 32.0;
            [c[0] + r * a.cos(), c[1] + r * a.sin()]
        })
    });
    let mut path = hull(rim.collect());
    path.reverse();
    let n = path.len();
    let point = |i: usize| Vec3::new(path[i % n][0], path[i % n][1], 0.0);
    let length: f64 = (0..n).map(|i| point(i).distance(point(i + 1))).sum();
    let pitch = length / SHOES as f64;
    let mut wanted: Vec<f64> = (0..SHOES)
        .map(|k| (k as f64 * pitch + travel).rem_euclid(length))
        .collect();
    wanted.sort_by(f64::total_cmp);
    let mut wanted = wanted.into_iter().peekable();
    let mut passed = 0.0;
    for i in 0..n {
        let (a, b) = (point(i), point(i + 1));
        let along = b - a;
        let span = along.length();
        while let Some(s) = wanted.next_if(|s| *s < passed + span) {
            let tangent = along / span;
            let at = a + tangent * (s - passed) + Vec3::Z * z;
            let turn = molla_math::Quat::from_rotation_z(tangent.y.atan2(tangent.x));
            let shoe = pose.compose(&Transform::new(at, turn));
            block(
                canvas,
                shoe,
                Vec3::Y * -0.015,
                Vec3::new(0.46 * pitch, 0.018, 0.5 * width),
                RUBBER,
            );
            block(
                canvas,
                shoe,
                Vec3::Y * 0.012,
                Vec3::new(0.09 * pitch, 0.022, 0.5 * width),
                palette::GRAPHITE,
            );
        }
        passed += span;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hull_keeps_only_the_outer_corners() {
        let square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let mut points = square.to_vec();
        points.extend([[0.5, 0.5], [0.5, 0.0], [0.2, 0.9]]);
        assert_eq!(hull(points), square);
    }

    #[test]
    fn slabs_face_up_and_only_tiled_blocks_cast_shadows() {
        let mut canvas = Canvas::default();
        slab(&mut canvas, [Vec3::ZERO, Vec3::X, Vec3::Z], TILE);
        let [a, b, c] = canvas.triangles[0].p;
        assert!((b - a).cross(c - a).y > 0.0);
        tiled(&mut canvas, |canvas| {
            canvas.cuboid(Transform::IDENTITY, Vec3::ONE, palette::CORAL);
        });
        let materials: Vec<f32> = canvas.triangles.iter().map(|t| t.material).collect();
        assert_eq!(materials[0], TILES);
        assert!(materials.len() > 1 && materials[1..].iter().all(|m| *m == TILED));
    }
}
