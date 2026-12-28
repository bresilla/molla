//! Short words on a plate over a vehicle, drawn as strokes.

use crate::harness::prelude::*;

type Stroke = &'static [[f64; 2]];

/// Width and strokes of a small letter; the line it stands on is at zero, small letters are 2.4
/// high.
fn letter(c: char) -> (f64, &'static [Stroke]) {
    match c {
        'c' => (2.0, &[&[[2.0, 2.4], [0.0, 2.4], [0.0, 0.0], [2.0, 0.0]]]),
        'd' => (
            2.0,
            &[&[[2.0, 4.0], [2.0, 0.0], [0.0, 0.0], [0.0, 2.4], [2.0, 2.4]]],
        ),
        'e' => (
            2.0,
            &[&[
                [2.0, 0.0],
                [0.0, 0.0],
                [0.0, 2.4],
                [2.0, 2.4],
                [2.0, 1.2],
                [0.0, 1.2],
            ]],
        ),
        'i' => (0.0, &[&[[0.0, 0.0], [0.0, 2.4]], &[[0.0, 3.5], [0.0, 3.8]]]),
        'k' => (
            1.8,
            &[
                &[[0.0, 4.0], [0.0, 0.0]],
                &[[1.8, 2.4], [0.0, 1.1], [1.8, 0.0]],
            ],
        ),
        'l' => (0.0, &[&[[0.0, 4.0], [0.0, 0.0]]]),
        'm' => (
            2.8,
            &[
                &[[0.0, 0.0], [0.0, 2.4], [2.8, 2.4], [2.8, 0.0]],
                &[[1.4, 2.4], [1.4, 0.0]],
            ],
        ),
        'n' => (2.0, &[&[[0.0, 0.0], [0.0, 2.4], [2.0, 2.4], [2.0, 0.0]]]),
        'o' => (
            2.0,
            &[&[[0.0, 0.0], [2.0, 0.0], [2.0, 2.4], [0.0, 2.4], [0.0, 0.0]]],
        ),
        'p' => (
            2.0,
            &[&[[0.0, -1.4], [0.0, 2.4], [2.0, 2.4], [2.0, 0.0], [0.0, 0.0]]],
        ),
        's' => (
            2.0,
            &[&[
                [2.0, 2.4],
                [0.0, 2.4],
                [0.0, 1.2],
                [2.0, 1.2],
                [2.0, 0.0],
                [0.0, 0.0],
            ]],
        ),
        't' => (
            1.6,
            &[
                &[[0.6, 3.6], [0.6, 0.0], [1.6, 0.0]],
                &[[0.0, 2.4], [1.6, 2.4]],
            ],
        ),
        _ => (1.0, &[]),
    }
}

const GAP: f64 = 1.1;

/// Plate with `word` on it, its middle at `at`, turned to a camera at `yaw`. Small letters are
/// `size` high.
pub fn plate(canvas: &mut Canvas, at: Vec3, yaw: f64, word: &str, size: f64) {
    let turn = Quat::from_rotation_y(yaw);
    let unit = size / 2.4;
    let wide = word.chars().map(|c| letter(c).0 + GAP).sum::<f64>() - GAP;
    let half = Vec3::new(0.5 * wide + 1.4, 3.6, 0.35) * unit;
    canvas.cuboid(Transform::new(at, turn), half, palette::IVORY);
    let mut from = -0.5 * wide;
    for c in word.chars() {
        let (width, strokes) = letter(c);
        for stroke in strokes {
            let place =
                |p: &[f64; 2]| at + turn * (Vec3::new(from + p[0], p[1] - 1.3, 0.45) * unit);
            let points: Vec<_> = stroke.iter().map(place).collect();
            for pair in points.windows(2) {
                canvas.capsule(pair[0], pair[1], 0.26 * unit, palette::GRAPHITE);
            }
        }
        from += width + GAP;
    }
}
