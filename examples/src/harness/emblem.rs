//! The pixel alien, printed on a cloth: its cells are cut along the triangles of the drawn cloth, so
//! that they wrinkle and fold with it. Only drawn; the cloth does not feel it.

use super::look::{Canvas, loop_subdivide};
use eframe::egui::Color32;
use molla_math::Vec3;

const COLUMNS: usize = 36;
/// Rows of cells from the top, the leftmost cell in the highest bit.
const ROWS: [u64; 43] = [
    0x0003fc000,
    0x001fff800,
    0x007fffe00,
    0x01fffff80,
    0x03fffffc0,
    0x07fffffe0,
    0x0fffffff0,
    0x1bfffffd8,
    0x37fffffec,
    0x27fffffe4,
    0x67fffffe6,
    0x67fffffe6,
    0xcfffffff3,
    0xcfffffff3,
    0x8fffffff1,
    0x1fffffff8,
    0x3fffffffc,
    0xfffffffff,
    0xfffffffff,
    0xfffffffff,
    0xfffffffff,
    0xf3fffffcf,
    0x60fffff06,
    0x603fffc06,
    0x601bfd806,
    0x300dfb00c,
    0x3005fa00c,
    0x1802f4018,
    0x1c02f4038,
    0x0e0168070,
    0x0fe1687f0,
    0x07fdfbfe0,
    0x003fffc00,
    0x009f6f900,
    0x00dfffb00,
    0x00cfff300,
    0x00efff700,
    0x007f0fe00,
    0x003ef7c00,
    0x001fff800,
    0x0007fe000,
    0x0003fc000,
    0x0001f8000,
];
/// How far the print stands off the cloth on both sides (m).
const LIFT: f64 = 4.0e-4;
pub const CREAM: Color32 = Color32::from_rgb(255, 252, 238);

/// A triangle of the print: the cloth triangle it lies on, and the weights of that one's corners at
/// each of its own.
struct Piece {
    on: [usize; 3],
    weights: [[f64; 3]; 3],
}

/// Alien in the middle of a cloth.
pub struct Emblem {
    pieces: Vec<Piece>,
}

/// Runs of filled cells as row, first column and the column behind the last.
fn strips() -> impl Iterator<Item = (usize, usize, usize)> {
    ROWS.iter().enumerate().flat_map(|(row, bits)| {
        let filled = move |c: usize| c < COLUMNS && bits >> (COLUMNS - 1 - c) & 1 == 1;
        let starts = (0..COLUMNS).filter(move |&c| filled(c) && (c == 0 || !filled(c - 1)));
        starts.map(move |a| (row, a, (a..).find(|&c| !filled(c)).unwrap_or(COLUMNS)))
    })
}

/// The part of a polygon where `side` is not negative.
fn cut(shape: &[[f64; 2]], side: impl Fn([f64; 2]) -> f64) -> Vec<[f64; 2]> {
    let mut kept = Vec::with_capacity(shape.len() + 1);
    for (i, &a) in shape.iter().enumerate() {
        let b = shape[(i + 1) % shape.len()];
        let (left, right) = (side(a), side(b));
        if left >= 0.0 {
            kept.push(a);
        }
        if left * right < 0.0 {
            let part = left / (left - right);
            kept.push([0, 1].map(|k| a[k] + part * (b[k] - a[k])));
        }
    }
    kept
}

/// Twice the area of a triangle, positive if its corners turn left.
fn doubled(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

impl Emblem {
    /// Alien over a `share` of the width of a cloth whose nodes lie flat at `rest`, X to the right
    /// and Y up.
    pub fn new(rest: &[Vec3], triangles: &[[usize; 3]], share: f64) -> Self {
        let (low, high) = rest.iter().fold(
            (Vec3::splat(f64::INFINITY), Vec3::splat(f64::NEG_INFINITY)),
            |(low, high), p| (low.min(*p), high.max(*p)),
        );
        let cell = share * (high.x - low.x) / COLUMNS as f64;
        let middle = 0.5 * (low + high);
        let left = middle.x - 0.5 * cell * COLUMNS as f64;
        let top = middle.y + 0.5 * cell * ROWS.len() as f64;
        let (points, faces) = loop_subdivide(rest, triangles);
        let mut pieces = Vec::new();
        for on in faces {
            let [a, b, c] = on.map(|i| [points[i].x, points[i].y]);
            let whole = doubled(a, b, c);
            for (row, first, end) in strips() {
                let x = [first, end].map(|k| left + cell * k as f64);
                let y = [row + 1, row].map(|k| top - cell * k as f64);
                let ends = |k: usize| {
                    let low = a[k].min(b[k]).min(c[k]);
                    [low, a[k].max(b[k]).max(c[k])]
                };
                let apart =
                    |own: [f64; 2], other: [f64; 2]| own[1] <= other[0] || other[1] <= own[0];
                if apart(ends(0), x) || apart(ends(1), y) {
                    continue;
                }
                let mut shape = vec![[x[0], y[0]], [x[1], y[0]], [x[1], y[1]], [x[0], y[1]]];
                for [from, to] in [[a, b], [b, c], [c, a]] {
                    shape = cut(&shape, |p| doubled(from, to, p) * whole.signum());
                }
                let weights = |p: [f64; 2]| {
                    [doubled(b, c, p), doubled(c, a, p), doubled(a, b, p)].map(|w| w / whole)
                };
                for k in 2..shape.len() {
                    pieces.push(Piece {
                        on,
                        weights: [shape[0], shape[k - 1], shape[k]].map(weights),
                    });
                }
            }
        }
        Self { pieces }
    }

    /// Draws the print on the cloth that [`Canvas::fabric`] draws from the same nodes.
    pub fn draw(
        &self,
        canvas: &mut Canvas,
        points: &[Vec3],
        triangles: &[[usize; 3]],
        color: Color32,
    ) {
        let (points, faces) = loop_subdivide(points, triangles);
        let mut normals = vec![Vec3::ZERO; points.len()];
        for t in &faces {
            let n = (points[t[1]] - points[t[0]]).cross(points[t[2]] - points[t[0]]);
            for &i in t {
                normals[i] += n;
            }
        }
        for n in &mut normals {
            *n = n.normalize_or(Vec3::Y);
        }
        for piece in &self.pieces {
            let mean = |of: &[Vec3], w: [f64; 3]| -> Vec3 {
                piece.on.iter().zip(w).map(|(&i, w)| of[i] * w).sum()
            };
            let at = piece.weights.map(|w| mean(&points, w));
            let out = piece
                .weights
                .map(|w| mean(&normals, w).normalize_or(Vec3::Y));
            for side in [1.0, -1.0] {
                let lifted = std::array::from_fn(|k| at[k] + out[k] * (side * LIFT));
                canvas.smooth(lifted, out.map(|n| n * side), color);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flat cloth of `n` cells each way.
    fn cloth(size: [f64; 2], n: usize) -> (Vec<Vec3>, Vec<[usize; 3]>) {
        let at = |i: usize, j: usize| j * (n + 1) + i;
        let nodes = (0..=n).flat_map(|j| (0..=n).map(move |i| [i, j]));
        let points = nodes.map(|[i, j]| {
            let [x, y] = [i, j].map(|k| k as f64 / n as f64);
            Vec3::new(size[0] * x, size[1] * y, 0.0)
        });
        let quads = (0..n).flat_map(|j| (0..n).map(move |i| [i, j]));
        let faces = quads.flat_map(|[i, j]| {
            let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            [[a, b, c], [a, c, d]]
        });
        (points.collect(), faces.collect())
    }

    #[test]
    fn every_filled_cell_is_printed_once() {
        let filled: u32 = ROWS.iter().map(|r| r.count_ones()).sum();
        assert_eq!(filled, 926);
        assert!(
            ROWS.iter()
                .all(|r| (0..COLUMNS).all(|c| r >> c & 1 == r >> (COLUMNS - 1 - c) & 1))
        );
        let size = [1.0, 1.5];
        let (points, faces) = cloth(size, 13);
        let emblem = Emblem::new(&points, &faces, 0.75);
        let (points, _) = loop_subdivide(&points, &faces);
        let mut area = 0.0;
        for piece in &emblem.pieces {
            let [a, b, c] = piece.weights.map(|w| {
                assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-9 && w.iter().all(|w| *w > -1e-9));
                piece
                    .on
                    .iter()
                    .zip(w)
                    .map(|(&i, w)| points[i] * w)
                    .sum::<Vec3>()
            });
            area += 0.5 * (b - a).cross(c - a).length();
        }
        let cell = 0.75 * size[0] / COLUMNS as f64;
        assert!(
            (area / (f64::from(filled) * cell * cell) - 1.0).abs() < 1e-9,
            "{area}"
        );
    }
}
