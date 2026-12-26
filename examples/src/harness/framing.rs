//! How much of the picture the subject of a scene fills.

use super::look::Canvas;
use crate::render::draw::Camera;
use crate::render::studio::SOIL;
use crate::render::video_capture::{HEIGHT, WIDTH};
use eframe::egui::{Rect, pos2};

/// Cells of the coverage raster across and down the picture.
const CELLS: [usize; 2] = [96, 54];
/// Least median height a subject should fill (share of the picture).
const TALL: f64 = 0.5;
/// Triangles lying within this height of y = 0 are ground marks, not subject (m).
const GROUND: f64 = 0.01;

/// Shares of the picture taken by everything drawn above the ground.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Framing {
    pub width: f64,
    pub height: f64,
    /// Share of the picture area covered by geometry.
    pub covered: f64,
    /// Share of the geometry lying outside the picture.
    pub outside: f64,
}

impl Framing {
    /// Framing of `canvas` seen from `camera`, on a coarse raster.
    pub fn of(camera: &Camera, canvas: &Canvas) -> Self {
        let [columns, rows] = CELLS;
        let share = if canvas.panels.is_empty() { 1.0 } else { 0.5 };
        let view = Rect::from_min_max(pos2(0.0, 0.0), pos2(WIDTH as f32 * share, HEIGHT as f32));
        let mut cells = vec![false; columns * rows];
        let (mut seen, mut outside) = (0_usize, 0_usize);
        for t in &canvas.triangles {
            if t.material == SOIL || t.p.iter().all(|p| p.y.abs() <= GROUND) {
                continue;
            }
            let projected = t.p.map(|p| camera.project(p, view));
            seen += 1;
            if projected.iter().any(|(_, depth)| *depth < 0.05) {
                outside += 1;
                continue;
            }
            let at = projected.map(|(p, _)| {
                [
                    f64::from(p.x / view.width()) * columns as f64,
                    f64::from(p.y / view.height()) * rows as f64,
                ]
            });
            let span = |axis: usize, count: usize| {
                let values = at.map(|p| p[axis]);
                let low = values.iter().copied().fold(f64::INFINITY, f64::min);
                let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                (low < count as f64 && high >= 0.0)
                    .then(|| (low.max(0.0) as usize)..=(high.min(count as f64 - 1.0) as usize))
            };
            let (Some(across), Some(down)) = (span(0, columns), span(1, rows)) else {
                outside += 1;
                continue;
            };
            for row in down {
                for column in across.clone() {
                    let centre = [column as f64 + 0.5, row as f64 + 0.5];
                    let small = across.clone().count() < 3;
                    if small || inside(at, centre) {
                        cells[row * columns + column] = true;
                    }
                }
            }
        }
        let filled = |n: usize, test: &dyn Fn(usize) -> bool| {
            let hits: Vec<usize> = (0..n).filter(|&i| test(i)).collect();
            match (hits.first(), hits.last()) {
                (Some(first), Some(last)) => (last - first + 1) as f64 / n as f64,
                _ => 0.0,
            }
        };
        Self {
            width: filled(columns, &|c| (0..rows).any(|r| cells[r * columns + c])),
            height: filled(rows, &|r| (0..columns).any(|c| cells[r * columns + c])),
            covered: cells.iter().filter(|c| **c).count() as f64 / cells.len() as f64,
            outside: outside as f64 / seen.max(1) as f64,
        }
    }

    pub fn line(&self) -> String {
        format!(
            "subject fills {:.0}% of the height, {:.0}% of the width, covers {:.0}% of the picture; {:.0}% of it is out of view",
            100.0 * self.height,
            100.0 * self.width,
            100.0 * self.covered,
            100.0 * self.outside
        )
    }
}

/// True when `p` lies in the triangle.
fn inside(t: [[f64; 2]; 3], p: [f64; 2]) -> bool {
    let side =
        |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let s = [side(t[0], t[1]), side(t[1], t[2]), side(t[2], t[0])];
    s.iter().all(|v| *v >= 0.0) || s.iter().all(|v| *v <= 0.0)
}

/// Framing over a recording.
#[derive(Default)]
pub struct Tally(Vec<Framing>);

impl Tally {
    pub fn add(&mut self, framing: Framing) {
        self.0.push(framing);
    }

    /// Median framing and, for a small or cropped subject, what to change.
    pub fn report(&self) -> String {
        let median = |of: fn(&Framing) -> f64| {
            let mut values: Vec<f64> = self.0.iter().map(of).collect();
            values.sort_by(f64::total_cmp);
            values.get(values.len() / 2).copied().unwrap_or(0.0)
        };
        let middle = Framing {
            width: median(|f| f.width),
            height: median(|f| f.height),
            covered: median(|f| f.covered),
            outside: median(|f| f.outside),
        };
        let mut text = format!("framing (median): {}", middle.line());
        if middle.height < TALL && middle.width < 0.8 {
            let closer = (0.75 / middle.height.max(0.05)).min(0.85 / middle.width.max(0.05));
            text += &format!(
                "\n    SMALL SUBJECT: move the camera to about {:.2} of its distance",
                1.0 / closer
            );
        } else if middle.outside > 0.25 {
            text += "\n    CROPPED SUBJECT: move the camera back or aim it at the middle";
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::look::palette;
    use crate::harness::prelude::*;

    fn cube(half: f64, distance: f64) -> Framing {
        let mut canvas = Canvas::default();
        let centre = Vec3::new(0.0, 5.0, 0.0);
        canvas.cuboid(
            Transform::from_translation(centre),
            Vec3::splat(half),
            palette::TEAL,
        );
        Framing::of(&camera([0.0, 5.0, 0.0], distance, 0.0, 0.0), &canvas)
    }

    #[test]
    fn framing_matches_the_projected_size_of_a_cube() {
        // Front face at 9.5 m: 1.25 / 9.5 of the height per metre.
        let f = cube(0.5, 10.0);
        assert!(
            (f.height - 1.25 / 9.5).abs() < 2.0 / CELLS[1] as f64,
            "{f:?}"
        );
        let width = 1.25 / 9.5 * f64::from(HEIGHT) / f64::from(WIDTH);
        assert!((f.width - width).abs() < 2.0 / CELLS[0] as f64, "{f:?}");
        assert_eq!(f.outside, 0.0);
        let near = cube(0.5, 3.0);
        assert!(
            near.height > 3.0 * f.height && near.covered > 9.0 * f.covered,
            "{near:?}"
        );
    }

    #[test]
    fn small_subjects_are_reported() {
        let mut tally = Tally::default();
        tally.add(cube(0.5, 10.0));
        assert!(tally.report().contains("SMALL SUBJECT"));
        let mut tally = Tally::default();
        tally.add(cube(0.5, 2.5));
        assert!(
            !tally.report().contains("SMALL SUBJECT"),
            "{}",
            tally.report()
        );
    }
}
