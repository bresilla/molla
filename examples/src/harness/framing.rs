//! How much of the picture the subject of a scene fills.

use super::look::Canvas;
use crate::render::draw::Camera;
use crate::render::studio::TILES;
use crate::render::video_capture::{HEIGHT, WIDTH};
use eframe::egui::{Rect, pos2, vec2};

/// Cells of the coverage raster across and down the picture.
const CELLS: [usize; 2] = [96, 54];
/// Largest median share of the subject that may lie behind the text boxes.
const HIDDEN: f64 = 0.05;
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
    /// Share of the geometry crossing the edge of the picture.
    pub cut: f64,
    /// Share of the covered picture area that lies behind text boxes.
    pub hidden: f64,
}

/// Everything one frame draws above the ground, on a coarse raster of the picture.
pub struct Subject {
    view: Rect,
    cells: Vec<bool>,
    /// Triangles drawn, outside the picture and crossing its edge.
    seen: usize,
    outside: usize,
    cut: usize,
}

impl Subject {
    /// Subject of `canvas` seen from `camera`.
    pub fn of(camera: &Camera, canvas: &Canvas) -> Self {
        let [columns, rows] = CELLS;
        let share = if canvas.panels.is_empty() { 1.0 } else { 0.5 };
        let view = Rect::from_min_max(pos2(0.0, 0.0), pos2(WIDTH as f32 * share, HEIGHT as f32));
        let mut cells = vec![false; columns * rows];
        let (mut seen, mut outside, mut cut) = (0_usize, 0_usize, 0_usize);
        for t in &canvas.triangles {
            if t.material == TILES || t.p.iter().all(|p| p.y.abs() <= GROUND) {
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
            let off = |p: &[f64; 2]| {
                p[0] < 0.0 || p[1] < 0.0 || p[0] > columns as f64 || p[1] > rows as f64
            };
            cut += usize::from(at.iter().any(off));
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
        Self {
            view,
            cells,
            seen,
            outside,
            cut,
        }
    }

    /// Framing of the subject with text `boxes` drawn over the picture.
    pub fn framing(&self, boxes: &[Rect]) -> Framing {
        let [columns, rows] = CELLS;
        let cells = &self.cells;
        let covered = cells.iter().filter(|c| **c).count();
        let size = self.view.size() / vec2(columns as f32, rows as f32);
        let hidden = (0..cells.len()).filter(|&i| {
            let cell = vec2((i % columns) as f32 + 0.5, (i / columns) as f32 + 0.5);
            cells[i]
                && boxes
                    .iter()
                    .any(|b| b.contains(self.view.min + cell * size))
        });
        let filled = |n: usize, test: &dyn Fn(usize) -> bool| {
            let hits: Vec<usize> = (0..n).filter(|&i| test(i)).collect();
            match (hits.first(), hits.last()) {
                (Some(first), Some(last)) => (last - first + 1) as f64 / n as f64,
                _ => 0.0,
            }
        };
        Framing {
            width: filled(columns, &|c| (0..rows).any(|r| cells[r * columns + c])),
            height: filled(rows, &|r| (0..columns).any(|c| cells[r * columns + c])),
            covered: covered as f64 / cells.len() as f64,
            outside: self.outside as f64 / self.seen.max(1) as f64,
            cut: self.cut as f64 / self.seen.max(1) as f64,
            hidden: hidden.count() as f64 / covered.max(1) as f64,
        }
    }
}

impl Framing {
    pub fn line(&self) -> String {
        format!(
            "subject fills {:.0}% of the height, {:.0}% of the width, covers {:.0}% of the picture; {:.0}% of it is out of view, {:.0}% crosses the edge, {:.0}% lies behind text",
            100.0 * self.height,
            100.0 * self.width,
            100.0 * self.covered,
            100.0 * self.outside,
            100.0 * self.cut,
            100.0 * self.hidden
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

/// Framing over a recording, with the time of each frame.
#[derive(Default)]
pub struct Tally(Vec<(f64, Framing)>);

impl Tally {
    pub fn add(&mut self, time: f64, framing: Framing) {
        self.0.push((time, framing));
    }

    /// Median framing, the frames in which the subject crosses the edge or leaves the
    /// picture, and, for a small or cropped subject, what to change.
    pub fn report(&self) -> String {
        let median = |of: fn(&Framing) -> f64| {
            let mut values: Vec<f64> = self.0.iter().map(|(_, f)| of(f)).collect();
            values.sort_by(f64::total_cmp);
            values.get(values.len() / 2).copied().unwrap_or(0.0)
        };
        let middle = Framing {
            width: median(|f| f.width),
            height: median(|f| f.height),
            covered: median(|f| f.covered),
            outside: median(|f| f.outside),
            cut: median(|f| f.cut),
            hidden: median(|f| f.hidden),
        };
        let mut text = format!("framing (median): {}", middle.line());
        let cropped: Vec<f64> = self
            .0
            .iter()
            .filter(|(_, f)| f.cut > 0.0 || f.outside > 0.0)
            .map(|(t, _)| *t)
            .collect();
        let starts_inside = self
            .0
            .first()
            .is_some_and(|(_, f)| f.cut == 0.0 && f.outside == 0.0);
        if let (Some(first), Some(last)) = (cropped.first(), cropped.last()) {
            let worst = self
                .0
                .iter()
                .map(|(_, f)| f.cut + f.outside)
                .fold(0.0, f64::max);
            text += &format!(
                "\n    edge: the subject crosses the edge or leaves the picture in {} of {} frames, from {first:.2} s to {last:.2} s, at worst {:.0}% of it",
                cropped.len(),
                self.0.len(),
                100.0 * worst
            );
            if starts_inside {
                text += "\n    CROPPED SUBJECT: it leaves the picture during the take; widen or aim the view";
            }
        }
        if middle.height < TALL && middle.width < 0.8 {
            let closer = (0.75 / middle.height.max(0.05)).min(0.85 / middle.width.max(0.05));
            text += &format!(
                "\n    SMALL SUBJECT: move the camera to about {:.2} of its distance",
                1.0 / closer
            );
        }
        if let Some((time, worst)) = self
            .0
            .iter()
            .map(|(t, f)| (*t, f.hidden))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|(_, worst)| *worst > 0.0)
        {
            text += &format!(
                "\n    text: the title box and the value panel cover {:.0}% of the subject (median), at worst {:.0}% at {time:.2} s",
                100.0 * middle.hidden,
                100.0 * worst
            );
        }
        if middle.hidden > HIDDEN {
            text += "\n    HIDDEN SUBJECT: move the camera so that the subject clears the text";
        }
        if middle.outside > 0.25 {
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
        Subject::of(&camera([0.0, 5.0, 0.0], distance, 0.0, 0.0), &canvas).framing(&[])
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

    /// A box over the left half of the picture hides the left half of a centred cube.
    #[test]
    fn text_over_the_subject_is_reported() {
        let mut canvas = Canvas::default();
        canvas.cuboid(
            Transform::from_translation(Vec3::Y * 5.0),
            Vec3::splat(0.5),
            palette::TEAL,
        );
        let subject = Subject::of(&camera([0.0, 5.0, 0.0], 2.5, 0.0, 0.0), &canvas);
        let [width, height] = [WIDTH as f32, HEIGHT as f32];
        let left = Rect::from_min_max(pos2(0.0, 0.0), pos2(0.5 * width, height));
        let corner = Rect::from_min_max(pos2(0.0, 0.0), pos2(0.1 * width, 0.1 * height));
        let half = subject.framing(&[left]);
        assert!((half.hidden - 0.5).abs() < 0.03, "{half:?}");
        assert_eq!(subject.framing(&[left, left]), half);
        let clear = subject.framing(&[corner]);
        assert_eq!(clear, subject.framing(&[]));
        let report = |framing| {
            let mut tally = Tally::default();
            tally.add(0.0, framing);
            tally.report()
        };
        assert!(report(half).contains("HIDDEN SUBJECT"));
        assert!(!report(clear).contains("text:"));
    }

    #[test]
    fn small_subjects_are_reported() {
        let mut tally = Tally::default();
        tally.add(0.0, cube(0.5, 10.0));
        assert!(tally.report().contains("SMALL SUBJECT"));
        let mut tally = Tally::default();
        tally.add(0.0, cube(0.5, 2.5));
        assert!(
            !tally.report().contains("SMALL SUBJECT"),
            "{}",
            tally.report()
        );
    }

    #[test]
    fn a_subject_leaving_the_picture_late_is_reported() {
        let at = |x: f64| {
            let mut canvas = Canvas::default();
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, 5.0, 0.0)),
                Vec3::splat(0.5),
                palette::TEAL,
            );
            Subject::of(&camera([0.0, 5.0, 0.0], 5.0, 0.0, 0.0), &canvas).framing(&[])
        };
        assert!(at(3.2).cut > 0.0 && at(3.2).outside == 0.0, "{:?}", at(3.2));
        assert_eq!((at(1.0).cut, cube(0.5, 10.0).cut), (0.0, 0.0));
        let mut late = Tally::default();
        let mut early = Tally::default();
        for (time, x) in [(0.0, 0.0), (5.0, 1.0), (9.0, 3.2)] {
            late.add(time, at(x));
            early.add(time, at(3.2 - x));
        }
        let report = late.report();
        assert!(report.contains("in 1 of 3 frames, from 9.00 s"), "{report}");
        assert!(report.contains("CROPPED SUBJECT"), "{report}");
        let report = early.report();
        assert!(report.contains("in 1 of 3 frames, from 0.00 s"), "{report}");
        assert!(!report.contains("CROPPED SUBJECT"), "{report}");
    }
}
