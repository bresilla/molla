//! How much of the picture the subject of a scene fills.

use super::look::Canvas;
use crate::render::draw::Camera;
use crate::render::studio::{TILED, TILES, emissive};
use crate::render::video_capture::{HEIGHT, WIDTH};
use eframe::egui::{Rect, pos2, vec2};
use molla_math::Vec3;

/// Cells of the coverage raster across and down the picture.
const CELLS: [usize; 2] = [96, 54];
/// The raster spans this many pictures each way, with the picture in the middle.
const SPAN: usize = 3;
/// Largest share of the subject that may lie behind the text boxes.
const HIDDEN: f64 = 0.05;
/// Frames in which more than that may be hidden: half a second.
const GLIMPSE: usize = 15;
/// Subject beyond the edge that crops it, as a share of the picture area.
const LOST: f64 = 0.01;
/// The same for a small subject: a share of the subject, and the least share of the picture.
const LOST_SMALL: [f64; 2] = [0.05, 0.004];
/// Share of the subject beyond the edge that crops it however small it is.
const GONE: f64 = 0.5;
/// Least median height a subject should fill (share of the picture).
const TALL: f64 = 0.5;
/// Triangles lying within this height of y = 0 are ground marks, not subject (m).
const GROUND: f64 = 0.01;

/// Shares of the picture taken by everything drawn above the ground, except lines and glowing marks.
/// Areas count each spot once and by its size, so a thin arrow weighs little however long it is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Framing {
    pub width: f64,
    pub height: f64,
    /// Share of the picture area covered by geometry.
    pub covered: f64,
    /// Share of the geometry beyond the edge of the picture.
    pub outside: f64,
    /// Area of the geometry beyond the edge as a share of the picture area.
    pub beyond: f64,
    /// Share of the covered picture area that lies behind text boxes.
    pub hidden: f64,
}

/// Everything one frame draws above the ground, on a coarse raster of the picture and what
/// lies around it.
pub struct Subject {
    view: Rect,
    /// Covered fraction of each cell.
    cells: Vec<f32>,
    /// Cells the geometry beyond the raster and behind the camera would cover.
    far: f64,
}

impl Subject {
    /// Subject of `canvas` seen from `camera`.
    pub fn of(camera: &Camera, canvas: &Canvas) -> Self {
        let share = if canvas.panels.is_empty() { 1.0 } else { 0.5 };
        let view = Rect::from_min_max(pos2(0.0, 0.0), pos2(WIDTH as f32 * share, HEIGHT as f32));
        let [columns, rows] = CELLS.map(|n| n * SPAN);
        let mut cells = vec![0.0; columns * rows];
        let mut far = 0.0;
        let mut notes = canvas.notes.iter().peekable();
        for (i, t) in canvas.triangles.iter().enumerate() {
            while notes.next_if(|n| n.end <= i).is_some() {}
            if notes.peek().is_some_and(|n| n.contains(&i)) || emissive(t.material) {
                continue;
            }
            let floor = t.material == TILES || t.material == TILED;
            if floor || t.p.iter().all(|p| p.y.abs() <= GROUND) {
                continue;
            }
            let projected = t.p.map(|p| camera.project(p, view));
            let mut stray = || far += far_cells(camera, view, t.p);
            if projected.iter().any(|(_, depth)| *depth < 0.05) {
                stray();
                continue;
            }
            let margin = CELLS.map(|n| (n * (SPAN / 2)) as f64);
            let at = projected.map(|(p, _)| {
                [
                    f64::from(p.x / view.width()) * CELLS[0] as f64 + margin[0],
                    f64::from(p.y / view.height()) * CELLS[1] as f64 + margin[1],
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
                stray();
                continue;
            };
            let middles = || {
                let across = across.clone();
                down.clone()
                    .flat_map(move |row| across.clone().map(move |column| (column, row)))
                    .filter(|&(c, r)| inside(at, [c as f64 + 0.5, r as f64 + 0.5]))
            };
            let count = middles().count();
            if count > 0 && thickness(at) >= 1.0 {
                for (column, row) in middles() {
                    cells[row * columns + column] = 1.0;
                }
                continue;
            }
            // Thin or small: spread the area, half of it for each side of the body
            let mut add = |cell: usize, count: usize| {
                cells[cell] = (cells[cell] + (0.5 * area(at) / count as f64) as f32).min(1.0);
            };
            if count > 0 {
                middles().for_each(|(column, row)| add(row * columns + column, count));
            } else {
                let count = across.clone().count() * down.clone().count();
                for row in down.clone() {
                    across
                        .clone()
                        .for_each(|column| add(row * columns + column, count));
                }
            }
        }
        Self { view, cells, far }
    }

    /// Framing of the subject with text `boxes` drawn over the picture.
    pub fn framing(&self, boxes: &[Rect]) -> Framing {
        let [columns, rows] = CELLS;
        let first = CELLS.map(|n| n * (SPAN / 2));
        let cell = |column: usize, row: usize| {
            f64::from(self.cells[(row + first[1]) * columns * SPAN + column + first[0]])
        };
        let size = self.view.size() / vec2(columns as f32, rows as f32);
        let (mut within, mut hidden) = (0.0, 0.0);
        for row in 0..rows {
            for column in 0..columns {
                let middle = vec2(column as f32 + 0.5, row as f32 + 0.5) * size;
                let covered = cell(column, row);
                within += covered;
                if boxes.iter().any(|b| b.contains(self.view.min + middle)) {
                    hidden += covered;
                }
            }
        }
        let all = self.far + self.cells.iter().map(|c| f64::from(*c)).sum::<f64>();
        let filled = |n: usize, test: &dyn Fn(usize) -> bool| {
            let hits: Vec<usize> = (0..n).filter(|&i| test(i)).collect();
            match (hits.first(), hits.last()) {
                (Some(first), Some(last)) => (last - first + 1) as f64 / n as f64,
                _ => 0.0,
            }
        };
        let picture = (columns * rows) as f64;
        let share = |part: f64, whole: f64| if whole > 0.0 { part / whole } else { 0.0 };
        Framing {
            width: filled(columns, &|c| (0..rows).any(|r| cell(c, r) > 0.0)),
            height: filled(rows, &|r| (0..columns).any(|c| cell(c, r) > 0.0)),
            covered: within / picture,
            outside: share(all - within, all),
            beyond: (all - within) / picture,
            hidden: share(hidden, within),
        }
    }
}

impl Framing {
    /// True when a visible part of the subject, or at least half of it, lies beyond the edge of the
    /// picture.
    pub fn cropped(&self) -> bool {
        let [share, least] = LOST_SMALL;
        self.beyond >= LOST
            || self.outside >= GONE
            || (self.outside >= share && self.beyond >= least)
    }

    pub fn line(&self) -> String {
        format!(
            "subject fills {:.0}% of the height, {:.0}% of the width, covers {:.0}% of the picture; {:.1}% of it is out of view, {:.1}% lies behind text",
            100.0 * self.height,
            100.0 * self.width,
            100.0 * self.covered,
            100.0 * self.outside,
            100.0 * self.hidden
        )
    }
}

/// Cells that a triangle out of sight would cover at its distance, a quarter of its area seen.
fn far_cells(camera: &Camera, view: Rect, [a, b, c]: [Vec3; 3]) -> f64 {
    let (eye, _) = camera.ray(view.center(), view);
    let distance = ((a + b + c) * (1.0 / 3.0) - eye).length().max(0.2);
    let scale = f64::from(view.height()) * 1.25 / distance;
    let pixels = 0.125 * (b - a).cross(c - a).length() * scale * scale;
    let cells = (CELLS[0] * CELLS[1]) as f64;
    (pixels / f64::from(view.area())).min(1.0) * cells
}

/// Area of a triangle.
fn area(t: [[f64; 2]; 3]) -> f64 {
    let [a, b, c] = t;
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
}

/// Height of a triangle over its longest side.
fn thickness(t: [[f64; 2]; 3]) -> f64 {
    let side = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]).hypot(b[1] - a[1]);
    let longest = side(t[0], t[1]).max(side(t[1], t[2])).max(side(t[2], t[0]));
    2.0 * area(t) / longest.max(1e-12)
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
            beyond: median(|f| f.beyond),
            hidden: median(|f| f.hidden),
        };
        let mut text = format!("framing (median): {}", middle.line());
        let cropped: Vec<f64> = self
            .0
            .iter()
            .filter(|(_, f)| f.cropped())
            .map(|(t, _)| *t)
            .collect();
        let starts_inside = self.0.first().is_some_and(|(_, f)| !f.cropped());
        if let (Some(first), Some(last)) = (cropped.first(), cropped.last()) {
            let worst = self.0.iter().map(|(_, f)| f.outside).fold(0.0, f64::max);
            text += &format!(
                "\n    edge: the subject crosses the edge or leaves the picture in {} of {} frames, from {first:.2} s to {last:.2} s, at worst {:.0}% of it",
                cropped.len(),
                self.0.len(),
                100.0 * worst
            );
            if starts_inside {
                text += "\n    CROPPED SUBJECT: it leaves the picture during the take; widen or aim the view";
            } else if 2 * cropped.len() > self.0.len() {
                text += "\n    CROPPED SUBJECT: move the camera back or aim it at the middle";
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
        let behind = self.0.iter().filter(|(_, f)| f.hidden > HIDDEN).count();
        if middle.hidden > HIDDEN || behind >= GLIMPSE {
            text += &format!(
                "\n    HIDDEN SUBJECT: more than {:.0}% lies behind the text in {behind} frames; move the camera so that the subject clears it",
                100.0 * HIDDEN
            );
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
        assert!(at(3.2).cropped() && at(3.2).outside < 0.7, "{:?}", at(3.2));
        let gone = at(60.0);
        assert!(
            gone.cropped() && gone.outside > 0.99 && gone.beyond < LOST_SMALL[1],
            "{gone:?}"
        );
        assert!(!at(1.0).cropped() && !cube(0.5, 10.0).cropped());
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

    /// A bed of small grains under `more`, seen from the side.
    fn bed(more: impl Fn(&mut Canvas)) -> (Framing, usize) {
        let mut canvas = Canvas::default();
        for i in 0..80 {
            for j in 0..12 {
                for k in 0..4 {
                    let at = Vec3::new(f64::from(i), f64::from(j), f64::from(k)) * 0.025;
                    canvas.cuboid(
                        Transform::from_translation(at + Vec3::new(-1.0, 4.4, 0.0)),
                        Vec3::splat(0.0125),
                        palette::SAND,
                    );
                }
            }
        }
        let grains = canvas.triangles.len();
        more(&mut canvas);
        let drawn = canvas.triangles.len() - grains;
        let subject = Subject::of(&camera([0.0, 5.0, 0.0], 2.0, 0.0, 0.0), &canvas);
        (subject.framing(&[]), drawn)
    }

    /// The picture is 1.6 m high there: a wheel of 0.8 m loses a fifth of itself at its top edge.
    #[test]
    fn a_drawn_wheel_cut_by_the_edge_counts_against_many_grains() {
        let wheel = |canvas: &mut Canvas| {
            let hub = Vec3::new(0.0, 5.56, 0.0);
            canvas.rod(hub, hub + Vec3::Z * 0.1, 0.4, 48, palette::SKY);
        };
        let (cut, triangles) = bed(wheel);
        assert!(triangles < 500, "{triangles}");
        assert!(cut.cropped() && cut.outside > 0.02, "{cut:?}");
        let mut tally = Tally::default();
        tally.add(0.0, cut);
        assert!(
            tally.report().contains("CROPPED SUBJECT"),
            "{}",
            tally.report()
        );
        assert!(!bed(|_| {}).0.cropped());
    }

    #[test]
    fn long_arrows_and_theory_lines_do_not_crop() {
        let thin = |canvas: &mut Canvas| {
            let hub = Vec3::new(0.0, 5.0, 0.0);
            canvas.cylinder(hub, hub + Vec3::new(0.9, 1.6, 0.0), 0.006, palette::LIME);
            canvas.ball(hub + Vec3::new(0.9, 1.6, 0.0), 0.012, palette::LIME);
            let curve: Vec<Vec3> = (-30..=30)
                .map(|i| Vec3::new(0.1 * f64::from(i), 5.0 + (0.1 * f64::from(i)).sin(), 0.1))
                .collect();
            canvas.polyline(&curve, 0.004, palette::ROSE);
        };
        let (framing, _) = bed(thin);
        assert!(framing.beyond > 0.0 && !framing.cropped(), "{framing:?}");
    }

    /// A bed that runs out of the picture, lines on it and a rim, all drawn as ground.
    #[test]
    fn marked_ground_is_not_part_of_the_subject() {
        let seen = |ground: bool| {
            let mut canvas = Canvas::default();
            if ground {
                canvas.ground(|canvas| {
                    let bed = Transform::from_translation(Vec3::Y * 4.0);
                    canvas.cuboid(bed, Vec3::new(20.0, 0.1, 20.0), palette::SAND);
                    canvas.polyline(
                        &[Vec3::Y * 4.2, Vec3::new(9.0, 4.2, 0.0)],
                        0.1,
                        palette::ROSE,
                    );
                    canvas.cuboid(bed, Vec3::new(20.0, 0.3, 0.2), palette::STEEL);
                });
            }
            canvas.ball(Vec3::Y * 5.0, 0.5, palette::TEAL);
            Subject::of(&camera([0.0, 5.0, 0.0], 5.0, 0.0, 0.2), &canvas).framing(&[])
        };
        assert_eq!(seen(true), seen(false));
        assert!(seen(true).covered > 0.0 && !seen(true).cropped());
    }

    #[test]
    fn half_a_second_behind_the_text_is_reported() {
        let clear = cube(0.5, 2.5);
        let behind = Framing {
            hidden: 0.09,
            ..clear
        };
        let report = |frames: usize| {
            let mut tally = Tally::default();
            for i in 0..100 {
                tally.add(
                    f64::from(i) / 30.0,
                    if (i as usize) < frames { behind } else { clear },
                );
            }
            tally.report()
        };
        assert!(report(GLIMPSE).contains("HIDDEN SUBJECT"));
        assert!(!report(GLIMPSE - 1).contains("HIDDEN SUBJECT"));
    }
}
