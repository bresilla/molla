//! Drawn surface of a field of soil columns.
//!
//! The columns give height, loose soil and depth. What is drawn on top of that is roughness:
//! loose soil gets crumbs and an uneven edge from noise that belongs to its place. It is only
//! drawn; no column and no value on screen contains it.

use super::look::{Canvas, palette};
use eframe::egui::Color32;
use molla_math::Vec3;
use molla_terrain::{Field, TILE};
use std::cell::RefCell;

/// Colours of soil as given, loose soil and the bottom of a deep rut.
#[derive(Clone, Copy)]
pub struct Soil {
    pub given: Color32,
    pub loose: Color32,
    pub pressed: Color32,
}

type Facet = ([Vec3; 3], [Vec3; 3], Color32);

/// Triangles of a tile, and the number of parts a column was drawn in; 0 before the first time.
#[derive(Clone, Default)]
struct Skin {
    parts: usize,
    facets: Vec<Facet>,
}

/// Drawn field that makes only those tiles anew that have changed.
#[derive(Default)]
pub struct FieldSkin(RefCell<(u64, Vec<Skin>)>);

/// Columns read around a tile.
const MARGIN: usize = 6;
const WIDE: usize = TILE + 1 + 2 * MARGIN;
/// Way from the viewed point within which tiles are drawn finer than their columns (m).
const CLOSE: f64 = 6.5;
/// The same for tiles drawn in quarters of a column (m).
const CLOSEST: f64 = 3.2;

/// Number from 0 to 1 that belongs to a place.
pub fn chance(i: i64, k: i64) -> f64 {
    let h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (k as u64)
            .wrapping_add(7)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let h = (h ^ (h >> 29)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((h ^ (h >> 32)) & 0xffff) as f64 / 65535.0
}

/// Smooth noise from -1 to 1 with lumps of `size` metres.
fn lumps(x: f64, z: f64, size: f64, seed: i64) -> f64 {
    let (x, z) = (x / size, z / size);
    let (i, k) = (x.floor(), z.floor());
    let ease = |u: f64| u * u * (3.0 - 2.0 * u);
    let (u, v) = (ease(x - i), ease(z - k));
    let at = |di: i64, dk: i64| chance(i as i64 + di + 977 * seed, k as i64 + dk - 613 * seed);
    let low = at(0, 0) * (1.0 - u) + at(1, 0) * u;
    let high = at(0, 1) * (1.0 - u) + at(1, 1) * u;
    2.0 * (low * (1.0 - v) + high * v) - 1.0
}

/// Values of the columns around a tile, evened out over their neighbours.
struct Patch {
    /// Column of the first entry.
    first: [i64; 2],
    values: Vec<[f64; 3]>,
}

impl Patch {
    fn new(field: &Field, tile: [usize; 2]) -> Self {
        let first = tile.map(|t| (t * TILE) as i64 - MARGIN as i64);
        let [nx, nz] = field.size().map(|n| n as i64);
        let mut values: Vec<[f64; 3]> = (0..WIDE * WIDE)
            .map(|n| {
                let i = (first[0] + (n % WIDE) as i64).clamp(0, nx - 1) as usize;
                let k = (first[1] + (n / WIDE) as i64).clamp(0, nz - 1) as usize;
                field.column(i, k).map_or([0.0; 3], |c| {
                    [field.surface(c), field.cover(c), field.footing(c).plastic]
                })
            })
            .collect();
        let even = |from: &[[f64; 3]]| -> Vec<[f64; 3]> {
            let mut out = from.to_vec();
            for k in 1..WIDE - 1 {
                for i in 1..WIDE - 1 {
                    let mut sum = [0.0; 3];
                    for (dk, a) in [(0, 1.0), (1, 2.0), (2, 1.0)] {
                        for (di, b) in [(0, 1.0), (1, 2.0), (2, 1.0)] {
                            let v = from[(k + dk - 1) * WIDE + i + di - 1];
                            for (s, v) in sum.iter_mut().zip(v) {
                                *s += a * b * v / 16.0;
                            }
                        }
                    }
                    out[k * WIDE + i] = sum;
                }
            }
            out
        };
        values = even(&values);
        let wide = even(&values);
        for (v, w) in values.iter_mut().zip(wide) {
            // Loose soil slips column by column; its flanks are drawn without those steps.
            let loose = ease(w[1] / 0.02);
            *v = [v[0] + (w[0] - v[0]) * loose, w[1], w[2]];
        }
        Self { first, values }
    }

    /// Values at a place counted in columns, by quadratic splines without a kink.
    fn at(&self, i: f64, k: f64) -> [f64; 3] {
        let last = (WIDE - 2) as f64;
        let along = |v: f64, first: i64| {
            let v = v - first as f64;
            let n = v.round().clamp(1.0, last);
            let u = (v - n).clamp(-0.5, 0.5);
            let (a, b) = (0.5 - u, 0.5 + u);
            (n as usize - 1, [0.5 * a * a, 0.75 - u * u, 0.5 * b * b])
        };
        let (i, across) = along(i, self.first[0]);
        let (k, down) = along(k, self.first[1]);
        let mut sum = [0.0; 3];
        for (dk, a) in down.into_iter().enumerate() {
            for (di, b) in across.into_iter().enumerate() {
                let v = self.values[(k + dk) * WIDE + i + di];
                for (s, v) in sum.iter_mut().zip(v) {
                    *s += a * b * v;
                }
            }
        }
        sum
    }
}

/// Steepest slope of loose soil farther than 3 m from `at`, degrees. An edge of firm soil
/// below it does not count.
pub fn steepest(field: &Field, at: Vec3) -> f64 {
    let around = (-1..=1).flat_map(|di| (-1..=1).map(move |dk| (di, dk)));
    let mut worst = 0.0_f64;
    for tile in field.changed(0).1 {
        let [is, ks] = field.tile_columns(tile);
        for (i, k) in ks.flat_map(|k| is.clone().map(move |i| (i, k))) {
            let Some(c) = field.column(i, k).filter(|&c| field.cover(c) > 0.0) else {
                continue;
            };
            let [x, z] = field.position(c);
            if (x - at.x).hypot(z - at.z) < 3.0 {
                continue;
            }
            let firm = field.surface(c) - field.cover(c);
            for (di, dk) in around.clone().filter(|&d| d != (0, 0)) {
                let (i, k) = (i.checked_add_signed(di), k.checked_add_signed(dk));
                let Some(low) = i.zip(k).and_then(|(i, k)| field.column(i, k)) else {
                    continue;
                };
                let drop = field.surface(c) - field.surface(low).max(firm);
                let away = field.spacing() * (di as f64).hypot(dk as f64);
                worst = worst.max((drop / away).atan().to_degrees());
            }
        }
    }
    worst
}

fn ease(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

impl FieldSkin {
    /// Draws the field, finely around `near`.
    pub fn draw(&self, field: &Field, canvas: &mut Canvas, near: Vec3, soil: Soil) {
        let mut state = self.0.borrow_mut();
        let (seen, skins) = &mut *state;
        let [across, down] = field.size().map(|n| n.div_ceil(TILE));
        skins.resize(across * down, Skin::default());
        let (now, changed) = field.changed(*seen);
        let mut old = vec![false; skins.len()];
        for [i, k] in changed {
            for k in k.saturating_sub(1)..=(k + 1).min(down - 1) {
                for i in i.saturating_sub(1)..=(i + 1).min(across - 1) {
                    old[k * across + i] = true;
                }
            }
        }
        *seen = now;
        let mut touched = vec![false; skins.len()];
        for [i, k] in field.changed(0).1 {
            touched[k * across + i] = true;
        }
        let side = TILE as f64 * field.spacing();
        let origin = field.origin();
        for (n, skin) in skins.iter_mut().enumerate() {
            let tile = [n % across, n / across];
            let middle = [0, 1].map(|a| origin[a] + (tile[a] as f64 + 0.5) * side);
            let far = (middle[0] - near.x).hypot(middle[1] - near.z);
            let close = far < CLOSE;
            // From a quarter of a column to two columns wide.
            let parts = match (touched[n], close) {
                (true, _) if far < CLOSEST => 8,
                (true, _) => 4,
                (false, true) => 2,
                _ => 1,
            };
            if old[n] || skin.parts != parts {
                *skin = Skin {
                    parts,
                    facets: facets(field, tile, 2.0 / parts as f64, soil),
                };
            }
            for &(p, normals, colour) in &skin.facets {
                canvas.smooth(p, normals, colour);
            }
        }
    }
}

/// Triangles of a tile with an edge of `step` columns, and a rim that reaches a little into the
/// ground, so that tiles drawn at different fineness leave no gap.
fn facets(field: &Field, tile: [usize; 2], step: f64, soil: Soil) -> Vec<Facet> {
    let patch = Patch::new(field, tile);
    let (spacing, origin) = (field.spacing(), field.origin());
    let ends = [0, 1].map(|a| {
        let from = (tile[a] * TILE) as f64;
        (from, (from + TILE as f64).min((field.size()[a] - 1) as f64))
    });
    let counts = ends.map(|(from, to)| ((to - from) / step).ceil() as usize);
    if counts.contains(&0) {
        return Vec::new();
    }
    let place = |n: usize, a: usize| (ends[a].0 + n as f64 * step).min(ends[a].1);
    let height = |i: f64, k: f64| {
        let (x, z) = (origin[0] + i * spacing, origin[1] + k * spacing);
        let cover = patch.at(i, k)[1];
        let ragged = 1.1 * ease(cover / 0.012);
        let (di, dk) = if ragged > 0.0 {
            (
                ragged * lumps(x, z, 0.45, 1) + 0.4 * ragged * lumps(x, z, 0.13, 2),
                ragged * lumps(x, z, 0.4, 3) + 0.4 * ragged * lumps(x, z, 0.12, 4),
            )
        } else {
            (0.0, 0.0)
        };
        let [y, loose, plastic] = patch.at(i + di, k + dk);
        let crumbs =
            0.45 * lumps(x, z, 0.6, 5) + 0.35 * lumps(x, z, 0.17, 6) + 0.3 * lumps(x, z, 0.06, 7);
        (y + loose * crumbs, loose, plastic)
    };
    let row = counts[0] + 1;
    let mut points = Vec::with_capacity(row * (counts[1] + 1));
    for k in 0..=counts[1] {
        for i in 0..row {
            let (i, k) = (place(i, 0), place(k, 1));
            let (x, z) = (origin[0] + i * spacing, origin[1] + k * spacing);
            let (y, loose, plastic) = height(i, k);
            let d = 0.5 * step.min(1.0);
            let slope = |a: f64, b: f64| (a - b) / (2.0 * d * spacing);
            let up = Vec3::new(
                -slope(height(i + d, k).0, height(i - d, k).0),
                1.0,
                -slope(height(i, k + d).0, height(i, k - d).0),
            );
            let patchy = 0.12 + 0.08 * lumps(x, z, 1.7, 8) + 0.1 * lumps(x, z, 0.12, 9);
            let base = palette::mix(soil.given, soil.loose, patchy);
            let base = palette::mix(base, soil.pressed, ease(plastic / 0.11));
            let crumb = 0.3 * (0.5 + 0.5 * lumps(x, z, 0.07, 10));
            let loosened = palette::mix(soil.loose, soil.given, crumb);
            let colour = palette::mix(base, loosened, ease(loose / 0.05));
            points.push((Vec3::new(x, y, z), up.normalize(), colour));
        }
    }
    let mut out = Vec::with_capacity(2 * counts[0] * counts[1] + 4 * (counts[0] + counts[1]));
    let mean = |c: [Color32; 4]| {
        palette::mix(
            palette::mix(c[0], c[1], 0.5),
            palette::mix(c[2], c[3], 0.5),
            0.5,
        )
    };
    for k in 0..counts[1] {
        for i in 0..counts[0] {
            let q = [
                k * row + i,
                k * row + i + 1,
                (k + 1) * row + i + 1,
                (k + 1) * row + i,
            ];
            let colour = mean(q.map(|p| points[p].2));
            // Split along the flatter diagonal: a rut that runs across the grid gets no teeth.
            let drop = |a: usize, b: usize| (points[q[a]].0.y - points[q[b]].0.y).abs();
            let halves = if drop(0, 2) <= drop(1, 3) {
                [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
            } else {
                [[q[0], q[1], q[3]], [q[1], q[2], q[3]]]
            };
            for [a, b, c] in halves {
                let corners = [a, b, c].map(|p| points[p]);
                out.push((corners.map(|p| p.0), corners.map(|p| p.1), colour));
            }
        }
    }
    let mut rim = |a: usize, b: usize, outward: Vec3| {
        let (p, q) = (points[a], points[b]);
        let down = Vec3::Y * 0.03;
        let normals = [p.1, q.1].map(|n| (n + 0.02 * outward).normalize());
        out.push((
            [p.0, q.0, q.0 - down],
            [normals[0], normals[1], normals[1]],
            p.2,
        ));
        out.push((
            [p.0, q.0 - down, p.0 - down],
            [normals[0], normals[1], normals[0]],
            p.2,
        ));
    };
    for i in 0..counts[0] {
        rim(i, i + 1, -Vec3::Z);
        rim(counts[1] * row + i, counts[1] * row + i + 1, Vec3::Z);
    }
    for k in 0..counts[1] {
        rim(k * row, (k + 1) * row, -Vec3::X);
        rim(k * row + counts[0], (k + 1) * row + counts[0], Vec3::X);
    }
    out
}
