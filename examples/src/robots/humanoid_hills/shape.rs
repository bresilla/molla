//! Drawing of the terrain and of many humanoids: faceted shells built once and moved every frame.

use super::body::{self, ANKLE, BODIES};
use super::walker::Walker;
use super::world::{CELL, Country};
use crate::harness::look::{Canvas, palette};
use crate::render::draw::Triangle;
use crate::render::studio::TILED;
use eframe::egui::Color32;
use molla_math::{Transform, Vec3};

const TOP: Color32 = Color32::WHITE;
const RISER: Color32 = Color32::from_rgb(92, 97, 112);
/// Width of the bare ground around the country (m).
const AROUND: f64 = 160.0;

fn flat(p: [Vec3; 3], color: Color32) -> Triangle {
    Triangle {
        p,
        color,
        material: 0.0,
        surface: None,
    }
}

/// Copy of a triangle, as the canvas takes its triangles by value.
fn copy(t: &Triangle) -> Triangle {
    Triangle {
        p: t.p,
        color: t.color,
        material: t.material,
        surface: t.surface,
    }
}

/// Tops and sides of the terrain, with level neighbours joined into large rectangles.
pub struct Ground(Vec<Triangle>);

impl Ground {
    pub fn new(country: &Country) -> Self {
        let field = &country.field;
        let [nx, nz] = field.size().map(|n| n as i64);
        let [x0, z0] = field.origin();
        let at = |i: i64, y: f64, j: i64| Vec3::new(x0 + i as f64 * CELL, y, z0 + j as f64 * CELL);
        let mut out = Vec::new();
        let mut level = |a: Vec3, b: Vec3| {
            let (c, d) = (Vec3::new(b.x, a.y, a.z), Vec3::new(a.x, a.y, b.z));
            out.push(flat([a, b, c], TOP));
            out.push(flat([a, d, b], TOP));
        };
        let mut done = vec![false; (nx * nz) as usize];
        for j in 0..nz {
            for i in 0..nx {
                if done[(j * nx + i) as usize] {
                    continue;
                }
                let h = field.top(i, j);
                let free = |done: &[bool], i: i64, j: i64| {
                    i < nx && j < nz && !done[(j * nx + i) as usize] && field.top(i, j) == h
                };
                let mut wide = 1;
                while wide < 80 && free(&done, i + wide, j) {
                    wide += 1;
                }
                let mut deep = 1;
                while deep < 80 && (0..wide).all(|k| free(&done, i + k, j + deep)) {
                    deep += 1;
                }
                for l in 0..deep {
                    let row = ((j + l) * nx + i) as usize;
                    done[row..row + wide as usize].fill(true);
                }
                level(at(i, h, j), at(i + wide, h, j + deep));
            }
        }
        let far = [
            [x0 - AROUND, z0 - AROUND, -x0 + AROUND, z0],
            [x0 - AROUND, -z0, -x0 + AROUND, -z0 + AROUND],
            [x0 - AROUND, z0, x0, -z0],
            [-x0, z0, -x0 + AROUND, -z0],
        ];
        for [a, b, c, d] in far {
            level(Vec3::new(a, 0.0, b), Vec3::new(c, 0.0, d));
        }
        let mut wall = |from: [i64; 2], to: [i64; 2], low: f64, high: f64, up: bool| {
            let (a, b) = (at(from[0], low, from[1]), at(to[0], low, to[1]));
            let (c, d) = (b.with_y(high), a.with_y(high));
            let faces = if up {
                [[a, c, b], [a, d, c]]
            } else {
                [[a, b, c], [a, c, d]]
            };
            out.extend(faces.map(|p| flat(p, RISER)));
        };
        for (across, lines, length) in [(true, nx, nz), (false, nz, nx)] {
            for line in 1..lines {
                let pair = |k: i64| {
                    if across {
                        (field.top(line - 1, k), field.top(line, k))
                    } else {
                        (field.top(k, line - 1), field.top(k, line))
                    }
                };
                let mut k = 0;
                while k < length {
                    let (before, after) = pair(k);
                    let mut end = k + 1;
                    while end < length && pair(end) == (before, after) {
                        end += 1;
                    }
                    if before != after {
                        let (low, high) = (before.min(after), before.max(after));
                        let ends = if across {
                            ([line, k], [line, end])
                        } else {
                            ([k, line], [end, line])
                        };
                        wall(ends.0, ends.1, low, high, (after > before) != across);
                    }
                    k = end;
                }
            }
        }
        for t in &mut out {
            t.material = TILED;
        }
        Self(out)
    }

    pub fn draw(&self, canvas: &mut Canvas) {
        canvas.triangles.extend(self.0.iter().map(copy));
    }

    #[cfg(test)]
    fn triangles(&self) -> &[Triangle] {
        &self.0
    }
}

/// Paint of a shell: the colour of the robot, or one of the fixed ones.
#[derive(Clone, Copy, PartialEq)]
enum Coat {
    Bold,
    Dark,
    Pale,
}

struct Shell {
    body: usize,
    coat: Coat,
    triangles: Vec<[Vec3; 3]>,
}

/// Closed eight-sided shell through rings along Y or X, each given as its place along the
/// axis, the middle of the ring across it, and its half sizes.
fn shell(body: usize, coat: Coat, along_x: bool, rings: &[[f64; 5]]) -> Shell {
    const CUT: f64 = 0.55;
    let corner = |r: &[f64; 5], k: usize| {
        let (a, b) = [
            (1.0, CUT),
            (CUT, 1.0),
            (-CUT, 1.0),
            (-1.0, CUT),
            (-1.0, -CUT),
            (-CUT, -1.0),
            (CUT, -1.0),
            (1.0, -CUT),
        ][k % 8];
        let (u, v) = (r[1] + a * r[3], r[2] + b * r[4]);
        if along_x {
            Vec3::new(r[0], u, v)
        } else {
            Vec3::new(u, r[0], v)
        }
    };
    let mut triangles = Vec::new();
    let mut add = |p: [Vec3; 3], out: Vec3| {
        let turned = (p[1] - p[0]).cross(p[2] - p[0]).dot(out) < 0.0;
        triangles.push(if turned { [p[0], p[2], p[1]] } else { p });
    };
    let middle = |r: &[f64; 5]| {
        if along_x {
            Vec3::new(r[0], r[1], r[2])
        } else {
            Vec3::new(r[1], r[0], r[2])
        }
    };
    for pair in rings.windows(2) {
        let inside = (middle(&pair[0]) + middle(&pair[1])) * 0.5;
        for k in 0..8 {
            let q = [
                corner(&pair[0], k),
                corner(&pair[1], k),
                corner(&pair[1], k + 1),
                corner(&pair[0], k + 1),
            ];
            let out = (q[0] + q[1] + q[2] + q[3]) * 0.25 - inside;
            add([q[0], q[1], q[2]], out);
            add([q[0], q[2], q[3]], out);
        }
    }
    let axis = if along_x { Vec3::X } else { Vec3::Y };
    let (first, last) = (&rings[0], &rings[rings.len() - 1]);
    let sign = (last[0] - first[0]).signum();
    for (ring, out) in [(first, -axis * sign), (last, axis * sign)] {
        for k in 1..7 {
            add([corner(ring, 0), corner(ring, k), corner(ring, k + 1)], out);
        }
    }
    Shell {
        body,
        coat,
        triangles,
    }
}

/// Shells of the humanoid.
pub struct Figure(Vec<Shell>);

impl Figure {
    pub fn new() -> Self {
        use Coat::{Bold, Dark, Pale};
        let mut out = vec![
            shell(
                0,
                Dark,
                false,
                &[
                    [-0.07, 0.0, 0.0, 0.06, 0.09],
                    [0.0, 0.0, 0.0, 0.08, 0.13],
                    [0.08, 0.0, 0.0, 0.07, 0.11],
                ],
            ),
            shell(
                body::TORSO,
                Dark,
                false,
                &[[-0.02, 0.0, 0.0, 0.06, 0.09], [0.08, 0.0, 0.0, 0.065, 0.10]],
            ),
            shell(
                body::TORSO,
                Bold,
                false,
                &[
                    [0.06, 0.0, 0.0, 0.075, 0.115],
                    [0.12, 0.0, 0.0, 0.095, 0.135],
                    [0.30, 0.0, 0.0, 0.110, 0.165],
                    [0.38, 0.0, 0.0, 0.085, 0.140],
                    [0.40, 0.0, 0.0, 0.050, 0.080],
                ],
            ),
            shell(
                body::TORSO,
                Dark,
                false,
                &[
                    [0.39, 0.0, 0.0, 0.035, 0.035],
                    [0.46, 0.01, 0.0, 0.035, 0.035],
                ],
            ),
            shell(
                body::TORSO,
                Pale,
                false,
                &[
                    [0.44, 0.01, 0.0, 0.060, 0.050],
                    [0.48, 0.015, 0.0, 0.092, 0.075],
                    [0.58, 0.015, 0.0, 0.092, 0.078],
                    [0.625, 0.01, 0.0, 0.055, 0.048],
                ],
            ),
            shell(
                body::TORSO,
                Dark,
                true,
                &[
                    [0.085, 0.53, 0.0, 0.028, 0.055],
                    [0.116, 0.53, 0.0, 0.022, 0.045],
                ],
            ),
        ];
        for side in 0..2 {
            let s = if side == 0 { -1.0 } else { 1.0 };
            let (thigh, shin, foot) = (body::THIGHS[side], body::SHINS[side], body::FEET[side]);
            let upper = body::ARMS[side] + 1;
            out.extend([
                shell(
                    thigh - 1,
                    Dark,
                    false,
                    &[
                        [-0.055, 0.0, 0.0, 0.055, 0.05],
                        [0.055, 0.0, 0.0, 0.055, 0.05],
                    ],
                ),
                shell(
                    thigh,
                    Bold,
                    false,
                    &[
                        [-0.02, 0.0, 0.01 * s, 0.050, 0.045],
                        [-0.07, 0.005, 0.01 * s, 0.075, 0.062],
                        [-0.22, 0.0, 0.0, 0.062, 0.055],
                        [-0.30, 0.0, 0.0, 0.045, 0.045],
                    ],
                ),
                shell(
                    shin,
                    Dark,
                    false,
                    &[
                        [0.045, 0.0, 0.0, 0.045, 0.050],
                        [-0.045, 0.0, 0.0, 0.045, 0.050],
                    ],
                ),
                shell(
                    shin,
                    Pale,
                    false,
                    &[
                        [-0.035, 0.0, 0.0, 0.048, 0.042],
                        [-0.10, -0.008, 0.0, 0.058, 0.048],
                        [-0.22, 0.0, 0.0, 0.040, 0.036],
                        [-0.29, 0.0, 0.0, 0.030, 0.030],
                    ],
                ),
                shell(
                    foot,
                    Dark,
                    false,
                    &[
                        [0.03, 0.0, 0.0, 0.032, 0.032],
                        [-0.035, 0.0, 0.0, 0.040, 0.034],
                    ],
                ),
                shell(
                    foot,
                    Bold,
                    true,
                    &[
                        [-0.080, 0.030 - ANKLE, 0.0, 0.026, 0.036],
                        [-0.055, 0.032 - ANKLE, 0.0, 0.032, 0.046],
                        [0.050, 0.032 - ANKLE, 0.0, 0.032, 0.047],
                        [0.125, 0.021 - ANKLE, 0.0, 0.021, 0.044],
                        [0.150, 0.020 - ANKLE, 0.0, 0.014, 0.032],
                    ],
                ),
                shell(
                    upper,
                    Dark,
                    false,
                    &[
                        [0.05, 0.0, -0.01 * s, 0.045, 0.040],
                        [-0.04, 0.0, 0.0, 0.045, 0.045],
                    ],
                ),
                shell(
                    upper,
                    Bold,
                    false,
                    &[
                        [-0.03, 0.0, 0.0, 0.042, 0.042],
                        [-0.09, 0.0, 0.005 * s, 0.046, 0.042],
                        [-0.20, 0.0, 0.015 * s, 0.034, 0.032],
                    ],
                ),
                shell(
                    upper + 1,
                    Dark,
                    false,
                    &[
                        [0.035, 0.0, 0.0, 0.034, 0.034],
                        [-0.035, 0.0, 0.0, 0.034, 0.034],
                    ],
                ),
                shell(
                    upper + 1,
                    Pale,
                    false,
                    &[
                        [-0.03, 0.0, 0.0, 0.034, 0.032],
                        [-0.09, 0.0, 0.0, 0.040, 0.034],
                        [-0.17, 0.0, 0.0, 0.028, 0.026],
                    ],
                ),
                shell(
                    upper + 1,
                    Dark,
                    false,
                    &[
                        [-0.17, 0.0, 0.0, 0.026, 0.022],
                        [-0.21, 0.005, 0.0, 0.036, 0.024],
                        [-0.255, 0.01, 0.0, 0.028, 0.020],
                    ],
                ),
            ]);
        }
        Self(out)
    }

    pub fn draw(&self, canvas: &mut Canvas, walker: &Walker, bold: Color32) {
        let poses: [Transform; BODIES] = std::array::from_fn(|b| walker.pose(b));
        for shell in &self.0 {
            let color = match shell.coat {
                Coat::Bold => bold,
                Coat::Dark => palette::GRAPHITE,
                Coat::Pale => palette::IVORY,
            };
            let pose = poses[shell.body];
            let place = |p: &[Vec3; 3]| flat(p.map(|v| pose.transform_point(v)), color);
            canvas.triangles.extend(shell.triangles.iter().map(place));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::world::country;
    use super::*;

    /// Tops cover the terrain once and face up; sides face the lower ground.
    #[test]
    fn drawn_terrain_has_the_area_and_the_sides_of_the_columns() {
        let country = country(2).unwrap();
        let ground = Ground::new(&country);
        let (mut top, mut inside) = (0.0, true);
        for t in ground.triangles() {
            let n = (t.p[1] - t.p[0]).cross(t.p[2] - t.p[0]);
            if t.color == TOP {
                assert!(n.y > 0.0);
                top += 0.5 * n.y;
            } else {
                let middle = (t.p[0] + t.p[1] + t.p[2]) / 3.0;
                let out = middle + n.normalize() * 0.04;
                let back = middle - n.normalize() * 0.04;
                inside &= country.field.height(out.x, out.z) < middle.y;
                inside &= country.field.height(back.x, back.z) > middle.y;
            }
        }
        let side = 900.0 * CELL + 2.0 * AROUND;
        assert!((top / (side * side) - 1.0).abs() < 1e-9, "{top}");
        assert!(inside);
    }
}
