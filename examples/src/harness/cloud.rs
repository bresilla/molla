//! Software point-cloud image: depth-buffered dots and lines with eye-dome lighting.

use super::tone::GROUND;
use crate::render::draw::Camera;
use eframe::egui::Color32;
use molla_math::Vec3;

const NEAR: f64 = 0.1;
/// Pixel offsets of the neighbours the eye-dome shading compares.
const NEIGHBOURS: [(isize, isize); 8] = [
    (2, 0),
    (-2, 0),
    (0, 2),
    (0, -2),
    (2, 2),
    (-2, 2),
    (2, -2),
    (-2, -2),
];

/// Image of a point cloud on the pale ground of charts, seen from `Camera`, row 0 at the top.
pub struct CloudImage {
    pub width: usize,
    pub height: usize,
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    scale: f64,
    depth: Vec<f32>,
    colour: Vec<Color32>,
}

impl CloudImage {
    /// `zoom` 1 spans the same vertical field of view as the 3-D view.
    pub fn new(width: usize, height: usize, camera: &Camera, zoom: f64) -> Self {
        let back = Vec3::new(
            camera.yaw.sin() * camera.pitch.cos(),
            camera.pitch.sin(),
            camera.yaw.cos() * camera.pitch.cos(),
        );
        let right = Vec3::Y.cross(back).normalize();
        Self {
            width,
            height,
            eye: camera.target + back * camera.distance,
            right,
            up: back.cross(right),
            forward: -back,
            scale: height as f64 * 1.25 * zoom,
            depth: vec![f32::INFINITY; width * height],
            colour: vec![GROUND; width * height],
        }
    }

    /// Pixel position and depth of a world point in front of the camera.
    pub fn project(&self, p: Vec3) -> Option<(f64, f64, f64)> {
        let d = p - self.eye;
        let depth = d.dot(self.forward);
        (depth > NEAR).then(|| {
            let s = self.scale / depth;
            (
                0.5 * self.width as f64 + d.dot(self.right) * s,
                0.5 * self.height as f64 - d.dot(self.up) * s,
                depth,
            )
        })
    }

    /// Square dot `size` metres wide, never smaller than `pixels`.
    pub fn dot(&mut self, p: Vec3, size: f64, pixels: usize, colour: Color32) {
        let Some((u, v, depth)) = self.project(p) else {
            return;
        };
        let side = ((size * self.scale / depth).round() as usize).clamp(pixels.max(1), 64) as isize;
        let (x0, y0) = (
            (u - 0.5 * side as f64).round() as isize,
            (v - 0.5 * side as f64).round() as isize,
        );
        let depth = depth as f32;
        for y in y0.max(0)..(y0 + side).min(self.height as isize) {
            for x in x0.max(0)..(x0 + side).min(self.width as isize) {
                let i = y as usize * self.width + x as usize;
                if depth < self.depth[i] {
                    self.depth[i] = depth;
                    self.colour[i] = colour;
                }
            }
        }
    }

    /// Line of `pixels` width between two world points.
    pub fn line(&mut self, a: Vec3, b: Vec3, pixels: usize, colour: Color32) {
        let (Some(p), Some(q)) = (self.project(a), self.project(b)) else {
            return;
        };
        let steps = (p.0 - q.0).hypot(p.1 - q.1).ceil().clamp(1.0, 4096.0) as usize;
        for i in 0..=steps {
            self.dot(a.lerp(b, i as f64 / steps as f64), 0.0, pixels, colour);
        }
    }

    pub fn polyline(&mut self, points: &[Vec3], pixels: usize, colour: Color32) {
        for pair in points.windows(2) {
            self.line(pair[0], pair[1], pixels, colour);
        }
    }

    /// Flat triangle in front of the camera.
    pub fn triangle(&mut self, p: [Vec3; 3], colour: Color32) {
        let [Some(a), Some(b), Some(c)] = p.map(|p| self.project(p)) else {
            return;
        };
        let edge = |p: (f64, f64, f64), q: (f64, f64, f64), x: f64, y: f64| {
            (q.0 - p.0) * (y - p.1) - (q.1 - p.1) * (x - p.0)
        };
        let area = edge(a, b, c.0, c.1);
        if area == 0.0 || !area.is_finite() {
            return;
        }
        let span = |v: [f64; 3], n: usize| {
            let lo = v[0].min(v[1]).min(v[2]).clamp(0.0, n as f64);
            let hi = v[0].max(v[1]).max(v[2]).clamp(0.0, n as f64);
            (lo as usize, hi.ceil() as usize)
        };
        let (x0, x1) = span([a.0, b.0, c.0], self.width);
        let (y0, y1) = span([a.1, b.1, c.1], self.height);
        for y in y0..y1 {
            for x in x0..x1 {
                let (u, v) = (x as f64 + 0.5, y as f64 + 0.5);
                let w = [
                    edge(b, c, u, v) / area,
                    edge(c, a, u, v) / area,
                    edge(a, b, u, v) / area,
                ];
                if w.iter().any(|&w| w < 0.0) {
                    continue;
                }
                let depth = (1.0 / (w[0] / a.2 + w[1] / b.2 + w[2] / c.2)) as f32;
                let i = y * self.width + x;
                if depth < self.depth[i] {
                    self.depth[i] = depth;
                    self.colour[i] = colour;
                }
            }
        }
    }

    /// Pixels darkened where their neighbours are nearer, by `strength` per depth octave.
    pub fn finish(self, strength: f64) -> Vec<Color32> {
        let log: Vec<f32> = self.depth.iter().map(|d| d.log2()).collect();
        let (w, h) = (self.width as isize, self.height as isize);
        let mut out = self.colour;
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                if !log[i].is_finite() {
                    continue;
                }
                let mut sum = 0.0;
                for (dx, dy) in NEIGHBOURS {
                    let (nx, ny) = (x + dx, y + dy);
                    if (0..w).contains(&nx) && (0..h).contains(&ny) {
                        let n = log[(ny * w + nx) as usize];
                        if n.is_finite() {
                            sum += f64::from((log[i] - n).max(0.0)).min(0.2);
                        }
                    }
                }
                let shade = (-strength * sum / NEIGHBOURS.len() as f64).exp();
                let c = out[i];
                let scale = |v: u8| (f64::from(v) * shade).round() as u8;
                out[i] = Color32::from_rgb(scale(c.r()), scale(c.g()), scale(c.b()));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::camera;

    fn image() -> CloudImage {
        CloudImage::new(64, 48, &camera([0.0, 0.0, 0.0], 10.0, 0.0, 0.0), 1.0)
    }

    #[test]
    fn nearer_dots_win_whatever_the_order() {
        let (near, far) = (Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 0.0, -2.0));
        for order in [[near, far], [far, near]] {
            let mut im = image();
            for p in order {
                let colour = if p == near {
                    Color32::RED
                } else {
                    Color32::BLUE
                };
                im.dot(p, 0.0, 1, colour);
            }
            assert_eq!(im.colour[24 * 64 + 32], Color32::RED);
        }
    }

    #[test]
    fn up_is_up_and_right_is_right() {
        let im = image();
        let (u0, v0, d0) = im.project(Vec3::ZERO).unwrap();
        let (u1, v1, _) = im.project(Vec3::new(1.0, 1.0, 0.0)).unwrap();
        assert!((u0 - 32.0).abs() < 1e-9 && (v0 - 24.0).abs() < 1e-9 && (d0 - 10.0).abs() < 1e-9);
        assert!((u1 - u0 - 6.0).abs() < 1e-9 && (v0 - v1 - 6.0).abs() < 1e-9);
        assert!(im.project(Vec3::new(0.0, 0.0, 11.0)).is_none());
    }

    #[test]
    fn triangles_cover_both_windings_and_keep_their_depth() {
        let p = [
            Vec3::new(-2.0, -2.0, 0.0),
            Vec3::new(2.0, -2.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ];
        for p in [p, [p[0], p[2], p[1]]] {
            let mut im = image();
            im.triangle(p, Color32::RED);
            let i = 24 * 64 + 32;
            assert_eq!(im.colour[i], Color32::RED);
            assert!((im.depth[i] - 10.0).abs() < 1e-5);
            assert_eq!(im.colour[2 * 64 + 2], GROUND);
        }
    }

    #[test]
    fn eye_dome_shading_darkens_the_far_side_of_a_depth_step() {
        let mut im = image();
        for x in 0..64 {
            for y in 0..48 {
                let i = y * 64 + x;
                im.depth[i] = if x < 32 { 5.0 } else { 10.0 };
                im.colour[i] = Color32::from_gray(200);
            }
        }
        let out = im.finish(4.0);
        assert_eq!(out[24 * 64 + 31].r(), 200);
        assert!(out[24 * 64 + 32].r() < 150);
        assert_eq!(out[24 * 64 + 50].r(), 200);
    }
}
