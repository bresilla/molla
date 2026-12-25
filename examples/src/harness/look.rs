//! Shared look of the examples: palette, shaded primitives and the captioned frame.

use super::panel::{self, Panel};
use crate::render::draw::{Camera, Surface, Triangle};
use eframe::egui::{self, Align2, Color32, FontId};
use molla_math::{Quat, Transform, Vec3};
use std::f64::consts::{PI, TAU};

pub mod palette {
    use eframe::egui::Color32;

    pub const TEAL: Color32 = Color32::from_rgb(57, 212, 211);
    pub const AMBER: Color32 = Color32::from_rgb(255, 184, 91);
    pub const VIOLET: Color32 = Color32::from_rgb(176, 143, 255);
    pub const CORAL: Color32 = Color32::from_rgb(255, 112, 102);
    pub const LIME: Color32 = Color32::from_rgb(150, 222, 96);
    pub const SKY: Color32 = Color32::from_rgb(92, 168, 255);
    pub const ROSE: Color32 = Color32::from_rgb(255, 128, 196);
    pub const STEEL: Color32 = Color32::from_rgb(150, 160, 176);
    pub const GRAPHITE: Color32 = Color32::from_rgb(58, 66, 80);
    pub const IVORY: Color32 = Color32::from_rgb(232, 234, 238);
    pub const BRICK: Color32 = Color32::from_rgb(196, 98, 72);
    pub const SAND: Color32 = Color32::from_rgb(214, 188, 140);

    /// Distinct colours cycled by index.
    pub const CYCLE: [Color32; 7] = [TEAL, AMBER, VIOLET, CORAL, LIME, SKY, ROSE];

    pub fn cycle(i: usize) -> Color32 {
        CYCLE[i % CYCLE.len()]
    }

    /// Colour between `a` and `b` at `t` in 0..1.
    pub fn mix(a: Color32, b: Color32, t: f64) -> Color32 {
        let t = t.clamp(0.0, 1.0) as f32;
        let channel =
            |x: u8, y: u8| (f32::from(x) + (f32::from(y) - f32::from(x)) * t).round() as u8;
        Color32::from_rgb(
            channel(a.r(), b.r()),
            channel(a.g(), b.g()),
            channel(a.b(), b.b()),
        )
    }
}

/// Map a Z-up point into the studio's Y-up frame.
/// One Loop subdivision of a triangle mesh: every triangle splits in four. Edges of two
/// triangles take Loop's weights; other edges are creases, kept by their own vertices.
pub fn loop_subdivide(points: &[Vec3], triangles: &[[usize; 3]]) -> (Vec<Vec3>, Vec<[usize; 3]>) {
    let n = points.len();
    let mut index = std::collections::HashMap::with_capacity(2 * triangles.len());
    let (mut ends, mut opposite): (Vec<[usize; 2]>, Vec<Vec<usize>>) = (Vec::new(), Vec::new());
    let mut split = Vec::with_capacity(triangles.len());
    for t in triangles {
        let mut ids = [0; 3];
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let e = *index.entry((a.min(b), a.max(b))).or_insert_with(|| {
                ends.push([a, b]);
                opposite.push(Vec::new());
                ends.len() - 1
            });
            opposite[e].push(t[(k + 2) % 3]);
            ids[k] = n + e;
        }
        split.push(ids);
    }
    let (mut ring, mut valence) = (vec![Vec3::ZERO; n], vec![0usize; n]);
    let (mut rim, mut rims) = (vec![Vec3::ZERO; n], vec![0usize; n]);
    for (e, &[a, b]) in ends.iter().enumerate() {
        ring[a] += points[b];
        ring[b] += points[a];
        valence[a] += 1;
        valence[b] += 1;
        if opposite[e].len() != 2 {
            rim[a] += points[b];
            rim[b] += points[a];
            rims[a] += 1;
            rims[b] += 1;
        }
    }
    let mut out: Vec<Vec3> = (0..n)
        .map(|v| match (rims[v], valence[v]) {
            (0, 0) => points[v],
            (0, k) => {
                let beta = if k == 3 {
                    3.0 / 16.0
                } else {
                    3.0 / (8.0 * k as f64)
                };
                points[v] * (1.0 - k as f64 * beta) + ring[v] * beta
            }
            (2, _) => points[v] * 0.75 + rim[v] * 0.125,
            _ => points[v],
        })
        .collect();
    for (e, &[a, b]) in ends.iter().enumerate() {
        out.push(match opposite[e][..] {
            [c, d] => (points[a] + points[b]) * 0.375 + (points[c] + points[d]) * 0.125,
            _ => (points[a] + points[b]) * 0.5,
        });
    }
    let faces = triangles
        .iter()
        .zip(&split)
        .flat_map(|(t, &[ab, bc, ca])| {
            [[t[0], ab, ca], [ab, t[1], bc], [ca, bc, t[2]], [ab, bc, ca]]
        })
        .collect();
    (out, faces)
}

pub fn z_up(p: Vec3) -> Vec3 {
    Vec3::new(p.x, p.z, -p.y)
}

/// Triangles, HUD text and image panels of one frame.
#[derive(Default)]
pub struct Canvas {
    pub triangles: Vec<Triangle>,
    pub hud: Vec<String>,
    pub panels: Vec<Panel>,
    /// Camera target for this frame in place of the scene view target.
    pub focus: Option<Vec3>,
    /// Camera for this frame in place of the scene view.
    pub camera: Option<Camera>,
}

impl Canvas {
    pub fn text(&mut self, line: impl Into<String>) {
        self.hud.push(line.into());
    }

    /// Show `panel` beside the 3-D view; with any panel the view takes the left half.
    pub fn panel(&mut self, panel: Panel) {
        self.panels.push(panel);
    }

    /// Field-by-field copy of the frame.
    pub fn duplicate(&self) -> Self {
        Self {
            triangles: self
                .triangles
                .iter()
                .map(|t| Triangle {
                    p: t.p,
                    color: t.color,
                    material: t.material,
                    surface: t.surface,
                })
                .collect(),
            hud: self.hud.clone(),
            panels: self.panels.clone(),
            focus: self.focus,
            camera: self.camera,
        }
    }

    /// One triangle wound to face away from `inside`, with optional smooth normals.
    fn facet(&mut self, mut p: [Vec3; 3], mut n: Option<[Vec3; 3]>, inside: Vec3, color: Color32) {
        if (p[1] - p[0]).cross(p[2] - p[0]).dot(p[0] - inside) < 0.0 {
            p.swap(1, 2);
            if let Some(n) = n.as_mut() {
                n.swap(1, 2);
            }
        }
        self.triangles.push(Triangle {
            p,
            color,
            material: 0.0,
            surface: n.map(|normals| Surface {
                normals,
                uv: [[0.0; 2]; 3],
            }),
        });
    }

    /// Flat quad facing away from `inside`.
    pub fn quad(&mut self, q: [Vec3; 4], inside: Vec3, color: Color32) {
        self.facet([q[0], q[1], q[2]], None, inside, color);
        self.facet([q[0], q[2], q[3]], None, inside, color);
    }

    /// Two-sided flat triangle.
    pub fn sheet(&mut self, p: [Vec3; 3], color: Color32) {
        let normal = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        let centre = (p[0] + p[1] + p[2]) / 3.0;
        self.facet(p, None, centre - normal, color);
        self.facet(p, None, centre + normal, color);
    }

    pub fn cuboid(&mut self, pose: Transform, half: Vec3, color: Color32) {
        let corner = |i: usize| {
            pose.transform_point(Vec3::new(
                if i & 1 == 0 { -half.x } else { half.x },
                if i & 2 == 0 { -half.y } else { half.y },
                if i & 4 == 0 { -half.z } else { half.z },
            ))
        };
        let faces = [
            [0, 1, 3, 2],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 3, 7, 5],
        ];
        for face in faces {
            let q = face.map(corner);
            self.facet([q[0], q[1], q[2]], None, pose.position, color);
            self.facet([q[0], q[2], q[3]], None, pose.position, color);
        }
    }

    pub fn ball(&mut self, centre: Vec3, radius: f64, color: Color32) {
        self.capsule_frame(Transform::from_translation(centre), 0.0, radius, color);
    }

    /// Capsule between two points.
    pub fn capsule(&mut self, a: Vec3, b: Vec3, radius: f64, color: Color32) {
        let axis = b - a;
        let rotation = Quat::from_rotation_arc(Vec3::Y, axis.normalize_or(Vec3::Y));
        let pose = Transform::new((a + b) * 0.5, rotation);
        self.capsule_frame(pose, axis.length() * 0.5, radius, color);
    }

    /// Capsule along the local Y axis of `pose`.
    pub fn capsule_frame(
        &mut self,
        pose: Transform,
        half_height: f64,
        radius: f64,
        color: Color32,
    ) {
        let segments = 28;
        let half_rings = 8;
        let mut rings: Vec<(f64, f64)> = Vec::new();
        for r in 0..=half_rings {
            rings.push((PI * 0.5 * r as f64 / half_rings as f64, half_height));
        }
        for r in 0..=half_rings {
            rings.push((
                PI * 0.5 + PI * 0.5 * r as f64 / half_rings as f64,
                -half_height,
            ));
        }
        let vertex = |ring: (f64, f64), c: usize| {
            let longitude = TAU * c as f64 / segments as f64;
            let normal = Vec3::new(
                ring.0.sin() * longitude.cos(),
                ring.0.cos(),
                ring.0.sin() * longitude.sin(),
            );
            (
                pose.transform_point(normal * radius + Vec3::Y * ring.1),
                pose.rotation * normal,
            )
        };
        for pair in rings.windows(2) {
            for c in 0..segments {
                let [a, b, d, e] = [
                    vertex(pair[0], c),
                    vertex(pair[1], c),
                    vertex(pair[0], c + 1),
                    vertex(pair[1], c + 1),
                ];
                let axis = |p: [Vec3; 3]| {
                    let local = pose.inverse_transform_point((p[0] + p[1] + p[2]) / 3.0);
                    pose.transform_point(Vec3::Y * local.y.clamp(-half_height, half_height))
                };
                let upper = [a.0, b.0, e.0];
                self.facet(upper, Some([a.1, b.1, e.1]), axis(upper), color);
                let lower = [a.0, e.0, d.0];
                self.facet(lower, Some([a.1, e.1, d.1]), axis(lower), color);
            }
        }
    }

    /// Capped cylinder between two points.
    pub fn cylinder(&mut self, a: Vec3, b: Vec3, radius: f64, color: Color32) {
        let axis = (b - a).normalize_or(Vec3::Y);
        let helper = if axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let u = axis.cross(helper).normalize();
        let v = axis.cross(u);
        let segments = 28;
        let centre = (a + b) * 0.5;
        let ring = |j: usize| {
            let t = TAU * j as f64 / segments as f64;
            u * t.cos() + v * t.sin()
        };
        for j in 0..segments {
            let (p, q) = (ring(j), ring(j + 1));
            let side = [a + p * radius, b + p * radius, b + q * radius];
            self.facet(side, Some([p, p, q]), centre, color);
            let side = [a + p * radius, b + q * radius, a + q * radius];
            self.facet(side, Some([p, q, q]), centre, color);
            self.facet([a, a + p * radius, a + q * radius], None, centre, color);
            self.facet([b, b + p * radius, b + q * radius], None, centre, color);
        }
    }

    /// Smooth-shaded indexed surface, seen from both sides.
    pub fn surface(&mut self, points: &[Vec3], triangles: &[[usize; 3]], color: Color32) {
        let mut normals = vec![Vec3::ZERO; points.len()];
        for t in triangles {
            let n = (points[t[1]] - points[t[0]]).cross(points[t[2]] - points[t[0]]);
            for &i in t {
                normals[i] += n;
            }
        }
        for n in &mut normals {
            *n = n.normalize_or(Vec3::Y);
        }
        for t in triangles {
            let p = t.map(|i| points[i]);
            let n = t.map(|i| normals[i]);
            let face = (p[1] - p[0]).cross(p[2] - p[0]);
            let centre = (p[0] + p[1] + p[2]) / 3.0;
            self.facet(p, Some(n), centre - face, color);
            self.facet(p, Some(n.map(|v| -v)), centre + face, color);
        }
    }

    /// Cloth surface drawn once Loop-subdivided, smooth-shaded and seen from both sides.
    pub fn fabric(&mut self, points: &[Vec3], triangles: &[[usize; 3]], color: Color32) {
        let (points, triangles) = loop_subdivide(points, triangles);
        self.surface(&points, &triangles, color);
    }

    /// Thin tube through a polyline.
    pub fn polyline(&mut self, points: &[Vec3], radius: f64, color: Color32) {
        for pair in points.windows(2) {
            if (pair[1] - pair[0]).length() > 1e-9 {
                self.cylinder(pair[0], pair[1], radius, color);
            }
        }
    }
}

const BACKDROP: Color32 = Color32::from_rgb(15, 21, 31);

/// Paint one example frame: shaded scene on the grid floor, caption and HUD.
pub fn paint(
    ui: &mut egui::Ui,
    title: &str,
    about: &str,
    camera: &Camera,
    canvas: Canvas,
    time: f64,
) {
    let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, 0.0, BACKDROP);
    let (view, panels) = if canvas.panels.is_empty() {
        (rect, None)
    } else {
        let split = rect.left() + rect.width() * 0.5;
        let (view, mut right) = rect.split_left_right_at_x(split);
        right.min.y += 24.0;
        right.max.y -= 56.0;
        right.max.x -= 24.0;
        (view, Some(right))
    };
    crate::render::studio::paint_gallery(&painter, camera, view, canvas.triangles);
    if let Some(area) = panels {
        panel::paint(ui, &painter, &canvas.panels, area);
    }
    let left = rect.left_top() + egui::vec2(48.0, 40.0);
    painter.text(
        left,
        Align2::LEFT_TOP,
        title,
        FontId::proportional(40.0),
        Color32::from_rgb(238, 242, 248),
    );
    painter.text(
        left + egui::vec2(2.0, 52.0),
        Align2::LEFT_TOP,
        about,
        FontId::proportional(20.0),
        Color32::from_rgb(168, 180, 198),
    );
    for (i, line) in canvas.hud.iter().enumerate() {
        painter.text(
            left + egui::vec2(2.0, 92.0 + 26.0 * i as f32),
            Align2::LEFT_TOP,
            line,
            FontId::monospace(18.0),
            Color32::from_rgb(140, 214, 214),
        );
    }
    painter.text(
        rect.right_bottom() + egui::vec2(-48.0, -36.0),
        Align2::RIGHT_BOTTOM,
        format!("molla examples   t = {time:5.2} s"),
        FontId::monospace(18.0),
        Color32::from_rgb(120, 132, 150),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outward(canvas: &Canvas, centre: Vec3) -> bool {
        canvas.triangles.iter().all(|t| {
            let n = (t.p[1] - t.p[0]).cross(t.p[2] - t.p[0]);
            n.length() < 1e-12 || n.dot((t.p[0] + t.p[1] + t.p[2]) / 3.0 - centre) > -1e-12
        })
    }

    /// A flat grid subdivides in its plane, its interior vertices stay put and it has four
    /// times the triangles; a 128 by 128 grid takes the time printed.
    #[test]
    fn loop_subdivision_keeps_a_flat_grid_in_place() {
        let grid = |nodes: usize| {
            let points: Vec<Vec3> = (0..nodes * nodes)
                .map(|k| Vec3::new((k % nodes) as f64, 0.0, (k / nodes) as f64))
                .collect();
            let mut triangles = Vec::new();
            for j in 0..nodes - 1 {
                for i in 0..nodes - 1 {
                    let [a, b, c, d] = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                        .map(|(x, y)| y * nodes + x);
                    triangles.extend([[a, b, c], [a, c, d]]);
                }
            }
            (points, triangles)
        };
        let (points, triangles) = grid(9);
        let (fine, faces) = loop_subdivide(&points, &triangles);
        assert_eq!(faces.len(), 4 * triangles.len());
        assert!(fine.iter().all(|p| p.y.abs() < 1e-12));
        for j in 1..8 {
            for i in 1..8 {
                let v = j * 9 + i;
                assert!(fine[v].distance(points[v]) < 1e-12, "vertex {v} moved");
            }
        }
        let (points, triangles) = grid(128);
        let start = std::time::Instant::now();
        let (_, faces) = loop_subdivide(&points, &triangles);
        eprintln!(
            "128 by 128 grid: {} triangles subdivided to {} in {:.1} ms",
            triangles.len(),
            faces.len(),
            start.elapsed().as_secs_f64() * 1e3
        );
    }

    #[test]
    fn closed_primitives_face_outward_for_back_face_culling() {
        let centre = Vec3::new(0.3, 1.0, -0.2);
        let mut canvas = Canvas::default();
        canvas.cuboid(
            Transform::new(centre, Quat::from_rotation_x(0.4)),
            Vec3::new(0.2, 0.3, 0.4),
            palette::TEAL,
        );
        canvas.ball(centre, 0.5, palette::AMBER);
        canvas.cylinder(
            centre - Vec3::X * 0.4,
            centre + Vec3::X * 0.4,
            0.1,
            palette::SKY,
        );
        assert!(outward(&canvas, centre));
        let mut capsule = Canvas::default();
        capsule.capsule(centre - Vec3::Y, centre + Vec3::Y, 0.2, palette::LIME);
        assert!(capsule.triangles.len() > 100);
        assert!(capsule.triangles.iter().all(|t| {
            let n = (t.p[1] - t.p[0]).cross(t.p[2] - t.p[0]);
            let p = (t.p[0] + t.p[1] + t.p[2]) / 3.0;
            let axis = Vec3::new(
                centre.x,
                p.y.clamp(centre.y - 1.0, centre.y + 1.0),
                centre.z,
            );
            n.length() < 1e-12 || n.dot(p - axis) > 0.0
        }));
    }
}
