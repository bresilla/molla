//! Shared look of the examples: palette, shaded primitives and the captioned frame.

use super::panel::{self, Panel};
use super::tone;
use crate::render::draw::{Camera, Surface, Triangle};
use crate::render::studio::{self, Floor, Grain, LeafInstance};
pub use crate::render::studio::{Fog, tile};
use eframe::egui::{self, Align2, Color32, FontId};
use molla_math::{Quat, Transform, Vec3};
use std::f64::consts::{PI, TAU};
use std::ops::Range;
use std::sync::{Arc, LazyLock};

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

/// Studio material of light-emitting surfaces.
const GLOW: f32 = 14.0;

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

/// Map a Z-up point into the studio's Y-up frame.
pub fn z_up(p: Vec3) -> Vec3 {
    Vec3::new(p.x, p.z, -p.y)
}

/// Outward-wound triangles of a unit sphere for small round marks and droplets.
pub static UNIT_SPHERE: LazyLock<Vec<[Vec3; 3]>> = LazyLock::new(unit_sphere);

/// Outward-wound triangles of a unit sphere, from an octahedron split twice.
fn unit_sphere() -> Vec<[Vec3; 3]> {
    let mut faces = Vec::new();
    for k in 0..8 {
        let sign = |bit: usize| if k & bit == 0 { 1.0 } else { -1.0 };
        let (x, y, z) = (Vec3::X * sign(1), Vec3::Y * sign(2), Vec3::Z * sign(4));
        faces.push(if sign(1) * sign(2) * sign(4) > 0.0 {
            [x, y, z]
        } else {
            [x, z, y]
        });
    }
    for _ in 0..2 {
        faces = faces
            .into_iter()
            .flat_map(|[a, b, c]| {
                let (ab, bc, ca) = (
                    (a + b).normalize(),
                    (b + c).normalize(),
                    (c + a).normalize(),
                );
                [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
            })
            .collect();
    }
    faces
}

/// A word at a place in the scene, from invisible at strength 0 to full at 1.
#[derive(Clone, Debug)]
pub struct Tag {
    pub place: Vec3,
    pub word: String,
    pub strength: f32,
}

/// Triangles, HUD text and image panels of one frame.
#[derive(Default)]
pub struct Canvas {
    pub triangles: Vec<Triangle>,
    /// Round grains, drawn as instances.
    pub grains: Vec<Grain>,
    /// Leaves, drawn as instances.
    pub leaves: Vec<LeafInstance>,
    pub hud: Vec<String>,
    /// Words in the picture.
    pub tags: Vec<Tag>,
    pub panels: Vec<Panel>,
    /// Share of the picture's width that the panels take, in place of one half.
    pub side: Option<f32>,
    /// What the camera looks at in place of the target of the scene view; it follows smoothly.
    pub focus: Option<Vec3>,
    /// Number of what `focus` belongs to: a new one passes the camera over to it smoothly.
    pub subject: u32,
    /// The camera stays exactly with `focus` instead of following it smoothly.
    pub locked: bool,
    /// Camera for this frame in place of the scene view.
    pub camera: Option<Camera>,
    /// How many times larger a lens shows everything than the usual one does. Steam, spray and
    /// smoke are drawn as if there were none. `drone_orchard`, `starship` and `space_docking`
    /// have drawing code of their own and take no notice of it.
    pub zoom: Option<f64>,
    /// Width of a tile group (m), the same in every frame, in place of the one chosen from
    /// the camera distance: [`tile`] has the usual sizes.
    pub tile: Option<f64>,
    /// The scene draws all of its ground itself: leave out the level floor.
    pub relief: bool,
    /// Fog around a place of the scene.
    pub fog: Option<Fog>,
    /// Ranges of `triangles` that are not the subject: ground, trails, paths and theory.
    pub notes: Vec<Range<usize>>,
    /// Ranges of `triangles` that the scene is about.
    pub heroes: Vec<Range<usize>>,
    /// Ranges of `grains` that are ground, and those that the scene is about.
    pub grain_notes: Vec<Range<usize>>,
    pub grain_heroes: Vec<Range<usize>>,
    /// Sets of value lines the panel keeps room for, whatever `hud` holds.
    pub reserved: Vec<Vec<String>>,
    /// Which of how many averaged moments of its video frame this is.
    pub moment: Moment,
    /// Weight of the last video frame in this one.
    pub afterglow: f64,
    /// Values and panels of an earlier moment are shown.
    pub repeats: bool,
}

/// Place of a drawn moment among those averaged to one video frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment {
    pub index: usize,
    pub count: usize,
}

impl Default for Moment {
    fn default() -> Self {
        Self { index: 0, count: 1 }
    }
}

impl Moment {
    pub fn last(&self) -> bool {
        self.index + 1 >= self.count
    }
}

impl Canvas {
    /// Add `line` to the value panel; a negative zero in it shows as zero.
    pub fn text(&mut self, line: impl Into<String>) {
        self.hud.push(plain_zeros(&line.into()));
    }

    /// Keep room in the value panel for `lines`, the longest ones it will show at a time. They are
    /// not drawn. Called again, the panel has room for either set.
    pub fn reserve<S: Into<String>>(&mut self, lines: impl IntoIterator<Item = S>) {
        self.reserved
            .push(lines.into_iter().map(Into::into).collect());
    }

    /// Draw with `draw` ground of the scene's own, which does not count as part of the subject.
    pub fn ground(&mut self, draw: impl FnOnce(&mut Self)) {
        let (first, notes) = (self.triangles.len(), self.notes.len());
        let (first_grain, grain_notes) = (self.grains.len(), self.grain_notes.len());
        draw(self);
        self.notes.truncate(notes);
        self.notes.push(first..self.triangles.len());
        self.grain_notes.truncate(grain_notes);
        self.grain_notes.push(first_grain..self.grains.len());
    }

    /// Draw with `draw` what the scene is about. The framing report then also measures these parts
    /// alone; without a call it covers only everything drawn.
    pub fn hero(&mut self, draw: impl FnOnce(&mut Self)) {
        let (first, heroes) = (self.triangles.len(), self.heroes.len());
        let (first_grain, grain_heroes) = (self.grains.len(), self.grain_heroes.len());
        draw(self);
        self.heroes.truncate(heroes);
        self.heroes.push(first..self.triangles.len());
        self.grain_heroes.truncate(grain_heroes);
        self.grain_heroes.push(first_grain..self.grains.len());
    }

    /// Show `panel` beside the 3-D view; with any panel the view takes the left half, or what
    /// `side` leaves of the width.
    pub fn panel(&mut self, panel: Panel) {
        self.panels.push(panel);
    }

    /// [`Self::panel`] that is only made when this picture shows a new one.
    pub fn panel_with(&mut self, make: impl FnOnce() -> Panel) {
        if !self.repeats {
            self.panel(make());
        }
    }

    /// Share of the picture's width that the 3-D view takes.
    pub fn view_share(&self) -> f32 {
        if self.panels.is_empty() {
            1.0
        } else {
            1.0 - self.side.unwrap_or(0.5)
        }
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
            tags: self.tags.clone(),
            panels: self.panels.clone(),
            side: self.side,
            focus: self.focus,
            subject: self.subject,
            locked: self.locked,
            camera: self.camera,
            tile: self.tile,
            relief: self.relief,
            zoom: self.zoom,
            fog: self.fog,
            notes: self.notes.clone(),
            heroes: self.heroes.clone(),
            grains: self.grains.clone(),
            leaves: self.leaves.clone(),
            grain_notes: self.grain_notes.clone(),
            grain_heroes: self.grain_heroes.clone(),
            reserved: self.reserved.clone(),
            moment: self.moment,
            afterglow: self.afterglow,
            repeats: self.repeats,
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

    /// Smooth-shaded triangle facing along its vertex normals.
    pub fn smooth(&mut self, p: [Vec3; 3], normals: [Vec3; 3], color: Color32) {
        let centre = (p[0] + p[1] + p[2]) / 3.0;
        let out = normals[0] + normals[1] + normals[2];
        self.facet(p, Some(normals), centre - out, color);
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

    /// Small ball of 128 triangles, for scenes that draw many.
    pub fn dot(&mut self, centre: Vec3, radius: f64, color: Color32) {
        for &normals in UNIT_SPHERE.iter() {
            let p = normals.map(|n| centre + n * radius);
            self.facet(p, Some(normals), centre, color);
        }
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
        self.rod(a, b, radius, 28, color);
    }

    /// Capped cylinder with `segments` sides.
    pub fn rod(&mut self, a: Vec3, b: Vec3, radius: f64, segments: usize, color: Color32) {
        let axis = (b - a).normalize_or(Vec3::Y);
        let helper = if axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let u = axis.cross(helper).normalize();
        let v = axis.cross(u);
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

    /// Glowing octahedron marking a point; it casts no shadow.
    pub fn spark(&mut self, centre: Vec3, radius: f64, color: Color32) {
        for i in 0..8 {
            let sign = |bit: usize| if i & bit == 0 { radius } else { -radius };
            let p = [Vec3::X * sign(1), Vec3::Y * sign(2), Vec3::Z * sign(4)];
            self.facet(p.map(|v| centre + v), None, centre, color);
        }
        self.glow(8);
    }

    /// Glowing three-sided ray between two points; it casts no shadow.
    pub fn beam(&mut self, a: Vec3, b: Vec3, radius: f64, color: Color32) {
        let axis = (b - a).normalize_or(Vec3::Y);
        let helper = if axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let u = axis.cross(helper).normalize();
        let v = axis.cross(u);
        let ring = |j: usize| {
            let t = TAU * j as f64 / 3.0;
            (u * t.cos() + v * t.sin()) * radius
        };
        for j in 0..3 {
            let (p, q) = (ring(j), ring(j + 1));
            self.quad([a + p, b + p, b + q, a + q], (a + b) * 0.5, color);
        }
        self.glow(6);
    }

    /// Make the last `count` triangles emissive.
    pub fn glow(&mut self, count: usize) {
        let first = self.triangles.len().saturating_sub(count);
        for t in &mut self.triangles[first..] {
            t.material = GLOW;
        }
    }

    /// Cloth surface drawn once Loop-subdivided, smooth-shaded and seen from both sides.
    pub fn fabric(&mut self, points: &[Vec3], triangles: &[[usize; 3]], color: Color32) {
        let (points, triangles) = loop_subdivide(points, triangles);
        self.surface(&points, &triangles, color);
    }

    /// Thin tube through a polyline: a line that does not count as part of the subject.
    pub fn polyline(&mut self, points: &[Vec3], radius: f64, color: Color32) {
        let first = self.triangles.len();
        for pair in points.windows(2) {
            if (pair[1] - pair[0]).length() > 1e-9 {
                self.cylinder(pair[0], pair[1], radius, color);
            }
        }
        self.notes.push(first..self.triangles.len());
    }
}

/// Fill of the text cards, at partial opacity.
const CARD: Color32 = Color32::from_rgb(20, 24, 32);
const TITLE_TEXT: Color32 = Color32::from_rgb(250, 251, 253);
const BODY_TEXT: Color32 = Color32::from_rgb(214, 221, 231);
const HUD_TEXT: Color32 = Color32::from_rgb(158, 236, 230);
/// Distance of the text cards from the picture edges.
const MARGIN: f32 = 32.0;

/// Words written in capitals in a title.
const ACRONYMS: [(&str, &str); 20] = [
    ("2d", "2D"),
    ("3d", "3D"),
    ("abs", "ABS"),
    ("cg", "CG"),
    ("cpu", "CPU"),
    ("dof", "DOF"),
    ("fem", "FEM"),
    ("gpu", "GPU"),
    ("hst", "HST"),
    ("ik", "IK"),
    ("ilqr", "iLQR"),
    ("imu", "IMU"),
    ("lidar", "LiDAR"),
    ("lqr", "LQR"),
    ("mpc", "MPC"),
    ("mu", "mu"),
    ("osc", "OSC"),
    ("pid", "PID"),
    ("pto", "PTO"),
    ("vbd", "VBD"),
];

/// Titles in plain words of scenes whose names do not say what is shown.
const TITLES: &[(&str, &str)] = &[
    ("ag_spray", "Orchard spraying"),
    ("arm_fleet", "Ten thousand robot arms"),
    ("arm_ik", "Arm tracing a figure eight"),
    ("arm_swarm", "Twelve arms practise"),
    ("asteroid_bounce", "Bouncing on an asteroid"),
    ("bale_loader", "Stacking straw bales"),
    ("battery_to_wheels", "From battery to wheels"),
    ("field_two_passes", "Twice over the same field"),
    ("tractor_old_rut", "One wheel in an old rut"),
    ("wind_lifts", "Wind lifts a weight"),
    ("big_tree_storm", "Big tree in a storm"),
    ("boat_waves", "Boat in waves"),
    ("brick_wall", "Wrecking ball and loose bricks"),
    ("brick_wall_gpu", "Brick wall on the GPU"),
    ("brush_locked_skid", "Sliding to a stop"),
    ("cable_lab", "Cutting cables and branches"),
    ("camera_annotations", "Cameras that label what moves"),
    ("camera_exposure", "Sharp, skewed, blurred and noisy"),
    ("camera_lights", "A camera under moving lights"),
    ("camera_textures", "A camera sees patterned objects"),
    ("cantilever_beams", "Bending beams"),
    ("car_abs", "Braking with and without ABS"),
    ("car_converter", "Automatic gearbox"),
    ("cargo_bridge_gpu", "Cargo bridge on the GPU"),
    ("cartpole", "Cart and pole"),
    ("cardan_shafts", "Shaft with two joints"),
    ("chain_stairs", "Chain down the stairs"),
    ("cloth_snap", "Cloth stopping fast patches"),
    ("cloth_swing", "Two swinging ribbons"),
    ("cloth_table", "Tablecloth on a turning table"),
    ("collision_pour", "Pouring mixed shapes"),
    ("cone_variator", "Gear change without steps"),
    ("convex_pile", "Pile of odd shapes"),
    ("cord_fringe", "A fringe of 90 cords"),
    ("dam_break_boxes", "Dam break with crates"),
    ("debris_net", "Net for space junk"),
    ("depth_to_mesh", "From depth images to a 3D surface"),
    ("diesel_pto", "Diesel engine under load"),
    ("diff_split_mu", "One side on ice"),
    ("domino_run", "Domino spiral"),
    ("drone_orchard", "Drone over an orchard"),
    ("drone_payload", "Drone with a swinging load"),
    ("engine_cycle", "Inside a petrol engine"),
    ("engine_layouts", "Six engines, one speed"),
    ("engine_rotary", "Inside a rotary engine"),
    ("flags", "Three flags in a gusting breeze"),
    ("flyball_governor", "Governor that keeps the speed"),
    ("force_torque_wrist", "A robot that feels how hard it wipes"),
    ("four_bar", "Four-bar linkage"),
    ("fuel_to_wheels", "From fuel to wheels"),
    ("grain_trailer", "Filling a trailer level"),
    ("gripper_pick", "Gripper that holds by friction"),
    ("gyro_tops", "Spinning tops"),
    ("hexapod_terrain", "Six-legged robot on rough ground"),
    ("humanoid_hills", "200 humanoids learn to walk"),
    ("hydrogen_cell", "Inside a fuel cell"),
    ("ik_arm", "Arm reaching four targets"),
    ("ilqr_arm", "7-joint arm reach"),
    ("ilqr_cartpole", "Cartpole swing-up"),
    ("imu_dead_reckoning", "Finding the way by feel alone"),
    ("incline_rest", "Resting on a slope"),
    ("jelly_stairs", "Jelly on the stairs"),
    ("leaf_springs", "Springs made of leaves"),
    ("learned_policy", "Learning to reach"),
    ("lidar_mapping", "Mapping a yard with a lidar"),
    ("lidar_presets", "Six laser scanners in one hall"),
    ("long_chain", "Long chain on the GPU"),
    ("moon_landing", "Landing on the Moon blows the dust away"),
    ("mud_stuck", "Loaded car stuck in mud"),
    ("motor_field", "Inside an electric motor"),
    ("muscle_arm", "Arm moved by muscles"),
    ("newtons_cradle", "Newton's cradles"),
    ("orchard_wind", "Apple trees in the wind"),
    ("osc_arm", "Arm steering its tool"),
    ("parallel_robot", "Delta robot drawing"),
    ("planetary_lander", "Landing on the moon"),
    ("quadrotor", "Quadrotor in a breeze"),
    ("quadruped_walk", "Four-legged walker"),
    ("radar_traffic", "Car radar in traffic"),
    ("radar_vs_lidar", "Radar and laser scanner"),
    ("rain_fog_drive", "Laser and radar in rain and fog"),
    ("crop_row_way", "Finding the way between crop rows"),
    ("ragdoll_stairs", "Ragdolls on the stairs"),
    ("raycast_storm", "Storm of laser rays"),
    ("robot_sorting_cell", "Sorting from a moving belt"),
    ("robot_team", "Two arms, one beam"),
    ("rover_climb", "Rover over tall blocks"),
    ("rover_course", "Rover with four steered wheels"),
    ("rover_rocks", "One spring for every wheel"),
    ("mecanum_rover", "Rover on 36 rollers"),
    ("sand_castle", "Dry and damp castles"),
    ("sand_collapse", "Falling column"),
    ("sand_collapse_gate", "Lifting gate"),
    ("sand_drift", "Car sliding sideways in sand"),
    ("sand_excavator", "Digger bucket in sand"),
    ("sand_field", "Car on sand"),
    ("sand_footprint", "Shoe print"),
    ("sand_footprint_fine", "Footprint"),
    ("sand_impact", "Small ball impact"),
    ("sand_impact_large", "Balls into sand"),
    ("sand_mound", "Balls through sand"),
    ("sand_pour", "Sand cone"),
    ("sand_pour_large", "Pouring sand"),
    ("sand_silo", "Small silo"),
    ("sand_silo_deep", "Draining silo"),
    ("sand_stamp", "Stamp in dry and damp sand"),
    ("sand_wheel_braked", "Braked wheel in sand"),
    ("sand_wheel_heavy", "Heavy wheel in sand"),
    ("satellite_catch", "Catching a satellite"),
    ("sensor_field", "A rover watches soft things move"),
    ("sensor_rover", "A rover watches falling objects"),
    ("sensor_wall", "One moment in six pictures"),
    ("shape_morph", "Morphing solid"),
    ("silk_over_sphere", "Silk sliding off a ball"),
    ("six_turns", "Six ways to turn"),
    ("twist_climb", "One wheel in the air"),
    ("slosh_tank", "Sloshing tanks"),
    ("soft_drop", "Soft cubes"),
    ("soft_field_ruts", "Tracks in soft sand"),
    ("solar_array", "Unfolding solar wings"),
    ("sonar_seabed", "Mapping the seabed with sound"),
    ("sonar_survey", "Underwater robot with sonar"),
    ("suspension_course", "Bumpy course and a jump"),
    ("suspension_rig", "Suspensions side by side"),
    ("suspension_setups", "One car, three set-ups"),
    ("tendon_hand", "Hand pulled by cables"),
    ("throw_to_target", "An arm learns to throw"),
    ("tracked_obstacles", "Tracked carrier on an obstacle course"),
    ("tracked_skid_steer", "Tracked dozer"),
    ("tractor_hst", "Tractor driven by oil"),
    ("tractor_hydrogen", "Fuel cell tractor in the hills"),
    ("tractor_plough", "Tractor ploughs up a hill"),
    ("tractor_tree", "Tractor pulls a tree over"),
    ("tractor_pto", "Tractor with a mower"),
    ("tree_felling", "Felling a big tree"),
    ("truck_trailer", "Truck with a trailer"),
    ("trunk_snap", "Trunk that splinters"),
    ("ultrasonic_barn", "Ultrasonic sensors in a barn"),
    ("vbd_cable", "Swinging cable"),
    ("vehicle_terrain", "Buggy on rolling ground"),
    ("water_pour", "Pouring water"),
    ("wave_spiral", "A weightless wave machine"),
    ("wheeled_balancer", "One push too many"),
    ("wind_drones", "Two drones in a gust"),
    ("wind_meadow", "A gust crosses a meadow"),
    ("wind_race", "Faster than the wind"),
    ("wing_flower", "The flower that turns itself inside out"),
];

/// Example name in plain words: `arm_ik` reads "Arm IK".
pub fn plain_title(name: &str) -> String {
    if let Some((_, title)) = TITLES.iter().find(|(key, _)| *key == name) {
        return (*title).to_string();
    }
    let words: Vec<String> = name
        .split('_')
        .enumerate()
        .map(|(i, word)| {
            if let Some((_, known)) = ACRONYMS.iter().find(|(key, _)| *key == word) {
                return (*known).to_string();
            }
            let mut letters = word.chars();
            match letters.next() {
                Some(first) if i == 0 => first.to_uppercase().chain(letters).collect(),
                _ => word.to_string(),
            }
        })
        .collect();
    words.join(" ")
}

/// `line` with a space in place of the minus sign of every number that shows as zero.
fn plain_zeros(line: &str) -> String {
    let mut before = ' ';
    line.char_indices()
        .map(|(i, c)| {
            let digits = |c: char| c.is_ascii_digit() || c == '.';
            let number = line[i + c.len_utf8()..].split(|c| !digits(c)).next();
            let zero = number
                .is_some_and(|n| n.starts_with('0') && n.chars().all(|c| !matches!(c, '1'..='9')));
            let sign = c == '-' && !before.is_alphanumeric();
            before = c;
            if sign && zero { ' ' } else { c }
        })
        .collect()
}

/// `value` in `width` characters, or a dash in its place until there is one.
pub fn reading(value: Option<f64>, width: usize, decimals: usize) -> String {
    match value {
        Some(value) => format!("{value:width$.decimals$}"),
        None => format!("{:>width$}", "-"),
    }
}

/// Laid-out lines with their colours, and the size of a card around them.
type Lines = (Vec<(Arc<egui::Galley>, Color32)>, egui::Vec2);

/// Space around the lines of a card and between them.
const PAD: egui::Vec2 = egui::vec2(20.0, 14.0);
const GAP: f32 = 5.0;

/// Lines wrapped to a card of `width`.
fn lay(painter: &egui::Painter, width: f32, lines: &[(&str, FontId, Color32)]) -> Lines {
    let lines: Vec<_> = lines
        .iter()
        .map(|(text, font, colour)| {
            let wrap = width - 2.0 * PAD.x;
            (
                painter.layout(text.to_string(), font.clone(), *colour, wrap),
                *colour,
            )
        })
        .collect();
    let size = lines.iter().fold(egui::vec2(0.0, -GAP), |size, (line, _)| {
        egui::vec2(size.x.max(line.size().x), size.y + line.size().y + GAP)
    });
    (lines, size + 2.0 * PAD)
}

/// Lines on a translucent rounded card of at least the size `least`, one corner at `corner`.
fn card(
    painter: &egui::Painter,
    corner: egui::Pos2,
    anchor: Align2,
    (lines, size): Lines,
    least: egui::Vec2,
) -> egui::Rect {
    let rect = anchor.anchor_size(corner, size.max(least));
    let [r, g, b, _] = CARD.to_array();
    painter.rect_filled(rect, 12.0, Color32::from_rgba_unmultiplied(r, g, b, 196));
    let mut at = rect.min + PAD;
    for (line, colour) in lines {
        let height = line.size().y;
        painter.galley(at, line, colour);
        at.y += height + GAP;
    }
    rect
}

/// Font size for a HUD of `lines` lines: 23 px up to five, then 1.5 px less per line, down to 16 px.
fn line_size(lines: usize) -> f32 {
    (23.0 - 1.5 * lines.saturating_sub(5) as f32).max(16.0)
}

/// Font size of the HUD: smaller for many or long lines, never below a readable size.
fn hud_size(painter: &egui::Painter, lines: &[String], width: f32) -> f32 {
    let widest = |size: f32| {
        lines
            .iter()
            .map(|line| {
                let font = FontId::monospace(size);
                painter
                    .layout_no_wrap(line.clone(), font, HUD_TEXT)
                    .size()
                    .x
            })
            .fold(0.0, f32::max)
    };
    let tallest = line_size(lines.len());
    let fitted = tallest * ((width - 40.0) / widest(tallest).max(1.0)).min(1.0);
    fitted.max(16.0)
}

/// Texts over the pictures of one run: the title box and the value panel, which keeps the largest
/// size and the smallest letters it has had.
pub struct Caption {
    title: String,
    about: String,
    size: egui::Vec2,
    letters: f32,
}

impl Caption {
    pub fn new(title: impl Into<String>, about: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            about: about.into(),
            size: egui::Vec2::ZERO,
            letters: f32::INFINITY,
        }
    }

    /// Width and height of the value panel so far (px).
    pub fn panel_size(&self) -> [f32; 2] {
        self.size.into()
    }

    /// Title box at the top left and the value panel with `hud` at the bottom left, up to `share`
    /// of the width of `view`. The panel has room for each of the `reserved` sets of lines.
    fn paint(
        &mut self,
        painter: &egui::Painter,
        view: egui::Rect,
        hud: &[String],
        reserved: &[Vec<String>],
        share: f32,
    ) -> Vec<egui::Rect> {
        let width = (view.width() - 2.0 * MARGIN) * share;
        let inner = view.shrink(MARGIN);
        let mut texts = vec![(self.title.as_str(), FontId::proportional(42.0), TITLE_TEXT)];
        if !self.about.is_empty() {
            texts.push((self.about.as_str(), FontId::proportional(22.0), BODY_TEXT));
        }
        let texts = lay(painter, width, &texts);
        let top = card(
            painter,
            inner.left_top(),
            Align2::LEFT_TOP,
            texts,
            egui::Vec2::ZERO,
        );
        if hud.is_empty() {
            return vec![top];
        }
        let sets = || reserved.iter().map(Vec::as_slice).chain([hud]);
        self.letters = sets()
            .map(|set| hud_size(painter, set, width))
            .fold(self.letters, f32::min);
        let values = |set: &[String]| {
            let font = FontId::monospace(self.letters);
            let lines: Vec<_> = set
                .iter()
                .map(|line| (line.as_str(), font.clone(), HUD_TEXT))
                .collect();
            lay(painter, width, &lines)
        };
        self.size = sets().fold(self.size, |size, set| size.max(values(set).1));
        let corner = inner.left_bottom();
        let panel = card(painter, corner, Align2::LEFT_BOTTOM, values(hud), self.size);
        vec![top, panel]
    }
}

/// Light and ground scale of a whole run.
#[derive(Clone, Copy)]
pub struct Studio {
    /// Direction towards the key light.
    pub sun: Vec3,
    /// Width of a tile group of the ground (m).
    pub tile: f64,
}

impl Studio {
    /// Light and tiles set up for a run seen from `camera`.
    pub fn for_view(camera: &Camera) -> Self {
        Self {
            sun: studio::key_light(camera),
            tile: Floor::for_view(camera).tile,
        }
    }
}

/// A plain word with a pale outline, centred on a place in the scene; none where it would leave
/// the view.
fn tag(painter: &egui::Painter, view: egui::Rect, camera: &Camera, tag: &Tag) {
    let (at, depth) = camera.project(tag.place, view);
    let write = |color: Color32, shift: egui::Vec2| {
        let color = color.gamma_multiply(tag.strength);
        let line = painter.layout_no_wrap(tag.word.clone(), FontId::proportional(34.0), color);
        let area = egui::Rect::from_center_size(at, line.size());
        if depth > 0.2 && view.contains_rect(area.expand(4.0)) {
            painter.galley(area.min + shift, line, color);
        }
    };
    for k in 0..16 {
        write(
            tone::GROUND,
            4.0 * egui::Vec2::angled(TAU as f32 * k as f32 / 16.0),
        );
    }
    for k in 0..8 {
        write(
            tone::GROUND,
            2.0 * egui::Vec2::angled(TAU as f32 * k as f32 / 8.0),
        );
    }
    write(tone::INK, egui::Vec2::ZERO);
}

/// Paint one example frame: scene on the tiled floor of `setup`, caption and HUD. Returns the
/// title box and the value panel.
pub fn paint(
    ui: &mut egui::Ui,
    caption: &mut Caption,
    camera: &Camera,
    canvas: Canvas,
    time: f64,
    setup: Studio,
) -> Vec<egui::Rect> {
    let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::hover());
    let rect = response.rect;
    let (view, panels) = if canvas.panels.is_empty() {
        (rect, None)
    } else {
        let split = rect.left() + rect.width() * canvas.view_share();
        let (view, mut right) = rect.split_left_right_at_x(split);
        painter.rect_filled(right, 0.0, tone::SIDE);
        right.min.y += 24.0;
        right.max.y -= 56.0;
        right.max.x -= 24.0;
        (view, Some(right))
    };
    let floor = Floor {
        tile: canvas.tile.unwrap_or(setup.tile),
        origin: Vec3::ZERO,
        level: !canvas.relief,
        fog: canvas.fog,
    };
    studio::paint_grains(
        &painter,
        camera,
        canvas.zoom.unwrap_or(1.0),
        view,
        canvas.triangles,
        canvas.leaves,
        canvas.grains,
        setup.sun,
        Some(floor),
    );
    for word in &canvas.tags {
        tag(&painter, view, camera, word);
    }
    if let Some(area) = panels {
        let boxes = caption.paint(&painter, view, &canvas.hud, &canvas.reserved, 1.0);
        panel::paint(ui, &painter, &canvas.panels, area);
        painter.text(
            rect.right_bottom() + egui::vec2(-MARGIN, -18.0),
            Align2::RIGHT_BOTTOM,
            clock(time),
            FontId::monospace(20.0),
            tone::INK,
        );
        boxes
    } else {
        overlay(&painter, rect, caption, &canvas.hud, &canvas.reserved, time)
    }
}

fn clock(time: f64) -> String {
    format!("molla   t = {time:5.2} s")
}

/// Title box, value panel and clock over the picture `view`. Returns the box and the panel.
pub fn overlay(
    painter: &egui::Painter,
    view: egui::Rect,
    caption: &mut Caption,
    hud: &[String],
    reserved: &[Vec<String>],
    time: f64,
) -> Vec<egui::Rect> {
    let boxes = caption.paint(painter, view, hud, reserved, 0.72);
    let clock = clock(time);
    let line = [(clock.as_str(), FontId::monospace(20.0), BODY_TEXT)];
    let line = lay(painter, view.width(), &line);
    let corner = view.shrink(MARGIN).right_bottom();
    card(
        painter,
        corner,
        Align2::RIGHT_BOTTOM,
        line,
        egui::Vec2::ZERO,
    );
    boxes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titles_read_as_plain_words() {
        assert_eq!(plain_title("arm_ik"), "Arm tracing a figure eight");
        assert_eq!(plain_title("sand_impact_large"), "Balls into sand");
        assert_eq!(plain_title("sand_wheel"), "Sand wheel");
        assert_eq!(plain_title("lidar_yard"), "LiDAR yard");
    }

    #[test]
    fn long_huds_use_smaller_text() {
        assert_eq!(line_size(1), 23.0);
        assert_eq!(line_size(5), 23.0);
        assert_eq!(line_size(9), 17.0);
        assert_eq!(line_size(30), 16.0);
    }

    /// Value panels painted one after the other for `frames` of lines, with room for `reserved`.
    fn panels(frames: &[Vec<String>], reserved: &[Vec<String>]) -> Vec<(egui::Rect, f32)> {
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1920.0, 1080.0));
        let input = || egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        };
        let ctx = egui::Context::default();
        let mut caption = Caption::new("Title", "What it shows");
        let mut out = Vec::new();
        for hud in frames {
            let mut boxes = Vec::new();
            let _ = ctx.run_ui(input(), |ui| {
                boxes = caption.paint(ui.painter(), screen, hud, reserved, 0.72);
            });
            out.push((boxes[1], caption.letters));
        }
        out
    }

    fn lines(widths: &[usize]) -> Vec<String> {
        widths.iter().map(|n| "x".repeat(*n)).collect()
    }

    #[test]
    fn a_zero_has_no_minus_sign() {
        let mut canvas = Canvas::default();
        for (line, shown) in [
            ("roll   -0.0 deg", "roll    0.0 deg"),
            (
                "front   -0   +3  (-0.00 to -0.05)",
                "front    0   +3  ( 0.00 to -0.05)",
            ),
            (
                "drift 1.0e-05, 2-0, -10, - kg",
                "drift 1.0e-05, 2-0, -10, - kg",
            ),
        ] {
            canvas.text(line);
            assert_eq!(canvas.hud.last().unwrap(), shown);
        }
    }

    #[test]
    fn a_reading_is_as_wide_without_a_value_as_with_one() {
        assert_eq!(reading(Some(-1.25), 6, 1), "  -1.2");
        assert_eq!(reading(None, 6, 1), "     -");
    }

    #[test]
    fn the_value_panel_never_shrinks_and_its_letters_never_grow() {
        let frames: Vec<_> = [
            &[20, 30][..],
            &[45],
            &[12, 12, 12, 12],
            &[10],
            &[130, 20],
            &[30, 30, 30, 30, 30, 30, 30, 30],
            &[5],
        ]
        .map(lines)
        .into();
        let shown = panels(&frames, &[]);
        for pair in shown.windows(2) {
            let [(before, big), (after, small)] = [pair[0], pair[1]];
            assert!(after.width() >= before.width(), "{before:?} {after:?}");
            assert!(after.height() >= before.height(), "{before:?} {after:?}");
            assert_eq!(after.left_bottom(), before.left_bottom());
            assert!(small <= big, "{small} {big}");
        }
        let [first, longest, last] = [0, 4, 6].map(|i| shown[i]);
        assert!(longest.0.width() > first.0.width() && longest.1 < first.1);
        assert_eq!(last, shown[5]);
    }

    #[test]
    fn a_panel_with_reserved_lines_keeps_its_size_from_the_start() {
        let frames = [&[10][..], &[60, 20, 20], &[25, 40]].map(lines);
        let shown = panels(&frames, &[lines(&[60, 0, 0])]);
        assert!(shown.iter().all(|p| *p == shown[0]), "{shown:?}");
        assert_eq!(shown[0], panels(&frames[1..2], &[])[0]);
    }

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
