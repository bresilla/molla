//! Grass: flat blades clamped at the foot that bend over their flat side.
//!
//! A blade is a tapering strip whose slope grows from foot to tip; the wind adds one bending
//! shape to its shape at rest. Over its edge it is taken as rigid. Around every simulated blade
//! stand several drawn ones with their own place, size and direction that bend as it does.

use crate::harness::prelude::*;
use crate::render::draw::{Camera, Surface, Triangle};
use molla_wind::Wind;
use std::f64::consts::TAU;

/// Pieces of a blade from foot to tip.
const PIECES: usize = 7;
/// Pieces of a drawn blade up to a distance from the eye (m), and beyond the last one.
const DRAWN: [(f64, usize); 2] = [(3.5, 7), (7.0, 5)];
const FAR_PIECES: usize = 4;
/// Mass over area of a leaf (kg/m²) and drag coefficient across it.
const SHEET: f64 = 0.2;
const DRAG: f64 = 1.2;
const DENSITY: f64 = 1.225;
const DAMPING: f64 = 0.12;
const GRAVITY: f64 = 9.81;
/// Drawn blades for each simulated one, and how far they stand from it (m).
const COPIES: usize = 10;
const SPREAD: f64 = 0.12;
/// Distance from the eye beyond which blades are fewer and wider in the same proportion (m).
const NEAR: f64 = 8.0;
/// Bending of the tip at which a blade has its other colour (rad).
pub const FULL: f64 = 0.9;
/// Material that lets sunlight through from behind.
const LEAF: f32 = 6.5;

/// Shape of a blade at rest.
#[derive(Clone, Copy)]
struct Shape {
    foot: Vec3,
    length: f64,
    /// Width at the foot (m).
    width: f64,
    /// Level direction the flat side faces.
    face: Vec3,
    /// Slope from the vertical at the foot, and what it grows by up to the tip (rad).
    root: f64,
    nod: f64,
    /// Turn of the flat side about the blade from foot to tip (rad).
    twist: f64,
    /// 0 deep to 1 fresh green.
    shade: f64,
}

struct Blade {
    shape: Shape,
    /// Own swing (rad/s).
    swing: f64,
    /// Bending inertia at rest over the drag width, and the pull of gravity at rest.
    inertia: f64,
    weight: f64,
    /// Slope the wind adds at the tip (rad) and its rate.
    bend: f64,
    rate: f64,
}

pub struct Grass {
    blades: Vec<Blade>,
    /// Simulated blade and own shape of every drawn one.
    drawn: Vec<(usize, Shape)>,
}

/// Repeatable random numbers.
struct Dice(u64);

impl Dice {
    fn between(&mut self, low: f64, high: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        low + (high - low) * ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn level(&mut self) -> Vec3 {
        let angle = self.between(0.0, TAU);
        Vec3::new(angle.cos(), 0.0, angle.sin())
    }
}

/// Part of the added slope reached at `s` from foot 0 to tip 1: a cantilever under even load.
fn bending(s: f64) -> f64 {
    1.0 - (1.0 - s).powi(3)
}

/// Part of the width left at `s`.
fn taper(s: f64) -> f64 {
    (1.0 - s * s * s).max(0.0) * (1.0 - 0.25 * s)
}

fn eye(view: &Camera) -> [Vec3; 3] {
    let forward = Vec3::new(
        view.yaw.sin() * view.pitch.cos(),
        view.pitch.sin(),
        view.yaw.cos() * view.pitch.cos(),
    );
    let right = Vec3::Y.cross(forward).normalize();
    [view.target + forward * view.distance, -forward, right]
}

impl Shape {
    fn slope(&self, s: f64, bend: f64) -> f64 {
        self.root + self.nod * s.powf(1.4) + bend * bending(s)
    }

    /// Bending inertia, driving force of the air and pull of gravity at `bend`, over the width
    /// at the foot.
    fn loads(&self, bend: f64, rate: f64, air: Vec3) -> [f64; 3] {
        let ds = 1.0 / PIECES as f64;
        let step = self.length * ds;
        let (along, level) = (air.dot(self.face), air.y);
        let (mut x, mut y) = (0.0, 0.0);
        let mut sums = [0.0; 3];
        for i in 0..PIECES {
            let s = (i as f64 + 0.5) * ds;
            let (sin, cos) = self.slope(s, bend).sin_cos();
            // Way of this piece for a unit of bending, and across its flat side.
            let g = bending(s) * step;
            let (px, py) = (x + 0.5 * g * cos, y - 0.5 * g * sin);
            let across = px * cos - py * sin;
            let part = taper(s) * step;
            let flow = along * cos - level * sin - rate * across;
            sums[0] += SHEET * part * (px * px + py * py);
            sums[1] += 0.5 * DENSITY * DRAG * part * flow * flow.abs() * across;
            sums[2] -= SHEET * part * GRAVITY * py;
            x += g * cos;
            y -= g * sin;
        }
        sums
    }

    /// Strip of the blade, dark at the foot and turning golden towards a bent tip.
    fn draw(&self, bend: f64, pieces: usize, eye: Vec3, triangles: &mut Vec<Triangle>) {
        let step = self.length / pieces as f64;
        let edge = Vec3::Y.cross(self.face);
        let mut at = self.foot;
        let row = |i: usize, at: Vec3| {
            let s = i as f64 / pieces as f64;
            let (sin, cos) = self.slope(s, bend).sin_cos();
            let normal = self.face * cos - Vec3::Y * sin;
            let (turn, lie) = (self.twist * s).sin_cos();
            let side = edge * lie + normal * turn;
            let normal = normal * lie - edge * turn;
            let half = side * (0.5 * self.width * taper(s));
            // Normals leaning outwards make the flat strip look slightly round.
            let normals = [normal - side * 0.45, normal + side * 0.45];
            ([at - half, at + half], normals.map(Vec3::normalize))
        };
        let mut last = row(0, at);
        for i in 0..pieces {
            let middle = (i as f64 + 0.5) / pieces as f64;
            let (sin, cos) = self.slope(middle, bend).sin_cos();
            at += (Vec3::Y * cos + self.face * sin) * step;
            let next = row(i + 1, at);
            let colour = tint(self.shade, middle, bend);
            let ([a, b], [na, nb]) = last;
            let ([c, d], [nc, nd]) = next;
            let mut push = |p: [Vec3; 3], n: [Vec3; 3]| {
                let front = (p[1] - p[0]).cross(p[2] - p[0]).dot(eye - p[0]) > 0.0;
                let toward = if (n[0] + n[1] + n[2]).dot(eye - p[0]) > 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let order = if front { [0, 1, 2] } else { [0, 2, 1] };
                triangles.push(Triangle {
                    p: order.map(|k| p[k]),
                    color: colour,
                    material: LEAF,
                    surface: Some(Surface {
                        normals: order.map(|k| n[k] * toward),
                        uv: [[0.0; 2]; 3],
                    }),
                });
            };
            push([a, b, c], [na, nb, nc]);
            if i + 1 < pieces {
                push([b, d, c], [nb, nd, nc]);
            }
            last = next;
        }
    }
}

/// Colour of a blade of `shade` at `s` along it when its tip is bent by `bend` (rad).
fn tint(shade: f64, s: f64, bend: f64) -> Color32 {
    let deep = Color32::from_rgb(34, 118, 38);
    let fresh = Color32::from_rgb(122, 196, 58);
    let gold = Color32::from_rgb(255, 206, 60);
    let shadow = Color32::from_rgb(18, 58, 24);
    let green = palette::mix(deep, fresh, (0.75 * shade + 0.35 * s).min(1.0));
    let green = palette::mix(shadow, green, (0.25 + 1.6 * s).min(1.0));
    let part = ((bend.abs() / FULL - 0.25) / 0.6).clamp(0.0, 1.0);
    palette::mix(green, gold, (1.3 * s).min(1.0) * 0.9 * part)
}

/// Colour near the tip of a middling blade bent by `bend` (rad).
pub fn colour(bend: f64) -> Color32 {
    tint(0.5, 0.95, bend)
}

impl Grass {
    /// `count` simulated blades of about `length` in the part of the ground between `x` and
    /// between `z` that one of `views` shows; one of that length swings at `swing` (Hz).
    pub fn new(
        views: &[Camera],
        x: [f64; 2],
        z: [f64; 2],
        count: usize,
        length: f64,
        swing: f64,
    ) -> Self {
        let eyes: Vec<_> = views.iter().map(eye).collect();
        let mut dice = Dice(11);
        let (mut blades, mut drawn) = (Vec::new(), Vec::new());
        let mut tuft = (Vec3::ZERO, 0);
        while blades.len() < count {
            // Three in ten blades stand in tufts and lean outwards.
            let mut foot = Vec3::new(dice.between(x[0], x[1]), 0.0, dice.between(z[0], z[1]));
            let mut face = dice.level();
            let mut size = dice.between(0.7, 1.3);
            let mut nod = dice.between(0.25, 1.1);
            if tuft.1 > 0 {
                tuft.1 -= 1;
                face = dice.level();
                foot = tuft.0 + face * dice.between(0.01, 0.06);
                (size, nod) = (dice.between(1.0, 1.45), dice.between(0.6, 1.3));
            } else if dice.between(0.0, 1.0) < 0.05 {
                tuft = (foot, 8);
            }
            let (mut depth, mut hidden) = (f64::INFINITY, true);
            for [eye, ahead, right] in &eyes {
                let way = foot - *eye;
                let far = way.dot(*ahead);
                if far > 0.5 {
                    depth = depth.min(far);
                    hidden &= way.dot(*right).abs() > 0.49 * far + 0.3;
                }
            }
            let wide = (depth / NEAR).max(1.0);
            // Close to the eye they stand twice as dense.
            let keep = if depth < 5.0 { 1.0 } else { 0.5 } / wide;
            if hidden || dice.between(0.0, 1.0) > keep {
                continue;
            }
            let shape = Shape {
                foot,
                length: length * size,
                width: 0.006,
                face,
                root: dice.between(-0.08, 0.22),
                nod,
                twist: 0.0,
                shade: 0.5,
            };
            let [inertia, _, weight] = shape.loads(0.0, 0.0, Vec3::ZERO);
            // A strip of one thickness swings slower with the square of its length.
            let swing = TAU * swing * dice.between(0.85, 1.15) / (size * size);
            for _ in 0..COPIES {
                let turn = Quat::from_rotation_y(dice.between(-0.6, 0.6));
                let place = dice.level() * (SPREAD * wide * dice.between(0.0, 1.0).sqrt());
                let copy = Shape {
                    foot: foot + place,
                    length: shape.length * dice.between(0.75, 1.15),
                    width: wide * dice.between(0.0045, 0.0085),
                    face: turn * face,
                    root: shape.root + dice.between(-0.1, 0.1),
                    nod: nod * dice.between(0.7, 1.3),
                    twist: dice.between(-0.7, 0.7),
                    shade: dice.between(0.0, 1.0),
                };
                drawn.push((blades.len(), copy));
            }
            blades.push(Blade {
                shape,
                swing,
                inertia,
                weight,
                bend: 0.0,
                rate: 0.0,
            });
        }
        Self { blades, drawn }
    }

    pub fn advance(&mut self, wind: &Wind, time: f64, dt: f64) {
        for blade in &mut self.blades {
            let shape = &blade.shape;
            let lean = shape.slope(0.5, blade.bend);
            let middle = (Vec3::Y * lean.cos() + shape.face * lean.sin()) * (0.6 * shape.length);
            let air = wind.at(shape.foot + middle, time);
            let [inertia, push, weight] = shape.loads(blade.bend, blade.rate, air);
            let spring = blade.inertia * blade.swing * blade.swing;
            let damping = 2.0 * DAMPING * blade.swing * blade.inertia;
            let force = push + weight - blade.weight - spring * blade.bend;
            blade.rate =
                (blade.rate * inertia + force * dt) / (inertia + damping * dt + spring * dt * dt);
            blade.bend += blade.rate * dt;
        }
    }

    pub fn is_finite(&self) -> bool {
        self.blades.iter().all(|b| b.bend.is_finite())
    }

    /// Largest slope the wind adds at a tip now (rad).
    pub fn lean(&self) -> f64 {
        self.blades.iter().map(|b| b.bend.abs()).fold(0.0, f64::max)
    }

    /// Draw the blades in and around the picture as `view` sees them.
    pub fn draw(&self, canvas: &mut Canvas, view: &Camera) {
        let [eye, ahead, right] = eye(view);
        let triangles = &mut canvas.triangles;
        for (parent, shape) in &self.drawn {
            let way = shape.foot - eye;
            let far = way.dot(ahead);
            if far < -0.5 || way.dot(right).abs() > 0.49 * far.max(0.0) + 1.0 {
                continue;
            }
            let pieces = DRAWN.iter().find(|(reach, _)| far < *reach);
            let pieces = pieces.map_or(FAR_PIECES, |(_, pieces)| *pieces);
            shape.draw(self.blades[*parent].bend, pieces, eye, triangles);
        }
    }
}
