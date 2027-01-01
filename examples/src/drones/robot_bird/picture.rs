//! Picture of the bird and its basin. Nothing here acts on the motion.

use super::bird::{self, Bird, LEADING_EDGE, REACH, SHOULDER, TAIL_CHORD, TAIL_SPAN};
use crate::harness::prelude::*;
use crate::harness::water::{FOAM, WATER};
use molla_solvers::devices::ImmersedReading;

/// Grid of one wing's cloth along the span and the chord.
const CLOTH: [usize; 2] = [10, 5];
/// Share of the chord that the cloth billows under a load of this many newtons per wing strip.
const BILLOW: f64 = 0.09;
const FULL_LOAD: f64 = 0.4;

impl Bird {
    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let Ok(body) = self.pose(world) else {
            return;
        };
        let at = |x: f64, y: f64, z: f64| body.transform_point(Vec3::new(x, y, z));
        canvas.capsule(
            at(0.11, 0.0, 0.0),
            at(-0.03, 0.0, 0.0),
            0.022,
            palette::CORAL,
        );
        canvas.capsule(
            at(-0.03, 0.0, 0.0),
            at(-0.13, 0.0, 0.0),
            0.008,
            palette::GRAPHITE,
        );
        canvas.ball(at(0.125, 0.0, 0.0), 0.016, palette::GRAPHITE);
        for wing in &self.wings {
            self.draw_wing(world, canvas, body, wing);
        }
        for fin in &self.tail {
            let Ok(plate) = world.scene.body_pose(fin.plate) else {
                continue;
            };
            let edge = 0.25 * TAIL_SPAN * fin.side;
            let corner = |x: f64, z: f64| plate.transform_point(Vec3::new(x, 0.0, z));
            let (inner, outer) = (-edge, edge);
            let points = [
                corner(0.0, inner),
                corner(-0.3 * TAIL_CHORD, outer),
                corner(-TAIL_CHORD, outer),
                corner(-0.8 * TAIL_CHORD, inner),
            ];
            canvas.surface(&points, &[[0, 1, 2], [0, 2, 3]], palette::AMBER);
        }
    }

    /// Cloth between the spar and the hull: twisted with the strips, more toward the tip.
    fn draw_wing(
        &self,
        world: &RigidWorld,
        canvas: &mut Canvas,
        body: Transform,
        wing: &bird::Wing,
    ) {
        let (Ok(arm), Ok(twist)) = (
            world.scene.body_pose(wing.arm),
            self.angle(world, wing.twist),
        ) else {
            return;
        };
        let bulge: Vec<f64> = wing
            .strips
            .iter()
            .filter_map(|id| world.devices.immersed.strip(*id))
            .map(|(_, r)| (arm.rotation.conjugate() * r.force).y / FULL_LOAD)
            .map(|load| BILLOW * load.tanh())
            .collect();
        let [along, across] = CLOTH;
        let mut points = Vec::new();
        for i in 0..=along {
            let share = i as f64 / along as f64;
            let chord = bird::chord(share);
            let strip = ((share * bulge.len() as f64) as usize).min(bulge.len() - 1);
            let turn = Quat::from_rotation_z(twist * (1.2 * share).min(1.0));
            for j in 0..=across {
                let back = j as f64 / across as f64;
                let camber = 4.0 * back * (1.0 - back) * bulge[strip] * chord;
                let local = turn * Vec3::new(-back * chord, camber, 0.0);
                points.push(arm.transform_point(local + Vec3::Z * share * REACH * wing.side));
            }
        }
        let mut triangles = Vec::new();
        for i in 0..along {
            for j in 0..across {
                let a = i * (across + 1) + j;
                let b = a + across + 1;
                triangles.extend([[a, b, a + 1], [a + 1, b, b + 1]]);
            }
        }
        canvas.surface(&points, &triangles, palette::AMBER);
        let root = body.transform_point(Vec3::new(LEADING_EDGE, 0.01, 0.0));
        let tip = arm.transform_point(Vec3::Z * REACH * wing.side);
        canvas.capsule(root, tip, 0.004, palette::GRAPHITE);
        let shoulder = Vec3::new(LEADING_EDGE, 0.01, SHOULDER * wing.side);
        canvas.ball(body.transform_point(shoulder), 0.009, palette::STEEL);
    }
}

/// A basin of water cut open in front: bottom, back and ends, with lines where the surface is.
pub fn basin(canvas: &mut Canvas, ends: [f64; 2], half: f64, level: f64) {
    let [a, b] = ends;
    let wall = 0.03;
    let middle = 0.5 * (a + b);
    let box_at = |canvas: &mut Canvas, at: Vec3, size: Vec3, colour| {
        canvas.cuboid(Transform::from_translation(at), size * 0.5, colour);
    };
    let (length, deep) = (b - a, palette::mix(WATER, FOAM, 0.35));
    let pale = palette::mix(WATER, FOAM, 0.55);
    canvas.ground(|canvas| {
        let bottom = Vec3::new(length, wall, 2.0 * half);
        box_at(canvas, Vec3::new(middle, 0.5 * wall, 0.0), bottom, deep);
        let back = Vec3::new(length, level, wall);
        box_at(canvas, Vec3::new(middle, 0.5 * level, -half), back, pale);
        for x in [a, b] {
            let end = Vec3::new(wall, level, 2.0 * half);
            box_at(canvas, Vec3::new(x, 0.5 * level, 0.0), end, deep);
        }
        for k in 0..=6 {
            let z = half * (k as f64 / 3.0 - 1.0);
            let radius = if k % 6 == 0 { 0.008 } else { 0.003 };
            canvas.rod(
                Vec3::new(a, level, z),
                Vec3::new(b, level, z),
                radius,
                6,
                WATER,
            );
        }
    });
}

struct Drop {
    at: Vec3,
    velocity: Vec3,
    size: f64,
}

/// Drops thrown up where a part crosses the surface fast, for the picture only.
#[derive(Default)]
pub struct Splash {
    drops: Vec<Drop>,
    count: u64,
}

const MOST_DROPS: usize = 500;
const LEAST_SPEED: f64 = 1.2;

impl Splash {
    /// Adds drops for a part at `at` moving with `velocity`, then none until it crosses again.
    pub fn touch(&mut self, at: Vec3, velocity: Vec3, reading: ImmersedReading, level: f64) {
        let speed = velocity.length();
        if !(0.05..0.95).contains(&reading.wet) || speed < LEAST_SPEED {
            return;
        }
        for _ in 0..(speed as usize).min(4) {
            self.count += 1;
            let spread = |k: f64| (self.count as f64 * k).fract() - 0.5;
            let up = (0.3 + 0.35 * (spread(0.618_034) + 0.5)) * speed;
            self.drops.push(Drop {
                at: at.with_y(level),
                velocity: Vec3::new(
                    0.25 * velocity.x + 0.5 * speed * spread(0.754_878),
                    up.min(3.5),
                    0.25 * velocity.z + 0.5 * speed * spread(0.569_84),
                ),
                size: 0.005 + 0.008 * (spread(0.445_042) + 0.5),
            });
        }
        let extra = self.drops.len().saturating_sub(MOST_DROPS);
        self.drops.drain(..extra);
    }

    pub fn step(&mut self, dt: f64, level: f64) {
        for drop in &mut self.drops {
            drop.velocity.y -= 9.81 * dt;
            drop.at += drop.velocity * dt;
        }
        self.drops.retain(|d| d.at.y >= level);
    }

    pub fn draw(&self, canvas: &mut Canvas) {
        for drop in &self.drops {
            canvas.dot(drop.at, drop.size, palette::mix(WATER, FOAM, 0.45));
        }
    }
}
