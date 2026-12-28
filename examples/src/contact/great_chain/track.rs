//! Stage 1: a marble runs down two rods, through a loop, and jumps.

use super::kit::{Kit, free_ball, stuff};
use crate::harness::prelude::*;
use std::f64::consts::TAU;

pub const RADIUS: f64 = 0.035;
const MASS: f64 = 0.3;
/// Rods: radius, and half the distance between them.
const ROD: f64 = 0.006;
const GAUGE: f64 = 0.022;
/// Radius of the marble's path in the loop, and of the bends before and after it.
pub const LOOP: f64 = 0.135;
/// Height over the lowest point at which a bar can hold the top of the loop.
pub const OVER: f64 = 2.0 * LOOP + 0.0476;
const BEND: f64 = 0.30;
/// Slope of the ramp and of the jump (rad).
const RAMP: f64 = 0.698;
const JUMP: f64 = 0.384;
/// Height of the start over the lowest point.
pub const DROP: f64 = 0.74;
/// How far the loop shifts sideways, so that its way out passes its way in.
pub const SHIFT: f64 = 0.115;
/// Straight pieces in the loop.
const PIECES: usize = 96;

pub struct Track {
    pub marble: BodyHandle,
    /// Where the marble leaves the rods, seen as its middle.
    pub end: Vec3,
    /// Lowest point of the marble's middle, below the middle of the loop.
    low: Vec3,
    /// Start and foot of the straight ramp, under the rods.
    ramp: [Vec3; 2],
    /// Largest angle of the loop the marble has passed (rad).
    pub passed: f64,
    /// Square of its speed at the top over the least that holds it on the rods.
    pub reserve: f64,
}

/// Way of the marble's middle, seen from the lowest point.
fn way(drop: f64) -> Vec<Vec3> {
    let arc = BEND * (1.0 - RAMP.cos());
    let long = (drop - arc) / RAMP.sin();
    let foot = Vec3::new(-0.03 - BEND * RAMP.sin(), arc, 0.0);
    let mut out = vec![foot + Vec3::new(-long * RAMP.cos(), long * RAMP.sin(), 0.0)];
    let bend = |angle: f64| {
        let count = (PIECES as f64 * angle / TAU * BEND / LOOP).ceil() as usize + 4;
        (0..=count).map(move |i| angle * i as f64 / count as f64)
    };
    let down: Vec<f64> = bend(RAMP).collect();
    for angle in down.into_iter().rev() {
        out.push(Vec3::new(
            -0.03 - BEND * angle.sin(),
            BEND * (1.0 - angle.cos()),
            0.0,
        ));
    }
    for i in 0..=PIECES {
        let part = i as f64 / PIECES as f64;
        let (sin, cos) = (TAU * part).sin_cos();
        out.push(Vec3::new(
            LOOP * sin,
            LOOP * (1.0 - cos),
            SHIFT * (part - sin / TAU),
        ));
    }
    for angle in bend(JUMP) {
        out.push(Vec3::new(
            0.05 + BEND * angle.sin(),
            BEND * (1.0 - angle.cos()),
            SHIFT,
        ));
    }
    out
}

impl Track {
    /// Track whose loop has its lowest point at `low`; the marble starts `drop` above it.
    pub fn add(kit: &mut Kit, world: &mut RigidWorld, low: Vec3, drop: f64) -> Result<Self> {
        let way = way(drop);
        let track = rigid::fixed(world, Transform::from_translation(low))?;
        let deep = ((RADIUS + ROD).powi(2) - GAUGE * GAUGE).sqrt();
        let below: Vec<Vec3> = (0..way.len())
            .map(|i| {
                let along = way[(i + 1).min(way.len() - 1)] - way[i.saturating_sub(1)];
                way[i] + along.with_z(0.0).normalize().cross(Vec3::Z) * deep
            })
            .collect();
        for side in [-GAUGE, GAUGE] {
            let points = below.iter().map(|&p| p + Vec3::Z * side).collect();
            kit.rod(world, track, points, ROD, stuff(0.5, palette::CORAL))?;
        }
        let start = low + way[0] + (way[1] - way[0]).normalize() * 0.05;
        let look = stuff(0.5, palette::AMBER);
        Ok(Self {
            marble: free_ball(kit, world, start, RADIUS, MASS, look)?,
            end: low + way[way.len() - 1],
            low,
            ramp: [below[0], below[1]].map(|p| low + p),
            passed: 0.0,
            reserve: f64::INFINITY,
        })
    }

    /// Point on which the rods of the ramp can rest, `part` of the way down.
    pub fn under(&self, part: f64) -> Vec3 {
        self.ramp[0].lerp(self.ramp[1], part) - Vec3::Y * 0.017
    }

    /// Follows the marble through the loop.
    pub fn follow(&mut self, world: &RigidWorld) -> Result<()> {
        let pose = world.scene.body_pose(self.marble)?;
        let from = pose.position - self.low - Vec3::Y * LOOP;
        if from.x.abs() < LOOP + 0.02 && from.y.abs() < LOOP + 0.02 {
            let angle = from.x.atan2(-from.y).rem_euclid(TAU);
            if angle < self.passed + 1.0 {
                self.passed = self.passed.max(angle);
            }
            if from.y > 0.9 * LOOP {
                let speed = world
                    .scene
                    .body_velocity(self.marble)?
                    .linear
                    .length_squared();
                self.reserve = self.reserve.min(speed / (9.81 * LOOP));
            }
        }
        Ok(())
    }
}
