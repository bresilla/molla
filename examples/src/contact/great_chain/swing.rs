//! Stage 2: five balls on strings pass on a hit from the first to the last.

use super::kit::{self, Kit, Stuff, free_ball, hinge};
use crate::harness::prelude::*;

pub const COUNT: usize = 5;
pub const RADIUS: f64 = 0.045;
const MASS: f64 = 0.4;
pub const STRING: f64 = 0.42;
/// Gap between two balls: far enough apart, one hit has passed before the next one begins.
const GAP: f64 = 0.004;
const BOUNCE: f64 = 0.95;
const PITCH: f64 = 2.0 * RADIUS + GAP;

pub struct Swing {
    pub balls: Vec<BodyHandle>,
}

/// Middle of the last ball if the first one hangs at `first`.
pub fn last(first: Vec3) -> Vec3 {
    first + Vec3::X * (PITCH * (COUNT - 1) as f64)
}

/// Balls in a row along X, the first one hanging at `first`.
pub fn add(kit: &mut Kit, world: &mut RigidWorld, first: Vec3) -> Result<Swing> {
    let steel = Stuff {
        friction: 0.0,
        bounce: (BOUNCE * kit::share("BOUNCE")).min(1.0),
        color: palette::TEAL,
    };
    let mut balls = Vec::with_capacity(COUNT);
    for i in 0..COUNT {
        let at = first + Vec3::X * (PITCH * i as f64);
        let ball = free_ball(kit, world, at, RADIUS, MASS, steel)?;
        hinge(world, ball, at + Vec3::Y * STRING, None)?;
        for side in [-0.06, 0.06] {
            let string = vec![Vec3::ZERO, Vec3::new(0.0, STRING, side)];
            kit.show(ball, string, 0.002, palette::GRAPHITE);
        }
        balls.push(ball);
    }
    let frame = rigid::fixed(world, Transform::from_translation(first))?;
    for side in [-0.06, 0.06] {
        let bar = [-0.07, PITCH * (COUNT - 1) as f64 + 0.07];
        let points = bar.map(|x| Vec3::new(x, STRING, side)).to_vec();
        kit.show(frame, points, 0.008, palette::STEEL);
        kit.bears(&balls);
    }
    Ok(Swing { balls })
}
