//! Stage 4: a seesaw throws the ball in its cup when something falls on its other end.

use super::kit::{Kit, free_ball, hinge, stuff};
use crate::harness::prelude::*;

const MASS: f64 = 0.2;
/// Lengths from the pivot to the struck end and to the cup's far side.
const SHORT: f64 = 0.20;
const LONG: f64 = 0.55;
/// How far the cup hangs down at the start, and how far the board turns (rad). A bar stops
/// it while the cup is still low, so the ball flies up and to the right.
pub const LEAN: f64 = 0.908;
pub const TURN: f64 = 0.384;
pub const BALL: f64 = 0.035;
const BALL_MASS: f64 = 0.12;

pub struct Seesaw {
    pub board: BodyHandle,
    pub ball: BodyHandle,
    pub stop: BodyHandle,
}

/// Radius of the padded bar that stops the short arm, and its distance from the pivot.
const PAD: f64 = 0.014;
const PAD_AT: f64 = 0.15;

/// Middle of the bar that stops the short arm once the board has turned by [`TURN`].
pub fn stop(pivot: Vec3) -> Vec3 {
    let turned = Quat::from_rotation_z(TURN - LEAN);
    pivot + turned * Vec3::new(-PAD_AT, -0.01 - PAD, 0.0)
}

/// Pivot for a domino `tallest` high that topples about `edge`.
pub fn pivot(edge: Vec3, tallest: f64) -> Vec3 {
    edge + Vec3::new(
        tallest - 0.07 + SHORT * LEAN.cos(),
        -0.08 - SHORT * LEAN.sin(),
        0.0,
    )
}

pub fn add(kit: &mut Kit, world: &mut RigidWorld, pivot: Vec3) -> Result<Seesaw> {
    let (half, middle) = (0.5 * (SHORT + LONG), 0.5 * (LONG - SHORT));
    let across = MASS * (half * half / 3.0 + middle * middle);
    let pose = Transform::from_translation(pivot);
    let board = rigid::body(world, pose, MASS, Vec3::splat(across))?;
    let turned = Transform::from_rotation(Quat::from_rotation_z(-LEAN));
    let look = stuff(0.3, palette::VIOLET);
    let mut part = |x: f64, y: f64, z: f64, half: [f64; 3]| {
        let at = turned.compose(&Transform::from_translation(Vec3::new(x, y, z)));
        kit.block(world, board, at, Vec3::from_array(half), look)
    };
    part(middle, 0.0, 0.0, [half, 0.01, 0.05])?;
    part(LONG - 0.005, 0.03, 0.0, [0.005, 0.025, 0.05])?;
    part(LONG - 0.085, 0.02, 0.0, [0.005, 0.012, 0.05])?;
    for side in [-0.045, 0.045] {
        part(LONG - 0.045, 0.02, side, [0.045, 0.015, 0.005])?;
    }
    kit.weigh(world, board, MASS)?;
    hinge(world, board, pivot, Some([0.0, TURN + 0.2]))?;
    let seat =
        pose.compose(&turned)
            .transform_point(Vec3::new(LONG - 0.01 - BALL, 0.01 + BALL, 0.0));
    let ball = free_ball(
        kit,
        world,
        seat,
        BALL,
        BALL_MASS,
        stuff(0.5, palette::AMBER),
    )?;
    let pad = rigid::fixed(world, Transform::from_translation(stop(pivot)))?;
    let bar = vec![Vec3::Z * -0.06, Vec3::Z * 0.06];
    kit.rod(world, pad, bar, PAD, stuff(0.6, palette::CORAL))?;
    let stand = rigid::fixed(world, pose)?;
    kit.show(
        stand,
        vec![Vec3::Z * -0.07, Vec3::Z * 0.07],
        0.012,
        palette::STEEL,
    );
    kit.bears(&[board]);
    Ok(Seesaw {
        board,
        ball,
        stop: pad,
    })
}
