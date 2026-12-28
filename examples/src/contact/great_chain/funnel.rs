//! Funnel over the cup of stage 6: it catches a ball that comes a little early or late. A tray leads
//! a ball that falls short into it.

use super::kit::{Kit, stuff};
use crate::harness::prelude::*;

/// Half widths of the upper and lower opening, and height between them.
const WIDE: f64 = 0.13;
const NARROW: f64 = 0.046;
pub const TALL: f64 = 0.11;
const THIN: f64 = 0.003;
/// Tray: where it begins and ends, seen from the funnel's middle, its slope (rad) and its rim.
const TRAY: [f64; 2] = [-0.37, -0.09];
const SLOPE: f64 = 0.22;
const RIM: f64 = 0.04;

/// Funnel whose lower opening is at `foot`; its colliders stand still.
pub fn add(kit: &mut Kit, world: &mut RigidWorld, foot: Vec3) -> Result<BodyHandle> {
    let body = rigid::fixed(world, Transform::from_translation(foot))?;
    let amber = stuff(0.15, palette::AMBER);
    let steep = (WIDE - NARROW) / TALL;
    let lean = steep.atan();
    // The wall on the tray's side ends at this height, where the tray comes in.
    let meets = (-TRAY[1] - NARROW) / steep;
    for k in 0..4 {
        let round = Quat::from_rotation_y(0.5 * std::f64::consts::PI * f64::from(k));
        let tall = if k == 2 { meets } else { TALL };
        let half = Vec3::new(THIN, 0.5 * tall / lean.cos(), WIDE);
        let out = Vec3::new(NARROW + 0.5 * tall * steep + THIN, 0.5 * tall, 0.0);
        let pose = Transform::new(round * out, round * Quat::from_rotation_z(-lean));
        kit.block(world, body, pose, half, amber)?;
    }
    let turn = Quat::from_rotation_z(-SLOPE);
    let run = TRAY[1] - TRAY[0];
    let long = 0.5 * run / SLOPE.cos();
    let middle = Vec3::new(
        0.5 * (TRAY[0] + TRAY[1]),
        meets + 0.5 * run * SLOPE.tan(),
        0.0,
    );
    let mut plate = |at: Vec3, half: Vec3| {
        let pose = Transform::new(middle + turn * at, turn);
        kit.block(world, body, pose, half, amber)
    };
    plate(Vec3::Y * -THIN, Vec3::new(long, THIN, WIDE))?;
    for side in [-1.0, 1.0] {
        let at = Vec3::new(0.0, 0.5 * RIM - THIN, side * (WIDE + THIN));
        plate(at, Vec3::new(long, 0.5 * RIM + THIN, THIN))?;
    }
    let stand = rigid::fixed(world, Transform::IDENTITY)?;
    for (x, top) in [(0.0, TALL), (middle.x, middle.y)] {
        let top = foot + Vec3::new(x, top, -WIDE - 0.02);
        let steel = stuff(0.5, palette::STEEL);
        kit.rod(world, stand, vec![top.with_y(0.0), top], 0.01, steel)?;
    }
    Ok(body)
}
