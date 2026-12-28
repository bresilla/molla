//! Stage 3: dominoes that grow from one to the next climb a staircase.

use super::kit::{Kit, free_box, stuff};
use crate::harness::prelude::*;

pub const COUNT: usize = 12;
/// Height of the first domino, and of each over the one before.
const FIRST: f64 = 0.10;
const GROWTH: f64 = 1.14;
/// Thickness of a domino and gap to the next one, over its height.
const THICK: f64 = 0.18;
const GAP: f64 = 0.42;
const WIDTH: f64 = 0.12;
const DENSITY: f64 = 600.0;
/// Height of a step.
const STEP: f64 = 0.02;

pub struct Stairs {
    pub tiles: Vec<BodyHandle>,
    /// Foot of the last domino on its far side, and its height.
    pub edge: Vec3,
    pub tallest: f64,
    /// Height of the step under every domino.
    pub floor: Vec<f64>,
}

/// Staircase to the right; the first domino's near side stands at `foot`.
pub fn add(kit: &mut Kit, world: &mut RigidWorld, foot: Vec3) -> Result<Stairs> {
    let stand = rigid::fixed(world, Transform::IDENTITY)?;
    let (mut tiles, mut at, mut height) = (Vec::with_capacity(COUNT), foot, FIRST);
    let mut edge = foot;
    let mut tallest = height;
    let mut floor = Vec::with_capacity(COUNT);
    for i in 0..COUNT {
        let thick = THICK * height;
        let end = i + 1 == COUNT;
        let pitch = if end {
            thick + 0.004
        } else {
            thick + GAP * height
        };
        let middle = at + Vec3::new(0.5 * pitch - 0.004, -0.015, 0.0);
        kit.block(
            world,
            stand,
            Transform::from_translation(middle),
            Vec3::new(0.5 * pitch, 0.015, 0.08),
            stuff(0.9, palette::GRAPHITE),
        )?;
        let half = 0.5 * Vec3::new(thick, height, WIDTH);
        let pose = Transform::from_translation(at + Vec3::new(half.x, half.y, 0.0));
        let mass = DENSITY * thick * height * WIDTH;
        let look = stuff(0.2, palette::SKY);
        tiles.push(free_box(kit, world, pose, half, mass, look)?);
        floor.push(at.y);
        edge = at + Vec3::X * thick;
        tallest = height;
        at += Vec3::new(pitch, STEP, 0.0);
        height *= GROWTH;
    }
    Ok(Stairs {
        tiles,
        edge,
        tallest,
        floor,
    })
}

impl Stairs {
    /// How far the fall has come, in dominoes; it grows without a jump while they lean over.
    pub fn front(&self, world: &RigidWorld) -> f64 {
        let leans = |body: &BodyHandle| {
            let pose = world.scene.body_pose(*body);
            pose.map_or(0.0, |p| (p.rotation * Vec3::Y).y.min(1.0).acos())
        };
        let share = |lean: f64| (lean / 0.8).min(1.0);
        self.tiles.iter().map(|t| share(leans(t))).sum()
    }

    /// Number of dominoes that lean by more than `angle`.
    pub fn fallen(&self, world: &RigidWorld, angle: f64) -> usize {
        let leans = |body: &&BodyHandle| {
            let pose = world.scene.body_pose(**body);
            pose.is_ok_and(|p| (p.rotation * Vec3::Y).y < angle.cos())
        };
        self.tiles.iter().filter(leans).count()
    }
}
