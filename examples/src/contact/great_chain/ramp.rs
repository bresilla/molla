//! Slope with the car of the next stage in the lead's sizes, for tests: the car leans on the bolt.

use super::{lamp, tried};
use crate::harness::prelude::*;
use molla_sim::runtime::ColliderDesc;

pub struct Ramp {
    pub car: BodyHandle,
    start: Vec3,
}

const CAR: Vec3 = Vec3::new(0.07, 0.012, 0.035);
const WHEEL: f64 = 0.022;

pub fn add_ramp(world: &mut RigidWorld) -> Result<Ramp> {
    let (slope, foot, long, wide) = (0.436_f64, Vec3::new(10.15, 0.012, 1.0), 1.2, 0.07);
    let (sin, cos) = slope.sin_cos();
    let on =
        |up: f64, over: f64| foot + Vec3::new(-cos * up + sin * over, sin * up + cos * over, 0.0);
    let turn = Quat::from_rotation_z(-slope);
    let (ends, half) = lamp::slot(slope, 0.01);
    let (slot, side) = ((foot.x - 9.3) / cos, 0.5 * (wide - half));
    let [low, high] = ends.map(|end| slot + end);
    let mut planks = Vec::new();
    for (from, to, z, half) in [
        (0.0, low, 0.0, wide),
        (high, long, 0.0, wide),
        (low, high, wide - side, side),
        (low, high, side - wide, side),
    ] {
        let pose = Transform::new(on(0.5 * (from + to), -0.005) + Vec3::Z * z, turn);
        planks.push((pose, Vec3::new(0.5 * (to - from), 0.005, half)));
    }
    let level = foot + Vec3::new(0.7, -0.006, 0.0);
    planks.push((
        Transform::from_translation(level),
        Vec3::new(0.7, 0.006, wide),
    ));
    for &(pose, half_extents) in &planks {
        let plank = rigid::fixed(world, pose)?;
        let shape = ColliderGeometry::Cuboid { half_extents };
        rigid::collider(world, plank, shape, tried("ramp grip", 0.6), 0.0)?;
    }
    let start = slot + 0.006 / cos + 0.004 + CAR.x;
    let pose = Transform::new(on(start, WHEEL + 0.018), turn);
    let car = rigid::body(world, pose, 0.46, rigid::box_inertia(0.46, CAR))?;
    let shape = ColliderGeometry::Cuboid { half_extents: CAR };
    rigid::collider(world, car, shape, tried("bolt friction", 0.3), 0.0)?;
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: BUMPER,
    });
    desc.parent = Some(car);
    desc.pose = Transform::from_translation(BUMPER_AT);
    desc.friction = tried("bolt friction", 0.3);
    world.scene.insert_collider(desc)?;
    for x in [-0.045, 0.045] {
        for z in [-0.045, 0.045] {
            let at = on(start - x, WHEEL + 2e-4) + Vec3::Z * z;
            let inertia = rigid::ball_inertia(0.01, WHEEL);
            let wheel = rigid::body(world, Transform::from_translation(at), 0.01, inertia)?;
            rigid::collider(
                world,
                wheel,
                ColliderGeometry::Ball { radius: WHEEL },
                tried("ramp grip", 0.6),
                0.0,
            )?;
            rigid::joint(world, Some(car), wheel, JointType::Revolute, at, Vec3::Z)?;
        }
    }
    Ok(Ramp {
        car,
        start: pose.position,
    })
}

/// The car leans on the bolt with this plate.
const BUMPER: Vec3 = Vec3::new(0.004, 0.016, 0.02);
const BUMPER_AT: Vec3 = Vec3::new(0.066, -0.018, 0.0);

impl Ramp {
    /// Way of the car along X, m.
    pub fn rolled(&self, world: &RigidWorld) -> f64 {
        world.scene.body_pose(self.car).unwrap().position.x - self.start.x
    }

    /// Force with which the car leans on the bolt, N.
    pub fn leans(&self, world: &RigidWorld, bolt: BodyHandle) -> f64 {
        let pairs = world.contact_pairs();
        let both = pairs
            .iter()
            .filter(|p| p.bodies.contains(&Some(bolt)) && p.bodies.contains(&Some(self.car)));
        both.flat_map(|p| &p.points).map(|p| p.normal_force).sum()
    }
}
