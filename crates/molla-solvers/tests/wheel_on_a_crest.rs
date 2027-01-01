//! A driven wheel that slips on an edge of the terrain: its speed follows the torque without jumps.

use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, RigidScene};
use molla_sim::{BodyParams, ColliderMass, Heightfield, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use std::f64::consts::FRAC_PI_2;

const DT: Real = 1.0 / 480.0;
const RADIUS: Real = 0.12;
/// Mass of the wheel and of what it carries (kg), and its moment of inertia (kg m^2).
const MASS: Real = 7.0;
const INERTIA: Real = 0.01;
const CELL: Real = 0.06;
const SLOPE: Real = 0.24;
const PLACES: usize = 150;
/// Torques per place (N m): the first and the step.
const TORQUES: usize = 6;
const FIRST: Real = 40.0;
const STEP: Real = 5e-4;

struct Dice(u64);

impl Dice {
    fn within(&mut self, reach: Real) -> Real {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        reach * (2.0 * (self.0 >> 11) as Real / (1u64 << 53) as Real - 1.0)
    }
}

/// A wheel over terrain that falls off on both sides of the line x = 0.
fn wheel() -> (RigidWorld, BodyHandle) {
    let mut scene = RigidScene::new().unwrap();
    let heights = (0..81).map(|k| -SLOPE * CELL * ((k % 9) as Real - 4.0).abs());
    let size = Vec3::new(8.0 * CELL, 1.0, 8.0 * CELL);
    let field = Heightfield::from_scaled(9, 9, heights.collect(), size).unwrap();
    let mut ground = ColliderDesc::new(ColliderGeometry::Heightfield(field));
    ground.friction = 0.9;
    scene.insert_collider(ground).unwrap();
    let wheel = scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_position(Vec3::Y),
            additional_mass: Some(MassProperties {
                mass: MASS,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY * INERTIA,
            }),
            ..Default::default()
        })
        .unwrap();
    let mut tread = ColliderDesc::new(ColliderGeometry::Cylinder {
        radius: RADIUS,
        half_height: 0.03,
    });
    tread.parent = Some(wheel);
    tread.mass = ColliderMass::Mass(0.0);
    tread.pose = Transform::new(Vec3::ZERO, Quat::from_rotation_x(FRAC_PI_2));
    tread.friction = 0.9;
    scene.insert_collider(tread).unwrap();
    let mut world = RigidWorld::from_scene(scene).unwrap();
    world.solver.substeps = 4;
    (world, wheel)
}

#[test]
fn a_slipping_wheel_on_a_crest_turns_faster_by_even_steps_of_torque() {
    let (mut world, wheel) = wheel();
    let start = world.save().unwrap();
    let mut dice = Dice(7);
    let mut jumps = Vec::new();
    let mut slips = 0;
    for place in 0..PLACES {
        let lean = dice.within(0.15);
        let turn =
            Quat::from_rotation_x(dice.within(0.02)) * Quat::from_rotation_y(dice.within(0.02));
        let up = Vec3::new(lean.sin(), lean.cos(), 0.0);
        let at = up * (0.994 * RADIUS) + Vec3::Z * dice.within(0.4 * RADIUS);
        let mut speeds = [0.0; TORQUES];
        for (k, speed) in speeds.iter_mut().enumerate() {
            world.restore(&start).unwrap();
            let pose = Transform::new(at, turn);
            world.scene.set_body_pose(wheel, pose).unwrap();
            let torque = FIRST + STEP * k as Real;
            let push = SpatialVector::new(Vec3::ZERO, turn * Vec3::Z * (-torque * DT));
            for _ in 0..2 {
                world.apply_body_impulse(wheel, push).unwrap();
                world.step(DT).unwrap();
            }
            let velocity = world.scene.body_velocity(wheel).unwrap();
            *speed = -velocity.angular.z * RADIUS;
            slips += usize::from(k == 0 && *speed - velocity.linear.x > 0.05);
        }
        // What the torque alone adds per step of the curve.
        let free = 2.0 * STEP * DT / INERTIA * RADIUS;
        let largest = speeds
            .windows(2)
            .map(|v| (v[1] - v[0]).abs())
            .fold(0.0, Real::max);
        if largest > 10.0 * free {
            jumps.push((place, largest / free));
        }
    }
    assert!(slips > PLACES / 2, "{slips} of {PLACES} slip");
    assert!(
        jumps.is_empty(),
        "{} of {PLACES} places: {jumps:?}",
        jumps.len()
    );
}
