//! Stage 23: what comes through the broken beam presses a treadle, the treadle tips a catch, and
//! a spring throws a ball.

use super::kit::{Kit, free_ball, hinge, stuff};
use crate::harness::prelude::*;
use molla_math::SpatialVector;

/// Hinge of the treadle, of the catch and of the throwing arm, seen from the middle of the beam
/// on the floor.
const TREADLE: Vec3 = Vec3::new(0.36, 0.075, 0.0);
const CATCH: Vec3 = Vec3::new(0.625, 0.13, 0.0);
const ARM: Vec3 = Vec3::new(0.88, 0.19, 0.0);
/// Length of the arm, and of the way it turns before it stops (rad).
const LONG: f64 = 0.272;
const TURN: f64 = 0.82;
const ARM_MASS: f64 = 0.10;
pub const BALL: f64 = 0.03;
const BALL_MASS: f64 = 0.08;
/// Spring: where it holds the arm, its other end, stiffness (N/m), damping (N s/m) and length at
/// rest (m).
const HOLD: Vec3 = Vec3::new(-0.08, 0.0, 0.0);
const TOP: Vec3 = Vec3::new(0.90, 0.35, 0.0);
const STIFFNESS: f64 = 420.0;
const DAMPING: f64 = 2.0;
const REST: f64 = 0.09;

pub struct Catapult {
    at: Vec3,
    stiffness: f64,
    arm: BodyHandle,
    pub ball: BodyHandle,
    seat: Vec3,
    load: SpatialVector,
}

fn place(at: [f64; 3]) -> Transform {
    Transform::from_translation(Vec3::from_array(at))
}

impl Catapult {
    /// Catapult for a beam above `at`; `share` is the part of the spring's stiffness it has.
    pub fn add(kit: &mut Kit, world: &mut RigidWorld, at: Vec3, share: f64) -> Result<Self> {
        let coral = stuff(0.1, palette::CORAL);
        let pose = Transform::from_translation(at + TREADLE);
        let treadle = rigid::body(world, pose, 0.5, Vec3::new(0.002, 0.012, 0.012))?;
        let plate = Vec3::new(0.27, 0.008, 0.06);
        kit.block(world, treadle, place([-0.25, 0.0, 0.0]), plate, coral)?;
        let bar = Vec3::new(0.17, 0.008, 0.02);
        kit.block(world, treadle, place([0.17, 0.0, 0.0]), bar, coral)?;
        kit.ball(world, treadle, Vec3::new(0.29, 0.017, 0.0), 0.014, coral)?;
        kit.weight(treadle, Vec3::new(0.25, -0.027, 0.0), 0.24);
        kit.weigh(world, treadle, 0.3)?;
        hinge(world, treadle, at + TREADLE, Some([0.0, 0.17]))?;

        let rose = stuff(0.15, palette::ROSE);
        let pose = Transform::from_translation(at + CATCH);
        let catch = rigid::body(world, pose, 0.06, Vec3::splat(1e-4))?;
        for (at, half) in [
            ([-0.025, 0.038, 0.0], [0.006, 0.040, 0.02]),
            ([-0.012, 0.0725, 0.0], [0.018, 0.006, 0.02]),
            ([0.014, -0.004, 0.0], [0.018, 0.006, 0.02]),
        ] {
            kit.block(world, catch, place(at), Vec3::from_array(half), rose)?;
        }
        kit.weight(catch, Vec3::new(0.03, -0.004, 0.03), 0.03);
        kit.weigh(world, catch, 0.06)?;
        hinge(world, catch, at + CATCH, Some([-0.02, 0.9]))?;

        let violet = stuff(0.1, palette::VIOLET);
        let across = ARM_MASS * LONG * LONG / 3.0;
        let pose = Transform::from_translation(at + ARM);
        let arm = rigid::body(world, pose, ARM_MASS, Vec3::new(1e-4, across, across))?;
        let half = Vec3::new(0.5 * LONG, 0.006, 0.012);
        kit.block(world, arm, place([-0.5 * LONG, 0.0, 0.0]), half, violet)?;
        let cup = 0.075 - LONG;
        for side in [-1.0, 1.0] {
            let half = Vec3::new(0.004, 0.014, 0.035);
            kit.block(
                world,
                arm,
                place([cup + side * 0.034, 0.018, 0.0]),
                half,
                violet,
            )?;
            let half = Vec3::new(0.036, 0.014, 0.004);
            kit.block(world, arm, place([cup, 0.018, side * 0.036]), half, violet)?;
        }
        kit.weigh(world, arm, ARM_MASS)?;
        hinge(world, arm, at + ARM, Some([-TURN, 0.05]))?;
        let seat = at + ARM + Vec3::new(cup, 0.006 + BALL, 0.0);
        let amber = stuff(0.5, palette::AMBER);
        let ball = free_ball(kit, world, seat, BALL, BALL_MASS, amber)?;

        let stand = rigid::fixed(world, Transform::from_translation(at))?;
        for (hub, on) in [(TREADLE, treadle), (CATCH, catch), (ARM, arm)] {
            let [front, back] = [0.08, -0.08].map(|z| hub.with_z(z));
            for side in [front, back] {
                kit.show(stand, vec![side.with_y(0.0), side], 0.006, palette::STEEL);
            }
            kit.show(stand, vec![back, front], 0.005, palette::STEEL);
            kit.bears(&[on]);
        }
        let behind = TOP - Vec3::Z * 0.05;
        let mast = vec![behind.with_y(0.0), behind, TOP];
        kit.show(stand, mast, 0.008, palette::STEEL);
        Ok(Self {
            at,
            stiffness: share * STIFFNESS,
            arm,
            ball,
            seat,
            load: SpatialVector::ZERO,
        })
    }

    fn hold(&self, world: &RigidWorld) -> Result<Vec3> {
        Ok(world.scene.body_pose(self.arm)?.transform_point(HOLD))
    }

    /// Puts the spring's pull on the arm for the next step of `world`.
    pub fn load(&mut self, world: &mut RigidWorld) -> Result<()> {
        let hold = self.hold(world)?;
        let twist = world.scene.body_velocity(self.arm)?;
        let reach = hold - world.scene.body_world_com(self.arm)?;
        let along = self.at + TOP - hold;
        let way = along.normalize();
        let speed = -(twist.linear + twist.angular.cross(reach)).dot(way);
        let pull = self.stiffness * (along.length() - REST).max(0.0) + DAMPING * speed;
        let force = way * pull;
        self.load = SpatialVector::new(force, reach.cross(force));
        world.scene.add_body_wrench(self.arm, self.load)?;
        Ok(())
    }

    pub fn unload(&self, world: &mut RigidWorld) -> Result<()> {
        let undo = SpatialVector::new(-self.load.linear, -self.load.angular);
        world
            .scene
            .add_body_wrench_with_wake(self.arm, undo, false)?;
        Ok(())
    }

    /// Whether the ball has left its cup.
    pub fn thrown(&self, world: &RigidWorld) -> bool {
        let pose = world.scene.body_pose(self.ball);
        pose.is_ok_and(|p| p.position.x > self.seat.x + 0.2)
    }

    /// The spring as a zigzag line.
    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let Ok(a) = self.hold(world) else {
            return;
        };
        let b = self.at + TOP;
        let across = (b - a).normalize().cross(Vec3::Z) * 0.012;
        let turns = 14;
        let point = |i: usize| {
            let side = match i {
                0 | 14 => 0.0,
                _ if i.is_multiple_of(2) => 1.0,
                _ => -1.0,
            };
            a.lerp(b, i as f64 / turns as f64) + across * side
        };
        for i in 0..turns {
            canvas.capsule(point(i), point(i + 1), 0.003, palette::LIME);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::kit::free_box;
    use super::*;

    const H: f64 = 1.0 / 300.0;

    /// The block that broke the beam falls on the treadle, or not: how high the ball crosses the
    /// place of the net, 1.9 m from the beam.
    fn run(falls: bool, share: f64) -> Option<f64> {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        rigid::ground(&mut world, 0.5).unwrap();
        let mut kit = Kit::default();
        let mut stage = Catapult::add(&mut kit, &mut world, Vec3::ZERO, share).unwrap();
        if falls {
            let pose = Transform::from_translation(Vec3::Y * 0.32);
            let half = Vec3::new(0.045, 0.05, 0.045);
            let look = stuff(0.5, palette::GRAPHITE);
            free_box(&mut kit, &mut world, pose, half, 6.0, look).unwrap();
        }
        let mut height = None;
        let mut gaps = super::super::gaps::Gaps::default();
        for step in 0..450 {
            stage.load(&mut world).unwrap();
            world.step(H).unwrap();
            stage.unload(&mut world).unwrap();
            gaps.watch(&[&kit], &world, f64::from(step) * H).unwrap();
            let at = world.scene.body_pose(stage.ball).unwrap().position;
            if at.x > 1.9 && height.is_none() {
                height = Some(at.y);
            }
        }
        gaps.tell("23");
        println!("falls {falls}, spring {share}: height at the net {height:?}");
        assert_eq!(stage.thrown(&world), falls);
        height
    }

    #[test]
    fn the_block_sets_the_ball_free_and_it_reaches_the_net() {
        let height = run(true, 1.0).unwrap();
        assert!((0.15..0.75).contains(&height), "{height}");
    }

    /// Two thirds of the spring's energy are enough.
    #[test]
    fn two_thirds_of_the_spring_are_enough() {
        let height = run(true, 1.0 / 1.5).unwrap();
        assert!((0.15..0.75).contains(&height), "{height}");
    }

    #[test]
    fn without_the_block_the_ball_stays() {
        assert!(run(false, 1.0).is_none());
    }
}
