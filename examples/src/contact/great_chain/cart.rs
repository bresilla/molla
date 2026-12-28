//! Stage 27: a small car stands on a ramp behind a bolt; when the bolt drops, it rolls down and
//! along the floor against the lever of the clutch.

use super::kit::{Kit, free_ball, stuff};
use crate::harness::prelude::*;

/// Slope of the ramp (rad), and its foot in the row (m).
const SLOPE: f64 = 0.436;
pub const FOOT: Vec3 = Vec3::new(10.15, 0.012, 0.0);
const LONG: f64 = 1.20;
/// Middle of the bolt along the row; the slot in the ramp leaves room for it.
pub const BOLT: f64 = 9.30;
/// Ends of the slot along the ramp from the bolt's middle, and half its width: 3 mm of play on every
/// side through the whole tilted plank.
const SLOT: ([f64; 2], f64) = ([-0.0146, 0.0099], 0.009);
const HALF: Vec3 = Vec3::new(0.07, 0.012, 0.035);
const MASS: f64 = 0.46;
const WHEEL: f64 = 0.022;
const WHEEL_MASS: f64 = 0.01;
/// Wheels seen from the middle of the car.
const AXLES: f64 = 0.045;
const TRACK: f64 = 0.045;
/// Middle of the car over the ramp.
const HIGH: f64 = WHEEL + 0.018;

pub struct Cart {
    pub car: BodyHandle,
    start: Vec3,
}

/// Point `up` along the ramp from its foot and `over` it.
fn on_ramp(up: f64, over: f64) -> Vec3 {
    let (sin, cos) = SLOPE.sin_cos();
    FOOT + Vec3::new(-cos * up + sin * over, sin * up + cos * over, 0.0)
}

/// Car, ramp and level way; `middle` is the middle of the row on the floor at x = 0.
pub fn add(kit: &mut Kit, world: &mut RigidWorld, middle: Vec3) -> Result<Cart> {
    let ground = rigid::fixed(world, Transform::from_translation(middle))?;
    let look = stuff(0.6, palette::GRAPHITE);
    let turn = Quat::from_rotation_z(-SLOPE);
    let slot = (FOOT.x - BOLT) / SLOPE.cos();
    let wide = 0.07;
    let mut plank = |from: f64, to: f64, z: f64, half: f64| {
        let at = on_ramp(0.5 * (from + to), -0.005) + Vec3::Z * z;
        let size = Vec3::new(0.5 * (to - from), 0.005, half);
        kit.block(world, ground, Transform::new(at, turn), size, look)
    };
    let [low, high] = SLOT.0.map(|end| slot + end);
    plank(0.0, low, 0.0, wide)?;
    plank(high, LONG, 0.0, wide)?;
    let side = 0.5 * (wide - SLOT.1);
    for z in [-1.0, 1.0] {
        plank(low, high, z * (wide - side), side)?;
    }
    let level = Transform::from_translation(FOOT + Vec3::new(0.7, -0.006, 0.0));
    kit.block(world, ground, level, Vec3::new(0.7, 0.006, wide), look)?;
    for up in [0.5, LONG - 0.02] {
        let top = on_ramp(up, -0.01);
        let post = vec![top.with_y(0.0), top];
        kit.show(ground, post, 0.008, palette::STEEL);
    }

    let start = slot + 0.006 / SLOPE.cos() + 0.004 + HALF.x;
    let pose = Transform::new(middle + on_ramp(start, HIGH), turn);
    let car = rigid::body(world, pose, MASS, rigid::box_inertia(MASS, HALF))?;
    let coral = stuff(0.3, palette::CORAL);
    kit.block(world, car, Transform::IDENTITY, HALF, coral)?;
    let bumper = Transform::from_translation(Vec3::new(HALF.x - 0.004, -0.018, 0.0));
    kit.block(world, car, bumper, Vec3::new(0.004, 0.016, 0.02), coral)?;
    for x in [-AXLES, AXLES] {
        for z in [-TRACK, TRACK] {
            let at = middle + on_ramp(start - x, WHEEL + 2e-4) + Vec3::Z * z;
            let rubber = stuff(0.6, palette::AMBER);
            let wheel = free_ball(kit, world, at, WHEEL, WHEEL_MASS, rubber)?;
            rigid::joint(world, Some(car), wheel, JointType::Revolute, at, Vec3::Z)?;
        }
    }
    Ok(Cart {
        car,
        start: pose.position,
    })
}

impl Cart {
    /// How far the car has rolled along the row (m).
    pub fn rolled(&self, world: &RigidWorld) -> f64 {
        let pose = world.scene.body_pose(self.car);
        pose.map_or(f64::NAN, |p| p.position.x - self.start.x)
    }
}

#[cfg(test)]
mod tests {
    use super::super::kit::{free_box, hinge};
    use super::*;
    use molla_sim::runtime::BodyKind;

    const H: f64 = 1.0 / 300.0;

    /// A bolt that drops after 0.5 s, or never, and a lever that a steady `push` holds back:
    /// the furthest that the car has rolled and the lever's tip has moved in three seconds.
    fn run(drops: bool, push: f64) -> (f64, f64) {
        shifted(drops, push, Vec3::ZERO, 1.0)
    }

    /// The same with the car `off` its place, and with a bolt that drops `share` of its way.
    fn shifted(drops: bool, push: f64, off: Vec3, share: f64) -> (f64, f64) {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        rigid::ground(&mut world, 0.5).unwrap();
        let mut kit = Kit::default();
        let cart = add(&mut kit, &mut world, off).unwrap();
        let steel = stuff(0.3, palette::STEEL);
        let at = Transform::from_translation(Vec3::new(BOLT, 0.40, 0.0));
        let half = Vec3::new(0.006, 0.02, 0.01);
        let bolt = free_box(&mut kit, &mut world, at, half, 0.02, steel).unwrap();
        world
            .scene
            .set_body_kind(bolt, BodyKind::Kinematic)
            .unwrap();
        let hub = Vec3::new(11.545, 0.20, 0.0);
        let at = Transform::from_translation(hub - Vec3::Y * 0.1);
        let half = Vec3::new(0.005, 0.10, 0.03);
        let lever = free_box(&mut kit, &mut world, at, half, 0.2, steel).unwrap();
        hinge(&mut world, lever, hub, Some([0.0, 0.35])).unwrap();
        let low = Vec3::NEG_Y * 0.1;
        let force = Vec3::NEG_X * push;
        let load = molla_math::SpatialVector::new(force, low.cross(force));
        let (mut moved, mut rolled, mut rest) = (0.0_f64, 0.0_f64, 0.0);
        let mut fast: f64 = 0.0;
        for step in 0..900 {
            if drops && step == 150 {
                let at = Transform::from_translation(Vec3::new(BOLT, 0.40 - 0.016 * share, 0.0));
                world.scene.set_body_pose(bolt, at).unwrap();
            }
            world.scene.add_body_wrench(lever, load).unwrap();
            world.step(H).unwrap();
            let undo = molla_math::SpatialVector::new(-load.linear, -load.angular);
            world.scene.add_body_wrench(lever, undo).unwrap();
            let tip = world.scene.body_pose(lever).unwrap().transform_point(low);
            if step == 149 {
                rest = tip.x;
                let slip = cart.rolled(&world);
                assert!(slip.abs() < 2e-3, "slips by {slip} at the bolt");
            }
            let now = cart.rolled(&world).abs();
            if moved < 1e-3 {
                fast = fast.max((now - rolled) / H);
            }
            rolled = rolled.max(now);
            if step > 149 {
                moved = moved.max(tip.x - rest);
            }
        }
        println!(
            "drops {drops}, push {push} N: rolled {rolled:.3} m, up to {fast:.2} m/s before the lever, tip moved {moved:.4} m"
        );
        (rolled, moved)
    }

    /// The clutch needs at most 2 N at its tip over 30 mm; one and a half times that is moved.
    #[test]
    fn the_car_pushes_the_lever() {
        let (rolled, moved) = run(true, 6.0);
        assert!(rolled > 1.5 && moved > 0.03, "{rolled} {moved}");
    }

    /// Car 3 mm to a side of bolt and lever, bolt pulled a tenth less or more.
    #[test]
    #[ignore = "part of the series of three starts"]
    fn three_starts_for_the_car() {
        for (side, share) in [(-0.003, 0.9), (0.003, 1.1)] {
            let (rolled, moved) = shifted(true, 6.0, Vec3::Z * side, share);
            println!(
                "SCATTER stage 27: {side} m aside, bolt {share}: rolled {rolled:.3} m, tip {moved:.4} m"
            );
            assert!(rolled > 1.5 && moved > 0.03);
        }
    }

    #[test]
    fn the_bolt_holds_the_car() {
        let (rolled, moved) = run(false, 6.0);
        assert!(rolled.abs() < 2e-3 && moved < 1e-3, "{rolled} {moved}");
    }
}
