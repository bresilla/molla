//! Small links that stages of the chain share: a lever that a spring throws over its dead centre,
//! and what holds two shafts together for a step.

use crate::harness::prelude::*;
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{ColliderDesc, ColliderHandle};
use molla_solvers::coupling::body_state;

/// A force and a torque on a body during one step.
pub type Load = (BodyHandle, Vec3, Vec3);

/// Lever about Z with a spring across its hinge: the spring holds it on either side of the dead
/// centre. Thrown over, its reach presses on a fixed block.
#[derive(Clone, Copy)]
pub struct Shape {
    pub hinge: Vec3,
    /// Way from the hinge to the tip at the dead centre, a unit vector.
    pub way: Vec3,
    /// Length to the tip, and to where it presses on the block.
    pub arm: f64,
    pub reach: f64,
    /// Place of the block's side of the lever along Z, seen from the hinge.
    pub aside: f64,
    /// Turn from the dead centre at rest and when thrown (rad).
    pub turns: [f64; 2],
    /// Pull of the spring (N), and how far from the hinge its ends hold on the lever and the frame.
    pub spring: f64,
    pub ends: [f64; 2],
}

const THICK: f64 = 0.007;
const DEEP: f64 = 0.012;
/// Density of the lever, aluminium (kg/m³), and drag in its hinge (N m s).
const DENSITY: f64 = 2700.0;
const DRAG: f64 = 0.012;

pub struct Toggle {
    pub shape: Shape,
    pub lever: BodyHandle,
    /// Centre of mass of the lever, seen from the hinge in its own frame.
    centre: Vec3,
    sides: [ColliderHandle; 2],
    /// Force on the block (N).
    pub press: f64,
}

pub fn block(
    world: &mut RigidWorld,
    body: BodyHandle,
    at: Vec3,
    half_extents: Vec3,
) -> Result<ColliderHandle> {
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents });
    desc.parent = Some(body);
    desc.pose = Transform::from_translation(at);
    desc.friction = 0.2;
    Ok(world.scene.insert_collider(desc)?)
}

/// Mean force between two colliders over the last step of `h` (N).
pub fn press(world: &RigidWorld, [a, b]: [ColliderHandle; 2], h: f64) -> f64 {
    let pairs = world.contact_pairs();
    let own = pairs
        .iter()
        .filter(|p| p.colliders == [a, b] || p.colliders == [b, a]);
    let push = own.flat_map(|p| &p.points).map(|p| p.normal_impulse);
    push.sum::<f64>() / h
}

impl Shape {
    /// The two bars of the lever, seen from the hinge at the dead centre: middle and half extents.
    fn bars(&self) -> [(Vec3, Vec3); 2] {
        [(self.arm, 0.0), (self.reach, self.aside)].map(|(length, z)| {
            let half = Vec3::new(THICK, 0.5 * length, DEEP);
            (self.way * half.y + Vec3::Z * z, half)
        })
    }

    /// Pose and half extents of the block that the thrown lever presses on.
    pub fn block(&self) -> (Transform, Vec3) {
        let turn = Quat::from_rotation_z(self.turns[1]);
        let half = Vec3::new(0.008, 0.012, 0.014);
        let way = turn * self.way;
        let ahead = Vec3::Z.cross(way);
        let at = self.hinge
            + Vec3::Z * self.aside
            + way * (self.reach - half.y)
            + ahead * (THICK + half.x);
        (Transform::new(at, turn), half)
    }
}

impl Toggle {
    pub fn add(world: &mut RigidWorld, shape: Shape) -> Result<Self> {
        let bars = shape.bars();
        let masses = bars.map(|(_, half)| DENSITY * 8.0 * half.x * half.y * half.z);
        let mass = masses[0] + masses[1];
        let centre = (bars[0].0 * masses[0] + bars[1].0 * masses[1]) / mass;
        let mut inertia = Vec3::ZERO;
        for ((middle, half), mass) in bars.into_iter().zip(masses) {
            let d = middle - centre;
            let far = Vec3::new(
                d.y * d.y + d.z * d.z,
                d.x * d.x + d.z * d.z,
                d.x * d.x + d.y * d.y,
            );
            inertia += rigid::box_inertia(mass, half) + far * mass;
        }
        let turn = Quat::from_rotation_z(shape.turns[0]);
        let pose = Transform::new(shape.hinge + turn * centre, turn);
        let lever = rigid::body(world, pose, mass, inertia)?;
        let hinge = JointType::Revolute;
        let joint = rigid::joint(world, None, lever, hinge, shape.hinge, Vec3::Z)?;
        let far = shape.turns[1] - shape.turns[0] + 0.1;
        world
            .scene
            .set_joint_limits(joint, JointAxis::AngX, Some([0.0, far]))?;
        let [(middle, half), (side, reach)] = bars;
        block(world, lever, middle - centre, half)?;
        let own = block(world, lever, side - centre, reach)?;
        let (pose, half) = shape.block();
        let post = rigid::fixed(world, pose)?;
        let other = block(world, post, Vec3::ZERO, half)?;
        Ok(Self {
            shape,
            lever,
            centre,
            sides: [own, other],
            press: 0.0,
        })
    }

    /// Reads the force on the block and returns the load of the spring.
    pub fn load(&mut self, world: &RigidWorld, h: f64) -> Result<Load> {
        self.press = press(world, self.sides, h);
        let state = body_state(world, self.lever)?;
        let s = &self.shape;
        let held = state.pose.rotation * s.way * s.ends[0];
        let pull = (-s.way * s.ends[1] - held).normalize() * s.spring;
        let arm = held - state.pose.rotation * self.centre;
        let drag = -DRAG * state.angular_velocity.z;
        Ok((self.lever, pull, arm.cross(pull) + Vec3::Z * drag))
    }

    /// Whether the lever lies on its block.
    pub fn thrown(&self) -> bool {
        self.press > 0.0
    }

    /// How far the tip is from its rest (m).
    pub fn moved(&self, world: &RigidWorld) -> f64 {
        let rest = Quat::from_rotation_z(self.shape.turns[0]) * self.shape.way;
        let pose = world.scene.body_pose(self.lever);
        pose.map_or(f64::NAN, |p| {
            self.shape.arm * (p.rotation * self.shape.way - rest).length()
        })
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas, live: Color32) {
        let s = &self.shape;
        let pose = world
            .scene
            .body_pose(self.lever)
            .unwrap_or(Transform::IDENTITY);
        for (middle, half) in s.bars() {
            let at = pose.transform_point(middle - self.centre);
            canvas.cuboid(Transform::new(at, pose.rotation), half, palette::BRICK);
        }
        let front = s.hinge + Vec3::Z * 0.02;
        let back = front - Vec3::Z * (s.aside.abs() + 0.04);
        canvas.cylinder(front, back, 0.008, palette::STEEL);
        let held = pose.transform_point(s.way * s.ends[0] + Vec3::Z * 0.018 - self.centre);
        let frame = s.hinge - s.way * s.ends[1] + Vec3::Z * 0.018;
        canvas.capsule(held, frame, 0.004, palette::LIME);
        canvas.ball(held, 0.007, palette::GRAPHITE);
        canvas.ball(frame, 0.007, palette::GRAPHITE);
        let (pose, half) = s.block();
        canvas.cuboid(pose, half, live);
    }
}

/// Speed about X of a body.
pub fn spin(world: &RigidWorld, body: BodyHandle) -> Result<f64> {
    Ok(body_state(world, body)?.angular_velocity.x)
}

/// A shaft for one step: its speed, its inertia and the torque that already acts on it.
#[derive(Clone, Copy, Debug)]
pub struct Shaft {
    pub speed: f64,
    pub inertia: f64,
    pub torque: f64,
}

impl Shaft {
    /// The shaft as felt behind a gear that turns `ratio` times as fast.
    pub fn geared(self, ratio: f64) -> Self {
        Self {
            speed: self.speed * ratio,
            inertia: self.inertia / (ratio * ratio),
            torque: self.torque / ratio,
        }
    }

    /// Torque from this shaft onto `other` after which both turn at one speed at the end of a
    /// step of `h`.
    pub fn onto(self, other: Self, h: f64) -> f64 {
        let ahead = (self.speed - other.speed) / h + self.torque / self.inertia
            - other.torque / other.inertia;
        ahead / (1.0 / self.inertia + 1.0 / other.inertia)
    }
}

/// How often something has come on and gone off again since the first look at it.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Times {
    before: Option<bool>,
    pub on: usize,
    pub off: usize,
}

#[cfg(test)]
impl Times {
    pub fn look(&mut self, now: bool) {
        if let Some(before) = self.before.replace(now) {
            self.on += usize::from(now && !before);
            self.off += usize::from(before && !now);
        }
    }

    pub fn both(self) -> [usize; 2] {
        [self.on, self.off]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: f64 = 1.0 / 300.0;

    /// Without its spring a lever that stands or hangs 0.5 rad from the vertical swings as a rod of
    /// its two bars does.
    #[test]
    fn every_change_is_counted_but_not_the_first_look() {
        let mut times = Times::default();
        for now in [true, true, false, true, false, false] {
            times.look(now);
        }
        assert_eq!(times.both(), [1, 2]);
    }

    #[test]
    fn a_lever_without_its_spring_falls_like_its_bars() {
        for way in [Vec3::Y, Vec3::NEG_Y] {
            let shape = Shape {
                hinge: Vec3::Y,
                way,
                arm: 0.12,
                reach: 0.06,
                aside: -0.35,
                turns: [-0.5, 1.5],
                spring: 0.0,
                ends: [0.05, 0.05],
            };
            let mut world = RigidWorld::new().unwrap();
            world.solver.substeps = 4;
            let toggle = Toggle::add(&mut world, shape).unwrap();
            let (mut inertia, mut moment) = (0.0, 0.0);
            for length in [shape.arm, shape.reach] {
                let mass = DENSITY * 4.0 * THICK * DEEP * length;
                inertia += mass * (length * length / 3.0 + THICK * THICK / 3.0);
                moment += 0.5 * mass * length;
            }
            // Only the hanging lever may turn from its rest; the standing one would fall on its stop.
            let push = 9.81 * moment * 0.5_f64.sin() / inertia;
            for _ in 0..6 {
                world.step(H).unwrap();
            }
            let rate = body_state(&world, toggle.lever).unwrap().angular_velocity.z;
            let expected = if way.y < 0.0 { push * 6.0 * H } else { 0.0 };
            println!("{rate:.3} rad/s, by hand {expected:.3}");
            assert!((rate - expected).abs() < 0.03 * push * 6.0 * H, "{rate}");
        }
    }
}
