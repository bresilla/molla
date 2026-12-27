//! Four-wheeled rover: an open frame, and at every corner a wheel with its own drive and its own
//! steering.

use super::layout::LAYOUT;
use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::steering::{Castor, Twist, wrap};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;
use std::f64::consts::FRAC_PI_2;

/// Corners in order: front left, front right, rear left, rear right.
pub const CORNERS: [(bool, bool); 4] = [(true, false), (true, true), (false, false), (false, true)];

/// Height of the body centre above the ground at rest.
pub const RIDE: f64 = 0.34;
const BODY_MASS: f64 = 44.0;
const UPRIGHT_MASS: f64 = 1.5;
const WHEEL_MASS: f64 = 4.0;
/// Belly of the frame, which can touch rocks.
const BELLY: Vec3 = Vec3::new(0.46, 0.07, 0.10);

const STEER_TORQUE: f64 = 40.0;
const STEER_STIFFNESS: f64 = 900.0;
const STEER_DAMPING: f64 = 30.0;
/// Fastest change of a steering angle (rad/s).
const STEER_RATE: f64 = 3.0;
const DRIVE_TORQUE: f64 = 60.0;
/// Speed control of a wheel: torque per error (N m s/rad) and per error over time (N m/rad).
const DRIVE_GAINS: [f64; 2] = [8.0, 24.0];

struct Corner {
    upright: BodyHandle,
    wheel: BodyHandle,
    steer: JointHandle,
    spin: JointHandle,
    castor: Castor,
    /// Steering angle asked for (rad), and the part of the torque that adds up over time.
    angle: f64,
    held: f64,
}

/// What one wheel did over the last step.
#[derive(Clone, Copy, Debug, Default)]
pub struct Effort {
    pub drive_torque: f64,
    pub spin: f64,
}

pub struct Rover {
    pub body: BodyHandle,
    corners: Vec<Corner>,
    pub efforts: [Effort; 4],
}

pub fn total_mass() -> f64 {
    BODY_MASS + 4.0 * (UPRIGHT_MASS + WHEEL_MASS)
}

/// Heading of a pose about +Y, measured in the ground plane.
pub fn yaw(pose: Transform) -> f64 {
    let ahead = pose.rotation * Vec3::X;
    (-ahead.z).atan2(ahead.x)
}

impl Rover {
    /// Rover facing +X with its wheels on the height `ground`.
    pub fn build(world: &mut RigidWorld, ground: f64, friction: f64) -> Result<Self> {
        let at = Vec3::Y * (ground + RIDE);
        let inertia = rigid::box_inertia(BODY_MASS, Vec3::new(0.42, 0.10, 0.16));
        let body = rigid::body(world, Transform::from_translation(at), BODY_MASS, inertia)?;
        let belly = ColliderGeometry::Cuboid {
            half_extents: BELLY,
        };
        rigid::collider(world, body, belly, 0.3, 0.0)?;
        let mut corners = Vec::new();
        for (front, right) in CORNERS {
            let castor = LAYOUT.castor(front, right);
            let [x, z] = castor.pivot;
            let axis = Vec3::new(x, ground + LAYOUT.radius, z);
            let upright = rigid::body(
                world,
                Transform::from_translation(axis),
                UPRIGHT_MASS,
                Vec3::splat(0.01),
            )?;
            let steer = rigid::joint(
                world,
                Some(body),
                upright,
                JointType::Revolute,
                axis,
                Vec3::Y,
            )?;
            let hub = axis + Vec3::Z * castor.offset;
            let round = WHEEL_MASS * LAYOUT.radius * LAYOUT.radius;
            let wheel = rigid::body(
                world,
                Transform::from_translation(hub),
                WHEEL_MASS,
                round * Vec3::new(0.35, 0.35, 0.6),
            )?;
            let mut tread = ColliderDesc::new(ColliderGeometry::Cylinder {
                half_height: 0.5 * LAYOUT.width,
                radius: LAYOUT.radius,
            });
            tread.parent = Some(wheel);
            tread.pose = Transform::new(Vec3::ZERO, Quat::from_rotation_x(FRAC_PI_2));
            tread.friction = friction;
            world.scene.insert_collider(tread)?;
            let spin = rigid::joint(
                world,
                Some(upright),
                wheel,
                JointType::Revolute,
                hub,
                -Vec3::Z,
            )?;
            corners.push(Corner {
                upright,
                wheel,
                steer,
                spin,
                castor,
                angle: 0.0,
                held: 0.0,
            });
        }
        Ok(Self {
            body,
            corners,
            efforts: [Effort::default(); 4],
        })
    }

    pub fn bodies(&self) -> Vec<BodyHandle> {
        let parts = self.corners.iter().flat_map(|c| [c.upright, c.wheel]);
        std::iter::once(self.body).chain(parts).collect()
    }

    pub fn pose(&self, world: &RigidWorld) -> Transform {
        pose(world, self.body)
    }

    pub fn wheel_pose(&self, world: &RigidWorld, k: usize) -> Transform {
        pose(world, self.corners[k].wheel)
    }

    pub fn wheel(&self, k: usize) -> BodyHandle {
        self.corners[k].wheel
    }

    /// Centre of mass of the whole rover.
    pub fn centre(&self, world: &RigidWorld) -> Result<Vec3> {
        let (mut sum, mut mass) = (Vec3::ZERO, 0.0);
        for b in self.bodies() {
            let m = world.scene.body_mass_properties(b)?.mass;
            sum += world.scene.body_world_com(b)? * m;
            mass += m;
        }
        Ok(sum / mass)
    }

    /// Steering angle of corner `k` against the frame.
    fn angle(&self, world: &RigidWorld, k: usize) -> f64 {
        let turned = pose(world, self.corners[k].upright).rotation;
        let ahead = self.pose(world).rotation.inverse() * turned * Vec3::X;
        (-ahead.z).atan2(ahead.x)
    }

    /// Turning rate of wheel `k` on its axle, positive ahead.
    fn spin(&self, world: &RigidWorld, k: usize) -> Result<f64> {
        let corner = &self.corners[k];
        let wheel = world.scene.body_velocity(corner.wheel)?.angular;
        let upright = world.scene.body_velocity(corner.upright)?.angular;
        let axle = pose(world, corner.upright).rotation * -Vec3::Z;
        Ok((wheel - upright).dot(axle))
    }

    /// Steers every wheel for the motion `steer` and drives it so that the body moves as `go`,
    /// both in the frame of the body, over the next `h` seconds.
    pub fn drive(&mut self, world: &mut RigidWorld, steer: Twist, go: Twist, h: f64) -> Result<()> {
        for k in 0..self.corners.len() {
            let (now, spin) = (self.angle(world, k), self.spin(world, k)?);
            let corner = &mut self.corners[k];
            let wanted = corner.castor.angle(steer, corner.angle);
            let change = wrap(wanted.unwrap_or(corner.angle) - corner.angle);
            let change = change.clamp(-STEER_RATE * h, STEER_RATE * h);
            corner.angle += change;
            let motor = JointMotor {
                mode: JointTargetMode::Position,
                target_position: corner.angle,
                stiffness: STEER_STIFFNESS,
                damping: STEER_DAMPING,
                max_force: STEER_TORQUE,
                ..Default::default()
            };
            world.scene.set_joint_motor(corner.steer, JointAxis::AngX, motor)?;

            let rate = corner.castor.roll(go, now, change / h) / LAYOUT.radius;
            let error = rate - spin;
            corner.held = (corner.held + DRIVE_GAINS[1] * error * h).clamp(-45.0, 45.0);
            let torque = DRIVE_GAINS[0] * error + corner.held;
            let torque = torque.clamp(-DRIVE_TORQUE, DRIVE_TORQUE);
            let motor = JointMotor {
                mode: JointTargetMode::Effort,
                target_position: torque,
                ..Default::default()
            };
            world.scene.set_joint_motor(corner.spin, JointAxis::AngX, motor)?;
            self.efforts[k] = Effort {
                drive_torque: torque,
                spin,
            };
        }
        Ok(())
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let frame = self.pose(world);
        draw_frame(canvas, frame);
        for (k, corner) in self.corners.iter().enumerate() {
            let upright = pose(world, corner.upright);
            self.draw_corner(canvas, frame, upright, corner);
            draw_wheel(canvas, self.wheel_pose(world, k));
        }
    }

    fn draw_corner(&self, canvas: &mut Canvas, frame: Transform, upright: Transform, corner: &Corner) {
        let [x, z] = corner.castor.pivot;
        let side = z.signum();
        let at = |x: f64, y: f64, z: f64| frame.transform_point(Vec3::new(x, y, z));
        for (height, inner) in [(0.13, 0.11), (0.30, 0.13)] {
            let y = height - RIDE;
            let ball = upright.position + upright.rotation * Vec3::Y * (height - LAYOUT.radius);
            for along in [-0.045, 0.045] {
                canvas.capsule(at(x + along, y, side * inner), ball, 0.013, palette::CORAL);
            }
            canvas.ball(ball, 0.02, palette::GRAPHITE);
        }
        let end = |y: f64, z: f64| upright.transform_point(Vec3::new(0.0, y, z));
        canvas.cylinder(end(-0.075, 0.0), end(0.095, 0.0), 0.022, palette::VIOLET);
        canvas.cylinder(end(0.0, 0.0), end(0.0, corner.castor.offset), 0.034, palette::VIOLET);
    }
}

pub fn pose(world: &RigidWorld, body: BodyHandle) -> Transform {
    world.scene.body_pose(body).unwrap_or(Transform::IDENTITY)
}

/// Open frame of blue tubes with a battery and a computer inside.
fn draw_frame(canvas: &mut Canvas, frame: Transform) {
    let at = |x: f64, y: f64, z: f64| frame.transform_point(Vec3::new(x, y, z));
    let blue = Color32::from_rgb(48, 112, 224);
    let (low, high) = (-0.075, 0.085);
    let bays = [-0.49, -0.40, -0.13, 0.13, 0.40, 0.49];
    let mut tube = |a: Vec3, b: Vec3| canvas.capsule(a, b, 0.012, blue);
    for side in [-1.0, 1.0] {
        let (bottom, top) = (side * 0.10, side * 0.12);
        tube(at(-0.49, low, bottom), at(0.49, low, bottom));
        tube(at(-0.49, high, top), at(0.49, high, top));
        for x in bays {
            tube(at(x, low, bottom), at(x, high, top));
        }
        for k in 1..4 {
            let (a, b) = if k % 2 == 0 { (high, low) } else { (low, high) };
            let across = |y: f64| if y > 0.0 { top } else { bottom };
            tube(at(bays[k], a, across(a)), at(bays[k + 1], b, across(b)));
        }
    }
    for x in bays {
        tube(at(x, low, -0.10), at(x, low, 0.10));
        tube(at(x, high, -0.12), at(x, high, 0.12));
    }
    let cell = Vec3::new(0.115, 0.045, 0.075);
    outdoor::block(canvas, frame, Vec3::new(-0.265, -0.018, 0.0), cell, palette::AMBER);
    outdoor::block(canvas, frame, Vec3::new(0.265, -0.018, 0.0), cell, palette::AMBER);
    let brain = Vec3::new(0.10, 0.03, 0.07);
    outdoor::block(canvas, frame, Vec3::new(0.0, -0.03, 0.0), brain, palette::IVORY);
    let mast = at(0.33, high, 0.0);
    let head = at(0.33, high + 0.09, 0.0);
    canvas.capsule(mast, head, 0.014, palette::GRAPHITE);
    let eye = Vec3::new(0.33, high + 0.11, 0.0);
    outdoor::block(canvas, frame, eye, Vec3::new(0.022, 0.024, 0.075), palette::IVORY);
    for z in [-0.045, 0.045] {
        let (a, b) = (at(0.35, eye.y, z), at(0.362, eye.y, z));
        canvas.cylinder(a, b, 0.017, palette::GRAPHITE);
    }
}

/// Wheel with a chevron tread, a pale rim and one coloured spoke that shows it turning.
pub fn draw_wheel(canvas: &mut Canvas, pose: Transform) {
    let (radius, width) = (LAYOUT.radius, LAYOUT.width);
    let axle = pose.rotation * Vec3::Z;
    let half = axle * (0.5 * width);
    let at = pose.position;
    canvas.rod(at - half, at + half, radius - 0.012, 48, outdoor::RUBBER);
    canvas.rod(at - half * 1.04, at + half * 1.04, 0.60 * radius, 40, palette::IVORY);
    canvas.rod(at - half * 1.10, at + half * 1.10, 0.20 * radius, 24, palette::GRAPHITE);
    for i in 0..5 {
        let turn = Quat::from_rotation_z(f64::from(i) * std::f64::consts::TAU / 5.0);
        let spoke = pose.compose(&Transform::new(turn * (Vec3::X * 0.39 * radius), turn));
        let colour = if i == 0 { palette::CORAL } else { palette::STEEL };
        canvas.cuboid(spoke, Vec3::new(0.17 * radius, 0.05 * radius, 0.545 * width), colour);
    }
    let count = 22;
    for i in 0..count {
        for side in [-1.0, 1.0] {
            let shift = if side > 0.0 { 0.5 } else { 0.0 };
            let angle = (f64::from(i) + shift) * std::f64::consts::TAU / f64::from(count);
            let turn = Quat::from_rotation_z(angle);
            let place = turn * (Vec3::X * (radius - 0.012)) + Vec3::Z * (side * 0.25 * width);
            let slant = turn * Quat::from_rotation_x(side * 0.45);
            let bar = pose.compose(&Transform::new(place, slant));
            canvas.cuboid(bar, Vec3::new(0.012, 0.0085, 0.27 * width), outdoor::RUBBER);
        }
    }
}
