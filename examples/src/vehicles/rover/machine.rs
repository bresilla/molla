//! Four-wheeled rover: an open frame, and at every corner a wheel with its own spring, drive and
//! steering.

use super::layout::LAYOUT;
use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::steering::{Castor, Twist, wrap};
use molla_math::Mat3;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{BodyDesc, ColliderDesc};
use molla_sim::{BodyParams, JointTargetMode, MassProperties};
use molla_solvers::suspension::{
    self, Arm, Coil, Creep, DoubleWishbone, Steer, WheelBody, WheelRates,
};
use std::f64::consts::{FRAC_PI_2, TAU};

/// Corners in order: front left, front right, rear left, rear right.
pub const CORNERS: [(bool, bool); 4] = [(true, false), (true, true), (false, false), (false, true)];

/// Height of the body centre above the ground at rest.
pub const RIDE: f64 = 0.30;
/// Travel of a wheel down and up from rest before its stops touch (m).
pub const TRAVEL: [f64; 2] = [0.06, 0.08];
const BODY_MASS: f64 = 44.0;
/// Mass of the whole rover (kg).
pub const MASS: f64 = BODY_MASS + 4.0 * (UPRIGHT_MASS + WHEEL_MASS + 2.0 * ARM_MASS);
/// Centre of mass of the body ahead of its middle, by the battery in the front half (m).
const FORWARD: f64 = 0.10;
/// Force per travel at the wheel (N/m), and the share of critical damping.
pub const WHEEL_RATE: f64 = 1700.0;
const DAMPING: f64 = 0.35;
const UPRIGHT_MASS: f64 = 1.0;
const ARM_MASS: f64 = 0.25;
const WHEEL_MASS: f64 = 4.0;
/// Belly of the frame, which can touch rocks.
pub const BELLY: Vec3 = Vec3::new(0.50, 0.08, 0.15);
/// Frame: half width, height of the lower and upper rails, and depth of both ends, which carry the
/// arms (m from the body centre).
const WAIST: f64 = 0.155;
const RAILS: [f64; 2] = [-0.085, 0.085];
const DEEP: f64 = -0.16;
/// Height of the upper pivots, and the distance between the bushings of an arm.
const UPPER: f64 = -0.005;
const SPAN: f64 = 0.14;

/// Side force of a rolling tread per slope of its drift and per load (1/rad), as measured on bicycle
/// tyres; taken over for this wheel. Way over which the drift follows the force (m), assumed.
const CORNERING: f64 = 12.0;
const RELAXATION: f64 = 0.10;

const STEER_TORQUE: f64 = 40.0;
const STEER_STIFFNESS: f64 = 900.0;
const STEER_DAMPING: f64 = 30.0;
/// Fastest change of a steering angle (rad/s).
pub const STEER_RATE: f64 = 3.0;
const DRIVE_TORQUE: f64 = 60.0;
/// Speed control of a wheel: torque per error (N m s/rad) and per error over time (N m/rad).
const DRIVE_GAINS: [f64; 2] = [8.0, 24.0];

const BLUE: Color32 = Color32::from_rgb(48, 112, 224);
const ARM_PAINT: Color32 = palette::CORAL;
const SPRING_PAINT: Color32 = Color32::from_rgb(150, 230, 40);

/// How the wheels hang on the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mount {
    /// Double wishbones with a coil spring and a damper.
    Sprung,
    /// Steering axes fixed to the frame.
    Stiff,
}

/// Placeholder that `with_wheel_rates` replaces.
pub const BLANK: Coil = Coil {
    rate: 1.0,
    free_length: 1.0,
    bump: 0.0,
    rebound: 0.0,
    lengths: [0.0, 1.0],
    stop_rate: 0.0,
    stop_damping: 0.0,
};

/// Wishbones of the front right corner, in the frame of the body.
fn wishbone(front: bool, friction: f64) -> Result<DoubleWishbone> {
    let castor = LAYOUT.castor(front, true);
    let [x, side] = castor.pivot;
    // The toe link runs on the inner side of the arms, away from the wheel at a right angle.
    let inside = if front { -0.052 } else { 0.052 };
    // Body mass that this wheel carries.
    let share = 0.5 + FORWARD / (2.0 * x);
    let carried = 0.5 * share * BODY_MASS;
    let at = |along: f64, height: f64, z: f64| Vec3::new(x + along, height - RIDE, z);
    let arm = |pivot: Vec3, joint: Vec3, span: f64| Arm {
        pivot,
        axis: Vec3::X,
        span,
        joint,
        mass: ARM_MASS,
    };
    DoubleWishbone {
        lower: arm(at(0.0, 0.14, WAIST), at(0.0, 0.13, side), SPAN),
        upper: arm(at(0.0, RIDE + UPPER, WAIST), at(0.0, 0.29, side), SPAN),
        toe_link: [at(inside, 0.19, WAIST), at(inside, 0.185, side)],
        spring_body: at(0.0, 0.45, 0.165),
        spring_arm: at(0.0, 0.142, 0.245),
        coil: BLANK,
        steer: Steer::Kingpin {
            stiffness: STEER_STIFFNESS,
            damping: STEER_DAMPING,
            max_torque: STEER_TORQUE,
        },
        upright_mass: UPRIGHT_MASS,
        wheel: WheelBody {
            centre: at(0.0, LAYOUT.radius, side + castor.offset),
            radius: LAYOUT.radius,
            width: LAYOUT.width,
            mass: WHEEL_MASS,
            camber: 0.0,
            toe: 0.0,
            friction: Some(friction),
        },
    }
    .with_wheel_rates(WheelRates {
        load: carried * 9.81,
        rate: WHEEL_RATE,
        damping: 2.0 * DAMPING * (WHEEL_RATE * carried).sqrt(),
        travel: TRAVEL,
    })
    .map_err(Into::into)
}

/// Wheel on an upright that turns on the frame itself.
struct Fixed {
    upright: BodyHandle,
    wheel: BodyHandle,
    steer: JointHandle,
    spin: JointHandle,
}

enum Hanger {
    Sprung(suspension::Corner),
    Stiff(Fixed),
}

struct Corner {
    hanger: Hanger,
    castor: Castor,
    /// Sideways drift of a sprung wheel's tread.
    creep: Creep,
    /// Steering angle asked for (rad), and the part of the torque that adds up over time.
    angle: f64,
    held: f64,
}

/// One corner at the end of a step.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reading {
    /// Height of the wheel in the frame above rest (m).
    pub travel: f64,
    pub steer: f64,
    pub spin: f64,
    pub steer_rate: f64,
    pub steer_torque: f64,
    pub drive_torque: f64,
    /// Energy stored in spring and stops, and lost in damper and stops so far (J).
    pub stored: f64,
    pub lost: f64,
    /// Opening of the linkage (m).
    pub gap: f64,
}

pub struct Rover {
    pub body: BodyHandle,
    corners: Vec<Corner>,
    pub readings: [Reading; 4],
    /// Work of the drives and of the steering motors so far (J).
    pub work: [f64; 2],
}

/// Heading of a pose about +Y, measured in the ground plane.
pub fn yaw(pose: Transform) -> f64 {
    let ahead = pose.rotation * Vec3::X;
    (-ahead.z).atan2(ahead.x)
}

pub fn pose(world: &RigidWorld, body: BodyHandle) -> Transform {
    world.scene.body_pose(body).unwrap_or(Transform::IDENTITY)
}

impl Fixed {
    fn insert(
        world: &mut RigidWorld,
        frame: BodyHandle,
        castor: Castor,
        friction: f64,
    ) -> Result<Self> {
        let [x, z] = castor.pivot;
        let frame_pose = pose(world, frame);
        let turn = frame_pose.rotation;
        let axis = frame_pose.transform_point(Vec3::new(x, LAYOUT.radius - RIDE, z));
        let hub = axis + turn * Vec3::Z * castor.offset;
        let mass = UPRIGHT_MASS + 2.0 * ARM_MASS;
        let place = Transform::new(axis, turn);
        let upright = rigid::body(world, place, mass, Vec3::splat(0.01))?;
        let hinge = JointType::Revolute;
        let steer = rigid::joint(world, Some(frame), upright, hinge, axis, turn * Vec3::Y)?;
        let round = WHEEL_MASS * LAYOUT.radius * LAYOUT.radius;
        let place = Transform::new(hub, turn);
        let inertia = round * Vec3::new(0.27, 0.27, 0.5);
        let wheel = rigid::body(world, place, WHEEL_MASS, inertia)?;
        let mut tread = ColliderDesc::new(ColliderGeometry::Cylinder {
            half_height: 0.5 * LAYOUT.width,
            radius: LAYOUT.radius,
        });
        tread.parent = Some(wheel);
        tread.pose = Transform::new(Vec3::ZERO, Quat::from_rotation_x(FRAC_PI_2));
        tread.friction = friction;
        world.scene.insert_collider(tread)?;
        let spin = rigid::joint(world, Some(upright), wheel, hinge, hub, turn * -Vec3::Z)?;
        Ok(Self {
            upright,
            wheel,
            steer,
            spin,
        })
    }

    fn reading(&self, world: &RigidWorld, frame: BodyHandle) -> Result<Reading> {
        let upright = pose(world, self.upright).rotation;
        let ahead = pose(world, frame).rotation.inverse() * upright * Vec3::X;
        let wheel = world.scene.body_velocity(self.wheel)?.angular;
        let turning = world.scene.body_velocity(self.upright)?.angular;
        Ok(Reading {
            steer: (-ahead.z).atan2(ahead.x),
            spin: (wheel - turning).dot(upright * -Vec3::Z),
            ..Default::default()
        })
    }
}

impl Hanger {
    fn wheel(&self) -> BodyHandle {
        match self {
            Self::Sprung(c) => c.wheel,
            Self::Stiff(c) => c.wheel,
        }
    }

    fn bodies(&self) -> Vec<BodyHandle> {
        match self {
            Self::Sprung(c) => c.bodies(),
            Self::Stiff(c) => vec![c.upright, c.wheel],
        }
    }

    fn reading(&self, world: &RigidWorld, frame: BodyHandle) -> Result<Reading> {
        let c = match self {
            Self::Sprung(c) => c.reading(world)?,
            Self::Stiff(c) => return c.reading(world, frame),
        };
        Ok(Reading {
            travel: c.travel,
            steer: c.steer,
            spin: c.spin,
            steer_rate: c.steer_rate,
            steer_torque: c.steer_torque,
            drive_torque: 0.0,
            stored: c.spring_energy + c.stop_energy,
            lost: c.damper_loss + c.stop_loss,
            gap: c.gap,
        })
    }

    fn command(&self, world: &mut RigidWorld, angle: f64, torque: f64) -> Result<()> {
        match self {
            Self::Sprung(c) => {
                c.set_steer(world, angle)?;
                c.set_drive(world, torque)?;
            }
            Self::Stiff(c) => {
                let hold = JointMotor {
                    mode: JointTargetMode::Position,
                    target_position: angle,
                    stiffness: STEER_STIFFNESS,
                    damping: STEER_DAMPING,
                    max_force: STEER_TORQUE,
                    ..Default::default()
                };
                world
                    .scene
                    .set_joint_motor(c.steer, JointAxis::AngX, hold)?;
                world
                    .scene
                    .set_joint_feedforward(c.spin, JointAxis::AngX, torque)?;
            }
        }
        Ok(())
    }
}

impl Rover {
    /// Rover on its wheels on the ground at `at`, facing the X axis of `at`.
    pub fn build(
        world: &mut RigidWorld,
        at: Transform,
        mount: Mount,
        friction: f64,
    ) -> Result<Self> {
        let place = at.compose(&Transform::from_translation(Vec3::Y * RIDE));
        let inertia = rigid::box_inertia(BODY_MASS, Vec3::new(0.44, 0.09, 0.17));
        let body = world.scene.insert_body(BodyDesc {
            params: BodyParams::new().with_pose(place),
            additional_mass: Some(MassProperties {
                mass: BODY_MASS,
                local_com: Vec3::X * FORWARD,
                inertia: Mat3::from_diagonal(inertia),
            }),
            ..Default::default()
        })?;
        let belly = ColliderGeometry::Cuboid {
            half_extents: BELLY,
        };
        rigid::collider(world, body, belly, 0.3, 0.0)?;
        let load = 0.25 * MASS * 9.81;
        let creep = Creep::new(CORNERING * load, RELAXATION)?;
        let mut corners = Vec::new();
        for (front, right) in CORNERS {
            let castor = LAYOUT.castor(front, right);
            let hanger = match mount {
                Mount::Sprung => {
                    let linkage = wishbone(front, friction)?;
                    let linkage = if right { linkage } else { linkage.mirrored() };
                    Hanger::Sprung(linkage.insert(world, body)?)
                }
                Mount::Stiff => Hanger::Stiff(Fixed::insert(world, body, castor, friction)?),
            };
            corners.push(Corner {
                hanger,
                castor,
                creep,
                angle: 0.0,
                held: 0.0,
            });
        }
        let mut rover = Self {
            body,
            corners,
            readings: [Reading::default(); 4],
            work: [0.0; 2],
        };
        rover.read(world, 0.0)?;
        Ok(rover)
    }

    pub fn bodies(&self) -> Vec<BodyHandle> {
        let parts = self.corners.iter().flat_map(|c| c.hanger.bodies());
        std::iter::once(self.body).chain(parts).collect()
    }

    pub fn pose(&self, world: &RigidWorld) -> Transform {
        pose(world, self.body)
    }

    pub fn wheel(&self, k: usize) -> BodyHandle {
        self.corners[k].hanger.wheel()
    }

    /// Mass and centre of mass of the whole rover.
    pub fn centre(&self, world: &RigidWorld) -> Result<(f64, Vec3)> {
        let (mut sum, mut mass) = (Vec3::ZERO, 0.0);
        for b in self.bodies() {
            let m = world.scene.body_mass_properties(b)?.mass;
            sum += world.scene.body_world_com(b)? * m;
            mass += m;
        }
        Ok((mass, sum / mass))
    }

    /// Every number that a step changes, apart from the world.
    pub fn numbers(&mut self) -> Vec<&mut f64> {
        let mut out: Vec<&mut f64> = self.work.iter_mut().collect();
        for corner in &mut self.corners {
            out.extend([&mut corner.angle, &mut corner.held]);
            out.push(&mut corner.creep.slope);
        }
        for r in &mut self.readings {
            out.extend([&mut r.travel, &mut r.steer, &mut r.spin]);
            out.extend([&mut r.steer_rate, &mut r.steer_torque]);
            out.extend([&mut r.drive_torque, &mut r.stored, &mut r.lost, &mut r.gap]);
        }
        out
    }

    /// Reads every corner after a step of `h` and adds the work of its motors.
    pub fn read(&mut self, world: &RigidWorld, h: f64) -> Result<()> {
        for (corner, last) in self.corners.iter().zip(&mut self.readings) {
            let now = corner.hanger.reading(world, self.body)?;
            self.work[0] += last.drive_torque * 0.5 * (now.spin + last.spin) * h;
            self.work[1] += now.steer_torque * (now.steer - last.steer);
            *last = Reading {
                drive_torque: last.drive_torque,
                ..now
            };
        }
        Ok(())
    }

    /// Steers every wheel for the motion `steer` and drives it so that the body moves as `go`,
    /// both in the frame of the body, over the next `h` seconds. [`Self::read`] follows the step.
    pub fn drive(&mut self, world: &mut RigidWorld, steer: Twist, go: Twist, h: f64) -> Result<()> {
        for (corner, last) in self.corners.iter_mut().zip(&mut self.readings) {
            let now = *last;
            let wanted = corner.castor.angle(steer, corner.angle);
            let change = wrap(wanted.unwrap_or(corner.angle) - corner.angle);
            let change = change.clamp(-STEER_RATE * h, STEER_RATE * h);
            corner.angle += change;

            let rate = corner.castor.roll(go, now.steer, change / h) / LAYOUT.radius;
            let error = rate - now.spin;
            corner.held = (corner.held + DRIVE_GAINS[1] * error * h).clamp(-45.0, 45.0);
            let torque = DRIVE_GAINS[0] * error + corner.held;
            let torque = torque.clamp(-DRIVE_TORQUE, DRIVE_TORQUE);
            corner.hanger.command(world, corner.angle, torque)?;
            last.drive_torque = torque;
            if let Hanger::Sprung(c) = &corner.hanger {
                corner.creep.apply(world, c, h)?;
            }
        }
        Ok(())
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let frame = self.pose(world);
        draw_frame(canvas, frame);
        for (k, corner) in self.corners.iter().enumerate() {
            match &corner.hanger {
                Hanger::Sprung(c) => draw_sprung(canvas, world, frame, c),
                Hanger::Stiff(c) => {
                    draw_stiff(canvas, frame, pose(world, c.upright), corner.castor)
                }
            }
            draw_wheel(canvas, pose(world, self.wheel(k)));
        }
    }
}

/// Wishbones, coil spring with damper, toe link, carrier and upright of one corner.
fn draw_sprung(
    canvas: &mut Canvas,
    world: &RigidWorld,
    frame: Transform,
    corner: &suspension::Corner,
) {
    let Ok(points) = corner.points(world) else {
        return;
    };
    draw_linkage(canvas, &points, 1.0, [ARM_PAINT, SPRING_PAINT]);
    // Post that carries the upper end of the spring.
    let head = points.spring[0];
    let local = frame.inverse_transform_point(head);
    for along in [-0.07, 0.07] {
        let foot = Vec3::new(local.x + along, RAILS[1], local.z.signum() * WAIST);
        canvas.capsule(frame.transform_point(foot), head, 0.010, BLUE);
    }
}

/// Arms, rods, upright and coil spring of one wheel in the colours of arms and spring, with all
/// thicknesses times `size`.
pub fn draw_linkage(
    canvas: &mut Canvas,
    points: &suspension::CornerPoints,
    size: f64,
    [arm_paint, spring_paint]: [Color32; 2],
) {
    for [a, b, joint] in &points.arms {
        for bush in [a, b] {
            canvas.capsule(*bush, *joint, 0.0125 * size, arm_paint);
            let along = (*b - *a).normalize_or(Vec3::X) * (0.014 * size);
            canvas.cylinder(
                *bush - along,
                *bush + along,
                0.017 * size,
                palette::GRAPHITE,
            );
        }
        canvas.capsule(*a, *b, 0.010 * size, arm_paint);
        canvas.ball(*joint, 0.020 * size, palette::GRAPHITE);
    }
    for [a, b] in &points.rods {
        canvas.capsule(*a, *b, 0.006 * size, palette::STEEL);
    }
    let [low, high] = points.kingpin;
    canvas.cylinder(low, high, 0.019 * size, palette::VIOLET);
    let axis = (high - low).normalize_or(Vec3::Y);
    let middle = low + axis * axis.dot(points.hub - low);
    let half = axis * (0.035 * size);
    canvas.cylinder(middle - half, middle + half, 0.031 * size, palette::VIOLET);
    let end = points.hub - (points.hub - middle).normalize_or(Vec3::ZERO) * (0.03 * size);
    canvas.cylinder(middle, end, 0.026 * size, palette::VIOLET);
    draw_coil(canvas, points.spring, size, spring_paint);
}

/// Coil spring round its damper, from the body end to the arm end.
fn draw_coil(canvas: &mut Canvas, [head, foot]: [Vec3; 2], size: f64, paint: Color32) {
    let axis = foot - head;
    let length = axis.length();
    let down = axis / length.max(1e-9);
    let (seat, tube) = (0.030 * size, 0.13 * size);
    canvas.cylinder(head, head + down * tube, 0.019 * size, palette::IVORY);
    canvas.cylinder(head + down * tube, foot, 0.010 * size, palette::STEEL);
    for at in [head + down * seat, foot - down * seat] {
        let half = down * (0.004 * size);
        canvas.cylinder(at - half, at + half, 0.042 * size, palette::GRAPHITE);
    }
    for end in [head, foot] {
        canvas.ball(end, 0.014 * size, palette::GRAPHITE);
    }
    let u = down.cross(Vec3::X).normalize_or(Vec3::Z);
    let v = down.cross(u);
    let (turns, steps) = (6.0, 96);
    let point = |k: usize| {
        let s = k as f64 / steps as f64;
        let (sin, cos) = (TAU * turns * s).sin_cos();
        head + down * (seat + s * (length - 2.0 * seat)) + (u * cos + v * sin) * (0.034 * size)
    };
    for k in 0..steps {
        canvas.rod(point(k), point(k + 1), 0.0078 * size, 10, paint);
    }
}

/// Bars that hold a steering axis fixed to the frame.
fn draw_stiff(canvas: &mut Canvas, frame: Transform, upright: Transform, castor: Castor) {
    let [x, z] = castor.pivot;
    for (height, inner) in [(0.14, WAIST), (0.29, WAIST)] {
        let ball = upright.transform_point(Vec3::Y * (height - LAYOUT.radius));
        for along in [-0.5 * SPAN, 0.5 * SPAN] {
            let foot = Vec3::new(x + along, height - RIDE, z.signum() * inner);
            canvas.capsule(frame.transform_point(foot), ball, 0.013, palette::STEEL);
        }
        canvas.ball(ball, 0.02, palette::GRAPHITE);
    }
    let end = |y: f64, z: f64| upright.transform_point(Vec3::new(0.0, y, z));
    canvas.cylinder(end(-0.07, 0.0), end(0.09, 0.0), 0.022, palette::VIOLET);
    canvas.cylinder(
        end(0.0, 0.0),
        end(0.0, castor.offset),
        0.030,
        palette::VIOLET,
    );
}

/// Open frame of blue tubes with a battery and a computer inside.
fn draw_frame(canvas: &mut Canvas, frame: Transform) {
    let at = |x: f64, y: f64, z: f64| frame.transform_point(Vec3::new(x, y, z));
    let [low, high] = RAILS;
    let bays = [-0.52, -0.38, -0.13, 0.13, 0.38, 0.52];
    let mut tube = |a: Vec3, b: Vec3| canvas.capsule(a, b, 0.012, BLUE);
    for z in [-WAIST, WAIST] {
        for y in [low, high] {
            tube(at(-0.52, y, z), at(0.52, y, z));
        }
        for x in bays {
            tube(at(x, low, z), at(x, high, z));
        }
        for k in 1..4 {
            let (a, b) = if k % 2 == 0 { (high, low) } else { (low, high) };
            tube(at(bays[k], a, z), at(bays[k + 1], b, z));
        }
        // Both ends reach down to the lower arms.
        for end in [-1.0, 1.0] {
            for x in [0.38, 0.52] {
                tube(at(end * x, low, z), at(end * x, DEEP, z));
            }
            for y in [DEEP, UPPER] {
                tube(at(end * 0.38, y, z), at(end * 0.52, y, z));
            }
            tube(at(end * 0.13, low, z), at(end * 0.38, DEEP, z));
        }
    }
    for x in bays {
        for y in [low, high] {
            tube(at(x, y, -WAIST), at(x, y, WAIST));
        }
        if x.abs() > 0.3 {
            tube(at(x, DEEP, -WAIST), at(x, DEEP, WAIST));
        }
    }
    let battery = Vec3::new(0.145, 0.05, 0.12);
    outdoor::block(
        canvas,
        frame,
        Vec3::new(0.225, -0.018, 0.0),
        battery,
        palette::AMBER,
    );
    let brain = Vec3::new(0.09, 0.03, 0.10);
    outdoor::block(
        canvas,
        frame,
        Vec3::new(-0.25, -0.03, 0.0),
        brain,
        palette::IVORY,
    );
    let mast = at(0.33, high, 0.0);
    let head = at(0.33, high + 0.09, 0.0);
    canvas.capsule(mast, head, 0.014, palette::GRAPHITE);
    let eye = Vec3::new(0.33, high + 0.11, 0.0);
    outdoor::block(
        canvas,
        frame,
        eye,
        Vec3::new(0.022, 0.024, 0.075),
        palette::IVORY,
    );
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
    canvas.rod(
        at - half * 1.04,
        at + half * 1.04,
        0.60 * radius,
        40,
        palette::IVORY,
    );
    canvas.rod(
        at - half * 1.10,
        at + half * 1.10,
        0.20 * radius,
        24,
        palette::GRAPHITE,
    );
    for i in 0..5 {
        let turn = Quat::from_rotation_z(f64::from(i) * TAU / 5.0);
        let spoke = pose.compose(&Transform::new(turn * (Vec3::X * 0.39 * radius), turn));
        let colour = if i == 0 {
            palette::CORAL
        } else {
            palette::STEEL
        };
        canvas.cuboid(
            spoke,
            Vec3::new(0.17 * radius, 0.05 * radius, 0.545 * width),
            colour,
        );
    }
    let count = 22;
    for i in 0..count {
        for side in [-1.0, 1.0] {
            let shift = if side > 0.0 { 0.5 } else { 0.0 };
            let angle = (f64::from(i) + shift) * TAU / f64::from(count);
            let turn = Quat::from_rotation_z(angle);
            let place = turn * (Vec3::X * (radius - 0.012)) + Vec3::Z * (side * 0.25 * width);
            let slant = turn * Quat::from_rotation_x(side * 0.45);
            let bar = pose.compose(&Transform::new(place, slant));
            canvas.cuboid(bar, Vec3::new(0.012, 0.0085, 0.27 * width), outdoor::RUBBER);
        }
    }
}
