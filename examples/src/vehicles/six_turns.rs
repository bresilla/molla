//! Six small vehicles, each with its own way of turning, drive the same task.

use super::rover::machine::draw_linkage;
use super::rover::small::{ARM_MASS, KINGPIN, Small, UPRIGHT_MASS, draw_axle};
use crate::harness::follow::{Filmed, passing};
use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::steering::{Castor, Pilot, Plan, Twist, ease, wrap};
use crate::harness::tone;
use crate::render::draw::Camera;
use molla_core::{Pack, SavedState, Unpack};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_solvers::suspension::Corner;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::path::PathBuf;

pub const SPEC: Spec = Spec {
    name: "six_turns",
    about: "Six small vehicles of equal weight drive out and come back, each with its own way of turning.",
    look_for: "the paths on the ground: a wide arc, a tight arc, a slide to the side without any turn, and a turn on the spot. The vehicle with fixed wheels must drag them sideways and needs by far the most energy.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], FAR[0], FAR[1], FAR[2])),
    seconds: 21.5,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

/// Distance (m), yaw and pitch of the view over all tracks and of the one close to the turning wheels.
const FAR: [f64; 3] = [12.6, 1.27, 0.60];
const NEAR: [f64; 3] = [1.9, 0.80, 0.28];
/// Times (s) at which the camera begins to go down, to pass from the skidding vehicle to the bending
/// one, and to rise again; and how long each of these moves takes.
const MOVES: [f64; 3] = [3.4, 8.5, 12.2];
const TAKES: [f64; 3] = [3.0, 1.75, 3.0];

const RATE: f64 = 480.0;
const INNER: usize = 4;
const FRICTION: f64 = 0.8;
const SPEED: f64 = 0.5;
/// Straight way out before the turn (m).
const OUT: f64 = 2.6;
/// Half the wheelbase and half the track (m).
const REACH: f64 = 0.30;
const SIDE: f64 = 0.25;
const RADIUS: f64 = 0.12;
const WIDTH: f64 = 0.06;
const SPRINGS: [Color32; 2] = [palette::GRAPHITE, palette::ROSE];
const BODY_MASS: f64 = 24.0;
const WHEEL_MASS: f64 = 1.2;
/// Height of the body centre.
const RIDE: f64 = 0.17;
/// Radius of the path of the vehicle middle, by kind.
const WIDE: f64 = 1.05;
const TIGHT: f64 = 0.52;
const HINGED: f64 = 0.72;
const SPACING: f64 = 1.7;
const DRIVE_TORQUE: f64 = 25.0;
const DRIVE_GAINS: [f64; 2] = [3.0, 20.0];
const STEER_RATE: f64 = 2.5;
/// Time over which the added-up part of a drive torque fades (s).
const FADE: f64 = 0.4;
/// Wished turning rates at which fixed wheels begin and end a correction on a straight line, and
/// the least rate of such a correction (rad/s).
const CORRECT: [f64; 2] = [0.10, 0.02];
const LEAST_SKID: f64 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Front,
    Four,
    Slide,
    Skid,
    Hinge,
    Spot,
}

/// Vehicles from left to right, with their names and colours.
const FLEET: [(Kind, &str, Color32); 6] = [
    (Kind::Front, "front wheels steer", palette::CORAL),
    (Kind::Four, "all four steer", palette::AMBER),
    (Kind::Slide, "slides, never turns", palette::LIME),
    (Kind::Skid, "fixed wheels, skids", palette::SKY),
    (Kind::Hinge, "bends in the middle", palette::VIOLET),
    (Kind::Spot, "turns on the spot", palette::TEAL),
];

/// World velocity at `speed` along `yaw`, turning at `turn`.
fn along(speed: f64, yaw: f64, turn: f64) -> [f64; 3] {
    [speed * yaw.cos(), -speed * yaw.sin(), turn]
}

impl Kind {
    /// The task: out, round or across, and back over the starting line.
    fn plan(self, at: [f64; 2]) -> Plan {
        let mut plan = Plan::new(at, 0.0);
        let ahead = along(1.0, 0.0, 0.0);
        plan.stand(0.6, ahead);
        plan.go(0.8, Some(ahead), |u, yaw| along(SPEED * ease(u), yaw, 0.0));
        plan.go((OUT - 0.2) / SPEED, None, |_, yaw| along(SPEED, yaw, 0.0));
        let stop = |plan: &mut Plan| {
            plan.go(0.8, Some(ahead), |u, yaw| {
                along(SPEED * (1.0 - ease(u)), yaw, 0.0)
            });
        };
        let mut back = SPEED;
        match self {
            Self::Front => arc(&mut plan, WIDE, 0.2),
            Self::Four | Self::Skid => arc(&mut plan, TIGHT, 0.12),
            Self::Hinge => arc(&mut plan, HINGED, 0.35),
            Self::Slide => {
                stop(&mut plan);
                let aside = [0.0, 1.0, 0.0];
                plan.stand(0.8, aside);
                let seconds = 2.0 * TIGHT / SPEED * 1.25;
                plan.go(seconds, Some(aside), |u, _| {
                    let speed = SPEED * ease(u / 0.2) * ease((1.0 - u) / 0.2);
                    [0.0, speed, 0.0]
                });
                plan.stand(0.8, ahead);
                back = -SPEED;
            }
            Self::Spot => {
                stop(&mut plan);
                let round = [0.0, 0.0, -1.0];
                plan.stand(0.6, round);
                plan.go(PI / 1.2 * 1.25, Some(round), |u, _| {
                    [0.0, 0.0, -1.2 * ease(u / 0.2) * ease((1.0 - u) / 0.2)]
                });
                plan.stand(0.6, along(1.0, PI, 0.0));
            }
        }
        if matches!(self, Self::Slide | Self::Spot) {
            let steer = along(back, plan.yaw, 0.0);
            plan.go(0.8, Some(steer), |u, yaw| along(back * ease(u), yaw, 0.0));
        }
        let home = (plan.at[0] - at[0]) / SPEED;
        plan.go(home, None, |_, yaw| along(back, yaw, 0.0));
        let steer = along(back, plan.yaw, 0.0);
        plan.go(0.8, Some(steer), |u, yaw| {
            along(back * (1.0 - ease(u)), yaw, 0.0)
        });
        plan.stand(0.4, steer);
        plan
    }

    /// Motion of the vehicle middle, in its own frame, that its wheels can follow without
    /// dragging, for the motion `wanted` at the point that follows the plan. A vehicle that
    /// cannot slide aside turns toward its plan instead.
    fn possible(self, wanted: Twist) -> Twist {
        if matches!(self, Self::Slide | Self::Spot) {
            return wanted;
        }
        let turn = wanted.turn - 2.5 * wanted.right * wanted.ahead.signum();
        let right = if self == Self::Front {
            -turn * REACH
        } else {
            0.0
        };
        Twist {
            right,
            turn,
            ..wanted
        }
    }

    /// Times in the plan at which the way out ends and the way back begins.
    fn round(self) -> [f64; 2] {
        let seconds = match self {
            Self::Front => PI * WIDE / SPEED / 0.8,
            Self::Four | Self::Skid => PI * TIGHT / SPEED / 0.88,
            Self::Hinge => PI * HINGED / SPEED / 0.65,
            Self::Slide => 0.8 + 0.8 + 2.0 * TIGHT / SPEED * 1.25 + 0.8,
            Self::Spot => 0.8 + 0.6 + PI / 1.2 * 1.25 + 0.6,
        };
        let out = 1.4 + (OUT - 0.2) / SPEED;
        [out, out + seconds]
    }

    fn steers(self, front: bool) -> bool {
        match self {
            Self::Front => front,
            Self::Four | Self::Slide | Self::Spot => true,
            Self::Skid | Self::Hinge => false,
        }
    }
}

/// Half a circle to the right with the turning rate rising and falling over the share
/// `ramp` of the time.
fn arc(plan: &mut Plan, radius: f64, ramp: f64) {
    let rate = SPEED / radius;
    plan.go(PI / rate / (1.0 - ramp), None, |u, yaw| {
        along(SPEED, yaw, -rate * ease(u / ramp) * ease((1.0 - u) / ramp))
    });
}

struct Wheel {
    corner: Corner,
    castor: Castor,
    angle: f64,
    held: f64,
}

struct Cart {
    kind: Kind,
    colour: Color32,
    /// One body, or front and rear half.
    parts: Vec<BodyHandle>,
    hinge: Option<JointHandle>,
    bend: f64,
    wheels: Vec<Wheel>,
    plan: Plan,
    pilot: Pilot,
    trail: Vec<Vec3>,
    /// Power of all motors now, smoothed (W), and the work of drive and steering (J).
    power: f64,
    work: f64,
    /// Work before, during and after the turn, by its times in the plan, and the same with the
    /// braking of single wheels taken off (J).
    legs: [[f64; 2]; 3],
    round: [f64; 2],
    /// Angle turned back and forth after the turn (rad).
    wobble: f64,
    /// Whether fixed wheels are skidding back onto a straight line.
    correcting: bool,
    /// Work and turned angle over the middle of the turn.
    steady: [f64; 2],
    home: Option<f64>,
}

struct Race {
    /// Every vehicle drives in a world of its own.
    carts: Vec<(RigidWorld, Cart)>,
    time: f64,
    history: Vec<(f64, [f64; 6])>,
    /// Folder named by `SIX_STATES` with one file per picture, and whether it holds all of them. A
    /// complete folder is only drawn.
    states: Option<PathBuf>,
    drawn: bool,
    path: Filmed,
}

/// File of picture `k` in `folder`.
fn file(folder: &std::path::Path, k: usize) -> PathBuf {
    folder.join(format!("{k:05}.state"))
}

fn pose(world: &RigidWorld, body: BodyHandle) -> Transform {
    world.scene.body_pose(body).unwrap_or(Transform::IDENTITY)
}

/// Angle about +Y of `child` against `parent`.
fn turned(parent: Transform, child: Transform) -> f64 {
    let ahead = parent.rotation.inverse() * child.rotation * Vec3::X;
    (-ahead.z).atan2(ahead.x)
}

fn motor(world: &mut RigidWorld, joint: JointHandle, motor: JointMotor) -> Result<()> {
    Ok(world.scene.set_joint_motor(joint, JointAxis::AngX, motor)?)
}

/// Steering motor that holds `angle`.
fn holding(angle: f64) -> JointMotor {
    JointMotor {
        mode: JointTargetMode::Position,
        target_position: angle,
        stiffness: 400.0,
        damping: 14.0,
        max_force: 60.0,
        ..Default::default()
    }
}

impl Cart {
    fn build(world: &mut RigidWorld, k: usize) -> Result<Self> {
        let (kind, _, colour) = FLEET[k];
        let z = (2.5 - k as f64) * SPACING;
        let at = Vec3::new(0.0, RIDE, z);
        let halves = if kind == Kind::Hinge { 2 } else { 1 };
        let mass = BODY_MASS / halves as f64;
        let mut parts = Vec::new();
        for half in 0..halves {
            let shift = if halves == 1 {
                0.0
            } else {
                0.2 - 0.4 * half as f64
            };
            let long = if halves == 1 { 0.36 } else { 0.16 };
            let inertia = rigid::box_inertia(mass, Vec3::new(long, 0.05, 0.08));
            let place = Transform::from_translation(at + Vec3::X * shift);
            parts.push(rigid::body(world, place, mass, inertia)?);
        }
        let hinge = match parts[..] {
            [front, rear] => Some(rigid::joint(
                world,
                Some(front),
                rear,
                JointType::Revolute,
                at,
                Vec3::Y,
            )?),
            _ => None,
        };
        let mut wheels = Vec::new();
        for (front, side) in [(true, -1.0), (true, 1.0), (false, -1.0), (false, 1.0)] {
            let part = usize::from(halves == 2 && !front);
            let along = if front { REACH } else { -REACH };
            let local = along - pose(world, parts[part]).position.x;
            let linkage = Small {
                x: local,
                ride: RIDE,
                front,
                steers: kind.steers(front),
                carried: BODY_MASS,
                side: SIDE,
                radius: RADIUS,
                width: WIDTH,
                mass: WHEEL_MASS,
                friction: Some(FRICTION),
            }
            .wishbone()?;
            let linkage = if side > 0.0 {
                linkage
            } else {
                linkage.mirrored()
            };
            let corner = linkage.insert(world, parts[part])?;
            let steers = kind.steers(front);
            wheels.push(Wheel {
                corner,
                castor: Castor {
                    pivot: [along, side * if steers { KINGPIN } else { SIDE }],
                    offset: if steers { side * (SIDE - KINGPIN) } else { 0.0 },
                    reach: 1.7,
                },
                angle: 0.0,
                held: 0.0,
            });
        }
        Ok(Self {
            kind,
            colour,
            parts,
            hinge,
            bend: 0.0,
            wheels,
            plan: kind.plan([if kind == Kind::Front { -REACH } else { 0.0 }, z]),
            pilot: Pilot::default(),
            trail: Vec::new(),
            power: 0.0,
            work: 0.0,
            legs: [[0.0; 2]; 3],
            round: kind.round(),
            wobble: 0.0,
            correcting: false,
            steady: [0.0; 2],
            home: None,
        })
    }

    /// Every number that the pictures and the checks show, apart from the world.
    fn numbers(&mut self) -> Vec<&mut f64> {
        let pilot = &mut self.pilot;
        let mut out = vec![&mut pilot.clock, &mut pilot.lag, &mut pilot.most_lag];
        out.extend([&mut self.bend, &mut self.power, &mut self.work]);
        out.push(&mut self.wobble);
        out.extend(self.legs.iter_mut().flatten());
        out.extend(&mut self.steady);
        for wheel in &mut self.wheels {
            out.extend([&mut wheel.angle, &mut wheel.held]);
        }
        out
    }

    /// Point that follows the plan, and the heading: the middle; with front steering the rear
    /// axle; of the bent vehicle the hinge and the mean heading of both halves.
    fn place(&self, world: &RigidWorld) -> (Vec3, f64) {
        let first = pose(world, self.parts[0]);
        let ahead = first.rotation * Vec3::X;
        let yaw = (-ahead.z).atan2(ahead.x);
        match self.parts.get(1) {
            Some(&rear) => {
                let bend = turned(first, pose(world, rear));
                (first.transform_point(-Vec3::X * 0.2), yaw + 0.5 * bend)
            }
            None if self.kind == Kind::Front => (first.transform_point(-Vec3::X * REACH), yaw),
            None => (first.position, yaw),
        }
    }

    fn drive(&mut self, world: &mut RigidWorld, h: f64) -> Result<()> {
        let (at, yaw) = self.place(world);
        let [steer, go] = self.pilot.step(&self.plan, [at.x, at.z], yaw, h);
        let (steer, mut go) = (self.kind.possible(steer), self.kind.possible(go));
        if self.kind == Kind::Skid {
            // On a straight line the wheels roll alike until a correction is worth a skid, which is
            // then a short and proper one.
            let straight = self.plan.at(self.pilot.clock).speed[2].abs() < 0.02;
            let wish = go.turn.abs();
            self.correcting = wish > CORRECT[usize::from(self.correcting)];
            if straight {
                let least = if self.correcting {
                    wish.max(LEAST_SKID)
                } else {
                    0.0
                };
                go.turn = least.copysign(go.turn);
            }
            go.turn *= 1.0 + (REACH / SIDE).powi(2);
        }
        let (mut power, mut net) = (0.0, 0.0);
        let mut bending = 0.0;
        if let [front, rear] = self.parts[..] {
            // Both halves point along the circle at their axles.
            let curve = if steer.ahead.abs() > 0.05 {
                (steer.turn / steer.ahead).clamp(-1.6, 1.6)
            } else {
                0.0
            };
            let wanted = -2.0 * (curve * REACH).clamp(-0.6, 0.6).asin();
            let change = (wanted - self.bend).clamp(-STEER_RATE * h, STEER_RATE * h);
            self.bend += change;
            let joint = self.hinge.ok_or("no hinge")?;
            motor(world, joint, holding(self.bend))?;
            let speeds = [front, rear].map(|b| world.scene.body_velocity(b).map(|v| v.angular.y));
            let [a, b] = speeds;
            let bend = turned(pose(world, front), pose(world, rear));
            let rate = b? - a?;
            let torque = (400.0 * (self.bend - bend) - 14.0 * rate).clamp(-60.0, 60.0);
            bending = change / h;
            power += (torque * rate).max(0.0);
        }
        for wheel in &mut self.wheels {
            let now = wheel.corner.reading(world)?;
            let mut change = 0.0;
            if wheel.corner.steer.is_some() {
                let wanted = wheel
                    .castor
                    .angle(steer, wheel.angle)
                    .unwrap_or(wheel.angle);
                change = wrap(wanted - wheel.angle).clamp(-STEER_RATE * h, STEER_RATE * h);
                wheel.angle += change;
                wheel.corner.set_steer(world, wheel.angle)?;
                power += (now.steer_torque * now.steer_rate).max(0.0);
            }
            let roll = match self.hinge {
                // While the vehicle bends, its halves turn at different rates.
                Some(_) => {
                    let [along, aside] = wheel.castor.pivot;
                    let turn = go.turn - 0.5 * along.signum() * bending;
                    go.ahead * (self.bend * 0.5).cos() + turn * aside
                }
                None => wheel.castor.roll(go, now.steer, change / h),
            };
            let error = roll / RADIUS - now.spin;
            // The part that adds up fades, so wheels at rest against each other let go.
            wheel.held += (DRIVE_GAINS[1] * error - wheel.held / FADE) * h;
            let torque = DRIVE_GAINS[0] * error + wheel.held;
            let torque = torque.clamp(-DRIVE_TORQUE, DRIVE_TORQUE);
            wheel.corner.set_drive(world, torque)?;
            power += (torque * now.spin).max(0.0);
            net += torque * now.spin;
        }
        self.work += power * h;
        self.power += (power - self.power) * h / 0.15;
        let turn = world.scene.body_velocity(self.parts[0])?.angular.y;
        let leg = self.round.iter().filter(|t| self.pilot.clock > **t).count();
        self.legs[leg][0] += power * h;
        self.legs[leg][1] += net * h;
        if leg == 2 {
            self.wobble += turn.abs() * h;
        }
        if self.kind == Kind::Skid && (0.25 * PI..0.75 * PI).contains(&yaw.abs()) {
            self.steady[0] += net * h;
            self.steady[1] += turn.abs() * h;
        }
        Ok(())
    }

    fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let dark = palette::GRAPHITE;
        for (k, &part) in self.parts.iter().enumerate() {
            let frame = pose(world, part);
            let half = if self.parts.len() == 1 {
                Vec3::new(0.36, 0.035, 0.062)
            } else {
                Vec3::new(0.15, 0.035, 0.062)
            };
            outdoor::block(canvas, frame, Vec3::Y * 0.045, half, self.colour);
            if k == 0 {
                let nose = Vec3::new(half.x - 0.05, 0.10, 0.0);
                outdoor::block(
                    canvas,
                    frame,
                    nose,
                    Vec3::new(0.045, 0.022, 0.055),
                    palette::IVORY,
                );
            }
            for x in [-REACH, REACH] {
                let local = x - if self.parts.len() == 1 {
                    0.0
                } else {
                    0.2 - 0.4 * k as f64
                };
                if local.abs() < half.x {
                    draw_axle(canvas, frame, local, self.colour);
                }
            }
        }
        if self.hinge.is_some() {
            let at = self.place(world).0;
            canvas.cylinder(at - Vec3::Y * 0.07, at + Vec3::Y * 0.10, 0.03, dark);
        }
        for wheel in &self.wheels {
            if let Ok(points) = wheel.corner.points(world) {
                draw_linkage(canvas, &points, 0.6, SPRINGS);
            }
            let hub = pose(world, wheel.corner.wheel);
            outdoor::wheel(canvas, hub, RADIUS, WIDTH, palette::IVORY);
            outdoor::lugs(canvas, hub, RADIUS, WIDTH, 16);
        }
    }
}

/// Energy per angle turned (J/rad) of a vehicle on fixed wheels that turns slowly: every wheel
/// carries a quarter of the weight and drags across at the turning rate times half the
/// wheelbase. The side forces hold the turn back and the drive forces at half the track must
/// make up for them, so the friction points along `atan(wheelbase / track)`, and so does the
/// sliding.
fn drag_per_angle() -> f64 {
    let weight = (BODY_MASS + 4.0 * (UPRIGHT_MASS + WHEEL_MASS + 2.0 * ARM_MASS)) * 9.81;
    FRICTION * weight * REACH * (1.0 + (REACH / SIDE).powi(2)).sqrt()
}

impl Race {
    /// Moves every vehicle on by `count` steps of `h`.
    fn run(&mut self, count: usize, h: f64) -> Result<()> {
        let missed = self.carts.par_iter_mut().find_map_any(|(world, cart)| {
            for _ in 0..count {
                if let Err(e) = cart.drive(world, h) {
                    return Some(e.to_string());
                }
                if let Err(e) = world.step(h) {
                    return Some(e.to_string());
                }
            }
            None
        });
        missed.map_or(Ok(()), |e| Err(e.into()))
    }

    fn to_bytes(&mut self) -> Result<Vec<u8>> {
        let mut state = SavedState::new();
        for (k, (world, cart)) in self.carts.iter_mut().enumerate() {
            let mut pack = Pack::new();
            for value in cart.numbers() {
                pack.reals(&[*value]);
            }
            state.put(&format!("cart {k}"), pack.finish());
            state.put(&format!("world {k}"), world.save()?);
        }
        Ok(state.to_bytes())
    }

    fn take(&mut self, bytes: &[u8]) -> Result<()> {
        let state = SavedState::from_bytes(bytes)?;
        for (k, (world, cart)) in self.carts.iter_mut().enumerate() {
            let mut numbers = Unpack::new(state.part(&format!("cart {k}"))?);
            for value in cart.numbers() {
                [*value] = numbers.reals()?;
            }
            numbers.end()?;
            world.restore(state.part(&format!("world {k}"))?)?;
        }
        Ok(())
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let mut carts = Vec::new();
    for k in 0..FLEET.len() {
        let mut world = RigidWorld::new()?;
        world.solver.substeps = INNER;
        rigid::ground(&mut world, FRICTION)?;
        let cart = Cart::build(&mut world, k)?;
        carts.push((world, cart));
    }
    let states = std::env::var_os("SIX_STATES").map(PathBuf::from);
    let mut drawn = false;
    if let Some(folder) = &states {
        std::fs::create_dir_all(folder)?;
        drawn = file(folder, (SPEC.seconds * 30.0).round() as usize - 1).exists();
    }
    let mut race = Race {
        carts,
        time: 0.0,
        history: Vec::new(),
        drawn,
        path: Filmed::new(1.0 / 30.0),
        states,
    };
    race.path.add(race.camera());
    Ok(Box::new(race))
}

impl Race {
    fn camera(&self) -> Camera {
        let [down, pass, rise] =
            std::array::from_fn(|k| passing((self.time - MOVES[k]) / TAKES[k]));
        let close = down - rise;
        let [skid, hinge] = [3, 4].map(|k| {
            let (world, cart) = &self.carts[k];
            cart.place(world).0.with_y(0.12)
        });
        let near = skid + (hinge - skid) * pass;
        let far = Vec3::new(1.5, 0.0, 1.75);
        let mix = |k: usize| FAR[k] + (NEAR[k] - FAR[k]) * close;
        Camera {
            yaw: mix(1),
            pitch: mix(2),
            distance: FAR[0] * (NEAR[0] / FAR[0]).powf(close),
            target: far + (near - far) * close,
        }
    }

    fn panel(&self) -> Panel {
        let (width, height) = (560, 960);
        let mut sheet = Sheet::new(width, height).with_letters(21.0);
        let most = 650.0;
        sheet.text(24, 18, "energy used so far", tone::INK);
        for (k, ((_, cart), (_, name, colour))) in self.carts.iter().zip(FLEET).enumerate() {
            let top = 58 + 76 * k;
            sheet.text(24, top, name, tone::INK);
            sheet.text(430, top, format!("{:5.0} J", cart.work), tone::INK);
            let long = (cart.work / most).clamp(0.0, 1.0) * (width - 48) as f64;
            sheet.fill(Area(24, top + 32, width - 48, 18), tone::GRID);
            sheet.fill(Area(24, top + 32, long as usize, 18), colour);
        }
        let area = Area(70, 570, width - 94, 330);
        sheet.text(24, 530, "power (W)", tone::INK);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 160.0),
            x_ticks: &[0.0, 5.0, 10.0, 15.0, 20.0],
            y_ticks: &[0.0, 50.0, 100.0, 150.0],
        };
        let map = sheet.axes(area, &axes);
        for (k, (_, _, colour)) in FLEET.into_iter().enumerate() {
            let points = self.history.iter().map(|(t, p)| (*t, p[k]));
            sheet.curve(area, &map, points, 3.0, colour);
        }
        sheet.into_panel("What each turn costs")
    }
}

impl Scene for Race {
    fn step(&mut self, dt: f64) -> Result<()> {
        let count = (dt * RATE).round().max(1.0);
        let kept = self
            .states
            .as_ref()
            .map(|f| file(f, self.history.len() + 1));
        match kept.filter(|_| self.drawn) {
            Some(kept) => self.take(&std::fs::read(kept)?)?,
            None => self.run(count as usize, dt / count)?,
        }
        if let Some(folder) = self.states.clone().filter(|_| !self.drawn) {
            let bytes = self.to_bytes()?;
            std::fs::write(file(&folder, self.history.len() + 1), bytes)?;
        }
        self.time += dt;
        for (world, cart) in &mut self.carts {
            let at = cart.place(world).0;
            if cart
                .trail
                .last()
                .is_none_or(|p| p.distance(at.with_y(0.004)) > 0.02)
            {
                cart.trail.push(at.with_y(0.004));
            }
            let over = cart.pilot.clock >= cart.plan.seconds() - 0.45;
            if over && cart.home.is_none() {
                cart.home = Some(self.time);
            }
        }
        let power = std::array::from_fn(|k| self.carts[k].1.power);
        self.history.push((self.time, power));
        self.path.add(self.camera());
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        canvas.ground(|canvas| {
            let wide = 3.0 * SPACING + 0.3;
            for x in [0.0, OUT + 0.5] {
                let half = Vec3::new(0.02, 0.0015, wide);
                let line = Transform::from_translation(Vec3::new(x, 0.0015, 0.4));
                canvas.cuboid(line, half, palette::STEEL);
            }
            for (_, cart) in &self.carts {
                canvas.polyline(&cart.trail, 0.016, cart.colour);
            }
        });
        canvas.hero(|canvas| {
            for (world, cart) in &self.carts {
                cart.draw(world, canvas);
            }
        });
        canvas.side = Some(0.3);
        canvas.panel(self.panel());
        canvas.text("same weight, same speed, one motor per wheel; braking gives nothing back");
        if self.time > SPEC.seconds - 2.0 {
            let [skid, hinge] = [3, 4].map(|k| self.carts[k].1.work);
            canvas.text(format!(
                "there and back: fixed wheels {skid:.0} J, bends in the middle {hinge:.0} J"
            ));
            let turn = self.carts[3].1.legs[1][1];
            let hand = PI * drag_per_angle();
            canvas.text(format!(
                "turn on fixed wheels: {turn:.0} J, by hand friction x load x way {hand:.0} J"
            ));
        }
        let camera = self.camera();
        canvas.focus = Some(camera.target);
        canvas.camera = Some(camera);
    }

    fn rows(&self) -> Option<RowTotals> {
        let mut all = RowTotals::default();
        for (world, _) in &self.carts {
            let one = world.row_totals();
            all.steps += one.steps;
            all.unconverged += one.unconverged;
            all.rows_unconverged += one.rows_unconverged;
            all.newton_unconverged += one.newton_unconverged;
            all.impacts_unconverged += one.impacts_unconverged;
            all.stalled_moves += one.stalled_moves;
            all.solves += one.solves;
            all.exact += one.exact;
            all.residual = all.residual.max(one.residual);
            all.newton_error = all.newton_error.max(one.newton_error);
        }
        Some(all)
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.carts.iter().all(|(world, _)| rigid::finite(world)),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut out = vec![self.path.check()];
        for ((world, cart), (kind, name, _)) in self.carts.iter().zip(FLEET) {
            let (at, yaw) = cart.place(world);
            let wanted = if kind == Kind::Slide { 0.0 } else { PI };
            let off = [cart.plan.at[0] - at.x, cart.plan.at[1] - at.z];
            let far = 1e3 * off[0].hypot(off[1]);
            out.push(Check::at_most(
                format!("{name}: end off the plan"),
                far,
                60.0,
                "mm",
            ));
            let turn = wrap(yaw - wanted).abs().to_degrees();
            out.push(Check::at_most(
                format!("{name}: heading at the end off"),
                turn,
                3.0,
                "deg",
            ));
            out.push(Check::note(format!("{name}: energy"), cart.work, "J"));
            for (leg, [used, net]) in ["out", "turn", "back"].into_iter().zip(cart.legs) {
                out.push(Check::note(format!("{name}: {leg}, used"), used, "J"));
                out.push(Check::note(
                    format!("{name}: {leg}, drives alone, net"),
                    net,
                    "J",
                ));
            }
            out.push(Check::note(
                format!("{name}: turning on the way back"),
                cart.wobble,
                "rad",
            ));
        }
        let skid = &self.carts[3].1;
        let measured = skid.steady[0] / skid.steady[1].max(1e-9);
        let rest = self.carts.iter().filter(|c| c.1.kind != Kind::Skid);
        let next = rest.map(|c| c.1.work).fold(0.0, f64::max);
        let turn = PI * drag_per_angle();
        out.push(Check::within(
            "skid: energy of the whole turn off friction x load x way",
            100.0 * (skid.legs[1][1] / turn - 1.0),
            20.0,
            "%",
        ));
        out.push(Check::note("skid: friction x load x way", turn, "J"));
        out.push(Check::within(
            "skid: energy per angle off the hand formula",
            100.0 * (measured / drag_per_angle() - 1.0),
            10.0,
            "%",
        ));
        out.push(Check::at_least(
            "skid: energy over the next highest",
            skid.work / next,
            2.0,
            "",
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_vehicle_ends_on_its_starting_line() {
        for (kind, name, _) in FLEET {
            let plan = kind.plan([0.0; 2]);
            assert!(plan.at[0].abs() < 0.25, "{name}: {:?}", plan.at);
            assert!(plan.seconds() < SPEC.seconds, "{name}: {}", plan.seconds());
            let turned = if kind == Kind::Slide { 0.0 } else { PI };
            assert!(wrap(plan.yaw - turned).abs() < 0.03, "{name}: {}", plan.yaw);
        }
    }
}
