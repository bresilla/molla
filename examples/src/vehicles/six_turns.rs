//! Six small vehicles, each with its own way of turning, drive the same task.

use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::steering::{Castor, Pilot, Plan, Twist, ease, wrap};
use crate::harness::tone;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;
use std::f64::consts::{FRAC_PI_2, PI};

pub const SPEC: Spec = Spec {
    name: "six_turns",
    about: "Six small vehicles of equal weight drive out and come back, each with its own way of turning.",
    look_for: "the paths on the ground: a wide arc, a tight arc, a slide to the side without any turn, and a turn on the spot. The vehicle with fixed wheels must drag them sideways and needs by far the most energy.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 13.0, 0.9, 0.62)),
    seconds: 19.0,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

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
const BODY_MASS: f64 = 24.0;
const WHEEL_MASS: f64 = 1.2;
const UPRIGHT_MASS: f64 = 0.4;
/// Height of the body centre.
const RIDE: f64 = 0.17;
/// Radius of the path of the vehicle middle, by kind.
const WIDE: f64 = 1.05;
const TIGHT: f64 = 0.52;
const HINGED: f64 = 0.72;
const SPACING: f64 = 1.9;
const DRIVE_TORQUE: f64 = 25.0;
const DRIVE_GAINS: [f64; 2] = [2.5, 12.0];
const STEER_RATE: f64 = 2.5;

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
            Self::Front => arc(&mut plan, WIDE),
            Self::Four | Self::Skid => arc(&mut plan, TIGHT),
            Self::Hinge => arc(&mut plan, HINGED),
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
        let turn = wanted.turn - 1.5 * wanted.right * wanted.ahead.signum();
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

    fn steers(self, front: bool) -> bool {
        match self {
            Self::Front => front,
            Self::Four | Self::Slide | Self::Spot => true,
            Self::Skid | Self::Hinge => false,
        }
    }
}

/// Half a circle to the right with the turning rate rising and falling smoothly.
fn arc(plan: &mut Plan, radius: f64) {
    let (rate, ramp) = (SPEED / radius, 0.12);
    plan.go(PI / rate / (1.0 - ramp), None, |u, yaw| {
        along(SPEED, yaw, -rate * ease(u / ramp) * ease((1.0 - u) / ramp))
    });
}

struct Wheel {
    /// Body part the wheel hangs on, 0 or 1.
    part: usize,
    upright: BodyHandle,
    body: BodyHandle,
    steer: Option<JointHandle>,
    spin: JointHandle,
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
    /// Work and turned angle over the middle of the turn.
    steady: [f64; 2],
    home: Option<f64>,
}

struct Race {
    world: RigidWorld,
    carts: Vec<Cart>,
    time: f64,
    history: Vec<(f64, [f64; 6])>,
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
        let z = (k as f64 - 2.5) * SPACING;
        let at = Vec3::new(0.0, RIDE, z);
        let halves = if kind == Kind::Hinge { 2 } else { 1 };
        let fixed = [true, false].into_iter().filter(|f| !kind.steers(*f)).count();
        let mass = (BODY_MASS + 2.0 * UPRIGHT_MASS * fixed as f64) / halves as f64;
        let mut parts = Vec::new();
        for half in 0..halves {
            let shift = if halves == 1 { 0.0 } else { 0.2 - 0.4 * half as f64 };
            let long = if halves == 1 { 0.36 } else { 0.16 };
            let inertia = rigid::box_inertia(mass, Vec3::new(long, 0.06, 0.15));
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
            let pivot = [if front { REACH } else { -REACH }, side * SIDE];
            let hub = Transform::from_translation(Vec3::new(pivot[0], RADIUS, z + pivot[1]));
            let part = usize::from(halves == 2 && !front);
            let (upright, steer) = if kind.steers(front) {
                let upright = rigid::body(world, hub, UPRIGHT_MASS, Vec3::splat(0.003))?;
                let parent = Some(parts[part]);
                let kingpin = JointType::Revolute;
                let joint = rigid::joint(world, parent, upright, kingpin, hub.position, Vec3::Y)?;
                (upright, Some(joint))
            } else {
                (parts[part], None)
            };
            let round = WHEEL_MASS * RADIUS * RADIUS;
            let body = rigid::body(world, hub, WHEEL_MASS, round * Vec3::new(0.35, 0.35, 0.6))?;
            let mut tread = ColliderDesc::new(ColliderGeometry::Cylinder {
                half_height: 0.5 * WIDTH,
                radius: RADIUS,
            });
            tread.parent = Some(body);
            tread.pose = Transform::new(Vec3::ZERO, Quat::from_rotation_x(FRAC_PI_2));
            tread.friction = FRICTION;
            world.scene.insert_collider(tread)?;
            let axle = JointType::Revolute;
            let spin = rigid::joint(world, Some(upright), body, axle, hub.position, -Vec3::Z)?;
            wheels.push(Wheel {
                part,
                upright,
                body,
                steer,
                spin,
                castor: Castor {
                    pivot,
                    offset: 0.0,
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
            steady: [0.0; 2],
            home: None,
        })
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
            go.turn *= 1.0 + (REACH / SIDE).powi(2);
        }
        let (mut power, mut net) = (0.0, 0.0);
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
            power += (torque * rate).max(0.0);
        }
        for wheel in &mut self.wheels {
            let carrier = pose(world, self.parts[wheel.part]);
            let upright = pose(world, wheel.upright);
            let angle = turned(carrier, upright);
            let turning = world.scene.body_velocity(wheel.upright)?.angular;
            if let Some(joint) = wheel.steer {
                let wanted = wheel.castor.angle(steer, wheel.angle).unwrap_or(wheel.angle);
                let change = wrap(wanted - wheel.angle).clamp(-STEER_RATE * h, STEER_RATE * h);
                wheel.angle += change;
                motor(world, joint, holding(wheel.angle))?;
                let body = world.scene.body_velocity(self.parts[wheel.part])?.angular;
                let rate = turning.y - body.y;
                let torque = (400.0 * (wheel.angle - angle) - 14.0 * rate).clamp(-60.0, 60.0);
                power += (torque * rate).max(0.0);
            }
            let roll = match self.hinge {
                Some(_) => go.ahead * (self.bend * 0.5).cos() + go.turn * wheel.castor.pivot[1],
                None => wheel.castor.roll(go, angle, 0.0),
            };
            let axle = upright.rotation * -Vec3::Z;
            let spin = (world.scene.body_velocity(wheel.body)?.angular - turning).dot(axle);
            let error = roll / RADIUS - spin;
            wheel.held = (wheel.held + DRIVE_GAINS[1] * error * h).clamp(-20.0, 20.0);
            let torque = DRIVE_GAINS[0] * error + wheel.held;
            let torque = torque.clamp(-DRIVE_TORQUE, DRIVE_TORQUE);
            let effort = JointMotor {
                mode: JointTargetMode::Effort,
                target_position: torque,
                ..Default::default()
            };
            motor(world, wheel.spin, effort)?;
            power += (torque * spin).max(0.0);
            net += torque * spin;
        }
        self.work += power * h;
        self.power += (power - self.power) * h / 0.15;
        let turn = world.scene.body_velocity(self.parts[0])?.angular.y;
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
                Vec3::new(0.37, 0.045, 0.14)
            } else {
                Vec3::new(0.14, 0.045, 0.12)
            };
            outdoor::block(canvas, frame, Vec3::Y * 0.02, half, self.colour);
            if k == 0 {
                let nose = Vec3::new(half.x - 0.07, 0.085, 0.0);
                outdoor::block(canvas, frame, nose, Vec3::new(0.05, 0.03, 0.10), palette::IVORY);
            }
            for x in [-REACH, REACH] {
                let local = x - if self.parts.len() == 1 { 0.0 } else { 0.2 - 0.4 * k as f64 };
                if local.abs() < half.x {
                    let bar = Vec3::new(local, -0.04, 0.0);
                    outdoor::block(canvas, frame, bar, Vec3::new(0.02, 0.015, 0.21), dark);
                }
            }
        }
        if self.hinge.is_some() {
            let at = self.place(world).0;
            canvas.cylinder(at - Vec3::Y * 0.07, at + Vec3::Y * 0.10, 0.03, dark);
        }
        for wheel in &self.wheels {
            let hub = pose(world, wheel.body);
            outdoor::wheel(canvas, hub, RADIUS, WIDTH, palette::IVORY);
            outdoor::lugs(canvas, hub, RADIUS, WIDTH, 16);
            if wheel.steer.is_some() {
                let top = hub.position + Vec3::Y * (RADIUS + 0.03);
                canvas.cylinder(top - Vec3::Y * 0.02, top, 0.028, self.colour);
            }
        }
    }
}

/// Energy per angle turned (J/rad) of a vehicle on fixed wheels that turns slowly: every wheel
/// carries a quarter of the weight and drags across at the turning rate times half the
/// wheelbase. The side forces hold the turn back and the drive forces at half the track must
/// make up for them, so the friction points along `atan(wheelbase / track)`, and so does the
/// sliding.
fn drag_per_angle() -> f64 {
    let weight = (BODY_MASS + 4.0 * (UPRIGHT_MASS + WHEEL_MASS)) * 9.81;
    FRICTION * weight * REACH * (1.0 + (REACH / SIDE).powi(2)).sqrt()
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = INNER;
    rigid::ground(&mut world, FRICTION)?;
    let carts = (0..FLEET.len()).map(|k| Cart::build(&mut world, k)).collect::<Result<_>>()?;
    Ok(Box::new(Race {
        world,
        carts,
        time: 0.0,
        history: Vec::new(),
    }))
}

impl Race {
    fn panel(&self) -> Panel {
        let (width, height) = (560, 960);
        let mut sheet = Sheet::new(width, height).with_letters(21.0);
        let most = 400.0;
        sheet.text(24, 18, "energy used so far", tone::INK);
        for (k, (cart, (_, name, colour))) in self.carts.iter().zip(FLEET).enumerate() {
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
            x_ticks: &[0.0, 5.0, 10.0, 15.0],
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
        let h = dt / count;
        for _ in 0..count as usize {
            for cart in &mut self.carts {
                cart.drive(&mut self.world, h)?;
            }
            self.world.step(h)?;
            self.time += h;
        }
        for cart in &mut self.carts {
            let at = cart.place(&self.world).0;
            if cart.trail.last().is_none_or(|p| p.distance(at.with_y(0.004)) > 0.02) {
                cart.trail.push(at.with_y(0.004));
            }
            let over = cart.pilot.clock >= cart.plan.seconds() - 0.45;
            if over && cart.home.is_none() {
                cart.home = Some(self.time);
            }
        }
        let power = std::array::from_fn(|k| self.carts[k].power);
        self.history.push((self.time, power));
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
            for cart in &self.carts {
                canvas.polyline(&cart.trail, 0.016, cart.colour);
            }
        });
        canvas.hero(|canvas| {
            for cart in &self.carts {
                cart.draw(&self.world, canvas);
            }
        });
        canvas.side = Some(0.3);
        canvas.panel(self.panel());
        canvas.text("same weight, same wheels, same speed: 0.5 m/s");
        canvas.focus = Some(Vec3::new(1.7, 0.0, 0.2));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut out = Vec::new();
        for (cart, (kind, name, _)) in self.carts.iter().zip(FLEET) {
            let (at, yaw) = cart.place(&self.world);
            let wanted = if kind == Kind::Slide { 0.0 } else { PI };
            let off = [cart.plan.at[0] - at.x, cart.plan.at[1] - at.z];
            let far = 1e3 * off[0].hypot(off[1]);
            out.push(Check::at_most(format!("{name}: end off the plan"), far, 60.0, "mm"));
            let turn = wrap(yaw - wanted).abs().to_degrees();
            out.push(Check::at_most(format!("{name}: heading at the end off"), turn, 3.0, "deg"));
            out.push(Check::note(format!("{name}: energy"), cart.work, "J"));
        }
        let skid = &self.carts[3];
        let measured = skid.steady[0] / skid.steady[1].max(1e-9);
        let rest = self.carts.iter().filter(|c| c.kind != Kind::Skid);
        let next = rest.map(|c| c.work).fold(0.0, f64::max);
        out.push(Check::within(
            "skid: energy per angle off the hand formula",
            100.0 * (measured / drag_per_angle() - 1.0),
            10.0,
            "%",
        ));
        out.push(Check::at_least("skid: energy over the next highest", skid.work / next, 2.0, ""));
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
