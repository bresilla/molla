//! Stage 28: the car throws the lever of a cone clutch at the mast; a shaft from the engine then
//! winds up the banner, and at the top its bar opens the switch that keeps the engine alive.

use super::engine::{self, Engine};
use super::flag::{self, Solid};
use super::links::{Load, Shaft, Shape, Toggle, block, press, spin};
use crate::harness::prelude::*;
#[cfg(test)]
use crate::harness::touches::Touches;
use molla_core::{Pack, Unpack};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::ColliderHandle;
use molla_solvers::coupling::{add_wrench, body_state};
use std::f64::consts::TAU;

/// The long shaft behind the machine: height and depth, radius and inertia (kg m²).
const SHAFT: [f64; 2] = [0.12, -0.35];
const SHAFT_RADIUS: f64 = 0.012;
const SHAFT_INERTIA: f64 = 1.5e-3;
/// Radii of the sprockets on crank and shaft.
const SPROCKETS: [f64; 2] = [0.019, 0.095];
const GEAR: f64 = SPROCKETS[1] / SPROCKETS[0];

/// Cone clutch: place along X, mean radius, half angle and friction of its lining.
const CLUTCH: f64 = -0.62;
const CONE: f64 = 0.055;
const SLANT: f64 = 0.21;
const LINING: f64 = 0.35;
/// The lever hangs from its hinge; the car pushes its tip towards +X.
const LEVER: Shape = Shape {
    hinge: Vec3::new(CLUTCH - 0.02, 0.22, 0.0),
    way: Vec3::NEG_Y,
    arm: 0.12,
    reach: 0.06,
    aside: SHAFT[1],
    turns: [-0.15, 0.40],
    spring: 58.0,
    ends: [0.05, 0.05],
};

/// Drum: radius, half length, and inertia with its shaft and the driven cone; dry friction in its
/// bearings (N m).
const DRUM: f64 = 0.025;
const DRUM_HALF: f64 = 0.06;
const DRUM_INERTIA: f64 = 4.0e-4;
const BEARING: f64 = 0.02;

/// Mast and the wheel on top that the rope runs over.
const MAST: f64 = 2.65;
const MAST_AT: f64 = -0.44;
const PULLEY: Vec3 = Vec3::new(0.0, 2.55, -0.2225);
const PULLEY_RADIUS: f64 = 0.1025;
/// Depth of bar and banner, height of the bar at the start and the highest it can go.
const FRONT: f64 = -0.12;
const LOW: f64 = flag::folded_height();
const HIGH: f64 = 2.38;
const BAR: Vec3 = Vec3::new(0.5 * flag::SIZE[0] + 0.02, 0.014, 0.014);
const BAR_MASS: f64 = 1.2;
/// Spring and damper of the rope (N/m, N s/m).
const ROPE: [f64; 2] = [2500.0, 30.0];

/// Switch at the top: its hinge, the length of its arm over the bar, its half thickness and mass,
/// and how far along the arm its contact lies.
const STOP: Vec3 = Vec3::new(0.76, 2.0, FRONT);
const STOP_ARM: f64 = 0.50;
const STOP_THIN: f64 = 0.007;
const STOP_MASS: f64 = 0.05;
const STOP_CONTACT: f64 = 0.10;

pub struct Hoist {
    at: Vec3,
    /// Way along X from here back to the engine (m).
    back: f64,
    pub lever: Toggle,
    shaft: BodyHandle,
    drum: BodyHandle,
    bar: BodyHandle,
    stop: BodyHandle,
    contacts: [ColliderHandle; 2],
    /// The switch at the top is closed.
    closed: bool,
    /// Turn of the drum (rad).
    wound: f64,
    /// Pull of the rope (N), torque through the clutch and the most it can carry (N m).
    pub pull: f64,
    pub through: f64,
    pub grip: f64,
    loads: Vec<Load>,
}

fn stop_block() -> (Vec3, Vec3) {
    let half = Vec3::new(0.012, 0.012, 0.016);
    let at = STOP - Vec3::X * STOP_CONTACT - Vec3::Y * (STOP_THIN + half.y);
    (at, half)
}

impl Hoist {
    /// The mast at `at`, driven by an engine that stands at `from`.
    pub fn add(world: &mut RigidWorld, at: Vec3, from: Vec3) -> Result<Self> {
        let lever = Toggle::add(
            world,
            Shape {
                hinge: at + LEVER.hinge,
                ..LEVER
            },
        )?;
        let mut turning = |x: f64, mass: f64, inertia: f64| -> Result<BodyHandle> {
            let place = at + Vec3::new(x, SHAFT[0], SHAFT[1]);
            let pose = Transform::from_translation(place);
            let body = rigid::body(world, pose, mass, Vec3::splat(inertia))?;
            rigid::joint(world, None, body, JointType::Revolute, place, Vec3::X)?;
            Ok(body)
        };
        let shaft = turning(CLUTCH, 3.0, SHAFT_INERTIA)?;
        let drum = turning(0.0, 0.8, DRUM_INERTIA)?;

        let place = at + Vec3::new(0.0, LOW, FRONT);
        let mass = BAR_MASS + flag::MASS;
        let pose = Transform::from_translation(place);
        let bar = rigid::body(world, pose, mass, rigid::box_inertia(mass, BAR))?;
        let slide = rigid::joint(world, None, bar, JointType::Prismatic, place, Vec3::Y)?;
        let range = Some([0.0, HIGH - LOW]);
        world
            .scene
            .set_joint_limits(slide, JointAxis::LinX, range)?;
        block(world, bar, Vec3::ZERO, BAR)?;

        let half = Vec3::new(0.5 * STOP_ARM, STOP_THIN, 0.012);
        let hinge = at + STOP;
        let pose = Transform::from_translation(hinge - Vec3::X * half.x);
        let stop = rigid::body(world, pose, STOP_MASS, rigid::box_inertia(STOP_MASS, half))?;
        let joint = rigid::joint(world, None, stop, JointType::Revolute, hinge, Vec3::Z)?;
        let range = Some([-1.2, 0.1]);
        world
            .scene
            .set_joint_limits(joint, JointAxis::AngX, range)?;
        let own = block(world, stop, Vec3::ZERO, half)?;
        let (middle, half) = stop_block();
        let post = rigid::fixed(world, Transform::from_translation(at + middle))?;
        let other = block(world, post, Vec3::ZERO, half)?;
        Ok(Self {
            at,
            back: from.x - at.x,
            lever,
            shaft,
            drum,
            bar,
            stop,
            contacts: [own, other],
            closed: true,
            wound: 0.0,
            pull: 0.0,
            through: 0.0,
            grip: 0.0,
            loads: Vec::new(),
        })
    }

    /// Puts chain, clutch, rope and springs on the bodies for a step of `h`, after
    /// [`Engine::load`], and passes the state of the switch at the top on to the engine.
    pub fn load(&mut self, world: &mut RigidWorld, engine: &mut Engine, h: f64) -> Result<()> {
        self.closed = press(world, self.contacts, h) > 0.0;
        engine.ignition = self.closed;
        self.loads.clear();
        let spring = self.lever.load(world, h)?;
        self.loads.push(spring);
        let shaft = Shaft {
            speed: spin(world, self.shaft)?,
            inertia: SHAFT_INERTIA,
            torque: 0.0,
        };
        let speed = spin(world, self.drum)?;
        self.wound += speed * h;
        let bar = body_state(world, self.bar)?;
        let rise = bar.pose.position.y - self.at.y - LOW;
        let stretch = DRUM * self.wound - rise;
        let rate = DRUM * speed - bar.linear_velocity.y;
        self.pull = (ROPE[0] * stretch + ROPE[1] * rate).max(0.0);
        self.loads.push((self.bar, Vec3::Y * self.pull, Vec3::ZERO));

        // Engine and shaft hang together by the chain, the drum by as much as the clutch holds.
        let engine_side = engine.shaft.geared(1.0 / GEAR);
        let driving = Shaft {
            speed: (shaft.speed * shaft.inertia + engine_side.speed * engine_side.inertia)
                / (shaft.inertia + engine_side.inertia),
            inertia: shaft.inertia + engine_side.inertia,
            torque: engine_side.torque,
        };
        self.grip = LINING * self.lever.press * CONE / SLANT.sin();
        let load = DRUM * self.pull;
        let free = -(speed * DRUM_INERTIA / h - load);
        let drum = Shaft {
            speed,
            inertia: DRUM_INERTIA,
            torque: free.clamp(-BEARING, BEARING) - load,
        };
        self.through = driving.onto(drum, h).clamp(-self.grip, self.grip);
        let turned = Shaft {
            torque: -self.through,
            ..shaft
        };
        let chain = engine_side.onto(turned, h);
        let torque = |body, about: f64| (body, Vec3::ZERO, Vec3::X * about);
        self.loads.push(torque(engine.crank, -chain / GEAR));
        self.loads.push(torque(self.shaft, chain - self.through));
        self.loads
            .push(torque(self.drum, drum.torque + self.through));
        for &(body, force, torque) in &self.loads {
            add_wrench(world, body, force, torque)?;
        }
        Ok(())
    }

    /// Takes the loads of [`Hoist::load`] off again.
    pub fn unload(&mut self, world: &mut RigidWorld) -> Result<()> {
        for (body, force, torque) in self.loads.drain(..) {
            add_wrench(world, body, -force, -torque)?;
        }
        Ok(())
    }

    /// Names of the parts for the record of what sets off what.
    #[cfg(test)]
    pub fn name(&self, seen: &mut Touches) {
        for (body, name) in [
            (self.shaft, "long shaft"),
            (self.lever.lever, "clutch lever"),
            (self.drum, "drum"),
            (self.bar, "banner bar"),
            (self.stop, "top switch arm"),
        ] {
            seen.name(body, name);
        }
    }

    /// Notes the states after the step that ended at `time`.
    #[cfg(test)]
    pub fn note(&self, seen: &mut Touches, time: f64) {
        let holds = self.grip > 0.0 && self.through.abs() < self.grip;
        seen.state("clutch lever thrown", self.lever.thrown(), time);
        seen.state("clutch holds", holds, time);
    }

    /// Everything the steps have changed apart from the bodies, between two steps.
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        pack.flag(self.closed);
        let press = self.lever.press;
        pack.reals(&[self.wound, self.pull, self.through, self.grip, press]);
        pack.finish()
    }

    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut from = Unpack::new(saved);
        self.closed = from.flag()?;
        let press = &mut self.lever.press;
        [self.wound, self.pull, self.through, self.grip, *press] = from.reals()?;
        Ok(from.end()?)
    }

    /// Height of the bar over the floor and its speed.
    pub fn bar(&self, world: &RigidWorld) -> Result<[f64; 2]> {
        let state = body_state(world, self.bar)?;
        Ok([state.pose.position.y - self.at.y, state.linear_velocity.y])
    }

    /// Middle of the bar at the start.
    pub fn bar_start(at: Vec3) -> Vec3 {
        at + Vec3::new(0.0, LOW, FRONT)
    }

    /// How far the banner has risen (m).
    pub fn risen(&self, world: &RigidWorld) -> f64 {
        self.bar(world).map_or(f64::NAN, |[y, _]| y - LOW)
    }

    /// Solid parts near the banner.
    pub fn solids(&self) -> Vec<Solid> {
        let line = |x: f64| self.at + Vec3::new(x, SHAFT[0], SHAFT[1]);
        let rod = |a: Vec3, b: Vec3, radius: f64| Solid::Rod {
            ends: [a, b],
            radius,
        };
        let foot = self.at + Vec3::Z * MAST_AT;
        let post = self.at + STOP;
        let long = Vec3::X * (DRUM_HALF + 0.02);
        let tip = self.lever.shape.hinge - Vec3::Y * LEVER.arm;
        vec![
            rod(foot, foot + Vec3::Y * MAST, 0.022),
            rod(line(CLUTCH), line(DRUM_HALF + 0.05), SHAFT_RADIUS),
            rod(line(0.0) - long, line(0.0) + long, DRUM + 0.02),
            rod(line(CLUTCH), line(CLUTCH + 0.05), 1.25 * CONE),
            rod(self.lever.shape.hinge, tip, 0.03),
            rod(post, post.with_z(foot.z), 0.008),
        ]
    }

    /// Rope and switch arm where they are now: they move, so the banner is only kept off them by
    /// the way it hangs, and its distance is measured.
    pub fn moving(&self, world: &RigidWorld) -> Vec<Solid> {
        let pose = |b| world.scene.body_pose(b).unwrap_or(Transform::IDENTITY);
        let bar = pose(self.bar).position + Vec3::Y * 0.03;
        let up = self.at + PULLEY + Vec3::Z * PULLEY_RADIUS;
        let drum = self.at + Vec3::new(0.0, SHAFT[0], SHAFT[1] + DRUM);
        let back = drum.with_y(up.y);
        let rope = [[bar, up], [drum, back]].map(|ends| Solid::Rod {
            ends,
            radius: 0.004,
        });
        let arm = Solid::Block {
            pose: pose(self.stop),
            half: Vec3::new(0.5 * STOP_ARM, STOP_THIN, 0.012),
        };
        rope.into_iter().chain([arm]).collect()
    }

    fn draw_drive(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let pose = |b| world.scene.body_pose(b).unwrap_or(Transform::IDENTITY);
        let shaft = pose(self.shaft);
        let line = |x: f64| self.at + Vec3::new(x, SHAFT[0], SHAFT[1]);
        let start = self.back + engine::SPROCKET;
        let end = CLUTCH - 0.02;
        canvas.cylinder(line(start - 0.03), line(end), SHAFT_RADIUS, palette::IVORY);
        // Coloured strips along the shaft and wound around it show that it turns.
        let strips = ((end - start) / 0.05) as u32;
        for k in 0..strips {
            let x = start + 0.05 * (f64::from(k) + 0.5);
            let out = shaft.rotation * Quat::from_rotation_x(0.35 * f64::from(k));
            let at = line(x) + out * Vec3::Y * SHAFT_RADIUS;
            let half = Vec3::new(0.026, 0.002, 0.007);
            canvas.cuboid(Transform::new(at, out), half, palette::CORAL);
        }
        let posts = ((end - start) / 0.9).ceil() as u32;
        for k in 0..=posts {
            let high = line(start + 0.05 + (end - start - 0.10) * f64::from(k) / f64::from(posts));
            let half = Vec3::new(0.010, 0.5 * SHAFT[0], 0.022);
            let middle = high.with_y(self.at.y + half.y);
            canvas.cuboid(Transform::from_translation(middle), half, palette::STEEL);
        }

        let wide = Vec3::X * 0.005;
        let top = self.at + Vec3::new(start, engine::AXIS, 0.0);
        let low = line(start);
        canvas.cylinder(low - wide, low + wide, SPROCKETS[1] - 0.004, palette::AMBER);
        canvas.cylinder(top - wide, top + wide, SPROCKETS[0], palette::AMBER);
        for k in 0..4 {
            let out = shaft.rotation * Quat::from_rotation_x(TAU * f64::from(k) / 4.0);
            let half = Vec3::new(0.007, 0.022, 0.006);
            let at = low + out * Vec3::Y * (0.6 * SPROCKETS[1]);
            canvas.cuboid(Transform::new(at, out), half, palette::GRAPHITE);
        }
        let way = low - top;
        let (length, way) = (way.length(), way.normalize());
        let lean = ((SPROCKETS[1] - SPROCKETS[0]) / length).asin();
        for side in [-1.0, 1.0] {
            let out = Quat::from_rotation_x(side * (0.25 * TAU + lean)) * way;
            let ends = [top + out * SPROCKETS[0], low + out * SPROCKETS[1]];
            canvas.capsule(ends[0], ends[1], 0.004, palette::GRAPHITE);
        }

        // Clutch: the outer cone moves with the lever onto the inner one.
        let shape = &self.lever.shape;
        let tilt = shape.turns[1] - pose(self.lever.lever).rotation.to_scaled_axis().z;
        let gap = shape.reach * tilt.max(0.0);
        let middle = line(CLUTCH + 0.03);
        for (body, x, r, colour) in [
            (shaft, -0.012 - gap, 1.25 * CONE, palette::CORAL),
            (pose(self.drum), 0.012, CONE, palette::TEAL),
        ] {
            let at = middle + Vec3::X * x;
            let half = Vec3::X * 0.010;
            canvas.cylinder(at - half, at + half, r, colour);
            for k in 0..3 {
                let out = body.rotation * Quat::from_rotation_x(TAU * f64::from(k) / 3.0);
                let half = Vec3::new(0.012, 0.012, 0.005);
                let at = at + out * Vec3::Y * (r - 0.008);
                canvas.cuboid(Transform::new(at, out), half, palette::IVORY);
            }
        }
        let driven = [line(CLUTCH + 0.05), line(DRUM_HALF + 0.05)];
        canvas.cylinder(driven[0], driven[1], SHAFT_RADIUS, palette::IVORY);
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let pose = |b| world.scene.body_pose(b).unwrap_or(Transform::IDENTITY);
        self.draw_drive(world, canvas);
        let live = |on: bool| {
            if on { palette::LIME } else { palette::GRAPHITE }
        };
        self.lever.draw(world, canvas, live(self.lever.thrown()));
        let hinge = self.lever.shape.hinge - Vec3::Z * 0.10;
        canvas.cylinder(hinge.with_y(self.at.y), hinge, 0.010, palette::STEEL);

        let foot = self.at + Vec3::Z * MAST_AT;
        let top = foot + Vec3::Y * MAST;
        canvas.cylinder(foot, top, 0.022, palette::STEEL);
        let base = Vec3::new(0.16, 0.02, 0.10);
        let middle = foot + Vec3::Y * base.y;
        canvas.cuboid(Transform::from_translation(middle), base, palette::GRAPHITE);
        let pulley = self.at + PULLEY;
        canvas.cylinder(pulley.with_z(foot.z), pulley, 0.010, palette::STEEL);
        let wide = Vec3::X * 0.010;
        canvas.cylinder(
            pulley - wide,
            pulley + wide,
            PULLEY_RADIUS - 0.004,
            palette::TEAL,
        );
        let turn = Quat::from_rotation_x(self.risen(world) / PULLEY_RADIUS);
        for k in 0..5 {
            let out = turn * Quat::from_rotation_x(TAU * f64::from(k) / 5.0);
            let at = pulley + out * Vec3::Y * (0.65 * PULLEY_RADIUS);
            let half = Vec3::new(0.012, 0.02, 0.008);
            canvas.cuboid(Transform::new(at, out), half, palette::IVORY);
        }

        let drum = pose(self.drum);
        let long = Vec3::X * DRUM_HALF;
        let middle = drum.position;
        canvas.cylinder(middle - long, middle + long, DRUM - 0.004, palette::TEAL);
        for side in [-1.0, 1.0] {
            let edge = middle + long * side;
            canvas.cylinder(
                edge - wide * 0.4,
                edge + wide * 0.4,
                DRUM + 0.02,
                palette::TEAL,
            );
        }
        let bar = pose(self.bar);
        let arc = (0..=12).map(|k| {
            let a = TAU * 0.5 * f64::from(k) / 12.0;
            pulley + Vec3::new(0.0, a.sin(), -a.cos()) * PULLEY_RADIUS
        });
        let mut rope = vec![middle + Vec3::Z * DRUM];
        rope.extend(arc);
        rope.push(bar.position);
        canvas.polyline(&rope, 0.004, palette::GRAPHITE);
        canvas.cuboid(bar, BAR, palette::VIOLET);

        let half = Vec3::new(0.5 * STOP_ARM, STOP_THIN, 0.012);
        canvas.cuboid(pose(self.stop), half, palette::BRICK);
        let (middle, half) = stop_block();
        let closed = self.closed;
        let contact = Transform::from_translation(self.at + middle);
        canvas.cuboid(contact, half, live(closed));
        let hinge = self.at + STOP;
        let post = hinge.with_z(foot.z);
        canvas.cylinder(hinge, post, 0.008, palette::STEEL);
        canvas.cylinder(post, post.with_x(foot.x), 0.012, palette::STEEL);
        // Cable of the switch: down the mast and along the shaft to the engine.
        let low = self.at.y + 0.012;
        let down = foot + Vec3::new(0.03, 0.0, 0.03);
        let engine = self.at + Vec3::X * (self.back + 0.10);
        let cable = [
            contact.position,
            contact.position.with_z(down.z),
            down.with_y(contact.position.y),
            down.with_y(low),
            engine.with_z(down.z).with_y(low),
            engine.with_y(low),
        ];
        canvas.polyline(&cable, 0.005, live(closed));
    }
}

#[cfg(test)]
mod tests {
    use super::super::engine::Setup;
    use super::super::flag::Banner;
    use super::super::links::Times;
    use super::*;
    use crate::harness::touches::Link;

    const H: f64 = 1.0 / 300.0;
    const PLACES: [Vec3; 2] = [Vec3::ZERO, Vec3::new(4.8, 0.0, 0.0)];
    /// Push and way of the car.
    const CAR: [f64; 2] = [6.0, 0.030];
    /// Time from the cord's pull to the car's push (s).
    const WAIT: f64 = 3.0;

    struct Run {
        world: RigidWorld,
        engine: Engine,
        hoist: Hoist,
        /// Speed of the engine before and least speed under the hoist (rad/s).
        speeds: [f64; 2],
        /// Largest torque that the clutch had to carry while it did not slip, and its grip then.
        held: [f64; 2],
        /// Largest torque in the first second after the clutch closed, and its grip then.
        start: [f64; 2],
        highest: f64,
        /// Time the switch at the top opened, and the engine stood still.
        cut: Option<f64>,
        still: Option<f64>,
        /// Changes of the lever's contact, of the clutch between slipping and holding, and of the
        /// ignition.
        times: [Times; 3],
        /// Force (N) and way (m) with which the cord moves the switch and the car the lever.
        hands: [[f64; 2]; 2],
    }

    /// Runs both stages with an outside `push` on the lever and on the starter's switch.
    fn run(push: f64, seconds: f64, show: bool) -> Run {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let engine = Engine::add(&mut world, PLACES[0], Setup::WHOLE).unwrap();
        let hoist = Hoist::add(&mut world, PLACES[1], PLACES[0]).unwrap();
        let mut run = Run {
            world,
            engine,
            hoist,
            speeds: [0.0, f64::INFINITY],
            held: [0.0; 2],
            start: [0.0; 2],
            highest: 0.0,
            cut: None,
            still: None,
            times: Default::default(),
            hands: [[6.0, 0.020], [push, CAR[1]]],
        };
        for i in 0..(seconds / H) as usize {
            let time = i as f64 * H;
            run.step(time);
            if show && i % 75 == 0 {
                let [y, v] = run.hoist.bar(&run.world).unwrap();
                println!(
                    "t {time:.2} engine {:6.2} rad/s shaft {:6.2} bar {y:.3} m {v:6.3} m/s rope {:6.2} N clutch {:6.3} of {:.3} N m press {:.2} N ignition {}",
                    run.engine.shaft.speed,
                    spin(&run.world, run.hoist.shaft).unwrap(),
                    run.hoist.pull,
                    run.hoist.through,
                    run.hoist.grip,
                    run.hoist.lever.press,
                    run.engine.ignition,
                );
            }
        }
        run
    }

    impl Run {
        fn step(&mut self, time: f64) {
            let Self {
                world,
                engine,
                hoist,
                ..
            } = self;
            let [cord, car] = self.hands;
            let mut outside = Vec::new();
            let mut lean =
                |world: &RigidWorld, toggle: &Toggle, force: f64, way: f64, sign: f64| {
                    let rotation = world.scene.body_pose(toggle.lever).unwrap().rotation;
                    if toggle.moved(world) < way {
                        let tip = rotation * toggle.shape.way * toggle.shape.arm;
                        outside.push((toggle.lever, tip.cross(Vec3::X * (sign * force))));
                    }
                };
            lean(world, &engine.switch, cord[0], cord[1], -1.0);
            if time > WAIT {
                lean(world, &hoist.lever, car[0], car[1], 1.0);
            }
            for &(body, torque) in &outside {
                add_wrench(world, body, Vec3::ZERO, torque).unwrap();
            }
            engine.load(world, H).unwrap();
            hoist.load(world, engine, H).unwrap();
            world.step(H).unwrap();
            hoist.unload(world).unwrap();
            engine.unload(world).unwrap();
            for &(body, torque) in &outside {
                add_wrench(world, body, Vec3::ZERO, -torque).unwrap();
            }
            let speed = engine.shaft.speed;
            if time < WAIT {
                self.speeds[0] = speed;
            } else if engine.ignition {
                self.speeds[1] = self.speeds[1].min(speed);
            }
            if hoist.lever.thrown() && hoist.through.abs() < hoist.grip && engine.ignition {
                let share = |held: [f64; 2]| held[0] / held[1].max(1e-9);
                let now = [hoist.through, hoist.grip];
                if share(now) > share(self.held) && time > WAIT + 1.0 {
                    self.held = now;
                }
            }
            if hoist.grip > 0.0 && time < WAIT + 1.0 && hoist.through.abs() > self.start[0] {
                self.start = [hoist.through.abs(), hoist.grip];
            }
            self.highest = self.highest.max(hoist.risen(world));
            let holds = hoist.grip > 0.0 && hoist.through.abs() < hoist.grip;
            // The contacts of the switch at the top come together in the first steps.
            if time > 0.1 {
                let now = [hoist.lever.thrown(), holds, engine.ignition];
                self.times
                    .iter_mut()
                    .zip(now)
                    .for_each(|(t, now)| t.look(now));
            }
            if time > WAIT && !engine.ignition {
                self.cut = self.cut.or(Some(time));
                if speed < 0.01 {
                    self.still = self.still.or(Some(time));
                }
            }
        }
    }

    #[test]
    fn the_engine_hoists_the_banner_which_stops_it() {
        let run = run(CAR[0], 14.0, true);
        let cut = run.cut.expect("the bar opens the switch");
        let still = run.still.expect("the engine runs down");
        println!("ignition cut at {cut:.2} s, engine still at {still:.2} s");
        println!(
            "engine {:.1} rad/s before, at least {:.1} under load",
            run.speeds[0], run.speeds[1]
        );
        println!(
            "highest {:.3} m, now {:.3} m",
            run.highest,
            run.hoist.risen(&run.world)
        );
        let times = run.times.map(Times::both);
        println!("lever, clutch, ignition: on and off {times:?} times");
        assert_eq!(times, [[1, 0], [1, 0], [0, 1]]);
        assert!(run.highest < HIGH - LOW - 0.02, "{}", run.highest);
        assert!(run.speeds[1] > 0.7 * run.speeds[0], "{:?}", run.speeds);
        let risen = run.hoist.risen(&run.world);
        assert!(
            run.highest - risen < 0.03 && !run.engine.ignition,
            "{risen}"
        );
        assert!(LOW + risen > flag::SIZE[1] + 0.1, "{risen}");
    }

    /// Speed of the small car just before the lever, measured in its own stage (m/s).
    const ARRIVES: f64 = 2.51;

    /// The small car brings 1.6 J: it throws the lever, and the stop behind it holds.
    #[test]
    fn a_fast_car_throws_the_lever_and_no_farther() {
        for share in [1.0, 0.9, 1.1] {
            for side in [0.0, -0.003, 0.003] {
                hit(ARRIVES * share, side);
            }
        }
    }

    /// The car hits the lever at `speed`, `side` off its middle.
    fn hit(speed: f64, side: f64) {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let mut toggle = Toggle::add(&mut world, LEVER).unwrap();
        let tip = LEVER.hinge + Vec3::new(-0.12, -LEVER.arm, side);
        let half = Vec3::new(0.04, 0.02, 0.03);
        let pose = Transform::from_translation(tip);
        let car = rigid::body(&mut world, pose, 0.5, rigid::box_inertia(0.5, half)).unwrap();
        rigid::joint(&mut world, None, car, JointType::Prismatic, tip, Vec3::X).unwrap();
        block(&mut world, car, Vec3::ZERO, half).unwrap();
        let twist = SpatialVector::new(Vec3::X * speed, Vec3::ZERO);
        world.scene.set_body_velocity(car, twist).unwrap();
        let mut farthest = f64::NEG_INFINITY;
        let lever = toggle.lever;
        let mut last = 0.0;
        for _ in 0..600 {
            let (body, force, torque) = toggle.load(&world, H).unwrap();
            add_wrench(&mut world, body, force, torque).unwrap();
            world.step(H).unwrap();
            add_wrench(&mut world, body, -force, -torque).unwrap();
            let pose = world.scene.body_pose(lever).unwrap();
            last = pose.rotation.to_scaled_axis().z;
            farthest = farthest.max(last);
        }
        println!(
            "{speed:.2} m/s, {side:.3} m aside: farthest {farthest:.3} rad, at the end {last:.3}, press {:.2} N",
            toggle.press
        );
        assert!(farthest < LEVER.turns[1] + 0.1, "{farthest}");
        assert!((last - LEVER.turns[1]).abs() < 0.02 && toggle.thrown());
    }

    #[test]
    fn an_open_clutch_leaves_the_banner_down() {
        let run = run(0.0, 6.0, false);
        assert!(run.highest < 1e-3 && run.engine.ignition, "{}", run.highest);
        assert!(run.engine.set_off() && run.hoist.grip == 0.0);
    }

    #[test]
    fn clutch_and_lever_have_a_reserve() {
        let whole = run(CAR[0], 6.5, false);
        let [through, grip] = whole.held;
        println!(
            "clutch carries {through:.3} of {grip:.3} N m while it lifts: reserve {:.2}",
            grip / through
        );
        let [most, held] = whole.start;
        println!(
            "clutch carries {most:.3} of {held:.3} N m at the start: {:.2} before it slips once",
            held / most
        );
        let throws = |push| run(push, WAIT + 0.6, false).hoist.lever.thrown();
        let mut range = [0.0, CAR[0]];
        assert!(throws(range[1]) && !throws(range[0]));
        while range[1] - range[0] > 0.05 {
            let middle = 0.5 * (range[0] + range[1]);
            range[usize::from(throws(middle))] = middle;
        }
        println!(
            "lever needs {:.2} N: reserve {:.2}",
            range[1],
            CAR[0] / range[1]
        );
        assert!(grip / through >= 1.5 && CAR[0] / range[1] >= 1.5);
    }

    /// What differs from the plan in engine, hoist, ignition and clutch when cord and car move
    /// the levers with these forces and ways. The hands are torques, so they show as no touches.
    /// The fuel lasts until `dry` (s).
    fn record(hands: [[f64; 2]; 2], dry: f64) -> [Vec<String>; 4] {
        let engine = [
            Link::turns("starter switch closed", true),
            Link::turns("starter circuit", true),
            Link::after("starter circuit", "crank"),
            Link::after("crank", "long shaft"),
            Link::turns("flyweights open", true),
            Link::turns("starter circuit", false),
            // The hoist has cut the ignition and the engine runs down.
            Link::turns("flyweights open", false),
        ];
        let hoist = [
            Link::turns("clutch lever thrown", true),
            Link::after("clutch lever", "drum"),
            Link::after("drum", "banner bar"),
            Link::hits("banner bar", "top switch arm"),
        ];
        // The flyweights may only fall back once the ignition is off.
        let ignition = [
            Link::turns("ignition", true),
            Link::turns("flyweights open", true),
            Link::turns("ignition", false),
            Link::turns("flyweights open", false),
        ];
        // Clutch and rope start in the same few steps, so neither list waits for the other.
        let clutch = [
            Link::turns("clutch lever thrown", true),
            Link::turns("clutch holds", true),
        ];
        let mut run = run(0.0, 0.0, false);
        run.hands = hands;
        let mut seen = Touches::default();
        run.engine.name(&mut seen);
        run.hoist.name(&mut seen);
        for i in 0..(8.0 / H) as usize {
            run.engine.setup.fuel = (i as f64 * H) < dry;
            run.step(i as f64 * H);
            let time = (i + 1) as f64 * H;
            seen.watch(&run.world, time).unwrap();
            run.engine.note(&mut seen, time);
            run.hoist.note(&mut seen, time);
        }
        println!("cord and car {hands:.3?}\n{}", seen.story());
        println!("ties: {:?} {:?}", seen.ties(&engine), seen.ties(&hoist));
        let faults = [&engine[..], &hoist, &ignition, &clutch].map(|list| seen.faults(list));
        println!("faults: {faults:#?}");
        faults
    }

    #[test]
    fn the_parts_set_each_other_off_as_planned() {
        const NEVER: f64 = f64::INFINITY;
        let whole = record([[6.0, 0.020], CAR], NEVER);
        let idle = record([[6.0, 0.020], [0.0, CAR[1]]], NEVER);
        // The engine runs dry before the hoist cuts the ignition.
        let dry = record([[6.0, 0.020], CAR], 5.0);
        assert!(whole.iter().all(Vec::is_empty), "{whole:#?}");
        assert!(!idle[1].is_empty() && !idle[2].is_empty(), "{idle:#?}");
        assert!(!dry[2].is_empty(), "{dry:#?}");
    }

    /// The net moves the tip of the switch by 52 mm at 3 N, the car that of the lever by 58 mm at 6 N.
    #[test]
    fn a_trigger_a_little_off_still_works() {
        let faults = [1.0, 0.9, 1.1].map(|share| {
            let hands = [[3.0, 0.052], [6.0, 0.058]].map(|hand| hand.map(|x| x * share));
            record(hands, f64::INFINITY)
        });
        let none = faults.iter().flatten().all(Vec::is_empty);
        assert!(none, "at 1.0, 0.9 and 1.1: {faults:#?}");
    }

    /// Saved while the starter turns, while the engine runs, as the clutch closes and with the
    /// banner half up, both stages and the cloth go on in a new world as if never stopped.
    #[test]
    fn restored_stages_go_on_bit_for_bit() {
        struct All(Run, Banner);
        impl All {
            fn new() -> Self {
                let run = run(CAR[0], 0.0, false);
                let banner = Banner::new(Hoist::bar_start(PLACES[1]), &run.hoist.solids());
                Self(run, banner.unwrap())
            }

            fn step(&mut self, i: usize) {
                self.0.step(i as f64 * H);
                let [height, speed] = self.0.hoist.bar(&self.0.world).unwrap();
                self.1.step(PLACES[1].y + height, speed, H).unwrap();
            }

            fn save(&self) -> [Vec<u8>; 4] {
                let run = &self.0;
                let (world, banner) = (run.world.save(), self.1.save());
                [
                    world.unwrap(),
                    run.engine.save(),
                    run.hoist.save(),
                    banner.unwrap(),
                ]
            }
        }
        let moments: [fn(&Run, f64) -> bool; 4] = [
            |run, _| run.engine.cranking > 0.1,
            |run, time| run.engine.set_off() && time > 2.0,
            |run, _| run.hoist.grip > 0.0,
            |run, _| run.hoist.risen(&run.world) > 0.9,
        ];
        const LATER: usize = 300;
        let mut whole = All::new();
        let (mut saved, mut later) = (Vec::new(), Vec::new());
        let mut i = 0;
        while later.len() < moments.len() {
            whole.step(i);
            i += 1;
            let next = moments.get(saved.len());
            if next.is_some_and(|reached| reached(&whole.0, i as f64 * H)) {
                println!("saved at {:.3} s", i as f64 * H);
                saved.push((i, whole.save()));
            }
            if saved
                .get(later.len())
                .is_some_and(|(at, _)| i == at + LATER)
            {
                later.push(whole.save());
            }
            assert!(i < 3000, "only {} moments came", saved.len());
        }
        for ((at, state), later) in saved.iter().zip(&later) {
            let mut other = All::new();
            let All(run, banner) = &mut other;
            run.world.restore(&state[0]).unwrap();
            run.engine.restore(&state[1]).unwrap();
            run.hoist.restore(&state[2]).unwrap();
            banner.restore(&state[3]).unwrap();
            assert!(other.save() == *state, "changed by saving, step {at}");
            for i in *at..at + LATER {
                other.step(i);
            }
            let now = other.save();
            for (k, part) in ["bodies", "engine", "hoist", "banner"].iter().enumerate() {
                assert!(
                    now[k] == later[k],
                    "{part} went another way after step {at}"
                );
            }
        }
    }
}
