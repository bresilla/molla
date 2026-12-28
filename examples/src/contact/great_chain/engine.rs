//! Stage 25: a cord throws the starter's switch; battery and starter turn a petrol engine until it
//! fires and runs by itself, and two flyweights on its shaft then switch the starter off.

use super::links::{Load, Shaft, Shape, Toggle, spin};
use crate::engines::cutaway::heat;
use crate::harness::prelude::*;
#[cfg(test)]
use crate::harness::touches::Touches;
use molla_combustion::{
    CombustionEngine, Controls, CrankCylinder, Crankshaft, EngineState, Mechanism, MovingMasses,
    Slider,
};
use molla_core::{Pack, Unpack};
use molla_electric::{
    Battery, Cell, DriveState, ElectricDrive, FluxMap, Inverter, Iron, Motor, MotorHeat,
};
use molla_sim::joint_control::JointAxis;
use molla_solvers::coupling::{add_wrench, body_state};
use std::f64::consts::TAU;
use std::sync::OnceLock;

const SLIDER: Slider = Slider {
    bore: 0.060,
    stroke: 0.056,
    rod: 0.095,
};
const PITCH: f64 = 0.075;
/// Opening of the throttle at idle, and how much it opens per relative loss of speed. Four times as
/// much makes the speed hunt, as the intake fills more slowly than the throttle moves.
const IDLE: [f64; 2] = [0.055, 0.05];
/// Cycles without fuel before the engine stood, and how long it then stood (s).
const TURNED: usize = 6;
const STOOD: f64 = 3.0;
/// Height of the crankshaft, and where its free end and the sprocket lie along X.
pub const AXIS: f64 = 0.30;
pub const FREE_END: f64 = 0.80;
pub const SPROCKET: f64 = 0.36;
/// Shaft speed over which the friction of the engine model fades in; below it the rest of the dry
/// friction acts here (rad/s).
const BREAKAWAY: f64 = 2.0;

/// Flywheel with the ring gear, and the starter beside it: turns of the starter for one of the
/// crank, and its place seen from the crank.
const FLYWHEEL: [f64; 2] = [0.156, 0.166];
const RING: f64 = 0.12;
const GEAR: f64 = 12.0;
const STARTER: Vec3 = Vec3::new(0.161, -0.075, 0.106);
/// Inertia of rotor and pinion (kg m²).
const ROTOR: f64 = 4.0e-5;

/// Flyweights: place along X, mass, way of their middle from the shaft at rest, stroke, force and
/// stiffness of the spring that holds each one in, and drag of their slide (N s/m).
const FLY: f64 = -0.165;
const FLY_MASS: f64 = 0.04;
const FLY_AT: f64 = 0.045;
const FLY_STROKE: f64 = 0.010;
const FLY_SPRING: [f64; 2] = [5.4, 100.0];
const FLY_DRAG: f64 = 2.0;
/// Way from its inner stop at which a flyweight opens its contact (m).
const FLY_OPEN: f64 = 0.002;

/// The switch: the cord pulls the tip towards -X.
const SWITCH: Shape = Shape {
    hinge: Vec3::new(-0.55, 0.30, 0.0),
    way: Vec3::Y,
    arm: 0.12,
    reach: 0.05,
    aside: 0.0,
    turns: [-0.15, 0.30],
    spring: 40.0,
    ends: [0.05, 0.05],
};
const BATTERY: Vec3 = Vec3::new(-0.34, 0.075, -0.02);
const BATTERY_HALF: Vec3 = Vec3::new(0.10, 0.075, 0.07);
/// Cells in series and side by side.
const CELLS: [usize; 2] = [4, 8];

/// What a counter-test takes away.
#[derive(Clone, Copy, Debug)]
pub struct Setup {
    /// Share of the starter's torque that it is asked for.
    pub starter: f64,
    pub fuel: bool,
}

impl Setup {
    pub const WHOLE: Self = Self {
        starter: 1.0,
        fuel: true,
    };
}

pub struct Engine {
    at: Vec3,
    pub setup: Setup,
    pub crank: BodyHandle,
    rotor: BodyHandle,
    weights: [BodyHandle; 2],
    pub switch: Toggle,
    model: CombustionEngine,
    pub state: EngineState,
    drive: ElectricDrive,
    pub power: DriveState,
    /// Fuel and spark are on: the switch at the top of the mast is closed.
    pub ignition: bool,
    /// The flyweights keep the starter's circuit closed.
    pub slow: bool,
    /// The crank with everything that acts on it in this step.
    pub shaft: Shaft,
    /// Torque of the starter at the crank (N m).
    pub cranking: f64,
    loads: Vec<Load>,
}

/// Starter of 0.7 kW, as built for a two-cylinder engine of 0.48 litres.
fn starter() -> Motor {
    Motor {
        pairs: 4,
        flux: FluxMap {
            magnets: 0.008,
            inductance: [4.0e-5, 4.0e-5],
            scale: 0.02,
            saturation: 0.0,
            cross: 0.0,
        },
        resistance: 0.008,
        reference: 293.15,
        iron: Iron {
            hysteresis: 20.0,
            eddy: 0.05,
        },
        drag: 0.02,
        inertia: ROTOR,
        heat: MotorHeat {
            capacity: [150.0, 400.0],
            flow: [3.0, 1.0],
        },
        most: 60.0,
        fastest: 300.0,
    }
}

fn inverter() -> Inverter {
    Inverter {
        carrier: 10_000.0,
        threshold: 0.05,
        resistance: 0.002,
        switching: 1.0e-7,
        standby: 0.5,
        capacitor: 2.0e-3,
    }
}

pub fn model() -> Result<CombustionEngine> {
    let cylinders = CrankCylinder::inline(&[0, 2, 1], PITCH);
    let crank = Crankshaft::new(SLIDER, MovingMasses::light(&SLIDER), cylinders)?;
    let mut engine = CombustionEngine::petrol(crank);
    if let Some(throttle) = &mut engine.manifolds.throttle {
        [throttle.idle, throttle.gain] = IDLE;
    }
    engine.validate()?;
    Ok(engine)
}

/// The engine after a long stand: air in all its volumes, so that the starter has to turn it until
/// it has drawn in its first mixture. It was last turned without fuel and then stood.
fn stood(model: &CombustionEngine) -> EngineState {
    static STATE: OnceLock<EngineState> = OnceLock::new();
    let prepared = || {
        let turns = TURNED as f64 * model.mechanism.cycle();
        let mut state = EngineState::at(model, -turns);
        let off = Controls {
            throttle: 0.0,
            running: false,
        };
        model.hold_from(&mut state, off, 20.0, TURNED);
        model.advance(&mut state, off, 0.0, STOOD);
        state
    };
    STATE.get_or_init(prepared).clone()
}

impl Engine {
    /// The engine on the floor at `at`, below the middle of its crankshaft.
    pub fn add(world: &mut RigidWorld, at: Vec3, setup: Setup) -> Result<Self> {
        let model = model()?;
        let state = stood(&model);
        let axis = at + Vec3::Y * AXIS;
        let inertia = (0..36).map(|k| model.inertia(TAU * f64::from(k) / 36.0));
        let inertia = inertia.sum::<f64>() / 36.0;
        let hinge = JointType::Revolute;
        let pose = Transform::from_translation(axis);
        let crank = rigid::body(world, pose, 14.0, Vec3::splat(inertia))?;
        rigid::joint(world, None, crank, hinge, axis, Vec3::X)?;
        let beside = axis + STARTER;
        let pose = Transform::from_translation(beside);
        let rotor = rigid::body(world, pose, 0.4, Vec3::splat(ROTOR))?;
        rigid::joint(world, None, rotor, hinge, beside, Vec3::X)?;
        let mut weight = |side: f64| -> Result<BodyHandle> {
            let place = axis + Vec3::new(FLY, side * FLY_AT, 0.0);
            let pose = Transform::from_translation(place);
            let body = rigid::body(world, pose, FLY_MASS, Vec3::splat(4.0e-6))?;
            let slide = JointType::Prismatic;
            let joint = rigid::joint(world, Some(crank), body, slide, place, Vec3::Y * side)?;
            let range = Some([0.0, FLY_STROKE]);
            world
                .scene
                .set_joint_limits(joint, JointAxis::LinX, range)?;
            Ok(body)
        };
        let weights = [weight(1.0)?, weight(-1.0)?];
        let shape = Shape {
            hinge: at + SWITCH.hinge,
            ..SWITCH
        };
        let switch = Toggle::add(world, shape)?;
        let battery = Battery::new(Cell::energy_21700(), CELLS[0], CELLS[1]);
        let drive = ElectricDrive::new(battery, inverter(), starter())?;
        let power = drive.resting(0.8, 293.15);
        Ok(Self {
            at,
            setup,
            crank,
            rotor,
            weights,
            switch,
            model,
            state,
            drive,
            power,
            ignition: true,
            slow: true,
            shaft: Shaft {
                speed: 0.0,
                inertia,
                torque: 0.0,
            },
            cranking: 0.0,
            loads: Vec::new(),
        })
    }

    /// Names of the parts for the record of what sets off what.
    #[cfg(test)]
    pub fn name(&self, seen: &mut Touches) {
        seen.name(self.switch.lever, "starter switch");
        seen.name(self.crank, "crank");
    }

    /// Notes the states after the step that ended at `time`.
    #[cfg(test)]
    pub fn note(&self, seen: &mut Touches, time: f64) {
        seen.state("starter switch closed", self.switch.thrown(), time);
        seen.state("starter circuit", self.starting(), time);
        seen.state("flyweights open", !self.slow, time);
        seen.state("ignition", self.ignition, time);
    }

    /// The starter's circuit is closed: switch, flyweights and ignition.
    pub fn starting(&self) -> bool {
        self.switch.thrown() && self.slow && self.ignition
    }

    /// Springs of the flyweights, and whether both of their contacts are closed.
    fn hold_weights(&mut self, world: &RigidWorld) -> Result<()> {
        let crank = body_state(world, self.crank)?;
        self.slow = true;
        for (body, side) in self.weights.into_iter().zip([1.0, -1.0]) {
            let own = body_state(world, body)?;
            let out = crank.pose.rotation * Vec3::Y * side;
            let away = own.pose.position - crank.pose.position;
            let moved = away.dot(out) - FLY_AT;
            let rate = (own.linear_velocity - crank.velocity_at(own.pose.position)).dot(out);
            self.slow &= moved < FLY_OPEN;
            let hold = FLY_SPRING[0] + FLY_SPRING[1] * moved + FLY_DRAG * rate;
            let pull = out * -hold;
            self.loads.push((body, pull, Vec3::ZERO));
            self.loads.push((self.crank, -pull, Vec3::ZERO));
        }
        Ok(())
    }

    /// Puts gas, friction, starter and springs on the bodies for a step of `h`.
    pub fn load(&mut self, world: &mut RigidWorld, h: f64) -> Result<()> {
        self.loads.clear();
        let spring = self.switch.load(world, h)?;
        self.loads.push(spring);
        self.hold_weights(world)?;
        let speed = spin(world, self.crank)?;
        let controls = Controls {
            throttle: 0.0,
            running: self.ignition && self.setup.fuel,
        };
        let step = self.model.advance(&mut self.state, controls, speed, h);
        let inertia = self.shaft.inertia;
        let crank = Shaft {
            speed,
            inertia,
            torque: step.torque * inertia / step.inertia,
        };
        let turning = -spin(world, self.rotor)?;
        let push = if self.starting() {
            let pedal = self.setup.starter;
            let step = self.drive.advance(&mut self.power, pedal, turning, h);
            step.torque
        } else {
            let still = [self.drive.motor.flux.magnets, 0.0];
            -self.drive.motor.losses(still, turning).iter().sum::<f64>()
        };
        let rotor = Shaft {
            speed: turning,
            inertia: ROTOR,
            torque: push,
        }
        .geared(1.0 / GEAR);

        // Crank and starter turn as one while the starter drives; else its freewheel lets go.
        let drag = |speed: f64| self.model.drag(&self.state, speed);
        let dry = drag(BREAKAWAY) - drag(speed.clamp(0.0, BREAKAWAY));
        let coupled = rotor.onto(crank, h) > 0.0;
        let mut whole = crank;
        if coupled {
            whole.inertia += rotor.inertia;
            whole.torque += rotor.torque;
            whole.speed = (speed * inertia + rotor.speed * rotor.inertia) / whole.inertia;
        }
        // Dry friction holds the crank, and it does not turn backwards.
        let stop = -(whole.speed * whole.inertia / h + whole.torque);
        let held = Shaft {
            torque: crank.torque + stop.clamp(-dry, dry).max(stop),
            ..crank
        };
        self.cranking = if coupled {
            rotor.onto(held, h).max(0.0)
        } else {
            0.0
        };
        self.shaft = Shaft {
            torque: held.torque + self.cranking,
            ..held
        };
        let own = Vec3::X * self.shaft.torque;
        self.loads.push((self.crank, Vec3::ZERO, own));
        let rest = Vec3::NEG_X * (push - self.cranking / GEAR);
        self.loads.push((self.rotor, Vec3::ZERO, rest));
        for &(body, force, torque) in &self.loads {
            add_wrench(world, body, force, torque)?;
        }
        Ok(())
    }

    /// Takes the loads of [`Engine::load`] off again.
    pub fn unload(&mut self, world: &mut RigidWorld) -> Result<()> {
        for (body, force, torque) in self.loads.drain(..) {
            add_wrench(world, body, -force, -torque)?;
        }
        Ok(())
    }

    /// Everything the steps have changed apart from the bodies, between two steps.
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        pack.flag(self.ignition);
        pack.flag(self.slow);
        let Shaft {
            speed,
            inertia,
            torque,
        } = self.shaft;
        pack.reals(&[speed, inertia, torque, self.cranking, self.switch.press]);
        pack.bytes(&self.state.save());
        pack.bytes(&self.power.save());
        pack.finish()
    }

    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut from = Unpack::new(saved);
        self.ignition = from.flag()?;
        self.slow = from.flag()?;
        let [speed, inertia, torque, cranking, press] = from.reals()?;
        self.shaft = Shaft {
            speed,
            inertia,
            torque,
        };
        (self.cranking, self.switch.press) = (cranking, press);
        self.state = self.model.restore(from.bytes()?)?;
        self.power = self.drive.restore(from.bytes()?)?;
        Ok(from.end()?)
    }

    /// Whether the engine runs by itself: its starter is off and it turns near its idle speed.
    pub fn set_off(&self) -> bool {
        !self.slow && self.cranking == 0.0 && self.shaft.speed > 0.7 * self.model.idle
    }

    fn draw_cylinder(&self, canvas: &mut Canvas, crank: &Crankshaft, i: usize) {
        let x = crank.cylinders()[i].along;
        let axis = self.at + Vec3::new(x, AXIS, 0.0);
        let place = |y: f64, z: f64| axis + Vec3::new(0.0, y, z);
        let put = |canvas: &mut Canvas, low: [f64; 3], high: [f64; 3], colour| {
            let [a, b] = [low, high].map(|p| axis + Vec3::new(p[0], p[1], p[2]));
            let pose = Transform::from_translation(0.5 * (a + b));
            canvas.cuboid(pose, 0.5 * (b - a), colour);
        };
        let half = 0.5 * SLIDER.bore;
        let crown = 0.022;
        let link = crank.linkage(i, self.state.angle);
        let top = SLIDER.rod + 0.5 * SLIDER.stroke + crown;
        let deck = top + self.model.clearance() / SLIDER.area();
        let edge = 0.5 * PITCH;
        let back = -half - 0.008;
        put(
            canvas,
            [-edge, 0.06, back],
            [edge, deck, -half],
            palette::SKY,
        );
        for [a, b] in [[-edge, -half], [half, edge]] {
            put(canvas, [a, 0.06, -half], [b, deck, 0.0], palette::SKY);
        }
        let chamber = &self.state.chambers[i];
        let face = link.height + crown;
        let gas = heat(chamber.gas.temperature());
        put(canvas, [-half, face, -half], [half, deck, -0.004], gas);
        let skirt = place(face - 0.045, 0.0);
        canvas.cylinder(skirt, place(face, 0.0), half - 0.001, palette::IVORY);
        let pin = place(link.big_end[0], link.big_end[1]);
        canvas.capsule(place(link.height - 0.01, 0.0), pin, 0.008, palette::AMBER);
        let wide = Vec3::X * 0.018;
        canvas.cylinder(pin - wide, pin + wide, 0.012, palette::LIME);
        let out = pin - axis;
        for web in [-wide, wide] {
            let (a, b) = (axis - 0.8 * out + web, axis + 1.4 * out + web);
            canvas.rod(a, b, 0.010, 8, palette::LIME);
            let side = Vec3::X * (edge * web.x.signum());
            canvas.cylinder(axis + web, axis + side, 0.012, palette::LIME);
        }
        for low in [deck, deck + 0.045] {
            put(
                canvas,
                [-edge, low, back],
                [edge, low + 0.012, 0.0],
                palette::CORAL,
            );
        }
        let cycle = self.model.mechanism.cycle();
        let valves = [
            (&self.model.intake, -0.5, palette::TEAL),
            (&self.model.exhaust, 0.5, palette::VIOLET),
        ];
        for (passage, side, colour) in valves {
            let low = deck + 0.002 - 0.008 * passage.openness(chamber.angle, cycle);
            let at = place(low, 0.0) + Vec3::X * (side * half);
            canvas.cylinder(at, at + Vec3::Y * 0.003, 0.011, colour);
            canvas.cylinder(at, at + Vec3::Y * 0.068, 0.003, colour);
        }
        let plug = [deck, deck + 0.085].map(|y| place(y, 0.0));
        canvas.cylinder(plug[0], plug[1], 0.005, palette::IVORY);
        if chamber.burning() {
            canvas.spark(place(deck - 0.006, 0.004), 0.012, heat(2600.0));
        }
    }

    /// Battery and cables: lime where the current can flow.
    fn draw_circuit(&self, canvas: &mut Canvas) {
        let live = |on: bool| {
            if on { palette::LIME } else { palette::GRAPHITE }
        };
        let middle = self.at + BATTERY;
        canvas.cuboid(
            Transform::from_translation(middle),
            BATTERY_HALF,
            palette::AMBER,
        );
        let lid = middle + Vec3::Y * (BATTERY_HALF.y + 0.018);
        for side in [-0.06, 0.06] {
            let pole = lid + Vec3::X * side;
            canvas.cylinder(pole - Vec3::Y * 0.018, pole, 0.010, palette::GRAPHITE);
        }
        let (contact, _) = self.switch.shape.block();
        let contact = contact.position - Vec3::Z * 0.02;
        let beside = contact - Vec3::X * 0.04;
        let pole = lid - Vec3::X * 0.06;
        let low = beside.with_y(pole.y);
        canvas.polyline(&[pole, low, beside, contact], 0.005, live(true));
        let hinge = self.switch.shape.hinge;
        let foot = hinge.with_y(self.at.y + 0.012);
        let end = self.at + Vec3::Y * AXIS + STARTER + Vec3::X * 0.12;
        let under = end.with_y(foot.y);
        let way = [hinge, foot, foot.with_z(end.z), under, end];
        canvas.polyline(&way, 0.005, live(self.starting()));
    }

    fn draw_starter(&self, canvas: &mut Canvas, rotor: Transform) {
        let axle = |x: f64| rotor.position + Vec3::X * x;
        canvas.cylinder(axle(0.022), axle(0.14), 0.036, palette::CORAL);
        canvas.cylinder(axle(-0.012), axle(0.022), 0.009, palette::AMBER);
        for k in 0..6 {
            let out = rotor.rotation * Quat::from_rotation_x(TAU * f64::from(k) / 6.0);
            let at = rotor.position + out * Vec3::Y * 0.009;
            let half = Vec3::new(0.012, 0.003, 0.002);
            canvas.cuboid(Transform::new(at, out), half, palette::GRAPHITE);
        }
        let foot = axle(0.08);
        canvas.cylinder(foot.with_y(self.at.y), foot, 0.012, palette::STEEL);
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let pose = |b| world.scene.body_pose(b).unwrap_or(Transform::IDENTITY);
        let crank = pose(self.crank);
        if let Mechanism::Crank(shaft) = &self.model.mechanism {
            for i in 0..self.state.chambers.len() {
                self.draw_cylinder(canvas, shaft, i);
            }
        }
        let along = |x: f64| crank.position + Vec3::X * x;
        let end = 1.5 * PITCH;
        canvas.cylinder(along(FLY - 0.02), along(-end), 0.012, palette::LIME);
        canvas.cylinder(along(end), along(FREE_END), 0.012, palette::LIME);
        for x in [-end, end, 0.44, 0.74] {
            let high = along(x);
            let half = Vec3::new(0.008, 0.5 * AXIS + 0.01, 0.03);
            let pose = Transform::from_translation(high - Vec3::Y * (0.5 * AXIS));
            canvas.cuboid(pose, half, palette::STEEL);
        }
        let [a, b] = FLYWHEEL.map(along);
        canvas.cylinder(a, b, RING - 0.006, palette::VIOLET);
        let around = |k: u32, n: u32, x: Vec3, r: f64| {
            let turn = Quat::from_rotation_x(TAU * f64::from(k) / f64::from(n));
            let out = crank.rotation * turn;
            Transform::new(x + out * Vec3::Y * r, out)
        };
        for k in 0..36 {
            let at = around(k, 36, 0.5 * (a + b), RING - 0.004);
            let colour = if k % 6 == 0 {
                palette::AMBER
            } else {
                palette::VIOLET
            };
            canvas.cuboid(at, Vec3::new(0.005, 0.006, 0.004), colour);
        }
        for k in 0..3 {
            let half = Vec3::new(0.002, 0.03, 0.012);
            canvas.cuboid(around(k, 3, b, 0.6 * RING), half, palette::AMBER);
        }
        self.draw_starter(canvas, pose(self.rotor));
        for body in self.weights {
            let at = pose(body);
            canvas.cuboid(at, Vec3::new(0.010, 0.010, 0.016), palette::ROSE);
            canvas.capsule(along(FLY), at.position, 0.004, palette::GRAPHITE);
        }
        self.draw_circuit(canvas);
        let hinge = self.switch.shape.hinge - Vec3::Z * 0.02;
        canvas.cylinder(hinge.with_y(self.at.y), hinge, 0.010, palette::STEEL);
        let live = if self.switch.thrown() {
            palette::LIME
        } else {
            palette::GRAPHITE
        };
        self.switch.draw(world, canvas, live);
    }
}

#[cfg(test)]
mod tests {
    use super::super::links::Times;
    use super::*;

    const H: f64 = 1.0 / 300.0;
    /// Pull and way of the net's cord.
    const CORD: [f64; 2] = [6.0, 0.020];

    struct Run {
        world: RigidWorld,
        engine: Engine,
        started: Option<f64>,
        fastest: f64,
        /// Changes of the switch, of the starter's circuit and of the flyweights' contacts.
        times: [Times; 3],
    }

    impl Run {
        /// One step with the cord at the switch.
        fn step(&mut self, pull: f64) {
            let Self { world, engine, .. } = self;
            let lever = engine.switch.lever;
            let tip = world.scene.body_pose(lever).unwrap().rotation * Vec3::Y * SWITCH.arm;
            let mut torque = Vec3::ZERO;
            if engine.switch.moved(world) < CORD[1] {
                torque = tip.cross(Vec3::NEG_X * pull);
            }
            add_wrench(world, lever, Vec3::ZERO, torque).unwrap();
            engine.load(world, H).unwrap();
            world.step(H).unwrap();
            engine.unload(world).unwrap();
            add_wrench(world, lever, Vec3::ZERO, -torque).unwrap();
            self.fastest = self.fastest.max(self.engine.shaft.speed);
            let e = &self.engine;
            let now = [e.switch.thrown(), e.starting(), e.slow];
            self.times
                .iter_mut()
                .zip(now)
                .for_each(|(t, now)| t.look(now));
        }
    }

    fn run(setup: Setup, pull: f64, seconds: f64, show: bool) -> Run {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let engine = Engine::add(&mut world, Vec3::ZERO, setup).unwrap();
        let mut run = Run {
            world,
            engine,
            started: None,
            fastest: 0.0,
            times: Default::default(),
        };
        for i in 0..(seconds / H) as usize {
            run.step(pull);
            let time = (i + 1) as f64 * H;
            if run.started.is_none() && run.engine.set_off() {
                run.started = Some(time);
            }
            if show && i % 30 == 0 {
                let e = &run.engine;
                println!(
                    "t {time:.2} crank {:6.2} rad/s starter {:6.2} N m switch {} slow {} given {:6.1} J",
                    e.shaft.speed,
                    e.cranking,
                    e.switch.thrown(),
                    e.slow,
                    e.power.tally.supplied,
                );
            }
        }
        run
    }

    /// Least value in `range` for which `works`, to a hundredth of the range.
    fn least(mut range: [f64; 2], works: impl Fn(f64) -> bool) -> f64 {
        assert!(works(range[1]) && !works(range[0]), "{range:?}");
        let fine = 0.01 * (range[1] - range[0]);
        while range[1] - range[0] > fine {
            let middle = 0.5 * (range[0] + range[1]);
            range[usize::from(works(middle))] = middle;
        }
        range[1]
    }

    #[test]
    fn the_cord_starts_the_engine_and_it_runs_on_alone() {
        let run = run(Setup::WHOLE, CORD[0], 6.0, true);
        let started = run.started.expect("the engine starts");
        let speed = run.engine.shaft.speed;
        println!(
            "alone after {started:.2} s, then {speed:.1} rad/s, fastest {:.1}",
            run.fastest
        );
        assert!(started < 3.0, "{started}");
        let share = speed / run.engine.model.idle;
        assert!((0.8..1.3).contains(&share), "{speed}");
        assert!(run.engine.cranking == 0.0 && run.engine.switch.thrown());
        let times = run.times.map(Times::both);
        println!("switch, starter's circuit, flyweights: on and off {times:?} times");
        assert_eq!(times, [[1, 0], [1, 1], [0, 1]]);
    }

    #[test]
    fn without_a_pull_nothing_moves() {
        let run = run(Setup::WHOLE, 0.0, 2.0, false);
        let given = run.engine.power.tally.supplied;
        assert!(run.fastest < 1e-6 && given == 0.0, "{}", run.fastest);
    }

    #[test]
    fn without_fuel_the_starter_turns_it_but_it_never_runs() {
        let setup = Setup {
            fuel: false,
            ..Setup::WHOLE
        };
        let run = run(setup, CORD[0], 5.0, true);
        assert!(run.started.is_none() && run.engine.starting());
        assert!(run.fastest > 5.0, "{}", run.fastest);
        assert!(run.engine.state.angle > 5.0 * TAU);
    }

    #[test]
    fn a_weak_starter_cannot_turn_it_over() {
        let setup = Setup {
            starter: 0.075,
            ..Setup::WHOLE
        };
        let run = run(setup, CORD[0], 5.0, true);
        let turned = run.engine.state.angle;
        println!("turned {:.1} degrees", turned.to_degrees());
        assert!(run.started.is_none() && turned < TAU, "{turned}");
        let speed = run.engine.shaft.speed;
        assert!(speed < 0.05, "{speed}");
    }

    #[test]
    fn starter_and_cord_have_a_reserve() {
        let starts = |starter| {
            let setup = Setup {
                starter,
                ..Setup::WHOLE
            };
            run(setup, CORD[0], 5.0, false).started.is_some()
        };
        let share = least([0.05, 1.0], starts);
        // Without fuel no stroke helps the starter over the next compression.
        let turns = |starter| {
            let setup = Setup {
                starter,
                fuel: false,
            };
            run(setup, CORD[0], 5.0, false).engine.state.angle > 5.0 * TAU
        };
        let dry = least([0.05, 1.0], turns);
        println!("without fuel it needs {dry:.3}: reserve {:.2}", 1.0 / dry);
        let throws = |pull| run(Setup::WHOLE, pull, 0.8, false).engine.switch.thrown();
        let pull = least([0.0, CORD[0]], throws);
        println!(
            "starter needs {share:.3} of its torque: reserve {:.2}",
            1.0 / share
        );
        println!("switch needs {pull:.2} N: reserve {:.2}", CORD[0] / pull);
        assert!(share.max(dry) <= 1.0 / 1.5 && CORD[0] / pull >= 1.5);
    }

    /// What the engine gives at a steady speed, for the stages behind it.
    #[test]
    fn it_has_torque_to_spare_at_idle() {
        let engine = model().unwrap();
        for speed in [60.0, 70.0, 80.0, engine.idle, 100.0, 120.0] {
            let torque = engine.hold(Controls::throttle(0.0), speed, 10).torque;
            println!("{speed:5.1} rad/s: {torque:6.2} N m to spare");
        }
        let spare = engine.hold(Controls::throttle(0.0), 0.8 * engine.idle, 10);
        assert!(spare.torque > 2.0, "{}", spare.torque);
    }
}
