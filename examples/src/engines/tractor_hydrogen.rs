use crate::harness::car::{self, G, Machine, MachineSpec};
use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::vehicles::tractor_pull::{tractor_driveline, tractor_spec};
use molla_combustion::molecule::{H2, H2O};
use molla_electric::{Battery, Cell, Inverter, Line, LineState, Machine as Motored, Motor};
use molla_fuelcell::{Split, SplitState, Stack, StackState, Tank, TankState};
use molla_sim::Heightfield;
use molla_sim::runtime::ColliderDesc;
use molla_solvers::vehicle::{BRAKE_SLIP_SPEED, Powertrain, VehicleInput};
use molla_vehicle::{
    BrushTire, Clutch, Coupling, DiffNode, Differential, Driveline, Gear, Gearbox, Output,
    Supplied, TireModel,
};
use std::f64::consts::TAU;
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "tractor_hydrogen",
    about: "A tractor pulls seven tonnes; its battery helps uphill and is charged downhill.",
    look_for: "the power of the fuel cell changes slowly, between about 11 and 22 kW, while the wheels need up to 44 kW uphill and give back 25 kW downhill. The battery makes up the difference: it helps uphill, and downhill the trailer pushes, the motor brakes and the battery is charged. On the steepest part the motor gives all it can and the tractor gets a little slower. The strip at the bottom shows where on the hills the tractor is. Simulated: tractor, trailer, tyres, motor, every cell of the battery, the fuel cell with its air supply and cooling, and the gas in the tank. The fuel cell follows a published measurement of a vehicle stack, motor and battery cells follow measurements of real ones. Weights and the rolling resistance of 3 % are assumed. The exhaust carries water and no carbon dioxide: one drop stands for a quarter of a gram, though most of it really leaves as vapour. The frame and the shapes of the parts are only drawn. The whole film runs at real speed.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], WIDE[2], YAW, PITCH)),
    seconds: 40.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const YAW: f64 = 0.16;
const PITCH: f64 = 0.11;
/// Aim of the camera ahead of the rear axle and above the ground, and its distance, m: at the
/// tractor first, then with the trailer.
const CLOSE: [f64; 3] = [1.4, 1.3, 6.5];
const WIDE: [f64; 3] = [-1.45, 0.9, 16.8];
/// Longest step of the bodies, s.
const STEP: f64 = 1.0 / 240.0;
/// Hills: length and height from hollow to top, m. Their steepest slope is 12 %.
const LONG: f64 = 50.0;
const HIGH: f64 = 1.9;
const HILLS: f64 = 2.0;
const TRACK: [f64; 2] = [-30.0, 130.0];
const CELL: f64 = 0.25;
/// Where the rear axle stands at first, when the driver sets off, s, and the speed kept, m/s.
const START: f64 = -4.0;
const OFF: f64 = 1.0;
const PACE: f64 = 2.5;
const ROLLING: f64 = 0.03;
/// Turns of the motor for each turn of the wheels, ahead of the final drive.
const GEAR: f64 = 9.0;
const FINAL: f64 = 18.0;
/// Cells of the battery one after the other and side by side, and its charge at the start.
const BATTERY: [usize; 2] = [160, 14];
const CHARGE: f64 = 0.6;
const STACK: usize = 160;
/// Power of the fuel cell before the film, W: about the mean of the trip.
const BEFORE: f64 = 14e3;
/// Volume of the tank, m³, its pressure, Pa, and the air outside, K.
const TANK: f64 = 0.122;
const FULL: f64 = 700e5;
const AIR: f64 = 298.15;
/// Hitch behind and above the point on the ground below the rear axle, and length of the bar.
const HITCH: Vec3 = Vec3::new(-1.0, 0.75, 0.0);
const BAR: f64 = 1.2;
const BRAKE: f64 = 6.0e3;
/// End of the exhaust in the frame of the tractor: ahead of the rear axle and above the ground.
const EXHAUST: Vec3 = Vec3::new(1.25, 0.55, 0.5);
/// Water that one drop stands for, g.
const DROP: f64 = 0.25;
/// Time to settle before the film, s.
const WARM: f64 = 4.0;

const CELLS: Color32 = palette::VIOLET;
const PACK: Color32 = palette::AMBER;
const WHEELS: Color32 = palette::TEAL;
const GAS: Color32 = palette::LIME;
const WATER: Color32 = Color32::from_rgb(28, 104, 240);

fn ground(x: f64) -> f64 {
    let x = x.clamp(0.0, HILLS * LONG);
    0.5 * HIGH * (1.0 - (TAU * x / LONG).cos())
}

fn tyre(radius: f64, load: f64) -> Arc<dyn TireModel> {
    let brush = BrushTire::from_slip_stiffness(radius, load, 0.12 * radius, 10.0, 8.0, 0.85);
    Arc::new(BrushTire {
        rolling_resistance: ROLLING,
        ..brush
    })
}

fn tractor() -> MachineSpec {
    MachineSpec {
        com_ahead: 1.45,
        com_height: 1.1,
        radius: 0.85,
        front_radius: Some(0.65),
        tyre,
        brake_torque: BRAKE,
        ..tractor_spec()
    }
}

/// Trailer with its load: seven tonnes.
fn trailer() -> MachineSpec {
    MachineSpec {
        chassis_mass: 6640.0,
        body_half: Vec3::new(2.1, 0.5, 1.0),
        cabin: false,
        wheel_mass: 90.0,
        wheel_inertia: 9.0,
        radius: 0.5,
        front_radius: None,
        width: 0.4,
        wheelbase: 2.7,
        com_ahead: 1.35,
        com_height: 1.15,
        track: 1.9,
        tyre,
        brake_torque: 0.0,
    }
}

fn driveline() -> Result<Driveline> {
    let motor = Motored::new(Inverter::traction_60kw(), Motor::traction_60kw())?;
    let base = tractor_driveline();
    let axle = |l, r| Box::new(DiffNode::axle(Differential::Locked, l, r));
    Ok(Driveline {
        engine: motor.into(),
        // The shaft is always joined: the coupling grips at every speed.
        coupling: Coupling::Clutch(Clutch {
            stiffness: 150.0,
            capacity: 1000.0,
            engage: [-2.0e4, -1.9e4],
        }),
        gearbox: Gearbox {
            forward: vec![GEAR],
            final_drive: FINAL,
            ..base.gearbox
        },
        diff: DiffNode::new(
            Differential::Locked,
            Output::Geared(tractor().radius / tractor().wheel_radius(true), axle(0, 1)),
            Output::Diff(axle(2, 3)),
        ),
        ..base
    })
}

/// Energy since the start, J: at the driven wheels, and where it went.
#[derive(Clone, Copy, Default)]
struct Passed {
    wheels: f64,
    brakes: f64,
    rolling: f64,
    slip: f64,
    /// Given back by the springs and dampers of the tyres.
    bounce: f64,
    stack: f64,
    battery: f64,
}

/// Seconds, powers of fuel cell, battery and wheels in W, and hydrogen used so far, g.
#[derive(Clone, Copy, Default)]
struct Moment {
    time: f64,
    powers: [f64; 3],
    hydrogen: f64,
}

struct TractorHydrogen {
    world: RigidWorld,
    tractor: Machine,
    trailer: Machine,
    bodies: Vec<BodyHandle>,
    hitch: JointHandle,
    eye: JointHandle,
    line: Line,
    grid: LineState,
    stack: Stack,
    cells: StackState,
    split: Split,
    asked: SplitState,
    tank: Tank,
    gas: TankState,
    /// Hydrogen that the stack had drawn before the film, mol.
    before: f64,
    time: f64,
    /// Part of the torque that the driver has learned to give, N m, and the pedal now.
    learned: f64,
    drawn: f64,
    load: f64,
    /// The driver asks for more than the motor can give now.
    limited: bool,
    passed: Passed,
    /// Energy of motion, and of height, at the start, J.
    begun: [f64; 2],
    /// Mean powers in the order of [`PARTS`], W.
    power: [f64; 6],
    log: Vec<Moment>,
    gap_power: f64,
    gap_link: f64,
    /// Largest slip, strongest push of the trailer on the tractor, N, and speeds once under way.
    slip: f64,
    push: f64,
    pace: [f64; 2],
    battery: [f64; 2],
    braked: f64,
    /// Drops from the exhaust: when, where and how fast each one left it.
    drops: Vec<(f64, Vec3, Vec3)>,
    /// Water that had left before the film, mol.
    dry: f64,
}

const PARTS: [(&str, Color32); 6] = [
    ("at the wheels", palette::TEAL),
    ("climbing", palette::SKY),
    ("rolling", palette::GRAPHITE),
    ("tyre slip", palette::ROSE),
    ("speeding up", palette::BRICK),
    ("not accounted for", palette::STEEL),
];

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let long = TRACK[1] - TRACK[0];
    let count = (long / CELL) as usize + 1;
    let heights: Vec<f64> = (0..count)
        .map(|i| ground(TRACK[0] + CELL * i as f64))
        .collect();
    let field = Heightfield::from_scaled(3, count, heights.repeat(3), Vec3::new(long, 1.0, 20.0))?;
    let mut floor = ColliderDesc::new(ColliderGeometry::Heightfield(field));
    floor.pose = Transform::from_translation(Vec3::X * (0.5 * (TRACK[0] + TRACK[1])));
    floor.friction = 1.0;
    let floor = world.scene.insert_collider(floor)?;
    world.wheels.register_ground(&world.scene, floor, None)?;

    let axle = Vec3::X * START;
    let mut machine = car::build(&mut world, tractor(), axle)?;
    machine.vehicle =
        (machine.vehicle.clone()).with_driveline(driveline()?, Gear::Forward(1), false)?;
    let load = trailer();
    let hook = axle + HITCH;
    let ring = hook - Vec3::X * BAR;
    let back = Vec3::X * (ring.x - load.wheelbase - 0.6);
    let cart = car::build(&mut world, load, back)?;
    let bar = rigid::body(
        &mut world,
        Transform::from_translation(0.5 * (hook + ring)),
        40.0,
        Vec3::new(0.5, 10.0, 10.0),
    )?;
    let ball = JointType::Ball;
    let hitch = rigid::joint(&mut world, Some(machine.chassis), bar, ball, hook, Vec3::X)?;
    let eye = rigid::joint(&mut world, Some(bar), cart.chassis, ball, ring, Vec3::X)?;
    world.set_reaction_readout(true)?;

    let of = |m: &Machine| -> Vec<BodyHandle> {
        let wheels = m.vehicle.wheels.iter().map(|w| w.body);
        let rest = m.knuckles.iter().copied();
        std::iter::once(m.chassis)
            .chain(rest)
            .chain(wheels)
            .collect()
    };
    let bodies = [of(&machine), of(&cart), vec![bar]].concat();
    let [series, parallel] = BATTERY;
    let battery = Battery::new(Cell::energy_21700(), series, parallel).scattered(0.005, 0.02, 5);
    let line = Line::new(battery)?;
    let stack = Stack::road(STACK);
    let tank = Tank::wound(TANK);
    let mut scene = TractorHydrogen {
        world,
        tractor: machine,
        trailer: cart,
        bodies,
        hitch,
        eye,
        grid: line.resting(CHARGE, AIR),
        line,
        cells: stack.start(338.15),
        stack,
        split: Split::road(STACK),
        asked: SplitState {
            mean: BEFORE,
            stack: BEFORE,
        },
        gas: tank.filled(FULL, AIR),
        tank,
        before: 0.0,
        time: -WARM,
        learned: 0.0,
        drawn: 0.0,
        load: 0.0,
        limited: false,
        passed: Passed::default(),
        begun: [0.0; 2],
        power: [0.0; 6],
        log: Vec::new(),
        gap_power: 0.0,
        gap_link: 0.0,
        slip: 0.0,
        push: 0.0,
        pace: [f64::INFINITY, 0.0],
        battery: [0.0; 2],
        braked: 0.0,
        drops: Vec::new(),
        dry: 0.0,
    };
    for _ in 0..(WARM / STEP).round() as usize {
        scene.advance(STEP)?;
    }
    scene.time = 0.0;
    scene.passed = Passed::default();
    scene.before = scene.cells.tally.hydrogen;
    scene.dry = scene.cells.tally.water;
    scene.gas = scene.tank.filled(FULL, AIR);
    (scene.gap_link, scene.slip, scene.push, scene.braked) = (0.0, 0.0, 0.0, 0.0);
    scene.battery = [0.0; 2];
    scene.begun = scene.energies()?;
    Ok(Box::new(scene))
}

/// Work of the tyres of a machine on the ground in a step: rolling, slip and what their springs
/// gave back. Each force is taken about the place of the hub when it acted.
fn tyres(world: &RigidWorld, machine: &Machine, h: f64, passed: &mut Passed) -> Result<()> {
    let samples = world.wheels.samples(&world.scene);
    for wheel in &machine.vehicle.wheels {
        let hub = world.scene.body_pose(wheel.body)?.position;
        let twist = world.scene.body_velocity(wheel.body)?;
        let spin = -twist.angular.z;
        let mut left = h;
        for s in samples.iter().filter(|s| s.wheel == wheel.body) {
            let o = &s.output;
            let grip = o.force - o.normal * o.force.dot(o.normal);
            let whole = -o.torque_about(hub - twist.linear * left).dot(-Vec3::Z) * spin;
            let rolled = (o.rolling_moment * spin).abs();
            passed.rolling += s.dt * rolled;
            passed.slip += s.dt * (whole - rolled - grip.dot(twist.linear));
            passed.bounce += s.dt * (o.force - grip).dot(twist.linear);
            left -= s.dt;
        }
    }
    Ok(())
}

impl TractorHydrogen {
    fn train(&self) -> Result<&Powertrain> {
        let train = self.tractor.vehicle.powertrain.as_ref();
        Ok(train.ok_or("the tractor has no motor")?)
    }

    fn motor(&self) -> Result<(&Motored, &Supplied)> {
        let train = self.train()?;
        let motor = train.driveline.engine.machine();
        let both = motor.zip(train.state.engine.machine());
        Ok(both.ok_or("the motor is not on the line")?)
    }

    /// Place of the rear axle along the hills.
    fn place(&self) -> f64 {
        self.tractor.pose(&self.world).position.x - self.tractor.spec.com_ahead
    }

    fn speed(&self) -> f64 {
        let v = self.tractor.velocity(&self.world).linear;
        v.dot(self.tractor.heading(&self.world))
    }

    /// Energy of motion and of height of tractor, trailer and bar, J.
    fn energies(&self) -> Result<[f64; 2]> {
        let mut high = 0.0;
        for &b in &self.bodies {
            let mass = self.world.scene.body_mass_properties(b)?.mass;
            high += mass * G * self.world.scene.body_world_com(b)?.y;
        }
        let gravity = -self.world.scene.gravity().y / G;
        let whole = rigid::energy(&self.world, &self.bodies)?;
        Ok([whole - high * gravity, high * gravity])
    }

    /// Turning of the tractor's wheels in their bearings.
    fn spins(&self) -> Result<[f64; 4]> {
        let scene = &self.world.scene;
        let mut spins = [0.0; 4];
        for (i, wheel) in self.tractor.vehicle.wheels.iter().enumerate() {
            let axle = scene.body_pose(wheel.body)?.rotation * -Vec3::Z;
            let carrier = if i < 2 {
                self.tractor.knuckles[i]
            } else {
                self.tractor.chassis
            };
            let turning = scene.body_velocity(wheel.body)?.angular;
            spins[i] = (turning - scene.body_velocity(carrier)?.angular).dot(axle);
        }
        Ok(spins)
    }

    /// Energy at the wheels and where it went, in the order of [`PARTS`] without the last, J.
    fn parts(&self) -> Result<[f64; 5]> {
        let p = &self.passed;
        let [moving, high] = self.energies()?;
        Ok([
            p.wheels - p.brakes,
            high - self.begun[1],
            p.rolling,
            p.slip,
            moving - self.begun[0] - p.bounce,
        ])
    }

    /// Pedal, and the pressure on the brakes of the wheels.
    fn driver(&mut self, h: f64) -> Result<[f64; 2]> {
        let u = ((self.time - OFF) / 2.5).clamp(0.0, 1.0);
        let wanted = PACE * u * u * (3.0 - 2.0 * u);
        if u <= 0.0 {
            self.learned = 0.0;
            return Ok([0.0, 1.0]);
        }
        let behind = wanted - self.speed();
        self.learned = (self.learned + 300.0 * h * behind).clamp(-200.0, 200.0);
        let torque = 300.0 * behind + self.learned;
        let turning = self.train()?.state.engine_speed;
        let (motor, state) = self.motor()?;
        if torque >= 0.0 {
            let most = motor.range(&state.machine, state.supply, turning)[1];
            let pedal = motor.pedal(&state.machine, turning, torque);
            self.limited = torque > most;
            return Ok([pedal, 0.0]);
        }
        let split = motor.split_braking(&state.machine, state.supply, turning, -torque);
        let brake = split.rest * GEAR * FINAL / (4.0 * BRAKE);
        Ok([split.pedal, brake.min(1.0)])
    }

    /// Asks the fuel cell for its share, offers the motor the rest of the line, turns the wheels
    /// and settles the line with what the motor really took.
    fn advance(&mut self, h: f64) -> Result<()> {
        let limits = self.line.battery.limits(&self.grid.battery, h).power;
        let charge = self.line.battery.fraction(&self.grid.battery);
        let asked = (self.split).ask(&mut self.asked, self.load, charge, limits, h);
        let current = self.stack.demand(&self.cells, asked);
        let had = self.cells.tally.hydrogen;
        let stack = self.stack.advance(&mut self.cells, current, h);
        let used = self.cells.tally.hydrogen - had;
        self.tank.draw(&mut self.gas, used / h, AIR, h);

        let supply = self.line.supply(&self.grid, -stack, h);
        let train = self.tractor.vehicle.powertrain.as_mut();
        let motor = train.and_then(|t| t.state.engine.machine_mut());
        motor.ok_or("the motor is not on the line")?.supply = supply;
        let [throttle, brake] = self.driver(h)?;
        let input = VehicleInput {
            throttle,
            brake,
            ..Default::default()
        };
        self.tractor.vehicle.apply(&mut self.world, input, h)?;
        (self.trailer.vehicle).apply(&mut self.world, VehicleInput::default(), h)?;
        let was = self.spins()?;
        let vehicle = &mut self.tractor.vehicle;
        self.world.step_with_forces(
            h,
            |_, _| false,
            |_, state, h, wrenches| vehicle.drive(state, h, wrenches),
        )?;

        let spins = self.spins()?;
        for (i, wheel) in self.tractor.vehicle.readout().iter().enumerate() {
            let spin = 0.5 * (was[i] + spins[i]);
            self.passed.wheels += h * wheel.drive_torque * spin;
            // Below its slip speed a brake holds like a damper.
            let held = wheel.brake_torque * (spin.abs() / BRAKE_SLIP_SPEED).min(1.0);
            self.passed.brakes += h * held * spin.abs();
            if wheel.ground_speed > 1.0 {
                self.slip = self.slip.max(wheel.slip_ratio.abs());
            }
        }
        tyres(&self.world, &self.tractor, h, &mut self.passed)?;
        tyres(&self.world, &self.trailer, h, &mut self.passed)?;

        let supplied = self.motor()?.1.machine.tally.supplied;
        self.load = (supplied - self.drawn) / h;
        self.drawn = supplied;
        let step = self.line.step(&mut self.grid, &[stack], &[self.load], h);
        let given = step.battery.power;
        let gap = stack + given + step.missing - step.refused - self.load;
        self.gap_link = self.gap_link.max(gap.abs());
        self.braked += h * (step.missing + step.refused);
        self.passed.stack += h * stack;
        self.passed.battery += h * given;
        let heading = self.tractor.heading(&self.world);
        let pull = self.world.joint_reaction(self.eye);
        let pull = pull.map_or(0.0, |r| r.child.linear.dot(heading));
        if self.time > OFF {
            self.push = self.push.max(-pull);
        }
        self.time += h;
        Ok(())
    }

    fn hydrogen(&self) -> f64 {
        1e3 * H2.mass * (self.cells.tally.hydrogen - self.before)
    }

    /// Water let out since the start, g.
    fn water(&self) -> f64 {
        1e3 * H2O.mass * (self.cells.tally.water - self.dry)
    }

    /// Lets the drops go that the water of the fuel cell makes up.
    fn drip(&mut self) {
        let pose = self.tractor.pose(&self.world);
        let spec = &self.tractor.spec;
        let base = Vec3::new(spec.com_ahead, spec.com_height, 0.0);
        let at = pose.transform_point(EXHAUST - base);
        let speed = self.tractor.velocity(&self.world).linear;
        while DROP * (self.drops.len() + 1) as f64 <= self.water() {
            self.drops.push((self.time, at, speed));
        }
    }

    /// Falling drops, and the wet spots where they landed.
    fn draw_drops(&self, canvas: &mut Canvas) {
        for (k, &(when, from, speed)) in self.drops.iter().enumerate().rev().take(400) {
            let t = self.time - when;
            let at = from + speed * t - Vec3::Y * (0.5 * G * t * t);
            if at.y > ground(at.x) {
                canvas.ball(at, 0.04, WATER);
                continue;
            }
            let fall = (2.0 * (from.y - ground(from.x)) / G).sqrt();
            let x = from.x + speed.x * fall;
            let aside = 0.12 * (k as f64 * 2.4).sin();
            let spot = Vec3::new(x, ground(x), from.z + aside);
            canvas.cylinder(spot, spot + Vec3::Y * 0.006, 0.065, WATER);
        }
    }

    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        let seconds: &[f64] = &[0.0, 10.0, 20.0, 30.0, 40.0];
        let curves = [("fuel cell", CELLS), ("battery", PACK), ("wheels", WHEELS)];
        sheet.text(
            24,
            12,
            "power, kW; the battery is charged below zero",
            tone::INK,
        );
        let now = self.log.last().copied().unwrap_or_default();
        for (k, (name, colour)) in curves.into_iter().enumerate() {
            let x = 92 + 262 * k;
            sheet.fill(Area(x, 42, 16, 16), colour);
            let kw = 0.1 * (1e-2 * now.powers[k]).round() + 0.0;
            sheet.text(x + 26, 40, format!("{name} {kw:.1}"), tone::INK);
        }
        let area = Area(92, 74, 790, 260);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (-50.0, 65.0),
            x_ticks: seconds,
            y_ticks: &[-40.0, -20.0, 0.0, 20.0, 40.0, 60.0],
        };
        let map = sheet.axes(area, &axes);
        let zero = [map(0.0, 0.0), map(SPEC.seconds, 0.0)];
        sheet.line(area, zero[0], zero[1], 2.0, tone::INK);
        for (k, (_, colour)) in curves.into_iter().enumerate() {
            let line = self.log.iter().map(|m| (m.time, 1e-3 * m.powers[k]));
            sheet.curve(area, &map, line, 3.0, colour);
        }
        sheet.text(
            24,
            372,
            format!("hydrogen used, g: {:.1}", now.hydrogen),
            tone::INK,
        );
        let area = Area(92, 402, 790, 90);
        let axes = Axes {
            y: (0.0, 16.0),
            y_ticks: &[0.0, 5.0, 10.0, 15.0],
            ..axes
        };
        let map = sheet.axes(area, &axes);
        let line = self.log.iter().map(|m| (m.time, m.hydrogen));
        sheet.curve(area, &map, line, 3.0, GAS);
        sheet.text(760, 516, "seconds", tone::INK);

        sheet.text(24, 548, "where the power of the wheels goes, kW", tone::INK);
        let area = Area(250, 580, 632, 176);
        let axes = Axes {
            x: (-50.0, 65.0),
            y: (0.0, 1.0),
            x_ticks: &[-40.0, -20.0, 0.0, 20.0, 40.0, 60.0],
            y_ticks: &[],
        };
        let map = sheet.axes(area, &axes);
        for (i, ((name, colour), power)) in PARTS.into_iter().zip(self.power).enumerate() {
            let y = area.1 + 6 + 28 * i;
            let kw = 1e-3 * power;
            let to = |kw: f64| map(kw.clamp(-50.0, 65.0), 0.0).0 as usize;
            let (start, end) = (to(kw.min(0.0)), to(kw.max(0.0)));
            sheet.fill(Area(start, y, end - start, 22), colour);
            sheet.text(24, y + 1, name, tone::INK);
            let at = (end + 12).min(area.0 + area.2 - 60);
            sheet.text(
                at,
                y + 1,
                format!("{:.1}", 0.1 * (10.0 * kw).round() + 0.0),
                tone::INK,
            );
        }

        sheet.text(
            24,
            796,
            "height of the ground, m, and the tractor",
            tone::INK,
        );
        let area = Area(92, 826, 790, 76);
        let axes = Axes {
            x: (-10.0, 110.0),
            y: (-0.5, 3.0),
            x_ticks: &[0.0, 25.0, 50.0, 75.0, 100.0],
            y_ticks: &[0.0, 2.0],
        };
        let map = sheet.axes(area, &axes);
        let line = (-40..=440).map(|i| 0.25 * i as f64);
        sheet.curve(area, &map, line.map(|x| (x, ground(x))), 3.0, tone::INK);
        let x = self.place();
        let at = map(x, ground(x));
        sheet.line(area, at, at, 14.0, palette::SKY);
        sheet.text(620, 926, "metres along the track", tone::INK);
        sheet.into_panel("Fuel cell, battery and wheels")
    }

    /// The hills, laid with pale tiles and cut open along the track: the layers inside lie level.
    /// A stripe and a post stand every five metres.
    fn draw_ground(&self, canvas: &mut Canvas, x: f64) {
        const NEAR: f64 = 1.9;
        let first = ((x - 40.0) / CELL).floor() as i64;
        let place = |i: i64| CELL * i as f64;
        for i in first..first + (80.0 / CELL) as i64 {
            let [a, b] = [place(i), place(i + 1)];
            let point = |x: f64, z: f64| Vec3::new(x, ground(x), z);
            let colour = if i.rem_euclid((5.0 / CELL) as i64) == 0 {
                palette::AMBER
            } else {
                outdoor::TILE
            };
            for (far, near, colour) in [(-60.0, -3.0, outdoor::TILE), (-3.0, NEAR, colour)] {
                let [p, q, r, s] =
                    [(a, far), (b, far), (b, near), (a, near)].map(|(x, z)| point(x, z));
                outdoor::slab(canvas, [p, q, r], colour);
                outdoor::slab(canvas, [p, r, s], colour);
            }
            for k in 0..14 {
                let low = -5.0 + 0.5 * f64::from(k);
                let cut = |x: f64, y: f64| Vec3::new(x, y.min(ground(x)), NEAR);
                let face = [
                    cut(a, low),
                    cut(b, low),
                    cut(b, low + 0.5),
                    cut(a, low + 0.5),
                ];
                let colour = [palette::SAND, palette::BRICK][k as usize % 2];
                if face[3].y > face[0].y || face[2].y > face[1].y {
                    canvas.quad(face, face[0] - Vec3::Z, colour);
                }
            }
        }
        let first = ((x - 30.0) / 5.0).ceil() as i64;
        for i in first..first + 12 {
            let foot = 5.0 * i as f64 + 0.5 * CELL;
            let foot = Vec3::new(foot, ground(foot), -2.8);
            canvas.cylinder(foot, foot + Vec3::Y * 1.1, 0.05, palette::CORAL);
            canvas.ball(foot + Vec3::Y * 1.1, 0.11, palette::CORAL);
        }
    }

    /// Tyres and rims with spokes that show how fast they turn.
    fn draw_wheels(&self, canvas: &mut Canvas, machine: &Machine) {
        let spec = &machine.spec;
        for wheel in &machine.vehicle.wheels {
            let Ok(w) = self.world.scene.body_pose(wheel.body) else {
                continue;
            };
            let r = spec.wheel_radius(wheel.steer.is_some());
            let half = 0.5 * spec.width * (r / spec.radius).sqrt();
            let across = w.rotation * Vec3::Z;
            for (out, radius, colour) in [
                (0.94, 0.95 * r, palette::GRAPHITE),
                (0.98, 0.60 * r, palette::IVORY),
                (1.06, 0.14 * r, palette::TEAL),
            ] {
                let end = across * (half * out);
                canvas.rod(w.position - end, w.position + end, radius, 48, colour);
            }
            for i in 0..36 {
                let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                let turn = Quat::from_rotation_z(TAU * i as f64 / 36.0);
                let slant = turn * Quat::from_rotation_x(0.6 * side);
                let at = turn * Vec3::X * (0.955 * r) + Vec3::Z * (0.48 * half * side);
                let bar = Transform::new(w.position + w.rotation * at, w.rotation * slant);
                let size = Vec3::new(0.045 * r, 0.032 * r, 0.52 * half);
                canvas.cuboid(bar, size, palette::GRAPHITE);
            }
            for i in 0..12 {
                let side = if i < 6 { 1.0 } else { -1.0 };
                let (sin, cos) = (TAU * i as f64 / 6.0).sin_cos();
                let at = |d: f64| {
                    let out = Vec3::new(d * cos, d * sin, 0.99 * half * side);
                    w.position + w.rotation * out
                };
                canvas.cylinder(at(0.1 * r), at(0.56 * r), 0.04 * r, palette::TEAL);
            }
        }
    }

    /// Open frame with tank, fuel cell, battery and motor in the colours of the panel.
    fn draw_tractor(&self, canvas: &mut Canvas) {
        let pose = self.tractor.pose(&self.world);
        let spec = &self.tractor.spec;
        let base = Vec3::new(spec.com_ahead, spec.com_height, 0.0);
        let at = |[x, y, z]: [f64; 3]| pose.transform_point(Vec3::new(x, y, z) - base);
        let rod = |canvas: &mut Canvas, a: [f64; 3], b: [f64; 3], r: f64, colour| {
            let [a, b] = [a, b].map(at);
            canvas.cylinder(a, b, r, colour);
            canvas.ball(a, r, colour);
            canvas.ball(b, r, colour);
        };
        let block = |canvas: &mut Canvas, middle: [f64; 3], [x, y, z]: [f64; 3], colour| {
            let place = Transform::new(at(middle), pose.rotation);
            canvas.cuboid(place, Vec3::new(x, y, z), colour);
        };
        let blue = palette::SKY;
        for side in [-1.0, 1.0] {
            let z = 0.34 * side;
            rod(canvas, [-0.6, 0.72, z], [3.45, 0.72, z], 0.05, blue);
            rod(canvas, [3.45, 0.72, z], [3.45, 1.84, z], 0.035, blue);
            rod(canvas, [3.45, 1.84, z], [1.45, 1.94, z], 0.035, blue);
            rod(canvas, [1.45, 1.94, z], [1.45, 0.72, z], 0.035, blue);
            let z = 0.62 * side;
            for (x, foot) in [(-0.45, 1.05), (1.0, 0.95)] {
                rod(canvas, [x, foot, z], [x, 2.5, 0.9 * z], 0.035, blue);
            }
            rod(
                canvas,
                [-0.45, 2.5, 0.9 * z],
                [1.0, 2.5, 0.9 * z],
                0.035,
                blue,
            );
            rod(canvas, [-0.45, 1.05, z], [1.0, 0.95, z], 0.035, blue);
        }
        for [x, y, z] in [
            [3.45, 0.72, 0.34],
            [3.45, 1.84, 0.34],
            [1.45, 1.94, 0.34],
            [-0.6, 0.72, 0.34],
            [-0.45, 2.5, 0.56],
            [1.0, 2.5, 0.56],
            [1.0, 0.95, 0.62],
            [-0.45, 1.05, 0.62],
        ] {
            rod(canvas, [x, y, -z], [x, y, z], 0.035, blue);
        }
        block(
            canvas,
            [0.15, 1.28, 0.0],
            [0.24, 0.05, 0.24],
            palette::BRICK,
        );
        block(
            canvas,
            [-0.08, 1.55, 0.0],
            [0.04, 0.26, 0.24],
            palette::BRICK,
        );

        // Tank on the roof, with its pipe to the fuel cell.
        canvas.capsule(at([-0.35, 2.78, 0.0]), at([0.9, 2.78, 0.0]), 0.23, GAS);
        for x in [-0.2, 0.75] {
            rod(canvas, [x, 2.5, -0.3], [x, 2.62, 0.0], 0.03, blue);
            rod(canvas, [x, 2.5, 0.3], [x, 2.62, 0.0], 0.03, blue);
        }
        let pipe = [
            [1.1, 2.78, 0.0],
            [1.25, 2.6, 0.2],
            [1.25, 2.06, 0.2],
            [2.3, 2.06, 0.2],
            [2.5, 1.66, 0.2],
        ];
        for w in pipe.windows(2) {
            rod(canvas, w[0], w[1], 0.022, GAS);
        }
        // The fuel cell: plates in a row, every fourth cell drawn.
        for k in 0..STACK / 4 {
            let x = 2.54 + 0.018 * k as f64;
            block(canvas, [x, 1.6, 0.0], [0.006, 0.14, 0.24], CELLS);
        }
        block(
            canvas,
            [2.9, 1.6, 0.0],
            [0.36, 0.125, 0.225],
            palette::GRAPHITE,
        );
        for x in [2.52, 3.27] {
            block(
                canvas,
                [x, 1.6, 0.0],
                [0.015, 0.16, 0.26],
                palette::GRAPHITE,
            );
        }
        // The battery: ten boxes of cells.
        for k in 0..10 {
            let x = 2.42 + 0.1 * k as f64;
            block(canvas, [x, 1.17, 0.0], [0.045, 0.2, 0.26], PACK);
        }
        block(
            canvas,
            [2.87, 1.17, 0.0],
            [0.5, 0.18, 0.24],
            palette::GRAPHITE,
        );
        // Motor with its cables, gears and axles.
        let motor = [at([1.68, 1.02, 0.0]), at([2.12, 1.02, 0.0])];
        canvas.rod(motor[0], motor[1], 0.2, 40, palette::ROSE);
        for x in [1.74, 1.9, 2.06] {
            let ends = [at([x - 0.02, 1.02, 0.0]), at([x + 0.02, 1.02, 0.0])];
            canvas.rod(ends[0], ends[1], 0.225, 40, palette::ROSE);
        }
        block(canvas, [1.9, 1.45, 0.0], [0.22, 0.09, 0.2], palette::ROSE);
        for z in [-0.1, 0.1] {
            rod(canvas, [2.38, 1.2, z], [2.12, 1.42, z], 0.018, PACK);
            rod(canvas, [2.52, 1.58, z], [2.1, 1.5, z], 0.018, CELLS);
            rod(
                canvas,
                [1.85, 1.38, z],
                [1.85, 1.2, z],
                0.018,
                palette::ROSE,
            );
        }
        let exhaust = [EXHAUST.x, EXHAUST.y, EXHAUST.z];
        let down = [2.3, 0.62, 0.42];
        rod(canvas, [2.42, 1.5, 0.26], down, 0.035, WATER);
        rod(canvas, down, exhaust, 0.035, WATER);
        let teal = palette::TEAL;
        rod(canvas, [1.68, 1.02, 0.0], [1.2, 1.02, 0.0], 0.05, teal);
        block(canvas, [0.92, 0.95, 0.0], [0.34, 0.2, 0.2], teal);
        rod(canvas, [0.58, 0.8, 0.0], [0.15, 0.78, 0.0], 0.05, teal);
        rod(canvas, [1.2, 0.8, 0.0], [2.7, 0.66, 0.0], 0.04, teal);
        for (x, r, high) in [
            (0.0, 0.2, spec.radius),
            (spec.wheelbase, 0.15, spec.wheel_radius(true)),
        ] {
            canvas.ball(at([x, high, 0.0]), r, teal);
            let end = 0.5 * spec.track - 0.2;
            canvas.rod(at([x, high, -end]), at([x, high, end]), 0.06, 24, teal);
        }
        rod(canvas, [-0.6, 0.72, 0.0], [-1.0, 0.75, 0.0], 0.06, blue);
        self.draw_wheels(canvas, &self.tractor);
    }

    /// Flat trailer with four blocks of concrete.
    fn draw_trailer(&self, canvas: &mut Canvas) {
        let pose = self.trailer.pose(&self.world);
        let spec = &self.trailer.spec;
        let base = Vec3::new(spec.com_ahead, spec.com_height, 0.0);
        let block = |canvas: &mut Canvas, x: f64, y: f64, half: Vec3, colour| {
            let at = pose.transform_point(Vec3::new(x, y, 0.0) - base);
            canvas.cuboid(Transform::new(at, pose.rotation), half, colour);
        };
        let middle = 0.5 * spec.wheelbase;
        block(
            canvas,
            middle,
            1.08,
            Vec3::new(2.1, 0.07, 1.05),
            palette::CORAL,
        );
        block(
            canvas,
            middle,
            0.8,
            Vec3::new(1.9, 0.22, 0.3),
            palette::CORAL,
        );
        for k in 0..4 {
            let x = middle - 1.44 + 0.96 * k as f64;
            let colour = [palette::SKY, palette::ROSE][k % 2];
            block(canvas, x, 1.5, Vec3::new(0.42, 0.34, 0.75), colour);
        }
        for x in [0.0, spec.wheelbase] {
            let end = 0.5 * spec.track - 0.15;
            let at = |z: f64| pose.transform_point(Vec3::new(x, spec.radius, z) - base);
            canvas.rod(at(-end), at(end), 0.06, 24, palette::CORAL);
        }
        self.draw_wheels(canvas, &self.trailer);
    }
}

impl Scene for TractorHydrogen {
    fn step(&mut self, dt: f64) -> Result<()> {
        let (before, had) = (self.parts()?, self.passed);
        let steps = (dt / STEP).ceil().max(1.0);
        for _ in 0..steps as usize {
            self.advance(dt / steps)?;
            self.drip();
        }
        let after = self.parts()?;
        let mut powers = [0.0; 6];
        for i in 0..5 {
            powers[i] = (after[i] - before[i]) / dt;
        }
        powers[5] = powers[0] - powers[1..5].iter().sum::<f64>();
        self.gap_power = self.gap_power.max(powers[5].abs());
        let blend = 1.0 - (-dt / 0.1).exp();
        for (mean, power) in self.power.iter_mut().zip(powers) {
            *mean += blend * (power - *mean);
        }
        let given = (self.passed.battery - had.battery) / dt;
        self.battery = [self.battery[0].min(given), self.battery[1].max(given)];
        if self.time > OFF + 5.0 {
            let v = self.speed();
            self.pace = [self.pace[0].min(v), self.pace[1].max(v)];
        }
        self.log.push(Moment {
            time: self.time,
            powers: [(self.passed.stack - had.stack) / dt, given, self.power[0]],
            hydrogen: self.hydrogen(),
        });
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        canvas.relief = true;
        let u = ((self.time - 3.5) / 3.0).clamp(0.0, 1.0);
        let away = u * u * (3.0 - 2.0 * u);
        let mix = |i: usize| CLOSE[i] + away * (WIDE[i] - CLOSE[i]);
        let x = self.place() + mix(0);
        // The view follows the hills but not every dip of the tractor.
        let high = [-3.0, -1.0, 1.0, 3.0]
            .map(|d| ground(x + d))
            .iter()
            .sum::<f64>()
            / 4.0;
        canvas.focus = Some(Vec3::new(x, high + mix(1), 0.0));
        canvas.locked = true;
        let distance = CLOSE[2] * (WIDE[2] / CLOSE[2]).powf(away);
        canvas.camera = Some(camera([0.0; 3], distance, YAW, PITCH));
        canvas.ground(|canvas| self.draw_ground(canvas, x));
        canvas.hero(|canvas| {
            self.draw_drops(canvas);
            self.draw_tractor(canvas);
            self.draw_trailer(canvas);
            let ends = [self.hitch, self.eye].map(|j| rigid::joint_anchors(&self.world, j));
            if let [Ok((a, _)), Ok((b, _))] = ends {
                canvas.cylinder(a, b, 0.06, palette::CORAL);
                canvas.ball(a, 0.09, palette::CORAL);
                canvas.ball(b, 0.09, palette::CORAL);
            }
        });
        canvas.panel_with(|| self.plots());
        let x = self.place();
        let doing = match ground(x + 0.5) - ground(x - 0.5) {
            _ if self.speed() < 0.05 => "standing",
            s if s > 0.02 && self.limited => "motor at its limit",
            s if s > 0.02 => "uphill",
            s if s < -0.02 => "downhill",
            _ if ground(x) > 0.5 * HIGH => "top of the hill",
            _ if x > 5.0 && x < HILLS * LONG - 5.0 => "bottom of the valley",
            _ => "level",
        };
        let charge = 100.0 * self.line.battery.fraction(&self.grid.battery);
        canvas.reserve([
            "real speed",
            "10.0 km/h, motor at its limit",
            "battery 60.00 % full",
        ]);
        canvas.text("real speed");
        canvas.text(format!("{:.1} km/h, {doing}", 3.6 * self.speed()));
        canvas.text(format!("battery {charge:.2} % full"));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.cells.voltage.is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let parts = self.parts().unwrap_or([f64::NAN; 5]);
        let gap = parts[0] - parts[1..].iter().sum::<f64>();
        let used = self.cells.tally.hydrogen - self.before;
        let through = self.passed.stack + self.passed.battery.abs();
        vec![
            Check::at_most(
                "not accounted for / energy at the wheels",
                100.0 * (gap / parts[0]).abs(),
                0.5,
                "%",
            ),
            Check::at_most(
                "not accounted for, any frame",
                1e-3 * self.gap_power,
                0.5,
                "kW",
            ),
            Check::at_most("sum of the line, any step", self.gap_link, 1e-6, "W"),
            Check::at_most(
                "hydrogen out of the tank / into the fuel cell",
                1e6 * (self.gas.taken / used - 1.0).abs(),
                1.0,
                "ppm",
            ),
            Check::at_most(
                "power that nobody gave or took / energy of the line",
                100.0 * self.braked / through,
                0.1,
                "%",
            ),
            Check::at_least("lowest speed under way", self.pace[0], 2.25, "m/s"),
            Check::at_most("highest speed", self.pace[1], 2.75, "m/s"),
            Check::at_most("largest slip of a driven wheel", self.slip, 0.15, ""),
            Check::at_least("way of the tractor", self.place() - START, 90.0, "m"),
            Check::at_least("most from the battery", 1e-3 * self.battery[1], 20.0, "kW"),
            Check::at_most("most into the battery", 1e-3 * self.battery[0], -15.0, "kW"),
            Check::at_least("push of the trailer downhill", 1e-3 * self.push, 1.0, "kN"),
        ]
    }
}
