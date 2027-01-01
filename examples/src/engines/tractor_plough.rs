use super::cutaway::{self, Stand};
use super::diesel_pto::{engine, smooth};
use super::gears::Gears;
use super::pace::Pace;
use super::sound::{self, Track};
use crate::harness::car::{self, G, Machine, MachineSpec};
use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::vehicles::car_slalom::gear_name;
use crate::vehicles::tractor_pull::{tractor_driveline, tractor_spec};
use molla_combustion::{CombustionEngine, EngineState, Tally};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;
use molla_sim::{Heightfield, JointTargetMode};
use molla_solvers::vehicle::{Powertrain, VehicleInput};
use molla_vehicle::{
    BrushTire, Clutch, Coupling, DiffNode, Differential, Driveline, EngineModel, EngineRun, Gear,
    Gearbox, Output, Powershift, TireModel,
};
use std::f64::consts::{FRAC_PI_2, TAU};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "tractor_plough",
    about: "A diesel tractor ploughs up a hill; in heavy soil it has to change down.",
    look_for: "on the flat the engine has power to spare; on the slope the governor adds fuel; in the strip of clay the plough needs more than the engine has, its speed falls and the driver changes down without a break in the pull. The pull of the soil comes from a published formula (ASABE D497); that the soil also pulls the plough down with a quarter of that, and that the wheels roll at 8 % of their load, is assumed; engine, gears, tyres and weights are simulated. The turned soil is only drawn.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], WIDE[2], YAW, PITCH[1])),
    seconds: 28.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Slow and close at the engine first, then at real speed with the whole machine in view.
const PACE: Pace = Pace::new(60.0, 4.5, 3.0);
/// Aim of the camera ahead of the rear axle and above the ground, and its distance, m.
const CLOSE: [f64; 3] = [2.35, 1.30, 3.6];
const WIDE: [f64; 3] = [0.35, 1.25, 11.5];
const YAW: f64 = 0.14;
/// Height of the camera as an angle, close and wide.
const PITCH: [f64; 2] = [0.62, 0.17];
/// Longest step of the bodies, s.
const STEP: f64 = 1.0 / 240.0;

/// Where the rear axle starts, and the time until the film begins.
const START: f64 = -8.0;
const WARM: f64 = 3.0;
/// Foot of the slope, its angle, and the radius of the ground between flat and slope.
const FOOT: f64 = 6.0;
const SLOPE: f64 = 7.0 * std::f64::consts::PI / 180.0;
const BEND: f64 = 35.0;
/// The strip of clay.
const CLAY: [f64; 2] = [15.0, 25.0];
/// Dark red, against the pale brown of the lighter soil.
const CLAY_COLOUR: Color32 = Color32::from_rgb(150, 52, 44);
const FIELD: [f64; 2] = [-60.0, 60.0];
const CELL: f64 = 0.25;

/// Draught of a mouldboard plough by ASABE D497, N per m of width and cm of depth at a speed in
/// km/h: `F (A + C S^2)`, with the soil factor `F` of medium and of fine soil.
const A: f64 = 652.0;
const C: f64 = 5.1;
const MEDIUM: f64 = 0.70;
const FINE: f64 = 1.0;
/// Down pull of the soil on the plough over its draught.
const SUCTION: f64 = 0.25;
const WIDTH: f64 = 0.35;
const DEPTH: f64 = 0.25;
/// Rolling resistance of the tyres on the field over their load.
const ROLLING: f64 = 0.08;

const PLOUGH_MASS: f64 = 900.0;
/// Centre of the plough and the hitch, from the point on the ground below the rear axle.
const PLOUGH: Vec3 = Vec3::new(-2.35, 0.62, 0.0);
const HITCH: Vec3 = Vec3::new(-0.85, 0.60, 0.0);
/// Tips of the shares from the centre of the plough, when it works at full depth.
const SHARES: [Vec3; 3] = [
    Vec3::new(0.80, -DEPTH - 0.62, 0.35),
    Vec3::new(0.0, -DEPTH - 0.62, 0.0),
    Vec3::new(-0.80, -DEPTH - 0.62, -0.35),
];
/// Speed of the engine at which the driver changes down, rad/s.
const LUGGED: f64 = 1700.0 * TAU / 60.0;

const BARS: [(&str, Color32); 8] = [
    ("in the fuel", palette::CORAL),
    ("at the crankshaft", palette::LIME),
    ("at the wheels", palette::TEAL),
    ("pulling the plough", palette::AMBER),
    ("climbing", palette::SKY),
    ("rolling", palette::GRAPHITE),
    ("tyre slip", palette::ROSE),
    ("speeding up", palette::VIOLET),
];

fn ground(x: f64) -> f64 {
    let run = x - FOOT;
    let bent = BEND * SLOPE.sin();
    if run <= 0.0 {
        0.0
    } else if run < bent {
        BEND - (BEND * BEND - run * run).sqrt()
    } else {
        BEND * (1.0 - SLOPE.cos()) + SLOPE.tan() * (run - bent)
    }
}

/// Direction along the ground up the field, and away from the ground.
fn frame(x: f64) -> [Vec3; 2] {
    let run = ((x - FOOT) / BEND).clamp(0.0, SLOPE.sin());
    let along = Vec3::new((1.0 - run * run).sqrt(), run, 0.0);
    [along, Vec3::new(-along.y, along.x, 0.0)]
}

fn soil(x: f64) -> f64 {
    if (CLAY[0]..CLAY[1]).contains(&x) {
        FINE
    } else {
        MEDIUM
    }
}

/// Force of the soil on a share whose tip is at `tip` and moves at `velocity`.
fn soil_force(tip: Vec3, velocity: Vec3) -> Vec3 {
    let [along, up] = frame(tip.x);
    let depth = (ground(tip.x) - tip.y) * up.y;
    if depth <= 0.0 {
        return Vec3::ZERO;
    }
    let speed = velocity.dot(along);
    let kmh = 3.6 * speed;
    let draught = soil(tip.x) * (A + C * kmh * kmh) * WIDTH * 100.0 * depth;
    (along + up * SUCTION) * (-draught * (speed / 0.05).tanh())
}

fn tyre(radius: f64, load: f64) -> Arc<dyn TireModel> {
    let brush = BrushTire::from_slip_stiffness(radius, load, 0.12 * radius, 10.0, 8.0, 0.85);
    Arc::new(BrushTire {
        rolling_resistance: ROLLING,
        ..brush
    })
}

pub(super) fn spec() -> MachineSpec {
    MachineSpec {
        com_ahead: 1.45,
        com_height: 1.2,
        radius: 0.85,
        front_radius: Some(0.65),
        tyre,
        ..tractor_spec()
    }
}

pub(super) fn driveline() -> Result<Driveline> {
    let axle = |l, r| Box::new(DiffNode::axle(Differential::Locked, l, r));
    Ok(Driveline {
        engine: engine()?.into(),
        coupling: Coupling::Powershift(Powershift {
            clutch: Clutch {
                stiffness: 400.0,
                capacity: 900.0,
                engage: [70.0, 100.0],
            },
            hold: 0.7,
            swap: 0.15,
            patience: 1.0,
        }),
        gearbox: Gearbox {
            forward: vec![6.6, 5.45],
            ..tractor_driveline().gearbox
        },
        diff: DiffNode::new(
            Differential::Locked,
            Output::Geared(spec().radius / spec().wheel_radius(true), axle(0, 1)),
            Output::Diff(axle(2, 3)),
        ),
        ..tractor_driveline()
    })
}

/// Energy since the start, J.
#[derive(Clone, Copy, Default)]
struct Passed {
    crank: f64,
    wheels: f64,
    plough: f64,
    rolling: f64,
    slip: f64,
    /// Given back by the springs and dampers of the tyres.
    bounce: f64,
}

/// Sums over a stretch of steady driving.
#[derive(Clone, Copy, Default)]
struct Stretch {
    count: f64,
    /// Load of the front and of all wheels, and both by the sum of moments and forces.
    front: [f64; 2],
    all: [f64; 2],
    /// Pull at the hitch, and draught with the weight of the plough down the slope.
    pull: [f64; 2],
    draught: f64,
}

struct TractorPlough {
    world: RigidWorld,
    tractor: Machine,
    plough: BodyHandle,
    hitch: JointHandle,
    lift: f64,
    pace: Pace,
    sound: Track,
    time: f64,
    begun: Tally,
    stored: f64,
    /// Height and motion energy at the start.
    energy: [f64; 2],
    passed: Passed,
    gears: Gears,
    /// Mean power of each bar, W.
    power: [f64; 8],
    /// Largest gap between the power at the wheels and the bars below it, W.
    gap: f64,
    /// Seconds of film, engine speed in rpm, fuel per injection in mg.
    log: Vec<[f64; 3]>,
    /// The flat, and the slope before the clay.
    stretches: [Stretch; 2],
    slips: [f64; 2],
    /// Road speed when the driver changes down, and the lowest after it.
    shift: Option<[f64; 2]>,
    lowest: f64,
    /// Where the first share began to cut.
    first: f64,
    turned: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let count = ((FIELD[1] - FIELD[0]) / CELL) as usize + 1;
    let line: Vec<f64> = (0..count)
        .map(|i| ground(FIELD[0] + CELL * i as f64))
        .collect();
    let size = Vec3::new(FIELD[1] - FIELD[0], 1.0, 20.0);
    let field = Heightfield::from_scaled(3, count, line.repeat(3), size)?;
    let mut floor = ColliderDesc::new(ColliderGeometry::Heightfield(field));
    floor.friction = 1.0;
    let floor = world.scene.insert_collider(floor)?;
    world.wheels.register_ground(&world.scene, floor, None)?;

    let axle = Vec3::new(START, 0.0, 0.0);
    let mut tractor = car::build(&mut world, spec(), axle)?;
    tractor.vehicle =
        tractor
            .vehicle
            .clone()
            .with_driveline(driveline()?, Gear::Forward(2), false)?;
    let plough = rigid::body(
        &mut world,
        Transform::from_translation(axle + PLOUGH),
        PLOUGH_MASS,
        rigid::box_inertia(PLOUGH_MASS, Vec3::new(1.2, 0.3, 0.45)),
    )?;
    let hitch = rigid::joint(
        &mut world,
        Some(tractor.chassis),
        plough,
        JointType::Revolute,
        axle + HITCH,
        Vec3::Z,
    )?;
    world.set_reaction_readout(true)?;
    let speed = 1.6;
    tractor.launch(&mut world, speed)?;
    world
        .scene
        .set_body_velocity(plough, SpatialVector::new(Vec3::X * speed, Vec3::ZERO))?;
    let mut scene = TractorPlough {
        world,
        tractor,
        plough,
        hitch,
        lift: 0.0,
        pace: PACE,
        sound: Track::default(),
        time: 0.0,
        begun: Tally::default(),
        stored: 0.0,
        energy: [0.0; 2],
        passed: Passed::default(),
        gears: Gears::default(),
        power: [0.0; 8],
        gap: 0.0,
        log: Vec::new(),
        stretches: Default::default(),
        slips: [0.0; 2],
        shift: None,
        lowest: f64::INFINITY,
        first: START + PLOUGH.x + SHARES[2].x,
        turned: 0.0,
    };
    if let Some(p) = &mut scene.tractor.vehicle.powertrain {
        p.state.engine_speed = CombustionEngine::from_rpm(2200.0);
    }
    // The last part in fine steps like those of the film, so that the bars start at rest.
    for (seconds, rate) in [(WARM - 0.8, 30.0), (0.8, 1440.0)] {
        for _ in 0..(seconds * rate) as usize {
            scene.advance(1.0 / rate)?;
        }
    }
    scene.time = 0.0;
    scene.passed = Passed::default();
    scene.gears = Gears::default();
    scene.stretches = Default::default();
    scene.slips = [0.0; 2];
    if let Some(p) = &mut scene.tractor.vehicle.powertrain
        && let EngineRun::Cylinders(gas) = &mut p.state.engine
    {
        gas.record = Some(Vec::new());
    }
    let gas = scene.gas()?;
    (scene.begun, scene.stored) = (gas.tally, gas.stored());
    scene.energy = scene.energies()?;
    Ok(Box::new(scene))
}

pub(super) fn train(tractor: &Machine) -> Result<&Powertrain> {
    let train = tractor.vehicle.powertrain.as_ref();
    Ok(train.ok_or("the tractor has no engine")?)
}

pub(super) fn gas(tractor: &Machine) -> Result<&EngineState> {
    match &train(tractor)?.state.engine {
        EngineRun::Cylinders(state) => Ok(state),
        _ => Err("the engine has no cylinders".into()),
    }
}

impl TractorPlough {
    fn train(&self) -> Result<&Powertrain> {
        train(&self.tractor)
    }

    fn gas(&self) -> Result<&EngineState> {
        gas(&self.tractor)
    }

    fn engine_speed(&self) -> f64 {
        self.train().map_or(0.0, |p| p.state.engine_speed)
    }

    fn speed(&self) -> f64 {
        self.tractor.velocity(&self.world).linear.length()
    }

    /// Fuel of the last injection of all cylinders, mg.
    fn fuel(&self) -> f64 {
        let fuel = |g: &EngineState| {
            let all = g.chambers.iter().map(|c| 1e6 * c.fuel()[0]);
            all.fold(0.0, f64::max)
        };
        self.gas().map_or(0.0, fuel)
    }

    /// Every body of the machine.
    fn bodies(&self) -> impl Iterator<Item = BodyHandle> + '_ {
        let wheels = self.tractor.vehicle.wheels.iter().map(|w| w.body);
        let knuckles = self.tractor.knuckles.iter().copied();
        [self.tractor.chassis, self.plough]
            .into_iter()
            .chain(knuckles)
            .chain(wheels)
    }

    /// Mass and centre of every body.
    fn weights(&self) -> Result<Vec<(f64, Vec3)>> {
        let one = |b| {
            let mass = self.world.scene.body_mass_properties(b)?.mass;
            Ok((mass, self.world.scene.body_pose(b)?.position))
        };
        self.bodies().map(one).collect()
    }

    /// Energy of the height, and of all motion.
    fn energies(&self) -> Result<[f64; 2]> {
        let height = self.weights()?.iter().map(|(m, p)| m * G * p.y).sum();
        let bodies: Vec<BodyHandle> = self.bodies().collect();
        let all = rigid::energy(&self.world, &bodies)?;
        Ok([height, all - height])
    }

    fn tips(&self) -> Result<[Vec3; 3]> {
        let pose = self.world.scene.body_pose(self.plough)?;
        Ok(SHARES.map(|s| pose.transform_point(s)))
    }

    /// Lifts or lowers the plough so that it keeps its depth.
    fn set_lift(&mut self, h: f64) -> Result<()> {
        let depth = |p: &Vec3| (ground(p.x) - p.y) * frame(p.x)[1].y;
        let mean = self.tips()?.iter().map(depth).sum::<f64>() / 3.0;
        self.lift += h * 4.0 * (DEPTH - mean) / 1.5;
        self.world.scene.set_joint_motor(
            self.hitch,
            JointAxis::AngX,
            JointMotor {
                mode: JointTargetMode::Position,
                target_position: self.lift,
                stiffness: 3.0e6,
                damping: 2.0e5,
                max_force: 1.0e5,
                ..Default::default()
            },
        )?;
        Ok(())
    }

    /// Work of the wheels on the ground, split into slip and rolling, and the loads and pulls of
    /// a steady stretch beside their sums by hand. While the gears change, torque and
    /// speed move within a step and the powers miss each other by up to 0.1 kW for a moment.
    fn account(&mut self, h: f64, soil: [(Vec3, Vec3); 3]) -> Result<()> {
        let at = self.tractor.pose(&self.world).position.x - spec().com_ahead;
        let [along, up] = frame(at);
        let readout = self.tractor.vehicle.readout().to_vec();
        let (mut loads, mut rolling, mut rear) = ([0.0; 4], 0.0, Vec3::ZERO);
        for (i, wheel) in self.tractor.vehicle.wheels.iter().enumerate() {
            let hub = self.world.scene.body_pose(wheel.body)?.position;
            let twist = self.world.scene.body_velocity(wheel.body)?;
            // Turning over the ground, unlike the turning in its bearing while the tractor pitches.
            let spin = -twist.angular.z;
            // Each force acted where the hub was then, not where it is after the step.
            let mut left = h;
            let given = h * readout[i].drive_torque * readout[i].spin;
            self.passed.wheels += given;
            self.gears.give(given);
            for s in self.world.wheels.samples(&self.world.scene) {
                if s.wheel != wheel.body {
                    continue;
                }
                let o = &s.output;
                let grip = o.force - o.normal * o.force.dot(o.normal);
                let whole = -o.torque_about(hub - twist.linear * left).dot(-Vec3::Z) * spin;
                let rolled = (o.rolling_moment * spin).abs();
                self.passed.rolling += s.dt * rolled;
                self.passed.slip += s.dt * (whole - rolled - grip.dot(twist.linear));
                left -= s.dt;
                self.passed.bounce += s.dt * (o.force - grip).dot(twist.linear);
                loads[i] += o.fz * s.dt / h;
                rolling += o.rolling_moment.abs() * s.dt / h;
            }
            if i == 2 {
                rear = hub - up * (hub - Vec3::new(hub.x, ground(hub.x), 0.0)).dot(up);
                rear.z = 0.0;
            }
        }
        // Work of the lift that guides the plough, by the moments about the hitch.
        let pose = self.world.scene.body_pose(self.plough)?;
        let hinge = pose.transform_point(HITCH - PLOUGH);
        let weight = (pose.position, -Vec3::Y * (PLOUGH_MASS * G));
        let moments = soil.into_iter().chain([weight]);
        let held: f64 = moments.map(|(p, f)| -(p - hinge).cross(f).z).sum();
        let turning = self.world.scene.body_velocity(self.plough)?.angular.z
            - self.tractor.velocity(&self.world).angular.z;
        self.passed.plough -= h * held * turning;
        let slip: f64 = readout.iter().map(|w| w.slip_ratio).sum::<f64>() / 4.0;
        self.slips = [self.slips[0].max(slip), slip];

        let inside = [START + 6.0, FOOT + BEND * SLOPE.sin() + 4.5]
            .iter()
            .zip([FOOT - 3.2, CLAY[0] + 1.4])
            .position(|(low, high)| (*low..high).contains(&at));
        let Some(k) = inside.filter(|_| self.time > 0.3) else {
            return Ok(());
        };
        let weights = self.weights()?;
        let mut moment = rolling;
        let mut normal = 0.0;
        let forces = weights.iter().map(|(m, p)| (*p, -Vec3::Y * (m * G)));
        for (p, f) in forces.chain(soil) {
            moment += (p - rear).cross(f).z;
            normal -= f.dot(up);
        }
        let draught = -soil.iter().map(|(_, f)| f.dot(along)).sum::<f64>();
        let reaction = self.world.joint_reaction(self.hitch);
        let pull = reaction.map_or(f64::NAN, |r| r.child.linear.dot(along));
        let s = &mut self.stretches[k];
        s.count += 1.0;
        let wheelbase = self.tractor.spec.wheelbase;
        for (sum, value) in s
            .front
            .iter_mut()
            .zip([loads[0] + loads[1], -moment / wheelbase])
        {
            *sum += value;
        }
        for (sum, value) in s.all.iter_mut().zip([loads.iter().sum(), normal]) {
            *sum += value;
        }
        let held = draught + PLOUGH_MASS * G * along.y;
        for (sum, value) in s.pull.iter_mut().zip([pull, held]) {
            *sum += value;
        }
        s.draught += draught;
        Ok(())
    }

    /// How far the camera is on its way from the engine to the whole machine.
    fn away(&self) -> f64 {
        smooth(self.pace.ramped())
    }

    /// The middle share cuts through the clay.
    fn in_clay(&self) -> bool {
        self.tips().is_ok_and(|t| soil(t[1].x) == FINE)
    }

    fn pitch(&self) -> f64 {
        PITCH[0] + self.away() * (PITCH[1] - PITCH[0])
    }

    /// From 9 to 14 s the camera stands back, so that the plough and its furrows are in view.
    fn back(&self) -> f64 {
        let film = self.pace.film();
        smooth((film - 9.0) / 1.5) * smooth((14.0 - film) / 1.5)
    }

    /// Moves everything on without a picture.
    fn advance(&mut self, dt: f64) -> Result<()> {
        let index = self.world.scene.body_index(self.plough);
        let plough = index.ok_or("the plough is missing")?.index();
        let before = self.stations()?;
        let steps = (dt / STEP).ceil().max(1.0);
        let h = dt / steps;
        for _ in 0..steps as usize {
            self.set_lift(h)?;
            let input = VehicleInput {
                throttle: 1.0,
                ..Default::default()
            };
            self.tractor.vehicle.apply(&mut self.world, input, h)?;
            let (vehicle, passed) = (&mut self.tractor.vehicle, &mut self.passed);
            let axle = 0.5 * (vehicle.readout()[2].spin + vehicle.readout()[3].spin);
            let mut soil = [(Vec3::ZERO, Vec3::ZERO); 3];
            self.world.step_with_forces(
                h,
                |_, _| false,
                |_, state, h, wrenches| {
                    let speed = |v: &molla_solvers::vehicle::Vehicle| {
                        v.powertrain.as_ref().map_or(0.0, |p| p.state.engine_speed)
                    };
                    let was = speed(vehicle);
                    vehicle.drive(state, h, wrenches)?;
                    let middle = 0.5 * (was + speed(vehicle));
                    if let Some(p) = &vehicle.powertrain {
                        passed.crank += h * p.state.engine_torque * middle;
                        self.gears.take(&p.state.geared, axle, h);
                    }
                    let (pose, twist) =
                        (state.body_q.host()?[plough], state.body_qd.host()?[plough]);
                    for (share, out) in SHARES.iter().zip(&mut soil) {
                        let arm = pose.rotation * *share;
                        let tip = pose.position + arm;
                        let moves = twist.linear + twist.angular.cross(arm);
                        let force = soil_force(tip, moves);
                        passed.plough -= h * force.dot(moves);
                        wrenches[plough].linear += force;
                        wrenches[plough].angular += arm.cross(force);
                        *out = (tip, force);
                    }
                    Ok(())
                },
            )?;
            self.account(h, soil)?;
            let gears = self.train()?.driveline.gearbox.final_drive;
            let spin = self.tractor.vehicle.readout()[2].spin;
            self.turned += h * spin * gears;
            self.time += h;
        }
        let now = self.stations()?;
        let blend = 1.0 - (-dt / 0.15).exp();
        for ((mean, now), before) in self.power.iter_mut().zip(now).zip(before) {
            *mean += blend * ((now - before) / dt - *mean);
        }
        let efficiency = self.train()?.driveline.gearbox.efficiency;
        self.gears.frame(dt, efficiency);
        let used: f64 = self.power[3..].iter().sum();
        if self.pace.film() > 0.0 {
            self.gap = self.gap.max((used - self.power[2]).abs());
        }
        let lugged = self.engine_speed() < LUGGED;
        let speed = self.speed();
        if let Some(p) = &mut self.tractor.vehicle.powertrain
            && lugged
            && p.state.gear == Gear::Forward(2)
        {
            p.state.gear = Gear::Forward(1);
            self.shift = Some([speed; 2]);
        }
        if let Some([_, low]) = &mut self.shift {
            *low = low.min(speed);
        }
        self.lowest = self.lowest.min(self.engine_speed());
        Ok(())
    }

    /// Energy at the bars since the start.
    fn stations(&self) -> Result<[f64; 8]> {
        let p = self.passed;
        let fuel = self.gas()?.tally.fuel - self.begun.fuel;
        let [height, motion] = self.energies()?;
        Ok([
            fuel,
            p.crank,
            p.wheels,
            p.plough,
            height - self.energy[0],
            p.rolling,
            p.slip,
            motion - self.energy[1] - p.bounce,
        ])
    }

    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        let area = Area(250, 50, 632, 380);
        let axes = Axes {
            x: (-20.0, 220.0),
            y: (0.0, 1.0),
            x_ticks: &[0.0, 50.0, 100.0, 150.0, 200.0],
            y_ticks: &[],
        };
        sheet.text(24, 16, "power now, kW", tone::INK);
        let map = sheet.axes(area, &axes);
        for (i, ((name, colour), power)) in BARS.into_iter().zip(self.power).enumerate() {
            let y = area.1 + 8 + 44 * i + if i > 2 { 12 } else { 0 };
            let to = |power: f64| map((1e-3 * power).clamp(-20.0, 220.0), 0.0).0 as usize;
            let (start, end) = (to(power.min(0.0)), to(power.max(0.0)));
            sheet.fill(Area(start, y, end - start, 32), colour);
            sheet.text(24, y + 6, name, tone::INK);
            let at = (end + 12).min(area.0 + area.2 - 80);
            sheet.text(
                at,
                y + 6,
                format!("{:.0} kW", (1e-3 * power).round() + 0.0),
                tone::INK,
            );
        }
        let curves = [
            (
                "engine speed, rpm",
                1,
                2600.0,
                [0.0, 1000.0, 2000.0],
                palette::LIME,
            ),
            (
                "fuel of each injection, mg",
                2,
                75.0,
                [0.0, 30.0, 60.0],
                palette::CORAL,
            ),
        ];
        for (k, (name, column, top, ticks, colour)) in curves.into_iter().enumerate() {
            let area = Area(92, 520 + 214 * k, 790, 130);
            let axes = Axes {
                x: (0.0, SPEC.seconds),
                y: (0.0, top),
                x_ticks: &[0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
                y_ticks: &ticks,
            };
            let map = sheet.axes(area, &axes);
            let line = self.log.iter().map(|p| (p[0], p[column]));
            sheet.curve(area, &map, line, 3.0, colour);
            if let Some(p) = self.log.last() {
                let at = map(p[0], p[column]);
                sheet.line(area, at, at, 12.0, tone::INK);
            }
            sheet.text(area.0, area.1 - 30, name, tone::INK);
        }
        sheet.text(700, 908, "seconds of film", tone::INK);
        sheet.into_panel("Where the power goes")
    }

    /// The field with its strip of clay, the side of the hill, and the soil turned so far.
    fn draw_field(&self, canvas: &mut Canvas, x: f64) {
        let earth = |x: f64| {
            if soil(x) == FINE {
                CLAY_COLOUR
            } else {
                palette::SAND
            }
        };
        let point = |x: f64, y: f64, z: f64| Vec3::new(x, ground(x) + y, z);
        let first = ((x - 22.0 - FIELD[0]) / CELL).floor().max(0.0) as usize;
        let last = ((FIELD[1] - FIELD[0]) / CELL) as usize;
        let (near, far) = (3.0, -9.0);
        for i in first..(first + 200).min(last) {
            let (a, b) = (FIELD[0] + CELL * i as f64, FIELD[0] + CELL * (i + 1) as f64);
            let lift = car::PAINT;
            let [p, q, r, s] =
                [(a, far), (b, far), (b, near), (a, near)].map(|(x, z)| point(x, lift, z));
            outdoor::slab(canvas, [p, q, r], earth(0.5 * (a + b)));
            outdoor::slab(canvas, [p, r, s], earth(0.5 * (a + b)));
            // A thin edge of soil on a pale base.
            let down = [s, r].map(|top| top.with_y((top.y - 0.3).max(0.0)));
            let edges = [
                ([s, r, down[1], down[0]], earth(0.5 * (a + b))),
                (
                    [down[0], down[1], r.with_y(0.0), s.with_y(0.0)],
                    palette::IVORY,
                ),
            ];
            for (quad, colour) in edges {
                if quad[1].y > quad[2].y {
                    canvas.quad(quad, Vec3::new(a, 0.0, 0.0), colour);
                }
            }
        }
        self.draw_wall(canvas, x);
        let Ok(tips) = self.tips() else { return };
        const PIECE: f64 = 0.4;
        for tip in tips {
            let from = (self.first / PIECE).ceil() as i64;
            let to = ((tip.x - 0.3) / PIECE).floor() as i64;
            for i in from.max(((x - 20.0) / PIECE) as i64)..to {
                let (a, b) = (PIECE * i as f64, PIECE * (i + 1) as f64);
                let shade = 0.45 + 0.20 * (i.rem_euclid(2)) as f64;
                let base = if soil(a) == FINE {
                    CLAY_COLOUR
                } else {
                    palette::SAND
                };
                let colour = palette::mix(base, palette::GRAPHITE, shade);
                let z = tip.z - 0.20;
                canvas.rod(point(a, 0.0, z), point(b, 0.0, z), 0.15, 14, colour);
                let strip = [(a, 0.16), (b, 0.16), (b, -0.16), (a, -0.16)]
                    .map(|(x, d)| point(x, 0.012, tip.z + d));
                let inside = strip[0] - Vec3::Y;
                canvas.quad(strip, inside, palette::GRAPHITE);
            }
        }
    }

    /// Level courses of blocks behind the field: the ground rises against them.
    fn draw_wall(&self, canvas: &mut Canvas, x: f64) {
        const LONG: f64 = 1.6;
        const TALL: f64 = 0.5;
        let near = (x / LONG).round() as i64;
        for course in 0..9 {
            let shift = 0.5 * (course % 2) as f64;
            let colour = [palette::IVORY, palette::SKY][(course % 2) as usize];
            let colour = palette::mix(colour, palette::STEEL, 0.35);
            for i in near - 11..near + 12 {
                let middle = Vec3::new(
                    LONG * (i as f64 + shift),
                    TALL * (course as f64 + 0.5),
                    -9.25,
                );
                if ground(middle.x) > middle.y + 0.5 * TALL {
                    continue;
                }
                let half = Vec3::new(0.49 * LONG, 0.48 * TALL, 0.2);
                canvas.cuboid(Transform::from_translation(middle), half, colour);
            }
        }
    }

    fn draw_plough(&self, canvas: &mut Canvas) -> Result<()> {
        let pose = self.world.scene.body_pose(self.plough)?;
        let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y, z));
        let bar = |canvas: &mut Canvas, a: Vec3, b: Vec3, r: f64, colour| {
            canvas.cylinder(a, b, r, colour);
            canvas.ball(a, r, colour);
            canvas.ball(b, r, colour);
        };
        let hitch = HITCH - PLOUGH;
        let head = at(hitch.x - 0.15, 0.18, 0.0);
        bar(canvas, head, at(-1.0, 0.18, -0.45), 0.07, palette::AMBER);
        for z in [-0.35, 0.35] {
            bar(
                canvas,
                at(hitch.x, hitch.y, z),
                at(hitch.x - 0.15, 0.18, z),
                0.04,
                palette::AMBER,
            );
        }
        bar(
            canvas,
            at(hitch.x - 0.15, 0.18, -0.35),
            at(hitch.x - 0.15, 0.18, 0.35),
            0.05,
            palette::AMBER,
        );
        bar(
            canvas,
            head,
            at(hitch.x - 0.05, 0.62, 0.0),
            0.04,
            palette::AMBER,
        );
        for share in SHARES {
            let s = |x: f64, y: f64, z: f64| at(share.x + x, share.y + y, share.z + z);
            bar(
                canvas,
                s(-0.20, 0.42, 0.10),
                at(share.x - 0.20, 0.18, share.z - 0.02),
                0.045,
                palette::AMBER,
            );
            // The blade cuts at the tip, its board rises backwards and turns the slice over.
            let board = [
                [s(0.0, 0.0, 0.17), s(-0.25, 0.02, -0.17)],
                [s(-0.12, 0.22, 0.17), s(-0.45, 0.24, -0.14)],
                [s(-0.22, 0.46, 0.15), s(-0.68, 0.50, -0.26)],
            ];
            for w in board.windows(2) {
                canvas.sheet([w[0][0], w[0][1], w[1][1]], palette::CORAL);
                canvas.sheet([w[0][0], w[1][1], w[1][0]], palette::CORAL);
            }
        }
        Ok(())
    }
}

/// The tractor as it is drawn.
pub(super) struct Look<'a> {
    pub world: &'a RigidWorld,
    pub tractor: &'a Machine,
    /// Angle of the shafts to the axles.
    pub turned: f64,
    /// Direction from the engine to the camera.
    pub eye: Vec3,
    /// Angle of the first lug of each wheel.
    pub phases: [f64; 4],
    /// Engine that is drawn in place of the tractor's own, when that has no cylinders.
    pub engine: Option<(&'a CombustionEngine, &'a EngineState)>,
}

impl Look<'_> {
    /// Tyres with slanting lugs and a rim whose spokes show how fast they turn.
    fn wheels(&self, canvas: &mut Canvas) {
        let spec = &self.tractor.spec;
        for (wheel, phase) in self.tractor.vehicle.wheels.iter().zip(self.phases) {
            let Ok(w) = self.world.scene.body_pose(wheel.body) else {
                continue;
            };
            let r = spec.wheel_radius(wheel.steer.is_some());
            let half = 0.5 * spec.width * (r / spec.radius).sqrt();
            let across = w.rotation * Vec3::Z;
            let disc = |canvas: &mut Canvas, out: f64, radius: f64, colour| {
                let end = across * (half * out);
                canvas.rod(w.position - end, w.position + end, radius, 48, colour);
            };
            disc(canvas, 0.94, 0.94 * r, palette::GRAPHITE);
            disc(canvas, 0.98, 0.60 * r, palette::IVORY);
            disc(canvas, 1.06, 0.14 * r, palette::TEAL);
            let lugs = 18;
            for i in 0..2 * lugs {
                let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                let turn = Quat::from_rotation_z(phase + 0.5 * TAU * i as f64 / lugs as f64);
                let slant = turn * Quat::from_rotation_x(0.6 * side);
                let at = turn * Vec3::X * (0.955 * r) + Vec3::Z * (0.48 * half * side);
                let bar = Transform::new(w.position + w.rotation * at, w.rotation * slant);
                let size = Vec3::new(0.045 * r, 0.032 * r, 0.52 * half);
                canvas.cuboid(bar, size, palette::GRAPHITE);
            }
            for side in [-1.0, 1.0] {
                for i in 0..6 {
                    let a = TAU * i as f64 / 6.0;
                    let at = |d: f64| {
                        let out = Vec3::new(d * a.cos(), d * a.sin(), 0.99 * half * side);
                        w.position + w.rotation * out
                    };
                    canvas.cylinder(at(0.1 * r), at(0.56 * r), 0.04 * r, palette::TEAL);
                }
            }
        }
    }

    /// Open frame, engine, gears and axles, each part in the colour of its bar in the panel.
    pub fn draw(&self, canvas: &mut Canvas) -> Result<()> {
        const HIGH: f64 = 1.02;
        let pose = self.tractor.pose(self.world);
        let machine = &self.tractor.spec;
        let base = Vec3::new(machine.com_ahead, machine.com_height, 0.0);
        let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y, z) - base);
        let bar = |canvas: &mut Canvas, a: [f64; 3], b: [f64; 3], r: f64| {
            let [a, b] = [a, b].map(|[x, y, z]| at(x, y, z));
            canvas.cylinder(a, b, r, palette::SKY);
            canvas.ball(a, r, palette::SKY);
            canvas.ball(b, r, palette::SKY);
        };
        for side in [-1.0, 1.0] {
            let z = 0.34 * side;
            bar(canvas, [-0.6, 0.72, z], [3.45, 0.72, z], 0.05);
            bar(canvas, [3.45, 0.72, z], [3.45, 1.55, z], 0.035);
            bar(canvas, [3.45, 1.55, z], [1.45, 1.70, z], 0.035);
            bar(canvas, [1.45, 1.70, z], [1.45, 0.72, z], 0.035);
            let z = 0.62 * side;
            for (x, foot) in [(-0.45, 1.05), (1.0, 0.95)] {
                bar(canvas, [x, foot, z], [x, 2.55, 0.92 * z], 0.035);
            }
            bar(
                canvas,
                [-0.45, 2.55, 0.92 * z],
                [1.0, 2.55, 0.92 * z],
                0.035,
            );
            bar(canvas, [-0.45, 1.05, z], [1.0, 0.95, z], 0.035);
        }
        for [x, y, z] in [
            [3.45, 0.72, 0.34],
            [3.45, 1.55, 0.34],
            [1.45, 1.70, 0.34],
            [-0.6, 0.72, 0.34],
            [-0.45, 2.55, 0.57],
            [1.0, 2.55, 0.57],
            [1.0, 0.95, 0.62],
            [-0.45, 1.05, 0.62],
        ] {
            bar(canvas, [x, y, -z], [x, y, z], 0.035);
        }
        let block = |canvas: &mut Canvas, middle: [f64; 3], half: [f64; 3], colour| {
            let [x, y, z] = middle;
            let half = Vec3::new(half[0], half[1], half[2]);
            canvas.cuboid(Transform::new(at(x, y, z), pose.rotation), half, colour);
        };
        block(
            canvas,
            [0.15, 1.28, 0.0],
            [0.24, 0.05, 0.24],
            palette::VIOLET,
        );
        block(
            canvas,
            [-0.08, 1.55, 0.0],
            [0.04, 0.26, 0.24],
            palette::VIOLET,
        );
        let own = || match &train(self.tractor).ok()?.driveline.engine {
            EngineModel::Cylinders(engine) => Some((&**engine, gas(self.tractor).ok()?)),
            _ => None,
        };
        let (engine, state) = self
            .engine
            .or_else(own)
            .ok_or("the tractor has no cylinders to draw")?;
        {
            let stand = Stand {
                at: at(2.55, HIGH, 0.0),
                turn: pose.rotation * Quat::from_rotation_y(FRAC_PI_2),
                legs: 0.0,
                scale: 1.6,
                eye: self.eye,
                colour: palette::STEEL,
                pistons: palette::AMBER,
                shaft: palette::LIME,
                wheel: 0.19,
            };
            cutaway::whole(canvas, engine, state, &stand);
        }
        let shaft = |canvas: &mut Canvas, a: [f64; 2], b: [f64; 2], r: f64, turn: f64, colour| {
            let [a, b] = [a, b].map(|[x, y]| at(x, y, 0.0));
            canvas.rod(a, b, r, 24, colour);
            let along = (b - a).normalize();
            for share in [0.12, 0.88] {
                for k in 0..2 {
                    let turn =
                        Quat::from_axis_angle(along, turn + 0.5 * TAU * k as f64) * pose.rotation;
                    let mark = a.lerp(b, share) + turn * Vec3::Y * (1.3 * r);
                    canvas.cuboid(
                        Transform::new(mark, turn),
                        Vec3::new(0.05, 0.5 * r, 0.8 * r),
                        palette::GRAPHITE,
                    );
                }
            }
        };
        let crank = state.angle;
        shaft(
            canvas,
            [2.02, HIGH],
            [1.25, HIGH],
            0.05,
            crank,
            palette::LIME,
        );
        block(
            canvas,
            [0.92, 0.95, 0.0],
            [0.34, 0.20, 0.20],
            palette::VIOLET,
        );
        shaft(
            canvas,
            [0.58, 0.80],
            [0.15, 0.76],
            0.05,
            self.turned,
            palette::TEAL,
        );
        shaft(
            canvas,
            [1.26, 0.80],
            [2.68, 0.68],
            0.04,
            self.turned,
            palette::TEAL,
        );
        for (x, r, high) in [
            (0.0, 0.19, machine.radius),
            (machine.wheelbase, 0.15, machine.wheel_radius(true)),
        ] {
            canvas.ball(at(x, high, 0.0), r, palette::TEAL);
            let end = 0.5 * machine.track - 0.2;
            canvas.rod(at(x, high, -end), at(x, high, end), 0.06, 24, palette::TEAL);
        }
        self.wheels(canvas);
        Ok(())
    }
}

impl Scene for TractorPlough {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.advance(dt)?;
        self.pace.advance(dt);
        let rate = self.engine_speed() / (2.0 * TAU);
        if let Some(p) = &mut self.tractor.vehicle.powertrain
            && let EngineRun::Cylinders(gas) = &mut p.state.engine
        {
            self.sound.take(gas, rate * gas.chambers.len() as f64);
        }
        let film = self.pace.film();
        if self.log.last().is_none_or(|p| film > p[0] + 0.03) {
            let rpm = self.engine_speed() * 60.0 / TAU;
            self.log.push([film, rpm, self.fuel()]);
        }
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        self.pace.factor()
    }

    fn moments(&self) -> usize {
        self.pace.moments(0.4 * self.engine_speed()).min(48)
    }

    fn afterglow(&self) -> f64 {
        self.pace.afterglow()
    }

    fn sound(&self, frames: &[f64]) -> Vec<[f32; 2]> {
        sound::loud(self.sound.film(frames))
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let (u, away, back) = (self.pace.ramped(), self.away(), self.back());
        let mix = |i: usize| CLOSE[i] + away * (WIDE[i] - CLOSE[i]);
        let pose = self.tractor.pose(&self.world);
        let axle = pose.position.x - self.tractor.spec.com_ahead;
        let aim = Vec3::new(axle + mix(0) - 1.5 * back, ground(axle) + mix(1), 0.0);
        canvas.focus = Some(aim);
        canvas.locked = true;
        let distance = CLOSE[2] * (WIDE[2] / CLOSE[2]).powf(away) * (1.0 + 0.35 * back);
        canvas.camera = Some(camera([0.0; 3], distance, YAW, self.pitch()));
        canvas.ground(|canvas| self.draw_field(canvas, axle));
        canvas.hero(|canvas| {
            let pitch = self.pitch();
            let look = Look {
                world: &self.world,
                tractor: &self.tractor,
                turned: self.turned,
                eye: Vec3::new(
                    YAW.sin() * pitch.cos(),
                    pitch.sin(),
                    YAW.cos() * pitch.cos(),
                ),
                phases: [0.0; 4],
                engine: None,
            };
            let drawn = look.draw(canvas);
            drawn.and(self.draw_plough(canvas)).ok();
        });
        canvas.panel_with(|| self.plots());
        let place = if self.in_clay() {
            "heavy clay"
        } else {
            "light soil"
        };
        canvas.reserve(["real speed, heavy clay"]);
        canvas.text(if u < 1.0 {
            self.pace.words()
        } else {
            format!("real speed, {place}")
        });
        let gear = self.train().map(|p| gear_name(p.state.gear));
        canvas.text(format!(
            "{:4.1} km/h, gear {}",
            3.6 * self.speed(),
            gear.unwrap_or_default()
        ));
        canvas.text(format!(
            "engine {:4.0} rpm",
            self.engine_speed() * 60.0 / TAU
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.gas()?.stored().is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let percent = |a: f64, b: f64| 100.0 * (a / b - 1.0).abs();
        let bars = self.stations().unwrap_or([f64::NAN; 8]);
        let (gas, kept) = self.gas().map_or((Tally::default(), f64::NAN), |g| {
            (g.tally - self.begun, g.stored() - self.stored)
        });
        let burnt = gas.work + gas.exhaust - gas.intake + gas.leak + gas.pipe_wall + gas.wall;
        let [_, crank, wheels, plough, climbed, rolling, slip, moved] = bars;
        let [before, low] = self.shift.unwrap_or([f64::NAN; 2]);
        let mut checks = vec![
            Check::at_most(
                "firing in the sound / turns of the shaft",
                self.sound.off_beat(self.sound.time(), 0.5, 1.0),
                1.0,
                "%",
            ),
            Check::at_most(
                "gas: work + exhaust + walls + kept / fuel",
                percent(burnt + kept, gas.fuel),
                0.1,
                "%",
            ),
            Check::at_most(
                "crankshaft energy / work - friction",
                percent(crank, gas.work - gas.friction),
                1.0,
                "%",
            ),
            Check::at_most(
                "plough + climb + rolling + slip + motion / wheels (guard)",
                percent(plough + climbed + rolling + slip + moved, wheels),
                0.1,
                "%",
            ),
            Check::at_most(
                "largest gap between the bars and the wheels, any frame",
                1e-3 * self.gap,
                0.5,
                "kW",
            ),
        ];
        for (s, place) in self.stretches.iter().zip(["flat", "slope"]) {
            if s.count == 0.0 {
                continue;
            }
            for (name, pair) in [
                ("load of the front axle / sum of moments", s.front),
                ("load of all wheels / sum of forces", s.all),
                ("pull at the hitch / soil and weight", s.pull),
            ] {
                let off = percent(pair[0], pair[1]);
                checks.push(Check::at_most(format!("{name}, {place}"), off, 2.0, "%"));
            }
        }
        let rpm = 60.0 / TAU;
        checks.extend([
            Check::at_most("lowest engine speed", self.lowest * rpm, 1700.0, "rpm"),
            Check::at_least("lowest engine speed", self.lowest * rpm, 1000.0, "rpm"),
            Check::at_least(
                "engine speed at the end",
                self.engine_speed() * rpm,
                2000.0,
                "rpm",
            ),
            Check::at_least(
                "lowest road speed / speed at the change",
                low / before,
                0.3,
                "",
            ),
            Check::at_most("largest tyre slip", self.slips[0], 0.2, ""),
        ]);
        if let Ok(train) = self.train() {
            checks.extend(self.gears.checks(train.driveline.gearbox.efficiency));
        }
        checks
    }
}
