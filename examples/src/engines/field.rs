//! The diesel tractor on a bed of soil with a tool behind it: wheels and tool are pushed only by
//! what the grains give back to them.

use super::strip::{Strip, TILE, spacing};
use super::tractor_plough::{Look, gas, spec, train};
use crate::harness::car::{self, G, Machine};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_combustion::{CombustionEngine, Tally};
use molla_granular::ground::Grain;
use molla_granular::{ColliderShape, GranularMaterial, SdfGrid, YieldSurface};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_solvers::granular_coupling::{GranularCoupling, GranularLink};
use molla_solvers::vehicle::{Vehicle, VehicleInput};
use molla_vehicle::{Driveline, EngineRun, Gear};
use std::f64::consts::TAU;

/// What a scene asks of the tractor and its bed.
pub struct Setup {
    pub driveline: Driveline,
    /// Extra weights, half of it hung in front of the engine and half in the rear wheels, kg.
    pub ballast: f64,
    /// Speed at the start, m/s.
    pub speed: f64,
    /// Thickness of the pale layer on top, m.
    pub topsoil: f64,
    /// Engagement of the power take-off, from 0 to 1.
    pub pto: f64,
    /// Slip after which torn soil has lost its cohesion, m.
    pub slip: f64,
    /// Stretch of the strip in which the grains are followed, m.
    pub watched: std::ops::Range<f64>,
}

/// Height of the undisturbed soil, and length and half width of the bed when no other length is set, m.
pub const SURFACE: f64 = 0.5;
const LENGTH: f64 = 30.0;
pub const HALF: f64 = 1.92;
/// Side of a grid cell of the soil, m; `CELL` sets another one.
fn cell() -> f64 {
    let set = std::env::var("CELL").ok();
    set.and_then(|v| v.parse().ok()).unwrap_or(0.015)
}
/// Slip at which a drive is given up.
const SLIPPING: f64 = 0.30;
/// Longest time between two exchanges of load and motion with the grains, s.
fn exchange() -> f64 {
    let rate = std::env::var("EXCHANGE").ok();
    1.0 / rate.and_then(|v| v.parse().ok()).unwrap_or(480.0)
}
/// Exchanges between two looks at what wakes and rests: no grain may fly over a whole tile within them.
fn look() -> usize {
    (1.0 / 60.0 / exchange()).round() as usize
}
/// Where the rear axle starts, m.
const START: f64 = 1.2;
pub const LUGS: usize = 18;
/// Angle of the first lug of each wheel.
const PHASES: [f64; 4] = [0.05, 0.21, 0.13, 0.29];
/// Speed of the engine at which the driver changes down, rad/s.
const LUGGED: f64 = 1700.0 * TAU / 60.0;
/// Width of a strip in which the height of the soil is measured, m.
/// Heights and cross-sections are taken this far to each side of the middle, m.
const MEASURED: f64 = 1.8;
const STRIP: f64 = 0.05;
const STRIPS: usize = (2.0 * MEASURED / STRIP) as usize;

/// Length of the strip in whole tiles, m; `FIELD_LENGTH` sets another one.
pub fn length() -> f64 {
    let set = std::env::var("FIELD_LENGTH").ok();
    let asked = set.and_then(|v| v.parse().ok()).unwrap_or(LENGTH);
    (asked / TILE).round() * TILE
}

pub fn soil(slip: f64) -> GranularMaterial {
    let cohesion = 12e3;
    GranularMaterial {
        density: 1700.0,
        youngs: 15e6,
        cohesion,
        tensile_strength: 0.3 * cohesion,
        tear_strain: Some((slip / cell()) as f32),
        tear_pressure: Some(0.5 * 96.8e3),
        yield_surface: YieldSurface::MohrCoulomb,
        ..GranularMaterial::dry_sand()
    }
}

/// A tool that a lift carries straight up and down behind the tractor.
pub struct Implement {
    pub body: BodyHandle,
    pub lift: JointHandle,
    /// Its parts that touch the soil.
    pub links: Vec<GranularLink>,
    /// Other bodies that belong to it.
    pub parts: Vec<BodyHandle>,
    /// Point whose height above the soil the lift holds, in the frame of `body`.
    pub foot: Vec3,
    /// Last cutting edge from the foot, along the way, m.
    pub last: f64,
    /// Distance of a point in the frame of `body` ahead of the faces that press on firm soil;
    /// beside and behind them there is none.
    pub ahead: fn(Vec3) -> f64,
    /// Height of the foot above the soil when the tool was put in, m.
    pub raised: f64,
}

/// Energy since the start, J.
#[derive(Clone, Copy, Default)]
pub struct Passed {
    pub crank: f64,
    pub wheels: f64,
    /// Left in the soil by the wheels and by the tool.
    pub tread: f64,
    pub tool: f64,
    /// Put into the tool by the power take-off.
    pub shaft: f64,
    /// Put into the machine by the lift.
    pub lift: f64,
}

/// What the tool did to a stretch of soil.
pub struct Worked {
    /// Open depth and width of the furrow, m.
    pub open: f64,
    pub wide: f64,
    /// Depth and width of the soil that moved by more than 5 cm, m.
    pub deep: f64,
    pub cut: f64,
    /// Share of that soil from 12 to 19 cm deep that lies higher now.
    pub raised: f64,
    /// Share of the lower layer in the top 3 cm beside the furrow.
    pub brown: f64,
    /// Cohesion left every 20 cm across, from 3 to 12 cm and from 12 to 30 cm deep.
    pub firm: [[f64; 18]; 2],
}

/// What is measured while the tool works at depth.
#[derive(Clone, Copy, Default)]
pub struct Steady {
    pub time: f64,
    pub slip: f64,
    /// Pull at the hitch, and the soil on the tool with what its mass needs, N s.
    pub hitch: [f64; 2],
    pub grip: f64,
    pub load: f64,
    pub depth: f64,
    /// Way driven, m, and work of the tool on the soil, J.
    pub way: f64,
    pub work: f64,
}

pub struct Field {
    pub world: RigidWorld,
    pub soil: Strip,
    pub tractor: Machine,
    pub tool: Implement,
    coupling: GranularCoupling,
    drive: f64,
    /// Height of the tool in the frame of the tractor with the lift at zero, m.
    rest: f64,
    /// How deep the treads of the rear wheels ran: sum of both sides and number of readings.
    pub rut: [f64; 3],
    pub time: f64,
    pub turned: f64,
    pub begun: Tally,
    pub passed: Passed,
    pub steady: Steady,
    /// Momentum along the field at the start and what the soil added, N s.
    push: [f64; 3],
    motion: f64,
    /// Mean force of the soil on the four wheels and the tool in the last frame, N.
    pub loads: [Vec3; 5],
    pub level: f64,
    watched: std::ops::Range<f64>,
    /// Engagement of the power take-off, from 0 to 1.
    pub pto: f64,
    ballast: f64,
    /// Way at which the state of the ground is printed next, m.
    told: f64,
    /// Pictures in a row with too much slip, and tiles awake once the tool has worked for a while.
    slipping: usize,
    usual: usize,
    idle: std::time::Instant,
    settle: super::settle::Settle,
    pub looks: usize,
}

/// Distance to a tyre with slanting lugs, the axle along Z.
fn tyre(radius: f64, half: f64) -> SdfGrid {
    let bars: Vec<_> = (0..2 * LUGS)
        .map(|i| {
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            let turn = Quat::from_rotation_z(0.5 * TAU * i as f64 / LUGS as f64);
            let at = turn * Vec3::X * (0.955 * radius) + Vec3::Z * (0.48 * half * side);
            let pose = Transform::new(at, turn * Quat::from_rotation_x(0.6 * side));
            (pose, Vec3::new(0.045 * radius, 0.032 * radius, 0.52 * half))
        })
        .collect();
    let reach = [radius + 0.08, radius + 0.08, half + 0.08].map(|x| x as f32);
    SdfGrid::from_fn(reach.map(|x| -x), reach, 0.5 * cell() as f32, |p| {
        let p = Vec3::from_array(p.to_array().map(f64::from));
        let (out, side) = (p.x.hypot(p.y) - 0.94 * radius, p.z.abs() - 0.94 * half);
        let core = out.max(0.0).hypot(side.max(0.0)) + out.max(side).min(0.0);
        let bars = bars.iter().map(|(pose, size)| {
            let q = pose.inverse_transform_point(p).abs() - *size;
            q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
        });
        bars.fold(core, f64::min) as f32
    })
}

impl Field {
    /// Bed, tractor and the tool that `attach` puts in for a rear axle above the given point.
    pub fn new(
        mut setup: Setup,
        attach: impl FnOnce(&mut RigidWorld, &mut Strip, &Machine, Vec3) -> Result<Implement>,
    ) -> Result<Self> {
        let size = [length(), SURFACE, HALF];
        if let Some(x) = std::env::var("WATCHED")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
        {
            setup.watched = x..x + 1.0;
        }
        if let Some(slip) = std::env::var("SLIP").ok().and_then(|v| v.parse().ok()) {
            setup.slip = slip;
        }
        let mut soil = Strip::new(
            soil(setup.slip),
            cell(),
            size,
            setup.topsoil,
            setup.watched.clone(),
        )?;
        let level = SURFACE;

        let mut world = RigidWorld::new()?;
        let axle = Vec3::new(START, level + 0.001, 0.0);
        let mut spec = spec();
        spec.chassis_mass += setup.ballast;
        let mut tractor = car::build(&mut world, spec, axle)?;
        tractor.vehicle =
            tractor
                .vehicle
                .clone()
                .with_driveline(setup.driveline, Gear::Forward(2), false)?;
        let tool = attach(&mut world, &mut soil, &tractor, axle)?;
        world.set_reaction_readout(true)?;
        tractor.launch(&mut world, setup.speed)?;
        for body in std::iter::once(&tool.body).chain(&tool.parts) {
            let along = SpatialVector::new(Vec3::X * setup.speed, Vec3::ZERO);
            world.scene.set_body_velocity(*body, along)?;
        }
        let mut links = Vec::new();
        for (wheel, phase) in tractor.vehicle.wheels.iter().zip(PHASES) {
            let radius = tractor.spec.wheel_radius(wheel.steer.is_some());
            let half = 0.5 * tractor.spec.width * (radius / tractor.spec.radius).sqrt();
            let sdf = soil.world_mut().add_sdf(tyre(radius, half))?;
            let link = GranularLink::new(wheel.body, ColliderShape::Grid { sdf })
                .with_local(Transform::from_rotation(Quat::from_rotation_z(phase)))
                .with_friction(0.6);
            links.push(link);
        }
        links.extend(tool.links.iter().copied());
        let coupling = GranularCoupling::new(&world, soil.world_mut(), links, 1)?;
        let mut field = Self {
            world,
            soil,
            tractor,
            tool,
            coupling,
            drive: 0.0,
            rest: 0.0,
            rut: [0.0; 3],
            time: 0.0,
            turned: 0.0,
            begun: Tally::default(),
            passed: Passed::default(),
            steady: Steady::default(),
            push: [0.0; 3],
            motion: 0.0,
            loads: [Vec3::ZERO; 5],
            level,
            watched: setup.watched,
            pto: setup.pto,
            ballast: setup.ballast,
            told: 0.0,
            slipping: 0,
            usual: 0,
            idle: std::time::Instant::now(),
            settle: Default::default(),
            looks: 0,
        };
        if let Some(p) = &mut field.tractor.vehicle.powertrain {
            p.state.engine_speed = CombustionEngine::from_rpm(2200.0);
            if let EngineRun::Cylinders(gas) = &mut p.state.engine {
                gas.record = Some(Vec::new());
            }
        }
        field.rest = field.hung()?;
        field.begun = gas(&field.tractor)?.tally;
        field.motion = field.energy()?;
        field.push[0] = field.momentum()?;
        Ok(field)
    }

    fn bodies(&self) -> Vec<BodyHandle> {
        let wheels = self.tractor.vehicle.wheels.iter().map(|w| w.body);
        let knuckles = self.tractor.knuckles.iter().copied();
        let tool = std::iter::once(self.tool.body).chain(self.tool.parts.iter().copied());
        std::iter::once(self.tractor.chassis)
            .chain(knuckles)
            .chain(wheels)
            .chain(tool)
            .collect()
    }

    fn momentum(&self) -> Result<f64> {
        let mut sum = 0.0;
        for b in self.bodies() {
            let mass = self.world.scene.body_mass_properties(b)?.mass;
            sum += mass * self.world.scene.body_velocity(b)?.linear.x;
        }
        Ok(sum)
    }

    /// Energy of height and motion of the whole machine.
    pub fn energy(&self) -> Result<f64> {
        rigid::energy(&self.world, &self.bodies())
    }

    pub fn engine_speed(&self) -> f64 {
        train(&self.tractor).map_or(0.0, |p| p.state.engine_speed)
    }

    pub fn speed(&self) -> f64 {
        self.tractor.velocity(&self.world).linear.x
    }

    pub fn axle(&self) -> f64 {
        self.tractor.pose(&self.world).position.x - self.tractor.spec.com_ahead
    }

    /// How deep the foot of the tool runs below the undisturbed soil, m.
    pub fn depth(&self) -> f64 {
        let pose = self.world.scene.body_pose(self.tool.body);
        pose.map_or(f64::NAN, |p| {
            self.level - p.transform_point(self.tool.foot).y
        })
    }

    /// Mean slip of the rear wheels: the share of the way of the rim that is lost.
    pub fn slip(&self) -> f64 {
        let wheels = self.tractor.vehicle.readout();
        let rim = 0.5 * (wheels[2].spin + wheels[3].spin) * self.tractor.spec.radius;
        1.0 - self.speed() / rim.max(1e-3)
    }

    /// Height of the tool in the frame of the tractor, m.
    fn hung(&self) -> Result<f64> {
        let tool = self.world.scene.body_pose(self.tool.body)?.position;
        let tractor = self.tractor.pose(&self.world);
        Ok(tractor.inverse_transform_point(tool).y)
    }

    /// The lift only holds the tool up: it lets go where it would have to push it down.
    fn set_lift(&mut self, h: f64, depth: f64) -> Result<()> {
        let more = -h * 4.0 * (depth - self.depth());
        let wanted = self.drive - depth - self.tool.raised;
        let holds = wanted > self.hung()? - self.rest;
        if holds || more > 0.0 {
            self.drive = (self.drive + more).clamp(-0.4, 0.4);
        }
        let motor = if holds {
            JointMotor {
                mode: JointTargetMode::Position,
                target_position: wanted,
                stiffness: 3.0e6,
                damping: 1.0e5,
                max_force: 1.0e5,
                ..Default::default()
            }
        } else {
            JointMotor::default()
        };
        let scene = &mut self.world.scene;
        scene.set_joint_motor(self.tool.lift, JointAxis::LinX, motor)?;
        Ok(())
    }

    /// Moves everything on by `dt` with the tool held at the depth that `wanted` gives for the way
    /// driven so far. `power` drives the tool from the engine within each step.
    pub fn advance(
        &mut self,
        dt: f64,
        wanted: impl Fn(f64) -> f64,
        mut power: impl FnMut(&mut Vehicle, &molla_sim::State, f64, &mut [SpatialVector]),
    ) -> Result<()> {
        let steps = (dt / exchange()).ceil().max(1.0);
        let h = dt / steps;
        self.loads = [Vec3::ZERO; 5];
        let full = -wanted(f64::MAX);
        let bodies: Vec<BodyHandle> = self.coupling.links().iter().map(|l| l.body).collect();
        let clock = std::time::Instant::now();
        let before_it = self.idle.elapsed();
        let mut woke = std::time::Duration::ZERO;
        for i in 0..steps as usize {
            if i.is_multiple_of(look()) {
                let from = clock.elapsed();
                self.soil.ground.wake()?;
                woke += clock.elapsed() - from;
            }
            let depth = wanted(self.axle() - START);
            self.set_lift(h, depth)?;
            let before = self.twists(&bodies)?;
            let (tool, chassis) = (self.tool.body, self.tractor.chassis);
            let (lift, mut held) = (self.tool.lift, Vec3::ZERO);
            let vehicle = &mut self.tractor.vehicle;
            let crank = &mut self.passed.crank;
            let input = VehicleInput {
                throttle: 1.0,
                pto: self.pto,
                ..Default::default()
            };
            self.coupling
                .step_with(&mut self.world, self.soil.world_mut(), h, |world, h| {
                    vehicle.apply(world, input, h)?;
                    world.step_with_forces(
                        h,
                        |_, _| false,
                        |_, state, h, wrenches| {
                            let speed = |v: &Vehicle| {
                                let train = v.powertrain.as_ref();
                                train.map_or([0.0; 2], |p| {
                                    [p.state.engine_speed, p.state.engine_torque]
                                })
                            };
                            let was = speed(vehicle)[0];
                            vehicle.drive(state, h, wrenches)?;
                            let [now, torque] = speed(vehicle);
                            *crank += h * torque * 0.5 * (was + now);
                            power(vehicle, state, h, wrenches);
                            Ok(())
                        },
                    )?;
                    if let Some(r) = world.joint_reaction(lift) {
                        held = r.child.linear;
                    }
                    Ok(())
                })?;
            let apart = self.carried(tool, tool)? - self.carried(chassis, tool)?;
            self.passed.lift += h * held.dot(apart);
            let deep = (depth + full).abs() < 1e-3 && self.depth() > 0.9 * depth;
            self.account(h, &bodies, &before, held, deep)?;
            let soil = self.pushes();
            for (mean, load) in self.loads.iter_mut().zip(soil) {
                *mean += load / steps;
            }
            let gears = train(&self.tractor)?.driveline.gearbox.final_drive;
            self.turned += h * self.tractor.vehicle.readout()[2].spin * gears;
            self.time += h;
            if (i + 1).is_multiple_of(look()) || i + 1 == steps as usize {
                self.soil.ground.rest()?;
            }
        }
        let lugged = self.engine_speed() < LUGGED;
        if let Some(p) = &mut self.tractor.vehicle.powertrain
            && lugged
            && p.state.gear == Gear::Forward(2)
        {
            p.state.gear = Gear::Forward(1);
        }
        let stepped = clock.elapsed();
        self.soil.read()?;
        {
            let y = self.loads.map(|l| (1e-3 * l.y).round());
            eprintln!(
                "TIME {:.3}: before {before_it:.1?}, wake {woke:.1?}, steps to {stepped:.1?}, read to {:.1?}; {} tiles, {} grains, {} with the frozen ones, missed {}, loads {y:?}, {:?}",
                self.time,
                clock.elapsed(),
                self.soil.awake[1],
                self.soil.grains.len(),
                self.soil.ground.world().particle_count(),
                self.soil.ground.living().counts().missed,
                self.soil.ground.world().grid_usage()
            );
        }
        self.idle = std::time::Instant::now();
        if self.axle() - START >= self.told {
            self.told += 0.5;
            self.tell()?;
        }
        self.hold_on()?;
        self.looks += 1;
        if self.looks == 20 || self.looks.is_multiple_of(30) {
            self.dense(cell())?;
        }
        if self.looks.is_multiple_of(5) && std::env::var_os("SETTLE").is_some() {
            let tool = self.world.scene.body_pose(self.tool.body)?;
            let edge = tool.transform_point(self.tool.foot).x + self.tool.last;
            super::settle::Settle::keep(&self.soil, self.time, 2.0, edge)?;
            if self.looks.is_multiple_of(15) {
                self.settle.look(&self.soil, self.time, 2.0, edge);
            }
        }
        if std::env::var_os("STRETCH").is_some() {
            let clock = std::time::Instant::now();
            let tool = self.world.scene.body_pose(self.tool.body)?;
            let edge = tool.transform_point(self.tool.foot).x + self.tool.last;
            let x = [self.watched.start, self.watched.end];
            // The followed stretch, and another one farther on whose grains have no start place.
            for (x, end) in [(x, ""), (x.map(|x| x + 4.0), ".far")] {
                if self.looks.is_multiple_of(15) && (0.0..10.0).contains(&(edge - x[1])) {
                    super::record::record(&self.soil, self.time, edge, x, end)?;
                }
            }
            // From before the tool until 0.6 s after it, picture by picture, on a short piece.
            let short = [x[1] - 0.3, x[1]];
            if (-0.45..0.65).contains(&(edge - x[1] + 0.15)) {
                super::record::record(&self.soil, self.time, edge, short, ".early")?;
            }
            if clock.elapsed().as_secs_f64() > 0.01 {
                eprintln!("TIME recorders: {:.1?}", clock.elapsed());
            }
        }
        let sunk = self.sunk()?;
        if self.time > 0.5 {
            for (sum, x) in self.rut.iter_mut().zip([sunk[2], sunk[3], 1.0]) {
                *sum += x;
            }
        }
        Ok(())
    }

    /// Gives the drive up when the picture would no longer be worth its time.
    fn hold_on(&mut self) -> Result<()> {
        let counts = self.soil.ground.living().counts();
        let sunk = self.sunk()?;
        let tread = sunk[2].max(sunk[3]);
        let slips = self.slip() > SLIPPING && self.time > 2.0;
        self.slipping = if slips { self.slipping + 1 } else { 0 };
        let awake = self.soil.awake[1];
        if self.steady.way > 3.0 && self.usual == 0 {
            self.usual = awake;
        }
        let tile = length() / self.soil.count() as f64;
        let flown = self.soil.fastest[1] * look() as f64 * exchange();
        let asked = std::env::var_os("STOP").is_some_and(|f| std::path::Path::new(&f).exists());
        let why = if asked {
            "asked to stop by the file STOP".to_string()
        } else if flown > 0.9 * tile {
            format!("a grain flew {flown:.2} m between two looks, a tile is {tile:.2} m")
        } else if counts.missed + counts.refused > 0 {
            format!(
                "soil at rest reached {} times, no room to wake {} times",
                counts.missed, counts.refused
            )
        } else if self.slipping > 15 {
            format!("wheels slip by {:.0} %", 100.0 * self.slip())
        } else if tread > 0.03 {
            format!("treads {:.1} cm deep", 100.0 * tread)
        } else if self.usual > 0
            && 2 * awake > 3 * self.usual
            && std::env::var_os("SETTLE").is_none()
        {
            format!("{awake} tiles awake, {} before", self.usual)
        } else {
            return Ok(());
        };
        println!("STOPPED at {:.2} s: {why}", self.time);
        Err(why.into())
    }

    /// Prints how much of the strip is grains now and what presses on it.
    fn tell(&self) -> Result<()> {
        let ground = &self.soil.ground;
        let side = length() / self.soil.count() as f64;
        let tool = self.world.scene.body_pose(self.tool.body)?;
        let tool = tool.transform_point(self.tool.foot).x;
        let (mut tiles, mut back, mut front) = ([0; 3], 0.0f64, 0.0f64);
        let mut beyond = [0; 5];
        let mut rows = std::collections::BTreeMap::new();
        for key in ground.living().awake() {
            let across = ((f64::from(key.z) + 0.5) * side).abs();
            tiles[usize::from(across > 0.6) + usize::from(across > 1.1)] += 1;
            let x = f64::from(key.x) * side;
            back = back.max(tool - x);
            if tool > x {
                let row: &mut (f64, usize) = rows.entry(key.z).or_default();
                *row = (row.0.max(tool - x), row.1 + 1);
            }
            for (n, m) in beyond.iter_mut().zip([2.0, 4.0, 6.0, 8.0, 10.0]) {
                *n += usize::from(tool - x > m);
            }
            front = front.max(x + side - tool);
        }
        let loads = ground.loads().map(|l| format!("{:.1}", 1e-3 * l));
        println!(
            "GROUND way {:.2} m, tool {:.2} m deep: tiles {tiles:?}, {back:.2} m behind and {front:.2} m ahead of the tool, {} grains, fastest {:.1} m/s, ever {:.1} m/s or {:.2} m between two looks, loads kN {}, {:?}",
            self.axle() - START,
            self.depth(),
            self.soil.grains.len(),
            self.soil.fastest[0],
            self.soil.fastest[1],
            self.soil.fastest[1] * look() as f64 * exchange(),
            loads.collect::<Vec<_>>().join(" "),
            ground.living().counts()
        );
        let speed = self.speed().max(0.1);
        let rows = rows.iter().map(|(z, (far, n))| {
            let z = f64::from(*z) * side;
            format!("{z:+.2}: {far:.1} m {:.1} s {n}", far / speed)
        });
        println!(
            "ROWS awake behind the tool, from z: farthest, how long ago, tiles; {speed:.2} m/s: {}",
            rows.collect::<Vec<_>>().join(" | ")
        );
        println!("AWAKE more than 2, 4, 6, 8, 10 m behind the tool: {beyond:?} tiles");
        println!("FRONT end of moving ground: {}", self.soil.front());
        let way = self.axle() - START;
        if way % 2.0 < 0.5 {
            let end = tool - back;
            let last = |g: &&molla_granular::Particle| f64::from(g.position[0]) < end + 0.5;
            let speed =
                |g: &molla_granular::Particle| Vec3::from(g.velocity.map(f64::from)).length();
            let mut speeds: Vec<f64> = self.soil.grains.iter().filter(last).map(speed).collect();
            speeds.sort_by(f64::total_cmp);
            let at = |share: f64| {
                let i = (speeds.len().saturating_sub(1) as f64 * share) as usize;
                1e3 * speeds.get(i).copied().unwrap_or(0.0)
            };
            println!(
                "LINE way {way:.1} m: {} tiles laid to rest while moving; last half metre awake, {back:.1} m behind the tool: 50/90/99/100 % of the grains slower than {:.1} {:.1} {:.1} {:.1} mm/s",
                ground.living().counts().cut,
                at(0.5),
                at(0.9),
                at(0.99),
                at(1.0)
            );
            self.behind()?;
        }
        Ok(())
    }

    /// Velocity that `body` gives a point at the centre of `at`.
    fn carried(&self, body: BodyHandle, at: BodyHandle) -> Result<Vec3> {
        let scene = &self.world.scene;
        let arm = scene.body_world_com(at)? - scene.body_world_com(body)?;
        let twist = scene.body_velocity(body)?;
        Ok(twist.linear + twist.angular.cross(arm))
    }

    fn twists(&self, bodies: &[BodyHandle]) -> Result<Vec<SpatialVector>> {
        let one = |b: &BodyHandle| Ok(self.world.scene.body_velocity(*b)?);
        bodies.iter().map(one).collect()
    }

    /// Force of the soil on each wheel and on the whole tool.
    fn pushes(&self) -> [Vec3; 5] {
        let mut out = [Vec3::ZERO; 5];
        for i in 0..self.coupling.links().len() {
            out[i.min(4)] += self.coupling.load(i).unwrap_or_default().force;
        }
        out
    }

    fn account(
        &mut self,
        h: f64,
        bodies: &[BodyHandle],
        before: &[SpatialVector],
        held: Vec3,
        deep: bool,
    ) -> Result<()> {
        let after = self.twists(bodies)?;
        let mut mass = self.world.scene.body_mass_properties(self.tool.body)?.mass;
        for b in &self.tool.parts {
            mass += self.world.scene.body_mass_properties(*b)?.mass;
        }
        let worked = self.passed.tool;
        for (i, (a, b)) in before.iter().zip(&after).enumerate() {
            let load = self.coupling.load(i).unwrap_or_default();
            let (v, w) = ((a.linear + b.linear) * 0.5, (a.angular + b.angular) * 0.5);
            let given = -h * (load.force.dot(v) + load.torque.dot(w));
            if i < 4 {
                self.passed.tread += given;
                let held = self.tractor.velocity(&self.world).angular.z;
                let torque = self.tractor.vehicle.readout()[i].drive_torque;
                self.passed.wheels += h * torque * (held - w.z);
            } else {
                self.passed.tool += given;
            }
        }
        let soil = self.pushes();
        self.push[1] += h * soil.iter().map(|f| f.x).sum::<f64>();
        self.push[2] += h * soil.iter().map(|f| f.x.abs()).sum::<f64>();
        if deep {
            let pull = held.x;
            let gained = mass * (after[4].linear.x - before[4].linear.x);
            let (slip, depth, way) = (self.slip(), self.depth(), h * self.speed());
            let work = self.passed.tool - worked;
            let s = &mut self.steady;
            s.time += h;
            s.slip += h * slip;
            s.depth += h * depth;
            s.way += way;
            s.work += work;
            s.hitch[0] += h * pull;
            s.hitch[1] += gained - h * soil[4].x;
            s.grip += h * soil[..4].iter().map(|f| f.x).sum::<f64>();
            s.load += h * soil[..4].iter().map(|f| f.y).sum::<f64>();
        }
        Ok(())
    }

    /// Height of the soil against its old level in strips across the bed, mean over a stretch.
    fn profile(&self, x: [f64; 2], grains: &[Grain]) -> [f64; STRIPS] {
        let long = ((x[1] - x[0]) / STRIP).round() as usize;
        let mut top = vec![0.0f32; long.max(1) * STRIPS];
        for g in grains {
            let p = g.position.as_dvec3();
            let (i, k) = ((p.x - x[0]) / STRIP, (p.z + MEASURED) / STRIP);
            if i >= 0.0 && k >= 0.0 && (i as usize) < long && (k as usize) < STRIPS {
                let cell = &mut top[k as usize * long + i as usize];
                *cell = cell.max(g.position.y);
            }
        }
        std::array::from_fn(|k| {
            let strip = &top[k * long..(k + 1) * long];
            strip.iter().map(|&y| f64::from(y)).sum::<f64>() / long as f64 - self.level
        })
    }

    /// How far the lowest point of each tyre runs below the undisturbed soil without its lugs, m.
    pub fn sunk(&self) -> Result<[f64; 4]> {
        let mut out = [0.0; 4];
        for (out, wheel) in out.iter_mut().zip(&self.tractor.vehicle.wheels) {
            let radius = self.tractor.spec.wheel_radius(wheel.steer.is_some());
            let hub = self.world.scene.body_pose(wheel.body)?.position.y;
            *out = self.level - (hub - 0.94 * radius);
        }
        Ok(out)
    }

    /// Prints the cross-section of a stretch: for each 5 cm across the mean height, and how dense
    /// the soil is in layers of 5 cm that lie wholly below the surface, 1 being undisturbed.
    fn section(&self, x: [f64; 2], grains: &[Grain], heights: &[f64; STRIPS]) {
        const LAYERS: usize = 7;
        let low = self.level - 0.25;
        let mut count = vec![[0.0; LAYERS]; STRIPS];
        for g in grains {
            let p = g.position.as_dvec3();
            let (k, j) = ((p.z + MEASURED) / STRIP, (p.y - low) / STRIP);
            if (x[0]..x[1]).contains(&p.x) && k >= 0.0 && j >= 0.0 {
                let layer = count
                    .get_mut(k as usize)
                    .and_then(|c| c.get_mut(j as usize));
                if let Some(n) = layer {
                    *n += 1.0;
                }
            }
        }
        let usual = (x[1] - x[0]) * STRIP * STRIP / spacing().powi(3);
        for (k, height) in heights.iter().enumerate() {
            let z = (k as f64 + 0.5) * STRIP - MEASURED;
            if !(-0.8..1.2).contains(&z) {
                continue;
            }
            let dense = (0..LAYERS)
                .filter(|j| low + (*j as f64 + 1.0) * STRIP < self.level + height)
                .map(|j| format!("{:.2}", count[k][j] / usual));
            println!(
                "SECTION z {z:+.3} m, height {:+.1} cm, density from 25 cm deep upwards {}",
                100.0 * height,
                dense.collect::<Vec<_>>().join(" ")
            );
        }
    }

    /// Prints the cross-section some distances behind the last edge and, for the plough, the cohesion left in
    /// single grains of the turned slope, in the upper 12 cm and from z -0.23 to +0.03 m.
    pub fn behind(&self) -> Result<()> {
        let tool = self.world.scene.body_pose(self.tool.body)?;
        let edge = tool.transform_point(self.tool.foot).x + self.tool.last;
        let soil = self.soil.world().materials()[0];
        for back in [2.0, 4.0, 6.0, 8.0, 10.0, 12.0] {
            let x = [edge - back - 0.5, edge - back + 0.5];
            if x[0] < 2.0 {
                break;
            }
            let grains = self.soil.stretch(x)?;
            println!(
                "SECTION {back:.0} m behind, way {:.1} m",
                self.axle() - START
            );
            self.section(x, &grains, &self.profile(x, &grains));
            if self.depth() < 0.17 {
                continue;
            }
            let slope = |p: &Vec3| (-0.23..0.03).contains(&p.z);
            let column = |p: Vec3| [p.x, p.z].map(|v| (v / STRIP).floor() as i32);
            let mut tops = std::collections::HashMap::new();
            for p in grains.iter().map(|g| g.position.as_dvec3()).filter(slope) {
                let top = tops.entry(column(p)).or_insert(f64::MIN);
                *top = top.max(p.y);
            }
            let mut left: Vec<f64> = grains
                .iter()
                .filter(|g| {
                    let p = g.position.as_dvec3();
                    slope(&p) && tops.get(&column(p)).is_some_and(|top| p.y > top - 0.12)
                })
                .map(|g| f64::from(soil.cohesion_left(g.plastic)))
                .collect();
            left.sort_by(f64::total_cmp);
            let n = left.len();
            if n == 0 {
                continue;
            }
            let at = |share: f64| left[((n - 1) as f64 * share) as usize];
            println!(
                "CRUMBS {back:.0} m behind: {n} grains, share of the cohesion left: mean {:.4}, 10/50/90/99 % {:.4} {:.4} {:.4} {:.4}, at 0: {:.3}",
                left.iter().sum::<f64>() / n as f64,
                at(0.1),
                at(0.5),
                at(0.9),
                at(0.99),
                left.iter().filter(|c| **c <= 0.0).count() as f64 / n as f64
            );
        }
        Ok(())
    }

    /// Density of the soil loosened down to `deep`, 1 being undisturbed, and height of its surface
    /// above the undisturbed soil in m, over the metre that the last edge passed `ago` seconds ago.
    pub fn loosened(&self, ago: f64, deep: f64) -> Result<[f64; 2]> {
        let tool = self.world.scene.body_pose(self.tool.body)?;
        let edge = tool.transform_point(self.tool.foot).x + self.tool.last;
        let middle = edge - ago * self.speed();
        let grains = self.soil.stretch([middle - 0.5, middle + 0.5])?;
        let places = || grains.iter().map(|g| g.position.as_dvec3());
        let inside = |p: &Vec3| p.z.abs() < 0.7 && p.y > self.level - deep;
        let mut tops = std::collections::HashMap::new();
        for p in places().filter(inside) {
            let top = tops
                .entry([p.x, p.z].map(|v| (v / 0.03).floor() as i32))
                .or_insert(f64::MIN);
            *top = top.max(p.y);
        }
        let mut tops: Vec<f64> = tops.into_values().collect();
        tops.sort_by(f64::total_cmp);
        let Some(&top) = tops.get(tops.len() / 2) else {
            return Ok([f64::NAN; 2]);
        };
        let lying = places().filter(|p| inside(p) && p.y < top).count() as f64;
        let room = 1.4 * (top - self.level + deep);
        Ok([lying * spacing().powi(3) / room, top - self.level])
    }

    /// What the tool did to the followed stretch.
    pub fn worked(&self) -> Result<Worked> {
        let x = [self.watched.start, self.watched.end];
        let grains = self.soil.stretch([x[0] - 1.0, x[1] + 1.0])?;
        let heights = self.profile(x, &grains);
        self.section(x, &grains, &heights);
        let inner = |k: usize| ((k as f64 + 0.5) * STRIP - MEASURED).abs() < 0.7;
        let strips = || (0..STRIPS).filter(|&k| inner(k)).map(|k| -heights[k]);
        let column = |p: Vec3| {
            let k = ((p.x - x[0]) / STRIP) as usize;
            let near = (x[0]..x[1]).contains(&p.x) && (0.2..1.0).contains(&p.z);
            near.then(|| k * 17 + ((p.z - 0.2) / STRIP) as usize)
        };
        let columns = ((x[1] - x[0]) / STRIP).ceil() as usize + 1;
        let mut top = vec![f64::MIN; columns * 17];
        for g in &grains {
            let p = g.position.as_dvec3();
            if let Some(k) = column(p) {
                top[k] = top[k].max(p.y);
            }
        }
        let (mut raised, mut brown, mut firm) = ([0.0; 2], [0.0; 2], [[[0.0; 2]; 18]; 2]);
        let (mut deep, mut span) = (0.0, [0usize; STRIPS]);
        let soil = self.soil.world().materials()[0];
        for g in &grains {
            let p = g.position.as_dvec3();
            let below = self.level - p.y;
            if (x[0]..x[1]).contains(&p.x) && p.z.abs() < MEASURED && (0.03..0.3).contains(&below) {
                let strip = (((p.z + MEASURED) / 0.2) as usize).min(17);
                let sum = &mut firm[usize::from(below > 0.12)][strip];
                sum[0] += f64::from(soil.cohesion_left(g.plastic));
                sum[1] += 1.0;
            }
            if let Some(k) = column(p)
                && p.y > top[k] - 0.03
            {
                brown[0] += f64::from(g.tag);
                brown[1] += 1.0;
            }
            let Some(home) = self.soil.home(g.id).filter(|h| h.z.abs() < 0.7) else {
                continue;
            };
            let from = self.level - home.y;
            if p.distance(home) > 0.05 {
                deep = f64::max(deep, from);
                if from > 0.1 {
                    span[(((home.z + MEASURED) / STRIP) as usize).min(STRIPS - 1)] += 1;
                }
                if (0.12..0.19).contains(&from) {
                    raised[0] += f64::from(u8::from(p.y > home.y));
                    raised[1] += 1.0;
                }
            }
        }
        let most = span.iter().max().copied().unwrap_or(0);
        let share = |s: [f64; 2]| s[0] / s[1];
        Ok(Worked {
            open: strips().fold(0.0, f64::max),
            wide: strips().filter(|&d| d > 0.05).count() as f64 * STRIP,
            deep,
            cut: span.iter().filter(|&&n| n > most / 5).count() as f64 * STRIP,
            raised: share(raised),
            brown: share(brown),
            firm: firm.map(|layer| layer.map(share)),
        })
    }

    pub fn finite(&self) -> bool {
        rigid::finite(&self.world) && self.soil.finite()
    }

    pub fn checks(&self) -> Vec<Check> {
        let ground = self.soil.ground.living();
        let [most, now] = self.soil.awake;
        println!(
            "tiles awake: at most {most}, at the end {now}; {:?}",
            ground.counts()
        );
        let percent = |a: f64, b: f64| 100.0 * (a / b - 1.0).abs();
        let nan = |_| f64::NAN;
        let gained = self.energy().unwrap_or(f64::NAN) - self.motion;
        let momentum = self.momentum().unwrap_or_else(nan) - self.push[0];
        let p = self.passed;
        let s = self.steady;
        let ruts = [self.rut[0], self.rut[1]].map(|sum| sum / self.rut[2]);
        let missed = ground.counts().missed as f64;
        let refused = ground.counts().refused as f64;
        vec![
            Check::at_most(
                "momentum of the machine - push of the soil / all forces",
                100.0 * (momentum - self.push[1]).abs() / self.push[2],
                1.0,
                "%",
            ),
            Check::at_most(
                "soil + tool + motion / work of engine and lift",
                percent(p.tread + p.tool + gained, p.wheels + p.shaft + p.lift),
                2.0,
                "%",
            ),
            Check::at_most(
                "pull at the hitch / soil on the tool and its mass",
                percent(s.hitch[0], s.hitch[1]),
                2.0,
                "%",
            ),
            Check::at_most(
                "tread of the left rear wheel below the soil",
                100.0 * ruts[0],
                3.0,
                "cm",
            ),
            Check::at_most(
                "tread of the right rear wheel below the soil",
                100.0 * ruts[1],
                3.0,
                "cm",
            ),
            Check::at_most("times the machine reached soil at rest", missed, 0.0, ""),
            Check::at_most("times soil had no room to wake", refused, 0.0, ""),
        ]
    }

    /// Bed, grains and tractor for a camera at `from`, which lies towards `eye` from its aim.
    pub fn draw(&self, canvas: &mut Canvas, from: Vec3, eye: Vec3) -> Result<()> {
        let (wall, long) = (0.05, 0.5 * length());
        let high = 0.5 * SURFACE;
        for (at, half) in [
            ([long, -wall, 0.0], [long + 2.0 * wall, wall, HALF]),
            ([-wall, high, 0.0], [wall, high, HALF]),
            ([length() + wall, high, 0.0], [wall, high, HALF]),
            ([long, high, -HALF - wall], [long + 2.0 * wall, high, wall]),
        ] {
            let pose = Transform::from_translation(Vec3::from(at));
            canvas.cuboid(pose, Vec3::from(half), palette::SKY);
        }
        self.soil.draw(canvas, from);
        let look = Look {
            world: &self.world,
            tractor: &self.tractor,
            turned: self.turned,
            eye,
            phases: PHASES,
        };
        let pose = self.tractor.pose(&self.world);
        let base = Vec3::new(
            self.tractor.spec.com_ahead,
            self.tractor.spec.com_height,
            0.0,
        );
        let size = 0.5 * (0.5 * self.ballast / 7800.0 / 0.7).sqrt();
        if size > 0.0 {
            let at = Vec3::new(3.52 + size, 0.72, 0.0) - base;
            let at = Transform::new(pose.transform_point(at), pose.rotation);
            canvas.cuboid(at, Vec3::new(size, size, 0.35), palette::VIOLET);
        }
        look.draw(canvas)
    }

    /// Weight of the whole machine, N.
    pub fn weight(&self) -> f64 {
        let mass = |b| {
            self.world
                .scene
                .body_mass_properties(b)
                .map_or(0.0, |m| m.mass)
        };
        self.bodies().into_iter().map(mass).sum::<f64>() * G
    }
}

pub type Line = (Vec<(f64, f64)>, f64, Color32);

/// Line of `width` pixels through column `k` of a log over its first one, the time.
pub fn line<const N: usize>(log: &[[f64; N]], k: usize, width: f64, colour: Color32) -> Line {
    (log.iter().map(|p| (p[0], p[k])).collect(), width, colour)
}

/// A plot over time: heading, range and marks of its axis, and its lines.
pub struct Chart<'a> {
    pub heading: &'a str,
    pub range: [f64; 2],
    pub marks: &'a [f64],
    pub lines: Vec<Line>,
}

/// Length of time that the plots show, s.
const SHOWN: f64 = 8.0;

/// Bars of the power now in W, above plots of the last seconds before the time `now`.
pub fn panel(bars: &[(&str, Color32)], power: &[f64], charts: Vec<Chart>, now: f64) -> Panel {
    const HIGH: usize = 1370;
    let mut sheet = Sheet::new(916, HIGH);
    let area = Area(330, 50, 552, 14 + 44 * bars.len());
    let axes = Axes {
        x: (-20.0, 220.0),
        y: (0.0, 1.0),
        x_ticks: &[0.0, 100.0, 200.0],
        y_ticks: &[],
    };
    sheet.text(24, 14, "power now, kW", tone::INK);
    let map = sheet.axes(area, &axes);
    for (i, ((name, colour), power)) in bars.iter().zip(power).enumerate() {
        let y = area.1 + 10 + 44 * i;
        let to = |power: f64| map((1e-3 * power).clamp(-20.0, 220.0), 0.0).0 as usize;
        let (start, end) = (to(power.min(0.0)), to(power.max(0.0)));
        sheet.fill(Area(start, y, end - start, 30), *colour);
        sheet.text(24, y + 4, *name, tone::INK);
        let at = (end + 12).min(area.0 + area.2 - 110);
        let words = format!("{:.0} kW", (1e-3 * power).round() + 0.0);
        sheet.text(at, y + 4, words, tone::INK);
    }
    let first = area.1 + area.3 + 100;
    let each = (HIGH - first) / charts.len();
    let from = (now - SHOWN).max(0.0);
    let to = from + SHOWN;
    let marks: Vec<f64> = (from.ceil() as usize..=to as usize)
        .map(|s| s as f64)
        .collect();
    for (k, chart) in charts.into_iter().enumerate() {
        let area = Area(110, first + each * k, 772, each - 100);
        let axes = Axes {
            x: (from, to),
            y: (chart.range[0], chart.range[1]),
            x_ticks: &marks,
            y_ticks: &[],
        };
        let map = sheet.axes(area, &axes);
        for &mark in chart.marks {
            let y = map(from, mark).1;
            let (left, right) = (area.0 as f64, (area.0 + area.2) as f64);
            sheet.line(area, (left, y), (right, y), 1.0, tone::GRID);
            let words = format!("{mark:.0}");
            sheet.text(
                area.0 - 16 - 14 * words.len(),
                y as usize - 12,
                words,
                tone::INK,
            );
        }
        for (mut line, width, colour) in chart.lines {
            line.retain(|p| p.0 >= from);
            sheet.curve(area, &map, line, width, colour);
        }
        sheet.text(area.0, area.1 - 36, chart.heading, tone::INK);
    }
    sheet.text(690, HIGH - 32, "seconds", tone::INK);
    sheet.into_panel("Where the power goes")
}
