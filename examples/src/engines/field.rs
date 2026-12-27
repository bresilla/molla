//! The diesel tractor on a bed of soil with a tool behind it: wheels and tool are pushed only by
//! what the grains give back to them.

use super::tractor_plough::{Look, gas, spec, train};
use crate::harness::car::{self, G, Machine};
use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand, seeds};
use molla_combustion::{CombustionEngine, Tally};
use molla_granular::{ColliderShape, GranularConfig, GranularMaterial, SdfGrid, YieldSurface};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_solvers::granular_coupling::{GranularCoupling, GranularLink};
use molla_solvers::vehicle::{Vehicle, VehicleInput};
use molla_vehicle::{Driveline, EngineRun, Gear};
use std::f64::consts::TAU;

/// What a scene asks of the tractor and its bed.
pub struct Setup {
    pub driveline: Driveline,
    /// Speed at the start, m/s.
    pub speed: f64,
    /// Thickness of the pale layer on top, m.
    pub topsoil: f64,
    /// Engagement of the power take-off, from 0 to 1.
    pub pto: f64,
}

/// Height of the undisturbed soil and length and half width of the bed, m.
pub const SURFACE: f64 = 0.5;
pub const LENGTH: f64 = 13.5;
pub const HALF: f64 = 1.8;
const CELL: f64 = 0.03;
/// Longest time between two exchanges of load and motion with the grains, s.
const EXCHANGE: f64 = 1.0 / 480.0;
/// Where the rear axle starts, m.
const START: f64 = 1.2;
pub const LUGS: usize = 18;
/// Angle of the first lug of each wheel.
const PHASES: [f64; 4] = [0.05, 0.21, 0.13, 0.29];
/// Speed of the engine at which the driver changes down, rad/s.
const LUGGED: f64 = 1700.0 * TAU / 60.0;
/// Width of a strip in which the height of the soil is measured, m.
const STRIP: f64 = 0.05;
const STRIPS: usize = (2.0 * HALF / STRIP) as usize;

pub fn soil() -> GranularMaterial {
    let cohesion = 12e3;
    GranularMaterial {
        density: 1700.0,
        youngs: 15e6,
        cohesion,
        tensile_strength: 0.3 * cohesion,
        tear_strain: Some(0.02 / CELL as f32),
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
    pub sand: Sand,
    pub tractor: Machine,
    pub tool: Implement,
    coupling: GranularCoupling,
    drive: f64,
    /// Height of the tool in the frame of the tractor with the lift at zero, m.
    rest: f64,
    /// Ruts of both sides while the tractor drives freely: sum and number of readings.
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
    /// Home of each grain by its number.
    home: Vec<[f32; 3]>,
    pub level: f64,
    /// Engagement of the power take-off, from 0 to 1.
    pub pto: f64,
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
    SdfGrid::from_fn(reach.map(|x| -x), reach, 0.5 * CELL as f32, |p| {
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
        setup: Setup,
        attach: impl FnOnce(&mut RigidWorld, &mut Sand, &Machine, Vec3) -> Result<Implement>,
    ) -> Result<Self> {
        let mut cfg =
            GranularConfig::new([0.0, 0.0, -HALF as f32], [LENGTH as f32, 1.8, HALF as f32]);
        cfg.cell_size = CELL as f32;
        cfg.floor_friction = 0.6;
        cfg.wall_friction = 0.5;
        let spacing = cfg.particle_spacing();
        let volume = (LENGTH * SURFACE * 2.0 * HALF) as f32;
        cfg.max_particles = (volume / spacing.powi(3) * 1.05) as u32 + 4096;
        let mut sand = Sand::new(cfg, soil())?;
        let top = [LENGTH as f32, SURFACE as f32, HALF as f32];
        let grains = seeds([0.0, 0.0, -HALF as f32], top, spacing, |p| {
            Some(u32::from(p.y < SURFACE - setup.topsoil))
        });
        sand.world.spawn_particles(&grains)?;
        drop(grains);
        for _ in 0..15 {
            sand.world.step(1.0 / 60.0)?;
        }
        sand.read()?;
        let mut heights: Vec<f32> = sand.grains.iter().map(|g| g.position[1]).collect();
        let k = heights.len() - heights.len() / 100;
        let level = *heights.select_nth_unstable_by(k, f32::total_cmp).1;
        let level = f64::from(level) + 0.25 * CELL;
        let most = sand.grains.iter().map(|g| g.id).max().unwrap_or(0) as usize;
        let mut home = vec![[0.0; 3]; most + 1];
        for g in &sand.grains {
            home[g.id as usize] = g.position;
        }

        let mut world = RigidWorld::new()?;
        let axle = Vec3::new(START, level + 0.012, 0.0);
        let mut tractor = car::build(&mut world, spec(), axle)?;
        tractor.vehicle =
            tractor
                .vehicle
                .clone()
                .with_driveline(setup.driveline, Gear::Forward(2), false)?;
        let tool = attach(&mut world, &mut sand, &tractor, axle)?;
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
            let sdf = sand.world.add_sdf(tyre(radius, half))?;
            let link = GranularLink::new(wheel.body, ColliderShape::Grid { sdf })
                .with_local(Transform::from_rotation(Quat::from_rotation_z(phase)))
                .with_friction(0.6);
            links.push(link);
        }
        links.extend(tool.links.iter().copied());
        let coupling = GranularCoupling::new(&world, &mut sand.world, links, 1)?;
        let mut field = Self {
            world,
            sand,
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
            home,
            level,
            pto: setup.pto,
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
    fn energy(&self) -> Result<f64> {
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
            self.drive = (self.drive + more).clamp(-0.1, 0.1);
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
        let steps = (dt / EXCHANGE).ceil().max(1.0);
        let h = dt / steps;
        self.loads = [Vec3::ZERO; 5];
        let full = -wanted(f64::MAX);
        let bodies: Vec<BodyHandle> = self.coupling.links().iter().map(|l| l.body).collect();
        for _ in 0..steps as usize {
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
                .step_with(&mut self.world, &mut self.sand.world, h, |world, h| {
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
            let soil = self.soil();
            for (mean, load) in self.loads.iter_mut().zip(soil) {
                *mean += load / steps;
            }
            let gears = train(&self.tractor)?.driveline.gearbox.final_drive;
            self.turned += h * self.tractor.vehicle.readout()[2].spin * gears;
            self.time += h;
        }
        let lugged = self.engine_speed() < LUGGED;
        if let Some(p) = &mut self.tractor.vehicle.powertrain
            && lugged
            && p.state.gear == Gear::Forward(2)
        {
            p.state.gear = Gear::Forward(1);
        }
        self.sand.read()?;
        if self.speed() > 0.5 && self.slip() < 0.35 {
            let ruts = self.ruts();
            for (sum, x) in self.rut.iter_mut().zip([ruts[0][0], ruts[1][0], 1.0]) {
                *sum += x;
            }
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
    fn soil(&self) -> [Vec3; 5] {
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
        let soil = self.soil();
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
    pub fn profile(&self, x: [f64; 2]) -> [f64; STRIPS] {
        let long = ((x[1] - x[0]) / STRIP) as usize;
        let mut top = vec![0.0f32; long.max(1) * STRIPS];
        for g in &self.sand.grains {
            let p = g.position.map(f64::from);
            let (i, k) = ((p[0] - x[0]) / STRIP, (p[2] + HALF) / STRIP);
            if i >= 0.0 && k >= 0.0 && (i as usize) < long && (k as usize) < STRIPS {
                let cell = &mut top[k as usize * long + i as usize];
                *cell = cell.max(g.position[1]);
            }
        }
        std::array::from_fn(|k| {
            let strip = &top[k * long..(k + 1) * long];
            strip.iter().map(|&y| f64::from(y)).sum::<f64>() / long as f64 - self.level
        })
    }

    /// Mean and largest depth of the two ruts just behind the rear axle, below the soil beside them, m.
    pub fn ruts(&self) -> [[f64; 2]; 2] {
        let axle = self.axle();
        let heights = self.profile([axle - 0.95, axle - 0.55]);
        let at = |k: usize| ((k as f64 + 0.5) * STRIP - HALF).abs();
        let beside: Vec<f64> = (0..STRIPS)
            .filter(|&k| (1.45..1.7).contains(&at(k)))
            .map(|k| heights[k])
            .collect();
        let whole = beside.iter().sum::<f64>() / beside.len() as f64;
        [-1.0, 1.0].map(|side| {
            let middle = 0.5 * side * self.tractor.spec.track;
            let half = 0.5 * self.tractor.spec.width - 0.03;
            let inside = |k: &usize| ((*k as f64 + 0.5) * STRIP - HALF - middle).abs() < half;
            let strips: Vec<f64> = (0..STRIPS)
                .filter(inside)
                .map(|k| whole - heights[k])
                .collect();
            let mean = strips.iter().sum::<f64>() / strips.len() as f64;
            [mean, strips.iter().copied().fold(f64::MIN, f64::max)]
        })
    }

    /// Open depth and width of the furrow over a stretch, and the deepest and the widest soil in
    /// it that moved by more than 5 cm, m.
    pub fn furrow(&self, x: [f64; 2]) -> [f64; 4] {
        let heights = self.profile(x);
        let inner = |k: usize| ((k as f64 + 0.5) * STRIP - HALF).abs() < 0.7;
        let strips = || (0..STRIPS).filter(|&k| inner(k)).map(|k| -heights[k]);
        let open = strips().fold(0.0, f64::max);
        let wide = strips().filter(|&d| d > 0.05).count() as f64 * STRIP;
        let (mut deep, mut span) = (0.0, [0usize; STRIPS]);
        for g in &self.sand.grains {
            let h = self.home[g.id as usize].map(f64::from);
            if !(x[0]..x[1]).contains(&h[0]) || h[2].abs() > 0.7 {
                continue;
            }
            let far = (0..3).map(|a| (f64::from(g.position[a]) - h[a]).powi(2));
            if far.sum::<f64>().sqrt() > 0.05 {
                deep = f64::max(deep, self.level - h[1]);
                if self.level - h[1] > 0.1 {
                    span[(((h[2] + HALF) / STRIP) as usize).min(STRIPS - 1)] += 1;
                }
            }
        }
        let most = span.iter().max().copied().unwrap_or(0);
        let cut = span.iter().filter(|&&n| n > most / 5).count() as f64 * STRIP;
        [open, wide, deep, cut]
    }

    pub fn finite(&self) -> bool {
        rigid::finite(&self.world) && self.sand.finite()
    }

    pub fn checks(&self) -> Vec<Check> {
        let percent = |a: f64, b: f64| 100.0 * (a / b - 1.0).abs();
        let nan = |_| f64::NAN;
        let gained = self.energy().unwrap_or(f64::NAN) - self.motion;
        let momentum = self.momentum().unwrap_or_else(nan) - self.push[0];
        let p = self.passed;
        let s = self.steady;
        let ruts = [self.rut[0], self.rut[1]].map(|sum| sum / self.rut[2]);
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
            Check::at_most("rut of the left wheel", 100.0 * ruts[0], 3.0, "cm"),
            Check::at_most("rut of the right wheel", 100.0 * ruts[1], 3.0, "cm"),
        ]
    }

    /// Bed, grains and tractor.
    pub fn draw(&self, canvas: &mut Canvas, eye: Vec3) -> Result<()> {
        let (wall, long) = (0.05, 0.5 * LENGTH);
        let high = 0.5 * SURFACE;
        for (at, half) in [
            ([long, -wall, 0.0], [long + 2.0 * wall, wall, HALF]),
            ([-wall, high, 0.0], [wall, high, HALF]),
            ([LENGTH + wall, high, 0.0], [wall, high, HALF]),
            ([long, high, -HALF - wall], [long + 2.0 * wall, high, wall]),
        ] {
            let pose = Transform::from_translation(Vec3::from(at));
            canvas.cuboid(pose, Vec3::from(half), palette::SKY);
        }
        let view = GrainView {
            colors: &LAYERS,
            hidden: &[[1, 0], [0, 0], [0, 1], [2, 0]],
            ..Default::default()
        };
        self.sand.draw_grains(canvas, view);
        let look = Look {
            world: &self.world,
            tractor: &self.tractor,
            turned: self.turned,
            eye,
            phases: PHASES,
        };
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
