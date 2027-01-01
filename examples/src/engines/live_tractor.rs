//! A tractor on a field of soil columns with a tool behind it. Only the soil around the tool is made
//! of grains.

use super::diesel_pto::engine;
use super::tractor_plough::{Look, spec, train};
use crate::harness::car::{self, Machine};
use crate::harness::field::chance;
use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, Sand};
use molla_combustion::{CombustionEngine, Controls, EngineState};
use molla_granular::ground::{Disturber, Freeze, Worked, WorkedConfig};
use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, Particle, YieldSurface};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{ColliderDesc, ColliderHandle};
use molla_solvers::granular_coupling::{GranularCoupling, GranularLink};
use molla_solvers::soil::{Reshape, SoilFootprint, SoilForces};
use molla_solvers::vehicle::VehicleInput;
use molla_terrain::soil::BekkerSoil;
use molla_terrain::{Column, Field, Ground, Layer, Slope, Surface};
use molla_vehicle::{Driveline, Engine, EngineModel, Gear, TorqueCurve};
use std::f64::consts::FRAC_PI_2;
use std::time::Instant;

pub const SURFACE: f64 = 0.52;
pub const CELL: f32 = 0.04;
/// A column is two cells and three grains wide.
const SPACING: f32 = 0.08 / 3.0;
const WIDE: f64 = 0.08;
const COLUMNS: [usize; 2] = [552, 48];
/// Where the rear axle starts, m.
pub const START: f64 = 3.9;
/// Exchanges of load and motion between grains and tool, and steps of the tractor, each second. The
/// rigid world splits each of its steps into eight.
fn exchanges() -> f64 {
    set("LIVE_EX", 60.0)
}
fn steps() -> f64 {
    set("LIVE_STEPS", 60.0)
}
/// Cohesion of the grains, Pa. Fitted: with cells of 4 cm and steps this long, soil of 12 kPa pulls
/// too little, and with 28 kPa both shares pull the 13.0 kN of the fine film at 19 cm.
fn cohesion() -> f32 {
    set("LIVE_COH", 28e3) as f32
}
const SOIL: Color32 = Color32::from_rgb(178, 84, 58);
/// The untouched surface, paler than the soil below it.
const DRY: Color32 = Color32::from_rgb(206, 160, 112);
/// Soil that was worked and rests again.
const TURNED: Color32 = Color32::from_rgb(150, 70, 47);
pub const LIVE: [Color32; 1] = [SOIL];

/// Value of an environment variable for trials.
pub fn set(name: &str, usual: f64) -> f64 {
    let given = std::env::var(name).ok();
    given.and_then(|v| v.parse().ok()).unwrap_or(usual)
}

/// The cohesive soil of the fine films, softer so that steps can be longer.
fn grains() -> GranularMaterial {
    GranularMaterial {
        density: 1700.0,
        youngs: set("LIVE_E", 1.5e6) as f32,
        cohesion: cohesion(),
        tensile_strength: 0.3 * cohesion(),
        tear_strain: Some(0.02 / CELL),
        tear_pressure: Some(0.5 * 96.8e3),
        loose_density: Some(0.78),
        yield_surface: YieldSurface::MohrCoulomb,
        ..GranularMaterial::dry_sand()
    }
}

/// The same soil under the wheels. Its firmness is fitted to the 1.3 cm deep treads of the fine film.
fn firm() -> BekkerSoil {
    BekkerSoil {
        k_c: 0.0,
        k_phi: set("LIVE_KPHI", 1.8e7),
        cohesion: 12e3,
        ..BekkerSoil::loam()
    }
}

fn field() -> Result<Field> {
    let layer = Layer {
        thickness: SURFACE,
        density: 1700.0,
        loose_density: 0.78 * 1700.0,
        kind: 0,
    };
    let every = (0..COLUMNS[0] * COLUMNS[1]).map(|n| {
        let (i, k) = (n % COLUMNS[0], n / COLUMNS[0]);
        SURFACE + 0.006 * (chance(i as i64, k as i64) - 0.5)
    });
    let ground = Ground {
        surface: Surface::Every(every.collect()),
        layers: vec![layer],
    };
    let origin = [0.5 * WIDE, 0.5 * WIDE * (1.0 - COLUMNS[1] as f64)];
    Ok(Field::new(origin, WIDE, COLUMNS, ground)?)
}

pub fn length() -> f64 {
    COLUMNS[0] as f64 * WIDE
}

/// Mean torque of an engine from its cylinders at a steady `speed`, N m.
fn steady(engine: &CombustionEngine, throttle: f64, speed: f64) -> f64 {
    const STEP: f64 = 1.0 / 1000.0;
    let mut state = EngineState::resting(engine);
    let controls = Controls::throttle(throttle);
    for _ in 0..600 {
        engine.advance(&mut state, controls, speed, STEP);
    }
    let torques = (0..400).map(|_| engine.advance(&mut state, controls, speed, STEP).torque);
    torques.sum::<f64>() / 400.0
}

/// The torque curve of an engine with cylinders: its mean torque at full throttle and steady speed.
/// It leaves out the beat of the cylinders and the time that the gas takes to follow a change.
fn curve(engine: &CombustionEngine) -> Result<Engine> {
    let speeds: Vec<f64> = (8..21)
        .map(|n| 100.0 * f64::from(n))
        .chain((0..17).map(|n| 2100.0 + 25.0 * f64::from(n)))
        .map(CombustionEngine::from_rpm)
        .collect();
    let (points, drag) = std::thread::scope(|scope| {
        let run = |n: f64| scope.spawn(move || steady(engine, 1.0, n));
        let runs: Vec<_> = speeds.iter().map(|&n| run(n)).collect();
        let middle = CombustionEngine::from_rpm(1700.0);
        let drag = -steady(engine, 0.0, middle) / middle;
        let points = speeds.iter().zip(runs);
        let points: Vec<[f64; 2]> = points
            .filter_map(|(&n, run)| run.join().ok().map(|torque| [n, torque]))
            .collect();
        (points, drag)
    });
    if std::env::var_os("LIVE_LOG").is_some() {
        for [n, torque] in points.iter().step_by(3) {
            eprintln!("{:.0} rpm {torque:.0} N m", n * 30.0 / std::f64::consts::PI);
        }
    }
    Ok(Engine {
        curve: TorqueCurve::new(points)?,
        inertia: engine.inertia(0.0),
        idle: engine.idle,
        redline: 1.06 * CombustionEngine::from_rpm(2500.0),
        drag: drag.max(0.0),
    })
}

/// What a scene asks of the tractor.
pub struct Setup {
    pub driveline: Driveline,
    pub speed: f64,
    /// Extra weights, kg.
    pub ballast: f64,
    /// Height of the floor of the grains, m: a little below the deepest cut.
    pub floor: f64,
    /// Distance around the tool, m, within which moving grains wake more soil. The wheels need
    /// columns to roll on.
    pub reach: f32,
}

/// What a scene hangs behind the tractor.
pub struct Tool {
    pub body: BodyHandle,
    pub lift: JointHandle,
    pub links: Vec<GranularLink>,
    /// Other bodies that belong to it.
    pub parts: Vec<BodyHandle>,
    /// Boxes in the frame of the body around the parts that work the soil.
    pub boxes: Vec<[Vec3; 2]>,
    /// Lowest point of the tool in the frame of its body.
    pub foot: Vec3,
    pub raised: f64,
}

/// Wall time of each part of a step, s.
#[derive(Clone, Copy, Default)]
pub struct Spent {
    pub tractor: f64,
    pub wheels: f64,
    pub waking: f64,
    pub grains: f64,
    pub resting: f64,
}

impl Spent {
    pub fn all(&self) -> f64 {
        self.tractor + self.wheels + self.waking + self.grains + self.resting
    }
}

pub struct Live {
    pub world: RigidWorld,
    pub tractor: Machine,
    pub tool: BodyHandle,
    lift: JointHandle,
    boxes: Vec<[Vec3; 2]>,
    foot: Vec3,
    raised: f64,
    ballast: f64,
    floor: f64,
    /// Engagement of the power take-off, from 0 to 1, and its work so far, J.
    pub pto: f64,
    pub shaft: f64,
    pub soil: SoilForces,
    pub sand: Sand,
    pub worked: Worked,
    coupling: GranularCoupling,
    pub treads: Vec<ColliderHandle>,
    drive: f64,
    rest: f64,
    pub turned: f64,
    /// Engine as it is drawn; only its angle is used.
    drawn: CombustionEngine,
    picture: EngineState,
    pub time: f64,
    total: u64,
    /// Most units that columns and grains together were off at any step.
    pub off: u64,
    /// Mean force of the soil on the tool in the last step, N.
    pub push: Vec3,
    /// Simulated time and wall time of every step.
    pub spent: Vec<(f64, f64, Spent)>,
    /// Wall time for each second in every step of another run, s.
    times: Vec<f64>,
}

impl Live {
    pub fn new(
        setup: Setup,
        attach: impl FnOnce(&mut RigidWorld, &mut GranularWorld, &Machine, Vec3) -> Result<Tool>,
    ) -> Result<Self> {
        let half = 0.5 * COLUMNS[1] as f32 * WIDE as f32;
        let high = SURFACE as f32 + 1.0;
        let mut cfg = GranularConfig::new([0.0, 0.0, -half], [length() as f32, high, half])
            .with_grain_spacing(SPACING);
        cfg.cell_size = CELL;
        cfg.max_particles = 1 << 18;
        cfg.redo_steps = false;
        cfg.block_capacity = set("LIVE_BLOCKS", 4096.0) as u32;
        cfg.max_substep = 4e-3;
        cfg.cfl = set("LIVE_CFL", 0.9) as f32;
        cfg.sort_interval = set("LIVE_SORT", 16.0) as u32;
        let material = grains();
        let mut sand = Sand::new(cfg, material)?;
        let field = field()?;
        let mut config = WorkedConfig::new(CELL, SPACING, setup.floor);
        config.block = 3;
        config.margin = 0.12;
        config.reach = setup.reach;
        config.walls = [true; 2];
        config.freeze = Some(Freeze {
            distance: 0.5,
            speed: 0.05,
        });
        let worked = Worked::new(&field, config, &material)?;
        let total = worked.total(&field);
        let mut soil = SoilForces::on(firm(), field)?;
        soil.set_reshape(Reshape {
            pushed: 0.3,
            slope: Some(Slope {
                angle: 0.65,
                wall: 0.25,
            }),
            passes: Some(5.6),
        })?;
        soil.set_slip_interval(1.0 / 30.0)?;

        let mut world = RigidWorld::new()?;
        let axle = Vec3::new(START, SURFACE + 0.002, 0.0);
        let mut spec = spec();
        spec.chassis_mass += setup.ballast;
        let mut line = setup.driveline;
        if set("LIVE_CYLINDERS", 0.0) == 0.0 {
            line.engine = EngineModel::Curve(curve(&engine()?)?);
        }
        let mut tractor = car::build(&mut world, spec, axle)?;
        tractor.vehicle = tractor
            .vehicle
            .clone()
            .with_driveline(line, Gear::Forward(2), false)?;
        let mut treads = Vec::new();
        for wheel in &tractor.vehicle.wheels {
            let radius = tractor.spec.wheel_radius(wheel.steer.is_some());
            let width = tractor.spec.width * (radius / tractor.spec.radius).sqrt();
            let mut desc = ColliderDesc::new(ColliderGeometry::Cylinder {
                half_height: 0.5 * width,
                radius,
            });
            desc.parent = Some(wheel.body);
            desc.pose = Transform::from_rotation(Quat::from_rotation_x(FRAC_PI_2));
            (desc.memberships, desc.filter) = (0, 0);
            let collider = world.scene.insert_collider(desc)?;
            let footprint = SoilFootprint {
                collider,
                width: Some(width),
                belt: None,
            };
            soil.insert(&world.scene, footprint)?;
            treads.push(collider);
        }
        let drawn = engine()?;
        let picture = EngineState::resting(&drawn);
        let tool = attach(&mut world, &mut sand.world, &tractor, axle)?;
        tractor.launch(&mut world, setup.speed)?;
        let along = SpatialVector::new(Vec3::X * setup.speed, Vec3::ZERO);
        for body in std::iter::once(tool.body).chain(tool.parts) {
            world.scene.set_body_velocity(body, along)?;
        }
        let coupling = GranularCoupling::new(&world, &mut sand.world, tool.links, 1)?;
        if let Some(p) = &mut tractor.vehicle.powertrain {
            p.state.engine_speed = CombustionEngine::from_rpm(2200.0);
        }
        let mut live = Self {
            world,
            tractor,
            tool: tool.body,
            lift: tool.lift,
            boxes: tool.boxes,
            foot: tool.foot,
            raised: tool.raised,
            ballast: setup.ballast,
            floor: setup.floor,
            pto: 0.0,
            shaft: 0.0,
            soil,
            sand,
            worked,
            coupling,
            treads,
            drive: 0.0,
            rest: 0.0,
            turned: 0.0,
            drawn,
            picture,
            time: 0.0,
            total,
            off: 0,
            push: Vec3::ZERO,
            spent: Vec::new(),
            times: Vec::new(),
        };
        live.rest = live.hung()?;
        Ok(live)
    }

    pub fn speed(&self) -> f64 {
        self.tractor.velocity(&self.world).linear.x
    }

    pub fn axle(&self) -> f64 {
        self.tractor.pose(&self.world).position.x - self.tractor.spec.com_ahead
    }

    /// How deep the foot of the tool runs below the soil as it was given, m.
    pub fn depth(&self) -> f64 {
        let pose = self.world.scene.body_pose(self.tool);
        pose.map_or(f64::NAN, |p| SURFACE - p.transform_point(self.foot).y)
    }

    /// Mean slip of the rear wheels.
    pub fn slip(&self) -> f64 {
        let wheels = self.tractor.vehicle.readout();
        let rim = 0.5 * (wheels[2].spin + wheels[3].spin) * self.tractor.spec.radius;
        1.0 - self.speed() / rim.max(1e-3)
    }

    /// Mean depth of the rear treads in the soil, m.
    pub fn sunk(&self) -> f64 {
        let of = |t: &ColliderHandle| self.soil.sample(*t).map_or(0.0, |s| s.max_sinkage);
        0.5 * self.treads[2..].iter().map(of).sum::<f64>()
    }

    fn hung(&self) -> Result<f64> {
        let tool = self.world.scene.body_pose(self.tool)?.position;
        let tractor = self.tractor.pose(&self.world);
        Ok(tractor.inverse_transform_point(tool).y)
    }

    /// The lift only holds the tool up: it lets go where it would have to push it down.
    fn set_lift(&mut self, h: f64, depth: f64) -> Result<()> {
        let more = -h * 4.0 * (depth - self.depth());
        let wanted = self.drive - depth - self.raised;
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
        scene.set_joint_motor(self.lift, JointAxis::LinX, motor)?;
        Ok(())
    }

    /// Keeps the tractor in the middle of the field: the soil also pushes the plough sideways.
    fn steer(&self) -> f64 {
        let pose = self.tractor.pose(&self.world);
        let heading = pose.rotation * Vec3::X;
        let yaw = (-heading.z).atan2(heading.x);
        (0.5 * pose.position.z - 1.5 * yaw).clamp(-0.4, 0.4)
    }

    fn near(&self) -> Result<Vec<Disturber>> {
        let pose = self.world.scene.body_pose(self.tool)?;
        let velocity = self.world.scene.body_velocity(self.tool)?.linear;
        let float = |v: Vec3| v.to_array().map(|x| x as f32);
        let of = |[low, high]: &[Vec3; 2]| {
            let corners = (0..8).map(|n| {
                let pick = |a: usize| if n >> a & 1 == 0 { low[a] } else { high[a] };
                pose.transform_point(Vec3::new(pick(0), pick(1), pick(2)))
            });
            let (min, max) = corners.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| {
                (a.min(p), b.max(p))
            });
            Disturber {
                min: float(min),
                max: float(max),
                velocity: float(velocity),
                load: 0.0,
                load_rate: 0.0,
            }
        };
        Ok(self.boxes.iter().map(of).collect())
    }

    fn book(&mut self) {
        let now = self.worked.total(self.soil.field());
        self.off = self.off.max(now.abs_diff(self.total));
    }

    /// Moves everything on by `dt` with the tool held at the depth that `wanted` gives for the way
    /// driven so far.
    pub fn advance(&mut self, dt: f64, wanted: impl Fn(f64) -> f64) -> Result<()> {
        let mut spent = Spent::default();
        let mut lap = Instant::now();
        let mut tick = |sum: &mut f64| {
            let now = Instant::now();
            *sum += (now - lap).as_secs_f64();
            lap = now;
        };
        let near = self.near()?;
        self.worked
            .wake(self.soil.field_mut(), &mut self.sand.world, &near)?;
        tick(&mut spent.waking);
        let rounds = (dt * exchanges()).round().max(1.0);
        let h = dt / rounds;
        let steps = (h * steps()).round().max(1.0);
        self.push = Vec3::ZERO;
        let (mut rigid, mut wheels) = (0.0, 0.0);
        let mut shaft = 0.0;
        for _ in 0..rounds as usize {
            self.set_lift(h, wanted(self.axle() - START))?;
            let steer = self.steer();
            let (vehicle, soil) = (&mut self.tractor.vehicle, &mut self.soil);
            let input = VehicleInput {
                throttle: 1.0,
                steer,
                pto: self.pto,
                ..Default::default()
            };
            self.coupling
                .step_with(&mut self.world, &mut self.sand.world, h, |world, h| {
                    let start = Instant::now();
                    for _ in 0..steps as usize {
                        let h = h / steps;
                        vehicle.apply(world, input, h)?;
                        world.step_with_forces(
                            h,
                            |_, _| false,
                            |scene, state, h, wrenches| {
                                let at = Instant::now();
                                soil.apply(scene, state, h, wrenches)?;
                                wheels += at.elapsed().as_secs_f64();
                                vehicle.drive(state, h, wrenches)?;
                                if let Some(first) = vehicle.pto_line().and_then(|l| l.first()) {
                                    shaft += h * first.torque[0] * first.speed[0];
                                }
                                Ok(())
                            },
                        )?;
                    }
                    rigid += start.elapsed().as_secs_f64();
                    Ok(())
                })?;
            for n in 0..self.coupling.links().len() {
                self.push += self.coupling.load(n).unwrap_or_default().force / rounds;
            }
            let power = train(&self.tractor)?;
            self.picture.angle += h * power.state.engine_speed;
            let gears = power.driveline.gearbox.final_drive;
            self.turned += h * self.tractor.vehicle.readout()[2].spin * gears;
        }
        tick(&mut spent.grains);
        spent.grains -= rigid;
        (spent.tractor, spent.wheels) = (rigid - wheels, wheels);
        self.shaft += shaft;
        self.time += dt;
        let near = self.near()?;
        self.worked.rest(
            self.soil.field_mut(),
            &mut self.sand.world,
            &near,
            dt as f32,
        )?;
        tick(&mut spent.resting);
        self.measured(dt, &mut spent)?;
        self.spent.push((self.time, dt, spent));
        self.book();
        Ok(())
    }

    /// Wall time of the last steps for each simulated second. A film takes it from `LIVE_TIMES`, a
    /// file that the same scene wrote to `LIVE_WRITE` in a run without pictures: drawing and
    /// packing the film keep card and processor busy meanwhile.
    fn measured(&mut self, dt: f64, spent: &mut Spent) -> Result<()> {
        if let Some(path) = std::env::var_os("LIVE_WRITE") {
            use std::io::Write;
            let first = self.spent.is_empty();
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(!first)
                .write(true)
                .truncate(first)
                .open(path)?;
            writeln!(file, "{}", spent.all() / dt)?;
        }
        if let Some(path) = std::env::var_os("LIVE_TIMES") {
            if self.times.is_empty() {
                let lines = std::fs::read_to_string(path)?;
                self.times = lines.lines().filter_map(|l| l.parse().ok()).collect();
            }
            let time = self.times.get(self.spent.len());
            let all = dt * time.ok_or("LIVE_TIMES is shorter than the film")?;
            *spent = Spent {
                grains: all,
                ..Spent::default()
            };
        }
        Ok(())
    }

    /// Wall time for each simulated second over the last `back` seconds.
    pub fn factor(&self, back: f64) -> f64 {
        let last = self.spent.iter().filter(|s| s.0 > self.time - back);
        let (time, all) = last.fold((0.0, 0.0), |(t, w), s| (t + s.1, w + s.2.all()));
        all / f64::max(time, 1e-9)
    }

    /// Prints what each part took over the last `back` seconds.
    pub fn tell(&self, back: f64) {
        let last = || self.spent.iter().filter(|s| s.0 > self.time - back);
        let time: f64 = last().map(|s| s.1).sum();
        let of = |part: fn(&Spent) -> f64| 1e3 * last().map(|s| part(&s.2)).sum::<f64>() / time;
        eprintln!(
            "t {:5.2}: {:4.0} ms a second: tractor {:.0}, wheels {:.0}, waking {:.0}, grains {:.0}, resting {:.0}; {} grains, pull {:.1} kN, up {:.1} kN, {:.1} cm deep, treads {:.1} cm, slip {:.0} %, {:.2} m/s, {:.0} rpm, {:.2} m aside",
            self.time,
            of(Spent::all),
            of(|s| s.tractor),
            of(|s| s.wheels),
            of(|s| s.waking),
            of(|s| s.grains),
            of(|s| s.resting),
            self.sand.world.particle_count(),
            -1e-3 * self.push.x,
            1e-3 * self.push.y,
            100.0 * self.depth(),
            100.0 * self.sunk(),
            100.0 * self.slip(),
            self.speed(),
            train(&self.tractor)
                .map_or(0.0, |t| t.state.engine_speed * 60.0 / std::f64::consts::TAU),
            self.tractor.pose(&self.world).position.z,
        );
    }

    /// The soil at rest as one surface through the tops of its columns. Under the grains it runs on
    /// a little lower, so that there is no gap.
    fn draw_ground(&self, canvas: &mut Canvas) {
        let field = self.soil.field();
        let [nx, nz] = COLUMNS;
        let here = self.axle();
        // Height of every column, whether it is grains, and how much was done to it.
        let of = |i: usize, k: usize| {
            let c = field.column(i, k).unwrap_or(Column(0));
            let [x, z] = field.position(c);
            let y = field.surface(c);
            let moved = ((y - field.given(c)).abs() / 0.03).clamp(0.0, 1.0);
            let worked = if field.crumbled(c) > 0 { 1.0 } else { moved };
            (y, self.worked.is_awake(x, z), worked)
        };
        let all: Vec<(f64, bool, f64)> = (0..nx * nz).map(|n| of(n % nx, n / nx)).collect();
        for k in 0..nz - 1 {
            for i in 0..nx - 1 {
                let corners = [[i, k], [i + 1, k], [i + 1, k + 1], [i, k + 1]];
                let at = corners.map(|[i, k]| all[k * nx + i]);
                let still = at.iter().filter(|a| !a.1).count();
                if still == 0 {
                    continue;
                }
                let mean = at.iter().filter(|a| !a.1).map(|a| a.0).sum::<f64>() / still as f64;
                let high = at.map(|a| if a.1 { mean - 0.03 } else { a.0 });
                let worked = at.map(|a| if a.1 { 1.0 } else { a.2 });
                // Near the tractor every piece is split and roughened by a few millimetres.
                let x = (i as f64 + 1.0) * WIDE;
                let parts = if (x - here + 1.0).abs() < 7.0 { 3 } else { 1 };
                let point = |a: usize, b: usize| {
                    let (u, v) = (a as f64 / parts as f64, b as f64 / parts as f64);
                    let mix = |q: [f64; 4]| {
                        (1.0 - v) * ((1.0 - u) * q[0] + u * q[1])
                            + v * ((1.0 - u) * q[3] + u * q[2])
                    };
                    let (m, n) = ((i * parts + a) as i64, (k * parts + b) as i64);
                    let done = mix(worked);
                    let inner = if parts == 1 { 0.0 } else { chance(m, n) - 0.5 };
                    let y = mix(high) + inner * (0.004 + 0.008 * done);
                    let side = (k as f64 + 0.5 + v) * WIDE - 0.5 * nz as f64 * WIDE;
                    (Vec3::new((i as f64 + 0.5 + u) * WIDE, y, side), done)
                };
                for b in 0..parts {
                    for a in 0..parts {
                        let q = [
                            point(a, b),
                            point(a + 1, b),
                            point(a + 1, b + 1),
                            point(a, b + 1),
                        ];
                        let done = q.iter().map(|p| p.1).sum::<f64>() / 4.0;
                        let (m, n) = ((i * parts + a) as i64, (k * parts + b) as i64);
                        let colour = palette::mix(DRY, TURNED, done);
                        let colour =
                            palette::mix(colour, palette::GRAPHITE, 0.10 * chance(m + 7, n + 3));
                        let q = q.map(|p| p.0);
                        canvas.quad(q, q[0] - Vec3::Y, colour);
                    }
                }
            }
        }
    }

    /// The field with `grains` in it.
    pub fn draw_field(&self, canvas: &mut Canvas, grains: &[Particle]) {
        let (wall, half) = (0.05, 0.5 * COLUMNS[1] as f64 * WIDE);
        let (long, high) = (0.5 * length(), 0.5 * SURFACE);
        for (at, size) in [
            ([-wall, high, 0.0], [wall, high, half]),
            ([length() + wall, high, 0.0], [wall, high, half]),
            ([long, high, -half - wall], [long + 2.0 * wall, high, wall]),
            ([long, high, half + wall], [long + 2.0 * wall, high, wall]),
        ] {
            let pose = Transform::from_translation(Vec3::from(at));
            canvas.cuboid(pose, Vec3::from(size), palette::SKY);
        }
        let low = Vec3::new(long, 0.5 * self.floor, 0.0);
        canvas.cuboid(
            Transform::from_translation(low),
            Vec3::new(long, 0.5 * self.floor - 0.004, half),
            TURNED,
        );
        self.draw_ground(canvas);
        let view = GrainView {
            colors: &LIVE,
            hidden: &[[0, 0], [0, 1], [1, 0], [2, 0], [2, 1]],
            ..Default::default()
        };
        self.sand.draw_as(grains, canvas, view);
    }

    pub fn draw_tractor(&self, canvas: &mut Canvas, eye: Vec3) -> Result<()> {
        let pose = self.tractor.pose(&self.world);
        let spec = &self.tractor.spec;
        let base = Vec3::new(spec.com_ahead, spec.com_height, 0.0);
        let size = 0.5 * (0.5 * self.ballast / 7800.0 / 0.7).sqrt();
        let at = Vec3::new(3.52 + size, 0.72, 0.0) - base;
        let at = Transform::new(pose.transform_point(at), pose.rotation);
        canvas.cuboid(at, Vec3::new(size, size, 0.35), palette::VIOLET);
        let look = Look {
            world: &self.world,
            tractor: &self.tractor,
            turned: self.turned,
            eye,
            phases: [0.05, 0.21, 0.13, 0.29],
            engine: Some((&self.drawn, &self.picture)),
        };
        look.draw(canvas)
    }

    pub fn finite(&self) -> bool {
        self.sand.finite() && self.depth().is_finite()
    }
}
