use super::diesel_pto::engine;
use super::sound::{self, Track};
use super::tractor_slim_look::{self, TractorLook};
use crate::harness::car::{self, Machine, MachineSpec};
use crate::harness::follow::Film;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::trees::big_tree_model::{BEECH, TreeShape};
use crate::trees::big_tree_sim::{G, TreeSim};
use crate::vehicles::tractor_pull::{tractor_driveline, tractor_spec};
use molla_combustion::Tally;
use molla_solvers::cord_net::{Anchor, CordContact, CordMaterial, CordNet};
use molla_solvers::strands::{Bond, ExplicitConfig, Relaxation};
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{
    BrushTire, Clutch, Coupling, DiffNode, Differential, Driveline, EngineRun, Gear, Gearbox,
    Output, Powershift, TireModel,
};
use std::cell::RefCell;
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "tractor_tree_slim",
    about: "A diesel tractor in its crawler gear pulls a tree over with a rope until the trunk breaks.",
    look_for: "the slack rope is dragged along, tightens and rises; the engine works harder, the tyres begin to slip and the trunk bends; its first fibres tear, then it splinters, the crown comes down and the freed tractor jumps ahead with the rope whipping behind it. Engine, gears, tyres, rope and every strand of the wood are simulated and pull on each other. Assumed are the grip of the tyres, 0.85, and the ballast of 2.4 t on wheels and nose; the rope passes through the fallen crown. The yellow points of the splinters are only drawn.",
    view: View::Fixed(WHOLE),
    seconds: 18.0,
    limits: Limits {
        budget: 3000.0,
        build_budget: 1800.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const SHAPE: TreeShape = TreeShape {
    strands: 245,
    pitch: 0.018,
    cell: 0.077,
    bole: 4.6,
    crown: 5.4,
    flare: [0.45, 0.5],
    taper: 0.0,
    side: [0.28, 0.46],
    spread: 0.9,
    collar: 0.5,
    turn: [4.0, 8.0, 3.0],
    shoots: 9.0,
    burden: 0.0,
    seed: 5,
    lean: 0.0,
    cut: None,
};
/// Height of the rope on the stem (m).
const LOOP: f64 = 4.0;

/// Polyester rope of 28 mm: length (m), pieces, stretch of 5 % under 42 kN.
const ROPE: f64 = 16.0;
const PIECES: usize = 80;
const THICK: f64 = 0.014;
const POLYESTER: CordMaterial = CordMaterial {
    stiffness: 8.3e5,
    damping: 170.0,
    density: 0.56,
};
/// Rope that lies slack between tractor and tree at the start (m).
const SLACK: f64 = 1.1;

/// Ballast (kg): plates on the nose, and discs and water in the rear wheels.
const NOSE: f64 = 900.0;
const DISCS: f64 = 1500.0;
/// Rolling resistance on concrete over the load: Zoz and Grisso, Traction and Tractor
/// Performance, ASAE 2003.
const ROLLING: f64 = 0.02;
const GRIP: f64 = 0.85;
/// Hitch from the point on the ground below the rear axle.
const HITCH: Vec3 = Vec3::new(-1.0, 0.55, 0.0);
/// Turns of the engine for one turn of the rear wheels, without the final drive.
const CRAWLER: f64 = 200.0 / 18.0;

/// Longest step between rope, tractor and tree (s).
const STEP: f64 = 5.0e-4;
/// Until the driver drives off, and from the break to the brake (s).
const WAIT: f64 = 0.8;
const NOTICE: f64 = 1.0;
/// Torn strands that count as the first tear, and as the start of the break.
const FIRST: usize = 3;
const RUNNING: usize = 12;
/// Slow motion from there on, and how long it lasts (s).
const SLOW: f64 = 10.0;
const SLOWED: f64 = 0.55;
/// First tear by hand: pull of the rope (kN) and stress in the outer fibres (MPa).
const EXPECTED: [f64; 2] = [41.5, 44.5];

const WHOLE: crate::render::draw::Camera = camera([8.3, 4.3, 0.0], 31.0, 0.12, 0.10);

fn tyre(radius: f64, load: f64) -> Arc<dyn TireModel> {
    let brush = BrushTire::from_slip_stiffness(radius, load, 0.12 * radius, 10.0, 8.0, GRIP);
    Arc::new(BrushTire {
        rolling_resistance: ROLLING,
        ..brush
    })
}

fn spec() -> MachineSpec {
    let bare = tractor_spec();
    MachineSpec {
        chassis_mass: bare.chassis_mass + NOSE + DISCS,
        com_ahead: 1.45,
        com_height: 1.1,
        radius: 0.85,
        front_radius: Some(0.65),
        tyre,
        brake_torque: 8000.0,
        ..bare
    }
}

fn driveline() -> Result<Driveline> {
    let axle = |l, r| Box::new(DiffNode::axle(Differential::Locked, l, r));
    Ok(Driveline {
        engine: engine()?.into(),
        coupling: Coupling::Powershift(Powershift {
            clutch: Clutch {
                stiffness: 400.0,
                capacity: 900.0,
                engage: [90.0, 130.0],
            },
            hold: 0.7,
            swap: 0.15,
            patience: 1.0,
        }),
        gearbox: Gearbox {
            forward: vec![CRAWLER],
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

/// Work since the start (J).
#[derive(Clone, Copy, Default)]
struct Passed {
    crank: f64,
    wheels: f64,
    rolling: f64,
    slip: f64,
    /// Given back by the springs and dampers of the tyres.
    bounce: f64,
    /// Put into the rope at the hitch, and taken from it by the tree.
    hitch: f64,
    tree: f64,
}

struct TractorTree {
    world: RigidWorld,
    tractor: Machine,
    sim: TreeSim,
    rope: CordNet,
    /// Cells under the loop of the rope, the middle of the loop and its speed.
    loop_cells: Vec<usize>,
    hold: Vec3,
    hold_speed: Vec3,
    time: f64,
    turned: f64,
    sound: Track,
    begun: Tally,
    stored: f64,
    motion: f64,
    /// Height energy of the tree at the start, and the largest part of the work of the rope that
    /// is found in its motion and height.
    stand: f64,
    found: f64,
    passed: Passed,
    /// Pull of the rope (N) and pull and stress at the first tear (N, Pa).
    pull: f64,
    peak: f64,
    tear: Option<[f64; 2]>,
    began: Option<f64>,
    /// Work of the wheels and its parts when the driver brakes (J).
    balance: Option<[f64; 2]>,
    power: f64,
    slip: f64,
    most_slip: f64,
    /// Fastest of the tractor before and after the break (m/s).
    speeds: [f64; 2],
    /// Largest difference of the pulls at both ends from what the mass of the rope takes (N).
    unequal: f64,
    /// Momentum of the tractor along the road less the impulses of the ground and the rope (N s).
    push: f64,
    whole: usize,
    overlap: f64,
    film: RefCell<(Film, f64)>,
    clock: f64,
    /// Seconds of film, pull (kN), power (kW), slip (%), strands whole.
    log: Vec<[f64; 5]>,
}

/// Nodes from the hitch along the ground and up to the loop.
fn laid(hitch: Vec3, hold: Vec3) -> Vec<Vec3> {
    let low = Vec3::Y * (THICK + 1e-3);
    let foot = |x: f64| Vec3::new(x, 0.0, 0.0) + low;
    let length = |x: f64| {
        let end = foot(hitch.x - 0.8);
        hitch.distance(end) + end.distance(foot(x)) + foot(x).distance(hold)
    };
    let (mut near, mut far) = (hold.x, hitch.x - 0.8);
    for _ in 0..60 {
        let x = 0.5 * (near + far);
        if length(x) > ROPE {
            near = x;
        } else {
            far = x;
        }
    }
    let line = [hitch, foot(hitch.x - 0.8), foot(near), hold];
    (1..PIECES)
        .map(|i| {
            let mut left = ROPE * i as f64 / PIECES as f64;
            for w in line.windows(2) {
                let l = w[0].distance(w[1]);
                if left <= l {
                    return w[0].lerp(w[1], left / l);
                }
                left -= l;
            }
            hold
        })
        .collect()
}

fn build() -> Result<Box<dyn Scene>> {
    let config = ExplicitConfig {
        gravity: Vec3::new(0.0, -G, 0.0),
        relaxation: Relaxation {
            ratio: 0.12,
            time: 0.05,
        },
        ..Default::default()
    };
    let mut sim = TreeSim::new(SHAPE.grow(BEECH)?, config)?;
    sim.show_pull = true;
    sim.settle(1.6, 0.2, &|_, _| Vec3::ZERO)?;
    sim.whole(0)?;
    let near =
        |i: &usize| (sim.tree.model.fibers()[*i].rest.position.y - LOOP).abs() < 0.5 * SHAPE.cell;
    let loop_cells: Vec<usize> = (0..sim.tree.model.fibers().len()).filter(near).collect();

    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(100.0, 0.0, 100.0), 1.0, None)?;
    let away = ((ROPE - SLACK).powi(2) - (LOOP - HITCH.y).powi(2)).sqrt();
    let mut tractor = car::build(&mut world, spec(), Vec3::X * (away - HITCH.x))?;
    tractor.vehicle = tractor
        .vehicle
        .clone()
        .with_driveline(driveline()?, Gear::Neutral, false)?;
    tractor.settle(&mut world, 0.5)?;

    let mut rope = CordNet::new(CordContact {
        stiffness: 2.0e5,
        damping_ratio: 0.5,
        friction: 0.6,
        slip_speed: 1e-3,
    });
    rope.gravity = Vec3::NEG_Y * G;
    rope.floor = Some(0.0);
    let piece = ROPE / PIECES as f64;
    let mut scene = TractorTree {
        world,
        tractor,
        sim,
        rope,
        loop_cells,
        hold: Vec3::ZERO,
        hold_speed: Vec3::ZERO,
        time: 0.0,
        turned: 0.0,
        sound: Track::default(),
        begun: Tally::default(),
        stored: 0.0,
        motion: 0.0,
        stand: 0.0,
        found: 0.0,
        passed: Passed::default(),
        pull: 0.0,
        peak: 0.0,
        tear: None,
        began: None,
        balance: None,
        power: 0.0,
        slip: 0.0,
        most_slip: 0.0,
        speeds: [0.0; 2],
        unequal: 0.0,
        push: 0.0,
        whole: SHAPE.strands,
        overlap: 0.0,
        film: RefCell::default(),
        clock: 0.0,
        log: Vec::new(),
    };
    scene.follow_loop();
    let hitch = scene.hitch();
    for (i, at) in laid(hitch, scene.hold).into_iter().enumerate() {
        scene.rope.add_node(at, Vec3::ZERO, 0.0, THICK, false)?;
        if i > 0 {
            scene.rope.add_cord(i - 1, i, piece, POLYESTER)?;
        }
    }
    let fixed = |at| Anchor::Point(at, Vec3::ZERO);
    scene.rope.add_tie(0, fixed(hitch), piece, POLYESTER)?;
    scene
        .rope
        .add_tie(PIECES - 2, fixed(scene.hold), piece, POLYESTER)?;
    // The rope comes to rest on the ground before the film.
    let substeps = scene.rope.substeps_for(STEP);
    for k in 0..6000 {
        scene.rope.step(&mut scene.world, STEP, substeps)?;
        if k % 200 == 199 {
            for i in 0..PIECES - 1 {
                let stop = scene.rope.velocities()[i] * -scene.rope.masses()[i];
                scene.rope.kick(i, stop)?;
            }
        }
    }
    let chassis = scene.tractor.chassis;
    let local = scene
        .tractor
        .pose(&scene.world)
        .inverse_transform_point(hitch);
    scene.rope.set_anchor(0, Anchor::Body(chassis, local))?;
    if let Some(p) = &mut scene.tractor.vehicle.powertrain {
        p.state.engine_speed = molla_combustion::CombustionEngine::from_rpm(800.0);
        if let EngineRun::Cylinders(gas) = &mut p.state.engine {
            gas.record = Some(Vec::new());
        }
    }
    let gas = tractor_slim_look::gas(&scene.tractor)?;
    (scene.begun, scene.stored) = (gas.tally, gas.stored());
    scene.motion = scene.moving()?;
    scene.stand = scene.tree_energy()[1];
    scene.push = scene.momentum()?;
    Ok(Box::new(scene))
}

impl TractorTree {
    fn hitch(&self) -> Vec3 {
        let machine = &self.tractor.spec;
        let base = Vec3::new(machine.com_ahead, machine.com_height, 0.0);
        self.tractor.pose(&self.world).transform_point(HITCH - base)
    }

    fn follow_loop(&mut self) {
        let n = self.loop_cells.len() as f64;
        let motions = &self.sim.state.motions;
        let mean =
            |f: &dyn Fn(usize) -> Vec3| self.loop_cells.iter().map(|&i| f(i)).sum::<Vec3>() / n;
        self.hold = mean(&|i| motions[i].pose.position);
        self.hold_speed = mean(&|i| motions[i].linear_velocity);
    }

    fn bodies(&self) -> impl Iterator<Item = BodyHandle> + '_ {
        let wheels = self.tractor.vehicle.wheels.iter().map(|w| w.body);
        let knuckles = self.tractor.knuckles.iter().copied();
        std::iter::once(self.tractor.chassis)
            .chain(knuckles)
            .chain(wheels)
    }

    /// Energy of the tractor in its motion and height (J).
    fn moving(&self) -> Result<f64> {
        let bodies: Vec<BodyHandle> = self.bodies().collect();
        rigid::energy(&self.world, &bodies)
    }

    /// Momentum of the tractor along the road (N s).
    fn momentum(&self) -> Result<f64> {
        self.bodies()
            .map(|b| {
                let mass = self.world.scene.body_mass_properties(b)?.mass;
                Ok(mass * self.world.scene.body_velocity(b)?.linear.x)
            })
            .sum()
    }

    /// Energy of the motion and of the height of the tree (J).
    fn tree_energy(&self) -> [f64; 2] {
        let cells = self.sim.tree.model.fibers();
        let mut sum = [0.0; 2];
        for (cell, m) in cells.iter().zip(&self.sim.state.motions) {
            let spin = m.pose.rotation.conjugate() * m.angular_velocity;
            let turning = 0.5 * spin.dot(cell.mass.inertia * spin);
            sum[0] += 0.5 * cell.mass.mass * m.linear_velocity.length_squared() + turning;
            sum[1] += G * cell.mass.mass * m.pose.position.y;
        }
        sum
    }

    /// Strain energy in the bonds of the tree (J).
    fn strain(&self) -> f64 {
        let motions = &self.sim.state.motions;
        let bonds = self.sim.tree.model.bonds().iter();
        let half = |x: Vec3, soft: Vec3| 0.5 * (x * x / soft).element_sum();
        let one = |(bond, &damage): (&Bond, &f64)| {
            let [p, q] = bond.fibers.map(|i| motions[i as usize].pose);
            let back = p.rotation.conjugate();
            let gap =
                back * (q.transform_point(bond.anchors[1]) - p.transform_point(bond.anchors[0]));
            let turn = (back * q.rotation * bond.rest_rotation.conjugate()).to_scaled_axis();
            (1.0 - damage).max(0.0)
                * (half(gap - bond.rest_offset, bond.material.translation)
                    + half(turn, bond.material.rotation))
        };
        bonds.zip(&self.sim.state.damage).map(one).sum()
    }

    /// Mean, spread, lowest and highest place of the torn joints along the strands below the
    /// rope, in the standing tree (m).
    fn tears(&self) -> [f64; 4] {
        let cells = self.sim.tree.model.fibers();
        let mut first = 0;
        let mut at = Vec::new();
        for ids in &self.sim.tree.strands {
            for (w, &d) in ids.windows(2).zip(&self.sim.state.damage[first..]) {
                let y = cells[w[0] as usize].rest.position.y;
                if d >= 1.0 && y < LOOP {
                    at.push(y);
                }
            }
            first += ids.len() - 1;
        }
        let n = at.len().max(1) as f64;
        let mean = at.iter().sum::<f64>() / n;
        let spread = (at.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / n).sqrt();
        let low = at.iter().copied().fold(f64::INFINITY, f64::min);
        [mean, spread, low, at.iter().copied().fold(0.0, f64::max)]
    }

    fn engine_speed(&self) -> f64 {
        tractor_slim_look::train(&self.tractor).map_or(0.0, |p| p.state.engine_speed)
    }

    fn speed(&self) -> f64 {
        self.tractor.velocity(&self.world).linear.x
    }

    /// The trunk is broken through and the driver has seen it.
    fn done(&self) -> bool {
        self.began.is_some_and(|t| self.time > t + SLOWED + NOTICE)
    }

    /// What the driver does: off in the crawler gear at full throttle, and a stop after the break.
    fn driver(&mut self) -> VehicleInput {
        let drives = self.time > WAIT && !self.done();
        if let Some(p) = &mut self.tractor.vehicle.powertrain {
            p.state.gear = if drives {
                Gear::Forward(1)
            } else {
                Gear::Neutral
            };
        }
        VehicleInput {
            throttle: if drives { 1.0 } else { 0.0 },
            brake: if drives { 0.0 } else { 1.0 },
            ..Default::default()
        }
    }

    /// Slip, rolling, pull on the rope and motion since the start (J).
    fn parts(&self) -> Result<f64> {
        let p = self.passed;
        Ok(p.slip + p.rolling + p.hitch + self.moving()? - self.motion - p.bounce)
    }

    /// Work of the wheels on the ground, split into slip and rolling.
    fn account(&mut self, h: f64) -> Result<()> {
        let readout = self.tractor.vehicle.readout();
        for (i, wheel) in self.tractor.vehicle.wheels.iter().enumerate() {
            let hub = self.world.scene.body_pose(wheel.body)?.position;
            let twist = self.world.scene.body_velocity(wheel.body)?;
            let spin = -twist.angular.z;
            self.passed.wheels += h * readout[i].drive_torque * readout[i].spin;
            // Each force acted where the hub was then, not where it is after the step.
            let mut left = h;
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
                self.passed.bounce += s.dt * (o.force - grip).dot(twist.linear);
                self.push += s.dt * o.force.x;
                left -= s.dt;
            }
        }
        if self.speed() > 0.05 {
            self.slip = readout.iter().map(|w| w.slip_ratio).sum::<f64>() / 4.0;
        }
        Ok(())
    }

    /// Outer-fibre stress of the full round section at `height` under the rope and the crown.
    fn bending_stress(&self, height: f64, load: Vec3) -> f64 {
        let mut centre = Vec3::ZERO;
        let mut count = 0.0;
        let mut moment = Vec3::ZERO;
        let cells = self.sim.tree.model.fibers();
        for (cell, motion) in cells.iter().zip(&self.sim.state.motions) {
            if (cell.rest.position.y - height).abs() < 0.5 * SHAPE.cell {
                centre += motion.pose.position;
                count += 1.0;
            }
        }
        centre /= count;
        for (cell, motion) in cells.iter().zip(&self.sim.state.motions) {
            if cell.rest.position.y > height {
                moment += (motion.pose.position - centre).cross(-Vec3::Y * (G * cell.mass.mass));
            }
        }
        moment += (self.hold - centre).cross(load);
        let radius = SHAPE.stem_radius(height);
        4.0 * moment.with_y(0.0).length() / (PI * radius.powi(3))
    }

    /// One step of rope, tractor and tree under the forces they had on each other in it.
    fn advance(&mut self, h: f64) -> Result<()> {
        self.follow_loop();
        self.rope
            .set_anchor(1, Anchor::Point(self.hold, self.hold_speed))?;
        if self.balance.is_none() && self.done() {
            self.balance = Some([self.parts()?, self.passed.wheels]);
        }
        let input = self.driver();
        self.tractor.vehicle.apply(&mut self.world, input, h)?;
        let before = [self.rope.momentum().linear, self.hitch()];
        let substeps = self.rope.substeps_for(h);
        self.rope.step(&mut self.world, h, substeps)?;
        let [back, front] = [self.rope.ties()[0].load, self.rope.ties()[1].load];
        let taken =
            self.rope.gravity * self.rope.mass() - (self.rope.momentum().linear - before[0]) / h;
        self.unequal = self.unequal.max((back + front - taken).length());
        let (vehicle, crank) = (&mut self.tractor.vehicle, &mut self.passed.crank);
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
                    *crank += h * p.state.engine_torque * middle;
                }
                Ok(())
            },
        )?;
        self.push += h * back.x;
        self.passed.hitch -= back.dot(self.hitch() - before[1]);
        self.passed.tree += h * front.dot(self.hold_speed);
        self.account(h)?;
        let share = front / self.loop_cells.len() as f64;
        let mut pushes = vec![Vec3::ZERO; self.sim.tree.model.fibers().len()];
        for &i in &self.loop_cells {
            pushes[i] = share;
        }
        self.sim.step(h, &|_, _| Vec3::ZERO, &|i, _| pushes[i])?;
        self.pull = back.length();
        self.peak = self.peak.max(self.pull);
        self.most_slip = self.most_slip.max(self.slip);
        let after = usize::from(self.began.is_some());
        self.speeds[after] = self.speeds[after].max(self.speed());
        self.turned += h * self.tractor.vehicle.readout()[2].spin * 18.0;
        self.time += h;
        let torn = self.sim.torn_strands();
        self.whole = SHAPE.strands - torn;
        if self.tear.is_none() && torn >= FIRST {
            let height = self.sim.mean_break_height();
            self.tear = Some([front.length(), self.bending_stress(height, front)]);
        }
        if self.began.is_none() && torn >= RUNNING {
            self.began = Some(self.time);
        }
        Ok(())
    }

    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        let curves: [(&str, f64, &[f64], Color32); 4] = [
            (
                "pull of the rope, kN",
                80.0,
                &[0.0, 40.0, 80.0],
                palette::AMBER,
            ),
            (
                "power of the engine, kW",
                80.0,
                &[0.0, 40.0, 80.0],
                palette::CORAL,
            ),
            (
                "slip of the tyres, %",
                60.0,
                &[0.0, 30.0, 60.0],
                palette::TEAL,
            ),
            (
                "strands of the trunk still whole",
                250.0,
                &[0.0, 125.0, 250.0],
                palette::LIME,
            ),
        ];
        for (k, (name, top, ticks, colour)) in curves.into_iter().enumerate() {
            let area = Area(92, 64 + 216 * k, 790, 136);
            let axes = Axes {
                x: (0.0, SPEC.seconds),
                y: (0.0, top),
                x_ticks: &[0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0],
                y_ticks: ticks,
            };
            let map = sheet.axes(area, &axes);
            let line = self.log.iter().map(|p| (p[0], p[k + 1].clamp(0.0, top)));
            sheet.curve(area, &map, line, 3.0, colour);
            if let Some(p) = self.log.last() {
                let at = map(p[0], p[k + 1].clamp(0.0, top));
                sheet.line(area, at, at, 12.0, tone::INK);
            }
            sheet.text(area.0, area.1 - 32, name, tone::INK);
        }
        sheet.text(700, 908, "seconds of film", tone::INK);
        sheet.into_panel("Tractor against tree")
    }

    fn draw_rope(&self, canvas: &mut Canvas) {
        let motions = &self.sim.state.motions;
        let (mut up, mut side) = (Vec3::ZERO, Vec3::ZERO);
        for &i in &self.loop_cells {
            up += motions[i].pose.rotation * Vec3::Z;
            let rest = self.sim.tree.model.fibers()[i].rest.position;
            side += (motions[i].pose.position - self.hold) * rest.x;
        }
        let up = up.normalize_or(Vec3::Y);
        let side = (side - up * side.dot(up)).normalize_or(up.any_orthonormal_vector());
        let across = up.cross(side);
        let radius = SHAPE.stem_radius(LOOP) + THICK;
        for lift in [-0.03, 0.0, 0.03] {
            let ring: Vec<Vec3> = (0..=24)
                .map(|k| {
                    let (s, c) = (f64::from(k) * PI / 12.0).sin_cos();
                    self.hold + up * lift + (side * c + across * s) * radius
                })
                .collect();
            canvas.polyline(&ring, 1.6 * THICK, palette::AMBER);
        }
        let mut points = vec![self.hitch()];
        points.extend(self.rope.points());
        points.push(self.hold);
        canvas.polyline(&points, 1.6 * THICK, palette::AMBER);
    }

    /// The ballast: plates on the nose and discs in the rear wheels.
    fn draw_ballast(&self, canvas: &mut Canvas) -> Result<()> {
        let machine = &self.tractor.spec;
        let pose = self.tractor.pose(&self.world);
        let base = Vec3::new(machine.com_ahead, machine.com_height, 0.0);
        for k in -4..=4 {
            let at = pose.transform_point(Vec3::new(3.72, 0.80, 0.10 * f64::from(k)) - base);
            let half = Vec3::new(0.20, 0.24, 0.042);
            canvas.cuboid(Transform::new(at, pose.rotation), half, palette::VIOLET);
        }
        for wheel in &self.tractor.vehicle.wheels[2..] {
            let w = self.world.scene.body_pose(wheel.body)?;
            let end = w.rotation * Vec3::Z * (0.56 * machine.width);
            let disc = 0.40 * machine.radius;
            canvas.rod(
                w.position - end,
                w.position + end,
                disc,
                48,
                palette::VIOLET,
            );
        }
        let hitch = self.hitch();
        let front = pose.transform_point(Vec3::new(-0.6, 0.72, 0.0) - base);
        canvas.cylinder(hitch, front, 0.05, palette::SKY);
        canvas.ball(hitch, 0.07, palette::SKY);
        Ok(())
    }
}

impl Scene for TractorTree {
    fn slowdown(&self) -> f64 {
        match self.began {
            Some(t) if self.time < t + SLOWED => SLOW,
            _ => 1.0,
        }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        self.clock += dt * self.slowdown();
        let work = self.passed.crank;
        let rounds = (dt / STEP).ceil().max(1.0);
        for _ in 0..rounds as usize {
            self.advance(dt / rounds)?;
        }
        let blend = 1.0 - (-dt / 0.15).exp();
        self.power += blend * ((self.passed.crank - work) / dt - self.power);
        let rate = self.engine_speed() / (2.0 * TAU);
        if let Some(p) = &mut self.tractor.vehicle.powertrain
            && let EngineRun::Cylinders(gas) = &mut p.state.engine
        {
            self.sound.take(gas, rate * gas.chambers.len() as f64);
        }
        let [moves, height] = self.tree_energy();
        if self.began.is_some() {
            let gained = moves + height - self.stand;
            self.found = self.found.max(gained / self.passed.tree);
        }
        let pieces = self.sim.pieces();
        let stump = pieces.iter().find(|p| p.rooted);
        let upper = pieces.iter().find(|p| !p.rooted && p.mass > 100.0);
        if let (Some(stump), Some(upper)) = (stump, upper) {
            let deep = self.sim.overlap(&upper.cells, &stump.cells);
            self.overlap = self.overlap.max(deep);
        }
        if self.log.last().is_none_or(|p| self.clock > p[0] + 0.03) {
            self.log.push([
                self.clock,
                1e-3 * self.pull,
                1e-3 * self.power,
                100.0 * self.slip,
                self.whole as f64,
            ]);
        }
        if std::env::var_os("TREE_LOG").is_some() {
            eprintln!(
                "t {:.3} pull {:.2} kN speed {:.3} engine {:.0} rad/s slip {:.3} whole {} hold {:.3?} hitch {:.3?} passed {:.0?} tear {:.4?} unequal {:.1e} tree {:.0?} fastest {:.1} strain {:.0} torn at {:.2?}",
                self.time,
                1e-3 * self.pull,
                self.speed(),
                self.engine_speed(),
                self.slip,
                self.whole,
                self.hold.to_array(),
                self.hitch().to_array(),
                [
                    self.passed.crank,
                    self.passed.wheels,
                    self.passed.slip,
                    self.passed.rolling,
                    self.passed.hitch,
                    self.passed.tree
                ],
                self.tear,
                self.unequal,
                [moves, height - self.stand],
                self.sim.speeds()[0],
                self.strain(),
                self.tears(),
            );
        }
        Ok(())
    }

    fn sound(&self, frames: &[f64]) -> Vec<[f32; 2]> {
        sound::loud(self.sound.film(frames))
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.sim.draw(canvas);
        let (number, wanted) = match self.began {
            Some(t) if self.time < t + 0.35 => (1, camera([2.4, 3.4, 0.0], 13.0, 0.25, 0.06)),
            _ => (0, WHOLE),
        };
        let mut film = self.film.borrow_mut();
        let dt = self.clock - film.1;
        film.1 = self.clock;
        let view = film.0.step(number, wanted, dt);
        canvas.camera = Some(view);
        canvas.hero(|canvas| {
            self.draw_rope(canvas);
            let look = TractorLook {
                world: &self.world,
                tractor: &self.tractor,
                turned: self.turned,
                eye: Vec3::new(
                    view.yaw.sin() * view.pitch.cos(),
                    view.pitch.sin(),
                    view.yaw.cos() * view.pitch.cos(),
                ),
                phases: [0.05, 0.21, 0.13, 0.29],
            };
            look.draw(canvas).and(self.draw_ballast(canvas)).ok();
        });
        canvas.panel_with(|| self.plots());
        canvas.reserve([
            "pull 00.0 kN, slow motion x10",
            "tractor 0.00 m/s, engine 0000 rpm",
        ]);
        let slow = self.slowdown();
        let pace = if slow > 1.0 {
            format!("slow motion x{slow:.0}")
        } else {
            "real speed".into()
        };
        canvas.text(format!("pull {:4.1} kN, {pace}", 1e-3 * self.pull));
        canvas.text(format!(
            "tractor {:4.2} m/s, engine {:4.0} rpm",
            self.speed().max(0.0),
            self.engine_speed() * 60.0 / TAU
        ));
        canvas.text(format!(
            "strands whole {:3} of {}",
            self.whole, SHAPE.strands
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.sim.speeds()[0].is_finite(),
            energy: None,
            clearance: Some(self.sim.lowest()),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let percent = |a: f64, b: f64| 100.0 * (a / b - 1.0).abs();
        let (gas, kept) = tractor_slim_look::gas(&self.tractor)
            .map_or((Tally::default(), f64::NAN), |g| {
                (g.tally - self.begun, g.stored() - self.stored)
            });
        let burnt = gas.work + gas.exhaust - gas.intake + gas.leak + gas.pipe_wall + gas.wall;
        let [used, given] = self.balance.unwrap_or([f64::NAN; 2]);
        let left = self.momentum().map_or(f64::NAN, |now| now - self.push);
        let [pull, stress] = self.tear.unwrap_or([f64::NAN; 2]);
        let weight = self.tractor.spec.total_mass() * G;
        vec![
            Check::at_most(
                "gas: work + exhaust + walls + kept / fuel",
                percent(burnt + kept, gas.fuel),
                0.1,
                "%",
            ),
            Check::at_most(
                "slip + rolling + rope + motion / wheels, until the driver brakes",
                percent(used, given),
                1.0,
                "%",
            ),
            Check::at_most(
                "pulls at both ends less what the mass of the rope takes",
                self.unequal,
                0.1,
                "N",
            ),
            Check::at_most(
                "momentum of the tractor less all impulses, of 8 t at 1 m/s",
                100.0 * left.abs() / 8000.0,
                1.0,
                "%",
            ),
            Check::within(
                "pull at the first tear, less the 41.5 kN by hand",
                1e-3 * pull - EXPECTED[0],
                0.15 * EXPECTED[0],
                "kN",
            ),
            Check::within(
                "stress at the first tear, less the 44.5 MPa by hand",
                1e-6 * stress - EXPECTED[1],
                0.15 * EXPECTED[1],
                "MPa",
            ),
            Check::at_least("largest pull", 1e-3 * self.peak, 30.0, "kN"),
            Check::at_most(
                "largest pull / grip of the tyres and the jerk of 0.9 m/s",
                self.peak / (GRIP * weight + 18.0e3),
                1.0,
                "",
            ),
            Check::at_least(
                "jump: speed after / before the break",
                self.speeds[1] / self.speeds[0],
                1.0,
                "",
            ),
            Check::at_least(
                "strands torn",
                100.0 * (1.0 - self.whole as f64 / SHAPE.strands as f64),
                90.0,
                "%",
            ),
            Check::at_most(
                "overlap of trunk and stump",
                1e3 * self.overlap,
                1e3 * 0.25 * SHAPE.pitch,
                "mm",
            ),
            Check::at_most(
                "speed of the tractor at the end",
                self.speed().abs(),
                0.02,
                "m/s",
            ),
        ]
    }
}
