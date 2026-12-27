use super::cutaway::{self, Cutaway, Frame, PAINT, Parts, Shape};
use super::pace::{History, Pace};
use super::sound::{self, Track};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_combustion::{
    CombustionEngine, Controls, CrankCylinder, Crankshaft, EngineState, Mechanism, MovingMasses,
    Slider, Waves,
};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "engine_cycle",
    about: "One petrol cylinder cut open, first in slow motion, then at real speed.",
    look_for: "the green valve lets blue mixture in, the piston squeezes it, a spark lights it, the hot gas drives the piston down and the red valve lets it out; beside it the pressure over the volume draws a loop whose area is the work of the cycle; then the film speeds up to real time while the throttle opens, and the shaft works against a brake. The jointed bodies are checked against the crank formula: step by step over the first 0.24 s, and by their turns over the whole film.",
    view: View::Fixed(camera([-0.14, 2.04, 0.0], 5.3, 0.10, 0.05)),
    seconds: 29.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const PACE: Pace = Pace::new(70.0, 12.0, 8.0);
/// Speed in the slow part, and with the open throttle: a whole turn in each video frame.
const RPM: [f64; 2] = [1000.0, 1800.0];
/// Size of the drawing over the real engine.
const SCALE: f64 = 8.0;
/// The four strokes and their colours.
const STROKES: [(&str, Color32); 4] = [
    ("intake", palette::SKY),
    ("compression", palette::VIOLET),
    ("power", palette::AMBER),
    ("exhaust", palette::CORAL),
];
const SUBSTEPS: usize = 2;
/// Simulated time over which speed and angle of bodies and formula are compared step by step.
const COMPARED: f64 = 0.24;
const SHAFT: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const SLIDER: Slider = Slider {
    bore: 0.086,
    stroke: 0.086,
    rod: 0.143,
};

/// Pressure and volume along one cycle: chamber angle, volume and pressure.
type Trace = Vec<[f64; 3]>;

/// The same engine as a crank of varying inertia, without bodies.
struct Twin {
    state: EngineState,
    speed: f64,
    angle: f64,
}

struct EngineCycle {
    world: RigidWorld,
    /// Crank with flywheel, connecting rod and piston.
    bodies: [BodyHandle; 3],
    closure: JointHandle,
    engine: CombustionEngine,
    shape: Shape,
    state: EngineState,
    twin: Twin,
    /// Torque of the brake over the square of the speed.
    brake: f64,
    /// Throttle in the slow part.
    throttle: f64,
    pace: Pace,
    sound: Track,
    time: f64,
    power: History,
    /// Speed for the value panel, averaged over a few cycles once the film is fast.
    shown: f64,
    last: Option<f64>,
    trace: Trace,
    cycle: Trace,
    /// Work of the gas force on the piston body in this and the last cycle.
    pushed: f64,
    works: Vec<[f64; 3]>,
    speed_gap: f64,
    angle_gap: f64,
    begun: f64,
    open: f64,
    speeds: [f64; 2],
    /// Mass that came in and went out through the valves, kg.
    passed: [f64; 2],
}

fn engine() -> Result<CombustionEngine> {
    let crank = Crankshaft::new(
        SLIDER,
        MovingMasses::light(&SLIDER),
        CrankCylinder::inline(&[0], 0.0),
    )?;
    let engine = CombustionEngine {
        flywheel: 0.25,
        ..CombustionEngine::petrol(crank).with_waves(Waves::default())
    };
    engine.validate()?;
    Ok(engine)
}

fn crankshaft(engine: &CombustionEngine) -> Result<&Crankshaft> {
    match &engine.mechanism {
        Mechanism::Crank(crank) => Ok(crank),
        Mechanism::Rotary(_) => Err("this scene needs a crankshaft".into()),
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let engine = engine()?;
    let [speed, open] = RPM.map(CombustionEngine::from_rpm);
    let brake = engine.hold(Controls::throttle(1.0), open, 12).torque / (open * open);
    let (mut throttle, mut widest) = (0.0, 1.0);
    for _ in 0..12 {
        let middle = 0.5 * (throttle + widest);
        let torque = engine.hold(Controls::throttle(middle), speed, 12).torque;
        if torque < brake * speed * speed {
            throttle = middle;
        } else {
            widest = middle;
        }
    }
    let mut state = EngineState::at(&engine, -TAU);
    engine.hold_from(&mut state, Controls::throttle(throttle), speed, 12);
    let angle = state.angle;
    let crank = crankshaft(&engine)?;
    let shape = Shape::of(&engine, crank);
    let masses = *crank.masses();

    let mut world = RigidWorld::new()?;
    world.scene.set_gravity(Vec3::ZERO)?;
    let link = crank.linkage(0, angle);
    let place = |[up, turned]: [f64; 2]| Vec3::new(-turned, up, 0.0);
    let (big, pin) = (place(link.big_end), Vec3::Y * link.height);
    let wheel = rigid::body(
        &mut world,
        Transform::from_rotation(Quat::from_rotation_z(angle)),
        12.0,
        Vec3::new(0.5, 0.5, 1.0) * engine.flywheel,
    )?;
    let along = Quat::from_rotation_arc(Vec3::Y, (pin - big).normalize());
    let rod = rigid::body(
        &mut world,
        Transform::new(big.lerp(pin, masses.rod_centre), along),
        masses.rod,
        Vec3::new(1.0, 0.2, 1.0) * masses.rod_inertia,
    )?;
    let piston = rigid::body(
        &mut world,
        Transform::from_translation(pin),
        masses.piston,
        Vec3::splat(0.1 * masses.piston * SLIDER.bore * SLIDER.bore),
    )?;
    let hinge = JointType::Revolute;
    rigid::joint(&mut world, None, wheel, hinge, Vec3::ZERO, Vec3::Z)?;
    rigid::joint(&mut world, Some(wheel), rod, hinge, big, Vec3::Z)?;
    rigid::joint(&mut world, None, piston, JointType::Prismatic, pin, Vec3::Y)?;
    let closing = rigid::joint_desc(&world, Some(rod), piston, JointType::Ball, pin, Vec3::Z)?;
    let closure = world.scene.insert_rigid_loop_joint(closing)?;
    let turning = |r: Vec3| SpatialVector {
        linear: (Vec3::Z * speed).cross(r),
        angular: Vec3::Z * speed,
    };
    let rise = link.height_rate * speed;
    let swing = {
        let (end, start) = (Vec3::Y * rise, turning(big).linear);
        let arm = pin - big;
        let turn = arm.cross(end - start).z / arm.length_squared();
        SpatialVector {
            linear: start.lerp(end, masses.rod_centre),
            angular: Vec3::Z * turn,
        }
    };
    world.scene.set_body_velocity(wheel, turning(Vec3::ZERO))?;
    world.scene.set_body_velocity(rod, swing)?;
    world.scene.set_body_velocity(
        piston,
        SpatialVector {
            linear: Vec3::Y * rise,
            angular: Vec3::ZERO,
        },
    )?;
    let twin = Twin {
        state: state.clone(),
        speed,
        angle,
    };
    Ok(Box::new(EngineCycle {
        world,
        bodies: [wheel, rod, piston],
        closure,
        shape,
        state,
        twin,
        brake,
        throttle,
        pace: PACE,
        sound: Track::default(),
        time: 0.0,
        power: History::default(),
        shown: speed,
        last: None,
        trace: Vec::new(),
        cycle: Vec::new(),
        pushed: 0.0,
        works: Vec::new(),
        speed_gap: 0.0,
        angle_gap: 0.0,
        begun: angle,
        open: 0.0,
        speeds: [f64::INFINITY, 0.0],
        passed: [0.0; 2],
        engine,
    }))
}

/// Area of a pressure-volume loop.
fn enclosed(trace: &Trace) -> f64 {
    let n = trace.len();
    (0..n)
        .map(|i| {
            let (a, b) = (trace[i], trace[(i + 1) % n]);
            0.5 * (a[2] + b[2]) * (b[1] - a[1])
        })
        .sum()
}

impl EngineCycle {
    /// Angle that the crank body turned since the start.
    fn turned(&self) -> f64 {
        self.state.angle - self.begun
    }

    /// Speed of the crank body and torque of the brake on it.
    fn shaft(&self) -> (f64, f64) {
        let twist = self.world.scene.body_velocity(self.bodies[0]);
        let speed = twist.map_or(f64::NAN, |v| v.angular.z);
        (speed, self.brake * speed * speed)
    }

    /// Stroke at a chamber angle.
    fn stroke(&self) -> &'static str {
        let stroke = (self.state.chambers[0].angle / PI).floor() + 2.0;
        STROKES[(stroke.max(0.0) as usize).min(3)].0
    }

    /// Pin positions read from the bodies.
    fn parts(&self) -> Parts {
        let pose = |b| self.world.scene.body_pose(b).unwrap_or(Transform::IDENTITY);
        let at = pose(self.bodies[0]).rotation * Vec3::Y * (0.5 * SLIDER.stroke);
        Parts {
            pin: pose(self.bodies[2]).position.y,
            big_end: [at.x, at.y],
        }
    }

    /// Pressure over the crank angle in this and the last cycle.
    fn angle_plot(&self, sheet: &mut Sheet, area: Area) {
        let axes = Axes {
            x: (-360.0, 360.0),
            y: (0.0, 75.0),
            x_ticks: &[-360.0, -180.0, 0.0, 180.0, 360.0],
            y_ticks: &[0.0, 30.0, 60.0],
        };
        let map = sheet.axes(area, &axes);
        let units = |p: &[f64; 3]| (p[0].to_degrees(), p[2] * 1e-5);
        let old = self.cycle.iter().map(units);
        sheet.curve(area, &map, old, 2.0, palette::STEEL);
        let now = self.trace.iter().map(units);
        sheet.curve(area, &map, now, 4.0, palette::CORAL);
        sheet.text(area.0 + 6, area.1 - 22, "pressure, bar", tone::INK);
        sheet.text(560, 856, "crank angle, degrees", tone::INK);
    }

    /// Brake disc on the shaft behind the crankcase, and the block that holds it.
    fn draw_brake(&self, canvas: &mut Canvas, frame: &Frame, z: f64) {
        const RADIUS: f64 = 0.120;
        let disc = |canvas: &mut Canvas, r: f64, z: [f64; 2], colour| {
            let ends = z.map(|z| frame.point(0.0, 0.0, z));
            canvas.rod(ends[0], ends[1], r * SCALE, 96, colour);
        };
        disc(canvas, RADIUS, [z - 0.012, z], palette::LIME);
        let turn = self.state.angle;
        for k in 0..12 {
            let a = turn + TAU * k as f64 / 12.0;
            let at = frame.point(-0.110 * a.sin(), 0.110 * a.cos(), z);
            let pose = Transform::new(at, Quat::from_rotation_z(a));
            let half = Vec3::new(0.003, 0.009, 0.0015) * SCALE;
            canvas.cuboid(pose, half, palette::GRAPHITE);
        }
        let (low, high) = ([0.102, -0.032, z - 0.02], [0.132, 0.032, z + 0.010]);
        frame.block(canvas, low, high, palette::ROSE);
        frame.block(
            canvas,
            [0.112, -0.125, z - 0.02],
            [0.132, -0.032, z + 0.004],
            palette::ROSE,
        );
    }

    fn loop_plot(&self) -> Panel {
        let mut sheet = Sheet::default();
        let slow = self.pace.factor() > 6.0;
        let now = if slow { self.stroke() } else { "" };
        for (k, (name, colour)) in STROKES.into_iter().enumerate() {
            let area = Area(20 + 220 * k, 16, 210, 64);
            let on = name == now;
            let tint = if on {
                colour
            } else {
                palette::mix(colour, tone::GROUND, 0.82)
            };
            sheet.fill(area, tint);
            sheet.outline(area, if on { tone::INK } else { tone::GRID });
            let left = area.0 + 105 - 5 * name.len();
            sheet.text(left, area.1 + 20, name, tone::INK);
        }
        let area = Area(92, 104, 790, 440);
        let axes = Axes {
            x: (0.0, 600.0),
            y: (0.0, 75.0),
            x_ticks: &[0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
            y_ticks: &[0.0, 20.0, 40.0, 60.0],
        };
        let map = sheet.axes(area, &axes);
        let units = |p: &[f64; 3]| (p[1] * 1e6, p[2] * 1e-5);
        if self.cycle.len() > 2 {
            let points: Vec<_> = self
                .cycle
                .iter()
                .map(units)
                .map(|(x, y)| map(x, y))
                .collect();
            fill(&mut sheet, area, &points, tone::band(palette::AMBER));
            sheet.curve(
                area,
                &map,
                self.cycle.iter().map(units),
                2.0,
                palette::STEEL,
            );
        }
        let line = if slow { &self.trace } else { &self.cycle };
        sheet.curve(area, &map, line.iter().map(units), 4.0, palette::CORAL);
        if let Some(p) = self.trace.last().filter(|_| slow) {
            let (x, y) = map(units(p).0, units(p).1);
            sheet.line(area, (x, y), (x, y), 16.0, tone::INK);
        }
        sheet.text(700, 578, "volume, cm3", tone::INK);
        sheet.text(98, 84, "pressure, bar", tone::INK);
        if let Some([work, ..]) = self.works.last() {
            let (x, y) = map(215.0, 24.0);
            let line = format!("shaded area = work of the cycle = {work:.0} J");
            sheet.text(x as usize, y as usize, line, tone::INK);
        }
        let area = Area(92, 624, 790, 200);
        if self.pace.quick() {
            self.power.draw(&mut sheet, area, &[0.0, 20.0, 40.0, 60.0]);
        } else {
            self.angle_plot(&mut sheet, area);
        }
        let gas = &self.state.chambers[0].gas;
        let peak = self.cycle.iter().map(|p| 1e-5 * p[2]).fold(0.0, f64::max);
        let state = if !slow {
            format!("highest pressure {peak:.0} bar")
        } else {
            format!(
                "gas {:4.1} bar, {:4.0} C on average",
                gas.pressure() * 1e-5,
                gas.temperature() - 273.15
            )
        };
        sheet.text(92, 896, state, tone::INK);
        sheet.into_panel("Pressure and volume of the gas")
    }
}

/// Fills the inside of a closed line, column by column.
fn fill(sheet: &mut Sheet, area: Area, points: &[(f64, f64)], colour: Color32) {
    for column in area.0..area.0 + area.2 {
        let x = column as f64 + 0.5;
        let mut cuts: Vec<f64> = (0..points.len())
            .filter_map(|i| {
                let (a, b) = (points[i], points[(i + 1) % points.len()]);
                ((a.0 <= x) != (b.0 <= x)).then(|| a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0))
            })
            .collect();
        cuts.sort_by(f64::total_cmp);
        for pair in cuts.chunks_exact(2) {
            let (top, bottom) = (pair[0].round() as usize, pair[1].round() as usize);
            sheet.fill(Area(column, top, 1, bottom.saturating_sub(top)), colour);
        }
    }
}

impl Scene for EngineCycle {
    fn step(&mut self, dt: f64) -> Result<()> {
        let index = |b: BodyHandle| self.world.scene.body_index(b).map(|i| i.index());
        let [Some(wheel), Some(_), Some(piston)] = self.bodies.map(index) else {
            return Err("engine bodies are missing".into());
        };
        let Self {
            world,
            engine,
            state: gas,
            twin,
            brake,
            throttle,
            time,
            last,
            trace,
            cycle,
            pushed,
            works,
            speed_gap,
            angle_gap,
            speeds,
            passed,
            sound,
            ..
        } = self;
        let area = SLIDER.area();
        let marks = PACE.marks();
        let slow = *time < marks[0];
        for _ in 0..SUBSTEPS {
            world.step_with_forces(
                dt / SUBSTEPS as f64,
                |_, _| false,
                |_, state, h, wrenches| {
                    let turned = state.body_q.host()?[wheel].rotation * Vec3::Y;
                    let twists = state.body_qd.host()?;
                    let speed = twists[wheel].angular.z;
                    *time += h;
                    let u = ((*time - marks[0]) / (marks[1] - marks[0])).clamp(0.0, 1.0);
                    let smooth = u * u * (3.0 - 2.0 * u);
                    let controls = Controls::throttle(*throttle + (1.0 - *throttle) * smooth);
                    let ahead = (-turned.x).atan2(turned.y) - gas.angle;
                    let ahead = ahead - TAU * (ahead / TAU).round();
                    if last.is_some() {
                        let before = gas.chambers[0].angle;
                        let held = gas.chambers[0].gas.contents.total();
                        let turn_time = h;
                        engine.advance_with(gas, controls, ahead / h, h, |s, h| {
                            let rate = ahead / turn_time / (2.0 * TAU);
                            sound.push(h, rate, s.tail_flow.iter().map(|f| (*f, [0.5; 2])));
                        });
                        let step = engine.advance(&mut twin.state, controls, twin.speed, h);
                        twin.angle += twin.speed * h;
                        twin.speed +=
                            h * (step.torque - *brake * twin.speed * twin.speed) / step.inertia;
                        if *time < COMPARED {
                            *speed_gap = speed_gap.max((speed / twin.speed - 1.0).abs());
                            *angle_gap = angle_gap.max((gas.angle - twin.angle).abs());
                        }
                        let chamber = &gas.chambers[0];
                        let gained = chamber.gas.contents.total() - held;
                        let turn = engine.mechanism.cycle();
                        if engine.intake.openness(chamber.angle, turn) > 0.0 {
                            passed[0] += gained;
                        } else if engine.exhaust.openness(chamber.angle, turn) > 0.0 {
                            passed[1] -= gained;
                        }
                        if chamber.angle < before {
                            *cycle = std::mem::take(trace);
                            works.push([chamber.last_work, enclosed(cycle), *pushed]);
                            *pushed = 0.0;
                        }
                        trace.push([chamber.angle, chamber.gas.size, chamber.gas.pressure()]);
                    }
                    *last = Some(h);
                    if slow {
                        *speeds = [speeds[0].min(speed), speeds[1].max(speed)];
                    }
                    let force = (gas.chambers[0].gas.pressure() - engine.ambient.pressure) * area;
                    wrenches[piston].linear -= Vec3::Y * force;
                    *pushed -= force * twists[piston].linear.y * h;
                    wrenches[wheel].angular -=
                        Vec3::Z * (*brake * speed * speed + engine.drag(gas, speed));
                    Ok(())
                },
            )?;
        }
        self.pace.advance(dt);
        let now = self.shaft().0;
        let calm = if self.pace.factor() > 6.0 { 0.0 } else { 0.25 };
        self.shown += (now - self.shown) * (1.0 - (-dt / (calm + 1e-9)).exp());
        if self.pace.quick() {
            let (speed, torque) = self.shaft();
            self.power.push(self.time, torque, speed);
        }
        if let Ok((a, b)) = rigid::joint_anchors(&self.world, self.closure) {
            self.open = self.open.max((a - b).length());
        }
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        self.pace.factor()
    }

    fn moments(&self) -> usize {
        self.pace.moments(self.shaft().0)
    }

    fn afterglow(&self) -> f64 {
        self.pace.afterglow()
    }

    fn sound(&self, frames: &[f64]) -> Vec<[f32; 2]> {
        sound::loud(self.sound.film(frames))
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        let frame = Frame::leaning(SHAFT, 0.0, SCALE);
        let parts = self.parts();
        let chamber = &self.state.chambers[0];
        let b = SLIDER.bore;
        let foot = 0.095;
        let cut = Cutaway {
            frame,
            shape: &self.shape,
            paint: PAINT,
            engine: &self.engine,
            chamber,
            ports: [
                self.state.intake.temperature(),
                self.state.pipes[0].temperature(),
            ],
            passed: self.passed,
        };
        canvas.hero(|canvas| {
            let (inner, outer) = (0.086, 0.099);
            let deep = -(0.5 * b + self.shape.wall);
            self.draw_brake(canvas, &frame, deep - 0.012);
            for side in [-1.0_f64, 1.0] {
                let (a, c) = (side * inner, side * outer);
                let (low, high) = ([a.min(c), -0.092, deep], [a.max(c), foot, 0.0]);
                frame.block(canvas, low, high, PAINT.block);
                let (a, c) = (side * (0.5 * b), side * outer);
                let (low, high) = ([a.min(c), foot - 0.012, deep], [a.max(c), foot, 0.0]);
                frame.block(canvas, low, high, PAINT.block);
            }
            let back = palette::mix(PAINT.block, palette::IVORY, 0.45);
            frame.block(
                canvas,
                [-outer, -0.092, deep - 0.003],
                [outer, foot, deep],
                back,
            );
            frame.block(
                canvas,
                [-outer, -0.104, deep],
                [outer, -0.092, 0.0],
                PAINT.block,
            );
            for x in [-0.085, 0.065] {
                let (low, high) = ([x, -0.125, deep], [x + 0.02, -0.104, 0.0]);
                frame.block(canvas, low, high, palette::GRAPHITE);
            }
            cut.walls(canvas, foot);
            cut.gas(canvas, parts, foot);
            cut.flame_front(canvas, parts);
            cut.head(canvas);
            cut.streams(canvas, parts);
            cutaway::crank(canvas, &frame, b, parts.big_end, PAINT.crank);
            cut.piston(canvas, parts);
        });
        canvas.panel_with(|| self.loop_plot());
        let speed = self.shown;
        let torque = self.brake * speed * speed;
        canvas.reserve(["9.4 times slower"]);
        canvas.text(self.pace.words());
        canvas.text(format!("{:4.0} turns/min", speed * 60.0 / TAU));
        canvas.text(format!("brake {torque:2.0} N m"));
        canvas.text(format!("power {:3.1} kW", 1e-3 * torque * speed));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.state.stored().is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let full: Vec<_> = self.works.iter().skip(1).collect();
        let worst = |k: usize| {
            let gaps = full.iter().map(|w| (w[k] / w[0] - 1.0).abs());
            gaps.fold(if full.is_empty() { 1.0 } else { 0.0 }, f64::max)
        };
        let t = &self.state.tally;
        let n = self.speeds[1] / self.speeds[0] - 1.0;
        vec![
            Check::at_least("full cycles compared", full.len() as f64, 1.0, ""),
            Check::at_most("loop area / work of the gas", 100.0 * worst(1), 0.1, "%"),
            Check::at_most(
                "work on the piston body / work of the gas",
                100.0 * worst(2),
                1.0,
                "%",
            ),
            Check::at_most(
                "bodies / crank formula, speed",
                100.0 * self.speed_gap,
                0.5,
                "%",
            ),
            Check::at_most(
                "bodies / crank formula, crank angle",
                self.angle_gap.to_degrees(),
                1.0,
                "deg",
            ),
            Check::at_most(
                "bodies / crank formula, turns of the whole film",
                100.0 * (self.turned() / (self.twin.angle - self.begun) - 1.0).abs(),
                0.5,
                "%",
            ),
            Check::at_most("piston pin open", 1e3 * self.open, 0.05, "mm"),
            Check::at_most("speed change within the cycles", 100.0 * n, 25.0, "%"),
            Check::at_most(
                "firing in the sound / turns of the shaft",
                self.sound.off_beat(self.sound.time(), 1.0, 1.0),
                1.0,
                "%",
            ),
            Check::at_least(
                "fuel energy used as work",
                100.0 * t.work / t.fuel,
                25.0,
                "%",
            ),
        ]
    }
}
