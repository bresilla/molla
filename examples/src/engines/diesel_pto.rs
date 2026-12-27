use super::cutaway::{self, Stand};
use super::pace::Pace;
use super::sound::{self, Track};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::render::draw::Camera;
use molla_combustion::{
    CombustionEngine, Crankshaft, EngineState, MovingMasses, Slider, Waves, layouts,
};
use molla_vehicle::{
    Clutch, Coupling, DiffNode, Differential, Driveline, DrivelineState, EngineRun, Gear, Gearbox,
    Pto, PtoDrive, WheelShaft,
};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "diesel_pto",
    about: "A governed diesel drives a shredder over its PTO shaft, slow first, then at real speed.",
    look_for: "in the slow part the curves show how the cylinders fire in turn; each thicker block pulls the engine speed down a little and the governor answers with more fuel; the last block needs more torque than the engine has, so it is dragged down and stalls. The chips are drawn: as many as the cut volume gives, on a free flight to a heap; they do not act on the machine.",
    view: View::Fixed(WIDE),
    seconds: 28.4,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Slow and close at the engine first, then at real speed with the whole drive in view.
const PACE: Pace = Pace::new(60.0, 8.0, 6.0);
const CLOSE: Camera = camera([-0.95, 0.74, -0.25], 1.75, 0.12, 0.42);
const WIDE: Camera = camera([0.05, 0.55, -0.25], 5.3, 0.12, 0.42);
/// When the PTO clutch begins to close, and how long it takes, s.
const ENGAGE: [f64; 2] = [0.3, 1.2];
/// Longest step of the bodies, s.
const STEP: f64 = 1.0 / 240.0;
const PTO: Pto = Pto {
    ratio: 4.07,
    efficiency: 0.95,
    stiffness: 400.0,
    capacity: 900.0,
};
const DRUM_INERTIA: f64 = 4.0;
const DRUM: Vec3 = Vec3::new(1.05, 0.62, -0.25);
const DRUM_RADIUS: f64 = 0.24;
const ENGINE: Vec3 = Vec3::new(-0.95, 0.62, -0.25);
/// Cutting torque over the height of a block, N·m/m.
const CUT: f64 = 3000.0;
const HEIGHTS: [f64; 4] = [0.11, 0.21, 0.31, 0.62];
const COLOURS: [Color32; 4] = [palette::LIME, palette::TEAL, palette::AMBER, palette::CORAL];
const LENGTH: f64 = 1.2;
const SPACING: f64 = 1.75;
/// Belt speed over the speed of the shredder shaft.
const BELT: f64 = 0.60 / 58.0;
/// Belt travel until the first block meets the drum.
const LEAD: f64 = 0.9;
/// Sides of a chip.
const CHIP: Vec3 = Vec3::new(0.08, 0.05, 0.06);
/// Share of the tooth speed with which a chip leaves the drum.
const THROW: f64 = 0.33;
/// Cell of the heap, share of it that is filled, and its steepest slope.
const CELL: f64 = 0.10;
const PACKED: f64 = 0.6;
const SLOPE: f64 = 0.7;
const RATED: f64 = 2200.0;
const DROOP: f64 = 0.08;

/// Piece cut from a block: it flies off the drum and stays where it lands on the heap.
struct Chip {
    at: Vec3,
    velocity: Vec3,
    turn: f64,
    spin: f64,
    colour: Color32,
    landed: bool,
}

struct DieselPto {
    world: RigidWorld,
    drum: BodyHandle,
    line: Driveline,
    state: DrivelineState,
    pace: Pace,
    sound: Track,
    /// When the third block, the last that the engine can cut, was under the drum.
    heavy: f64,
    /// Load at the crank, averaged over the last tenths of a second.
    load: f64,
    time: f64,
    belt: f64,
    angle: f64,
    shaft: f64,
    /// Seconds of film, engine speed in rpm, fuel per injection in mg, load at the crank in N m.
    log: Vec<[f64; 4]>,
    /// Shaft angle within two turns, and the pressure in the first four cylinders in bar.
    firing: Vec<(f64, [f64; 4])>,
    /// Sums of engine speed, fuel, crank torque, geared load and samples within each block.
    blocks: [[f64; 5]; 4],
    begun: f64,
    chips: Vec<Chip>,
    /// Height of the heap over the cells of the floor.
    heap: HashMap<[i32; 2], f64>,
    /// Volume cut from the blocks.
    cut: f64,
}

pub fn engine() -> Result<CombustionEngine> {
    let slider = Slider {
        bore: 0.105,
        stroke: 0.125,
        rod: 0.205,
    };
    let cylinders = layouts::inline_four(0.127);
    let crank = Crankshaft::new(slider, MovingMasses::heavy(&slider), cylinders)?;
    let engine = CombustionEngine::diesel(crank).with_waves(Waves::default());
    engine.validate()?;
    Ok(engine)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let drum = rigid::body(
        &mut world,
        Transform::from_translation(DRUM),
        90.0,
        Vec3::new(DRUM_INERTIA, 12.0, 12.0),
    )?;
    rigid::joint(&mut world, None, drum, JointType::Revolute, DRUM, Vec3::X)?;
    let line = Driveline {
        engine: engine()?.into(),
        coupling: Coupling::Clutch(Clutch {
            stiffness: 400.0,
            capacity: 900.0,
            engage: [90.0, 130.0],
        }),
        gearbox: Gearbox {
            forward: vec![4.0],
            reverse: 4.0,
            final_drive: 18.0,
            efficiency: 0.9,
            shift_up: 230.0,
            shift_down: 100.0,
            shift_time: 1.0,
        },
        diff: DiffNode::axle(Differential::Open, 0, 1),
        pto: Some(PTO),
    };
    line.validate(2)?;
    let state = DrivelineState::idling(&line.engine, Gear::Neutral, false);
    let mut scene = DieselPto {
        world,
        drum,
        line,
        state,
        pace: PACE,
        sound: Track::default(),
        heavy: 0.0,
        load: 0.0,
        time: 0.0,
        belt: 0.0,
        angle: 0.0,
        shaft: 0.0,
        log: Vec::new(),
        firing: Vec::new(),
        blocks: [[0.0; 5]; 4],
        begun: 0.0,
        chips: Vec::new(),
        heap: HashMap::new(),
        cut: 0.0,
    };
    let wheels = [WheelShaft {
        inertia: 1.0,
        ..Default::default()
    }; 2];
    for _ in 0..1500 {
        let line = &scene.line;
        line.step(&mut scene.state, 1.0, &wheels, None, 1e-3, &mut [0.0; 2]);
    }
    let run = scene.gas_mut()?;
    run.tally = Default::default();
    run.record = Some(Vec::new());
    scene.begun = scene.gas()?.stored();
    Ok(Box::new(scene))
}

pub fn smooth(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Block under the drum and how far it is in, at a belt travel.
fn block(belt: f64) -> Option<(usize, f64)> {
    let passed = belt - LEAD;
    let i = (passed / SPACING).floor();
    let within = passed - i * SPACING;
    (i >= 0.0 && i < HEIGHTS.len() as f64 && within < LENGTH).then_some((i as usize, within))
}

impl DieselPto {
    fn gas(&self) -> Result<&EngineState> {
        match &self.state.engine {
            EngineRun::Cylinders(state) => Ok(state),
            _ => Err("the engine has no cylinders".into()),
        }
    }

    fn gas_mut(&mut self) -> Result<&mut EngineState> {
        match &mut self.state.engine {
            EngineRun::Cylinders(state) => Ok(state),
            _ => Err("the engine has no cylinders".into()),
        }
    }

    fn rpm(&self) -> f64 {
        self.state.engine_speed * 60.0 / TAU
    }

    /// Fuel of the last injection of all cylinders, mg.
    fn fuel(&self) -> f64 {
        let Ok(gas) = self.gas() else { return 0.0 };
        if self.state.engine_speed < 1.0 {
            return 0.0;
        }
        gas.chambers
            .iter()
            .map(|c| 1e6 * c.fuel()[0])
            .fold(0.0, f64::max)
    }

    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        let last = self.pace.film();
        let slow = !self.pace.quick();
        let plots = [
            (
                "engine speed, rpm",
                1,
                2600.0,
                [0.0, 1000.0, 2000.0],
                palette::SKY,
            ),
            (
                "fuel of each injection, mg",
                2,
                75.0,
                [0.0, 30.0, 60.0],
                palette::CORAL,
            ),
            (
                "load on the crankshaft, N m",
                3,
                560.0,
                [0.0, 200.0, 400.0],
                palette::AMBER,
            ),
        ];
        for (k, (name, column, top, ticks, colour)) in
            plots.into_iter().enumerate().take(if slow { 1 } else { 3 })
        {
            let area = Area(92, 46 + 300 * k, 790, 216);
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
                let at = map(last, p[column]);
                sheet.line(area, at, at, 12.0, tone::INK);
            }
            sheet.text(area.0, area.1 - 30, name, tone::INK);
        }
        if slow {
            self.plot_cylinders(&mut sheet);
            sheet.text(700, 294, "seconds of film", tone::INK);
        } else {
            sheet.text(700, 890, "seconds of film", tone::INK);
        }
        sheet.into_panel(if slow {
            "Inside the engine"
        } else {
            "The governor at work"
        })
    }

    fn trace_cylinders(&mut self) -> Result<()> {
        let gas = self.gas()?;
        let bar = |i: usize| gas.chambers.get(i).map_or(0.0, |c| 1e-5 * c.gas.pressure());
        let point = (gas.angle, [0, 1, 2, 3].map(bar));
        self.firing.push(point);
        self.firing.retain(|p| p.0 > point.0 - 1.95 * TAU);
        Ok(())
    }

    /// Pressure in the cylinders over two turns of the shaft.
    fn plot_cylinders(&self, sheet: &mut Sheet) {
        let area = Area(92, 396, 790, 466);
        let axes = Axes {
            x: (0.0, 2.0),
            y: (0.0, 120.0),
            x_ticks: &[0.0, 0.5, 1.0, 1.5, 2.0],
            y_ticks: &[0.0, 40.0, 80.0, 120.0],
        };
        let map = sheet.axes(area, &axes);
        let turn = |p: &(f64, [f64; 4])| (p.0 / TAU).rem_euclid(2.0);
        let runs = self.firing.chunk_by(|a, b| turn(a) < turn(b));
        for run in runs {
            for (i, colour) in COLOURS.into_iter().enumerate() {
                let line = run.iter().map(|p| (turn(p), p.1[i]));
                sheet.curve(area, &map, line, 3.0, colour);
            }
        }
        if let Some(p) = self.firing.last() {
            for (i, colour) in COLOURS.into_iter().enumerate() {
                let at = map(turn(p), p.1[i]);
                sheet.line(area, at, at, 12.0, colour);
            }
        }
        sheet.text(
            area.0,
            area.1 - 30,
            "pressure in each cylinder, bar",
            tone::INK,
        );
        sheet.text(700, 890, "turns of the shaft", tone::INK);
    }

    /// New chips for the volume cut so far, on their way over the drum.
    fn throw(&mut self, colour: Color32) {
        while (self.chips.len() + 1) as f64 * CHIP.element_product() < self.cut {
            let n = self.chips.len() as f64;
            let [a, b, c] = [0.618034, 0.754878, 0.569840].map(|r| (n * r).fract());
            let (up, back) = (0.25 + 0.75 * b).sin_cos();
            let out = Vec3::new(0.0, back, -up);
            let along = Vec3::new(0.0, -up, -back);
            let speed = THROW * (0.75 + 0.5 * c) * self.shaft * DRUM_RADIUS;
            self.chips.push(Chip {
                at: DRUM + Vec3::X * (0.72 * a - 0.36) + out * (1.1 * DRUM_RADIUS),
                velocity: along * speed + Vec3::new(0.5 * (a - 0.5), 0.6 * speed, 0.0),
                turn: TAU * c,
                spin: 0.0,
                colour,
                landed: false,
            });
        }
    }

    /// Free flight of the chips; a landing chip rolls down to a cell where the heap holds it.
    fn fly(&mut self, h: f64) {
        let heap = &mut self.heap;
        for chip in self.chips.iter_mut().filter(|c| !c.landed) {
            chip.at += chip.velocity * h - Vec3::Y * (0.5 * 9.81 * h * h);
            chip.velocity.y -= 9.81 * h;
            chip.spin += 9.0 * h;
            let mut cell = [chip.at.x, chip.at.z].map(|v| (v / CELL).floor() as i32);
            let level =
                |heap: &HashMap<[i32; 2], f64>, c: [i32; 2]| heap.get(&c).copied().unwrap_or(0.0);
            if chip.at.y > level(heap, cell) + 0.5 * CHIP.y {
                continue;
            }
            loop {
                let [x, z] = cell;
                let around = [[x + 1, z], [x - 1, z], [x, z + 1], [x, z - 1]];
                let low = around
                    .into_iter()
                    .min_by(|a, b| level(heap, *a).total_cmp(&level(heap, *b)));
                match low {
                    Some(low) if level(heap, cell) - level(heap, low) > SLOPE * CELL => cell = low,
                    _ => break,
                }
            }
            let inside = |v: f64, c: i32| v.clamp(c as f64 * CELL, (c + 1) as f64 * CELL);
            let height = level(heap, cell);
            chip.at = Vec3::new(
                inside(chip.at.x, cell[0]),
                height + 0.5 * CHIP.y,
                inside(chip.at.z, cell[1]),
            );
            chip.spin = 0.0;
            chip.landed = true;
            heap.insert(
                cell,
                height + CHIP.element_product() / (PACKED * CELL * CELL),
            );
        }
    }

    fn draw_shredder(&self, canvas: &mut Canvas) {
        let half = 0.50;
        let ends = [-half, half].map(|x| DRUM + Vec3::X * x);
        canvas.rod(ends[0], ends[1], 0.7 * DRUM_RADIUS, 48, palette::VIOLET);
        for row in 0..7 {
            let x = -0.43 + 0.143 * row as f64;
            for k in 0..4 {
                let a = self.angle + TAU * (k as f64 / 4.0 + row as f64 / 14.0);
                let turn = Quat::from_rotation_x(a);
                let at = DRUM + Vec3::X * x + turn * Vec3::Y * (0.84 * DRUM_RADIUS);
                let size = Vec3::new(0.05, 0.17 * DRUM_RADIUS, 0.018);
                canvas.cuboid(Transform::new(at, turn), size, palette::GRAPHITE);
            }
        }
        for side in [-1.0, 1.0] {
            let at = Vec3::new(DRUM.x + side * (half + 0.03), 0.5 * (DRUM.y + 0.34), DRUM.z);
            let size = Vec3::new(0.025, 0.5 * (DRUM.y + 0.34), 0.30);
            canvas.cuboid(Transform::from_translation(at), size, palette::ROSE);
        }
        for y in [0.10, 0.34] {
            let at = Vec3::new(DRUM.x, y, DRUM.z - 0.27);
            let size = Vec3::new(half + 0.05, 0.02, 0.02);
            canvas.cuboid(Transform::from_translation(at), size, palette::ROSE);
        }
        for chip in &self.chips {
            let turn = Quat::from_rotation_y(chip.turn) * Quat::from_rotation_x(2.0 * chip.spin);
            canvas.cuboid(Transform::new(chip.at, turn), 0.5 * CHIP, chip.colour);
        }
        let (top, near) = (0.30, DRUM.z + 2.35);
        let front = DRUM.z + 0.08;
        let middle = Vec3::new(DRUM.x, top - 0.03, 0.5 * (front + near));
        let bed = Vec3::new(0.44, 0.028, 0.5 * (near - front));
        canvas.cuboid(Transform::from_translation(middle), bed, palette::STEEL);
        let gap = 0.16;
        for k in 0..15 {
            let z = near - (self.belt + gap * k as f64).rem_euclid(near - front);
            let at = Vec3::new(DRUM.x, top, z);
            canvas.cuboid(
                Transform::from_translation(at),
                Vec3::new(0.42, 0.004, 0.012),
                palette::GRAPHITE,
            );
        }
        for (x, z) in [(-0.38, 0.4), (0.38, 0.4), (-0.38, 2.1), (0.38, 2.1)] {
            let at = Vec3::new(DRUM.x + x, 0.5 * (top - 0.05), DRUM.z + z);
            canvas.cuboid(
                Transform::from_translation(at),
                Vec3::new(0.03, 0.5 * (top - 0.05), 0.03),
                palette::GRAPHITE,
            );
        }
        let bite = DRUM.z + 0.75 * DRUM_RADIUS;
        for (i, (height, colour)) in HEIGHTS.into_iter().zip(COLOURS).enumerate() {
            let head = bite + LEAD + SPACING * i as f64 - self.belt;
            let (low, high) = (head.max(bite), (head + LENGTH).min(near));
            if high - low > 1e-3 {
                let at = Vec3::new(DRUM.x, top + 0.004 + 0.5 * height, 0.5 * (low + high));
                let size = Vec3::new(0.36, 0.5 * height, 0.5 * (high - low));
                canvas.cuboid(Transform::from_translation(at), size, colour);
            }
        }
    }

    fn draw_shaft(&self, canvas: &mut Canvas, crank: f64) {
        let y = |x: f64| Vec3::new(x, ENGINE.y, ENGINE.z);
        canvas.rod(y(-0.66), y(-0.32), 0.035, 32, palette::STEEL);
        canvas.cuboid(
            Transform::from_translation(y(-0.20)),
            Vec3::new(0.12, 0.17, 0.15),
            palette::TEAL,
        );
        let foot = Vec3::new(-0.20, 0.5 * (ENGINE.y - 0.17), ENGINE.z);
        canvas.cuboid(
            Transform::from_translation(foot),
            Vec3::new(0.08, foot.y, 0.10),
            palette::GRAPHITE,
        );
        canvas.rod(y(-0.08), y(0.52), 0.032, 32, palette::AMBER);
        let mark = |canvas: &mut Canvas, x: f64, a: f64, out: f64, colour| {
            for k in 0..2 {
                let turn = Quat::from_rotation_x(a + PI * k as f64);
                let at = y(x) + turn * Vec3::Y * out;
                canvas.cuboid(
                    Transform::new(at, turn),
                    Vec3::new(0.035, 0.022, 0.03),
                    colour,
                );
            }
        };
        mark(canvas, -0.41, -crank, 0.04, palette::CORAL);
        for x in [0.02, 0.42] {
            mark(canvas, x, self.angle, 0.045, palette::CORAL);
        }
    }
}

impl Scene for DieselPto {
    fn step(&mut self, dt: f64) -> Result<()> {
        let index = self.world.scene.body_index(self.drum).map(|i| i.index());
        let drum = index.ok_or("the drum is missing")?;
        let slow = !self.pace.quick();
        let steps = (dt / STEP).ceil().max(if slow { 4.0 } else { 1.0 });
        let h = dt / steps;
        let mut crank = 0.0;
        let mut geared = 0.0;
        for _ in 0..steps as usize {
            let ready = ((self.time - ENGAGE[0]) / ENGAGE[1]).clamp(0.0, 1.0);
            let cut = block(self.belt).map_or(0.0, |(i, _)| CUT * HEIGHTS[i]);
            let (line, state) = (&self.line, &mut self.state);
            let (mut turned, mut held) = (0.0, 0.0);
            self.world.step_with_forces(
                h,
                |_, _| false,
                |_, bodies, h, wrenches| {
                    let speed = -bodies.body_qd.host()?[drum].angular.x;
                    let load = -(cut + 15.0) * (speed / 2.0).clamp(-1.0, 1.0);
                    let pto = PtoDrive {
                        engagement: ready,
                        shaft: WheelShaft {
                            speed,
                            inertia: DRUM_INERTIA,
                            load,
                        },
                    };
                    let wheels = [WheelShaft {
                        inertia: 1.0,
                        ..Default::default()
                    }; 2];
                    line.step(state, 1.0, &wheels, Some(pto), h, &mut [0.0; 2]);
                    wrenches[drum].angular -= Vec3::X * (state.pto_torque + load);
                    turned += speed * h;
                    held += state.engine_torque * h;
                    Ok(())
                },
            )?;
            crank += held / dt;
            let passed = PTO.passing(self.state.pto_torque, turned / h);
            geared += self.state.pto_torque / (PTO.ratio * passed) / steps;
            self.angle -= turned;
            self.shaft = turned / h;
            let fed = turned * BELT * if self.time > 1.5 { 1.0 } else { 0.0 };
            self.belt += fed;
            if let Some((i, _)) = block(self.belt) {
                self.cut += fed.max(0.0) * 0.72 * HEIGHTS[i];
                self.throw(COLOURS[i]);
            }
            self.fly(h);
            self.time += h;
            if slow {
                self.trace_cylinders()?;
            }
        }
        let (rpm, fuel) = (self.rpm(), self.fuel());
        self.load += (geared - self.load) * (1.0 - (-dt / 0.04).exp());
        let rate = self.state.engine_speed / (2.0 * TAU);
        if let EngineRun::Cylinders(gas) = &mut self.state.engine {
            self.sound.take(gas, rate * gas.chambers.len() as f64);
        }
        self.pace.advance(dt);
        if self
            .log
            .last()
            .is_none_or(|p| self.pace.film() > p[0] + 0.03)
        {
            self.log.push([self.pace.film(), rpm, fuel, self.load]);
        }
        if let Some((i, within)) = block(self.belt)
            && within > 0.4 * LENGTH
        {
            if i == 2 {
                self.heavy = self.sound.time();
            }
            let load = (CUT * HEIGHTS[i] + 15.0) / (PTO.ratio * PTO.efficiency);
            for (sum, v) in self.blocks[i].iter_mut().zip([rpm, fuel, crank, load, 1.0]) {
                *sum += v * dt;
            }
        }
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        self.pace.factor()
    }

    fn moments(&self) -> usize {
        self.pace.moments(0.4 * self.state.engine_speed).min(48)
    }

    fn afterglow(&self) -> f64 {
        self.pace.afterglow()
    }

    fn sound(&self, frames: &[f64]) -> Vec<[f32; 2]> {
        sound::loud(self.sound.film(frames))
    }

    fn draw(&self, canvas: &mut Canvas) {
        let away = smooth(self.pace.ramped());
        canvas.camera = Some(Camera {
            target: CLOSE.target.lerp(WIDE.target, away),
            distance: CLOSE.distance * (WIDE.distance / CLOSE.distance).powf(away),
            ..WIDE
        });
        canvas.tile = Some(tile::ROBOT);
        let (yaw, pitch) = (0.12_f64, 0.42_f64);
        canvas.hero(|canvas| {
            let Ok(gas) = self.gas() else { return };
            if let molla_vehicle::EngineModel::Cylinders(engine) = &self.line.engine {
                let stand = Stand {
                    at: ENGINE,
                    turn: Quat::from_rotation_y(-0.5 * PI),
                    legs: ENGINE.y,
                    scale: 1.0,
                    eye: Vec3::new(
                        yaw.sin() * pitch.cos(),
                        pitch.sin(),
                        yaw.cos() * pitch.cos(),
                    ),
                    colour: palette::SKY,
                    pistons: palette::IVORY,
                    shaft: palette::GRAPHITE,
                    wheel: 0.19,
                };
                cutaway::whole(canvas, engine, gas, &stand);
            }
            self.draw_shaft(canvas, gas.angle);
            self.draw_shredder(canvas);
        });
        canvas.panel_with(|| self.plots());
        canvas.reserve(["9.4 times slower"]);
        canvas.text(self.pace.words());
        let load = block(self.belt).map(|(i, _)| 100.0 * HEIGHTS[i]);
        canvas.text(load.map_or("no block at the drum".into(), |h| {
            format!("block {h:.0} cm high")
        }));
        canvas.text(format!(
            "engine {:4.0} rpm, fuel {:2.0} mg",
            self.rpm(),
            self.fuel()
        ));
        canvas.text(if self.time < ENGAGE[0] {
            "PTO shaft not engaged yet".into()
        } else {
            format!(
                "PTO shaft {:3.0} rpm, {:4.1} kW",
                self.shaft * 60.0 / TAU,
                1e-3 * self.load * PTO.ratio * PTO.passing(self.load, self.shaft) * self.shaft
            )
        });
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
        let mean = |i: usize| {
            let b = self.blocks[i];
            [0, 1, 2, 3].map(|k| b[k] / b[4].max(1e-3))
        };
        let runs = [mean(0), mean(1), mean(2)];
        let mut checks = vec![Check::at_most(
            "firing in the sound / turns of the shaft, block 3",
            self.sound.off_beat(self.heavy, 0.5, 1.0),
            1.0,
            "%",
        )];
        for (i, [rpm, _, crank, load]) in runs.into_iter().enumerate() {
            let name = |what: &str| format!("{what}, block {}", i + 1);
            checks.push(Check::at_least(
                name("speed / rated speed"),
                rpm / RATED,
                0.97,
                "",
            ));
            checks.push(Check::at_most(
                name("speed / rated speed"),
                rpm / RATED,
                1.0 + DROOP,
                "",
            ));
            let gap = 100.0 * (crank / load - 1.0).abs();
            checks.push(Check::at_most(
                name("engine torque / geared load"),
                gap,
                5.0,
                "%",
            ));
        }
        for i in 0..2 {
            let name = format!("speed drop from block {} to {}", i + 1, i + 2);
            checks.push(Check::at_least(
                name,
                runs[i][0] - runs[i + 1][0],
                5.0,
                "rpm",
            ));
            let name = format!("added fuel from block {} to {}", i + 1, i + 2);
            checks.push(Check::at_least(
                name,
                runs[i + 1][1] - runs[i][1],
                5.0,
                "mg",
            ));
        }
        checks.push(Check::at_most(
            "engine speed at the end",
            self.rpm(),
            0.0,
            "rpm",
        ));
        let gap = self.gas().map_or(f64::NAN, |gas| {
            let t = &gas.tally;
            let kept = gas.stored() - self.begun;
            100.0
                * ((t.fuel + t.intake - t.exhaust - t.leak - t.wall - t.pipe_wall - t.work - kept)
                    / t.fuel)
                    .abs()
        });
        let made = self.chips.len() as f64 * CHIP.element_product();
        checks.push(Check::at_most(
            "volume of the chips / volume cut",
            100.0 * (made / self.cut - 1.0).abs(),
            0.1,
            "%",
        ));
        checks.push(Check::at_most("energy balance of the gas", gap, 0.1, "%"));
        checks
    }
}
