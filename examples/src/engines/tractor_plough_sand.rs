use super::diesel_pto::smooth;
use super::field::{Chart, Field, Implement, Setup, line, panel};
use super::sound::{self, Track};
use super::tractor_plough::{driveline, gas, train};
use crate::harness::prelude::*;
use crate::vehicles::car_slalom::gear_name;
use molla_granular::{ColliderShape, SdfGrid};
use molla_solvers::granular_coupling::GranularLink;
use molla_vehicle::EngineRun;
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "tractor_plough_sand",
    about: "A diesel tractor pulls a plough through firm soil.",
    look_for: "the wide tyres stay on top while the narrow shares cut in, and the pale soil on top is turned under the red soil from below. Nothing but the grains pushes on wheels and shares.",
    view: View::Fixed(camera([0.0; 3], DISTANCE, YAW, PITCH)),
    seconds: 14.0,
    limits: Limits {
        budget: 6000.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const DISTANCE: f64 = 11.5;
const YAW: f64 = -0.72;
const PITCH: f64 = 0.34;

fn set(name: &str, usual: f64) -> f64 {
    let given = std::env::var(name).ok();
    given.and_then(|v| v.parse().ok()).unwrap_or(usual)
}

fn depth_set() -> f64 {
    set("PLOUGH_DEPTH", 0.19)
}

/// Way of the tractor before the plough goes down, and over which it does, m.
const DOWN: [f64; 2] = [1.6, 1.0];
/// Slip at which the drive is given up, %.
const STUCK: f64 = 30.0;
const RAISED: f64 = 0.10;
const MASS: f64 = 900.0;
/// Centre of the plough and the hitch, from the point on the soil below the rear axle.
const PLOUGH: Vec3 = Vec3::new(-2.35, 0.62, 0.0);
const HITCH: Vec3 = Vec3::new(-0.85, 0.60, 0.0);
/// Tips of the shares from the centre of the plough.
const SHARES: [Vec3; 2] = [Vec3::new(0.80, -0.62, 0.0), Vec3::new(-0.20, -0.62, -0.35)];

/// Width of a share, height of its board, how far it runs back for each metre across, thickness of
/// the board and length of the plate along the uncut soil, m.
const WIDTH: f64 = 0.35;
const HIGH: f64 = 0.42;
const SWEEP: f64 = 1.4;
const PLATE: f64 = 0.12;
const LONG: f64 = 0.85;
/// How much steeper the board stands for each metre across.
const TWIST: f64 = 2.2;
/// Rise of the underside for each metre behind the edge.
const RELIEF: f64 = 0.12;

const BARS: [(&str, Color32); 6] = [
    ("in the fuel", palette::CORAL),
    ("at the crankshaft", palette::LIME),
    ("at the wheels", palette::TEAL),
    ("plough in the soil", palette::AMBER),
    ("tyres in the soil", palette::ROSE),
    ("tractor speeding up", palette::VIOLET),
];

/// How far the board leans back at height `y`: it lifts the soil at its front edge and hangs over
/// it further across, which turns the slice.
fn back(y: f64, z: f64) -> f64 {
    (1.0 - TWIST * z.clamp(0.0, 0.6)) * y - 1.1 * y * y
}

/// How far the board reaches across at height `y`.
fn wing(y: f64) -> f64 {
    WIDTH + 0.8 * (y - 0.05).clamp(0.0, 0.3)
}

/// Distance along the way of travel that makes the board [`PLATE`] thick at height `y`.
fn stretch(y: f64, z: f64) -> f64 {
    let steep = 1.0 - TWIST * z.clamp(0.0, 0.6) - 2.2 * y;
    let swept = SWEEP - TWIST * y;
    (1.0 + swept * swept + steep * steep).sqrt()
}

/// Distance to a share whose tip is the origin: the board and the plate behind it.
fn share(p: Vec3) -> f64 {
    let y = p.y.clamp(0.0, HIGH);
    let face = (p.x + SWEEP * p.z.max(0.0) + back(y, p.z)) / stretch(y, p.z);
    let under = -RELIEF * (p.x + SWEEP * p.z.max(0.0)) - p.y;
    let slab = [under, p.y - HIGH, -p.z, (p.z - wing(p.y)) / 1.28];
    let slab = slab.into_iter().fold(f64::MIN, f64::max);
    let board = slab.max(face).max(-face - PLATE);
    let plate = slab
        .max(face + 0.5 * PLATE)
        .max(-p.x - LONG)
        .max(p.z - PLATE);
    board.min(plate)
}

/// Distance ahead of the boards and edges of the shares.
fn ahead(p: Vec3) -> f64 {
    let of = |tip: &Vec3| {
        let q = p - *tip;
        let front = q.x + SWEEP * q.z.max(0.0) + back(q.y.clamp(0.0, HIGH), q.z) > 0.0;
        let across = (0.0..WIDTH).contains(&q.z);
        if front && across {
            share(q)
        } else {
            f64::INFINITY
        }
    };
    SHARES.iter().map(of).fold(f64::INFINITY, f64::min)
}

/// Depth of the shares after the tractor has gone `way`, m.
fn depth(way: f64) -> f64 {
    (depth_set() + RAISED) * smooth(((way - DOWN[0]) / DOWN[1]).clamp(0.0, 1.0)) - RAISED
}

/// Draught of the plough by ASABE D497 in medium soil, N.
fn standard(depth: f64, speed: f64) -> f64 {
    let kmh = 3.6 * speed;
    let wide = WIDTH * SHARES.len() as f64;
    0.70 * (652.0 + 5.1 * kmh * kmh) * wide * 100.0 * depth.max(0.0)
}

struct TractorPloughSand {
    field: Field,
    sound: Track,
    power: [f64; 6],
    /// Time, pull of the plough and that of the standard in kN, engine speed in rpm, slip in % and
    /// depth in cm.
    log: Vec<[f64; 6]>,
    /// Place at which slip and depth of the treads are printed next, m.
    next: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let setup = Setup {
        driveline: driveline()?,
        ballast: 2000.0,
        speed: 1.6,
        topsoil: 0.12,
        pto: 0.0,
        slip: 0.02,
        watched: 5.0..6.0,
    };
    let field = Field::new(setup, |world, soil, tractor, axle| {
        let up = Vec3::Y * RAISED;
        let inertia = rigid::box_inertia(MASS, Vec3::new(1.2, 0.3, 0.45));
        let pose = Transform::from_translation(axle + PLOUGH + up);
        let body = rigid::body(world, pose, MASS, inertia)?;
        let lift = rigid::joint(
            world,
            Some(tractor.chassis),
            body,
            JointType::Prismatic,
            axle + HITCH + up,
            Vec3::Y,
        )?;
        let low = [-1.2, -0.09, -0.09];
        let grid = SdfGrid::from_fn(low, [0.09, HIGH as f32 + 0.09, 0.71], 0.015, |p| {
            share(Vec3::from_array(p.to_array().map(f64::from))) as f32
        });
        let sdf = soil.world_mut().add_sdf(grid)?;
        let link = |tip: &Vec3| {
            GranularLink::new(body, ColliderShape::Grid { sdf })
                .with_local(Transform::from_translation(*tip))
                .with_friction(0.4)
        };
        Ok(Implement {
            body,
            lift,
            links: SHARES.iter().map(link).collect(),
            parts: Vec::new(),
            foot: Vec3::new(0.0, SHARES[0].y, 0.0),
            last: SHARES[1].x,
            ahead,
            raised: RAISED,
        })
    })?;
    Ok(Box::new(TractorPloughSand {
        field,
        sound: Track::default(),
        power: [0.0; 6],
        log: Vec::new(),
        next: 5.0,
    }))
}

impl TractorPloughSand {
    fn stations(&self) -> Result<[f64; 6]> {
        let fuel = gas(&self.field.tractor)?.tally.fuel - self.field.begun.fuel;
        let p = self.field.passed;
        Ok([
            fuel,
            p.crank,
            p.wheels,
            p.tool,
            p.tread,
            self.field.energy()?,
        ])
    }

    fn plots(&self) -> Panel {
        // The standard for soils of other texture, from the logged one for medium soil.
        let norm = |texture: f64| {
            let points = self.log.iter().map(|p| (p[0], p[2] * texture / 0.70));
            (points.collect(), 3.0, palette::GRAPHITE)
        };
        let charts = vec![
            Chart {
                heading: "pull, kN; grey: ASABE for fine, medium, coarse soil",
                range: [0.0, 25.0],
                marks: &[0.0, 10.0, 20.0],
                lines: vec![
                    norm(1.0),
                    norm(0.70),
                    norm(0.45),
                    line(&self.log, 1, 4.0, palette::AMBER),
                ],
            },
            Chart {
                heading: "slip of the rear wheels, %",
                range: [0.0, 70.0],
                marks: &[0.0, 20.0, 40.0, 60.0],
                lines: vec![line(&self.log, 4, 4.0, palette::ROSE)],
            },
            Chart {
                heading: "depth of the plough, cm",
                range: [0.0, 32.0],
                marks: &[0.0, 10.0, 20.0, 30.0],
                lines: vec![line(&self.log, 5, 4.0, palette::CORAL)],
            },
            Chart {
                heading: "engine speed, rpm",
                range: [0.0, 2600.0],
                marks: &[0.0, 1000.0, 2000.0],
                lines: vec![line(&self.log, 3, 4.0, palette::LIME)],
            },
        ];
        panel(&BARS, &self.power, charts, self.field.time)
    }

    fn draw_share(canvas: &mut Canvas, pose: &Transform) {
        let (rows, columns) = (12, 8);
        let at = |j: usize, k: usize, rear: bool| {
            let y = HIGH * j as f64 / rows as f64;
            let z = wing(y) * k as f64 / columns as f64;
            let thick = if rear { PLATE * stretch(y, z) } else { 0.0 };
            let far = back(y, z) + thick;
            let y = if rear { y.max(RELIEF * far) } else { y };
            pose.transform_point(Vec3::new(-SWEEP * z - far, y, z))
        };
        let inside = 0.5 * (at(rows / 2, columns / 2, false) + at(rows / 2, columns / 2, true));
        for j in 0..rows {
            for k in 0..columns {
                for rear in [false, true] {
                    let corners = [(j, k), (j, k + 1), (j + 1, k + 1), (j + 1, k)];
                    let quad = corners.map(|(j, k)| at(j, k, rear));
                    canvas.quad(quad, at(j, k, !rear), palette::CORAL);
                }
            }
        }
        let mut edge = |a: (usize, usize), b: (usize, usize)| {
            let quad = [
                at(a.0, a.1, false),
                at(b.0, b.1, false),
                at(b.0, b.1, true),
                at(a.0, a.1, true),
            ];
            canvas.quad(quad, inside, palette::CORAL);
        };
        for j in 0..rows {
            edge((j, 0), (j + 1, 0));
            edge((j, columns), (j + 1, columns));
        }
        for k in 0..columns {
            edge((0, k), (0, k + 1));
            edge((rows, k), (rows, k + 1));
        }
        let low = RELIEF * LONG;
        let half = Vec3::new(0.5 * (LONG - 0.2), 0.5 * (HIGH - low), 0.5 * PLATE);
        let middle = pose.transform_point(Vec3::new(half.x - LONG, low + half.y, half.z));
        canvas.cuboid(Transform::new(middle, pose.rotation), half, palette::CORAL);
    }

    fn draw_plough(&self, canvas: &mut Canvas) -> Result<()> {
        let scene = &self.field.world.scene;
        let pose = scene.body_pose(self.field.tool.body)?;
        let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y, z));
        let chassis = self.field.tractor.pose(&self.field.world);
        let spec = &self.field.tractor.spec;
        let base = Vec3::new(spec.com_ahead, spec.com_height, 0.0);
        let held = |x: f64, y: f64, z: f64| chassis.transform_point(Vec3::new(x, y, z) - base);
        let mut bar = |a: Vec3, b: Vec3, r: f64, colour| {
            canvas.cylinder(a, b, r, colour);
            canvas.ball(a, r, colour);
            canvas.ball(b, r, colour);
        };
        let front = 1.15;
        for z in [-0.35, 0.35] {
            bar(held(-0.35, 0.62, z), at(front, 0.05, z), 0.04, palette::SKY);
        }
        bar(
            held(-0.35, 1.05, 0.0),
            at(front, 0.48, 0.0),
            0.04,
            palette::SKY,
        );
        for z in [-0.35, 0.35] {
            bar(
                at(front, 0.05, z),
                at(front, 0.48, 0.0),
                0.05,
                palette::AMBER,
            );
        }
        bar(
            at(front, 0.05, -0.35),
            at(front, 0.05, 0.35),
            0.05,
            palette::AMBER,
        );
        bar(
            at(front, 0.12, 0.06),
            at(-1.1, 0.12, -0.42),
            0.07,
            palette::AMBER,
        );
        for tip in SHARES {
            let foot = tip + Vec3::new(-0.55, HIGH - 0.06, 0.5 * PLATE);
            let head = Vec3::new(foot.x, 0.12, foot.z - 0.05);
            bar(
                at(foot.x, foot.y, foot.z),
                at(head.x, head.y, head.z),
                0.05,
                palette::AMBER,
            );
        }
        for tip in SHARES {
            let place = Transform::new(pose.transform_point(tip), pose.rotation);
            Self::draw_share(canvas, &place);
        }
        Ok(())
    }
}

impl Scene for TractorPloughSand {
    fn step(&mut self, dt: f64) -> Result<()> {
        let before = self.stations()?;
        self.field.advance(dt, depth, |_, _, _, _| {})?;
        let now = self.stations()?;
        let blend = 1.0 - (-dt / 0.4).exp();
        for ((mean, now), before) in self.power.iter_mut().zip(now).zip(before) {
            *mean += blend * ((now - before) / dt - *mean);
        }
        let field = &mut self.field;
        let rate = field.engine_speed() / (2.0 * TAU);
        if let Some(p) = &mut field.tractor.vehicle.powertrain
            && let EngineRun::Cylinders(gas) = &mut p.state.engine
        {
            self.sound.take(gas, rate * gas.chambers.len() as f64);
        }
        self.log.push([
            field.time,
            -1e-3 * field.loads[4].x,
            1e-3 * standard(field.depth(), field.speed()),
            field.engine_speed() * 60.0 / TAU,
            100.0 * field.slip(),
            100.0 * field.depth(),
        ]);
        let recent = self.log.iter().rev().take(15);
        if field.time > 2.0 && recent.clone().all(|p| p[4] > STUCK) {
            return Err(format!(
                "the wheels slip by more than {STUCK} % at {:.1} m",
                field.axle()
            )
            .into());
        }
        let way = field.axle();
        if way >= self.next {
            let slip = recent.map(|p| p[4]).sum::<f64>() / 15.0;
            let sunk = field.sunk()?.map(|d| 100.0 * d);
            println!(
                "== at {way:.0} m: slip {slip:.1} %, rear treads {:.1} and {:.1} cm, {} tiles awake",
                sunk[2], sunk[3], field.soil.awake[1]
            );
            self.next += 5.0;
        }
        if self.log.len().is_multiple_of(12) {
            let on = field.loads;
            let sunk = field.sunk()?.map(|d| 100.0 * d);
            println!(
                "t {:.2} axle {:.2} speed {:.2} rpm {:.0} gear {:?} slip {:.3} depth {:.3} | plough {:.1} {:.1} kN | wheels x {:.1} {:.1} {:.1} {:.1} y {:.1} {:.1} {:.1} {:.1} | treads cm {:.1} {:.1} {:.1} {:.1} | awake {}",
                field.time,
                field.axle(),
                field.speed(),
                field.engine_speed() * 60.0 / TAU,
                train(&field.tractor)?.state.gear,
                field.slip(),
                field.depth(),
                -1e-3 * on[4].x,
                1e-3 * on[4].y,
                1e-3 * on[0].x,
                1e-3 * on[1].x,
                1e-3 * on[2].x,
                1e-3 * on[3].x,
                1e-3 * on[0].y,
                1e-3 * on[1].y,
                1e-3 * on[2].y,
                1e-3 * on[3].y,
                sunk[0],
                sunk[1],
                sunk[2],
                sunk[3],
                field.soil.awake[1],
            );
        }
        Ok(())
    }

    fn sound(&self, frames: &[f64]) -> Vec<[f32; 2]> {
        sound::loud(self.sound.film(frames))
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let axle = self.field.axle();
        let aim = Vec3::new(axle - 1.7, 0.70, 0.0);
        canvas.focus = Some(aim);
        canvas.locked = true;
        canvas.side = Some(0.36);
        canvas.camera = Some(camera([0.0; 3], DISTANCE, YAW, PITCH));
        let eye = Vec3::new(
            YAW.sin() * PITCH.cos(),
            PITCH.sin(),
            YAW.cos() * PITCH.cos(),
        );
        canvas.hero(|canvas| {
            let drawn = self.field.draw(canvas, aim + eye * DISTANCE, eye);
            drawn.and(self.draw_plough(canvas)).ok();
        });
        canvas.panel_with(|| self.plots());
        let field = &self.field;
        let gear = train(&field.tractor).map(|p| gear_name(p.state.gear));
        canvas.text("real speed".to_string());
        canvas.text(format!(
            "{:4.1} km/h, gear {}",
            3.6 * field.speed(),
            gear.unwrap_or_default()
        ));
        canvas.text(format!("slip {:3.0} %", 100.0 * field.slip()));
        canvas.text(format!(
            "plough {:3.0} cm deep",
            100.0 * field.depth().max(0.0)
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.field.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.field.finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let field = &self.field;
        let s = field.steady;
        let mut deepest = f64::NAN;
        field.behind().ok();
        if let Ok(w) = field.worked() {
            deepest = w.deep;
            println!(
                "furrow: open {:.3} deep {:.2} wide, soil moved {:.3} deep {:.2} wide; shares {:.3} deep\nturned: {:.2} of the deep soil lies higher, {:.2} of the top beside the furrow is from below",
                w.open,
                w.wide,
                w.deep,
                w.cut,
                s.depth / s.time,
                w.raised,
                w.brown
            );
            for (name, strips) in ["3 to 12", "12 to 30"].iter().zip(w.firm) {
                let strips = strips.map(|s| format!("{s:.2}")).join(" ");
                println!("cohesion left {name} cm deep, every 20 cm across: {strips}");
            }
        }
        println!(
            "at depth for {:.2} s: slip {:.3}, grip / load {:.3}, load {:.1} of {:.1} kN, plough {:.1} kN, standard {:.1} kN",
            s.time,
            s.slip / s.time,
            s.grip / s.load,
            1e-3 * s.load / s.time,
            1e-3 * field.weight(),
            1e-3 * s.hitch[1] / s.time,
            1e-3 * standard(s.depth / s.time, field.speed()),
        );
        let mut checks = field.checks();
        checks.push(Check::at_least(
            "deepest soil that moved / depth of the shares",
            deepest / (s.depth / s.time),
            1.0,
            "",
        ));
        let end = field.time;
        let late = || self.log.iter().filter(|p| p[0] > end - 3.0);
        let span = |k: usize| {
            let low = late().map(|p| p[k]).fold(f64::MAX, f64::min);
            [low, late().map(|p| p[k]).fold(f64::MIN, f64::max)]
        };
        let (slip, depth, set) = (span(4), span(5), 100.0 * depth_set());
        checks.extend([
            Check::at_most(
                "change of the slip, last 3 s",
                slip[1] - slip[0],
                5.0,
                "points",
            ),
            Check::at_most("largest slip, last 3 s", slip[1], 35.0, "%"),
            Check::at_most(
                "depth off the one set, last 3 s",
                (depth[1] - set).max(set - depth[0]),
                2.0,
                "cm",
            ),
        ]);
        checks
    }
}
