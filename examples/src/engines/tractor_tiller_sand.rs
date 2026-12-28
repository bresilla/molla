use super::diesel_pto::smooth;
use super::field::{Chart, Field, Implement, Setup, line, panel};
use super::sound::{self, Track};
use super::tractor_plough::{driveline, gas};
use crate::harness::prelude::*;
use molla_granular::{ColliderShape, SdfGrid};
use molla_solvers::granular_coupling::GranularLink;
use molla_vehicle::{Driveline, EngineRun, Pto, ShaftLine, ShaftStage, StageKind};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

pub const SPEC: Spec = Spec {
    name: "tractor_tiller_sand",
    about: "A diesel tractor drives a rotary tiller over its power take-off.",
    look_for: "the shaft from the tractor, the gearbox and the chain turn the discs with the red blades; they cut the firm soil bite by bite and throw it back. Most of the engine's power goes over the shaft, not over the wheels. The loosened soil lies higher here than in a real field: a loose layer 25 cm deep came to rest 25 mm too high in a test.",
    view: View::Fixed(camera([0.0; 3], 10.0, -0.80, 0.38)),
    seconds: 23.0,
    limits: Limits {
        budget: 30000.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

/// Where the camera stands from a time on until it leaves for the next place: time, s, point it
/// looks at from the soil below the rear axle, m, distance, m, turn from the side to the back and
/// angle above the ground.
struct Stand(f64, [f64; 3], f64, f64, f64);

/// The whole tractor, the shaft from above, the rotor from the other side, and low beside the heap.
const STANDS: [Stand; 7] = [
    Stand(2.0, [-1.0, 0.35, 0.0], 10.0, -0.80, 0.38),
    Stand(3.6, [-1.25, 0.35, 0.25], 3.4, -0.50, 0.68),
    Stand(8.0, [-1.25, 0.35, 0.25], 3.4, -0.50, 0.68),
    Stand(10.5, [-1.8, 0.25, 0.0], 6.8, -3.30, 0.36),
    Stand(13.5, [-1.8, 0.25, 0.0], 6.8, -3.30, 0.36),
    LOW,
    Stand(19.5, LOW.1, LOW.2, LOW.3, LOW.4),
];
/// Low beside the tilled soil.
const LOW: Stand = Stand(16.0, [-2.6, 0.1, 0.0], 4.6, -0.30, 0.09);
/// When the camera shows the whole strip, s.
const BACK: f64 = 22.0;

/// The stand of the camera at a time.
fn stand(time: f64) -> Stand {
    let last = Stand(BACK, [-12.0, 0.0, 0.0], 38.0, -0.35, 0.45);
    let next = STANDS.iter().position(|s| time < s.0);
    let i = next.unwrap_or(STANDS.len()).max(1);
    let (a, b) = (&STANDS[i - 1], STANDS.get(i).unwrap_or(&last));
    let share = smooth((time - a.0) / (b.0 - a.0));
    let mix = |a: f64, b: f64| a + (b - a) * share;
    // on its way round behind the tractor it aims higher, so that the cab stays below the title
    let behind = if b.0 == LOW.0 {
        (PI * share).sin().powi(2)
    } else {
        0.0
    };
    let aim = std::array::from_fn(|k| mix(a.1[k], b.1[k]) + [0.0, 0.7, 0.0][k] * behind);
    let distance = a.2 * (b.2 / a.2).powf(share);
    Stand(time, aim, distance, mix(a.3, b.3), mix(a.4, b.4))
}

/// The stand for a picture. `VIEWS` takes the pictures in turn from the places it lists: moments
/// of the camera's path in s, `low` beside the tilled soil, `under` below the tractor, `whole` as at
/// the end of the film, with the tractor where it is.
fn view(time: f64, picture: usize, axle: f64) -> Stand {
    let views = std::env::var("VIEWS").unwrap_or_default();
    let views: Vec<_> = views.split(',').filter(|v| !v.is_empty()).collect();
    match views.get(picture % views.len().max(1)) {
        None => stand(time),
        Some(&"low") => LOW,
        Some(&"under") => Stand(time, [1.4, 0.1, 0.0], 4.6, 0.15, 0.07),
        Some(&"whole") => Stand(time, [15.0 - axle, 0.0, 0.0], 38.0, -0.35, 0.45),
        Some(moment) => stand(moment.parse().unwrap_or(time)),
    }
}

const DEPTH: f64 = 0.15;
const RAISED: f64 = 0.12;
/// Way of the tractor before the tiller goes down, and over which it does, m.
const DOWN: [f64; 2] = [0.9, 0.8];
const SPEED: f64 = 1.08;
const FRAME_MASS: f64 = 420.0;
const ROTOR_MASS: f64 = 110.0;
/// Radius at the tips of the blades and width of the rotor, m.
const RADIUS: f64 = 0.25;
const WIDTH: f64 = 1.8;
const DISCS: usize = 7;
/// Blades on each side of a disc.
const BLADES: usize = 3;
/// Half extents of the shank and of the foot of a blade, m.
const SHANK: Vec3 = Vec3::new(0.085, 0.02, 0.02);
const FOOT: Vec3 = Vec3::new(0.02, 0.035, 0.055);
/// Centre of the rotor from the point on the soil below the rear axle, its lowest tip on the soil.
const ROTOR: Vec3 = Vec3::new(-1.55, RADIUS, 0.0);
const HITCH: Vec3 = Vec3::new(-0.85, 0.60, 0.0);
/// The gearbox and the outer shaft that carries the upper chain wheel, from the rotor.
const BOX: Vec3 = Vec3::new(0.05, 0.42, 0.0);
const SIDE: f64 = 0.5 * WIDTH + 0.09;
/// Teeth of the chain wheels and distance from tooth to tooth, m.
const TEETH: [usize; 2] = [11, 27];
const PITCH_CHAIN: f64 = 0.0222;

const POWER_TAKE_OFF: Pto = Pto {
    ratio: 2200.0 / 540.0,
    efficiency: 0.97,
    stiffness: 400.0,
    capacity: 900.0,
};

const BARS: [(&str, Color32); 5] = [
    ("in the fuel", palette::CORAL),
    ("at the crankshaft", palette::LIME),
    ("shaft to the tiller", palette::VIOLET),
    ("at the wheels", palette::TEAL),
    ("tiller in the soil", palette::AMBER),
];

fn shafts(bend: f64) -> std::result::Result<ShaftLine, &'static str> {
    let stage = |kind, efficiency, inertia, stiffness: f64, damping| ShaftStage {
        kind,
        efficiency,
        inertia,
        stiffness,
        damping,
    };
    let joint = |phase| StageKind::Universal { bend, phase };
    ShaftLine::new(vec![
        stage(joint(0.0), 0.995, 0.04, 2.0e4, 8.0),
        stage(joint(FRAC_PI_2), 0.995, 0.03, 4.0e4, 8.0),
        stage(StageKind::Gear { ratio: 1.0 }, 0.97, 0.05, 4.0e4, 8.0),
        stage(
            StageKind::Chain {
                ratio: TEETH[1] as f64 / TEETH[0] as f64,
            },
            0.97,
            0.05,
            6.0e4,
            60.0,
        ),
    ])
}

/// Turn of a blade about the axle, its place along it, and the side its foot points to.
fn blades() -> impl Iterator<Item = (f64, f64, f64)> {
    let gap = WIDTH / DISCS as f64;
    (0..DISCS).flat_map(move |d| {
        let middle = (d as f64 + 0.5) * gap - 0.5 * WIDTH;
        let first = 0.61 * d as f64;
        [-1.0, 1.0].into_iter().flat_map(move |side: f64| {
            (0..BLADES).map(move |b| {
                let turn = TAU * (b as f64 + 0.25 * (side + 1.0)) / BLADES as f64;
                (first + turn, middle, side)
            })
        })
    })
}

/// Shank and foot of a blade in the frame of the rotor.
fn blade((turn, middle, side): (f64, f64, f64)) -> [(Transform, Vec3); 2] {
    let turn = Quat::from_rotation_z(turn);
    let at = |r: f64, z: f64| Transform::new(turn * Vec3::X * r + Vec3::Z * (middle + z), turn);
    [
        (at(RADIUS - 0.02 - SHANK.x, side * SHANK.z), SHANK),
        (at(RADIUS - FOOT.x, side * FOOT.z), FOOT),
    ]
}

fn rotor() -> SdfGrid {
    let boxes: Vec<_> = blades().flat_map(blade).collect();
    let gap = WIDTH / DISCS as f64;
    let reach = [RADIUS + 0.06, RADIUS + 0.06, 0.5 * WIDTH + 0.06].map(|x| x as f32);
    SdfGrid::from_fn(reach.map(|x| -x), reach, 0.012, |p| {
        let p = Vec3::from_array(p.to_array().map(f64::from));
        let round = |radius: f64, middle: f64, half: f64| {
            let (out, side) = (p.x.hypot(p.y) - radius, (p.z - middle).abs() - half);
            out.max(0.0).hypot(side.max(0.0)) + out.max(side).min(0.0)
        };
        let discs = (0..DISCS).map(|d| round(0.12, (d as f64 + 0.5) * gap - 0.5 * WIDTH, 0.02));
        let solid = discs.fold(round(0.05, 0.0, 0.5 * WIDTH), f64::min);
        let blades = boxes.iter().map(|(pose, half)| {
            let q = pose.inverse_transform_point(p).abs() - *half;
            q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
        });
        blades.fold(solid, f64::min) as f32
    })
}

/// Distance ahead of the circle of the blades' tips, which presses on the firm soil.
fn ahead(p: Vec3) -> f64 {
    let q = p + Vec3::Y * 0.3;
    if q.x > 0.0 && q.z.abs() < 0.5 * WIDTH - 0.05 {
        q.x.hypot(q.y) - RADIUS
    } else {
        f64::INFINITY
    }
}

/// Depth of the tips after the tractor has gone `way`, m.
fn depth(way: f64) -> f64 {
    if std::env::var_os("LIFTED").is_some() {
        return -RAISED;
    }
    (DEPTH + RAISED) * smooth(((way - DOWN[0]) / DOWN[1]).clamp(0.0, 1.0)) - RAISED
}

fn gears() -> Result<Driveline> {
    let mut line = driveline()?;
    line.gearbox.forward = vec![5.45 * 1.6 * 1.24 / SPEED; 2];
    line.pto = Some(POWER_TAKE_OFF);
    Ok(line)
}

struct TractorTillerSand {
    field: Field,
    rotor: BodyHandle,
    sound: Track,
    power: [f64; 5],
    /// Work of the power take-off, of the end of the line on the rotor, and lost between, J.
    shaft: [f64; 3],
    line: ShaftLine,
    /// Work into and out of each stage, lost in its teeth or joint, and in its twist, J.
    stages: [[f64; 4]; 4],
    /// Time, power of the shaft and of the wheels in kW, pull at the hitch in kN, speed of the
    /// rotor in rpm.
    log: Vec<[f64; 5]>,
    /// Time and torque in the shaft from the tractor, N m, in every step.
    twist: Vec<[f64; 2]>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut turning = None;
    let setup = Setup {
        driveline: gears()?,
        ballast: 0.0,
        speed: SPEED,
        topsoil: 0.03,
        pto: 0.0,
        slip: 0.02,
        watched: 5.0..6.0,
    };
    let mut field = Field::new(setup, |world, soil, tractor, axle| {
        let up = axle + Vec3::Y * RAISED;
        let inertia = rigid::box_inertia(FRAME_MASS, Vec3::new(0.4, 0.3, 0.9));
        let pose = Transform::from_translation(up + ROTOR + Vec3::Y * 0.3);
        let body = rigid::body(world, pose, FRAME_MASS, inertia)?;
        let lift = rigid::joint(
            world,
            Some(tractor.chassis),
            body,
            JointType::Prismatic,
            up + HITCH,
            Vec3::Y,
        )?;
        let across = ROTOR_MASS * (3.0 * RADIUS * RADIUS + WIDTH * WIDTH) / 12.0;
        let round = 0.35 * ROTOR_MASS * RADIUS * RADIUS;
        let pose = Transform::from_translation(up + ROTOR);
        let inertia = Vec3::new(across, across, round);
        let rotor_body = rigid::body(world, pose, ROTOR_MASS, inertia)?;
        let spin = rigid::joint(
            world,
            Some(body),
            rotor_body,
            JointType::Revolute,
            up + ROTOR,
            -Vec3::Z,
        )?;
        turning = Some((rotor_body, spin));
        let sdf = soil.world_mut().add_sdf(rotor())?;
        let link = GranularLink::new(rotor_body, ColliderShape::Grid { sdf }).with_friction(0.4);
        Ok(Implement {
            body,
            lift,
            links: vec![link],
            parts: vec![rotor_body],
            foot: Vec3::Y * (-0.3 - RADIUS),
            last: -RADIUS,
            ahead,
            raised: RAISED,
        })
    })?;
    let (rotor, spin) = turning.ok_or("the tiller has no rotor")?;
    // The joints stay bent as they are at working depth.
    let (from, to) = shaft_ends(DEPTH);
    let run = to - from;
    let bend = (run.y / run.x).atan();
    let line = shafts(bend)?;
    let vehicle = field.tractor.vehicle.clone();
    field.tractor.vehicle = vehicle.with_pto_line(spin, line.clone())?;
    Ok(Box::new(TractorTillerSand {
        field,
        rotor,
        sound: Track::default(),
        power: [0.0; 5],
        shaft: [0.0; 3],
        line,
        stages: [[0.0; 4]; 4],
        log: Vec::new(),
        twist: Vec::new(),
    }))
}

/// Ends of the shaft between tractor and tiller, from the point on the soil below the rear axle.
fn shaft_ends(depth: f64) -> (Vec3, Vec3) {
    let box_front = ROTOR + BOX + Vec3::new(0.16, -depth, 0.0);
    (Vec3::new(-0.30, 0.62, 0.0), box_front)
}

/// Outline of the chain around both wheels: a point after `s` of its length `whole`, in the plane
/// of the wheels, with the upper wheel at `BOX` and the lower one on the rotor.
struct Loop {
    centres: [Vec3; 2],
    radii: [f64; 2],
    /// Angle of the points where the chain leaves the wheels, on both sides.
    touch: [f64; 2],
    whole: f64,
}

impl Loop {
    fn new() -> Self {
        let radii = TEETH.map(|n| n as f64 * PITCH_CHAIN / TAU);
        let centres = [BOX.with_z(SIDE), Vec3::Z * SIDE];
        let line = centres[0] - centres[1];
        let (far, middle) = (line.length(), line.y.atan2(line.x));
        let open = ((radii[1] - radii[0]) / far).acos();
        let straight = (far * far - (radii[1] - radii[0]).powi(2)).sqrt();
        let arcs = 2.0 * open * radii[0] + (TAU - 2.0 * open) * radii[1];
        Self {
            centres,
            radii,
            touch: [middle - open, middle + open],
            whole: 2.0 * straight + arcs,
        }
    }

    fn at(&self, s: f64) -> Vec3 {
        let mut s = s.rem_euclid(self.whole);
        let [low, high] = self.touch;
        let on =
            |i: usize, a: f64| self.centres[i] + Vec3::new(a.cos(), a.sin(), 0.0) * self.radii[i];
        let upper = (high - low) * self.radii[0];
        if s < upper {
            return on(0, low + s / self.radii[0]);
        }
        s -= upper;
        let straight = (on(1, high) - on(0, high)).length();
        if s < straight {
            return on(0, high).lerp(on(1, high), s / straight);
        }
        s -= straight;
        let lower = (TAU - (high - low)) * self.radii[1];
        if s < lower {
            return on(1, high + s / self.radii[1]);
        }
        on(1, low).lerp(on(0, low), (s - lower) / straight)
    }
}

impl TractorTillerSand {
    fn stations(&self) -> Result<[f64; 5]> {
        let fuel = gas(&self.field.tractor)?.tally.fuel - self.field.begun.fuel;
        let p = self.field.passed;
        Ok([fuel, p.crank, self.shaft[0], p.wheels, p.tool])
    }

    fn plots(&self) -> Panel {
        let charts = vec![
            Chart {
                heading: "power over the shaft (violet) and the wheels, kW",
                range: [-10.0, 90.0],
                marks: &[0.0, 30.0, 60.0],
                lines: vec![
                    line(&self.log, 2, 4.0, palette::TEAL),
                    line(&self.log, 1, 4.0, palette::VIOLET),
                ],
            },
            Chart {
                heading: "pull in kN, below 0 the blades push the tractor",
                range: [-12.0, 12.0],
                marks: &[-10.0, 0.0, 10.0],
                lines: vec![line(&self.log, 3, 4.0, palette::AMBER)],
            },
            Chart {
                heading: "torque in the shaft from the tractor, N m",
                range: [-600.0, 1800.0],
                marks: &[0.0, 500.0, 1000.0],
                lines: vec![line(&self.twist, 1, 2.0, palette::VIOLET)],
            },
            Chart {
                heading: "speed of the rotor, rpm",
                range: [0.0, 280.0],
                marks: &[0.0, 100.0, 200.0],
                lines: vec![line(&self.log, 4, 4.0, palette::CORAL)],
            },
        ];
        panel(&BARS, &self.power, charts, self.field.time)
    }

    fn draw_wheel(canvas: &mut Canvas, hub: Transform, teeth: usize, colour: Color32) {
        let radius = teeth as f64 * PITCH_CHAIN / TAU;
        let across = hub.rotation * Vec3::Z;
        let ends = [hub.position - across * 0.012, hub.position + across * 0.012];
        canvas.rod(ends[0], ends[1], radius - 0.008, 40, colour);
        for i in 0..teeth {
            let turn = Quat::from_rotation_z(TAU * i as f64 / teeth as f64);
            let turn = hub.rotation * turn;
            let pose = Transform::new(hub.position + turn * Vec3::X * radius, turn);
            canvas.cuboid(pose, Vec3::new(0.010, 0.007, 0.011), colour);
        }
        for i in 0..3 {
            let turn = hub.rotation * Quat::from_rotation_z(TAU * i as f64 / 3.0);
            let at = hub.position + turn * Vec3::X * (0.55 * radius) + across * 0.008;
            let half = Vec3::new(0.2 * radius, 0.1 * radius, 0.010);
            canvas.cuboid(Transform::new(at, turn), half, palette::GRAPHITE);
        }
    }

    fn draw_tiller(&self, canvas: &mut Canvas) -> Result<()> {
        let field = &self.field;
        let frame = field.world.scene.body_pose(field.tool.body)?;
        let turning = field.world.scene.body_pose(self.rotor)?;
        let hub = |p: Vec3| frame.transform_point(p - Vec3::Y * 0.3);
        let across = frame.rotation * Vec3::Z;
        let end = across * (0.5 * WIDTH);
        let axle = turning.position;
        canvas.rod(axle - end, axle + across * SIDE, 0.05, 24, palette::STEEL);
        let gap = WIDTH / DISCS as f64;
        for d in 0..DISCS {
            let middle = axle + across * ((d as f64 + 0.5) * gap - 0.5 * WIDTH);
            let half = across * 0.02;
            canvas.rod(middle - half, middle + half, 0.12, 32, palette::LIME);
        }
        for (pose, half) in blades().flat_map(blade) {
            canvas.cuboid(turning.compose(&pose), half, palette::CORAL);
        }
        let state = field.tractor.vehicle.pto_line().ok_or("no shaft line")?;
        let [first, second, bevel, chain] = [0, 1, 2, 3].map(|i| state[i].angle);
        let chassis = field.tractor.pose(&field.world);
        let spec = &field.tractor.spec;
        let base = Vec3::new(spec.com_ahead, spec.com_height, 0.0);
        let from = chassis.transform_point(shaft_ends(0.0).0 - base);
        let to = hub(BOX + Vec3::X * 0.16);
        let mut shaft = |a: Vec3, b: Vec3, r: f64, turn: f64, colour| {
            canvas.rod(a, b, r, 24, colour);
            let along = (b - a).normalize();
            let straight = Quat::from_rotation_arc(Vec3::X, along);
            for share in [0.10, 0.90] {
                for k in 0..2 {
                    let turn = straight * Quat::from_rotation_x(turn + 0.5 * TAU * k as f64);
                    let mark = a.lerp(b, share) + turn * Vec3::Y * (1.3 * r);
                    let half = Vec3::new(0.035, 0.5 * r, 0.8 * r);
                    canvas.cuboid(Transform::new(mark, turn), half, palette::GRAPHITE);
                }
            }
        };
        shaft(from + Vec3::X * 0.20, from, 0.035, first[0], palette::LIME);
        shaft(from, to, 0.035, first[1], palette::VIOLET);
        let inside = hub(BOX + Vec3::X * 0.05);
        shaft(to, inside, 0.030, second[1], palette::SKY);
        let side = hub(BOX.with_z(SIDE));
        shaft(hub(BOX), side, 0.030, bevel[1], palette::AMBER);
        for joint in [from, to] {
            canvas.ball(joint, 0.055, palette::STEEL);
        }
        let turned = |angle: f64| frame.rotation * Quat::from_rotation_z(-angle);
        let upper = Transform::new(side, turned(chain[0]));
        Self::draw_wheel(canvas, upper, TEETH[0], palette::AMBER);
        let lower = Transform::new(axle + across * SIDE, turning.rotation);
        Self::draw_wheel(canvas, lower, TEETH[1], palette::AMBER);
        let round = Loop::new();
        let links = (round.whole / PITCH_CHAIN).round() as usize;
        let step = round.whole / links as f64;
        let run = -chain[0] * TEETH[0] as f64 * PITCH_CHAIN / TAU;
        for i in 0..links {
            let ends = [0.12, 0.88].map(|k| hub(round.at(run + (i as f64 + k) * step)));
            let colour = [palette::ROSE, palette::IVORY][usize::from(i % 4 == 0)];
            canvas.cylinder(ends[0], ends[1], 0.013, colour);
        }
        let block = |canvas: &mut Canvas, at: Vec3, half: Vec3, colour| {
            canvas.cuboid(Transform::new(hub(at), frame.rotation), half, colour);
        };
        let box_half = Vec3::new(0.10, 0.10, 0.11);
        block(canvas, BOX - Vec3::X * 0.02, box_half, palette::SKY);
        for side in [-1.0, 1.0] {
            let z = side * (0.5 * WIDTH + 0.03);
            let half = Vec3::new(0.05, 0.26, 0.012);
            block(canvas, Vec3::new(0.0, 0.24, z), half, palette::SKY);
        }
        let beam = Vec3::new(0.04, 0.03, 0.5 * WIDTH + 0.03);
        block(canvas, Vec3::new(0.0, 0.53, 0.0), beam, palette::SKY);
        let held = |x: f64, y: f64, z: f64| chassis.transform_point(Vec3::new(x, y, z) - base);
        for z in [-0.35, 0.35] {
            let end = hub(Vec3::new(0.0, 0.53, z));
            canvas.cylinder(held(-0.35, 0.55, z), end, 0.035, palette::SKY);
        }
        let top = hub(Vec3::new(0.0, 0.56, 0.0));
        canvas.cylinder(held(-0.35, 1.05, 0.0), top, 0.035, palette::SKY);
        Ok(())
    }
}

impl Scene for TractorTillerSand {
    fn step(&mut self, dt: f64) -> Result<()> {
        let before = self.stations()?;
        self.field.pto = ((self.field.time - 0.05) / 0.6).clamp(0.0, 1.0);
        let shaft = &mut self.shaft;
        let stages = &mut self.stages;
        let (twist, mut time) = (&mut self.twist, self.field.time);
        self.field.advance(dt, depth, |vehicle, _, h, _| {
            let Some(line) = vehicle.pto_line() else {
                return;
            };
            time += h;
            twist.push([time, line[0].torque[1]]);
            let end = line[line.len() - 1];
            shaft[0] += h * line[0].torque[0] * line[0].speed[0];
            shaft[1] += h * end.torque[1] * end.speed[1];
            for (sum, s) in stages.iter_mut().zip(line) {
                sum[0] += h * s.torque[0] * s.speed[0];
                sum[1] += h * s.torque[1] * s.speed[1];
                sum[2] += h * s.loss[0];
                sum[3] += h * s.loss[1];
            }
            shaft[2] += h * line.iter().map(|s| s.loss[0] + s.loss[1]).sum::<f64>();
        })?;
        self.field.passed.shaft = self.shaft[1];
        let now = self.stations()?;
        let blend = 1.0 - (-dt / 0.15).exp();
        for ((mean, now), before) in self.power.iter_mut().zip(now).zip(before) {
            *mean += blend * ((now - before) / dt - *mean);
        }
        let turning = self.turning() * 60.0 / TAU;
        let field = &mut self.field;
        let rate = field.engine_speed() / (2.0 * TAU);
        if let Some(p) = &mut field.tractor.vehicle.powertrain
            && let EngineRun::Cylinders(gas) = &mut p.state.engine
        {
            self.sound.take(gas, rate * gas.chambers.len() as f64);
        }
        self.log.push([
            field.time,
            1e-3 * self.power[2],
            1e-3 * self.power[3],
            -1e-3 * field.loads[4].x,
            turning,
        ]);
        if self.log.len().is_multiple_of(12) {
            let sunk = field.sunk()?.map(|d| 100.0 * d);
            println!(
                "t {:.2} speed {:.2} engine {:.0} rotor {:.0} rpm slip {:.3} depth {:.3} | kW shaft {:.1} soil {:.1} wheels {:.1} | tiller {:.1} {:.1} kN | treads cm {:.1} {:.1}",
                field.time,
                field.speed(),
                field.engine_speed() * 60.0 / TAU,
                turning,
                field.slip(),
                field.depth(),
                1e-3 * self.power[2],
                1e-3 * self.power[4],
                1e-3 * self.power[3],
                -1e-3 * field.loads[4].x,
                1e-3 * field.loads[4].y,
                sunk[2],
                sunk[3],
            );
        }
        Ok(())
    }

    fn sound(&self, frames: &[f64]) -> Vec<[f32; 2]> {
        sound::loud(self.sound.film(frames))
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let Stand(_, [ahead, up, side], distance, yaw, pitch) =
            view(self.field.time, self.field.looks, self.field.axle());
        let aim = Vec3::new(self.field.axle() + ahead, self.field.level + up, side);
        canvas.focus = Some(aim);
        canvas.locked = true;
        canvas.side = Some(0.36);
        canvas.camera = Some(camera([0.0; 3], distance, yaw, pitch));
        let eye = Vec3::new(
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            yaw.cos() * pitch.cos(),
        );
        canvas.hero(|canvas| {
            let drawn = self.field.draw(canvas, aim + eye * distance, eye);
            drawn.and(self.draw_tiller(canvas)).ok();
        });
        canvas.panel_with(|| self.plots());
        let field = &self.field;
        canvas.text("real speed".to_string());
        canvas.text(format!("{:4.1} km/h", 3.6 * field.speed()));
        canvas.text(format!("rotor {:4.0} rpm", self.turning() * 60.0 / TAU));
        canvas.text(format!(
            "blades {:3.0} cm deep",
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
        if let Some(path) = std::env::var_os("TWIST").filter(|p| p.len() > 1) {
            let lines = self.twist.iter().map(|[t, m]| format!("{t:.6} {m:.4}\n"));
            std::fs::write(path, lines.collect::<String>()).ok();
        }
        let percent = |a: f64, b: f64| 100.0 * (a / b - 1.0).abs();
        let s = self.field.steady;
        let line = &self.field.tractor.vehicle;
        let kept = line
            .pto_line()
            .map_or(f64::NAN, |state| self.line.energy(state));
        println!(
            "at depth for {:.2} s: slip {:.3}, pull {:.2} kN, soil {:.1} kW",
            s.time,
            s.slip / s.time,
            1e-3 * s.hitch[1] / s.time,
            1e-3 * s.work / s.time
        );
        let mut checks = self.field.checks();
        checks.push(Check::at_most(
            "end of the line + losses + kept / work of the power take-off",
            percent(self.shaft[1] + self.shaft[2] + kept, self.shaft[0]),
            1.0,
            "%",
        ));
        let names = ["first joint", "second joint", "gearbox", "chain"];
        for (sum, name) in self.stages.iter().zip(names) {
            checks.push(Check::at_most(
                format!("{name}: work out + losses / work in"),
                percent(sum[1] + sum[2] + sum[3], sum[0]),
                0.5,
                "%",
            ));
        }
        let volume = WIDTH * s.depth / s.time * s.way;
        let work = 1e-3 * s.work / volume;
        checks.extend([
            Check::at_least("work for each volume of soil", work, 86.0, "kJ/m3"),
            Check::at_most("work for each volume of soil", work, 346.0, "kJ/m3"),
        ]);
        let nan = [f64::NAN; 2];
        let [dense, high] = self.field.loosened(3.0, s.depth / s.time).unwrap_or(nan);
        checks.extend([
            Check::at_least("density of the tilled soil, 1 undisturbed", dense, 0.65, ""),
            Check::at_most("density of the tilled soil, 1 undisturbed", dense, 0.90, ""),
            Check::at_least("height of the tilled soil", 100.0 * high, 1.0, "cm"),
            Check::at_most("height of the tilled soil", 100.0 * high, 8.0, "cm"),
        ]);
        checks
    }
}

impl TractorTillerSand {
    /// Speed of the rotor, positive as it rolls forward, rad/s.
    fn turning(&self) -> f64 {
        let twist = self.field.world.scene.body_velocity(self.rotor);
        twist.map_or(f64::NAN, |t| -t.angular.z)
    }
}
