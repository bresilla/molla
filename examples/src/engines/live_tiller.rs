use super::diesel_pto::smooth;
use super::live_tractor::{Live, SURFACE, Setup, Tool, set};
use super::tractor_plough::driveline;
use crate::harness::glide::glide;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use molla_granular::{ColliderShape, Particle, SdfGrid};
use molla_solvers::granular_coupling::GranularLink;
use molla_vehicle::{Driveline, Pto, ShaftLine, ShaftStage, StageKind};
use std::f64::consts::{FRAC_PI_2, TAU};

pub const SPEC: Spec = Spec {
    name: "live_tiller",
    about: "A tractor tills a field, with grains only where the tiller works.",
    look_for: "only the soil around the rotor is made of grains. Half a metre behind it the thrown soil rests as columns again. The panel shows how long the computer takes for each second, without the drawing.",
    view: View::Fixed(camera([0.0; 3], STANDS[0][4], STANDS[0][5], STANDS[0][6])),
    seconds: 20.0,
    limits: Limits {
        budget: 1800.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

/// The camera: time, s; the point it looks at from the soil below the rear axle, distance, m; turn
/// and height above the ground.
const STANDS: [[f64; 7]; 6] = [
    [3.0, -0.2, 0.5, 0.0, 10.5, -0.62, 0.34],
    [6.5, -1.6, 0.0, 0.0, 4.4, -0.55, 0.45],
    [11.0, -1.6, 0.0, 0.0, 4.4, -0.75, 0.45],
    [14.5, -2.8, 0.55, 0.0, 7.2, -1.45, 0.40],
    [17.5, -2.8, 0.55, 0.0, 7.2, -1.40, 0.40],
    [20.0, -2.8, 0.55, 0.0, 8.0, -1.30, 0.38],
];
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

/// Grains in the steel of the blades. A blade moves 10 cm between two readings, so grains that cross
/// it cannot be followed one by one. Counted instead are the grains deeper than `SKIN` in the
/// blades, and for comparison those in the same blades turned to other places: one thickness of the
/// foot ahead, one behind, and far from the real ones.
#[derive(Default)]
struct Inside {
    blades: usize,
    ahead: usize,
    behind: usize,
    far: usize,
}

const SKIN: f64 = 0.005;
/// Turn by the thickness of the foot, and turns far from the real blades, rad.
const BESIDE: f64 = 0.3;
const FAR: [f64; 4] = [0.6, 0.9, 1.2, 1.5];

impl Inside {
    fn look(&mut self, grains: &[Particle], rotor: &Transform) {
        let near: Vec<Vec3> = grains
            .iter()
            .map(|g| rotor.inverse_transform_point(Vec3::from_array(g.position.map(f64::from))))
            .filter(|p| p.x.hypot(p.y) < RADIUS + SKIN && p.z.abs() < 0.5 * WIDTH)
            .collect();
        let count = |by: f64| {
            let moved = blades().map(|(turn, middle, side)| (turn + by, middle, side));
            let boxes: Vec<_> = moved.flat_map(blade).collect();
            let within = |p: &&Vec3| {
                boxes.iter().any(|(pose, half)| {
                    let q = pose.inverse_transform_point(**p).abs() - *half;
                    q.max_element() < -SKIN
                })
            };
            near.iter().filter(within).count()
        };
        self.blades += count(0.0);
        // The rotor turns about -z.
        self.ahead += count(-BESIDE);
        self.behind += count(BESIDE);
        self.far += FAR.map(count).iter().sum::<usize>();
    }

    /// Grains in the blades, ahead of them and behind them for each grain far from them.
    fn shares(&self) -> [f64; 3] {
        let far = self.far.max(1) as f64 / FAR.len() as f64;
        [self.blades, self.ahead, self.behind].map(|n| n as f64 / far)
    }
}

fn deep() -> f64 {
    set("TILLER_DEPTH", 0.102)
}

/// Depth of the tips after the tractor has gone `way`, m.
fn depth(way: f64) -> f64 {
    (deep() + RAISED) * smooth(((way - DOWN[0]) / DOWN[1]).clamp(0.0, 1.0)) - RAISED
}

fn gears() -> Result<Driveline> {
    let mut line = driveline()?;
    line.gearbox.forward = vec![5.45 * 1.6 * 1.24 / SPEED; 2];
    line.pto = Some(POWER_TAKE_OFF);
    Ok(line)
}

struct LiveTiller {
    live: Live,
    rotor: BodyHandle,
    /// Time, power over the shaft in kW, depth in cm, speed of the rotor in rpm, push in kN.
    log: Vec<[f64; 5]>,
    inside: Inside,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut turning = None;
    let setup = Setup {
        driveline: gears()?,
        speed: SPEED,
        ballast: 0.0,
        floor: set("LIVE_FLOOR", 0.36),
        reach: set("LIVE_REACH", 0.2) as f32,
    };
    let mut live = Live::new(setup, |world, soil, tractor, axle| {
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
        let sdf = soil.add_sdf(rotor())?;
        let link = GranularLink::new(rotor_body, ColliderShape::Grid { sdf })
            .with_friction(0.4)
            .with_tight(set("LIVE_TIGHT", 1.0) > 0.0);
        let half = Vec3::new(RADIUS, RADIUS, 0.5 * WIDTH);
        let middle = Vec3::Y * -0.3;
        Ok(Tool {
            body,
            lift,
            links: vec![link],
            parts: vec![rotor_body],
            boxes: vec![[middle - half, middle + half]],
            foot: Vec3::Y * (-0.3 - RADIUS),
            raised: RAISED,
        })
    })?;
    let (rotor, spin) = turning.ok_or("the tiller has no rotor")?;
    // The joints stay bent as they are at working depth.
    let (from, to) = shaft_ends(0.15);
    let run = to - from;
    let line = shafts((run.y / run.x).atan())?;
    let vehicle = live.tractor.vehicle.clone();
    live.tractor.vehicle = vehicle.with_pto_line(spin, line)?;
    Ok(Box::new(LiveTiller {
        live,
        rotor,
        log: Vec::new(),
        inside: Inside::default(),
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

impl LiveTiller {
    /// Speed of the rotor, positive as it rolls forward, rad/s.
    fn turning(&self) -> f64 {
        let twist = self.live.world.scene.body_velocity(self.rotor);
        twist.map_or(f64::NAN, |t| -t.angular.z)
    }

    /// Mean of a column of the log over the last `back` seconds.
    fn mean(&self, column: usize, back: f64) -> f64 {
        let last = self.log.iter().filter(|p| p[0] > self.live.time - back);
        let (n, sum) = last.fold((0, 0.0), |(n, sum), p| (n + 1, sum + p[column]));
        sum / f64::from(n.max(1))
    }

    fn panel(&self) -> Panel {
        let mut sheet = Sheet::default().with_letters(24.0);
        let smooth = |points: Vec<(f64, f64)>| {
            let mean = |w: &[(f64, f64)]| {
                let y = w.iter().map(|p| p.1).sum::<f64>() / w.len() as f64;
                (w[w.len() / 2].0, y)
            };
            points.windows(15).step_by(3).map(mean).collect::<Vec<_>>()
        };
        let time = Area(110, 90, 760, 270);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 3.0),
            x_ticks: &[0.0, 5.0, 10.0, 15.0, 20.0],
            y_ticks: &[0.0, 1.0, 2.0, 3.0],
        };
        let map = sheet.axes(time, &axes);
        sheet.text(110, 40, "Computing one second takes, s", palette::GRAPHITE);
        let real = [(0.0, 1.0), (SPEC.seconds, 1.0)];
        sheet.curve(time, &map, real, 3.0, palette::GRAPHITE);
        let spent = self.live.spent.iter().map(|s| (s.0, s.2.all() / s.1));
        sheet.curve(time, &map, smooth(spent.collect()), 4.0, palette::CORAL);
        let power = Area(110, 510, 760, 270);
        let axes = Axes {
            y: (0.0, 80.0),
            y_ticks: &[0.0, 20.0, 40.0, 60.0, 80.0],
            ..axes
        };
        let map = sheet.axes(power, &axes);
        sheet.text(110, 460, "Power over the shaft, kW", palette::GRAPHITE);
        let line = self.log.iter().map(|p| (p[0], p[1])).collect();
        sheet.curve(power, &map, smooth(line), 4.0, palette::VIOLET);
        sheet.text(440, 825, "simulated time, s", palette::GRAPHITE);
        let words = format!("1 s takes {:.2} s", self.live.factor(1.0));
        sheet.text(130, 858, &words, palette::GRAPHITE);
        sheet.text(
            130,
            886,
            "measured in a run without pictures",
            palette::GRAPHITE,
        );
        sheet.into_panel("Tiller on a field of columns")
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
        let field = &self.live;
        let frame = field.world.scene.body_pose(field.tool)?;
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

impl Scene for LiveTiller {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.live.pto = ((self.live.time - 0.05) / 0.6).clamp(0.0, 1.0);
        let before = self.live.shaft;
        self.live.advance(dt, depth)?;
        let turning = self.turning() * 60.0 / TAU;
        let live = &mut self.live;
        if set("LIVE_BARE", 0.0) == 0.0 {
            live.sand.read_after(dt)?;
            if live.time > 2.5 && self.log.len().is_multiple_of(4) {
                let pose = live.world.scene.body_pose(self.rotor)?;
                self.inside.look(&live.sand.grains, &pose);
            }
        }
        self.log.push([
            live.time,
            1e-3 * (live.shaft - before) / dt,
            100.0 * live.depth(),
            turning,
            1e-3 * live.push.x,
        ]);
        if self.log.len().is_multiple_of(30) && std::env::var_os("LIVE_LOG").is_some() {
            live.tell(0.5);
            eprintln!(
                "         mean shaft {:.1} kW, {:.1} cm deep, rotor {:.0} rpm, push {:.1} kN, \
                 soil in, ahead of and behind the blades {:.2?} of that far away",
                self.mean(1, 0.5),
                self.mean(2, 0.5),
                self.mean(3, 0.5),
                self.mean(4, 0.5),
                self.inside.shares()
            );
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let [_, x, y, z, distance, yaw, pitch] = glide(&STANDS, self.live.time);
        let at = [self.live.axle() + x, SURFACE + y, z];
        canvas.camera = Some(camera(at, distance, yaw, pitch));
        canvas.side = Some(0.38);
        let eye = Vec3::new(
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            yaw.cos() * pitch.cos(),
        );
        let grains: Vec<Particle> = self.live.sand.grains.clone();
        canvas.ground(|canvas| self.live.draw_field(canvas, &grains));
        canvas.hero(|canvas| {
            let drawn = self.live.draw_tractor(canvas, eye);
            drawn.and(self.draw_tiller(canvas)).ok();
        });
        canvas.panel_with(|| self.panel());
        canvas.text(format!("{:4.1} km/h", 3.6 * self.live.speed()));
        canvas.text(format!("rotor  {:3.0} rpm", self.turning() * 60.0 / TAU));
        canvas.text(format!(
            "blades {:3.0} cm deep",
            100.0 * self.live.depth().max(0.0)
        ));
        canvas.text(format!("moving grains {:6}", self.live.sand.grains.len()));
        canvas.text(format!("soil lost     {:6} units", self.live.off));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.live.finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_most("soil off at any step", self.live.off as f64, 0.0, "units"),
            Check::at_most("wall time of one second", self.live.factor(5.0), 1.0, "s"),
            Check::at_least(
                "power over the shaft, last 3 s",
                self.mean(1, 3.0),
                33.6,
                "kW",
            ),
            Check::at_most(
                "power over the shaft, last 3 s",
                self.mean(1, 3.0),
                50.4,
                "kW",
            ),
        ]
    }
}
