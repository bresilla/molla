use super::diesel_pto::smooth;
use super::live_tractor::{Live, SURFACE, Setup, Tool, set};
use super::tractor_plough::driveline;
use crate::harness::glide::glide;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use molla_granular::{ColliderShape, Particle, SdfGrid};
use molla_solvers::granular_coupling::GranularLink;
use std::collections::HashMap;

pub const SPEC: Spec = Spec {
    name: "live_plough",
    about: "A tractor ploughs a field, with grains only where the plough works.",
    look_for: "only the soil around the two shares is made of grains. Half a metre behind them it freezes into columns that keep the furrow. The tyres roll on columns as well and leave their treads. The panel shows how long the computer takes for each second, without the drawing.",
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
/// and height above the ground. The whole tractor first, then the shares, then the furrow from behind.
const STANDS: [[f64; 7]; 6] = [
    [3.0, -0.2, 0.5, 0.0, 10.5, -0.62, 0.34],
    [6.5, -2.2, 0.0, 0.0, 4.6, -0.55, 0.50],
    [11.0, -2.2, 0.0, 0.0, 4.6, -0.75, 0.50],
    [14.5, -3.6, 0.55, 0.0, 7.2, -1.45, 0.40],
    [17.5, -3.6, 0.55, 0.0, 7.2, -1.40, 0.40],
    [20.0, -3.6, 0.55, 0.0, 8.0, -1.30, 0.38],
];
/// Way of the tractor before the plough goes down, and over which it does, m.
const DOWN: [f64; 2] = [0.4, 1.0];
const RAISED: f64 = 0.10;
const MASS: f64 = 900.0;
/// Centre of the plough and the hitch, from the point on the soil below the rear axle.
const PLOUGH: Vec3 = Vec3::new(-2.35, 0.62, 0.0);
const HITCH: Vec3 = Vec3::new(-0.85, 0.60, 0.0);
/// Tips of the shares from the centre of the plough.
const SHARES: [Vec3; 2] = [Vec3::new(0.80, -0.62, 0.0), Vec3::new(-0.20, -0.62, -0.35)];
/// Thickness of a board in the calculation, m.
fn thick() -> f64 {
    set("LIVE_PLATE", PLATE)
}
/// Width of a share, height of its board, how far it runs back for each metre across, thickness of
/// the board and length of the plate along the uncut soil, m. Thicker than
/// the plough's own, so that the cells see it.
const WIDTH: f64 = 0.35;
const HIGH: f64 = 0.42;
const SWEEP: f64 = 1.4;
const PLATE: f64 = 0.16;
const LONG: f64 = 0.85;
/// How much steeper the board stands for each metre across.
const TWIST: f64 = 2.2;
/// Rise of the underside for each metre behind the edge.
const RELIEF: f64 = 0.12;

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

/// For a point in the frame of a share's tip: distance ahead of the board's face, and out of the
/// outline that board and plate have from the front.
fn parts(p: Vec3) -> (f64, f64) {
    let y = p.y.clamp(0.0, HIGH);
    let face = (p.x + SWEEP * p.z.max(0.0) + back(y, p.z)) / stretch(y, p.z);
    let under = -RELIEF * (p.x + SWEEP * p.z.max(0.0)) - p.y;
    let slab = [under, p.y - HIGH, -p.z, (p.z - wing(p.y)) / 1.28];
    (face, slab.into_iter().fold(f64::MIN, f64::max))
}

/// Distance to a share whose tip is the origin: the board and the plate behind it.
fn share(p: Vec3) -> f64 {
    let (face, slab) = parts(p);
    let board = slab.max(face).max(-face - thick());
    let plate = slab
        .max(face + 0.5 * PLATE)
        .max(-p.x - LONG)
        .max(p.z - PLATE);
    board.min(plate)
}

/// Depth of the shares after the tractor has gone `way`, m.
fn depth(way: f64) -> f64 {
    let deep = set("PLOUGH_DEPTH", 0.19);
    (deep + RAISED) * smooth(((way - DOWN[0]) / DOWN[1]).clamp(0.0, 1.0)) - RAISED
}

/// Grains that go through the boards from front to back.
#[derive(Default)]
struct Through {
    ahead: [HashMap<u32, bool>; 2],
    count: usize,
    /// Grains that came before a board.
    met: usize,
}

impl Through {
    fn look(&mut self, grains: &[Particle], plough: &Transform) {
        for g in grains {
            let at = plough.inverse_transform_point(Vec3::from_array(g.position.map(f64::from)));
            for (tip, ahead) in SHARES.iter().zip(&mut self.ahead) {
                let (face, slab) = parts(at - *tip);
                if slab > 0.0 || face.abs() > 0.45 {
                    ahead.remove(&g.id);
                } else if face > 0.0 {
                    self.met += usize::from(ahead.insert(g.id, true).is_none());
                } else if face < -thick() && ahead.insert(g.id, false) == Some(true) {
                    self.count += 1;
                }
            }
        }
    }
}

struct LivePlough {
    live: Live,
    /// Time, pull in kN, depth in cm.
    log: Vec<[f64; 3]>,
    through: Through,
}

fn build() -> Result<Box<dyn Scene>> {
    let setup = Setup {
        driveline: driveline()?,
        speed: 1.6,
        ballast: 2000.0,
        floor: 0.28,
        reach: 0.4,
    };
    let live = Live::new(setup, |world, soil, tractor, axle| {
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
        let low = [-1.2, -0.12, -0.12];
        let grid = SdfGrid::from_fn(low, [0.12, HIGH as f32 + 0.12, 0.74], 0.02, |p| {
            share(Vec3::from_array(p.to_array().map(f64::from))) as f32
        });
        let sdf = soil.add_sdf(grid)?;
        let link = |tip: &Vec3| {
            GranularLink::new(body, ColliderShape::Grid { sdf })
                .with_local(Transform::from_translation(*tip))
                .with_friction(0.4)
                .with_tight(set("LIVE_TIGHT", 1.0) > 0.0)
        };
        let around = |tip: &Vec3| {
            let low = Vec3::new(-LONG, 0.0, 0.0);
            [*tip + low, *tip + Vec3::new(0.0, HIGH, WIDTH + 0.1)]
        };
        Ok(Tool {
            body,
            lift,
            links: SHARES.iter().map(link).collect(),
            parts: Vec::new(),
            boxes: SHARES.iter().map(around).collect(),
            foot: Vec3::new(0.0, SHARES[0].y, 0.0),
            raised: RAISED,
        })
    })?;
    Ok(Box::new(LivePlough {
        live,
        log: Vec::new(),
        through: Through::default(),
    }))
}

impl LivePlough {
    /// Mean of a column of the log over the last `back` seconds.
    fn mean(&self, column: usize, back: f64) -> f64 {
        let last = self.log.iter().filter(|p| p[0] > self.live.time - back);
        let (n, sum) = last.fold((0, 0.0), |(n, sum), p| (n + 1, sum + p[column]));
        sum / f64::from(n.max(1))
    }

    fn panel(&self) -> Panel {
        let mut sheet = Sheet::default().with_letters(24.0);
        let ticks: &[f64] = &[0.0, 5.0, 10.0, 15.0, 20.0];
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
            x_ticks: ticks,
            y_ticks: &[0.0, 1.0, 2.0, 3.0],
        };
        let map = sheet.axes(time, &axes);
        sheet.text(110, 40, "Computing one second takes, s", palette::GRAPHITE);
        let real = [(0.0, 1.0), (SPEC.seconds, 1.0)];
        sheet.curve(time, &map, real, 3.0, palette::GRAPHITE);
        let spent = self.live.spent.iter().map(|s| (s.0, s.2.all() / s.1));
        sheet.curve(time, &map, smooth(spent.collect()), 4.0, palette::CORAL);
        let pull = Area(110, 510, 760, 270);
        let axes = Axes {
            y: (0.0, 24.0),
            y_ticks: &[0.0, 10.0, 20.0],
            ..axes
        };
        let map = sheet.axes(pull, &axes);
        sheet.text(110, 460, "Pull of the plough, kN", palette::GRAPHITE);
        let line = self.log.iter().map(|p| (p[0], p[1])).collect();
        sheet.curve(pull, &map, smooth(line), 4.0, palette::AMBER);
        sheet.text(440, 825, "simulated time, s", palette::GRAPHITE);
        let words = format!("1 s takes {:.2} s", self.live.factor(1.0));
        sheet.text(130, 858, &words, palette::GRAPHITE);
        sheet.text(
            130,
            886,
            "measured in a run without pictures",
            palette::GRAPHITE,
        );
        sheet.into_panel("Plough on a field of columns")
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
        let scene = &self.live.world.scene;
        let pose = scene.body_pose(self.live.tool)?;
        let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y, z));
        let chassis = self.live.tractor.pose(&self.live.world);
        let spec = &self.live.tractor.spec;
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

impl Scene for LivePlough {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.live.advance(dt, depth)?;
        let live = &mut self.live;
        // For the picture and the count only. Without them the card hardly idles between steps.
        if set("LIVE_BARE", 0.0) == 0.0 {
            live.sand.read_after(dt)?;
            let pose = live.world.scene.body_pose(live.tool)?;
            self.through.look(&live.sand.grains, &pose);
        }
        let (pull, deep) = (-1e-3 * live.push.x, 100.0 * live.depth());
        self.log.push([live.time, pull, deep]);
        if self.log.len().is_multiple_of(30) && std::env::var_os("LIVE_LOG").is_some() {
            live.tell(0.5);
            if set("LIVE_PROFILE", 0.0) > 0.0 {
                let step = live.sand.world.stable_substep();
                eprintln!("{:?}", live.sand.world.profile_substeps(step, 32)?);
            }
            eprintln!(
                "         mean pull {:.1} kN, {} of {} grains through the boards",
                self.mean(1, 0.5),
                self.through.count,
                self.through.met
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
        let Ok(plough) = self.live.world.scene.body_pose(self.live.tool) else {
            return;
        };
        // The small grains that are drawn for each one would reach out of the boards.
        let free = |g: &&Particle| {
            let at = plough.inverse_transform_point(Vec3::from_array(g.position.map(f64::from)));
            SHARES.iter().all(|tip| share(at - *tip) > 0.012)
        };
        let grains: Vec<Particle> = self.live.sand.grains.iter().filter(free).copied().collect();
        canvas.ground(|canvas| self.live.draw_field(canvas, &grains));
        canvas.hero(|canvas| {
            let drawn = self.live.draw_tractor(canvas, eye);
            drawn.and(self.draw_plough(canvas)).ok();
        });
        canvas.panel_with(|| self.panel());
        canvas.text(format!("{:4.1} km/h", 3.6 * self.live.speed()));
        canvas.text(format!(
            "plough {:3.0} cm deep",
            100.0 * self.live.depth().max(0.0)
        ));
        canvas.text(format!("slip   {:3.0} %", 100.0 * self.live.slip()));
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
        let share = self.through.count as f64 / self.through.met.max(1) as f64;
        vec![
            Check::at_most("soil off at any step", self.live.off as f64, 0.0, "units"),
            Check::at_most("wall time of one second", self.live.factor(5.0), 1.0, "s"),
            Check::at_least("pull over the last 3 s", self.mean(1, 3.0), 10.4, "kN"),
            Check::at_most("pull over the last 3 s", self.mean(1, 3.0), 15.6, "kN"),
            Check::at_most(
                "depth off 19 cm",
                (self.mean(2, 3.0) - 19.0).abs(),
                2.0,
                "cm",
            ),
            Check::at_most("grains through the boards", 100.0 * share, 1.0, "%"),
        ]
    }
}
