//! Two equal rovers, one with springs and one without, carry balls in an open tray over the
//! same logs.

use super::rover::layout::LAYOUT;
use super::rover::machine::{Mount, Rover, yaw};
use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::steering::{Pilot, Plan, ease};
use crate::harness::tone;
use std::f64::consts::FRAC_PI_2;

pub const SPEC: Spec = Spec {
    name: "rover_tray",
    about: "Two equal rovers carry balls over the same logs. One has springs, the other has none.",
    look_for: "the wheels of the sprung rover go up and down under a calm tray; the stiff rover passes every bump on to its tray and the balls hop over the rim.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 3.6, 1.0, 0.3)),
    seconds: 15.0,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const RATE: f64 = 240.0;
const INNER: usize = 8;
const FRICTION: f64 = 1.0;
const SPEED: f64 = 0.6;
const LANE: f64 = 0.62;
/// Tray: half length, half width, height of its floor over the body centre, rim height.
const TRAY: [f64; 2] = [0.24, 0.17];
const FLOOR: f64 = 0.185;
const RIM: f64 = 0.018;
const WALL: f64 = 0.006;
const BALL: f64 = 0.024;
const BALL_MASS: f64 = 0.03;
const ROWS: [usize; 2] = [8, 5];
/// Place, height above the ground and slant of each log.
const LOGS: [(f64, f64, f64); 8] = [
    (1.5, 0.060, 0.32),
    (2.2, 0.070, -0.32),
    (2.95, 0.060, 0.25),
    (3.6, 0.075, -0.30),
    (4.35, 0.065, 0.34),
    (5.0, 0.070, -0.24),
    (5.7, 0.060, 0.30),
    (6.4, 0.075, -0.32),
];
const LOG_RADIUS: f64 = 0.09;
const NAMES: [(&str, Mount, Color32); 2] = [
    ("with springs", Mount::Sprung, palette::LIME),
    ("without springs", Mount::Stiff, palette::CORAL),
];

struct Load {
    rover: Rover,
    lane: f64,
    plan: Plan,
    pilot: Pilot,
    balls: Vec<BodyHandle>,
    /// Vertical speed of the body at the last frame, and its vertical acceleration (g) at the
    /// end of every frame.
    speed: f64,
    shakes: Vec<(f64, f64)>,
    /// Sum of squared accelerations over the logs, and its count.
    square: [f64; 2],
    kept: usize,
}

struct Trays {
    world: RigidWorld,
    loads: Vec<Load>,
    time: f64,
}

fn plan(lane: f64) -> Plan {
    let mut plan = Plan::new([0.0, lane], 0.0);
    let ahead = [1.0, 0.0, 0.0];
    let last = LOGS[LOGS.len() - 1].0;
    plan.stand(0.8, ahead);
    plan.go(1.0, Some(ahead), |u, _| [SPEED * ease(u), 0.0, 0.0]);
    plan.go((last + 0.6) / SPEED, None, |_, _| [SPEED, 0.0, 0.0]);
    plan.go(1.0, Some(ahead), |u, _| [SPEED * (1.0 - ease(u)), 0.0, 0.0]);
    plan.stand(0.8, ahead);
    plan
}

/// Boxes of the tray in the frame of the body: centres and half sizes, the floor first.
fn tray() -> [(Vec3, Vec3); 5] {
    let [long, wide] = TRAY;
    let rise = FLOOR + 0.5 * RIM;
    let side = |z: f64| (Vec3::new(0.0, rise, z), Vec3::new(long, 0.5 * RIM, WALL));
    let end = |x: f64| (Vec3::new(x, rise, 0.0), Vec3::new(WALL, 0.5 * RIM, wide));
    [
        (Vec3::Y * (FLOOR - WALL), Vec3::new(long, WALL, wide)),
        side(-wide + WALL),
        side(wide - WALL),
        end(-long + WALL),
        end(long - WALL),
    ]
}

fn log(k: usize) -> Transform {
    let (x, height, slant) = LOGS[k];
    let turn = Quat::from_rotation_y(slant) * Quat::from_rotation_x(FRAC_PI_2);
    Transform::new(Vec3::new(x, height - LOG_RADIUS, 0.0), turn)
}

/// Half length of a log across both lanes.
const LOG_HALF: f64 = 2.0 * LANE + 0.15;

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = INNER;
    rigid::ground(&mut world, FRICTION)?;
    for k in 0..LOGS.len() {
        let body = rigid::fixed(&mut world, log(k))?;
        let shape = ColliderGeometry::Cylinder {
            half_height: LOG_HALF,
            radius: LOG_RADIUS,
        };
        rigid::collider(&mut world, body, shape, FRICTION, 0.0)?;
    }
    let mut loads = Vec::new();
    for (k, (_, mount, _)) in NAMES.into_iter().enumerate() {
        let lane = LANE * (2.0 * k as f64 - 1.0);
        let rover = Rover::build(
            &mut world,
            Transform::from_translation(Vec3::Z * lane),
            mount,
            FRICTION,
        )?;
        for (at, half) in tray() {
            let mut board = molla_sim::runtime::ColliderDesc::new(ColliderGeometry::Cuboid {
                half_extents: half,
            });
            board.parent = Some(rover.body);
            board.pose = Transform::from_translation(at);
            board.friction = 0.4;
            world.scene.insert_collider(board)?;
        }
        let floor = rover.pose(&world).position + Vec3::Y * (FLOOR + BALL);
        let mut balls = Vec::new();
        for i in 0..ROWS[0] {
            for j in 0..ROWS[1] {
                let step = 2.1 * BALL;
                let x = (i as f64 - 0.5 * (ROWS[0] - 1) as f64) * step;
                let z = (j as f64 - 0.5 * (ROWS[1] - 1) as f64) * step;
                let place = Transform::from_translation(floor + Vec3::new(x, 0.0, z));
                let inertia = rigid::ball_inertia(BALL_MASS, BALL);
                let ball = rigid::body(&mut world, place, BALL_MASS, inertia)?;
                let shape = ColliderGeometry::Ball { radius: BALL };
                rigid::collider(&mut world, ball, shape, 0.4, 0.2)?;
                balls.push(ball);
            }
        }
        loads.push(Load {
            rover,
            lane,
            plan: plan(lane),
            pilot: Pilot::default(),
            kept: balls.len(),
            balls,
            speed: 0.0,
            shakes: Vec::new(),
            square: [0.0; 2],
        });
    }
    Ok(Box::new(Trays {
        world,
        loads,
        time: 0.0,
    }))
}

impl Load {
    fn drive(&mut self, world: &mut RigidWorld, h: f64) -> Result<()> {
        let pose = self.rover.pose(world);
        let at = [pose.position.x, pose.position.z];
        let [steer, go] = self.pilot.step(&self.plan, at, yaw(pose), h);
        self.rover.drive(world, steer, go, h)
    }

    /// Balls that are still over the floor of the tray.
    fn count(&self, world: &RigidWorld) -> usize {
        let frame = self.rover.pose(world);
        let inside = |ball: &&BodyHandle| {
            let Ok(pose) = world.scene.body_pose(**ball) else {
                return false;
            };
            let p = frame.inverse_transform_point(pose.position);
            p.x.abs() < TRAY[0] && p.z.abs() < TRAY[1] && p.y > FLOOR && p.y < FLOOR + 0.4
        };
        self.balls.iter().filter(inside).count()
    }

    fn watch(&mut self, world: &RigidWorld, time: f64, dt: f64) -> Result<()> {
        let speed = world.scene.body_velocity(self.rover.body)?.linear.y;
        let shake = (speed - self.speed) / dt / 9.81;
        self.speed = speed;
        self.shakes.push((time, shake));
        let x = self.rover.pose(world).position.x;
        if (LOGS[0].0 - LAYOUT.reach..LOGS[LOGS.len() - 1].0 + LAYOUT.reach).contains(&x) {
            self.square[0] += shake * shake;
            self.square[1] += 1.0;
        }
        self.kept = self.count(world);
        Ok(())
    }

    /// Root mean square of the vertical acceleration over the logs (g).
    fn shaking(&self) -> f64 {
        (self.square[0] / self.square[1].max(1.0)).sqrt()
    }
}

impl Trays {
    fn panel(&self) -> Panel {
        let (width, height) = (520, 960);
        let mut sheet = Sheet::new(width, height).with_letters(22.0);
        for (k, (load, (name, _, colour))) in self.loads.iter().zip(NAMES).enumerate() {
            let top = 20 + 470 * k;
            sheet.text(20, top, name, tone::INK);
            let kept = format!("{:2} of {} balls", load.kept, load.balls.len());
            sheet.text(20, top + 34, kept, tone::INK);
            let long = (width - 40) * load.kept / load.balls.len();
            sheet.fill(Area(20, top + 68, width - 40, 24), tone::GRID);
            sheet.fill(Area(20, top + 68, long, 24), colour);
            sheet.text(20, top + 108, "shaking of the tray (g)", tone::INK);
            let area = Area(66, top + 144, width - 84, 260);
            let start = self.time.max(6.0) - 6.0;
            let axes = Axes {
                x: (start, start + 6.0),
                y: (-3.0, 3.0),
                x_ticks: &[],
                y_ticks: &[-2.0, -1.0, 0.0, 1.0, 2.0],
            };
            let map = sheet.axes(area, &axes);
            let points = load.shakes.iter().filter(|s| s.0 >= start).copied();
            sheet.curve(area, &map, points, 3.0, colour);
        }
        sheet.into_panel("Balls left")
    }
}

impl Scene for Trays {
    fn step(&mut self, dt: f64) -> Result<()> {
        let count = (dt * RATE).round().max(1.0);
        let h = dt / count;
        for _ in 0..count as usize {
            for load in &mut self.loads {
                load.drive(&mut self.world, h)?;
            }
            self.world.step(h)?;
            for load in &mut self.loads {
                load.rover.read(&self.world, h)?;
            }
            self.time += h;
        }
        for load in &mut self.loads {
            load.watch(&self.world, self.time, dt)?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        canvas.ground(|canvas| {
            for k in 0..LOGS.len() {
                let pose = log(k);
                let axis = pose.rotation * Vec3::Y * LOG_HALF;
                let ends = [pose.position - axis, pose.position + axis];
                canvas.rod(ends[0], ends[1], LOG_RADIUS, 40, palette::BRICK);
            }
        });
        canvas.hero(|canvas| {
            for (load, (.., colour)) in self.loads.iter().zip(NAMES) {
                load.rover.draw(&self.world, canvas);
                let frame = load.rover.pose(&self.world);
                for (at, half) in tray() {
                    outdoor::block(canvas, frame, at, half, colour);
                }
                for x in [-0.13, 0.13] {
                    for z in [-0.12, 0.12] {
                        let foot = frame.transform_point(Vec3::new(x, 0.085, z));
                        let head = frame.transform_point(Vec3::new(x, FLOOR - WALL, z));
                        canvas.cylinder(foot, head, 0.008, palette::GRAPHITE);
                    }
                }
                for ball in &load.balls {
                    let place = self.world.scene.body_pose(*ball);
                    let place = place.unwrap_or(Transform::IDENTITY).position;
                    canvas.ball(place, BALL, palette::AMBER);
                }
            }
        });
        canvas.side = Some(0.28);
        canvas.panel(self.panel());
        canvas.text("same weight, same speed, same logs");
        let middle: f64 = self
            .loads
            .iter()
            .map(|l| l.rover.pose(&self.world).position.x)
            .sum();
        canvas.focus = Some(Vec3::new(0.5 * middle + 0.25, 0.27, 0.0));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let [sprung, stiff] = [&self.loads[0], &self.loads[1]];
        let share = |l: &Load| 100.0 * l.kept as f64 / l.balls.len() as f64;
        let mut out = vec![
            Check::at_least("balls kept with springs", share(sprung), 95.0, "%"),
            Check::at_most("balls kept without springs", share(stiff), 60.0, "%"),
            Check::at_least(
                "shaking without springs / with springs",
                stiff.shaking() / sprung.shaking(),
                2.0,
                "",
            ),
            Check::note("shaking with springs", sprung.shaking(), "g"),
        ];
        for (load, (name, ..)) in self.loads.iter().zip(NAMES) {
            let x = load.rover.pose(&self.world).position;
            let short = load.plan.at[0] - x.x;
            out.push(Check::within(
                format!("{name}: end of the way off"),
                short,
                0.05,
                "m",
            ));
            let aside = x.z - load.lane;
            out.push(Check::within(
                format!("{name}: off its lane"),
                aside,
                0.05,
                "m",
            ));
        }
        out
    }
}
