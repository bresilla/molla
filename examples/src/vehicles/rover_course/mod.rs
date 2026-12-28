//! Rover with four driven and steered wheels on one continuous course.

mod course;
mod ledger;
mod marks;
mod states;
mod way;

use super::rover::layout::LAYOUT;
use super::rover::machine::{Mount, Rover, TRAVEL, WHEEL_RATE, yaw};
use super::rover::panel;
use crate::harness::prelude::*;
use crate::harness::steering::{Pilot, ease};
use crate::render::draw::Camera;
use course::{Course, DECK, RISER};
use ledger::Ledger;
use marks::{PARTS, Tally, last_step, speed_check};
use states::States;
use way::{Part, SPEED, STAIR_SPEED, Way};

pub const SPEC: Spec = Spec {
    name: "rover_course",
    about: "A rover with four steered wheels crosses rocks, logs, steps and a see-saw in one drive.",
    look_for: "every wheel goes up and down by itself while the frame stays calm; the body faces ahead while the rover slides sideways, swings while one wheel draws a straight line, and the see-saw tips over under its weight.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 3.2, 0.9, 0.3)),
    seconds: 65.5,
    limits: Limits {
        budget: 1500.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const FRICTION: f64 = 1.0;
/// World steps per second, and the solver's own steps in each.
const RATE: f64 = 240.0;
const INNER: usize = 8;
/// Time by which the wheels turn behind the command (s): damping over stiffness of their motors.
const STEER_LAG: f64 = 0.04;

struct Drive {
    world: RigidWorld,
    course: Course,
    rover: Rover,
    way: Way,
    /// Follows the plan; its clock waits when the rover falls behind.
    pilot: Pilot,
    time: f64,
    strip: panel::Strip,
    /// Hub of the front left wheel over the ground while the body swings.
    trail: Vec<Vec3>,
    /// Every moving body.
    moving: Vec<BodyHandle>,
    ledger: Ledger,
    tallies: [Tally; PARTS.len()],
    /// Largest distance of the front left hub from its straight line, and of the middle from the
    /// place of the turn (m).
    off_line: f64,
    off_spot: f64,
    /// Largest opening of a linkage (m).
    gap: f64,
    /// Where the centre of mass was when the see-saw began to tip, past its hinge (m). NaN before.
    tipped: f64,
    /// Share of the load on the front wheels, smoothed, and with the pitch (rad) at the moment the rear
    /// wheels lift off the tread before the last edge up. NaN before.
    share: f64,
    edge: [f64; 2],
    board_rest: f64,
    states: States,
}

fn build() -> Result<Box<dyn Scene>> {
    let part = match std::env::var("ROVER_PART").as_deref() {
        Ok("swing") => Part::Swing,
        Ok("spin") => Part::Spin,
        Ok("logs") => Part::Logs,
        Ok("down") => Part::Down,
        Ok("up") => Part::Up,
        Ok("plank") => Part::Plank,
        _ => Part::Rocks,
    };
    Ok(Box::new(Drive::new(FRICTION, part)?))
}

impl Drive {
    /// Rover standing where `part` of the course begins.
    fn new(friction: f64, part: Part) -> Result<Self> {
        let mut world = RigidWorld::new()?;
        world.solver.substeps = INNER;
        let way = Way::new();
        let course = Course::build(&mut world, way.corner, friction)?;
        let clock = way.begin(part);
        let start = way.plan.at(clock);
        let floor = if part == Part::Up { 0.0 } else { DECK };
        let at = Transform::new(
            Vec3::new(start.at[0], floor, start.at[1]),
            Quat::from_rotation_y(start.yaw),
        );
        let rover = Rover::build(&mut world, at, Mount::Sprung, friction)?;
        let mut moving = rover.bodies();
        moving.push(course.board);
        moving.extend(course.loose());
        let ledger = Ledger::begin(&world, &moving, &rover)?;
        let board_rest = course.board_tilt(&world);
        Ok(Self {
            world,
            course,
            rover,
            way,
            pilot: Pilot {
                clock,
                lead: STEER_LAG,
                ..Default::default()
            },
            time: 0.0,
            strip: panel::Strip::default(),
            trail: Vec::new(),
            moving,
            ledger,
            tallies: [Tally::default(); PARTS.len()],
            off_line: 0.0,
            off_spot: 0.0,
            gap: 0.0,
            tipped: f64::NAN,
            share: 0.5,
            edge: [f64::NAN; 2],
            board_rest,
            states: States::from_env()?,
        })
    }

    /// One step: the wheels are steered and driven toward the planned place, nothing else.
    fn advance(&mut self, h: f64) -> Result<()> {
        let pose = self.rover.pose(&self.world);
        let at = [pose.position.x, pose.position.z];
        let [steer, go] = self.pilot.step(&self.way.plan, at, yaw(pose), h);
        self.rover.drive(&mut self.world, steer, go, h)?;
        self.ledger.before(&self.world, &self.moving)?;
        self.world.step(h)?;
        self.time += h;
        self.ledger.after(&self.world, &self.rover)?;
        self.ledger.hinge += self.course.hinge_loss(&self.world)? * h;
        self.measure(h)
    }

    fn part(&self) -> Part {
        self.way.part(self.pilot.clock)
    }

    /// Lean to the right and nose up (rad).
    fn lean(&self) -> [f64; 2] {
        let turn = self.rover.pose(&self.world).rotation;
        [-(turn * Vec3::Z).y.asin(), (turn * Vec3::X).y.asin()]
    }

    fn travel(&self) -> [f64; 4] {
        self.rover.readings.map(|r| r.travel)
    }

    fn measure(&mut self, h: f64) -> Result<()> {
        // The rover first settles on its springs.
        if self.time < 0.5 {
            return Ok(());
        }
        let part = self.part();
        let pose = self.rover.pose(&self.world);
        let speed = self.world.scene.body_velocity(self.rover.body)?.linear;
        let slip = self.ledger.slip.iter().sum();
        let (travel, [lean, _]) = (self.travel(), self.lean());
        let k = PARTS.iter().position(|p| *p == part).unwrap_or(0);
        self.tallies[k].add(h, speed.x.hypot(speed.z), travel, lean, slip);
        self.gap = self
            .rover
            .readings
            .iter()
            .fold(self.gap, |m, r| m.max(r.gap));
        match part {
            Part::Swing => {
                let hub = self.world.scene.body_pose(self.rover.wheel(0))?.position;
                let off = (hub.z - self.way.line[0][1]).abs();
                self.off_line = self.off_line.max(off);
            }
            Part::Spin if self.pilot.clock > self.way.begin(Part::Spin) + 1.0 => {
                let [x, z] = self.way.corner;
                let off = (pose.position.x - x).hypot(pose.position.z - z);
                self.off_spot = self.off_spot.max(off);
            }
            Part::Up => {
                let mut loads = [0.0; 2];
                for pair in self.world.contact_pairs() {
                    let wheel = (0..4).find(|k| pair.bodies.contains(&Some(self.rover.wheel(*k))));
                    let up = pair
                        .points
                        .iter()
                        .map(|p| p.force_on_b.y.abs() * p.sample_dt);
                    if let Some(k) = wheel {
                        loads[k / 2] += up.sum::<f64>();
                    }
                }
                let share = loads[0] / (loads[0] + loads[1]).max(1e-9);
                self.share += (share - self.share) * h / 0.05;
                let hub = self.world.scene.body_pose(self.rover.wheel(2))?.position;
                let near = way::STEPS_UP + 3.0 * way::TREAD - LAYOUT.radius;
                let tread = DECK - RISER + LAYOUT.radius;
                // The last time counts: a wheel that rolls against the edge first hops a little.
                let lift = hub.y - tread;
                if self.way.corner[1] - hub.z > near && (0.002..0.005).contains(&lift) {
                    self.edge = [self.lean()[1], self.share];
                }
            }
            Part::Plank if self.tipped.is_nan() => {
                let turned = self.course.board_tilt(&self.world) - self.board_rest;
                if turned.abs() > 0.01 {
                    let (_, centre) = self.rover.centre(&self.world)?;
                    self.tipped = self.course.hinge.z - centre.z;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Yaw, pitch, distance and height of the aim at the times of the plan.
    fn views(&self) -> [(f64, [f64; 4]); 13] {
        let at = |part| self.way.begin(part);
        let front = |degrees: f64| degrees.to_radians();
        [
            (0.0, [front(62.0), 0.30, 3.0, -0.02]),
            (2.6, [front(58.0), 0.17, 1.72, -0.06]),
            (at(Part::Swing) - 1.5, [front(62.0), 0.17, 1.70, -0.06]),
            (at(Part::Swing) + 1.5, [front(66.0), 0.42, 2.9, -0.05]),
            (at(Part::Spin) - 0.5, [front(100.0), 0.42, 2.9, -0.05]),
            (at(Part::Spin) + 5.0, [front(146.0), 0.28, 2.3, -0.06]),
            (at(Part::Logs) + 1.2, [front(152.0), 0.12, 1.60, -0.06]),
            (at(Part::Down) - 0.8, [front(150.0), 0.12, 1.60, -0.06]),
            (at(Part::Down) + 2.0, [front(120.0), 0.20, 2.3, -0.05]),
            (at(Part::Up) - 0.5, [front(112.0), 0.20, 1.95, -0.05]),
            (at(Part::Plank) - 0.4, [front(108.0), 0.20, 1.95, -0.05]),
            (at(Part::Plank) + 1.8, [front(125.0), 0.16, 2.9, -0.05]),
            (self.way.plan.seconds(), [front(140.0), 0.20, 2.6, -0.02]),
        ]
    }

    /// How far the camera aims from the middle toward itself: near the front corner when close.
    fn aside(distance: f64) -> f64 {
        0.36 - 0.18 * ((distance - 1.4) / 1.5).clamp(0.0, 1.0)
    }

    fn camera(&self) -> Camera {
        let (views, clock) = (self.views(), self.pilot.clock);
        let last = views.len() - 2;
        let passed = views[1..=last].iter().take_while(|v| v.0 <= clock);
        let k = passed.count();
        let ((t0, a), (t1, b)) = (views[k], views[k + 1]);
        let u = ease((clock - t0) / (t1 - t0));
        let v: [f64; 4] = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * u);
        let toward = Vec3::new(v[0].sin(), 0.0, v[0].cos());
        let body = self.rover.pose(&self.world).position;
        Camera {
            yaw: v[0],
            pitch: v[1],
            distance: v[2],
            target: body + toward * Self::aside(v[2]) + Vec3::Y * v[3],
        }
    }
}

/// Name of a part of the course and one line about it.
fn label(part: Part) -> [&'static str; 2] {
    match part {
        Part::Rocks => [
            "Rocks, sliding sideways",
            "all wheels steer alike, the body faces ahead",
        ],
        Part::Swing => [
            "Swinging the body",
            "the front left wheel keeps a straight line",
        ],
        Part::Spin => ["Turning on the spot", "each wheel rolls round the middle"],
        Part::Logs => ["Logs, 0.5 m/s", "every wheel goes up and down by itself"],
        Part::Down => ["Down four steps of 14 cm", "the wheels are 40 cm across"],
        Part::Up => ["Up four steps of 14 cm", "all four wheels push"],
        Part::Plank => ["See-saw", "it tips over by the weight of the rover"],
    }
}

impl Scene for Drive {
    fn step(&mut self, dt: f64) -> Result<()> {
        let count = (dt * RATE).round().max(1.0);
        let h = dt / count;
        self.picture(count as usize, h)?;
        if self.part() == Part::Swing {
            let hub = self.world.scene.body_pose(self.rover.wheel(0))?.position;
            self.trail.push(hub.with_y(DECK + 0.004));
        }
        let [lean, pitch] = self.lean().map(f64::to_degrees);
        self.strip.add(panel::Sample {
            time: self.time,
            travel: self.travel().map(|t| 1e3 * t),
            lean,
            pitch,
        });
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        canvas.ground(|canvas| {
            self.course.draw(&self.world, canvas);
            canvas.polyline(&self.trail, 0.009, palette::CORAL);
        });
        canvas.hero(|canvas| self.rover.draw(&self.world, canvas));
        canvas.side = Some(0.28);
        let stops = [-1e3 * TRAVEL[0], 1e3 * TRAVEL[1]];
        canvas.panel(self.strip.panel(stops));
        for line in label(self.part()) {
            canvas.text(line);
        }
        let camera = self.camera();
        canvas.focus = Some(camera.target);
        canvas.camera = Some(camera);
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
        let [rocks, swing, _, logs, _, up, _] = &self.tallies;
        let end = self.rover.pose(&self.world).position;
        let gone = self.way.corner[1] - end.z;
        let (mass, centre) = self.rover.centre(&self.world).unwrap_or((f64::NAN, end));
        let stray = self.ledger.stray(&self.world, &self.moving, &self.rover);
        let pose = self.rover.pose(&self.world);
        let ahead = (centre - pose.position).dot(pose.rotation * Vec3::X);
        let last = last_step(RISER, ahead, centre.y - DECK, mass * 9.81, WHEEL_RATE);
        let [pitch, share] = self.edge;
        let past = self.tipped - self.course.tipping_point(mass);
        vec![
            speed_check("logs", logs, SPEED),
            speed_check("steps up", up, STAIR_SPEED),
            Check::at_least(
                "logs: travel of every wheel",
                1e3 * logs.least_range(),
                40.0,
                "mm",
            ),
            Check::at_most(
                "logs: time on a stop",
                100.0 * logs.most_stopped(),
                2.0,
                "%",
            ),
            Check::at_most("logs: lean of the body", logs.lean.to_degrees(), 6.0, "deg"),
            Check::at_most("swing: wheel off its line", 1e3 * self.off_line, 20.0, "mm"),
            Check::at_most("turn: middle off the spot", 1e3 * self.off_spot, 50.0, "mm"),
            Check::at_most("flat: sliding per way", 100.0 * swing.slip(), 5.0, "%"),
            Check::at_most("rocks: sliding per way", 100.0 * rocks.slip(), 30.0, "%"),
            Check::at_most("logs: sliding per way", 100.0 * logs.slip(), 30.0, "%"),
            Check::at_most("steps: grip needed, by hand", last.grip, FRICTION, ""),
            Check::within(
                "last step: nose up off the hand value",
                (pitch - last.pitch).to_degrees(),
                1.5,
                "deg",
            ),
            Check::within(
                "last step: front load off the hand value",
                share - last.share,
                0.03,
                "",
            ),
            Check::note("last step: nose up", pitch.to_degrees(), "deg"),
            Check::note("last step: share of the load in front", share, ""),
            Check::at_least("way along the second leg", gone, way::FINISH - 0.1, "m"),
            Check::within("see-saw: tips off the hand value", 1e3 * past, 50.0, "mm"),
            Check::within(
                "energy unaccounted, of the motors' work",
                100.0 * stray.unwrap_or(f64::NAN),
                5.0,
                "%",
            ),
            Check::at_most("opening of the linkages", 1e3 * self.gap, 1.0, "mm"),
            Check::note("work of the motors", self.rover.work.iter().sum(), "J"),
            Check::note("mass of the rover", mass, "kg"),
            Check::note("wheel radius", 1e3 * LAYOUT.radius, "mm"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_film_is_as_long_as_the_plan() {
        let plan = Way::new().plan.seconds();
        assert!((SPEC.seconds - plan - 1.0).abs() < 1.0, "{plan}");
    }

    /// Way past the last riser after driving the steps up at `friction` (m).
    fn climb(friction: f64) -> f64 {
        let mut drive = Drive::new(friction, Part::Up).unwrap();
        for _ in 0..(12.0 * RATE) as usize {
            drive.advance(1.0 / RATE).unwrap();
        }
        let gone = drive.way.corner[1] - drive.rover.pose(&drive.world).position.z;
        gone - way::STEPS_UP - 3.0 * way::TREAD
    }

    #[test]
    fn the_rover_climbs_with_grip_and_fails_on_slippery_steps() {
        assert!(climb(1.0) > 0.4);
        assert!(climb(0.7) < 0.0);
    }
}
