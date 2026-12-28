//! Rover with four driven and steered wheels on one continuous course.

mod course;
mod ledger;
mod marks;
pub mod rocks;
mod states;
mod way;

use super::rover::layout::LAYOUT;
use super::rover::machine::{Mount, RIDE, Rover, TRAVEL, WHEEL_RATE, yaw};
use super::rover::panel;
use crate::harness::follow::{Filmed, passing};
use crate::harness::prelude::*;
use crate::harness::steering::Pilot;
use crate::render::draw::Camera;
use crate::render::video_capture::FPS;
use course::{Course, DECK, RISER};
use ledger::Ledger;
use marks::{PARTS, Tally, last_step, speed_check, tipping};
use states::States;
use way::{Part, SPEED, STAIR_SPEED, Way};

pub const SPEC: Spec = Spec {
    name: "rover_course",
    about: "A rover turns on the spot and then crosses slanted logs, steps and a see-saw in one drive.",
    look_for: "all four wheels steer in for the turn on the spot; on the logs every wheel goes up and down by itself while the frame stays calm; four steps down and up again, where the front springs stretch to their stops for a moment while the rear wheels climb the last edge; and the see-saw tips over under the weight of the rover.",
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
/// Heights of the rear hubs over their place on the tread between which the last step up is read (m).
const LIFTED: [f64; 2] = [0.002, 0.005];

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
    /// Height of the rear hub over its place on the tread at that moment (m).
    lifted: f64,
    board_rest: f64,
    states: States,
    path: Filmed,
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
    let mut drive = Drive::new(FRICTION, part)?;
    drive.skip()?;
    drive.path.add(drive.camera());
    Ok(Box::new(drive))
}

impl Drive {
    /// Rover standing where `part` of the course begins.
    fn new(friction: f64, part: Part) -> Result<Self> {
        Self::on(Way::new(), friction, part)
    }

    /// The same on a plan of its own.
    fn on(way: Way, friction: f64, part: Part) -> Result<Self> {
        let mut world = RigidWorld::new()?;
        world.solver.substeps = INNER;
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
            lifted: f64::NAN,
            board_rest,
            states: States::from_env()?,
            path: Filmed::new(1.0 / f64::from(FPS)),
        })
    }

    /// One step: the wheels are steered and driven toward the planned place, nothing else.
    fn advance(&mut self, h: f64) -> Result<()> {
        let pose = self.rover.pose(&self.world);
        let at = [pose.position.x, pose.position.z];
        let [steer, go] = self.pilot.step(&self.way.plan, at, yaw(pose), h);
        self.rover.drive(&mut self.world, steer, go, h)?;
        self.ledger
            .step(&mut self.world, &self.moving, &self.rover, h)?;
        self.rover.read(&self.world, h)?;
        self.time += h;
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
                if self.way.corner[1] - hub.z > near && (LIFTED[0]..LIFTED[1]).contains(&lift) {
                    self.edge = [self.lean()[1], self.share];
                    self.lifted = lift;
                }
            }
            Part::Plank if self.tipped.is_nan() => {
                let turned = self.course.board_tilt(&self.world) - self.board_rest;
                if turned.abs() > marks::TIPPED {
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
            (at(Part::Down) + 2.0, [front(142.0), 0.20, 2.0, -0.05]),
            (at(Part::Up) - 0.5, [front(144.0), 0.30, 1.85, -0.05]),
            (at(Part::Plank) - 0.4, [front(146.0), 0.28, 1.85, -0.05]),
            (at(Part::Plank) + 1.8, [front(146.0), 0.22, 2.1, -0.05]),
            (self.way.plan.seconds(), [front(146.0), 0.20, 2.3, -0.02]),
        ]
    }

    /// Height of the rover over the lowest ground, at the place `gone` along the second leg, with the
    /// steps and the see-saw rounded off.
    fn height(gone: f64) -> f64 {
        let past = |from: f64, to: f64| passing((gone - from) / (to - from));
        let stairs = 3.0 * way::TREAD + 0.6;
        let down = past(way::STEPS_DOWN - 0.6, way::STEPS_DOWN + stairs);
        let up = past(way::STEPS_UP - 0.6, way::STEPS_UP + stairs);
        let [near, far] = way::PLANK;
        let middle = 0.5 * (near + far);
        let board = past(near - 0.4, middle) * (1.0 - past(middle, far + 0.4));
        DECK + RIDE - DECK * (down - up) + 0.2 * board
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
        let u = passing((clock - t0) / (t1 - t0));
        let v: [f64; 4] = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * u);
        let toward = Vec3::new(v[0].sin(), 0.0, v[0].cos());
        let [x, z] = self.way.plan.at(clock).at;
        let gone = self.way.corner[1] - z;
        let body = Vec3::new(x, Self::height(gone), z);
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
        self.path.add(self.camera());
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
        for part in PARTS {
            canvas.reserve(label(part));
        }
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
        let work: f64 = self.rover.work.iter().sum();
        let widest = self.ledger.widest;
        let pose = self.rover.pose(&self.world);
        let ahead = (centre - pose.position).dot(pose.rotation * Vec3::X);
        let by_hand = |step| last_step(step, ahead, centre.y - DECK, mass * 9.81, WHEEL_RATE);
        // What is left of the step when its pitch and load are read. NaN counts as the whole step.
        let (whole, last) = (by_hand(RISER), by_hand(RISER - self.lifted.max(0.0)));
        let [pitch, share] = self.edge;
        let tipping = tipping(mass, centre.y - DECK, STAIR_SPEED);
        vec![
            self.path.check(),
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
            // The limit is a wish for a calm frame, not a calculated value.
            Check::at_most("logs: lean of the body", logs.lean.to_degrees(), 6.0, "deg"),
            Check::at_most("swing: wheel off its line", 1e3 * self.off_line, 20.0, "mm"),
            Check::at_most("turn: middle off the spot", 1e3 * self.off_spot, 50.0, "mm"),
            Check::at_most("flat: sliding per way", 100.0 * swing.slip(), 5.0, "%"),
            Check::at_most("rocks: sliding per way", 100.0 * rocks.slip(), 30.0, "%"),
            Check::at_most("logs: sliding per way", 100.0 * logs.slip(), 30.0, "%"),
            Check::at_most("steps: grip needed, by hand", whole.grip, FRICTION, ""),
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
            Check::note("last step: rear wheels risen by", 1e3 * self.lifted, "mm"),
            Check::note("last step: share of the load in front", share, ""),
            Check::at_least("way along the second leg", gone, way::FINISH - 0.1, "m"),
            Check::within(
                "see-saw: tips off the hand value",
                1e3 * (self.tipped - tipping),
                50.0,
                "mm",
            ),
            Check::note("see-saw: tips past its hinge", 1e3 * self.tipped, "mm"),
            Check::note("see-saw: by hand", 1e3 * tipping, "mm"),
            Check::note("energy unaccounted, at most", widest, "J"),
            Check::at_most(
                "energy unaccounted at most, of the motors' work",
                100.0 * widest / work.max(1.0),
                5.0,
                "%",
            ),
            Check::note(
                "steps with contacts shared out evenly",
                self.ledger.unsplit,
                "",
            ),
            Check::at_most("opening of the linkages", 1e3 * self.gap, 1.0, "mm"),
            Check::note("work of the motors", work, "J"),
            Check::note("mass of the rover", mass, "kg"),
            Check::note("wheel radius", 1e3 * LAYOUT.radius, "mm"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::steering::Plan;

    #[test]
    fn the_film_is_as_long_as_the_plan() {
        let plan = Way::new().plan.seconds();
        assert!((SPEC.seconds - plan - 1.0).abs() < 1.0, "{plan}");
    }

    /// Mean travel of the springs (mm) of a rover that drives straight ahead on the flat, over its last
    /// half second.
    fn straight(friction: f64) -> [f64; 4] {
        let mut way = Way::new();
        let start = way.plan.at(way.begin(Part::Swing)).at;
        let mut plan = Plan::new(start, 0.0);
        let ahead = |speed: f64| [speed, 0.0, 0.0];
        plan.stand(0.5, ahead(1.0));
        plan.go(0.9, None, |u, _| ahead(SPEED * passing(u)));
        plan.go(5.5, None, |_, _| ahead(SPEED));
        way.plan = plan;
        let mut drive = Drive::on(way, friction, Part::Rocks).unwrap();
        let mut sum = [0.0; 4];
        for k in 0..(6.5 * RATE) as usize {
            drive.advance(1.0 / RATE).unwrap();
            if k >= (6.0 * RATE) as usize {
                let now = drive.travel();
                sum = std::array::from_fn(|w| sum[w] + 1e3 * now[w] / (0.5 * RATE));
            }
        }
        sum
    }

    /// Travel (mm) of a rover standing on ice.
    fn on_ice() -> [f64; 4] {
        let mut drive = Drive::new(0.0, Part::Rocks).unwrap();
        for _ in 0..(0.75 * RATE) as usize {
            drive.advance(1.0 / RATE).unwrap();
        }
        drive.travel().map(|t| 1e3 * t)
    }

    #[test]
    fn a_rolling_rover_rides_as_high_as_on_ice() {
        let (ice, rolling) = (on_ice(), straight(FRICTION));
        println!("on ice {ice:.2?} mm, rolling {rolling:.2?} mm");
        for (a, b) in ice.iter().zip(rolling) {
            assert!((a - b).abs() < 1.5, "{ice:?} {rolling:?}");
        }
    }

    /// Height of the rear hubs over their place on the top after driving the steps up at
    /// `friction` (m).
    fn climb(friction: f64) -> f64 {
        let mut drive = Drive::new(friction, Part::Up).unwrap();
        for _ in 0..(12.0 * RATE) as usize {
            drive.advance(1.0 / RATE).unwrap();
        }
        let hubs = [2, 3].map(|k| {
            let hub = drive.world.scene.body_pose(drive.rover.wheel(k)).unwrap();
            hub.position.y - DECK - LAYOUT.radius
        });
        hubs[0].min(hubs[1])
    }

    #[test]
    fn the_see_saw_tips_where_the_hand_value_says_at_other_speeds() {
        for speed in [0.25, 0.6] {
            let way = Way::with_plank(speed);
            let mut drive = Drive::on(way, FRICTION, Part::Plank).unwrap();
            let (mass, centre) = drive.rover.centre(&drive.world).unwrap();
            let hand = tipping(mass, centre.y - DECK, speed);
            while drive.tipped.is_nan() && drive.time < 16.0 {
                drive.advance(1.0 / RATE).unwrap();
            }
            println!(
                "at {speed} m/s the see-saw tips {:.1} mm past its hinge, by hand {:.1} mm",
                1e3 * drive.tipped,
                1e3 * hand
            );
            assert!(
                (drive.tipped - hand).abs() < 0.02,
                "{} {hand}",
                drive.tipped
            );
        }
    }

    #[test]
    #[ignore = "table of the energy of a turn on the spot over the step, not a check"]
    fn energy_of_a_turn() {
        for (split, inner) in [
            (1.0, INNER),
            (2.0, INNER / 2),
            (4.0, INNER / 4),
            (8.0, INNER / 8),
        ] {
            let h = 1.0 / (split * RATE);
            let mut drive = Drive::new(FRICTION, Part::Spin).unwrap();
            drive.world.solver.substeps = inner;
            let mut ends = 0.0;
            for _ in 0..(7.0 / h) as usize {
                drive.advance(h).unwrap();
                let powers = drive.rover.readings.map(|r| r.steer_torque * r.steer_rate);
                ends += powers.iter().sum::<f64>() * h;
            }
            let gap = drive
                .ledger
                .stray(&drive.world, &drive.moving, &drive.rover);
            let (gap, [drives, steers]) = (gap.unwrap(), drive.rover.work);
            println!(
                "step 1/{:.0} s: drives {drives:.2} J, steering {steers:.2} J by angle and {ends:.2} J by end rates, contacts {:.2} J; unaccounted {gap:.2} J and {:.2} J",
                1.0 / h,
                drive.ledger.contact,
                gap + ends - steers
            );
        }
    }

    #[test]
    fn the_rover_climbs_with_grip_and_fails_on_slippery_steps() {
        let up = [1.0, 0.7].map(climb);
        println!("rear hubs over the top: {up:?} m");
        assert!(up[0] > -0.01, "{up:?}");
        assert!(up[1] < -0.5 * RISER, "{up:?}");
    }
}
