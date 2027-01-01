//! A robot bird with cloth wings that flies, dives and swims.

mod bird;
mod books;
mod mission;
mod picture;
mod pilot;

use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::render::draw::Camera;
use bird::Bird;
use books::Books;
use mission::{Leg, Mission, PLAN, Plan};
use molla_solvers::devices::Water;
use picture::Splash;
use pilot::Pilot;

pub const SPEC: Spec = Spec {
    name: "robot_bird",
    about: "A 250 g robot bird with cloth wings flies, dives, swims with the same wings and flaps its way out of the water again.",
    look_for: "the cloth twists one way on the downstroke and the other way on the upstroke, which drives the bird ahead; in the water the same motor beats slower and the spars give way. Nothing is played back: motor, gear, springs, air and water decide where the bird goes. The drops are only painted on.",
    view: View::Fixed(VIEW),
    seconds: FLOWN + 6.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Time of the whole flight, and how much slower the leap is shown after it (s).
const FLOWN: f64 = 13.0;
const SLOW: f64 = 4.0;
/// Height over the water at which the slow leap begins (m).
const RISING: f64 = -0.45;
const DT: f64 = 1.0 / 240.0;
const VIEW: Camera = camera([0.0, LEVEL, 0.0], 1.75, 0.55, 0.16);
const SUBSTEPS: usize = 16;
/// Height of the water above the floor and place where the flight begins (m).
const LEVEL: f64 = PLAN.level;
const HEIGHT: f64 = LEVEL + PLAN.height;
const START: f64 = -28.0;
/// Ends and half width of the basin (m).
const BASIN: [f64; 2] = [0.0, 16.0];
const HALF: f64 = 1.5;
/// Settling time of the flight before its height counts (s).
const SETTLE: f64 = 0.5;
/// Time from the first beat after which the speed of the dive is used up (s).
const RUN_OUT: f64 = 1.0;
/// How fast the camera catches up with the bird (1/s).
const AIM: f64 = 11.0;

/// The flight, and the leap of the same flight computed once more and shown slowly.
struct Show {
    live: Dip,
    again: Option<Dip>,
    /// Time of the slow picture not computed yet (s).
    owed: f64,
}

struct Dip {
    world: RigidWorld,
    bird: Bird,
    pilot: Pilot,
    splash: Splash,
    books: Books,
    time: f64,
    /// Time it took to compute the pilot and the world (s).
    spent: f64,
    mission: Mission,
    /// Height over the water (m), speed (m/s) and electric power (W) at every step.
    heights: Vec<f64>,
    speeds: Vec<f64>,
    powers: Vec<f64>,
    /// Times at which the right wing came up through its middle (s).
    beats: Vec<f64>,
    flap: f64,
    /// Place and velocity of the camera's aim.
    aim: [Vec3; 2],
    /// Sum of the speeds of swimming, once the dive has run out (m/s), and their number.
    swum: [f64; 2],
    /// Largest height error of the flight, and greatest height of the hull after the dive (m).
    off: f64,
    leap: f64,
    /// Most wing beats per second after the swim.
    fastest: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(Show {
        live: Dip::new(START, PLAN, SUBSTEPS)?,
        again: None,
        owed: 0.0,
    }))
}

impl Dip {
    /// The bird in flight at `start` along the basin.
    fn new(start: f64, plan: Plan, substeps: usize) -> Result<Self> {
        let mut world = RigidWorld::new()?;
        world.solver.substeps = substeps;
        world.devices.aero.set_water(Some(Water::fresh(LEVEL)))?;
        let pitch = pilot::CRUISE.pitch;
        let pose = Transform::new(Vec3::new(start, HEIGHT, 0.0), Quat::from_rotation_z(pitch));
        let bird = Bird::new(&mut world, pose)?;
        bird.launch(&mut world, Vec3::X * plan.speed)?;
        let books = Books::new(bird.motor.clone());
        Ok(Self {
            world,
            bird,
            pilot: Pilot::new(pitch),
            splash: Splash::default(),
            books,
            time: 0.0,
            spent: 0.0,
            mission: Mission::new(plan),
            heights: Vec::new(),
            speeds: Vec::new(),
            powers: Vec::new(),
            beats: Vec::new(),
            flap: 0.0,
            aim: [pose.position, Vec3::X * plan.speed],
            swum: [0.0; 2],
            off: 0.0,
            leap: f64::NEG_INFINITY,
            fastest: 0.0,
        })
    }

    fn advance(&mut self) -> Result<()> {
        let pose = self.bird.pose(&self.world)?;
        let velocity = self.bird.velocity(&self.world)?.linear;
        let task = self.mission.task(pose.position, velocity, DT);
        if self.mission.leg == Leg::Swim && self.mission.since > RUN_OUT {
            self.swum[0] += velocity.with_y(0.0).length();
            self.swum[1] += 1.0;
        }
        let clock = std::time::Instant::now();
        self.pilot.fly(&mut self.world, &self.bird, task, DT)?;
        self.world.step(DT)?;
        self.spent += clock.elapsed().as_secs_f64();
        self.books.enter(&self.world, &self.bird, DT)?;
        self.time += DT;

        let pose = self.bird.pose(&self.world)?;
        let velocity = self.bird.velocity(&self.world)?;
        let over = pose.position.y - LEVEL;
        self.heights.push(over);
        self.speeds.push(velocity.linear.length());
        self.powers
            .push(self.bird.drive(&self.world).electric_power);
        let flap = self.bird.angle(&self.world, self.bird.wings[0].flap)?;
        if self.flap <= 0.0 && flap > 0.0 {
            self.beats.push(self.time);
        }
        self.flap = flap;
        let [aim, drift] = &mut self.aim;
        let pull = (pose.position - *aim) * AIM * AIM + (velocity.linear - *drift) * 2.0 * AIM;
        *drift += pull * DT;
        *aim += *drift * DT;
        if self.mission.leg == Leg::Flight && self.time > SETTLE {
            self.off = self.off.max((pose.position.y - HEIGHT).abs());
        }
        if self.mission.leg >= Leg::Leap {
            self.leap = self.leap.max(over);
            self.fastest = self.fastest.max(self.beating());
        }

        for id in self.bird.strips() {
            let Some((spec, reading)) = self.world.devices.immersed.strip(id) else {
                continue;
            };
            let body = self.world.scene.body_pose(spec.body)?;
            let at = body.transform_point(spec.frame.position);
            let motion = bird::speed_of(&self.world, spec.body, spec.frame.position)?;
            self.splash.touch(at, motion, reading, LEVEL);
        }
        self.splash.step(DT, LEVEL);
        Ok(())
    }

    fn run(&mut self, time: f64) -> Result<()> {
        for _ in 0..(time / DT).round() as usize {
            self.advance()?;
        }
        Ok(())
    }

    /// Curves of the flight, with a mark at the time `now` of a slow picture.
    fn graphs(&self, now: Option<f64>) -> Panel {
        let mut sheet = Sheet::new(600, 900);
        let plots: [(&str, &[f64], (f64, f64), &[f64], Color32); 3] = [
            (
                "height over the water, m",
                &self.heights,
                (-2.4, 3.0),
                &[-2.0, -1.0, 0.0, 1.0, 2.0],
                palette::SKY,
            ),
            (
                "speed, m/s",
                &self.speeds,
                (0.0, 10.0),
                &[0.0, 5.0, 10.0],
                palette::CORAL,
            ),
            (
                "electric power, W",
                &self.powers,
                (0.0, 240.0),
                &[0.0, 100.0, 200.0],
                palette::AMBER,
            ),
        ];
        for (k, (title, list, y, y_ticks, colour)) in plots.into_iter().enumerate() {
            let top = 40 + 285 * k;
            sheet.text(64, top - 32, title, tone::INK);
            let area = Area(64, top, 510, 212);
            let axes = Axes {
                x: (0.0, FLOWN),
                y,
                x_ticks: &[0.0, 5.0, 10.0],
                y_ticks,
            };
            let map = sheet.axes(area, &axes);
            let points = list.iter().enumerate().step_by(4);
            let points = points.map(|(i, &v)| ((i + 1) as f64 * DT, v));
            sheet.curve(area, &map, points, 2.5, colour);
            if let Some(now) = now {
                sheet.line(area, map(now, y.0), map(now, y.1), 2.0, tone::INK);
            }
        }
        sheet.text(500, 868, "time, s", tone::INK);
        let cost = self.spent / self.time.max(DT);
        sheet.text(
            20,
            868,
            format!("1 s takes {cost:.2} s to compute"),
            tone::INK,
        );
        sheet.into_panel(match now {
            Some(_) => "The leap, 4 times slower",
            None => "The bird's flight",
        })
    }

    /// Wing beats in the last second.
    fn beating(&self) -> f64 {
        let late = self.beats.iter().rev();
        late.take_while(|t| self.time - **t < 1.0).count() as f64
    }

    /// Mean speed of swimming (m/s).
    fn swimming(&self) -> f64 {
        self.swum[0] / self.swum[1]
    }
}

impl Dip {
    fn draw(&self, canvas: &mut Canvas) {
        picture::basin(canvas, BASIN, HALF, LEVEL);
        canvas.hero(|canvas| self.bird.draw(&self.world, canvas));
        self.splash.draw(canvas);
        // The camera goes under the water with the bird and then looks up a little.
        let deep = (-(self.aim[0].y - LEVEL) / 0.6).clamp(0.0, 1.0);
        let deep = deep * deep * (3.0 - 2.0 * deep);
        canvas.camera = Some(Camera {
            target: self.aim[0],
            pitch: VIEW.pitch - 0.24 * deep,
            ..VIEW
        });
        let speed = self.speeds.last().copied();
        canvas.text(format!(
            "height over water {} m",
            reading(self.heights.last().copied(), 5, 2)
        ));
        canvas.text(format!("speed             {} m/s", reading(speed, 5, 1)));
        let beats = self.beating();
        canvas.text(format!("wing beats        {beats:3.0}   per s"));
        canvas.side = Some(1.0 / 3.0);
    }

    fn sample(&self) -> Result<Sample> {
        let pose = self.bird.pose(&self.world)?;
        Ok(Sample {
            finite: pose.position.is_finite() && pose.rotation.is_finite(),
            energy: None,
            clearance: Some(pose.position.y),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let deepest = self.heights.iter().copied().fold(f64::INFINITY, f64::min);
        vec![
            Check::at_most("height off its course in flight", self.off, 0.5, "m"),
            Check::at_most(
                "deepest point of the dive over the water",
                deepest,
                -0.15,
                "m",
            ),
            Check::at_most(
                "energy gained beyond the motor's work",
                self.books.risen,
                0.05,
                "J",
            ),
            Check::at_least("mean speed of swimming", self.swimming(), 0.5, "m/s"),
            Check::at_least(
                "height over the water at the end",
                self.heights.last().copied().unwrap_or(f64::NAN),
                0.8,
                "m",
            ),
            Check::at_most("time to compute a second", self.spent / self.time, 0.3, "s"),
            Check::note("most wing beats after the swim", self.fastest, "1/s"),
            Check::note("highest point after the swim", self.leap, "m"),
        ]
    }
}

impl Scene for Show {
    fn step(&mut self, dt: f64) -> Result<()> {
        if self.live.time < FLOWN - 0.5 * DT {
            return self.live.run(dt);
        }
        if let Some(bird) = &mut self.again {
            self.owed += dt / SLOW;
            let steps = (self.owed / DT + 1e-6).floor();
            self.owed -= steps * DT;
            return bird.run(steps * DT);
        }
        let mut bird = Dip::new(START, PLAN, SUBSTEPS)?;
        while bird.time < FLOWN
            && (bird.mission.leg < Leg::Leap || bird.heights.last() < Some(&RISING))
        {
            bird.advance()?;
        }
        self.again = Some(bird);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let again = self.again.as_ref();
        again.unwrap_or(&self.live).draw(canvas);
        canvas.panel_with(|| self.live.graphs(again.map(|bird| bird.time)));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.live.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        self.again.as_ref().unwrap_or(&self.live).sample()
    }

    fn checks(&self) -> Vec<Check> {
        self.live.checks()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flapping_flight_holds_its_height_for_ten_seconds() {
        let plan = Plan { dive: 1e9, ..PLAN };
        let mut bird = Dip::new(0.0, plan, SUBSTEPS).unwrap();
        bird.run(10.0 + SETTLE).unwrap();
        println!("off its height by {:.2} m at most", bird.off);
        assert!(bird.off < 0.5, "{}", bird.off);
    }

    /// Other starts and finer substeps hit the water in another way each time.
    #[test]
    fn most_birds_fly_out_of_the_water() {
        let (mut out, mut all) = (0, 0);
        for substeps in [16, 32] {
            for shift in [-0.8, -0.4, -0.2, 0.0, 0.1, 0.4, 0.8] {
                let mut bird = Dip::new(START + shift, PLAN, substeps).unwrap();
                bird.run(FLOWN).unwrap();
                let end = bird.heights.last().copied().unwrap();
                let gained = bird.books.risen;
                println!(
                    "shift {shift:4} substeps {substeps}: ends at {end:5.2} m, {gained:.3} J gained"
                );
                assert!(gained < 0.1, "{gained} J");
                all += 1;
                out += usize::from(end > 0.8);
            }
        }
        println!("{out} of {all} fly on");
        assert!(3 * out >= 2 * all, "{out} of {all}");
    }
}
