//! Rover with four driven and steered wheels on one continuous course.

mod course;
mod layout;
mod panel;
mod rover;
mod way;

use crate::harness::prelude::*;
use crate::harness::steering::{Pilot, ease};
use crate::render::draw::Camera;
use course::{Course, DECK};
use layout::LAYOUT;
use rover::{Rover, yaw};
use way::{Part, Way};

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
const RATE: f64 = 480.0;
const INNER: usize = 4;


struct Drive {
    world: RigidWorld,
    course: Course,
    rover: Rover,
    way: Way,
    pilot: Pilot,
    time: f64,
    strip: panel::Strip,
    /// Hub of the front left wheel over the ground while the body swings.
    trail: Vec<Vec3>,
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(Drive::new(FRICTION)?))
}

impl Drive {
    fn new(friction: f64) -> Result<Self> {
        let mut world = RigidWorld::new()?;
        world.solver.substeps = INNER;
        let way = Way::new();
        let course = Course::build(&mut world, way.corner, friction)?;
        let rover = Rover::build(&mut world, DECK, friction)?;
        Ok(Self {
            world,
            course,
            rover,
            way,
            pilot: Pilot::default(),
            time: 0.0,
            strip: panel::Strip::default(),
            trail: Vec::new(),
        })
    }

    /// Steers and drives the rover toward its planned place over the next `h` seconds.
    fn drive(&mut self, h: f64) -> Result<()> {
        let pose = self.rover.pose(&self.world);
        let at = [pose.position.x, pose.position.z];
        let [steer, go] = self.pilot.step(&self.way.plan, at, yaw(pose), h);
        self.rover.drive(&mut self.world, steer, go, h)
    }

    fn part(&self) -> Part {
        self.way.part(self.pilot.clock)
    }

    fn sample_panel(&self) -> panel::Sample {
        let turn = self.rover.pose(&self.world).rotation;
        panel::Sample {
            time: self.time,
            travel: [0.0; 4],
            lean: -(turn * Vec3::Z).y.asin().to_degrees(),
            pitch: (turn * Vec3::X).y.asin().to_degrees(),
        }
    }

    /// Yaw, pitch, distance and height of the aim at the times of the plan.
    fn views(&self) -> [(f64, [f64; 4]); 12] {
        let at = |part| self.way.begin(part);
        let front = |degrees: f64| degrees.to_radians();
        [
            (0.0, [front(62.0), 0.30, 3.0, -0.02]),
            (2.4, [front(60.0), 0.20, 1.75, -0.08]),
            (at(Part::Swing) - 1.5, [front(66.0), 0.18, 1.7, -0.08]),
            (at(Part::Swing) + 1.5, [front(66.0), 0.42, 2.9, -0.05]),
            (at(Part::Spin) - 0.5, [front(100.0), 0.42, 2.9, -0.05]),
            (at(Part::Spin) + 5.0, [front(146.0), 0.28, 2.3, -0.06]),
            (at(Part::Logs) + 1.2, [front(150.0), 0.13, 1.6, -0.09]),
            (at(Part::Down) - 0.8, [front(148.0), 0.13, 1.6, -0.09]),
            (at(Part::Down) + 2.0, [front(122.0), 0.16, 3.0, -0.05]),
            (at(Part::Up) - 0.5, [front(118.0), 0.16, 3.0, -0.05]),
            (at(Part::Plank) + 1.0, [front(125.0), 0.16, 2.9, -0.05]),
            (self.way.plan.seconds(), [front(140.0), 0.20, 2.6, -0.02]),
        ]
    }

    fn camera(&self) -> Camera {
        let views = self.views();
        let last = views.len() - 2;
        let k = views[1..=last].iter().take_while(|v| v.0 <= self.pilot.clock).count();
        let ((t0, a), (t1, b)) = (views[k], views[k + 1]);
        let u = ease((self.pilot.clock - t0) / (t1 - t0));
        let v: [f64; 4] = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * u);
        let toward = Vec3::new(v[0].sin(), 0.0, v[0].cos());
        let body = self.rover.pose(&self.world).position;
        Camera {
            yaw: v[0],
            pitch: v[1],
            distance: v[2],
            target: body + toward * 0.22 + Vec3::Y * v[3],
        }
    }
}

/// Name of a part of the course and one line about it.
fn label(part: Part) -> [&'static str; 2] {
    match part {
        Part::Rocks => ["Rocks, sliding sideways", "all wheels steer alike, the body faces ahead"],
        Part::Swing => ["Swinging the body", "the front left wheel keeps a straight line"],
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
        for _ in 0..count as usize {
            self.drive(h)?;
            self.world.step(h)?;
            self.time += h;
        }
        if self.part() == Part::Swing {
            let hub = self.rover.wheel_pose(&self.world, 0).position;
            self.trail.push(hub.with_y(DECK + 0.004));
        }
        let sample = self.sample_panel();
        self.strip.add(sample);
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
        canvas.panel(self.strip.panel([-60.0, 80.0]));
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
        let end = self.rover.pose(&self.world).position;
        let gone = self.way.corner[1] - end.z;
        vec![
            Check::at_most("largest distance behind the plan", self.pilot.most_lag, 0.15, "m"),
            Check::at_least("way along the second leg", gone, way::FINISH - 0.1, "m"),
            Check::note("height of the body over the deck", end.y - DECK, "m"),
            Check::note("wheel radius", LAYOUT.radius, "m"),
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
}
