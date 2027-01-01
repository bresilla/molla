//! The rover's front axle on the rocks, seen from close by, over the first part of its drive.

use super::course::DECK;
use super::way::Part;
use super::{Drive, FRICTION, TRAVEL};
use crate::harness::follow::{Filmed, passing};
use crate::harness::prelude::*;
use crate::render::draw::Camera;
use crate::render::video_capture::FPS;
use crate::vehicles::rover::layout::LAYOUT;

pub const SPEC: Spec = Spec {
    name: "rover_rocks",
    about: "The front wheels of a rover ride over fixed and loose rocks, each on its own spring.",
    look_for: "the arms and the green springs beside each wheel: one gives way while the other stretches, and the frame between them stays almost level. Loose rocks roll away under the tyres.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 1.3, 1.3, 0.12)),
    seconds: 12.0,
    limits: Limits {
        budget: 1500.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

struct Rocks {
    drive: Drive,
    path: Filmed,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut rocks = Rocks {
        drive: Drive::new(FRICTION, Part::Rocks)?,
        path: Filmed::new(1.0 / f64::from(FPS)),
    };
    rocks.path.add(rocks.camera());
    Ok(Box::new(rocks))
}

impl Rocks {
    /// Mean speed of the plan over the time that the drive is measured, its start from rest included (m/s).
    fn planned(&self) -> f64 {
        let (end, time) = (self.drive.time, self.drive.tallies[0].time);
        let count = 2000;
        let speeds = (0..count).map(|k| {
            let at = end - time * (k as f64 + 0.5) / count as f64;
            let [ahead, right, _] = self.drive.way.plan.at(at).speed;
            ahead.hypot(right)
        });
        speeds.sum::<f64>() / count as f64
    }

    /// Goes along with the planned drive in front of the front axle, a little to its right, and
    /// comes closer at the start.
    fn camera(&self) -> Camera {
        let clock = self.drive.pilot.clock;
        let [x, z] = self.drive.way.plan.at(clock).at;
        let near = passing(clock / 4.0);
        let round = passing((clock - 3.0) / 8.0);
        Camera {
            yaw: 1.05 + 0.35 * round,
            pitch: 0.24 - 0.12 * near,
            distance: 2.3 - 0.95 * near,
            target: Vec3::new(x + 0.8 * LAYOUT.reach, DECK + 0.22, z),
        }
    }
}

impl Scene for Rocks {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.drive.step(dt)?;
        self.path.add(self.camera());
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let drive = &self.drive;
        canvas.tile = Some(tile::ROBOT);
        canvas.ground(|canvas| drive.course.draw(&drive.world, canvas));
        canvas.hero(|canvas| drive.rover.draw(&drive.world, canvas));
        canvas.side = Some(0.28);
        canvas.panel(drive.strip.panel([-1e3 * TRAVEL[0], 1e3 * TRAVEL[1]]));
        canvas.text("grey rocks are fixed, yellow ones roll away");
        let camera = self.camera();
        canvas.focus = Some(camera.target);
        canvas.camera = Some(camera);
    }

    fn rows(&self) -> Option<RowTotals> {
        self.drive.rows()
    }

    fn sample(&self) -> Result<Sample> {
        self.drive.sample()
    }

    fn checks(&self) -> Vec<Check> {
        let drive = &self.drive;
        let rocks = &drive.tallies[0];
        let work: f64 = drive.rover.work.iter().sum();
        let mut out = vec![
            super::speed_check("rocks", rocks, self.planned()),
            Check::at_least(
                "travel of every wheel",
                1e3 * rocks.least_range(),
                40.0,
                "mm",
            ),
            Check::at_most(
                "energy unaccounted at most, of the motors' work",
                100.0 * drive.ledger.widest / work.max(1.0),
                5.0,
                "%",
            ),
            Check::at_most("opening of the linkages", 1e3 * drive.gap, 1.0, "mm"),
            self.path.check(),
            Check::note("lean of the body", rocks.lean.to_degrees(), "deg"),
        ];
        let names = ["front left", "front right", "rear left", "rear right"];
        for ((name, [low, high]), stopped) in names.iter().zip(rocks.travel).zip(rocks.stopped) {
            out.push(Check::note(format!("{name}: lowest"), 1e3 * low, "mm"));
            out.push(Check::note(format!("{name}: highest"), 1e3 * high, "mm"));
            out.push(Check::note(format!("{name}: on a stop"), stopped, "s"));
        }
        out
    }
}
