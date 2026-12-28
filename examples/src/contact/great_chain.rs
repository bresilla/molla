//! Great chain reaction: stages that each set off the next, in three rows.

#[cfg(test)]
mod beam;
mod cart;
mod catapult;
mod funnel;
#[cfg(test)]
mod gaps;
mod kit;
mod net;
mod row1;
mod seesaw;
mod silo;
mod solo;
mod stairs;
mod swing;
mod track;
mod trampoline;
mod wrecker;

use crate::harness::follow::Film;
use crate::harness::prelude::*;
use crate::render::draw::Camera;
use molla_core::{Pack, SavedState, Unpack};
use row1::{EVENTS, Row1, Without};

pub const SPEC: Spec = Spec {
    name: "great_chain_reaction",
    about: "Twenty-eight stages, each set off only by the one before.",
    look_for: "nothing is started by hand after the marble: every stage is set off by the one before it.",
    view: View::Fixed(camera([0.35, 2.35, row1::DEPTH], 1.5, 0.25, 0.10)),
    seconds: 16.4,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const H: f64 = 1.0 / 300.0;
const SLOW: f64 = 2.0;
/// Slower still while the ball is in the cloth, which takes 0.07 s: one step in each picture.
const SLOWEST: f64 = 10.0;
/// Shortest time a stage's number stays on the picture (s of video).
const READ: f64 = 1.0;
/// Time the camera takes to the next stage: the ball flies to the cloth in 1.3 s of video.
const PASS: f64 = 1.0;
const NAMES: [&str; 8] = [
    "marble loop",
    "swinging balls",
    "growing dominoes",
    "seesaw throws a ball",
    "ball bounces off a cloth",
    "ball lifts the gate",
    "wrecking ball hits a wall",
    "bricks tip the trough",
];
/// Distance, yaw and pitch of the camera on each stage.
const VIEWS: [[f64; 3]; 8] = [
    [1.5, 0.25, 0.10],
    [1.35, 0.22, 0.09],
    [1.6, 0.15, 0.10],
    [1.65, 0.10, 0.06],
    [1.0, 0.20, 0.13],
    [1.05, 0.25, 0.10],
    [1.1, 0.30, 0.14],
    [1.45, 0.35, 0.32],
];

struct Machine {
    world: RigidWorld,
    row1: Row1,
    time: f64,
    events: [Option<f64>; EVENTS.len()],
    /// What set off what; none in a run that goes on from a saved state.
    seen: Option<Touches>,
    film: Film,
    camera: Option<Camera>,
    /// How many times slower than real time the next picture runs.
    slow: f64,
    /// Folder that gets the state of the whole machine every half second.
    keep: Option<std::path::PathBuf>,
}

fn build() -> Result<Box<dyn Scene>> {
    let alone = std::env::var("GREAT_CHAIN_STAGE").ok();
    if let Some(number) = alone.and_then(|n| n.parse().ok())
        && let Some(scene) = solo::build(number)?
    {
        return Ok(scene);
    }
    let mut machine = Machine::new()?;
    machine.keep = std::env::var_os("GREAT_CHAIN_SAVE").map(Into::into);
    if let Some(path) = std::env::var_os("GREAT_CHAIN_FROM") {
        machine.restore(&std::fs::read(path)?)?;
    }
    Ok(Box::new(machine))
}

impl Machine {
    fn new() -> Result<Self> {
        let mut world = RigidWorld::new()?;
        world.solver.substeps = 4;
        rigid::ground(&mut world, 0.5)?;
        let mut row1 = Row1::add(&mut world, Without::default(), track::DROP)?;
        let gate = row1.stand_in(&mut world)?;
        let mut seen = Touches::default();
        row1.name(&mut seen);
        seen.name(gate, "silo gate");
        let mut machine = Self {
            world,
            row1,
            time: 0.0,
            events: [None; EVENTS.len()],
            seen: Some(seen),
            film: Film::passing_in(PASS),
            camera: None,
            slow: SLOW,
            keep: None,
        };
        machine.aim(0.0)?;
        Ok(machine)
    }

    /// Moves the camera on by `dt`; with zero it is only put where it is now.
    fn aim(&mut self, dt: f64) -> Result<()> {
        let stage = self.watched();
        let [distance, yaw, pitch] = VIEWS[stage - 1];
        let view = Camera {
            target: self.row1.focus(&self.world, stage)?,
            yaw,
            pitch,
            distance,
        };
        self.camera = Some(self.film.step(stage as u32, view, dt * self.slow));
        // For a picture of the whole row.
        if std::env::var_os("GREAT_CHAIN_WHOLE").is_some() {
            self.camera = Some(Camera {
                target: Vec3::new(3.9, 1.25, row1::DEPTH),
                yaw: 0.12,
                pitch: 0.12,
                distance: 6.2,
            });
        }
        let near = self.row1.at_the_cloth(&self.world);
        self.slow = if near { SLOWEST } else { SLOW };
        Ok(())
    }

    fn save(&self) -> Result<Vec<u8>> {
        let mut own = Pack::new();
        own.reals(&[self.time]);
        for event in self.events {
            own.reals(&[event.unwrap_or(f64::NAN)]);
        }
        let mut saved = SavedState::new();
        saved.put("machine", own.finish());
        saved.put("bodies", self.world.save()?);
        saved.put("row 1", self.row1.save()?);
        saved.put("camera", self.film.save());
        Ok(saved.to_bytes())
    }

    /// Goes on from a state that [`Self::save`] took.
    fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let saved = SavedState::from_bytes(saved)?;
        let mut own = Unpack::new(saved.part("machine")?);
        [self.time] = own.reals()?;
        for event in &mut self.events {
            let [time] = own.reals()?;
            *event = (!time.is_nan()).then_some(time);
        }
        own.end()?;
        self.seen = None;
        self.world.restore(saved.part("bodies")?)?;
        self.row1.restore(saved.part("row 1")?)?;
        self.film.restore(saved.part("camera")?)?;
        self.aim(0.0)
    }

    /// Time at which each stage started, from the event that ended the one before.
    fn starts(&self) -> [Option<f64>; NAMES.len()] {
        {
            let e = &self.events;
            [Some(0.0), e[0], e[2], e[3], e[4], e[5], e[6], e[7]]
        }
    }

    /// Number of the stage that is running, from 1.
    fn stage(&self) -> usize {
        self.starts().iter().flatten().count().max(1)
    }

    /// Stage the camera is on: it is at the seesaw before the last domino falls on it, and on its
    /// way to the wrecking ball while the other ball is still in the funnel.
    fn watched(&self) -> usize {
        let stage = self.stage();
        let last = self.row1.stairs.fallen(&self.world, 0.1) + 3 >= stairs::COUNT;
        match stage {
            3 if last => 4,
            6 if self.row1.in_the_funnel(&self.world) => 7,
            _ => stage,
        }
    }

    /// Label of the running stage; one that was passed on quickly stays with it for a while.
    fn label(&self) -> String {
        let starts = self.starts();
        let stage = self.stage();
        let fresh = |k: usize| starts[k].is_some_and(|t| (self.time - t) * SLOW < READ);
        if stage > 1 && fresh(stage - 2) {
            let [a, b] = [NAMES[stage - 2], NAMES[stage - 1]];
            format!("{} and {stage} of 28: {a}, {b}", stage - 1)
        } else {
            format!("{stage} of 28: {}", NAMES[stage - 1])
        }
    }
}

impl Scene for Machine {
    fn began(&self) -> f64 {
        self.time
    }

    fn slowdown(&self) -> f64 {
        self.slow
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let count = (dt / H).round().max(1.0) as usize;
        let h = dt / count as f64;
        for _ in 0..count {
            let (seen, time) = (&mut self.seen, self.time);
            let mut look = |world: &RigidWorld, part: f64| match seen.as_mut() {
                Some(seen) => seen.watch(world, time + part),
                None => Ok(()),
            };
            self.row1.step(&mut self.world, h, &mut look)?;
            self.time += h;
            self.row1.follow(&self.world)?;
            if let Some(seen) = &mut self.seen {
                self.row1.note(&self.world, seen, self.time);
            }
            let happened = self.row1.happened(&self.world);
            for ((slot, now), (stage, name)) in self.events.iter_mut().zip(happened).zip(EVENTS) {
                if now && slot.is_none() {
                    *slot = Some(self.time);
                    eprintln!("CHAIN EVENT {:6.2} s stage {stage}: {name}", self.time);
                }
            }
        }
        self.aim(dt)?;
        let halves = |time: f64| (time * 2.0 + 1e-6) as u32;
        if let Some(folder) = &self.keep
            && halves(self.time) > halves(self.time - dt)
        {
            let name = format!("at_{:.2}.state", self.time);
            std::fs::write(folder.join(name), self.save()?)?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.row1.draw(&self.world, canvas);
        canvas.camera = self.camera;
        canvas.text(self.label());
        let half = self.slow == SLOW;
        canvas.text(if half {
            "half speed"
        } else {
            "a tenth of the speed"
        });
        canvas.reserve(["7 of 28: wrecking ball hits a wall", "a tenth of the speed"]);
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut last = 0.0;
        let mut checks = Vec::new();
        for (event, (_, name)) in self.events.iter().zip(EVENTS) {
            let time = event.unwrap_or(f64::NAN);
            checks.push(Check::at_least(
                name,
                time - last,
                0.0,
                "s after the event before",
            ));
            last = time;
        }
        if let Some(seen) = &self.seen {
            let faults = seen.faults(&row1::expected());
            for tie in seen.ties(&row1::expected()) {
                eprintln!("CHAIN NOTE {tie}");
            }
            for fault in &faults {
                eprintln!("CHAIN FAULT {fault}");
            }
            checks.push(Check::at_most(
                "each part waits for the one before",
                faults.len() as f64,
                0.0,
                "faults",
            ));
        }
        checks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A machine saved just before the ball reaches the cloth goes on like the one that never stopped.
    #[test]
    fn a_saved_machine_goes_on_the_same() {
        let mut whole = Machine::new().unwrap();
        for _ in 0..222 {
            whole.step(1.0 / 60.0).unwrap();
        }
        let mut again = Machine::new().unwrap();
        again.restore(&whole.save().unwrap()).unwrap();
        for _ in 0..20 {
            whole.step(1.0 / 60.0).unwrap();
            again.step(1.0 / 60.0).unwrap();
        }
        assert!(whole.row1.bounced() && again.row1.bounced());
        assert_eq!(whole.events, again.events);
        assert_eq!(whole.save().unwrap(), again.save().unwrap());
    }
}
