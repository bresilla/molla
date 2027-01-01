//! Two hundred humanoids learn to walk over stepped hills (`humanoid_hills`).
//!
//! One network drives all robots. It was trained with proximal policy optimisation in this
//! program, on the processor, and is shown at three points of the same training run. Each
//! robot lives in a world of its own on the shared terrain, so robots do not touch each other.
//! The reward asks for a rhythm of steps, and the robot knows where in the rhythm it is; how it
//! moves its joints is learned. It also measures the height of the ground around it.
//!
//! `molla-examples run humanoid_hills train FOLDER [MILLIONS] [ROBOTS] [SEED]` repeats the
//! training. It goes on from the state in FOLDER when there is one. With HUMANOID_POLICIES set
//! to a folder, the scene shows the three policies in it named `STAGE-STEPS.bin`, in order.

pub mod body;
pub mod crowd;
pub mod net;
pub mod policy;
pub mod shape;
pub mod task;
pub mod train;
pub mod walker;
pub mod world;

use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::render::draw;
use crowd::{Crowd, ROBOTS};
use policy::Policy;
use shape::{Figure, Ground};

const SEED: u64 = 1;

const ABOUT: &str = "One network drives 200 humanoids over hills with steps up to 18 cm high. They do not collide with each other.";

const SPEC: Spec = Spec {
    name: "humanoid_hills",
    about: ABOUT,
    look_for: "with the untrained network every robot falls at once; part way about half of them fall within 15 s and some turn away from steps; at the end they climb the hills. The camera follows a few over the top of one. The robots do not touch each other.",
    view: View::Fixed(WIDE),
    seconds: 25.0,
    limits: Limits {
        budget: 2400.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

pub const APP: crate::catalog::App = crate::catalog::App {
    name: "humanoid_hills",
    about: ABOUT,
    main,
    scene: Some(&SPEC),
    verify: None,
    record: None,
};

const WIDE: draw::Camera = camera([0.0, 0.0, 0.0], 34.0, 0.45, 0.42);

fn main(args: Vec<String>) -> Result<()> {
    let number =
        |k: usize, usual: f64| -> Result<f64> { Ok(args.get(k).map_or(Ok(usual), |a| a.parse())?) };
    match (args.get(1).map(String::as_str), args.get(2)) {
        (Some("train"), Some(folder)) => Ok(train::run(&train::Course {
            folder: folder.into(),
            millions: number(3, 100.0)?,
            robots: number(4, 2048.0)? as usize,
            seed: number(5, 1.0)? as u64,
            save: 10,
            keep: 50,
        })?),
        _ => Err("usage: molla-examples run humanoid_hills train FOLDER [MILLIONS] [ROBOTS] [SEED]\n       molla-examples record humanoid_hills --video PATH".into()),
    }
}

/// Policies on show: networks of one training run, and the decisions of all robots before each.
const TRAINED: [(&[u8], u64); 3] = [
    (include_bytes!("../../../data/humanoid/start.bin"), 0),
    (
        include_bytes!("../../../data/humanoid/middle.bin"),
        12_288_000,
    ),
    (include_bytes!("../../../data/humanoid/end.bin"), 46_694_400),
];
/// End of each stage (s).
const ENDS: [f64; 3] = [5.0, 10.0, 24.9];
/// Tests of the networks saved in training, with 200 robots for 15 s on this terrain and two
/// others. Per line: decisions practised in millions, the share of robots in per cent that fell,
/// and the height climbed up to the first fall in per cent of that on the way told for all 15 s.
const COURSE: &str = include_str!("../../../data/humanoid/course.txt");

struct Stage {
    policy: Policy,
    steps: u64,
}

fn stages() -> Result<Vec<Stage>> {
    let Some(folder) = std::env::var_os("HUMANOID_POLICIES") else {
        let read = |&(bytes, steps): &(&[u8], u64)| {
            Ok(Stage {
                policy: Policy::unpack(bytes)?,
                steps,
            })
        };
        return TRAINED.iter().map(read).collect();
    };
    let mut files: Vec<_> = std::fs::read_dir(folder)?
        .map(|entry| Ok(entry?.path()))
        .collect::<std::io::Result<_>>()?;
    files.retain(|f| f.extension().is_some_and(|e| e == "bin"));
    files.sort();
    if files.len() != ENDS.len() {
        return Err("HUMANOID_POLICIES needs three files".into());
    }
    let read = |path: &std::path::PathBuf| {
        let name = path.file_stem().and_then(|n| n.to_str()).unwrap_or("");
        Ok(Stage {
            policy: Policy::unpack(&std::fs::read(path)?)?,
            steps: name.rsplit('-').next().unwrap_or("").parse()?,
        })
    };
    files.iter().map(read).collect()
}

/// Results of the tests: millions of decisions, per cent of robots that fell, and per cent of the
/// height on the way told that they climbed.
type Point = [f64; 3];

fn course(text: &str) -> Result<Vec<Point>> {
    let point = |line: &str| {
        let numbers: Vec<f64> = line
            .split_whitespace()
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()?;
        Ok(Point::try_from(numbers).map_err(|_| "three numbers per line")?)
    };
    text.lines().map(point).collect()
}

fn training() -> Result<Vec<Point>> {
    match std::env::var_os("HUMANOID_POLICIES") {
        Some(folder) => course(&std::fs::read_to_string(
            std::path::Path::new(&folder).join("course.txt"),
        )?),
        None => course(COURSE),
    }
}

/// What one stage came to.
#[derive(Clone, Copy, Debug)]
struct Score {
    never_fell: f64,
    climbed: f64,
    gained: f64,
}

struct Hills {
    crowd: Crowd,
    ground: Ground,
    figure: Figure,
    stages: Vec<Stage>,
    course: Vec<Point>,
    stage: usize,
    scores: Vec<Score>,
    decisions: usize,
    /// Mean speed of all robots along the way asked, smoothed over half a second (m/s).
    speed: f64,
    strain: f64,
    sunk: f64,
    stray: f64,
    effort: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(hills()?))
}

fn hills() -> Result<Hills> {
    let crowd = Crowd::new(SEED, 1)?;
    Ok(Hills {
        ground: Ground::new(&crowd.country),
        crowd,
        figure: Figure::new(),
        stages: stages()?,
        course: training()?,
        stage: 0,
        scores: Vec::new(),
        decisions: 0,
        speed: 0.0,
        strain: 0.0,
        sunk: 0.0,
        stray: 0.0,
        effort: 0.0,
    })
}

/// Camera at a moment of the film: time (s), target, yaw, pitch and distance.
type Key = (f64, [f64; 3], f64, f64, f64);
const PATH: [Key; 8] = [
    (0.0, [0.0, 0.0, 0.0], -1.35, 0.50, 40.0),
    (5.0, [1.0, 0.0, 3.0], -1.50, 0.42, 28.0),
    (9.0, [2.5, 0.0, 5.0], -1.70, 0.38, 20.0),
    (12.5, [4.0, 0.5, 7.6], -1.85, 0.30, 11.0),
    (16.0, [4.2, 0.8, 8.6], -1.85, 0.29, 10.5),
    (19.5, [4.6, 1.1, 10.2], -1.88, 0.30, 11.0),
    (23.0, [0.0, 0.0, 0.0], -2.20, 0.48, 43.0),
    (25.0, [0.0, 0.0, 0.0], -2.25, 0.48, 44.0),
];

/// Smooth course through the camera keys.
fn camera_at(time: f64) -> draw::Camera {
    let n = PATH.len();
    let value = |k: usize| {
        let (_, t, yaw, pitch, distance) = PATH[k];
        [t[0], t[1], t[2], yaw, pitch, distance.ln()]
    };
    let slope = |k: usize| -> [f64; 6] {
        if k == 0 || k == n - 1 {
            return [0.0; 6];
        }
        let (a, b) = (value(k - 1), value(k + 1));
        std::array::from_fn(|i| (b[i] - a[i]) / (PATH[k + 1].0 - PATH[k - 1].0))
    };
    let k = (1..n - 1).take_while(|&k| PATH[k].0 <= time).count();
    let span = PATH[k + 1].0 - PATH[k].0;
    let u = ((time - PATH[k].0) / span).clamp(0.0, 1.0);
    let (a, b, da, db) = (value(k), value(k + 1), slope(k), slope(k + 1));
    let v: [f64; 6] = std::array::from_fn(|i| {
        let s = u * u * (3.0 - 2.0 * u);
        let (p, q) = (u * (1.0 - u) * (1.0 - u), u * u * (u - 1.0));
        a[i] + s * (b[i] - a[i]) + span * (p * da[i] + q * db[i])
    });
    camera([v[0], v[1], v[2]], v[5].exp(), v[3], v[4])
}

impl Hills {
    fn time(&self) -> f64 {
        self.decisions as f64 / task::RATE as f64
    }

    /// Tests of the networks up to the one at work.
    fn sheet(&self) -> Panel {
        let (width, height) = (536, 900);
        let mut sheet = Sheet::new(width, height).with_letters(24.0);
        let whole = Area(0, 0, width, height);
        let far = 5.0 * (self.course.last().map_or(1.0, |p| p[0]) / 5.0).ceil();
        let ticks: Vec<f64> = (0..=9).map(|k| 10.0 * f64::from(k)).collect();
        let axes = Axes {
            x: (-1.0, far + 1.0),
            y: (0.0, 104.0),
            x_ticks: &ticks[..ticks.partition_point(|t| *t <= far)],
            y_ticks: &[0.0, 50.0, 100.0],
        };
        let now = self.stages[self.stage].steps as f64 * 1e-6;
        let done = self.course.partition_point(|p| p[0] <= now + 0.03);
        for (k, top, bright) in [(1, 56, palette::CORAL), (2, 452, palette::TEAL)] {
            let area = Area(66, top, 440, 254);
            let map = sheet.axes(area, &axes);
            for (points, thick, size, colour) in [
                (&self.course[..], 1.5, 7.0, tone::FRAME),
                (&self.course[..done], 4.0, 11.0, bright),
            ] {
                sheet.curve(
                    area,
                    &map,
                    points.iter().map(|p| (p[0], p[k])),
                    thick,
                    colour,
                );
                for p in points {
                    let at = map(p[0], p[k]);
                    sheet.line(whole, at, at, size, colour);
                }
            }
            if let Some(p) = self.course[..done].last() {
                let at = map(p[0], p[k]);
                sheet.line(whole, at, at, 22.0, bright);
            }
        }
        for (x, y, text) in [
            (16, 16, "robots that fall in 15 s (%)"),
            (16, 380, "height climbed, of the way"),
            (16, 410, "they were told (%)"),
            (130, 746, "million decisions"),
            (16, 818, "a fall: body, arm or thigh touches"),
            (16, 850, "the ground, or it leans over 60°"),
        ] {
            sheet.text(x, y, text, tone::INK);
        }
        sheet.into_panel("the same test for every network")
    }

    /// Close the account of a stage.
    fn score(&mut self) {
        let n = ROBOTS as f64;
        let members = &self.crowd.members;
        self.scores.push(Score {
            never_fell: 100.0 * self.crowd.never_fell() as f64 / n,
            climbed: self.crowd.climbed() as f64 / n,
            gained: members.iter().map(|m| m.gained).sum::<f64>() / n,
        });
        for m in members {
            self.strain = self.strain.max(m.strain);
            self.sunk = self.sunk.max(m.sunk);
            self.stray += m.stray;
            self.effort += m.effort;
        }
    }
}

impl Scene for Hills {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt * task::RATE as f64).round().max(1.0) as usize {
            if self.stage < ENDS.len() - 1 && self.time() >= ENDS[self.stage] - 1e-9 {
                self.stage += 1;
                self.crowd.begin()?;
                self.speed = 0.0;
            }
            self.crowd.step(&self.stages[self.stage].policy)?;
            self.decisions += 1;
            self.speed += (self.crowd.speed() - self.speed) / (0.5 * task::RATE as f64);
            if self.scores.len() == self.stage && self.time() >= ENDS[self.stage] - 1e-9 {
                self.score();
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.relief = true;
        canvas.tile = Some(tile::ROBOT);
        canvas.camera = Some(camera_at(self.time()));
        canvas.ground(|canvas| self.ground.draw(canvas));
        for (k, m) in self.crowd.members.iter().enumerate() {
            let color = [palette::CORAL, palette::TEAL, palette::AMBER][k % 3];
            self.figure.draw(canvas, &m.pupil.walker, color);
        }
        canvas.side = Some(0.3);
        canvas.panel(self.sheet());
        let steps = self.stages[self.stage].steps as f64 * 1e-6;
        canvas.text(format!("practised: {steps:3.0} million decisions"));
        canvas.text(format!(
            "on their feet:   {:3} of {ROBOTS}",
            self.crowd.standing()
        ));
        let (speed, asked) = (self.speed, self.crowd.asked());
        canvas.text(format!(
            "mean speed:      {speed:.1} of {asked:.1} m/s asked"
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.crowd.members.iter().all(|m| m.pupil.walker.finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let country = &self.crowd.country;
        let steps = country.level.iter().map(|l| l.abs()).max().unwrap_or(0);
        let mut out = vec![
            Check::at_least("hills and pits", country.hills.len() as f64, 60.0, ""),
            Check::at_most(
                "most steps from the ground to a top",
                f64::from(steps),
                15.0,
                "",
            ),
            Check::at_least("stages scored", self.scores.len() as f64, 3.0, ""),
            Check::at_most("scores of these stages", self.scores.len() as f64, 3.0, ""),
            Check::at_most(
                "largest motor torque over its limit",
                self.strain,
                1.0 + 1e-9,
                "",
            ),
            Check::at_most("deepest sole in the ground", 1000.0 * self.sunk, 15.0, "mm"),
            Check::within(
                "energy from nowhere, of the motors' work",
                100.0 * self.stray / self.effort.max(1.0),
                0.5,
                "%",
            ),
        ];
        if let [start, middle, end] = self.scores[..] {
            out.extend([
                Check::at_most(
                    "middle: robots that never fell",
                    middle.never_fell,
                    end.never_fell,
                    "%",
                ),
                Check::at_most("start: robots that never fell", start.never_fell, 5.0, "%"),
                Check::at_least("end: robots that never fell", end.never_fell, 95.0, "%"),
                Check::at_least("end: steps climbed by each", end.climbed, 5.0, ""),
                Check::at_least("end: height climbed by each", end.gained, 0.5, "m"),
                Check::at_least(
                    "end over middle: steps climbed by each",
                    end.climbed - middle.climbed,
                    1.0,
                    "",
                ),
                Check::at_least(
                    "end over start: steps climbed by each",
                    end.climbed - start.climbed,
                    5.0,
                    "",
                ),
            ]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_stage_is_scored_once() {
        let mut film = hills().unwrap();
        for (k, end) in ENDS.into_iter().enumerate() {
            film.decisions = (end * task::RATE as f64).round() as usize - 1;
            film.step(5.0 * task::PERIOD).unwrap();
            assert_eq!(film.scores.len(), k + 1);
        }
        assert!(
            film.checks()
                .iter()
                .any(|c| c.name.starts_with("end over start"))
        );
    }

    #[test]
    fn the_camera_passes_its_keys_without_jumps() {
        for key in PATH {
            let c = camera_at(key.0);
            assert!((c.yaw - key.2).abs() < 1e-9 && (c.distance - key.4).abs() < 1e-9);
        }
        let mut before = camera_at(0.0);
        for k in 1..=(60.0 * SPEC.seconds) as i32 {
            let c = camera_at(f64::from(k) / 60.0);
            assert!((c.distance / before.distance - 1.0).abs() < 0.02);
            assert!(c.target.distance(before.target) < 0.1);
            before = c;
        }
    }
}
