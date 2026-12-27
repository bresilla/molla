mod crane;
mod estimator;
mod pilot;

use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crane::{Build, Crane};
use estimator::{LONGEST, Reading, SHORTEST};
use molla_sensors::{
    Mount, Noise, PhysicsFrame, Sensor, SensorId, SensorKind, SensorRig, SensorRng, Timing,
};
use pilot::{Pilot, TRAVEL_FROM, WAY};

pub const SPEC: Spec = Spec {
    name: "crane_sway",
    about: "Two cranes carry the same bag through the same wind. The front one feels the swing with a motion sensor on its hook and stops it.",
    look_for: "after a short test push both bags swing; from that swing the crane with the teal bag works out its rope length and the wind, so its bag stands still over the target while the coral one keeps swinging.",
    view: View::Fixed(camera([4.4, 4.3, 0.0], 25.0, 0.36, 0.24)),
    seconds: 34.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 1200.0;
/// Physics steps between two sensor readings.
const HOLD: usize = 6;
/// White noise of the gyro (rad/s/sqrt(Hz)) and the accelerometer (m/s^2/sqrt(Hz)).
const GYRO_NOISE: f64 = 4.0e-4;
const ACCEL_NOISE: f64 = 4.0e-3;
/// Constant errors of the sensor.
const GYRO_OFFSET: f64 = 0.01;
const ACCEL_OFFSET: f64 = 0.02;
/// Rope lengths, pivot to the middle of the bag, that a seed can give (m).
const ROPES: [f64; 2] = [5.0, 9.0];
/// Mean wind speeds that a seed can give (m/s), its turn off the rail (rad) and its gusts.
const WINDS: [f64; 2] = [8.0, 10.0];
const WIND_TURN: f64 = 0.05;
const GUST: f64 = 0.05;
const GUST_TIME: f64 = 1.5;
const SEED: u64 = 11;
/// Limits: rope length error, distance from the target and swing to either side over the last
/// seconds, and how much farther the plain crane's bag swings.
const LENGTH_ERROR: f64 = 0.03;
const OFF_TARGET: f64 = 0.10;
const SWING: f64 = 0.05;
const BETTER: f64 = 4.0;
const LAST: f64 = 5.0;
/// Time the first estimate of the wind push takes before it is shown (s).
const SETTLING: f64 = 0.3;
const REACH: [f64; 2] = [-1.9, 11.0];
const COLOURS: [Color32; 2] = [palette::CORAL, palette::TEAL];

/// What a run starts from.
#[derive(Clone, Copy)]
struct Setup {
    seed: u64,
    length: f64,
    wind: f64,
    /// Rope let out during the travel (m), while the beam rises by as much.
    slack: f64,
}

impl Setup {
    fn new(seed: u64) -> Self {
        let mut rng = SensorRng::stream(seed, 1);
        let mut pick = |[a, b]: [f64; 2]| a + (b - a) * rng.uniform();
        Self {
            seed,
            length: pick(ROPES),
            wind: pick(WINDS),
            slack: 0.0,
        }
    }

    /// Rope let out by `time` and its speed.
    fn slack(&self, time: f64) -> [f64; 2] {
        let s = ((time - TRAVEL_FROM - 1.0) / 4.0).clamp(0.0, 1.0);
        [
            self.slack * s * s * (3.0 - 2.0 * s),
            self.slack * 1.5 * s * (1.0 - s),
        ]
    }
}

/// Wind speed that wanders around its mean.
struct Gusts {
    rng: SensorRng,
    raw: f64,
    smooth: f64,
}

impl Gusts {
    fn next(&mut self, h: f64) -> f64 {
        let kick = (2.0 * h / GUST_TIME).sqrt() * self.rng.normal();
        self.raw += kick - self.raw * h / GUST_TIME;
        self.smooth += (self.raw - self.smooth) * h / (0.3 * GUST_TIME);
        1.0 + GUST * self.smooth
    }
}

/// One video frame of the run.
struct Moment {
    time: f64,
    /// Bag place along the rail and across it, from the target (m).
    bags: [[f64; 2]; 2],
    push: f64,
    /// Wind push the crane works out, once the bag hangs free.
    believed: Option<f64>,
}

/// The plain crane first, the one with the sensor second.
struct Yard {
    setup: Setup,
    world: RigidWorld,
    cranes: [Crane; 2],
    rig: SensorRig,
    sensors: [SensorId; 2],
    pilot: Pilot,
    gusts: Gusts,
    time: f64,
    steps: usize,
    drives: [f64; 2],
    gap: f64,
    lag: f64,
    history: Vec<Moment>,
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(Yard::new(Setup::new(SEED))?))
}

impl Yard {
    fn new(setup: Setup) -> Result<Self> {
        let mut world = RigidWorld::new()?;
        world.solver.substeps = 1;
        rigid::ground(&mut world, 0.6)?;
        let mut rng = SensorRng::stream(setup.seed, 2);
        let mut crane = |z: f64| {
            let mut near = |size: f64| size * (2.0 * rng.uniform() - 1.0);
            let build = Build {
                z,
                length: setup.length,
                offset: [near(0.05), near(0.03)],
                shape: Vec3::new(1.0 + near(0.03), 1.0 + near(0.03), 1.0 + near(0.03)),
                winch: setup.slack != 0.0,
            };
            Crane::new(&mut world, build)
        };
        let cranes = [crane(-2.6)?, crane(2.6)?];
        let model = world.scene.model();
        let mut rig = SensorRig::new(model, setup.seed)?;
        let (body, at) = cranes[1].sensor_mount(&world)?;
        let mount = Mount::at(body, at);
        let noise = |density: f64, offset: f64| Noise {
            density,
            bias: vec![offset],
            ..Noise::default()
        };
        let mut add = |kind: SensorKind, noise: Noise| {
            let timing = Timing::every(DT * HOLD as f64);
            rig.add(
                model,
                Sensor::from(kind).with_noise(noise).with_timing(timing),
            )
        };
        let sensors = [
            add(SensorKind::Gyro(mount), noise(GYRO_NOISE, GYRO_OFFSET))?,
            add(
                SensorKind::Accelerometer(mount),
                noise(ACCEL_NOISE, ACCEL_OFFSET),
            )?,
        ];
        Ok(Self {
            setup,
            world,
            cranes,
            rig,
            sensors,
            pilot: Pilot::new(),
            gusts: Gusts {
                rng: SensorRng::stream(setup.seed, 3),
                raw: 0.0,
                smooth: 0.0,
            },
            time: 0.0,
            steps: 0,
            drives: [0.0; 2],
            gap: 0.0,
            lag: 0.0,
            history: Vec::new(),
        })
    }

    fn advance(&mut self) -> Result<()> {
        let scene = &self.world.scene;
        self.rig
            .evaluate(PhysicsFrame::new(scene.model(), scene.state(), self.time))?;
        if self.steps.is_multiple_of(HOLD) {
            let seen = Reading {
                gyro: self.rig.read(self.sensors[0])[2],
                accel: self.rig.read(self.sensors[1])[0],
            };
            let (at, speed) = (self.cranes[1].at, self.cranes[1].speed);
            let h = DT * HOLD as f64;
            self.drives[1] = self.pilot.order(seen, self.time, at, speed, h);
        }
        self.drives[0] = pilot::plain(self.time);
        let speed = self.setup.wind * self.gusts.next(DT);
        let wind = Quat::from_rotation_y(WIND_TURN) * Vec3::X * speed;
        self.world.devices.aero.set_wind(wind)?;
        self.time += DT;
        self.steps += 1;
        let slack = self.setup.slack(self.time);
        let [height, speed] = pilot::lift(self.time);
        let lift = [height + slack[0], speed + slack[1]];
        for (crane, drive) in self.cranes.iter_mut().zip(self.drives) {
            crane.command(&mut self.world, drive, DT, lift, slack)?;
        }
        self.world.step(DT)?;
        for crane in &self.cranes {
            self.lag = self.lag.max(crane.lag(&self.world));
        }
        Ok(())
    }

    fn frame(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.advance()?;
        }
        for crane in &self.cranes {
            self.gap = self.gap.max(crane.gap(&self.world)?);
        }
        self.history.push(Moment {
            time: self.time,
            bags: std::array::from_fn(|i| {
                let at = self.cranes[i].bag_pose(&self.world).position;
                [at.x - WAY, at.z - self.cranes[i].build.z]
            }),
            push: self.cranes[1].push(&self.world),
            believed: (self.time > pilot::HANGING + SETTLING)
                .then(|| self.pilot.estimator.best().push()),
        });
        Ok(())
    }

    /// Error of the rope length the crane steers by, over the rope length at this moment.
    fn length_error(&self) -> f64 {
        let truth = self.setup.length + self.setup.slack(self.time)[0];
        (self.pilot.estimator.length() / truth - 1.0).abs()
    }

    /// Largest distance from the target and swing to either side of bag `i` at the end.
    fn ending(&self, i: usize) -> (f64, f64) {
        let last = || self.history.iter().filter(|m| m.time > SPEC.seconds - LAST);
        let far = last()
            .map(|m| m.bags[i][0].hypot(m.bags[i][1]))
            .fold(0.0, f64::max);
        let most = last().map(|m| m.bags[i][0]).fold(f64::MIN, f64::max);
        let least = last().map(|m| m.bags[i][0]).fold(f64::MAX, f64::min);
        (far, 0.5 * (most - least))
    }

    fn sheet(&self) -> Panel {
        let mut sheet = Sheet::default().with_letters(22.0);
        sheet.text(62, 12, pilot::phase(self.time), palette::VIOLET);

        // Belief over the rope length
        let area = Area(62, 86, 836, 220);
        let axes = Axes {
            x: (SHORTEST, LONGEST),
            y: (0.0, 1.08),
            x_ticks: &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            y_ticks: &[],
        };
        let map = sheet.axes(area, &axes);
        let truth = self.setup.length;
        let line = [(truth, 0.0), (truth, 1.08)];
        sheet.curve(area, &map, line, 6.0, palette::AMBER);
        let belief = self.pilot.estimator.belief();
        sheet.curve(area, &map, belief, 3.0, palette::TEAL);
        sheet.text(
            62,
            50,
            "how well each rope length (m) fits the sensor",
            tone::INK,
        );
        let side = if truth > 7.0 { 82 } else { 560 };
        sheet.text(side, 100, "pale line: true length", palette::AMBER);

        // Bags along the rail
        let ticks = [0.0, 10.0, 20.0, 30.0];
        let area = Area(62, 392, 836, 280);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (-9.0, 2.0),
            x_ticks: &ticks,
            y_ticks: &[-8.0, -6.0, -4.0, -2.0, 0.0, 2.0],
        };
        let map = sheet.axes(area, &axes);
        for (i, colour) in COLOURS.into_iter().enumerate() {
            let points = self.history.iter().map(|m| (m.time, m.bags[i][0]));
            sheet.curve(area, &map, points, 3.0, colour);
        }
        sheet.text(62, 356, "bag past the target (m) over time (s)", tone::INK);
        sheet.text(82, 408, "without control", COLOURS[0]);
        sheet.text(82, 436, "with control", COLOURS[1]);

        // Wind push
        let area = Area(62, 758, 836, 150);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 0.9),
            x_ticks: &ticks,
            y_ticks: &[0.0, 0.4, 0.8],
        };
        let map = sheet.axes(area, &axes);
        let points = self.history.iter().map(|m| (m.time, m.push));
        sheet.curve(area, &map, points, 6.0, palette::AMBER);
        let points = self
            .history
            .iter()
            .filter_map(|m| Some((m.time, m.believed?)));
        sheet.curve(area, &map, points, 2.5, palette::TEAL);
        sheet.text(
            62,
            722,
            "wind push (N per kg): pale true, dark worked out",
            tone::INK,
        );
        sheet.into_panel("what the hook sensor tells")
    }
}

/// A target ring with a cross on the floor.
fn draw_target(canvas: &mut Canvas, at: Vec3) {
    for (radius, top, colour) in [
        (0.75, 0.006, palette::LIME),
        (0.55, 0.009, palette::IVORY),
        (0.2, 0.012, palette::LIME),
    ] {
        canvas.cylinder(at, at + Vec3::Y * top, radius, colour);
    }
    for half in [Vec3::new(0.95, 0.006, 0.03), Vec3::new(0.03, 0.006, 0.95)] {
        canvas.cuboid(
            Transform::from_translation(at + Vec3::Y * 0.008),
            half,
            palette::GRAPHITE,
        );
    }
}

impl Scene for Yard {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.frame(dt)
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        for (crane, colour) in self.cranes.iter().zip(COLOURS) {
            draw_target(canvas, Vec3::new(WAY, 0.0, crane.build.z));
            crane.draw(&self.world, canvas, REACH, colour);
        }
        let known = self.time > pilot::PUSH_FROM;
        let length = known.then(|| self.pilot.estimator.length());
        canvas.text(pilot::phase(self.time));
        canvas.text(format!(
            "rope length   worked out {} m   true {:5.2} m",
            reading(length, 5, 2),
            self.setup.length
        ));
        let off = |i: usize| {
            let last = self.history.last().map(|m| m.bags[i][0].abs());
            reading(last, 5, 2)
        };
        canvas.text(format!(
            "to the target   without control {} m   with {} m",
            off(0),
            off(1)
        ));
        canvas.panel_with(|| self.sheet());
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let ((far, swing), (_, plain)) = (self.ending(1), self.ending(0));
        vec![
            Check::at_most(
                "error of the rope length worked out",
                100.0 * self.length_error(),
                100.0 * LENGTH_ERROR,
                "%",
            ),
            Check::at_most(
                "controlled bag from the target, last 5 s",
                100.0 * far,
                100.0 * OFF_TARGET,
                "cm",
            ),
            Check::at_most(
                "controlled bag swing to either side, last 5 s",
                100.0 * swing,
                100.0 * SWING,
                "cm",
            ),
            Check::at_least(
                "swing without control over swing with it",
                plain / swing,
                BETTER,
                "",
            ),
            Check::at_most("rope joint separation", 1e3 * self.gap, 1.0, "mm"),
            Check::at_most("trolley off its orders", 1e3 * self.lag, 5.0, "mm"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(setup: Setup) -> Yard {
        let mut yard = Yard::new(setup).unwrap();
        while yard.time < SPEC.seconds - 1e-6 {
            yard.frame(1.0 / 30.0).unwrap();
        }
        let checks = yard.checks();
        let values: Vec<_> = checks.iter().map(|c| format!("{:.2}", c.value)).collect();
        println!(
            "seed {} rope {:.2} m wind {:.1} m/s: {}",
            setup.seed,
            setup.length,
            setup.wind,
            values.join(" ")
        );
        yard
    }

    #[test]
    fn other_ropes_winds_and_noise_meet_the_same_limits() {
        for (seed, length) in [(1, ROPES[0]), (2, 6.4), (3, ROPES[1])] {
            let yard = run(Setup {
                length,
                ..Setup::new(seed)
            });
            for check in yard.checks() {
                assert!(check.pass(), "seed {seed}: {}", check.name);
            }
        }
    }

    #[test]
    fn a_rope_that_changes_after_the_measurement_breaks_the_limits() {
        let setup = Setup {
            length: 6.0,
            slack: 3.0,
            ..Setup::new(5)
        };
        let yard = run(setup);
        let lowest = rigid::clearance(&yard.world).unwrap();
        assert!(lowest > 1.0, "the bag hangs free: {lowest}");
        assert!(yard.length_error() > LENGTH_ERROR);
        let (far, swing) = yard.ending(1);
        assert!(far > OFF_TARGET || swing > SWING, "{far} {swing}");
        let same = run(Setup {
            slack: 1e-9,
            ..setup
        });
        assert!(same.checks().iter().all(Check::pass));
    }
}
