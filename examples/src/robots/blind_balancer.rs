use super::estimator::{Estimator, Law, Readings, Trust};
use super::kit;
use super::wheeled_balancer::{
    BODY_HALF, DT, FALLEN, GRAVITY, LEVER, Linear, MU, Motion, PUSH_HEIGHT, PUSH_TIME, RADIUS,
    Robot, TORQUE, TRACK, draw_robot, place,
};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_sensors::{Mount, Noise, PhysicsFrame, Sensor, SensorId, SensorKind, SensorRig};

pub const SPEC: Spec = Spec {
    name: "blind_balancer",
    about: "The amber robot balances on noisy sensors alone; its teal twin is told its exact state.",
    look_for: "both robots catch the same shoves; the amber one knows its lean only from a noisy \
               gyro, an accelerometer and wheel encoders, and the coral curve shows where the \
               gyro alone would put it.",
    view: View::Orbit {
        start: camera([0.04, 0.31, 0.06], 2.3, 0.42, 0.17),
        rate: 0.014,
    },
    seconds: 14.5,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const TIMES: [f64; 4] = [0.5, 3.2, 5.9, 8.6];
const PUSHES: [f64; 4] = [0.35, -0.50, 0.65, -0.65];
/// Height of the motion sensor over the axle (m). A lean of one radian changes its forward
/// reading by 20 m/s^2 here and by 1 m/s^2 at 0.4 m, where the fall cancels gravity.
const MOUNT: f64 = 0.10;
/// White noise of the gyro (rad/s/sqrt(Hz)) and the accelerometer (m/s^2/sqrt(Hz)).
const GYRO_NOISE: f64 = 4.0e-4;
const ACCEL_NOISE: f64 = 4.0e-3;
/// Offsets the sensors start with, and the gyro's drift (rad/s/sqrt(s)).
const GYRO_OFFSET: f64 = 0.026;
const ACCEL_OFFSET: f64 = 0.15;
const GYRO_DRIFT: f64 = 1.0e-3;
/// Steps of one wheel encoder per turn.
const COUNTS: f64 = 1024.0;
const SEED: u64 = 7;
/// Leans the plot covers (deg).
const LEANS: (f64, f64) = (-30.0, 10.0);

/// Rig channels of the blind robot.
#[derive(Clone, Copy)]
struct Channels {
    gyro: SensorId,
    accel: SensorId,
    wheels: [SensorId; 2],
}

impl Channels {
    fn new(world: &RigidWorld, robot: &Robot, rig: &mut SensorRig) -> Result<Self> {
        let scene = &world.scene;
        let model = scene.model();
        let body = scene.body_index(robot.body).ok_or("missing body")?;
        let mount = Mount::at(body, Vec3::Y * (MOUNT - LEVER));
        let noise = |density: f64, offset: f64, walk: f64| Noise {
            density,
            bias: vec![offset],
            bias_walk: walk,
            ..Noise::default()
        };
        let gyro = Sensor::from(SensorKind::Gyro(mount)).with_noise(noise(
            GYRO_NOISE,
            GYRO_OFFSET,
            GYRO_DRIFT,
        ));
        let accel = Sensor::from(SensorKind::Accelerometer(mount)).with_noise(noise(
            ACCEL_NOISE,
            ACCEL_OFFSET,
            0.0,
        ));
        let mut wheels = [SensorId(0); 2];
        let gyro = rig.add(model, gyro)?;
        let accel = rig.add(model, accel)?;
        for (id, joint) in wheels.iter_mut().zip(robot.joints) {
            let joint = scene.joint_index(joint).ok_or("missing wheel joint")?;
            let encoder = Sensor::from(SensorKind::JointPos(joint)).with_noise(Noise {
                quantization: std::f64::consts::TAU / COUNTS,
                ..Noise::default()
            });
            *id = rig.add(model, encoder)?;
        }
        Ok(Self {
            gyro,
            accel,
            wheels,
        })
    }

    /// Delivered readings, turned to the robot's forward sense.
    fn read(&self, rig: &SensorRig) -> Readings {
        Readings {
            gyro: -rig.read(self.gyro)[2],
            accel: rig.read(self.accel)[0],
            wheels: self.wheels.map(|w| -rig.read(w)[0]),
        }
    }
}

fn law(model: &Linear) -> Law {
    let fall = model.travel * model.couple * GRAVITY / model.det;
    let roll = -model.couple * model.couple * GRAVITY / model.det;
    let drive = (model.lean / RADIUS + model.couple) / model.det;
    Law {
        lean: [fall, roll],
        torque: [-model.grip(), drive],
        wheel_radius: RADIUS,
        track: TRACK,
        mount: MOUNT,
    }
}

/// Error of one sample of each sensor. Both wheels turn alike and share their rounding error.
fn trust() -> Trust {
    Trust {
        gyro: GYRO_NOISE / DT.sqrt(),
        accel: ACCEL_NOISE / DT.sqrt(),
        wheel: std::f64::consts::TAU / COUNTS / 12.0_f64.sqrt(),
    }
}

/// The blind robot first, its informed twin second.
struct Blind {
    world: RigidWorld,
    robots: [Robot; 2],
    rig: SensorRig,
    channels: Channels,
    estimator: Estimator,
    gains: [f64; 4],
    limit: f64,
    time: f64,
    /// Lean from the running sum of the gyro readings.
    summed: f64,
    /// Sum and count of squared lean errors, their worst value and the summed expected variance.
    square: f64,
    count: f64,
    worst: f64,
    expected: f64,
    settled: f64,
    home: f64,
    log: Vec<(Readings, f64, f64)>,
    /// Time of every frame, and the true lean, the summed gyro and the estimate then (s, deg).
    history: Vec<(f64, [f64; 3])>,
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(Blind::new(SEED)?))
}

impl Blind {
    fn new(seed: u64) -> Result<Self> {
        let mut world = RigidWorld::new()?;
        world.solver.substeps = 4;
        rigid::ground(&mut world, MU)?;
        let mut robots = [place(&mut world, 0.36)?, place(&mut world, -0.36)?];
        for robot in &mut robots {
            for k in 0..2 {
                robot.slots[k] = kit::slot(&world, robot.joints[k])?;
            }
        }
        let mut rig = SensorRig::new(world.scene.model(), seed)?;
        let channels = Channels::new(&world, &robots[0], &mut rig)?;
        let model = Linear::new();
        Ok(Self {
            gains: model.gains(),
            limit: model.limit(),
            estimator: Estimator::new(law(&model), trust()),
            world,
            robots,
            rig,
            channels,
            time: 0.0,
            summed: 0.0,
            square: 0.0,
            count: 0.0,
            worst: 0.0,
            expected: 0.0,
            settled: 0.0,
            home: 0.0,
            log: Vec::new(),
            history: Vec::new(),
        })
    }

    /// Wheel torque and steering torque that bring the motion `m` back to the mark.
    fn balance(&self, m: Motion) -> (f64, f64) {
        let k = self.gains;
        let torque = -(k[0] * m.lean + k[1] * m.rate + k[2] * m.travel + k[3] * m.speed);
        let steer = (-3.0 * m.yaw - 0.4 * m.turn).clamp(-0.4, 0.4);
        (torque.clamp(-TORQUE, TORQUE), steer)
    }

    /// Motion of the blind robot as its estimator sees it.
    fn believed(&self) -> Motion {
        let e = &self.estimator;
        let (yaw, turn) = e.heading();
        Motion {
            lean: e.lean(),
            rate: e.rate(),
            travel: e.travel(),
            speed: e.speed(),
            yaw,
            turn,
        }
    }

    fn drive(&mut self, i: usize) -> Result<()> {
        let truth = self.robots[i].motion(&self.world)?;
        if self.robots[i].fallen.is_none() && truth.lean.abs() > FALLEN {
            self.robots[i].fallen = Some(self.time);
        }
        let m = if i == 0 { self.believed() } else { truth };
        let (mut torque, mut steer) = self.balance(m);
        if self.robots[i].fallen.is_some() {
            (torque, steer) = (0.0, 0.0);
        }
        self.robots[i].torque = torque;
        for (k, side) in [-1.0, 1.0].into_iter().enumerate() {
            let joint = self.robots[i].joints[k];
            kit::effort(&mut self.world, joint, -0.5 * torque - side * steer)?;
        }
        Ok(())
    }

    /// One control period: read the sensors, estimate, balance, shove and step.
    fn advance(&mut self) -> Result<()> {
        let scene = &self.world.scene;
        self.rig
            .evaluate(PhysicsFrame::new(scene.model(), scene.state(), self.time))?;
        let seen = self.channels.read(&self.rig);
        self.estimator.read(seen, DT);
        self.summed += seen.gyro * DT;
        self.compare()?;
        for i in 0..2 {
            self.drive(i)?;
        }
        let torque = self.robots[0].torque;
        self.log.push((seen, torque, self.estimator.lean()));
        self.estimator.advance(torque, DT);
        let on = TIMES
            .iter()
            .position(|t| (*t..t + PUSH_TIME).contains(&(self.time + 1e-9)));
        if let Some(n) = on {
            let size = PUSHES[n] * self.limit * DT / PUSH_TIME;
            for robot in &self.robots {
                let pose = self.world.scene.body_pose(robot.body)?;
                let at = pose.transform_point(Vec3::Y * (PUSH_HEIGHT - LEVER));
                self.world
                    .apply_body_impulse_at_point(robot.body, Vec3::X * size, at)?;
            }
        }
        self.world.step(DT)?;
        self.time += DT;
        Ok(())
    }

    /// Score the estimate against the true lean.
    fn compare(&mut self) -> Result<()> {
        let truth = self.robots[0].motion(&self.world)?;
        let error = self.estimator.lean() - truth.lean;
        self.worst = self.worst.max(error.abs());
        self.square += error * error;
        self.expected += self.estimator.doubt().powi(2);
        self.count += 1.0;
        if self.time > SPEC.seconds - 1.0 {
            self.settled = self.settled.max(truth.lean.abs());
            self.home = self.home.max(truth.travel.abs());
        }
        Ok(())
    }

    fn rms(&self) -> f64 {
        (self.square / self.count).sqrt()
    }

    fn gyro_alone(&self) -> f64 {
        let truth = self.robots[0]
            .motion(&self.world)
            .map_or(f64::NAN, |m| m.lean);
        (self.summed - truth).abs()
    }

    /// The true lean of the blind robot, its own estimate, and the lean its gyro alone gives.
    fn plot(&self) -> Panel {
        let mut sheet = Sheet::default();
        let area = Area(72, 124, 814, 740);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: LEANS,
            x_ticks: &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            y_ticks: &[-30.0, -20.0, -10.0, 0.0, 10.0],
        };
        let map = sheet.axes(area, &axes);
        let curves = [
            ("true lean", 7.0, palette::AMBER),
            ("gyro alone", 3.0, palette::CORAL),
            ("own estimate", 2.0, palette::VIOLET),
        ];
        for (k, (name, width, colour)) in curves.into_iter().enumerate() {
            let points = self.history.iter().map(|(t, leans)| (*t, leans[k]));
            sheet.curve(area, &map, points, width, colour);
            let x = 72 + 290 * k;
            let sample = [(x as f64, 58.0), (x as f64 + 50.0, 58.0)];
            let tone = if k == 0 {
                tone::band(colour)
            } else {
                tone::readable(colour, tone::GROUND, tone::LINE)
            };
            sheet.line(Area(x, 40, 60, 36), sample[0], sample[1], width, tone);
            sheet.text(x + 64, 48, name, tone::INK);
        }
        sheet.text(72, 94, "lean, degrees", tone::INK);
        sheet.text(790, 900, "time, s", tone::INK);
        sheet.into_panel("How far the amber robot leans")
    }
}

impl Scene for Blind {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.advance()?;
        }
        let truth = self.robots[0].motion(&self.world)?.lean;
        let leans = [truth, self.summed, self.estimator.lean()].map(f64::to_degrees);
        self.history.push((self.time, leans));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let tints = [palette::AMBER, palette::TEAL];
        for (robot, tint) in self.robots.iter().zip(tints) {
            let line = Vec3::new(0.0, 0.0008, robot.lane);
            for k in -8..=8 {
                let long = if k % 4 == 0 { 0.030 } else { 0.014 };
                canvas.cuboid(
                    Transform::from_translation(line + Vec3::X * 0.1 * f64::from(k)),
                    Vec3::new(0.002, 0.0008, long),
                    palette::mix(tint, palette::GRAPHITE, 0.4),
                );
            }
            draw_robot(canvas, &self.world, robot, tint);
            let Ok(pose) = self.world.scene.body_pose(robot.body) else {
                continue;
            };
            let recent = TIMES
                .iter()
                .rposition(|t| (t - 0.02..t + 0.35).contains(&self.time));
            if let Some(n) = recent {
                let side = -PUSHES[n].signum() * (BODY_HALF.x + 0.015);
                let at = pose.transform_point(Vec3::new(side, PUSH_HEIGHT - LEVER, 0.0));
                let reach = Vec3::X * 0.45 * PUSHES[n];
                kit::arrow(canvas, at - reach, reach, 1.0, 0.010, palette::ROSE);
            }
        }
        let truth = self.robots[0]
            .motion(&self.world)
            .map_or(f64::NAN, |m| m.lean);
        canvas.text(format!(
            "amber  true lean {:6.2} deg   own estimate {:6.2} deg",
            truth.to_degrees(),
            self.estimator.lean().to_degrees()
        ));
        canvas.text(format!(
            "gyro alone is off by {:5.1} deg, its offset {:4.2} deg/s, found {:4.2}",
            self.gyro_alone().to_degrees(),
            self.rig.bias(self.channels.gyro)[2].abs().to_degrees(),
            self.estimator.gyro_offset().abs().to_degrees()
        ));
        let done = TIMES.iter().rposition(|t| self.time >= *t);
        let push = done.map_or(0.0, |n| 100.0 * PUSHES[n].abs());
        let state = |i: usize| match self.robots[i].fallen {
            Some(_) => "fallen",
            None => "balancing",
        };
        canvas.text(format!(
            "last shove {push:3.0} % of the most it can take   amber {}, teal {}",
            state(0),
            state(1)
        ));
        canvas.panel(self.plot());
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let standing = self.robots.iter().filter(|r| r.fallen.is_none()).count();
        let offset = -self.rig.bias(self.channels.gyro)[2];
        vec![
            Check::at_least("robots still standing", standing as f64, 2.0, ""),
            Check::at_most(
                "rms error of the lean estimate",
                self.rms().to_degrees(),
                0.3,
                "deg",
            ),
            Check::at_most(
                "rms lean error / the filter's own uncertainty",
                (self.square / self.expected).sqrt(),
                1.0,
                "",
            ),
            Check::at_most(
                "worst error of the lean estimate",
                self.worst.to_degrees(),
                1.5,
                "deg",
            ),
            Check::at_most(
                "gyro offset found against the true one",
                (self.estimator.gyro_offset() - offset).abs().to_degrees(),
                0.2,
                "deg/s",
            ),
            Check::at_least(
                "error of the summed gyro alone",
                self.gyro_alone().to_degrees(),
                15.0,
                "deg",
            ),
            Check::at_most(
                "true lean in the last second",
                self.settled.to_degrees(),
                1.0,
                "deg",
            ),
            Check::at_most("distance from the mark at the end", self.home, 0.05, "m"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(seed: u64, seconds: f64) -> Blind {
        let mut scene = Blind::new(seed).unwrap();
        while scene.time < seconds {
            scene.advance().unwrap();
        }
        scene
    }

    #[test]
    fn estimate_follows_from_the_readings_alone() {
        let scene = run(SEED, 1.5);
        let mut alone = Estimator::new(law(&Linear::new()), trust());
        for (seen, torque, lean) in &scene.log {
            alone.read(*seen, DT);
            assert_eq!(alone.lean(), *lean);
            alone.advance(*torque, DT);
        }
    }

    #[test]
    fn the_filter_expects_the_errors_the_sensors_have() {
        let mut scene = Blind::new(SEED).unwrap();
        let mut sums = [0.0; 3];
        let mut count = 0.0;
        while scene.time < 4.0 {
            let at = scene.channels;
            let gyro_offset = scene.rig.bias(at.gyro)[2];
            let accel_offset = scene.rig.bias(at.accel)[0];
            scene.advance().unwrap();
            let error = |id: SensorId, k: usize| scene.rig.read(id)[k] - scene.rig.truth(id)[k];
            let wheels = 0.5 * (error(at.wheels[0], 0) + error(at.wheels[1], 0));
            let errors = [
                error(at.gyro, 2) - gyro_offset,
                error(at.accel, 0) - accel_offset,
                wheels,
            ];
            sums = std::array::from_fn(|k| sums[k] + errors[k] * errors[k]);
            count += 1.0;
        }
        let expected = trust();
        let expected = [expected.gyro, expected.accel, expected.wheel];
        for (sum, expected) in sums.into_iter().zip(expected) {
            let ratio = f64::sqrt(sum / count) / expected;
            assert!((0.8..1.2).contains(&ratio), "{ratio}");
        }
    }

    #[test]
    fn other_sensor_noise_gives_another_estimate() {
        let (a, b) = (run(SEED, 0.3), run(SEED + 1, 0.3));
        assert_ne!(a.estimator.lean(), b.estimator.lean());
        assert_eq!(a.log.len(), b.log.len());
    }
}
