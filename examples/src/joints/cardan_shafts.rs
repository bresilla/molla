use super::gears::{band, drive, ease, effort, spokes};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

pub const SPEC: Spec = Spec {
    name: "cardan_shafts",
    about: "Two shafts with two joints each, same motor, same load. On the coral one a fork is turned by 90 degrees.",
    look_for: "the implements swing round and bend both joints of each shaft; with the forks of the middle shaft in line the output turns evenly, with one of them turned it speeds up and slows down twice a turn and tugs at the motor. At 540 rpm it shakes the motor on its rubber mounts, last seen ten times slower.",
    view: View::Fixed(camera([0.17, 0.4, 0.12], 4.0, 0.0, 0.92)),
    seconds: 36.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Height of the shafts and distance of each joint from the hitch pin between them (m).
const HEIGHT: f64 = 0.6;
const REACH: f64 = 0.4;
/// Lengths of the driving and the driven shaft (m).
const ENDS: [f64; 2] = [0.42, 0.42];
/// Slow and full speed of the motor (rad/s) and its gain (N m s/rad).
const SPEEDS: [f64; 2] = [TAU, 9.0 * TAU];
const GAIN: f64 = 5000.0;
/// Torque of the brake on the driven shaft (N m).
const LOAD: f64 = 60.0;
/// Inertia of the driven shaft with its disc and of a half of the middle shaft about their axis,
/// and of a cross about its two pins and their normal (kg m^2).
const DISC: f64 = 0.02;
const HALF: f64 = 1.2e-3;
const CROSS: Vec3 = Vec3::new(1.9e-4, 1.9e-4, 3.2e-4);
/// Inertia of the motor's housing about the shaft (kg m^2), and stiffness (N m/rad) and damping
/// (N m s/rad) of the rubber mounts that keep it from turning.
const HOUSING: f64 = 0.45;
const MOUNTS: [f64; 2] = [2560.0, 5.4];
/// Largest angle of each joint (rad), and the times in which the implement turns (s).
const BEND: f64 = 35.0 * PI / 180.0;
const TURN: [f64; 2] = [4.0, 14.0];
/// Time in which the motor goes to full speed (s).
const FASTER: [f64; 2] = [23.0, 27.0];
/// Time from which the curves show only the highest and lowest values (s).
const BLOCK: f64 = 24.4;
/// Stretches measured with bent shafts, both of whole turns (s).
const BENT: [[f64; 2]; 2] = [[15.0, 23.0], [27.5, 29.5]];
/// Time in which the film goes into slow motion (s), and how much slower it then is.
const SLOWER: [f64; 2] = [29.5, 29.6];
const SLOW: f64 = 10.0;
/// Longest world step and length of a video frame (s).
const STEP: f64 = 1.0 / 960.0;
const FRAME: f64 = 1.0 / 30.0;
/// Time that the curves show in slow motion (s).
const SHOWN: f64 = 0.25;
const PLACES: [f64; 2] = [-0.72, 0.62];
const COLOURS: [Color32; 2] = [palette::TEAL, palette::CORAL];

/// Angle of the pin that a joint bent by `bend` drives, for its driving pin `angle` from the axis
/// of the bend; both count from pins at right angles.
fn driven(angle: f64, bend: f64) -> f64 {
    let (sin, cos) = angle.sin_cos();
    let turns = ((angle + FRAC_PI_2) / PI).floor();
    (bend.cos() * sin / cos).atan() + PI * turns
}

/// Speed over the drive's of a shaft behind one joint: `cos b / (1 - sin^2 b cos^2 a)` with
/// `a` the angle of the driving pin from the plane of the bend.
fn ratio(angle: f64, bend: f64) -> f64 {
    bend.cos() / (1.0 - (bend.sin() * angle.sin()).powi(2))
}

/// Angle and speed ratio behind both joints, with the second fork of the middle shaft turned by
/// `phase` against the first.
fn behind(angle: f64, bend: f64, phase: f64) -> [f64; 2] {
    let middle = driven(angle, bend);
    let second = middle + FRAC_PI_2 + phase;
    [
        driven(second, bend),
        ratio(angle, bend) * ratio(second, bend),
    ]
}

/// Steepest change of the ratio behind both joints over the angle of the drive (1/rad).
fn steepest(bend: f64, phase: f64) -> f64 {
    let one = |a: f64| ratio(a, bend);
    let both = |a: f64| behind(a, bend, phase)[1];
    let h = 1.0e-4;
    (0..720)
        .map(|i| PI * f64::from(i) / 720.0)
        .map(|a| {
            let slope = |f: &dyn Fn(f64) -> f64| ((f(a + h) - f(a - h)) / (2.0 * h)).abs();
            slope(&one).max(slope(&both))
        })
        .fold(0.0, f64::max)
}

/// Inertia of all turning parts about the motor's shaft with the pin at `angle` (kg m^2).
fn felt(angle: f64, phase: f64) -> f64 {
    let h = 1.0e-4;
    let last = behind(angle, BEND, phase)[1];
    let shafts = 2.0 * HALF * (1.0 + ratio(angle, BEND).powi(2)) + DISC * last * last;
    let [before, after] = [-h, h].map(|h| frames(angle + h, phase));
    let crosses = before.into_iter().zip(after).map(|(before, after)| {
        let turn = (after * before.transpose() - before * after.transpose()) * (0.25 / h);
        let rate = Vec3::new(turn.y_axis.z, turn.z_axis.x, turn.x_axis.y);
        let own = (after + before).transpose() * rate * 0.5;
        (own * own).dot(CROSS)
    });
    shafts + crosses.sum::<f64>()
}

/// Axes of the two crosses: the pin that drives each, the pin it drives and their normal.
fn frames(angle: f64, phase: f64) -> [Mat3; 2] {
    let pin = |bends: f64, angle: f64| {
        let side = Vec3::new((bends * BEND).cos(), 0.0, (bends * BEND).sin());
        Vec3::Y * angle.cos() + side * angle.sin()
    };
    let middle = driven(angle, BEND) + FRAC_PI_2;
    let last = driven(middle + phase, BEND) + FRAC_PI_2;
    [
        [pin(0.0, angle), pin(1.0, middle)],
        [pin(1.0, middle + phase), pin(2.0, last)],
    ]
    .map(|[a, b]| Mat3::from_cols(a, b, a.cross(b)))
}

/// Torque of the motor for the load and for speeding up the parts (N m).
fn torque(angle: f64, speed: f64, phase: f64) -> f64 {
    let h = 1.0e-3;
    let gain = (felt(angle + h, phase) - felt(angle - h, phase)) / (2.0 * h);
    behind(angle, BEND, phase)[1] * LOAD + 0.5 * speed * speed * gain
}

/// Angles of the motor at which its formulas are summed over a turn.
const COUNT: usize = 720;

fn turn(i: usize) -> f64 {
    TAU * i as f64 / COUNT as f64
}

fn mean(f: impl Fn(f64) -> f64) -> f64 {
    (0..COUNT).map(|i| f(turn(i))).sum::<f64>() / COUNT as f64
}

/// Swing of the motor's housing, a spring and damper under the swinging torque of the motor, as
/// waves per turn with their cosine and sine parts (rad).
fn waves(speed: f64, phase: f64) -> Vec<[f64; 3]> {
    let inertia = HOUSING + mean(|a| felt(a, phase));
    (1..=8)
        .map(|n| {
            let n = 2.0 * f64::from(n);
            let part = |wave: fn(f64) -> f64| 2.0 * mean(|a| torque(a, speed, phase) * wave(n * a));
            let rate = n * speed;
            let (stiff, loss) = (MOUNTS[0] - inertia * rate * rate, MOUNTS[1] * rate);
            let (cos, sin) = (part(f64::cos), part(f64::sin));
            let size = stiff * stiff + loss * loss;
            [
                n,
                (stiff * cos - loss * sin) / size,
                (stiff * sin + loss * cos) / size,
            ]
        })
        .collect()
}

/// Turn of the motor's housing from its lowest to its highest angle at the full speed (rad).
fn shake(phase: f64) -> f64 {
    let waves = waves(SPEEDS[1], phase);
    let [low, high] = (0..COUNT)
        .map(|i| {
            let sum = waves
                .iter()
                .map(|[n, cos, sin]| cos * (n * turn(i)).cos() + sin * (n * turn(i)).sin());
            sum.sum::<f64>()
        })
        .fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], x| {
            [low.min(x), high.max(x)]
        });
    high - low
}

/// Speed the motor holds at `time` (rad/s).
fn motor_speed(time: f64) -> f64 {
    SPEEDS[0] * ease(time, [0.0, 1.5]) + (SPEEDS[1] - SPEEDS[0]) * ease(time, FASTER)
}

/// Largest and mean values over a stretch of time.
#[derive(Clone, Copy, Default)]
struct Seen {
    /// Largest departures: speed over the drive's from the formula, and drive torque (N m).
    speed: f64,
    torque: f64,
    /// Lowest and highest speed over the drive's.
    range: Option<[f64; 2]>,
    /// Work of the motor on its shaft and work taken by the brake (J).
    work: [f64; 2],
    /// Impulse of the motor on its shaft (N m s) and its time (s).
    push: [f64; 2],
    /// Lowest and highest angle of the motor's housing (rad).
    roll: Option<[f64; 2]>,
}

struct Line {
    place: Vec3,
    phase: f64,
    housing: BodyHandle,
    mounts: JointHandle,
    motor: JointHandle,
    swing: JointHandle,
    brake: JointHandle,
    closure: JointHandle,
    arm: BodyHandle,
    /// Driving shaft, first cross, both halves of the middle shaft, second cross, driven shaft.
    /// The X axis of a shaft is the pin of its fork, Z points away from the motor.
    parts: [BodyHandle; 6],
    /// At slow and at full speed.
    seen: [Seen; 2],
    /// Largest departure of the driven pin from its angle (rad) and largest gap at the closed
    /// joint (m).
    off: f64,
    gap: f64,
    start: f64,
    put: f64,
    lost: f64,
    /// Lowest and highest of the output speed (% of the motor's), the drive torque (N m) and the
    /// angle of the housing (deg) in every video frame, with its first moment (s).
    trace: Vec<(f64, [[f64; 2]; 3])>,
    /// Time, output speed and drive torque of every world step at the full speed.
    fine: Vec<[f64; 3]>,
}

struct CardanShafts {
    world: RigidWorld,
    lines: Vec<Line>,
    time: f64,
}

const AHEAD: Vec3 = Vec3::NEG_Z;

/// Orientation with Z ahead and X along `pin`.
fn facing(pin: Vec3) -> Quat {
    Quat::from_mat3(&Mat3::from_cols(pin, AHEAD.cross(pin), AHEAD))
}

/// Angle of each joint at `time` (rad).
fn bend(time: f64) -> f64 {
    BEND * ease(time, TURN)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let hinge = JointType::Revolute;
    let mut lines = Vec::new();
    for (x, phase) in PLACES.into_iter().zip([0.0, FRAC_PI_2]) {
        let place = Vec3::new(x, HEIGHT, 0.0);
        let [first, second] = [-1.0, 1.0].map(|s| place + AHEAD * (s * REACH));
        // Pins: driving fork, first and second fork of the middle shaft, driven fork.
        let turned = |pin: Vec3, angle: f64| Quat::from_axis_angle(AHEAD, angle) * pin;
        let a = Vec3::Y;
        let b = turned(a, FRAC_PI_2);
        let c = turned(b, phase);
        let d = turned(c, FRAC_PI_2);
        let mut part = |at: Vec3, pin: Vec3, mass: f64, inertia: Vec3| {
            let pose = Transform::new(at, facing(pin));
            rigid::body(&mut world, pose, mass, inertia)
        };
        let rod = |mass: f64, length: f64| {
            let across = mass * length * length / 12.0;
            Vec3::new(across, across, HALF * mass / 2.0)
        };
        let parts = [
            part(first - AHEAD * 0.2, a, 4.0, rod(4.0, 0.4))?,
            part(first, a, 0.3, CROSS)?,
            part(first + AHEAD * 0.2, b, 2.0, rod(2.0, 0.4))?,
            part(second - AHEAD * 0.2, c, 2.0, rod(2.0, 0.4))?,
            part(second, c, 0.3, CROSS)?,
            part(second + AHEAD * 0.3, d, 4.0, Vec3::new(0.03, 0.03, DISC))?,
        ];
        let arm = part(second, Vec3::X, 25.0, Vec3::new(2.0, 2.0, 1.0))?;
        let middle = first - AHEAD * (ENDS[0] + 0.12);
        let housing = part(middle, Vec3::X, 40.0, Vec3::splat(HOUSING))?;
        let mut join = |parent: Option<BodyHandle>, child, kind, at, axis| {
            rigid::joint(&mut world, parent, child, kind, at, axis)
        };
        let mounts = join(None, housing, hinge, first, AHEAD)?;
        let motor = join(Some(housing), parts[0], hinge, first, AHEAD)?;
        join(Some(parts[0]), parts[1], hinge, first, a)?;
        join(Some(parts[1]), parts[2], hinge, first, b)?;
        join(Some(parts[2]), parts[3], JointType::Prismatic, place, AHEAD)?;
        join(Some(parts[3]), parts[4], hinge, second, c)?;
        let swing = join(None, arm, hinge, place, Vec3::NEG_Y)?;
        let brake = join(Some(arm), parts[5], hinge, second, AHEAD)?;
        let last = rigid::joint_desc(&world, Some(parts[4]), parts[5], hinge, second, d)?;
        let closure = world.scene.insert_rigid_loop_joint(last)?;
        lines.push(Line {
            place,
            phase,
            housing,
            mounts,
            motor,
            swing,
            brake,
            closure,
            arm,
            parts,
            seen: [Seen::default(); 2],
            off: 0.0,
            gap: 0.0,
            start: 0.0,
            put: 0.0,
            lost: 0.0,
            trace: Vec::new(),
            fine: Vec::new(),
        });
    }
    for line in &mut lines {
        line.start = line.energy(&world)?;
    }
    Ok(Box::new(CardanShafts {
        world,
        lines,
        time: 0.0,
    }))
}

/// Angles and speeds of a shaft at one moment.
#[derive(Clone, Copy)]
struct State {
    /// Angle of the driving and of the driven pin from the axis of the bend (rad).
    angle: [f64; 2],
    bend: f64,
    /// Angle of the motor's housing (rad).
    roll: f64,
    /// Speeds of the motor's shaft, of the driven one in its bearing, of the implement and of the
    /// housing (rad/s).
    speed: [f64; 4],
}

impl Line {
    fn energy(&self, world: &RigidWorld) -> Result<f64> {
        let mut bodies = self.parts.to_vec();
        bodies.extend([self.arm, self.housing]);
        rigid::energy(world, &bodies)
    }

    fn state(&self, world: &RigidWorld) -> Result<State> {
        let turned = |body: BodyHandle| -> Result<(f64, Vec3)> {
            let rotation = world.scene.body_pose(body)?.rotation;
            let (pin, ahead) = (rotation * Vec3::X, rotation * Vec3::Z);
            Ok((pin.dot(ahead.cross(Vec3::Y)).atan2(pin.y), ahead))
        };
        let spin =
            |body: BodyHandle| -> Result<Vec3> { Ok(world.scene.body_velocity(body)?.angular) };
        let (first, ahead) = turned(self.parts[0])?;
        let (last, away) = turned(self.parts[5])?;
        let arm = spin(self.arm)?;
        let side = world.scene.body_pose(self.housing)?.rotation * Vec3::X;
        Ok(State {
            angle: [first, last],
            bend: 0.5 * ahead.angle_between(away),
            roll: side.dot(AHEAD.cross(Vec3::X)).atan2(side.x),
            speed: [
                spin(self.parts[0])?.dot(ahead),
                (spin(self.parts[5])? - arm).dot(away),
                -arm.y,
                spin(self.housing)?.dot(AHEAD),
            ],
        })
    }
}

impl Line {
    /// Lowest and highest values of the trace over the last `span` seconds.
    fn recent(&self, span: f64) -> [[f64; 2]; 3] {
        let end = self.trace.last().map_or(0.0, |(time, _)| *time);
        let kept = self
            .trace
            .iter()
            .rev()
            .take_while(|(time, _)| *time > end - span);
        let all = kept
            .map(|(_, frame)| *frame)
            .reduce(|a, b| std::array::from_fn(|i| [a[i][0].min(b[i][0]), a[i][1].max(b[i][1])]));
        all.unwrap_or([[100.0; 2], [0.0; 2], [0.0; 2]])
    }
}

/// Smallest turn from `b` to `a` between pins, which look the same after half a turn (rad).
fn apart(a: f64, b: f64) -> f64 {
    let turn = a - b;
    turn - PI * (turn / PI).round()
}

impl Scene for CardanShafts {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / STEP - 1e-6).ceil().max(1.0);
        let h = dt / steps;
        for _ in 0..steps as usize {
            let time = self.time + h;
            for line in &self.lines {
                let world = &mut self.world;
                let speed = motor_speed(time);
                drive(world, line.motor, speed, [GAIN, f64::INFINITY])?;
                let load = LOAD * ease(time, [0.5, 2.0]);
                let brake = JointMotor {
                    mode: JointTargetMode::Effort,
                    target_position: -load,
                    ..Default::default()
                };
                world
                    .scene
                    .set_joint_motor(line.brake, JointAxis::AngX, brake)?;
                let mounts = JointMotor {
                    mode: JointTargetMode::Position,
                    stiffness: MOUNTS[0],
                    damping: MOUNTS[1],
                    ..Default::default()
                };
                world
                    .scene
                    .set_joint_motor(line.mounts, JointAxis::AngX, mounts)?;
                let turn = JointMotor {
                    mode: JointTargetMode::Position,
                    target_position: 2.0 * bend(time),
                    target_velocity: 2.0 * (bend(time) - bend(time - h)) / h,
                    stiffness: 2.0e5,
                    damping: 5.0e3,
                    ..Default::default()
                };
                world
                    .scene
                    .set_joint_motor(line.swing, JointAxis::AngX, turn)?;
            }
            let before = self
                .lines
                .iter()
                .map(|l| l.state(&self.world))
                .collect::<Result<Vec<_>>>()?;
            self.world.step(h)?;
            self.time = time;
            for (line, before) in self.lines.iter_mut().zip(before) {
                let after = line.state(&self.world)?;
                let mean = |i: usize| 0.5 * (before.speed[i] + after.speed[i]);
                let motor = effort(&self.world, line.motor)?;
                let brake = effort(&self.world, line.brake)?;
                let swing = effort(&self.world, line.swing)?;
                let mounts = effort(&self.world, line.mounts)?;
                line.put += (motor * (mean(0) - mean(3)) + swing * mean(2)) * h;
                line.lost -= mounts * mean(3) * h;
                line.lost -= brake * mean(1) * h;
                let [angle, wanted] = behind(after.angle[0], after.bend, line.phase);
                // The driven fork's pin stands a quarter turn on from the pin it is driven by.
                line.off = line.off.max(apart(after.angle[1], angle + FRAC_PI_2).abs());
                let (a, b) = rigid::joint_anchors(&self.world, line.closure)?;
                line.gap = line.gap.max((a - b).length());
                let turning = after.speed[1] / after.speed[0];
                let share = if after.speed[0] > 1.0 {
                    100.0 * turning
                } else {
                    100.0
                };
                if line
                    .trace
                    .last()
                    .is_none_or(|(from, _)| time > from + FRAME)
                {
                    let empty = [f64::INFINITY, f64::NEG_INFINITY];
                    line.trace.push((time, [empty; 3]));
                }
                if let Some((_, frame)) = line.trace.last_mut() {
                    let values = [share, motor, after.roll.to_degrees()];
                    for ([low, high], value) in frame.iter_mut().zip(values) {
                        *low = low.min(value);
                        *high = high.max(value);
                    }
                }
                if time > SLOWER[0] - SHOWN {
                    line.fine.push([time, share, motor]);
                }
                for (seen, [from, to]) in line.seen.iter_mut().zip(BENT) {
                    if !(from..to).contains(&time) {
                        continue;
                    }
                    seen.speed = seen.speed.max((turning - wanted).abs());
                    let [low, high] = seen.range.unwrap_or([turning; 2]);
                    seen.range = Some([low.min(turning), high.max(turning)]);
                    let angle = before.angle[0] + 0.5 * h * mean(0);
                    let gain = (after.speed[0] - before.speed[0]) / h;
                    let asked = torque(angle, mean(0), line.phase) + gain * felt(angle, line.phase);
                    seen.torque = seen.torque.max((motor - asked).abs());
                    seen.work[0] += motor * mean(0) * h;
                    seen.push[0] += motor * h;
                    seen.push[1] += h;
                    seen.work[1] -= brake * mean(1) * h;
                    let [low, high] = seen.roll.unwrap_or([after.roll; 2]);
                    seen.roll = Some([low.min(after.roll), high.max(after.roll)]);
                }
            }
        }
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        SLOW.powf(ease(self.time, SLOWER))
    }

    fn moments(&self) -> usize {
        // Fast shafts turn by about a tenth of a radian between two moments.
        let turn = motor_speed(self.time) * FRAME / self.slowdown();
        if turn > 0.4 {
            (10.0 * turn).ceil() as usize
        } else {
            1
        }
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (line, color) in self.lines.iter().zip(COLOURS) {
            self.draw_line(canvas, line, color);
        }
        let motor = motor_speed(self.time) * 60.0 / TAU;
        let bent = self.lines[0].state(&self.world).map_or(0.0, |s| s.bend);
        let slow = self.slowdown();
        let pace = if slow < 1.05 {
            "real speed".into()
        } else {
            format!("{slow:.0} times slower")
        };
        canvas.text(format!(
            "motor {motor:3.0} rpm, joints bent {:2.0} deg, {pace:<15}",
            bent.to_degrees()
        ));
        for (line, name) in self.lines.iter().zip(["forks in line", "fork turned  "]) {
            let [share, _, roll] = line.recent(TAU / motor_speed(self.time).max(TAU));
            canvas.text(format!(
                "{name} output {:3.0} to {:3.0} %, motor shakes {:3.1} deg",
                share[0],
                share[1],
                roll[1] - roll[0]
            ));
        }
        canvas.panel(self.plots());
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
        let mut checks = Vec::new();
        for (line, name) in self.lines.iter().zip(["in line", "turned"]) {
            // The formulas are compared at the ends of the world steps.
            let steps = SPEEDS.map(|speed| speed * STEP);
            let slack = steepest(BEND, line.phase) * steps[0];
            let [slow, fast] = &line.seen;
            let [low, high] = slow.range.unwrap_or([f64::NAN; 2]);
            let edges = [0, 1].map(|i| behind(FRAC_PI_2 * f64::from(i), BEND, line.phase)[1]);
            let [least, most] = [edges[0].min(edges[1]), edges[0].max(edges[1])];
            checks.push(Check::at_most(
                format!("{name}: driven pin off its angle, all the time"),
                line.off.to_degrees(),
                steps[0].to_degrees(),
                "deg",
            ));
            checks.push(Check::at_most(
                format!("{name}: output speed off the formula"),
                100.0 * slow.speed,
                100.0 * slack,
                "% of drive",
            ));
            for (end, seen, wanted) in [("slowest", low, least), ("fastest", high, most)] {
                checks.push(Check::within(
                    format!("{name}: {end} output off {wanted:.3} of the drive"),
                    100.0 * (seen - wanted),
                    100.0 * slack,
                    "% of drive",
                ));
            }
            for (i, seen) in [slow, fast].into_iter().enumerate() {
                let rpm = SPEEDS[i] * 60.0 / TAU;
                let slack = torque_slack(steps[i], SPEEDS[i], line.phase);
                checks.push(Check::at_most(
                    format!("{name}, {rpm:.0} rpm: drive torque off the formula"),
                    seen.torque,
                    slack,
                    "N m",
                ));
                let wanted = mean_torque(SPEEDS[i], line.phase);
                checks.push(Check::within(
                    format!(
                        "{name}, {rpm:.0} rpm: mean torque over whole turns off {wanted:.2} N m"
                    ),
                    seen.push[0] / seen.push[1] - wanted,
                    mean_slack(SPEEDS[i], BENT[i][1] - BENT[i][0], line.phase),
                    "N m",
                ));
                checks.push(Check::within(
                    format!("{name}, {rpm:.0} rpm: work of the motor off work of the load"),
                    100.0 * (seen.work[0] / seen.work[1] - 1.0),
                    1.0,
                    "%",
                ));
            }
            let [low, high] = fast.roll.unwrap_or([f64::NAN; 2]);
            let wanted = shake(line.phase);
            checks.push(Check::within(
                format!("{name}: motor shakes, off {:.2} deg", wanted.to_degrees()),
                (high - low - wanted).to_degrees(),
                0.1 * wanted.to_degrees(),
                "deg",
            ));
            let stored = line.energy(&self.world).unwrap_or(f64::NAN) - line.start;
            checks.push(Check::within(
                format!("{name}: work in {:.0} J off load and gain", line.put),
                100.0 * (line.put - line.lost - stored) / line.put,
                1.0,
                "%",
            ));
            checks.push(Check::at_most(
                format!("{name}: gap at the closed joint"),
                1e3 * line.gap,
                0.1,
                "mm",
            ));
        }
        checks
    }
}

/// Largest change of the drive torque within one world step (N m).
fn torque_slack(step: f64, speed: f64, phase: f64) -> f64 {
    let turn = |i: i32| PI * f64::from(i) / 720.0;
    (0..720)
        .map(|i| torque(turn(i) + step, speed, phase) - torque(turn(i), speed, phase))
        .fold(0.0, |most: f64, change| most.max(change.abs()))
}

/// Mean torque of the motor over whole turns (N m): the load, the power that the mounts of the
/// shaking housing take, and the longer time that the motor spends where its torque slows it.
fn mean_torque(speed: f64, phase: f64) -> f64 {
    let waves = waves(speed, phase);
    let rates = waves
        .iter()
        .map(|[n, cos, sin]| (n * speed).powi(2) * (cos * cos + sin * sin));
    let shaken = 0.5 * MOUNTS[1] * rates.sum::<f64>();
    let swung = mean(|a| (torque(a, speed, phase) - LOAD).powi(2));
    LOAD + (shaken + swung / GAIN) / speed
}

/// Departure from the mean torque over `time` (N m): a step more or less at the ends, the part of
/// a turn that the motor stays behind under the load, and rounding.
fn mean_slack(speed: f64, time: f64, phase: f64) -> f64 {
    let swing = (0..COUNT)
        .map(|i| (torque(turn(i), speed, phase) - LOAD).abs())
        .fold(0.0, f64::max);
    swing * (STEP / time + LOAD / (GAIN * speed)) + 1e-5 * LOAD
}

/// Sizes of a fork: half the gap between its cheeks and distance from the pin to its foot (m).
const FORK: [f64; 2] = [0.062, 0.1];

impl CardanShafts {
    fn pose(&self, body: BodyHandle) -> Transform {
        self.world
            .scene
            .body_pose(body)
            .unwrap_or(Transform::IDENTITY)
    }

    fn draw_line(&self, canvas: &mut Canvas, line: &Line, color: Color32) {
        let [drive, first, front, back, second, driven] = line.parts.map(|p| self.pose(p));
        let place = line.place;
        let ground = |at: Vec3| at.with_y(0.0);
        // Motor on its post.
        let start = place - AHEAD * (REACH + ENDS[0]);
        let motor = start - AHEAD * 0.12;
        let housing = self.pose(line.housing);
        canvas.cuboid(housing, Vec3::new(0.13, 0.12, 0.12), palette::GRAPHITE);
        for side in [-1.0, 1.0] {
            // Feet of the housing over their rubber mounts, on a stand.
            let foot = Transform::from_translation(Vec3::new(side * 0.16, -0.1, 0.0));
            canvas.cuboid(
                housing.compose(&foot),
                Vec3::new(0.05, 0.014, 0.1),
                palette::GRAPHITE,
            );
            let mount = motor + Vec3::X * (side * 0.17);
            let top = HEIGHT - 0.12;
            canvas.cylinder(
                mount.with_y(top - 0.05),
                mount.with_y(top),
                0.032,
                palette::ROSE,
            );
        }
        let half = 0.5 * (HEIGHT - 0.17);
        canvas.cuboid(
            Transform::from_translation(motor.with_y(half)),
            Vec3::new(0.22, half, 0.11),
            palette::STEEL,
        );
        // The implement: a beam from its pin under the middle shaft to the bearing of the disc.
        let arm = self.pose(line.arm);
        let out = driven.rotation * Vec3::Z;
        let bearing = arm.position + out * 0.27;
        let low = |at: Vec3| at.with_y(0.12);
        canvas.cylinder(ground(place), place.with_y(0.2), 0.04, palette::GRAPHITE);
        canvas.cylinder(low(place), low(bearing), 0.03, palette::STEEL);
        canvas.cylinder(ground(bearing), bearing, 0.035, palette::STEEL);
        canvas.cylinder(
            bearing - out * 0.035,
            bearing + out * 0.035,
            0.06,
            palette::STEEL,
        );
        // Driving shaft, telescoping middle shaft and driven shaft, each with a white stripe.
        let shaft = |canvas: &mut Canvas, at: Transform, [from, to]: [f64; 2], radius, color| {
            let along = at.rotation * Vec3::Z;
            let [a, b] = [from, to].map(|z| at.position + along * z);
            canvas.cylinder(a, b, radius, color);
            let side = at.rotation * Vec3::X * radius;
            let inset = along * 0.01;
            canvas.cylinder(a + side + inset, b + side - inset, 0.007, palette::IVORY);
        };
        let [gap, foot] = FORK;
        shaft(canvas, drive, [0.2 - ENDS[0], 0.2 - foot], 0.025, color);
        shaft(canvas, front, [foot - 0.2, 0.17], 0.034, color);
        shaft(canvas, back, [-0.17, 0.2 - foot], 0.024, palette::STEEL);
        shaft(canvas, driven, [foot - 0.3, ENDS[1] - 0.3], 0.025, color);
        let forks = [
            (drive, 0.2, -1.0),
            (front, -0.2, 1.0),
            (back, 0.2, -1.0),
            (driven, -0.3, 1.0),
        ];
        for (i, (body, pin, side)) in forks.into_iter().enumerate() {
            // The turned fork is the one at the far end of the middle shaft.
            let color = if i == 2 { palette::VIOLET } else { color };
            let mut block = |at: Vec3, half: Vec3| {
                canvas.cuboid(body.compose(&Transform::from_translation(at)), half, color);
            };
            for x in [-gap, gap] {
                let at = Vec3::new(x, 0.0, pin + side * 0.5 * (foot - 0.02));
                block(at, Vec3::new(0.011, 0.026, 0.5 * (foot + 0.02)));
            }
            let at = Vec3::new(0.0, 0.0, pin + side * foot);
            block(at, Vec3::new(gap + 0.011, 0.026, 0.012));
        }
        for cross in [first, second] {
            for pin in [Vec3::X, Vec3::Y] {
                let half = cross.rotation * pin * (gap + 0.018);
                canvas.cylinder(
                    cross.position - half,
                    cross.position + half,
                    0.013,
                    palette::AMBER,
                );
            }
            canvas.ball(cross.position, 0.024, palette::AMBER);
        }
        // Disc on the driven shaft, open so that its turning shows.
        let wheel = driven.compose(&Transform::from_translation(Vec3::Z * (ENDS[1] - 0.3)));
        band(canvas, wheel, [0.15, 0.18], [0.0, 0.02], color);
        spokes(
            canvas,
            wheel,
            4,
            [0.0, 0.155],
            [0.0, 0.016, 0.012],
            [palette::IVORY, palette::AMBER],
        );
    }

    /// Output speed and drive torque over time, or over the last moments in slow motion.
    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        let close = self.time > SLOWER[1];
        let speed = (
            Area(70, 60, 820, 370),
            (50.0, 160.0),
            "output speed, % of the motor's",
        );
        let push = (Area(70, 510, 820, 280), (-20.0, 180.0), "motor torque, N m");
        let marks: [&[f64]; 2] = [
            &[60.0, 80.0, 100.0, 120.0, 140.0],
            &[0.0, 50.0, 100.0, 150.0],
        ];
        let (x, x_ticks): (_, &[f64]) = if close {
            ((-SHOWN, 0.0), &[-0.25, -0.2, -0.15, -0.1, -0.05, 0.0])
        } else {
            ((0.0, 30.0), &[0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
        };
        for (k, (area, y, title)) in [speed, push].into_iter().enumerate() {
            let axes = Axes {
                x,
                y,
                x_ticks,
                y_ticks: marks[k],
            };
            let map = sheet.axes(area, &axes);
            for (line, color) in self.lines.iter().zip(COLOURS).rev() {
                if close {
                    let points = line.fine.iter().map(|at| (at[0] - self.time, at[1 + k]));
                    let points = points.filter(|at| at.0 >= -SHOWN);
                    sheet.curve(area, &map, points, 4.0, color);
                } else {
                    draw_history(&mut sheet, area, &map, &line.trace, k, color);
                }
            }
            sheet.text(area.0, area.1 - 30, title, tone::INK);
        }
        let unit = if close {
            "seconds before now"
        } else {
            "time, s"
        };
        sheet.text(if close { 640 } else { 810 }, 812, unit, tone::INK);
        sheet.text(530, 30, "forks in line", COLOURS[0]);
        sheet.text(730, 30, "fork turned", COLOURS[1]);
        let notes = [
            "violet: the fork that is turned by 90 degrees on the coral shaft",
            "yellow crosses: the pins of the joints, nothing else turns the output",
            "pink: rubber mounts of the motor",
        ];
        for (i, note) in notes.into_iter().enumerate() {
            sheet.text(70, 850 + 32 * i, note, tone::INK);
        }
        sheet.into_panel("Speed and torque")
    }
}

/// Value `k` of a trace: the curve while the shafts turn slowly, then the band between the
/// highest and lowest value of about a turn.
fn draw_history(
    sheet: &mut Sheet,
    area: Area,
    map: &impl Fn(f64, f64) -> (f64, f64),
    trace: &[(f64, [[f64; 2]; 3])],
    k: usize,
    color: Color32,
) {
    let split = trace.partition_point(|(time, _)| *time < BLOCK);
    let (slow, fast) = trace.split_at(split);
    let points = slow
        .iter()
        .flat_map(|(time, frame)| frame[k].map(|y| (*time, y)));
    sheet.curve(area, map, points, 4.0, color);
    let band: Vec<(f64, [f64; 2])> = fast
        .windows(4)
        .map(|near| {
            let low = near
                .iter()
                .map(|at| at.1[k][0])
                .fold(f64::INFINITY, f64::min);
            let high = near.iter().map(|at| at.1[k][1]).fold(0.0, f64::max);
            (near[0].0, [low, high])
        })
        .collect();
    let pale = palette::mix(color, tone::GROUND, 0.7);
    for pair in band.windows(2) {
        let (left, top) = map(pair[0].0, pair[0].1[1]);
        let (right, bottom) = map(pair[1].0, pair[0].1[0]);
        let wide = (right.ceil() - left.floor()).max(1.0) as usize;
        let high = (bottom - top).max(1.0) as usize;
        sheet.fill(Area(left as usize, top as usize, wide, high), pale);
    }
    for end in [0, 1] {
        let edge = band.iter().map(|(time, ends)| (*time, ends[end]));
        sheet.curve(area, map, edge, 4.0, color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Angle of the driven pin from pins kept at right angles by the cross.
    fn crossed(angle: f64, bend: f64) -> f64 {
        let pin = Vec3::new(angle.sin(), angle.cos(), 0.0);
        let away = Vec3::new(bend.sin(), 0.0, bend.cos());
        let other = away.cross(pin).normalize();
        let side = Vec3::Y.cross(away).normalize();
        let turned = other.dot(side).atan2(other.dot(Vec3::Y));
        apart(turned, FRAC_PI_2)
    }

    #[test]
    fn one_joint_turns_as_its_cross_does() {
        for i in 0..40 {
            let angle = 0.17 * f64::from(i);
            let off = apart(driven(angle, BEND), crossed(angle, BEND));
            assert!(off.abs() < 1e-9, "{angle} {off}");
        }
    }

    #[test]
    fn speed_ratio_is_the_slope_of_the_angle() {
        let h = 1e-5;
        for phase in [0.0, FRAC_PI_2] {
            for i in 0..40 {
                let angle = 0.17 * f64::from(i) + 0.01;
                let [ahead, back] = [h, -h].map(|h| behind(angle + h, BEND, phase)[0]);
                let slope = apart(ahead, back) / (2.0 * h);
                let ratio = behind(angle, BEND, phase)[1];
                assert!((slope - ratio).abs() < 1e-6, "{angle} {slope} {ratio}");
            }
        }
    }

    #[test]
    fn forks_in_line_cancel_and_a_turned_fork_squares() {
        for i in 0..40 {
            let angle = 0.17 * f64::from(i);
            assert!((behind(angle, BEND, 0.0)[1] - 1.0).abs() < 1e-12);
        }
        let square = BEND.cos().powi(2);
        let ends = [0.0, FRAC_PI_2].map(|a| behind(a, BEND, FRAC_PI_2)[1]);
        assert!((ends[0] - square).abs() < 1e-12, "{ends:?}");
        assert!((ends[1] - 1.0 / square).abs() < 1e-12, "{ends:?}");
    }

    #[test]
    fn crosses_have_square_axes_and_a_small_inertia() {
        for angle in [0.1, 0.9, 2.3] {
            for phase in [0.0, FRAC_PI_2] {
                for frame in frames(angle, phase) {
                    let off = frame.transpose() * frame - Mat3::IDENTITY;
                    assert!(off.to_cols_array().iter().all(|x| x.abs() < 1e-9));
                }
                let shafts = 2.0 * HALF * (1.0 + ratio(angle, BEND).powi(2))
                    + DISC * behind(angle, BEND, phase)[1].powi(2);
                let crosses = felt(angle, phase) - shafts;
                assert!(crosses > CROSS.z && crosses < 6.0 * CROSS.z, "{crosses}");
            }
        }
    }

    #[test]
    fn drive_torque_gives_back_what_speeding_up_takes() {
        for phase in [0.0, FRAC_PI_2] {
            let turns = 3600;
            let sum: f64 = (0..turns)
                .map(|i| torque(TAU * f64::from(i) / f64::from(turns), SPEEDS[1], phase))
                .sum();
            let mean = sum / f64::from(turns);
            assert!((mean / LOAD - 1.0).abs() < 1e-6, "{mean}");
        }
    }
}
