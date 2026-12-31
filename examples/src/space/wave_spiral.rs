use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_core::{BodyId, WorldId};
use molla_sim::{
    BodyParams, Contacts, Control, FixedTendon, GeneralActuator, GeneralActuatorBank, Model,
    ModelBuilder, State, Transmission,
};
use molla_solvers::{FeatherstoneSolver, Solver, apply_tendon_forces_cpu};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "wave_spiral",
    about: "800 weightless bars on a spiral, joined by twist springs. A motor turns only the first one.",
    look_for: "one push runs up the spiral as a wave; where the bars get twice as long it slows down and \
               a small part comes back; at the free end it turns round. Then the motor turns the \
               first bar to and fro, and the outgoing waves pass through the returning ones.",
    view: View::Orbit {
        start: camera([0.0, 4.7, 0.0], 22.0, 0.5, 0.33),
        rate: PI / 28.0,
    },
    seconds: 28.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const FRAME: f64 = 1.0 / 30.0;
const DT: f64 = 1.0 / 960.0;
/// Bars in all, and the first one of the long bars.
const BARS: usize = 800;
const LONG: usize = 500;
/// Way along the spiral from one bar to the next (m).
const PITCH: f64 = 0.13;
/// Start of the spiral: radius and height; what both gain in one turn (m).
const START: [f64; 2] = [2.9, 1.3];
const GAIN: [f64; 2] = [1.12, 2.1];
/// Side of the spiral on which it starts (rad).
const SIDE: f64 = 0.75;
/// Half length of a bar (m), the mass of its rod per metre and of the ball on each tip (kg).
const HALF: [f64; 2] = [0.5, 1.0];
const ROD: f64 = 0.05;
const TIP: f64 = 0.1;
const BALL: f64 = 0.06;
/// Bars that a long wave passes in a second where the bars are short.
const PACE: f64 = 160.0;
/// Servo of the first bar: stiffness (N m/rad) and damping (N m s/rad).
const SERVO: [f64; 2] = [4.0e4, 30.0];
/// The push: when it starts, how long it takes (s) and how far it turns the bar (rad).
const PUSH: [f64; 3] = [0.5, 0.6, 1.6];
/// The rhythm: when it starts (s), beats per second and how far it turns the bar (rad).
const RHYTHM: [f64; 3] = [10.0, 1.25, 1.7];
/// Bars at which the passing wave is timed, two among the short and two among the long ones.
const GATES: [usize; 4] = [80, 420, 560, 740];
/// Frames over which the speed of the wave is read, and the most bars it may pass in one.
const LOOKBACK: usize = 5;
const STRIDE: f64 = 9.0;
/// The bar whose twist the lower graph follows.
const WATCHED: usize = 250;

/// Colour of the motor and of the bar it turns.
const MOTOR: Color32 = palette::SKY;

/// Kind of bar `i`: 0 short, 1 long.
fn kind(i: usize) -> usize {
    usize::from(i >= LONG)
}

/// Inertia of a bar about the wire, and about its own length (kg m^2).
fn inertia(kind: usize) -> [f64; 2] {
    let half = HALF[kind];
    let balls = 2.0 * 0.4 * TIP * BALL * BALL;
    let rod = 2.0 * half * ROD * (2.0 * half).powi(2) / 12.0;
    [rod + 2.0 * TIP * half * half + balls, balls]
}

/// Stiffness of a twist spring between two bars (N m/rad).
fn stiffness() -> f64 {
    inertia(0)[0] * PACE * PACE
}

/// Bars that a long wave passes in a second: `sqrt(k / I)`.
fn pace(kind: usize) -> f64 {
    (stiffness() / inertia(kind)[0]).sqrt()
}

/// Share of the energy of a wave that comes back from the first long bar.
fn returned() -> f64 {
    let z = [0, 1].map(|k| (stiffness() * inertia(k)[0]).sqrt());
    ((z[1] - z[0]) / (z[1] + z[0])).powi(2)
}

/// When the middle of the push passes bar `i` for the first time (s).
fn passing(i: usize) -> f64 {
    let short = i.min(LONG) as f64;
    PUSH[0] + 0.5 * PUSH[1] + short / pace(0) + (i as f64 - short) / pace(1)
}

/// Angle that the servo asks of the first bar at `time`.
fn asked(time: f64) -> f64 {
    let push = ((time - PUSH[0]) / PUSH[1]).clamp(0.0, 1.0);
    let beat = (time - RHYTHM[0]).max(0.0) * RHYTHM[1];
    PUSH[2] * (PI * push).sin().powi(2) + RHYTHM[2] * (beat / 2.0).min(1.0) * (TAU * beat).sin()
}

/// Hinges of the bars: x along the wire, y away from the middle of the spiral.
fn hinges() -> Vec<Transform> {
    let mut angle: f64 = 0.0;
    let mut places = Vec::with_capacity(BARS);
    let [out, up] = GAIN.map(|g| g / TAU);
    let speed = |angle: f64| {
        let radius = START[0] + out * angle;
        (radius * radius + out * out + up * up).sqrt()
    };
    for _ in 0..BARS {
        let radius = START[0] + out * angle;
        let (sin, cos) = (SIDE + angle).sin_cos();
        let outward = Vec3::new(cos, 0.0, sin);
        let round = Vec3::new(-sin, 0.0, cos);
        let along = (round * radius + outward * out + Vec3::Y * up).normalize();
        let side = (outward - along * outward.dot(along)).normalize();
        let turn = Quat::from_mat3(&Mat3::from_cols(along, side, along.cross(side)));
        places.push(Transform::new(
            outward * radius + Vec3::Y * (START[1] + up * angle),
            turn,
        ));
        let middle = angle + 0.5 * PITCH / speed(angle);
        angle += PITCH / speed(middle);
    }
    places
}

/// Place of the bar with the largest twist, read between the bars from its neighbours.
fn crest(twist: &[f64]) -> f64 {
    let most = (1..BARS - 1).max_by(|&a, &b| twist[a].abs().total_cmp(&twist[b].abs()));
    let i = most.unwrap_or(1);
    let [a, b, c] = [i - 1, i, i + 1].map(|i| twist[i].abs());
    i as f64 + 0.5 * (a - c) / (a - 2.0 * b + c).min(-1e-12)
}

/// Colour of the place of bar `i` along the spiral.
fn tint(i: usize) -> Color32 {
    const ROW: [Color32; 7] = [
        palette::CORAL,
        palette::AMBER,
        palette::LIME,
        palette::TEAL,
        palette::SKY,
        palette::VIOLET,
        palette::ROSE,
    ];
    let place = i as f64 / (BARS - 1) as f64 * (ROW.len() - 1) as f64;
    let k = (place as usize).min(ROW.len() - 2);
    palette::mix(ROW[k], ROW[k + 1], place - k as f64)
}

struct WaveSpiral {
    model: Model,
    state: State,
    next: State,
    control: Control,
    solver: FeatherstoneSolver,
    motor: GeneralActuatorBank,
    hinges: Vec<Transform>,
    time: f64,
    /// Largest twist at each gate while the push passes, and when.
    peaks: [[f64; 2]; GATES.len()],
    /// Energy of the wave once the push is over, and its largest change until the rhythm (J).
    pushed: Option<f64>,
    drift: f64,
    /// Share of the energy on its way back while the wave is on both sides of the first long bar.
    share: Option<f64>,
    /// Widest gap between a bar and its hinge (m).
    gap: f64,
    /// Farthest that each bar has turned (rad).
    reach: Vec<f64>,
    /// Place of the highest crest in each frame (bars).
    crests: Vec<f64>,
    /// Time and twist of the watched bar.
    history: Vec<(f64, f64)>,
}

fn build() -> Result<Box<dyn Scene>> {
    let hinges = hinges();
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let mut joints = Vec::with_capacity(BARS);
    for (i, hinge) in hinges.iter().enumerate() {
        let k = kind(i);
        let [turning, own] = inertia(k);
        b.begin_articulation();
        let bar = b.add_body(
            BodyParams::new()
                .with_world(WorldId(0))
                .with_mass(2.0 * HALF[k] * ROD + 2.0 * TIP)
                .with_inertia(Mat3::from_diagonal(Vec3::new(turning, own, turning))),
        );
        joints.push(b.add_joint_revolute(
            BodyId::NONE,
            bar,
            *hinge,
            Transform::IDENTITY,
            Vec3::X,
        )?);
    }
    for (i, pair) in joints.windows(2).enumerate() {
        b.add_fixed_tendon(
            FixedTendon::new(
                &format!("twist_{i}"),
                vec![(pair[0], -1.0), (pair[1], 1.0)],
                WorldId(0),
            )
            .with_spring(0.0, stiffness(), 0.0),
        )?;
    }
    b.add_actuator(GeneralActuator::position(
        "motor",
        Transmission::Joint(joints[0]),
        SERVO[0],
        SERVO[1],
    ))?;
    let model = b.build()?;
    let mut state = model.state()?;
    molla_sim::eval_fk(&model, &mut state)?;
    Ok(Box::new(WaveSpiral {
        next: state.clone_host()?,
        control: model.control(),
        solver: FeatherstoneSolver::new_cpu(),
        motor: GeneralActuatorBank::from_model(&model),
        model,
        state,
        hinges,
        time: 0.0,
        peaks: [[0.0; 2]; GATES.len()],
        pushed: None,
        drift: 0.0,
        share: None,
        gap: 0.0,
        reach: vec![0.0; BARS],
        crests: Vec::new(),
        history: vec![(0.0, 0.0)],
    }))
}

impl WaveSpiral {
    fn advance(&mut self) -> Result<()> {
        self.control.joint_force.host_mut()?.fill(0.0);
        apply_tendon_forces_cpu(&self.model, &mut self.state, &[], &[], &mut self.control)?;
        self.motor.apply(
            &self.model,
            &self.state,
            &[asked(self.time)],
            DT,
            &mut self.control,
        )?;
        self.solver.step(
            &self.model,
            &self.state,
            &self.control,
            &Contacts::with_capacity(0),
            DT,
            &mut self.next,
        )?;
        std::mem::swap(&mut self.state, &mut self.next);
        self.time += DT;
        let twist = self.state.joint_q.host()?;
        for (peak, gate) in self.peaks.iter_mut().zip(GATES) {
            if twist[gate] > peak[0] && self.time < passing(gate) + PUSH[1] {
                *peak = [twist[gate], self.time];
            }
        }
        Ok(())
    }

    /// Energy of the bars in motion and of the springs, among the short bars and in all (J).
    fn energy(&self) -> Result<[f64; 2]> {
        let twist = self.state.joint_q.host()?;
        let rate = self.state.joint_qd.host()?;
        let mut sums = [0.0; 2];
        for i in 0..BARS {
            let mut energy = 0.5 * inertia(kind(i))[0] * rate[i] * rate[i];
            energy += match i {
                0 => 0.5 * SERVO[0] * (asked(self.time) - twist[0]).powi(2),
                _ => 0.5 * stiffness() * (twist[i] - twist[i - 1]).powi(2),
            };
            sums[1] += energy;
            if kind(i) == 0 {
                sums[0] += energy;
            }
        }
        Ok(sums)
    }

    /// Measured speed over the expected one between the two gates among the bars of `kind`, once
    /// the push has passed both.
    fn speed(&self, kind: usize) -> Option<f64> {
        let [first, last] = [2 * kind, 2 * kind + 1];
        let bars = (GATES[last] - GATES[first]) as f64;
        let took = self.peaks[last][1] - self.peaks[first][1];
        (self.time > passing(GATES[last]) + PUSH[1]).then(|| bars / took / pace(kind))
    }

    /// Bars that the crest passes in a second now, while the push is the only wave and its crest
    /// moves steadily.
    fn running(&self) -> Option<f64> {
        let recent = self
            .crests
            .get(self.crests.len().checked_sub(LOOKBACK + 1)?..)?;
        let steps: Vec<f64> = recent.windows(2).map(|p| p[1] - p[0]).collect();
        let steady = steps
            .iter()
            .all(|s| s * steps[0] > 0.0 && (1.0..STRIDE).contains(&s.abs()));
        let alone = self.time > PUSH[0] + PUSH[1] && self.time < RHYTHM[0];
        (steady && alone).then(|| (recent[LOOKBACK] - recent[0]).abs() / (LOOKBACK as f64 * FRAME))
    }

    /// The twist along the whole machine now, and that of one bar over time.
    fn plot(&self) -> Panel {
        let mut sheet = Sheet::new(820, 1040);
        let twist: Vec<f64> = self
            .state
            .joint_q
            .host()
            .map(|q| q.iter().map(|q| q.to_degrees()).collect())
            .unwrap_or_default();
        // The rhythm builds up to more than half a turn in the last seconds.
        let area = Area(72, 70, 720, 380);
        let axes = Axes {
            x: (0.0, BARS as f64),
            y: (-370.0, 370.0),
            x_ticks: &[0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
            y_ticks: &[-360.0, -180.0, 0.0, 180.0, 360.0],
        };
        let map = sheet.axes(area, &axes);
        for x in [LONG, WATCHED] {
            let [low, high] = [-370.0, 370.0].map(|y| map(x as f64, y));
            sheet.line(area, low, high, 2.0, tone::FRAME);
        }
        for first in (0..BARS - 1).step_by(10) {
            let last = (first + 10).min(BARS - 1);
            let points = (first..=last).filter_map(|i| Some((i as f64, *twist.get(i)?)));
            sheet.curve(area, &map, points, 4.0, tint(first));
        }
        sheet.text(72, 40, "twist now, degrees", tone::INK);
        sheet.text(530, 78, "bars twice as long", tone::INK);
        sheet.text(304, 78, "bar 250", tone::INK);
        sheet.text(700, 480, "bar number", tone::INK);
        let area = Area(72, 580, 720, 380);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (-200.0, 200.0),
            x_ticks: &[0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0],
            y_ticks: &[-180.0, -90.0, 0.0, 90.0, 180.0],
        };
        let map = sheet.axes(area, &axes);
        sheet.curve(area, &map, self.history.iter().copied(), 3.0, tint(WATCHED));
        sheet.text(72, 550, "twist of bar 250, degrees", tone::INK);
        sheet.text(730, 990, "time, s", tone::INK);
        sheet.into_panel("The wave as a graph")
    }
}

impl Scene for WaveSpiral {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.advance()?;
        }
        let twist = self.state.joint_q.host()?;
        for (reach, twist) in self.reach.iter_mut().zip(twist) {
            *reach = reach.max(twist.abs());
        }
        self.history.push((self.time, twist[WATCHED].to_degrees()));
        self.crests.push(crest(twist));
        for (pose, hinge) in self.state.body_q.host()?.iter().zip(&self.hinges) {
            self.gap = self.gap.max((pose.position - hinge.position).length());
        }
        if self.time > PUSH[0] + PUSH[1] + 0.05 && self.time < RHYTHM[0] {
            let [short, all] = self.energy()?;
            let pushed = *self.pushed.get_or_insert(all);
            self.drift = self.drift.max((all / pushed - 1.0).abs());
            if self.share.is_none() && self.time > passing(LONG) + 1.2 {
                self.share = Some(short / all);
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let Ok(poses) = self.state.body_q.host() else {
            return;
        };
        for (i, pose) in poses.iter().enumerate() {
            let tint = tint(i);
            let half = Vec3::Y * HALF[kind(i)];
            let [a, b] = [half, -half].map(|end| pose.transform_point(end));
            canvas.rod(a, b, 0.014, 6, tint);
            canvas.dot(a, BALL, tint);
            canvas.dot(b, BALL, palette::mix(tint, palette::GRAPHITE, 0.75));
            if let Some(next) = poses.get(i + 1) {
                canvas.rod(pose.position, next.position, 0.022, 6, palette::GRAPHITE);
            }
        }
        let axle = self.hinges[0].rotation * Vec3::X;
        let from = self.hinges[0].position;
        canvas.cylinder(from - axle * 1.35, from - axle * 0.35, 0.42, MOTOR);
        for k in 0..12 {
            let around = Quat::from_axis_angle(axle, TAU * f64::from(k) / 12.0);
            let out = around * (self.hinges[0].rotation * Vec3::Y);
            let fin = Transform::new(
                from - axle * 0.85 + out * 0.44,
                around * self.hinges[0].rotation,
            );
            canvas.cuboid(fin, Vec3::new(0.40, 0.06, 0.02), palette::GRAPHITE);
        }
        let turned = poses[0].rotation * Vec3::Y * 0.3;
        canvas.cylinder(
            from - axle * 0.28,
            from - axle * 0.12,
            0.36,
            palette::GRAPHITE,
        );
        canvas.cylinder(from - axle * 0.35, from, 0.09, palette::GRAPHITE);
        canvas.rod(from - turned * 2.0, from + turned * 2.0, 0.05, 12, MOTOR);
        canvas.reserve([
            "wave speed  160 bars a second,  77 along the long ones",
            "motor turns to and fro",
        ]);
        canvas.text(if self.time < RHYTHM[0] {
            format!(
                "wave speed now  {} bars a second",
                reading(self.running(), 5, 0)
            )
        } else {
            let [short, long] = [0, 1].map(|k| reading(self.speed(k).map(|v| v * pace(k)), 3, 0));
            format!("wave speed  {short} bars a second, {long} along the long ones")
        });
        canvas.text(format!(
            "motor {}",
            match self.time {
                t if t < PUSH[0] => "waits",
                t if t < PUSH[0] + PUSH[1] => "gives one push",
                t if t < RHYTHM[0] => "holds still",
                _ => "turns to and fro",
            }
        ));
        canvas.side = Some(0.38);
        canvas.panel(self.plot());
    }

    fn sample(&self) -> Result<Sample> {
        let values = [&self.state.joint_q, &self.state.joint_qd];
        let mut finite = true;
        for value in values {
            finite &= value.host()?.iter().all(|v| v.is_finite());
        }
        Ok(Sample {
            finite,
            ..Default::default()
        })
    }

    fn checks(&self) -> Vec<Check> {
        let off = |value: Option<f64>| 100.0 * (value.unwrap_or(f64::NAN) - 1.0);
        vec![
            Check::within(
                "wave speed past the short bars",
                off(self.speed(0)),
                2.0,
                "%",
            ),
            Check::within(
                "wave speed past the long bars",
                off(self.speed(1)),
                2.0,
                "%",
            ),
            Check::within(
                "energy that comes back off theory",
                off(self.share.map(|share| share / returned())),
                5.0,
                "%",
            ),
            Check::at_most(
                "energy change while the motor holds still",
                100.0 * self.drift,
                1.0,
                "%",
            ),
            Check::at_most("widest gap in a hinge", 1e3 * self.gap, 0.1, "mm"),
            Check::at_least(
                "least that any bar has turned",
                self.reach
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min)
                    .to_degrees(),
                30.0,
                "deg",
            ),
            Check::at_most(
                "largest twist, for the scale of the graph",
                self.reach.iter().copied().fold(0.0, f64::max).to_degrees(),
                370.0,
                "deg",
            ),
        ]
    }
}
