use super::battery_to_wheels::whole_parts;
use super::cutaway::Frame;
use super::motor_cut::{self, PHASES, Shown};
use super::pace::Pace;
use super::sound::{self, RATE, Track};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_electric::bridge::{Bridge, BridgeTally};
use molla_electric::gap::{Gap, Winding};
use molla_electric::{Aim, Inverter, Motor};
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "motor_field",
    about: "The field turns ahead of the magnets and pulls them along; more load, more angle.",
    look_for: "the coils make a field that runs around, violet arrow, and the magnets follow it, orange arrow; the harder the shaft is to turn, the further the magnets fall behind the field, which is the green angle. The coils have the colour of their phase, red, green or blue as in the graph, the brighter the larger their current; the dark lines are the field, which closes through the magnets. Beside it the pulses with which the electronics feed one phase and the smooth currents that come out of them; switching these pulses heats the electronics. Then the film speeds up to real time and the motor to 5000 turns a minute. Simulated: every pulse, the currents, the torque, the losses and the turning of the shaft. The lines cross the gap where the simulated field has them, their way through the iron is drawn. The sound comes from the pull of this field on the stator, by the published formulas for a ring that breathes and for a small source of sound; the damping of the ring is assumed; at real speed it is turned down by 18 dB, because the whistle of the pulses is loud. The iron parts are drawn after published sizes of a 60 kW motor. The supply is a steady 600 V.",
    view: View::Fixed(camera([0.0, 1.0, -0.1], 3.9, 0.24, 0.10)),
    seconds: 19.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const PACE: Pace = Pace::new(250.0, SLOW, 5.0);
/// Speeds in the slow part and at the end, rpm, and the simulated time of the way up, s.
const RPM: [f64; 2] = [1200.0, 5000.0];
const CLIMB: f64 = 4.0;
/// The sound is turned down by so many decibels at real speed, over these seconds of the film.
const QUIETER: f64 = 18.0;
const HUSH: [f64; 2] = [13.0, 15.0];
const SUPPLY: f64 = 600.0;
/// Torque of the brake on the shaft at first, at the end of the slow part and at full speed, N m,
/// and inertia that turns with the rotor, kg m2.
const BRAKE: [f64; 3] = [15.0, 120.0, 60.0];
const FLYWHEEL: f64 = 0.15;
const WINDINGS: f64 = 353.15;
/// Size of the drawing over the real motor.
const SCALE: f64 = 6.6;
/// Current at which a coil has the full colour of its phase.
const AMPERES: f64 = 115.0;

/// Stator that swells and shrinks as a ring: mean radius, thickness and mass of the iron with
/// its windings (ORNL/TM-2010/253), stiffness of steel; the damping is assumed.
const RING: f64 = 0.122;
const YOKE: f64 = 0.0202;
const STATOR: f64 = 15.99;
const STEEL: f64 = 2.0e11;
const DAMPING: f64 = 0.02;
const AIR: f64 = 1.2;
const EARS: f64 = 2.0;

const BARS: [(&str, Color32); 6] = [
    ("from the supply", palette::AMBER),
    ("turning the shaft", palette::LIME),
    ("heat in the windings", palette::CORAL),
    ("iron and friction", palette::BRICK),
    ("heat in the electronics", palette::VIOLET),
    ("into the field", palette::SKY),
];

/// One moment of the traces: time, voltage of the first phase and all three currents.
type Trace = [f64; 5];

struct Ring {
    /// Growth of the radius, m, and its speed.
    out: [f64; 2],
}

impl Ring {
    /// Own frequency, rad/s: hoop stiffness over mass, both for a square metre.
    fn tune() -> (f64, f64) {
        let mass = STATOR / (TAU * RING * motor_cut::LENGTH);
        ((STEEL * YOKE / (RING * RING) / mass).sqrt(), mass)
    }

    /// Moves on by `h` under the change of the pull and returns the pressure at the ears, Pa.
    fn push(&mut self, h: f64, pull: f64) -> f64 {
        let (own, mass) = Self::tune();
        let force = -pull * 0.0806 / RING / mass;
        let growth = force - 2.0 * DAMPING * own * self.out[1] - own * own * self.out[0];
        self.out[1] += h * growth;
        self.out[0] += h * self.out[1];
        let area = TAU * 0.132 * motor_cut::LENGTH;
        AIR * area * growth / (4.0 * PI * EARS)
    }
}

struct MotorField {
    motor: Motor,
    inverter: Inverter,
    aim: Aim,
    gap: Gap,
    bridge: Bridge,
    speed: f64,
    turned: f64,
    time: f64,
    pace: Pace,
    sound: Track,
    ring: Ring,
    rest: f64,
    trace: VecDeque<Trace>,
    /// Energy of iron loss and drag, and work on the shaft, J.
    iron: f64,
    shaft: f64,
    /// Work on the brake, J.
    braked: f64,
    begun: [f64; 2],
    /// Mean power of each bar, W.
    power: [f64; 6],
    gap_seen: f64,
    /// Torque of the field by the slots and by the motor, over whole turns of the field.
    torques: [f64; 2],
    /// Film seconds, rpm and shaft power in kW.
    log: Vec<[f64; 3]>,
    /// Speed and torque of the field as shown: means over the same time as the bars.
    shown: [f64; 2],
    /// Largest gap between the bars and torque times speed, W.
    apart: f64,
}

/// Tone of a sound, by its strength at even steps between two frequencies in Hz.
fn tone_of(sound: &[f64], [low, high]: [f64; 2], step: f64) -> f64 {
    let strength = |hertz: f64| {
        let turn = TAU * hertz / f64::from(RATE);
        let n = sound.len() as f64;
        let (mut a, mut b) = (0.0, 0.0);
        for (k, v) in sound.iter().enumerate() {
            let window = 0.5 - 0.5 * (TAU * k as f64 / n).cos();
            let (sin, cos) = (turn * k as f64).sin_cos();
            a += window * v * cos;
            b += window * v * sin;
        }
        a.hypot(b)
    };
    let count = ((high - low) / step) as usize;
    let all = (0..=count).map(|k| low + step * k as f64);
    all.map(|f| (f, strength(f)))
        .fold((f64::NAN, 0.0), |m, v| if v.1 > m.1 { v } else { m })
        .0
}

/// Torque of the brake, N m: it rises in the slow part and gives way for the speed-up.
fn brake(time: f64) -> f64 {
    let [slow, _] = PACE.marks();
    let part = |from: f64, to: f64| {
        let u = ((time - from) / (to - from)).clamp(0.0, 1.0);
        u * u * (3.0 - 2.0 * u)
    };
    let [first, high, fast] = BRAKE;
    first + (high - first) * part(0.3 * slow, 0.7 * slow) + (fast - high) * part(slow, slow + 0.4)
}

/// Speed at which the shaft should turn, rad/s, and its growth.
fn wanted(time: f64) -> [f64; 2] {
    let start = PACE.marks()[1] - 0.5;
    let u = ((time - start) / CLIMB).clamp(0.0, 1.0);
    let [low, high] = RPM.map(Motor::from_rpm);
    let rise = high - low;
    [
        low + rise * u * u * (3.0 - 2.0 * u),
        rise * 6.0 * u * (1.0 - u) / CLIMB,
    ]
}

fn build() -> Result<Box<dyn Scene>> {
    let motor = Motor::traction_60kw();
    let inverter = Inverter::traction_60kw();
    let aim = Aim::new(&motor);
    let speed = Motor::from_rpm(RPM[0]);
    let resistance = motor.resistance_at(WINDINGS);
    let reach = Inverter::reach(SUPPLY);
    let flux = aim.flux(&motor, BRAKE[0], speed, reach, resistance);
    let gap = Gap::new(&motor, Winding::traction_60kw());
    let rest = gap.field(flux, 0.0).pull;
    let mut scene = MotorField {
        bridge: Bridge::at(flux, 0.0),
        ring: Ring { out: [0.0; 2] },
        motor,
        inverter,
        aim,
        gap,
        speed,
        turned: 0.0,
        time: 0.0,
        pace: PACE,
        sound: Track::default(),
        rest,
        trace: VecDeque::new(),
        iron: 0.0,
        shaft: 0.0,
        braked: 0.0,
        begun: [0.0; 2],
        power: [0.0; 6],
        gap_seen: 0.0,
        torques: [0.0; 2],
        log: Vec::new(),
        shown: [speed, BRAKE[0]],
        apart: 0.0,
    };
    // Four turns of the field fill the traces and let the ring settle.
    let before = scene.stations();
    let warm = 4.0 * TAU / (speed * motor.pairs as f64);
    scene.time = -warm;
    scene.advance(warm);
    let after = scene.stations();
    for (mean, (a, b)) in scene.power.iter_mut().zip(after.iter().zip(before)) {
        *mean = (a - b) / warm;
    }
    scene.bridge.tally = BridgeTally::default();
    scene.time = 0.0;
    scene.turned = scene.bridge.angle / motor.pairs as f64;
    scene.iron = 0.0;
    scene.shaft = 0.0;
    scene.braked = 0.0;
    scene.shown[1] = scene.torques[1] / warm;
    scene.torques = [0.0; 2];
    scene.sound = Track::default();
    scene.begun = [
        scene.motor.field_energy(scene.bridge.rotor_flux()),
        0.5 * (FLYWHEEL + scene.motor.inertia) * scene.speed.powi(2),
    ];
    Ok(Box::new(scene))
}

impl MotorField {
    /// Direction of the whole field in the motor, for the pole next to that of the magnets.
    fn pulled(&self) -> f64 {
        let [d, q] = self.bridge.rotor_flux();
        self.turned + q.atan2(d) / self.motor.pairs as f64
    }

    /// Runs bridge, motor, shaft and sound over `dt` without a picture.
    fn advance(&mut self, dt: f64) {
        let Self {
            motor,
            inverter,
            aim,
            gap,
            bridge,
            speed,
            turned,
            time,
            sound,
            ring,
            rest,
            trace,
            iron,
            shaft,
            braked,
            torques,
            ..
        } = self;
        let resistance = motor.resistance_at(WINDINGS);
        let reach = 0.96 * Inverter::reach(SUPPLY);
        let inertia = FLYWHEEL + motor.inertia;
        let parts = (dt * 2.0 * inverter.carrier).ceil().max(1.0);
        let h = dt / parts;
        for _ in 0..parts as usize {
            let [goal, growth] = wanted(*time);
            let loss: f64 = motor.losses(bridge.rotor_flux(), *speed).iter().sum();
            let held = brake(*time);
            let ask = held + loss + inertia * (growth + 20.0 * (goal - *speed));
            let flux = aim.flux(motor, ask, *speed, reach, resistance);
            let mut work = 0.0;
            let own = *speed;
            bridge.advance(
                motor,
                inverter,
                SUPPLY,
                flux,
                0.3,
                resistance,
                own,
                h,
                |now, p| {
                    let field = gap.field(now.rotor_flux(), now.angle);
                    let pressure = ring.push(p.time, field.pull - *rest);
                    let turns = own * motor.pairs as f64 / TAU;
                    sound.hear(p.time, turns, [0.5 * pressure, 0.5 * pressure, pressure]);
                    torques[0] += p.time * field.torque;
                    torques[1] += p.time * p.torque;
                    work += p.time * (p.torque - loss);
                    *time += p.time;
                    let [a, b, c] = p.currents;
                    trace.push_back([*time, now.voltage(SUPPLY)[0], a, b, c]);
                },
            );
            *turned += h * own;
            *speed += (work - held * h) / inertia;
            *braked += held * h * own;
            *iron += h * loss * own;
            *shaft += work * own;
        }
        while trace.front().is_some_and(|p| p[0] < *time - 0.02) {
            trace.pop_front();
        }
    }

    /// Energy at the bars since the start, J.
    fn stations(&self) -> [f64; 6] {
        let t = self.bridge.tally;
        let field = self.motor.field_energy(self.bridge.rotor_flux());
        [
            t.supplied,
            self.shaft,
            t.copper,
            self.iron,
            t.conducting + t.switching,
            field - self.begun[0],
        ]
    }
}

impl MotorField {
    fn plot(&self, sheet: &mut Sheet) {
        let end = self.time;
        let period = TAU / (self.speed * self.motor.pairs as f64);
        let window = (1.1 * period).min(0.018);
        let charts = [
            (Area(92, 60, 790, 170), 440.0, [-400.0, 0.0, 400.0]),
            (Area(92, 296, 790, 220), 140.0, [-100.0, 0.0, 100.0]),
        ];
        for (k, (area, top, ticks)) in charts.into_iter().enumerate() {
            let axes = Axes {
                x: (-1e3 * window, 0.0),
                y: (-top, top),
                x_ticks: &[-12.0, -9.0, -6.0, -3.0, 0.0],
                y_ticks: &ticks,
            };
            let map = sheet.axes(area, &axes);
            let seen = || self.trace.iter().filter(|p| p[0] > end - window);
            if k == 0 {
                let mut line = Vec::new();
                let mut last = None;
                for p in seen() {
                    let t = 1e3 * (p[0] - end);
                    // Upright edges between the levels of the pulses.
                    if let Some(v) = last.filter(|v| *v != p[1]) {
                        line.push((t, v));
                    }
                    line.push((t, p[1]));
                    last = Some(p[1]);
                }
                sheet.curve(area, &map, line, 2.0, PHASES[0]);
            } else {
                for (i, colour) in PHASES.into_iter().enumerate() {
                    let line = seen().map(|p| (1e3 * (p[0] - end), p[2 + i]));
                    sheet.curve(area, &map, line, 3.0, colour);
                }
            }
        }
        sheet.text(92, 28, "voltage of the red phase, V", tone::INK);
        sheet.text(92, 264, "currents of the three phases, A", tone::INK);
        sheet.text(560, 544, "milliseconds before now", tone::INK);
    }

    fn history(&self, sheet: &mut Sheet) {
        let charts = [
            (
                Area(92, 60, 790, 170),
                1,
                5500.0,
                [0.0, 2000.0, 4000.0],
                palette::LIME,
            ),
            (
                Area(92, 306, 790, 210),
                2,
                45.0,
                [0.0, 20.0, 40.0],
                palette::AMBER,
            ),
        ];
        for (area, column, top, ticks, colour) in charts {
            let axes = Axes {
                x: (SLOW, SPEC.seconds),
                y: (0.0, top),
                x_ticks: &[8.0, 12.0, 16.0],
                y_ticks: &ticks,
            };
            let map = sheet.axes(area, &axes);
            let line = self.log.iter().map(|p| (p[0], p[column]));
            sheet.curve(area, &map, line, 4.0, colour);
        }
        sheet.text(92, 28, "speed of the shaft, turns a minute", tone::INK);
        sheet.text(92, 274, "power of the shaft, kW", tone::INK);
        sheet.text(660, 544, "seconds of film", tone::INK);
    }

    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        if self.pace.quick() {
            self.history(&mut sheet);
        } else {
            self.plot(&mut sheet);
        }
        let area = Area(272, 616, 610, 262);
        let most = if self.pace.quick() { 45.0 } else { 23.0 };
        let ticks: &[f64] = if self.pace.quick() {
            &[0.0, 10.0, 20.0, 30.0, 40.0]
        } else {
            &[0.0, 5.0, 10.0, 15.0, 20.0]
        };
        let axes = Axes {
            x: (-0.06 * most, most),
            y: (0.0, 1.0),
            x_ticks: ticks,
            y_ticks: &[],
        };
        let map = sheet.axes(area, &axes);
        // Hundredths of a kilowatt, rounded so that the parts give the first bar.
        let [_, parts @ ..] = self.power.map(|p| 0.1 * p);
        let (sum, parts) = whole_parts(parts);
        for (i, ((name, colour), power)) in BARS.into_iter().zip(self.power).enumerate() {
            let shown = if i == 0 { sum } else { parts[i - 1] };
            let y = area.1 + 6 + 41 * i + if i > 0 { 8 } else { 0 };
            let to = |power: f64| map((1e-3 * power).clamp(-0.05 * most, most), 0.0).0 as usize;
            let (start, end) = (to(power.min(0.0)), to(power.max(0.0)));
            sheet.fill(Area(start, y, end - start, 32), colour);
            sheet.text(24, y + 6, name, tone::INK);
            let at = (end + 12).min(area.0 + area.2 - 100);
            sheet.text(
                at,
                y + 6,
                format!("{:.2} kW", 0.01 * shown as f64),
                tone::INK,
            );
        }
        sheet.text(
            24,
            580,
            "power now, kW: the first bar is the sum of the others",
            tone::INK,
        );
        let words = [
            "violet: field, orange: magnets, the angle between them makes the torque",
            "coils: colour of their phase, the brighter the more current",
        ];
        for (i, line) in words.into_iter().enumerate() {
            sheet.text(24, 908 + 23 * i, line, tone::INK);
        }
        sheet.into_panel("What the motor takes and what it makes of it")
    }
}

/// Seconds of film at the end of the slow part.
const SLOW: f64 = 8.0;

impl Scene for MotorField {
    fn step(&mut self, dt: f64) -> Result<()> {
        let (before, pushed) = (self.stations(), self.torques[1]);
        self.advance(dt);
        let film = dt * self.pace.factor();
        self.pace.advance(dt);
        let after = self.stations();
        let blend = 1.0 - (-film / 0.4).exp();
        for (mean, (now, before)) in self.power.iter_mut().zip(after.iter().zip(before)) {
            *mean += blend * ((now - before) / dt - *mean);
        }
        let used: f64 = self.power[1..].iter().sum();
        self.gap_seen = self.gap_seen.max((used - self.power[0]).abs());
        let turned = (self.torques[1] - pushed) / dt;
        for (mean, now) in self.shown.iter_mut().zip([self.speed, turned]) {
            *mean += blend * (now - *mean);
        }
        let [speed, torque] = self.shown;
        let bars = self.power[1] + self.power[3];
        self.apart = self.apart.max((bars - torque * speed).abs());
        if self.pace.quick()
            && self
                .log
                .last()
                .is_none_or(|p| self.pace.film() > p[0] + 0.03)
        {
            let rpm = self.speed * 60.0 / TAU;
            self.log.push([self.pace.film(), rpm, 1e-3 * self.power[1]]);
        }
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        self.pace.factor()
    }

    fn moments(&self) -> usize {
        // The colours run around four times as fast as they repeat, so they need finer moments.
        self.pace.moments(2.0 * self.speed)
    }

    fn afterglow(&self) -> f64 {
        self.pace.afterglow()
    }

    fn sound(&self, frames: &[f64]) -> Vec<[f32; 2]> {
        let mut heard = sound::loud(self.sound.film(frames));
        for (i, ears) in heard.iter_mut().enumerate() {
            let time = i as f64 / f64::from(RATE);
            let share = ((time - HUSH[0]) / (HUSH[1] - HUSH[0])).clamp(0.0, 1.0);
            let gain = 10_f64.powf(-QUIETER * share / 20.0) as f32;
            *ears = ears.map(|v| gain * v);
        }
        heard
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        let frame = Frame::leaning(Vec3::new(0.0, 1.03, 0.0), 0.0, SCALE);
        let field = self.gap.field(self.bridge.rotor_flux(), self.bridge.angle);
        let shown = Shown {
            turned: self.turned,
            currents: self.bridge.currents(&self.motor).map(|i| i / AMPERES),
            pulled: self.pulled(),
            field: &field,
            housing: palette::TEAL,
        };
        canvas.hero(|canvas| {
            motor_cut::motor(canvas, &frame, &self.gap.winding, self.motor.pairs, &shown);
            for x in [-0.105, 0.065] {
                let (low, high) = ([x, -0.153, -0.055], [x + 0.04, -0.128, -0.010]);
                frame.block(canvas, low, high, palette::TEAL);
            }
        });
        canvas.panel_with(|| self.plots());
        canvas.reserve(["250 times slower", "", "120 N m, angle 20.0 deg"]);
        canvas.text(self.pace.words());
        canvas.text(format!("{:4.0} turns/min", self.shown[0] * 60.0 / TAU));
        let angle = (self.pulled() - self.turned).to_degrees();
        canvas.text(format!("{:3.0} N m, angle {angle:4.1} deg", self.shown[1]));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.speed.is_finite() && self.bridge.tally.supplied.is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let percent = |a: f64, b: f64| 100.0 * (a / b - 1.0).abs();
        let [supplied, shaft, copper, iron, switches, field] = self.stations();
        let motion = 0.5 * (FLYWHEEL + self.motor.inertia) * self.speed.powi(2) - self.begun[1];
        let expected = 6.0 * self.motor.pairs as f64 * self.speed / TAU;
        let rate = f64::from(RATE);
        let last: Vec<f64> = (self.sound.last(0.4, rate)).iter().map(|v| v[2]).collect();
        let heard = tone_of(&last, [300.0, 3600.0], 4.0);
        vec![
            Check::at_most(
                "shaft + heat + iron + switches + field / supply",
                percent(shaft + copper + iron + switches + field, supplied),
                0.01,
                "%",
            ),
            Check::at_most(
                "largest gap between the bars and the supply, any frame",
                self.gap_seen,
                20.0,
                "W",
            ),
            // One newton metre at 5000 rpm, the last digit that is shown.
            Check::at_most(
                "bars of shaft and iron / torque times speed shown, any frame",
                self.apart,
                520.0,
                "W",
            ),
            Check::at_most(
                "work on the shaft / brake + motion",
                percent(shaft, self.braked + motion),
                0.5,
                "%",
            ),
            Check::at_most(
                "torque from the slots / torque of the motor",
                percent(self.torques[0], self.torques[1]),
                4.0,
                "%",
            ),
            Check::at_most(
                "strongest tone / six for each turn of the field",
                percent(heard, expected),
                1.0,
                "%",
            ),
            Check::at_most(
                "speed at the end / 5000 rpm",
                percent(self.speed, Motor::from_rpm(RPM[1])),
                1.0,
                "%",
            ),
            Check::at_least(
                "power on the shaft / power of the supply",
                self.power[1] / self.power[0],
                0.85,
                "",
            ),
        ]
    }
}
