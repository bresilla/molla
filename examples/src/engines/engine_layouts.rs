use super::cutaway::{self, Stand};
use super::pace::Pace;
use super::sound::{self, Track};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_combustion::{
    CombustionEngine, Controls, CrankCylinder, Crankshaft, EngineState, Mechanism, MovingMasses,
    Slider, Waves, layouts,
};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "engine_layouts",
    about: "Six engines with the same cylinders in different arrangements, cut open, in slow motion and then at real speed.",
    look_for: "the gas in a cylinder flashes yellow each time it fires; one cylinder gives the shaft single hard pushes, twelve give an almost steady torque, as the curve in the same place beside the picture shows; then the film speeds up to real time, and each engine turns its brake with the power written above its curve; from then on the engines are heard one after the other, each marked by a frame around its curve.",
    view: View::Fixed(camera([0.0, 0.35, 0.15], 7.0, 0.0, 0.62)),
    seconds: SPEED_UP + EACH * NAMES.len() as f64,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const PACE: Pace = Pace::new(130.0, 12.0, 8.0);
/// Film time at which real speed is reached, and seconds for which each engine is heard then.
const SPEED_UP: f64 = 20.0;
const EACH: f64 = 2.0;
/// A whole turn of the shafts in each video frame at real speed.
const RPM: f64 = 1800.0;
const SCALE: f64 = 2.1;
const PITCH: f64 = 0.104;
const SLIDER: Slider = Slider {
    bore: 0.086,
    stroke: 0.086,
    rod: 0.143,
};
/// The star needs room for nine cylinders around the shaft.
const STAR: Slider = Slider {
    rod: 0.215,
    ..SLIDER
};
const KNUCKLE: f64 = 0.05;
/// Turn of the shafts away from the viewer.
const YAW: f64 = 0.62;
/// Loudness of the tail pipe near the listener and of the far one, at both ears.
const EARS: [[f64; 2]; 2] = [[0.7, 0.5], [0.15, 0.3]];
const NAMES: [&str; 6] = [
    "one cylinder",
    "flat four",
    "V8, cross-plane crank",
    "V8, flat-plane crank",
    "nine around one crank pin",
    "V12",
];
const COLOURS: [Color32; 6] = [
    palette::SKY,
    palette::TEAL,
    palette::VIOLET,
    palette::ROSE,
    palette::LIME,
    palette::AMBER,
];

struct Unit {
    engine: CombustionEngine,
    state: EngineState,
    speed: f64,
    /// Power into the brake, averaged over some turns, W.
    power: f64,
    /// Torque of the brake over the square of the speed.
    brake: f64,
    /// Shaft torque over the shaft angle within two turns.
    trace: Vec<[f64; 2]>,
    sound: Track,
}

impl Unit {
    fn new(slider: Slider, cylinders: Vec<CrankCylinder>) -> Result<Self> {
        let crank = Crankshaft::new(slider, MovingMasses::light(&slider), cylinders)?;
        let mut banks: Vec<f64> = crank.cylinders().iter().map(|c| c.bank).collect();
        banks.sort_by(f64::total_cmp);
        banks.dedup();
        let sides: Vec<usize> = crank
            .cylinders()
            .iter()
            .map(|c| usize::from(c.bank != banks[0]))
            .collect();
        let mut engine = CombustionEngine::petrol(crank).with_waves(Waves::default());
        if banks.len() == 2 {
            // Each bank has its own collector and tail pipe.
            engine.manifolds.joins = sides;
            engine.manifolds.collector *= 0.5;
            engine.manifolds.outlet *= 0.5_f64.sqrt();
        }
        engine.validate()?;
        let mut state = EngineState::resting(&engine);
        let steady = engine.hold_from(&mut state, Controls::throttle(1.0), speed(), 10);
        Ok(Self {
            engine,
            state,
            speed: speed(),
            power: steady.power(),
            brake: steady.torque / speed().powi(2),
            trace: Vec::new(),
            sound: Track::default(),
        })
    }

    fn crank(&self) -> &Crankshaft {
        match &self.engine.mechanism {
            Mechanism::Crank(crank) => crank,
            Mechanism::Rotary(_) => unreachable!("every engine here has a crankshaft"),
        }
    }

    /// Range of the torque over its mean in the shown turns.
    fn ripple(&self) -> f64 {
        let torque = self.trace.iter().map(|p| p[1]);
        let mean = torque.clone().sum::<f64>() / self.trace.len().max(1) as f64;
        let range =
            torque.clone().fold(f64::NEG_INFINITY, f64::max) - torque.fold(f64::INFINITY, f64::min);
        range / mean
    }
}

struct EngineLayouts {
    pace: Pace,
    units: Vec<Unit>,
    /// Largest difference between the torque of the flat four and the sum of
    /// its cylinder pressures over the textbook crank formula, and the largest torque.
    hand: [f64; 2],
}

fn speed() -> f64 {
    CombustionEngine::from_rpm(RPM)
}

fn build() -> Result<Box<dyn Scene>> {
    let units = vec![
        Unit::new(SLIDER, CrankCylinder::inline(&[0], PITCH))?,
        Unit::new(SLIDER, layouts::flat_four(PITCH))?,
        Unit::new(SLIDER, layouts::cross_plane_v8(PITCH))?,
        Unit::new(SLIDER, layouts::flat_plane_v8(PITCH))?,
        Unit::new(STAR, layouts::radial_nine(STAR.rod, KNUCKLE))?,
        Unit::new(SLIDER, layouts::v12(PITCH))?,
    ];
    Ok(Box::new(EngineLayouts {
        pace: PACE,
        units,
        hand: [0.0; 2],
    }))
}

/// Volume change of a cylinder over the angle past its top, from the textbook crank formula.
fn swept_rate(past: f64) -> f64 {
    let (r, l) = (0.5 * SLIDER.stroke, SLIDER.rod);
    let (s, c) = past.sin_cos();
    0.25 * PI * SLIDER.bore.powi(2) * r * s * (1.0 + r * c / (l * l - r * r * s * s).sqrt())
}

/// Amplitude of the part of a shaking load that repeats `order` times a turn,
/// split into the share that turns with the shaft and the one against it.
fn harmonic(order: f64, load: impl Fn(f64) -> [f64; 2]) -> [f64; 2] {
    const N: usize = 360;
    let mut sums = [[0.0; 2]; 2];
    for k in 0..N {
        let a = TAU * k as f64 / N as f64;
        let [x, y] = load(a);
        for (sum, turn) in sums.iter_mut().zip([-order * a, order * a]) {
            let (s, c) = turn.sin_cos();
            sum[0] += (x * c - y * s) / N as f64;
            sum[1] += (x * s + y * c) / N as f64;
        }
    }
    sums.map(|s| s[0].hypot(s[1]))
}

/// Middle of the shaft of engine `i`: two columns, three rows from the back.
fn place(i: usize) -> Vec3 {
    let (column, row) = ((i % 2) as f64, (i / 2) as f64);
    let high = if i == 4 { 0.86 } else { 0.42 };
    Vec3::new(1.85 * (column - 0.5), high, 2.0 * (row - 1.0))
}

impl EngineLayouts {
    /// Engine that is heard at a time of the film. The first one also runs through the speed-up.
    fn heard(film: f64) -> usize {
        (((film - SPEED_UP) / EACH).max(0.0) as usize).min(NAMES.len() - 1)
    }

    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        for (i, unit) in self.units.iter().enumerate() {
            let (column, row) = (i % 2, i / 2);
            let area = Area(84 + 440 * column, 46 + 306 * row, 360, 220);
            let n = unit.engine.displacement() / SLIDER.displacement();
            let peak = [620.0, 300.0][usize::from(n > 1.5)] * n.sqrt();
            let top = (peak / 100.0_f64).ceil() * 100.0;
            let ticks = [0.0, 0.5 * top, top];
            let axes = Axes {
                x: (0.0, 2.0),
                y: (-0.35 * top, 1.15 * top),
                x_ticks: &[0.0, 1.0, 2.0],
                y_ticks: &ticks,
            };
            let map = sheet.axes(area, &axes);
            let ground = [(0.0, 0.0), (2.0, 0.0)];
            sheet.curve(area, &map, ground, 1.5, palette::STEEL);
            let units = |p: &[f64; 2]| (p[0] / TAU, p[1]);
            let split = (1..unit.trace.len()).find(|&k| unit.trace[k][0] < unit.trace[k - 1][0]);
            let (old, new) = unit.trace.split_at(split.unwrap_or(0));
            for part in [old, new] {
                sheet.curve(area, &map, part.iter().map(units), 3.0, COLOURS[i]);
            }
            if let Some(last) = unit.trace.last().filter(|_| self.pace.factor() > 6.0) {
                let p = map(units(last).0, units(last).1);
                sheet.line(area, p, p, 12.0, tone::INK);
            }
            let kilowatts = 1e-3 * unit.power;
            let line = format!("{}: {kilowatts:.0} kW", NAMES[i]);
            sheet.text(area.0, area.1 - 30, line, tone::INK);
            if self.pace.quick() && i == Self::heard(self.pace.film()) {
                let around = Area(area.0 - 64, area.1 - 40, area.2 + 74, area.3 + 72);
                for k in 0..4 {
                    let inner = Area(
                        around.0 + k,
                        around.1 + k,
                        around.2 - 2 * k,
                        around.3 - 2 * k,
                    );
                    sheet.outline(inner, COLOURS[i]);
                }
                sheet.text(area.0 + area.2 - 68, area.1 + 8, "heard", tone::INK);
            }
        }
        sheet.text(560, 924, "turns of the shaft", tone::INK);
        sheet.into_panel("Torque on each shaft, N m, against a brake")
    }
}

impl Scene for EngineLayouts {
    fn step(&mut self, dt: f64) -> Result<()> {
        const PARTS: usize = 2;
        let h = dt / PARTS as f64;
        for _ in 0..PARTS {
            for (i, unit) in self.units.iter_mut().enumerate() {
                let (mut work, mut hand) = (unit.state.tally.work, 0.0);
                let controls = Controls::throttle(1.0);
                let Unit {
                    engine,
                    state,
                    speed,
                    power,
                    brake,
                    trace,
                    sound,
                } = unit;
                let rate = *speed / (2.0 * TAU) * state.chambers.len() as f64;
                let push = |s: &EngineState| -> f64 {
                    let one =
                        |c: &molla_combustion::Chamber| c.gas.pressure() * swept_rate(c.angle);
                    s.chambers.iter().map(one).sum()
                };
                let mut before = push(state);
                let step = engine.advance_with(state, controls, *speed, h, |s, h| {
                    let now = push(s);
                    hand += 0.5 * (before + now) * h;
                    before = now;
                    let pipes = s.tail_flow.iter().zip(EARS);
                    sound.push(h, rate, pipes.map(|(f, ears)| (*f, ears)));
                });
                work = (state.tally.work - work) / (*speed * h);
                let turn = *speed * h;
                *speed += h * (step.torque - *brake * *speed * *speed) / step.inertia;
                let mean = 1.0 - (-turn / (6.0 * TAU)).exp();
                *power += mean * (*brake * speed.powi(3) - *power);
                if i == 1 {
                    let gap = (work - hand / h).abs();
                    self.hand = [self.hand[0].max(gap), self.hand[1].max(work.abs())];
                }
                trace.push([state.angle.rem_euclid(2.0 * TAU), step.torque]);
                let here = trace[trace.len() - 1][0];
                let two =
                    |p: &[f64; 2]| (here - p[0]).rem_euclid(2.0 * TAU) < 2.0 * TAU - 1.5 * turn;
                let stale = trace.iter().rev().skip(8).position(|p| !two(p));
                if let Some(back) = stale {
                    trace.drain(..trace.len() - 8 - back);
                }
            }
        }
        self.pace.advance(dt);
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        self.pace.factor()
    }

    fn moments(&self) -> usize {
        self.pace.moments(speed())
    }

    fn afterglow(&self) -> f64 {
        self.pace.afterglow()
    }

    fn sound(&self, frames: &[f64]) -> Vec<[f32; 2]> {
        let mut film = vec![[0.0; 2]; frames.len() * sound::RATE as usize / 30];
        let time = |k: usize| k as f64 / f64::from(sound::RATE);
        for (i, unit) in self.units.iter().enumerate() {
            let own = unit.sound.film(frames);
            // All engines come out equally loud at real speed.
            let real = &own[own.len().min((SPEED_UP * f64::from(sound::RATE)) as usize)..];
            let power =
                real.iter().flatten().map(|v| v * v).sum::<f64>() / real.len().max(1) as f64;
            let gain = 1.0 / power.sqrt().max(1e-12);
            for (k, (sum, v)) in film.iter_mut().zip(own).enumerate() {
                if Self::heard(time(k)) != i {
                    continue;
                }
                let into = (time(k) - SPEED_UP).max(0.0) % EACH;
                let edge = into.min(EACH - into) / 0.02;
                let fade = if time(k) < SPEED_UP {
                    1.0
                } else {
                    edge.clamp(0.0, 1.0)
                };
                *sum = v.map(|v| gain * fade * v);
            }
        }
        sound::loud(film)
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        canvas.hero(|canvas| {
            for (i, unit) in self.units.iter().enumerate() {
                let stand = Stand {
                    at: place(i),
                    turn: Quat::from_rotation_y(YAW),
                    legs: place(i).y,
                    scale: SCALE,
                    eye: Vec3::new(0.0, 0.62_f64.sin(), 0.62_f64.cos()),
                    colour: COLOURS[i],
                    pistons: palette::IVORY,
                    shaft: palette::GRAPHITE,
                    wheel: if i == 4 { 0.10 } else { 0.125 },
                };
                cutaway::whole(canvas, &unit.engine, &unit.state, &stand);
            }
        });
        canvas.panel_with(|| self.plots());
        canvas.reserve(["9.4 times slower"]);
        canvas.text(self.pace.words());
        let rpm = self.units[5].speed * 60.0 / TAU;
        canvas.text(format!("{rpm:4.0} turns/min"));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.units.iter().all(|u| u.state.stored().is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut checks = Vec::new();
        for (unit, name) in self.units.iter().zip(NAMES) {
            // Each bank of the cross-plane V8 fires at uneven times.
            let repeat = if name == NAMES[2] { 8.0 } else { 1.0 };
            checks.push(Check::at_most(
                format!("firing in the sound / turns of the shaft, {name}"),
                unit.sound.off_beat(unit.sound.time(), 1.0, repeat),
                1.0,
                "%",
            ));
            let m = &unit.engine.mechanism;
            let mut fires: Vec<_> = (0..m.chambers()).map(|k| m.fires(k)).collect();
            fires.sort_by(f64::total_cmp);
            let even = m.cycle() / fires.len() as f64;
            let gap = |k: usize| {
                let next = fires.get(k + 1).copied().unwrap_or(fires[0] + m.cycle());
                (next - fires[k] - even).abs().to_degrees()
            };
            let worst = (0..fires.len()).map(gap).fold(0.0, f64::max);
            let allowed = if name == NAMES[4] { 6.0 } else { 1e-6 };
            checks.push(Check::at_most(
                format!("firing interval, {name}"),
                worst,
                allowed,
                "deg",
            ));
        }
        let even = [2, 3].map(|i| {
            self.units[i]
                .sound
                .evenness(self.units[i].sound.time(), 1.0)
        });
        checks.push(Check::at_most(
            "likeness of one firing to the next, cross-plane / flat-plane V8",
            even[0] / even[1],
            0.8,
            "",
        ));
        let masses = MovingMasses::light(&SLIDER);
        let (r, l) = (0.5 * SLIDER.stroke, SLIDER.rod);
        let push = (masses.piston + masses.rod_centre * masses.rod) * r;
        let second = r / l + 0.25 * (r / l).powi(3) + 15.0 / 128.0 * (r / l).powi(5);
        let force = |i: usize, order: f64| {
            harmonic(order, |a| self.units[i].crank().shake(a).force).map(|f| f / push)
        };
        let moment = |i: usize, order: f64| {
            let f = |a| self.units[i].crank().shake(a).moment;
            harmonic(order, f).map(|m| m / (push * PITCH))
        };
        let close = |name: String, value: f64, want: f64| {
            Check::at_most(name, (value - want).abs(), 2e-3, "of the piston force")
        };
        checks.push(close(
            "1st-order force, one cylinder".into(),
            force(0, 1.0)[1],
            0.5,
        ));
        checks.push(close(
            "2nd-order force, one cylinder".into(),
            force(0, 2.0)[1],
            0.5 * second,
        ));
        for i in [1, 2, 5] {
            let all = [force(i, 1.0), force(i, 2.0)].concat();
            let worst = all.into_iter().fold(0.0, f64::max);
            checks.push(close(format!("free forces, {}", NAMES[i]), worst, 0.0));
        }
        let flat = force(3, 2.0);
        let across = 2.0 * 2.0_f64.sqrt() * second;
        checks.push(close(
            "1st-order force, flat-plane V8".into(),
            force(3, 1.0)[0].max(force(3, 1.0)[1]),
            0.0,
        ));
        checks.push(close(
            "2nd-order force, flat-plane V8".into(),
            flat[0],
            across,
        ));
        checks.push(close(
            "turning 1st-order moment, cross-plane V8".into(),
            moment(2, 1.0)[0],
            10.0_f64.sqrt(),
        ));
        checks.push(close(
            "counter-turning moment, cross-plane V8".into(),
            moment(2, 1.0)[1],
            0.0,
        ));
        checks.push(close(
            "free moments, V12".into(),
            moment(5, 1.0)[0].max(moment(5, 1.0)[1]),
            0.0,
        ));
        checks.push(Check::at_most(
            "torque of the flat four / hand sum",
            100.0 * self.hand[0] / self.hand[1],
            2.0,
            "%",
        ));
        let ripple: Vec<_> = self.units.iter().map(Unit::ripple).collect();
        checks.push(Check::at_least(
            "ripple, one cylinder / V12",
            ripple[0] / ripple[5],
            4.0,
            "",
        ));
        checks
    }
}
