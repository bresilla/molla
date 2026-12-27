use super::cutaway::heat;
use super::pace::{History, Pace};
use super::sound::{self, Track};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_combustion::{CombustionEngine, Controls, EngineState, Operating, Rotary, Waves};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "engine_rotary",
    about: "A rotary petrol engine cut open, in slow motion and then at real speed: its rotor turns once in three turns of the shaft.",
    look_for: "the three chambers around the rotor pass intake, compression, power and exhaust one after the other; two spark plugs light the squeezed mixture at the top, and the ring gear in the rotor rolls on the small fixed gear; then the film speeds up to real time and the shaft works against a brake.",
    view: View::Fixed(camera([0.0, 1.62, 0.0], 6.4, 0.10, 0.06)),
    seconds: 28.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const PACE: Pace = Pace::new(390.0, 12.0, 8.0);
/// A whole turn of the rotor in each video frame at real speed.
const RPM: f64 = 5400.0;
/// Size of the drawing over the real engine.
const SCALE: f64 = 11.0;
const CENTRE: Vec3 = Vec3::new(0.0, 1.62, 0.0);
const ROTARY: Rotary = Rotary {
    eccentricity: 0.01542,
    radius: 0.10704,
    width: 0.07711,
    rotors: 1,
    mass: 4.5,
    inertia: 0.019,
};
/// Gear teeth on the housing and in the rotor.
const TEETH: [usize; 2] = [20, 30];
/// Places of the two spark plugs around the housing.
const PLUGS: [f64; 2] = [-0.16, 0.13];
const COLOURS: [Color32; 3] = [palette::CORAL, palette::TEAL, palette::VIOLET];
const FACES: usize = 36;

struct EngineRotary {
    engine: CombustionEngine,
    state: EngineState,
    steady: Operating,
    speed: f64,
    /// Torque of the brake over the square of the speed.
    brake: f64,
    pace: Pace,
    sound: Track,
    time: f64,
    power: History,
    /// Pressure over the chamber angle of each chamber in this turn of the rotor.
    traces: [Vec<[f64; 2]>; 3],
    /// Work of the pressures through the shaft torque.
    torque_work: f64,
    /// Largest gap between the drawn chamber area and the volume of the gas.
    volume_gap: f64,
    ignitions: usize,
    lit: [bool; 3],
    start: f64,
    begun: [f64; 2],
}

fn build() -> Result<Box<dyn Scene>> {
    let engine = CombustionEngine::rotary(ROTARY).with_waves(Waves::default());
    engine.validate()?;
    let mut state = EngineState::resting(&engine);
    let speed = CombustionEngine::from_rpm(RPM);
    let steady = engine.hold_from(&mut state, Controls::throttle(1.0), speed, 14);
    let begun = [state.stored(), state.held()];
    state.tally = Default::default();
    Ok(Box::new(EngineRotary {
        start: state.angle,
        engine,
        state,
        steady,
        speed,
        brake: steady.torque / (speed * speed),
        pace: PACE,
        sound: Track::default(),
        time: 0.0,
        power: History::default(),
        traces: Default::default(),
        torque_work: 0.0,
        volume_gap: 0.0,
        ignitions: 0,
        lit: [true; 3],
        begun,
    }))
}

/// Corners, housing arc and rotor flank of one chamber, in the plane across the shaft.
fn chamber_outline(angle: f64) -> [Vec<[f64; 2]>; 2] {
    let from = angle / 3.0 - PI / 3.0;
    let arc = (0..=FACES).map(|i| ROTARY.housing(from + TAU / 3.0 * i as f64 / FACES as f64));
    [arc.collect(), flank(angle)]
}

/// Rotor flank between two corners: a circular arc that just clears the housing.
fn flank(angle: f64) -> Vec<[f64; 2]> {
    let (e, r) = (ROTARY.eccentricity, ROTARY.radius);
    let half = 0.5 * 3.0_f64.sqrt() * r;
    let rise = 0.5 * r - 2.0 * e - 0.0004;
    let radius = 0.5 * (half * half + rise * rise) / rise;
    let spread = (half / radius).asin();
    let centre = ROTARY.centre(angle);
    let turned = angle / 3.0;
    let (s, c) = turned.sin_cos();
    (0..=FACES)
        .map(|i| {
            let a = spread * (2.0 * i as f64 / FACES as f64 - 1.0);
            let out = 0.5 * r + rise - radius * (1.0 - a.cos());
            let side = radius * a.sin();
            [
                centre[0] + out * c - side * s,
                centre[1] + out * s + side * c,
            ]
        })
        .collect()
}

/// Area between the housing and the rotor over one flank.
fn chamber_area(angle: f64) -> f64 {
    let [arc, flank] = chamber_outline(angle);
    let edge: Vec<_> = arc.into_iter().chain(flank.into_iter().rev()).collect();
    let n = edge.len();
    let turn = |i: usize| {
        let (a, b) = (edge[i], edge[(i + 1) % n]);
        a[0] * b[1] - a[1] * b[0]
    };
    (0.5 * (0..n).map(turn).sum::<f64>()).abs()
}

/// Place in the picture; the shaft turns counterclockwise.
fn at(p: [f64; 2], z: f64) -> Vec3 {
    CENTRE + Vec3::new(-p[1], p[0], z) * SCALE
}

fn polar(centre: [f64; 2], radius: f64, angle: f64) -> [f64; 2] {
    [
        centre[0] + radius * angle.cos(),
        centre[1] + radius * angle.sin(),
    ]
}

/// Plate between two lines of equal length, from depth `z[0]` to its face at `z[1]`.
fn plate(canvas: &mut Canvas, a: &[[f64; 2]], b: &[[f64; 2]], z: [f64; 2], colour: Color32) {
    for (p, q) in a.windows(2).zip(b.windows(2)) {
        let inside = at(
            [0.5 * (p[0][0] + q[1][0]), 0.5 * (p[0][1] + q[1][1])],
            z[0] - 0.01,
        );
        let quad = |canvas: &mut Canvas, corners: [([f64; 2], f64); 4]| {
            canvas.quad(corners.map(|(p, z)| at(p, z)), inside, colour);
        };
        quad(
            canvas,
            [(p[0], z[1]), (p[1], z[1]), (q[1], z[1]), (q[0], z[1])],
        );
        for line in [p, q] {
            quad(
                canvas,
                [
                    (line[0], z[0]),
                    (line[1], z[0]),
                    (line[1], z[1]),
                    (line[0], z[1]),
                ],
            );
        }
    }
}

fn round(canvas: &mut Canvas, p: [f64; 2], radius: f64, z: [f64; 2], colour: Color32) {
    canvas.rod(at(p, z[0]), at(p, z[1]), radius * SCALE, 64, colour);
}

const DEPTH: f64 = -0.055;
/// Radii of the exhaust pipe inside and outside.
const PIPE: [f64; 2] = [0.0098, 0.0135];

impl EngineRotary {
    fn housing(&self, canvas: &mut Canvas) {
        let line = |grow: f64| -> Vec<[f64; 2]> {
            (0..=180)
                .map(|i| {
                    let t = TAU * i as f64 / 180.0;
                    let p = ROTARY.housing(t);
                    let q = ROTARY.housing(t + 1e-4);
                    let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
                    let long = dx.hypot(dy);
                    [p[0] + grow * dy / long, p[1] - grow * dx / long]
                })
                .collect()
        };
        let (inner, liner, outer) = (line(0.0), line(0.004), line(0.021));
        let port = |t: f64| (126.0_f64.to_radians()..137.0_f64.to_radians()).contains(&t);
        for i in 0..180 {
            let t = TAU * (i as f64 + 0.5) / 180.0;
            // Behind the exhaust pipe the housing is closed.
            let face = if port(t) { -PIPE[1] } else { 0.0 };
            let part = i..i + 2;
            plate(
                canvas,
                &inner[part.clone()],
                &liner[part.clone()],
                [DEPTH, face + 0.001],
                palette::STEEL,
            );
            plate(
                canvas,
                &liner[part.clone()],
                &outer[part],
                [DEPTH, face],
                palette::SKY,
            );
        }
        let back = palette::mix(palette::SKY, palette::IVORY, 0.6);
        for w in outer.windows(2) {
            let face = [at(w[0], DEPTH), at(w[1], DEPTH), at([0.0, 0.0], DEPTH)];
            canvas.surface(&face, &[[0, 1, 2]], back);
        }
        self.exhaust(canvas);
    }

    /// Exhaust pipe, cut open in the plane of the housing, from its port outwards.
    fn exhaust(&self, canvas: &mut Canvas) {
        let hot = heat(self.state.pipes[self.latest()].temperature());
        let [p, q] = [126.0_f64, 136.0].map(|t| ROTARY.housing(t.to_radians()));
        let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
        let long = dx.hypot(dy);
        let (along, out) = ([dx / long, dy / long], [dy / long, -dx / long]);
        let middle = [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
        // Point at a radius and an angle around the pipe, and a distance from its port.
        let point = |radius: f64, turn: f64, far: f64| {
            let side = radius * turn.cos();
            let p = [0, 1].map(|k| middle[k] + side * along[k] + far * out[k]);
            at(p, 0.0015 - radius * turn.sin())
        };
        let [bore, skin] = PIPE;
        let ends = [0.0, 0.085];
        const SIDES: usize = 24;
        for i in 0..SIDES {
            let [a, b] = [i, i + 1].map(|k| PI * k as f64 / SIDES as f64);
            let middle = 0.5 * (a + b);
            let mut wall = |radius: f64, inside: f64, colour| {
                let [from, to] = ends;
                let corners = [(a, from), (b, from), (b, to), (a, to)];
                let corners = corners.map(|(turn, far)| point(radius, turn, far));
                canvas.quad(corners, point(inside, middle, 0.5 * to), colour);
            };
            wall(bore, 2.0 * bore, hot);
            wall(skin, 0.0, palette::CORAL);
            let ring = [(bore, a), (skin, a), (skin, b), (bore, b)];
            let ring = ring.map(|(radius, turn)| point(radius, turn, ends[1]));
            canvas.quad(ring, point(bore, middle, 0.0), palette::CORAL);
        }
        for turn in [0.0, PI] {
            let [from, to] = ends;
            let rim = [(bore, from), (skin, from), (skin, to), (bore, to)];
            let rim = rim.map(|(radius, far)| point(radius, turn, far));
            canvas.quad(rim, point(skin, 0.5 * PI, 0.5 * to), palette::CORAL);
        }
    }

    /// Chamber whose exhaust port is open the widest.
    fn latest(&self) -> usize {
        let open = |i: &usize| {
            self.engine
                .exhaust
                .area(self.state.chambers[*i].angle, 3.0 * TAU)
        };
        (0..3)
            .max_by(|a, b| open(a).total_cmp(&open(b)))
            .unwrap_or(0)
    }

    /// Intake opening in the side plate, which the rotor covers and uncovers.
    fn intake(&self, canvas: &mut Canvas) {
        let edge = |share: f64| -> Vec<[f64; 2]> {
            (0..=12)
                .map(|i| {
                    let t = (-137.0 + 27.0 * i as f64 / 12.0_f64).to_radians();
                    ROTARY.housing(t).map(|v| v * share)
                })
                .collect()
        };
        let z = [DEPTH, DEPTH + 0.0045];
        plate(canvas, &edge(0.70), &edge(0.98), z, palette::LIME);
        let (from, to) = (ROTARY.housing(-2.15).map(|v| 0.85 * v), [-0.088, -0.185]);
        let deep = DEPTH - 0.016;
        canvas.rod(
            at(from, deep),
            at(to, deep),
            0.014 * SCALE,
            48,
            palette::LIME,
        );
        canvas.ball(at(from, deep), 0.014 * SCALE, palette::LIME);
        let cool = heat(self.state.intake.temperature());
        plate(
            canvas,
            &edge(0.73),
            &edge(0.955),
            [DEPTH, DEPTH + 0.006],
            cool,
        );
    }

    fn gas(&self, canvas: &mut Canvas) {
        for chamber in &self.state.chambers {
            let [arc, flank] = chamber_outline(chamber.angle);
            let gas = chamber.gas.temperature();
            let [amount, burnt] = chamber.fuel();
            let share = if amount > 0.0 { burnt / amount } else { 0.0 };
            let burning = chamber.burning() && share > 0.0;
            let from = chamber.angle / 3.0 - PI / 3.0;
            let reach = 1.15 * share.cbrt();
            for i in 0..FACES {
                let t = from + TAU / 3.0 * (i as f64 + 0.5) / FACES as f64;
                let lit = PLUGS.iter().any(|p| (t - p).abs() < reach);
                let colour = match (burning, lit) {
                    (false, _) => heat(gas),
                    (true, true) => heat((1.25 * gas).max(2300.0)),
                    (true, false) => heat(0.6 * gas),
                };
                let part = i..i + 2;
                let z = [DEPTH, DEPTH + 0.003];
                plate(canvas, &arc[part.clone()], &flank[part], z, colour);
                if burning && lit {
                    canvas.glow(6);
                }
            }
        }
    }

    fn rotor(&self, canvas: &mut Canvas) {
        let angle = self.state.angle;
        let (e, z) = (ROTARY.eccentricity, [DEPTH + 0.004, -0.004]);
        let centre = ROTARY.centre(angle);
        let turned = angle / 3.0;
        let hole = 3.0 * e + 0.0035;
        for k in 0..3 {
            let line = flank(angle + TAU * k as f64);
            let ring: Vec<_> = (0..=FACES)
                .map(|i| {
                    let a = (i as f64 / FACES as f64 - 0.5) * TAU / 3.0;
                    polar(centre, hole, turned + TAU / 3.0 * k as f64 + a)
                })
                .collect();
            plate(canvas, &ring, &line, z, palette::IVORY);
            let corner = turned + (2 * k + 1) as f64 * PI / 3.0;
            let [root, tip] = [0.009, 0.0002].map(|d| polar(centre, ROTARY.radius - d, corner));
            canvas.rod(
                at(root, -0.003),
                at(tip, -0.003),
                0.0016 * SCALE,
                16,
                palette::GRAPHITE,
            );
            let mark = polar(centre, 0.063, self.state.chambers[k].angle / 3.0);
            round(canvas, mark, 0.006, [-0.006, -0.0025], COLOURS[k]);
        }
        let ring = |r: f64| -> Vec<_> {
            (0..=90)
                .map(|i| polar(centre, r, TAU * i as f64 / 90.0))
                .collect()
        };
        plate(
            canvas,
            &ring(3.0 * e + 0.0018),
            &ring(hole + 0.004),
            [-0.02, -0.002],
            palette::AMBER,
        );
        let pitch = TAU / TEETH[1] as f64;
        let tooth =
            |canvas: &mut Canvas, centre, angle: f64, radii: [f64; 2], wide: f64, z, colour| {
                let line =
                    |r: f64, w: f64| [polar(centre, r, angle - w), polar(centre, r, angle + w)];
                plate(
                    canvas,
                    &line(radii[0], wide),
                    &line(radii[1], 0.6 * wide),
                    z,
                    colour,
                );
            };
        for i in 0..TEETH[1] {
            let a = turned + PI + pitch * (i as f64 + 0.5);
            let radii = [3.0 * e + 0.002, 3.0 * e - 0.0018];
            tooth(
                canvas,
                centre,
                a,
                radii,
                0.30 * pitch,
                [-0.02, -0.002],
                palette::AMBER,
            );
        }
        round(
            canvas,
            centre,
            3.0 * e + 0.001,
            [DEPTH + 0.004, -0.03],
            palette::VIOLET,
        );
        let hub = [0.0; 2];
        round(
            canvas,
            hub,
            2.0 * e - 0.0018,
            [-0.02, -0.001],
            palette::TEAL,
        );
        let pitch = TAU / TEETH[0] as f64;
        for i in 0..TEETH[0] {
            let a = PI + pitch * i as f64;
            let radii = [2.0 * e - 0.002, 2.0 * e + 0.0016];
            tooth(
                canvas,
                hub,
                a,
                radii,
                0.30 * pitch,
                [-0.02, -0.001],
                palette::TEAL,
            );
        }
        round(canvas, hub, 1.25 * e, [-0.02, 0.003], palette::STEEL);
        round(
            canvas,
            polar(hub, 0.8 * e, angle),
            0.0035,
            [0.0, 0.005],
            palette::VIOLET,
        );
    }

    fn plugs(&self, canvas: &mut Canvas) {
        let firing = self.state.chambers.iter().any(|c| {
            let since = c.lit().map_or(-1.0, |lit| c.angle - lit);
            (0.0..18.0_f64.to_radians()).contains(&since)
        });
        for t in PLUGS {
            let p = ROTARY.housing(t);
            let out = |d: f64| polar(p, d, 0.8 * t);
            let z = 0.002;
            canvas.rod(
                at(out(0.001), z),
                at(out(0.012), z),
                0.0045 * SCALE,
                32,
                palette::STEEL,
            );
            canvas.rod(
                at(out(0.012), z),
                at(out(0.034), z),
                0.0035 * SCALE,
                32,
                Color32::WHITE,
            );
            canvas.rod(
                at(out(0.034), z),
                at(out(0.040), z),
                0.0022 * SCALE,
                24,
                palette::GRAPHITE,
            );
            if firing {
                canvas.spark(at(out(-0.002), 0.0), 0.007 * SCALE, Color32::WHITE);
            }
        }
    }

    fn plot(&self) -> Panel {
        let mut sheet = Sheet::default();
        // The power has nothing to show before the speed-up.
        let quick = self.pace.quick();
        let area = Area(92, 60, 790, if quick { 480 } else { 800 });
        let axes = Axes {
            x: (-540.0, 540.0),
            y: (0.0, 60.0),
            x_ticks: &[-540.0, -270.0, 0.0, 270.0, 540.0],
            y_ticks: &[0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        };
        let map = sheet.axes(area, &axes);
        let slow = self.pace.factor() > 6.0;
        for (trace, colour) in self.traces.iter().zip(COLOURS) {
            let units = |p: &[f64; 2]| (p[0].to_degrees(), p[1] * 1e-5);
            let split = trace.iter().position(|p| *p == trace[0]).map_or(0, |_| {
                let falls = |i: &usize| trace[*i][0] < trace[*i - 1][0];
                (1..trace.len()).find(falls).unwrap_or(0)
            });
            for part in [&trace[..split], &trace[split..]] {
                sheet.curve(area, &map, part.iter().map(units), 3.0, colour);
            }
            if let Some(last) = trace.last().filter(|_| slow) {
                let p = map(units(last).0, units(last).1);
                sheet.line(area, p, p, 16.0, colour);
            }
        }
        for (k, name) in ["intake", "compression", "power", "exhaust"]
            .iter()
            .enumerate()
        {
            let x = map(-525.0 + 270.0 * k as f64, 0.0).0;
            sheet.text(x as usize, 70, *name, tone::INK);
        }
        sheet.text(92, 26, "pressure, bar", tone::INK);
        sheet.text(
            480,
            area.1 + area.3 + 34,
            "shaft angle of each chamber, degrees",
            tone::INK,
        );
        if quick {
            let below = Area(92, 652, 790, 200);
            let ticks = [0.0, 25.0, 50.0, 75.0, 100.0];
            self.power.draw(&mut sheet, below, &ticks);
        }
        sheet.into_panel("Pressure in the three chambers")
    }
}

impl Scene for EngineRotary {
    fn step(&mut self, dt: f64) -> Result<()> {
        let speed = self.speed;
        let (traces, work) = (&mut self.traces, &mut self.torque_work);
        let (ignitions, was) = (&mut self.ignitions, &mut self.lit);
        let sound = &mut self.sound;
        let (engine, outside) = (&self.engine, self.engine.ambient.pressure);
        let step = engine.advance_with(
            &mut self.state,
            Controls::throttle(1.0),
            speed,
            dt,
            |s, h| {
                let pipes = s.tail_flow.iter().map(|f| (*f, [0.5; 2]));
                sound.push(h, speed / TAU, pipes);
                for (i, c) in s.chambers.iter().enumerate() {
                    let p = c.gas.pressure();
                    *work += (p - outside) * engine.mechanism.swept(i, s.angle)[1] * speed * h;
                    traces[i].push([c.angle, p]);
                    let lit = c.lit().is_some();
                    *ignitions += usize::from(lit && !was[i]);
                    was[i] = lit;
                }
            },
        );
        self.speed += dt * (step.torque - self.brake * speed * speed) / step.inertia;
        self.time += dt;
        self.pace.advance(dt);
        if self.pace.quick() {
            let torque = self.brake * self.speed * self.speed;
            self.power.push(self.time, torque, self.speed);
        }
        let keep = (3.0 * TAU / engine.resolution) as usize;
        for trace in traces {
            let extra = trace.len().saturating_sub(keep);
            trace.drain(..extra);
        }
        for (i, c) in self.state.chambers.iter().enumerate() {
            let drawn = (chamber_area(c.angle) - chamber_area(0.0)) * ROTARY.width;
            let used = engine.mechanism.swept(i, self.state.angle)[0];
            let gap = (drawn - used).abs() / ROTARY.displacement();
            self.volume_gap = self.volume_gap.max(gap);
        }
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        self.pace.factor()
    }

    fn moments(&self) -> usize {
        self.pace.moments(self.speed)
    }

    fn afterglow(&self) -> f64 {
        self.pace.afterglow()
    }

    fn sound(&self, frames: &[f64]) -> Vec<[f32; 2]> {
        sound::loud(self.sound.film(frames))
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        canvas.hero(|canvas| {
            self.housing(canvas);
            self.intake(canvas);
            self.gas(canvas);
            self.rotor(canvas);
            self.plugs(canvas);
            for x in [-0.055, 0.055] {
                let foot = CENTRE + Vec3::new(x, -0.132, 0.5 * DEPTH) * SCALE;
                let half = Vec3::new(0.012, 0.015, -0.5 * DEPTH) * SCALE;
                canvas.cuboid(Transform::from_translation(foot), half, palette::GRAPHITE);
            }
        });
        canvas.panel_with(|| self.plot());
        let torque = self.brake * self.speed * self.speed;
        canvas.reserve(["9.4 times slower"]);
        canvas.text(self.pace.words());
        canvas.text(format!("shaft {:4.0} turns/min", self.speed * 60.0 / TAU));
        canvas.text(format!(
            "brake {torque:2.0} N m, {:2.0} kW",
            1e-3 * torque * self.speed
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.state.stored().is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let t = &self.state.tally;
        let turns = (self.state.angle - self.start) / TAU;
        let energy = t.fuel + t.intake - t.exhaust - t.leak - t.wall - t.pipe_wall - t.work;
        let mass = t.intake_mass + t.fuel_mass - t.exhaust_mass - t.leak_mass;
        let sizes = [-1.5 * PI, 0.0].map(|a| self.engine.mechanism.swept(0, a)[0]);
        let clearance = self.engine.clearance();
        let ratio = (sizes[0] + clearance) / (sizes[1] + clearance);
        vec![
            Check::at_most(
                "firing in the sound / turns of the shaft",
                self.sound.off_beat(self.sound.time(), 0.5, 1.0),
                1.0,
                "%",
            ),
            Check::at_most(
                "chamber volume / drawn outline",
                100.0 * self.volume_gap,
                0.2,
                "%",
            ),
            Check::at_most(
                "displacement / published 662.5 cm3",
                100.0 * (1e6 * (sizes[0] - sizes[1]) / 662.5 - 1.0).abs(),
                0.5,
                "%",
            ),
            Check::at_most(
                "compression ratio / 9.4",
                (ratio / 9.4 - 1.0).abs(),
                1e-9,
                "",
            ),
            Check::at_most(
                "power strokes - shaft turns",
                (self.ignitions as f64 - turns).abs(),
                1.0,
                "",
            ),
            Check::at_most(
                "torque over the turn / work of the gas",
                100.0 * (self.torque_work / t.work - 1.0).abs(),
                0.1,
                "%",
            ),
            Check::at_most(
                "energy balance",
                100.0 * ((energy - (self.state.stored() - self.begun[0])) / t.fuel).abs(),
                0.1,
                "%",
            ),
            Check::at_most(
                "mass balance",
                100.0 * ((mass - (self.state.held() - self.begun[1])) / t.intake_mass).abs(),
                0.1,
                "%",
            ),
            Check::at_least("fuel use", self.steady.consumption(), 240.0, "g/kWh"),
            Check::at_most("fuel use", self.steady.consumption(), 340.0, "g/kWh"),
        ]
    }
}
