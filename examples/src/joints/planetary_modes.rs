use super::gears::{
    Shaft, Spur, Toothed, band, disc, drive, ease, effort, external, internal, prism, spokes, teeth,
};
use crate::harness::prelude::*;
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "planetary_modes",
    about: "The same gears three times, started one after the other. The grey part is held.",
    look_for: "the grey part is clamped in each set: with the ring held the carrier turns 4 times slower than the motor, with the carrier held the ring turns 3 times slower and backwards, with the sun held the carrier turns 1.33 times slower.",
    view: View::Orbit {
        start: camera([0.0, 0.62, 0.0], 3.0, -0.22, 0.12),
        rate: 0.018,
    },
    seconds: 30.0,
    limits: Limits {
        budget: 600.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const CUT: Spur = Spur {
    module: 0.02,
    pressure: 25.0 * PI / 180.0,
    slack: 0.0004,
    face: 0.03,
    steps: [8, 3],
};
const SUN: usize = 12;
const PLANET: usize = 12;
const RING: usize = 36;
const PLANETS: usize = 3;
const HEIGHT: f64 = 0.62;
/// Distance between the axes of two sets (m).
const APART: f64 = 1.0;
/// Speed of every motor (rad/s), its gain (N m s/rad) and its torque limit (N m).
const SPEED: f64 = 1.25;
const GAIN: f64 = 2000.0;
const MOTOR_LIMIT: f64 = 80.0;
/// Gain of the clamp on the held part (N m s/rad).
const CLAMP: f64 = 1.0e6;
/// Braking torque on the part that comes out (N m).
const LOAD: f64 = 30.0;
const RAMP: f64 = 1.5;
/// Measured stretch after the start of a set (s).
const WINDOW: [f64; 2] = [2.5, 21.9];
const SUBSTEPS: usize = 16;
/// Video frames the shown values are averaged over: half a second.
const SHOWN: usize = 15;

const SUNS: usize = 0;
const CARRIER: usize = 1;
const RINGS: usize = 2;

/// Which part of a set the motor turns, which one comes out and which one is held.
struct Mode {
    name: &'static str,
    turned: usize,
    out: usize,
    held: usize,
    /// Time the motor starts (s).
    start: f64,
}

const MODES: [Mode; 3] = [
    Mode {
        name: "ring held",
        turned: SUNS,
        out: CARRIER,
        held: RINGS,
        start: 0.0,
    },
    Mode {
        name: "carrier held",
        turned: SUNS,
        out: RINGS,
        held: CARRIER,
        start: 4.0,
    },
    Mode {
        name: "sun held",
        turned: RINGS,
        out: CARRIER,
        held: SUNS,
        start: 8.0,
    },
];

/// Factors of the speeds of sun, carrier and ring in `S s + R r - (S + R) c = 0`; the torques
/// on the three parts are in the same proportion.
const TIE: [f64; 3] = [SUN as f64, -((SUN + RING) as f64), RING as f64];

impl Mode {
    /// Turns of the motor for one turn of the part that comes out; negative when it turns
    /// backwards.
    fn ratio(&self) -> f64 {
        -TIE[self.out] / TIE[self.turned]
    }

    /// Torque on the sun (N m).
    fn on_sun(&self) -> f64 {
        LOAD * (TIE[SUNS] / TIE[self.out]).abs()
    }

    /// Turns of the motor, and of the part that comes out, over the measured stretch (rad).
    fn turns(&self) -> [f64; 2] {
        let motor = SPEED * (WINDOW[1] - WINDOW[0]);
        [motor, motor / self.ratio().abs()]
    }

    /// Teeth that pass each mesh of one planet while the motor turns by `motor`.
    fn passed(&self, motor: f64) -> f64 {
        let mut speeds = [0.0; 3];
        speeds[self.turned] = motor;
        speeds[self.out] = motor / self.ratio();
        (speeds[SUNS] - speeds[CARRIER]).abs() * SUN as f64 / TAU
    }

    /// Largest departure of `S s + R r - (S + R) c` from zero, in turns of one tooth (rad).
    fn slack(&self) -> f64 {
        let on_sun = CUT.lag(external(SUN), external(PLANET), self.on_sun());
        let on_ring = CUT.lag(
            internal(RING),
            external(PLANET),
            self.on_sun() * TIE[2] / TIE[0],
        );
        SUN as f64 * on_sun + RING as f64 * on_ring
    }

    fn speed_limit(&self) -> f64 {
        2.0 * self.slack() / TIE[self.out].abs() / self.turns()[1]
    }

    /// Largest relative error of the torque ratio: ripple of both meshes left in the mean, and
    /// what passing teeth can lose.
    fn torque_limit(&self) -> f64 {
        let motor = self.turns()[0];
        let passed = self.passed(motor);
        let ripple = CUT.ripple(external(SUN), external(PLANET))
            + CUT.ripple(internal(RING), external(PLANET));
        let load = |gear: Toothed, torque: f64| CUT.passing_loss(gear, torque) / PLANETS as f64;
        let lost = passed
            * (load(external(SUN), self.on_sun())
                + load(internal(RING), self.on_sun() * TIE[2] / TIE[0]));
        let work = LOAD * self.turns()[1];
        self.speed_limit() + ripple / passed + lost / work
    }
}

struct Part {
    body: BodyHandle,
    parts: Vec<Vec<Vec3>>,
    color: Color32,
}

#[derive(Clone, Copy, Default)]
struct Totals {
    angle: [f64; 3],
    /// Torque times time on sun, carrier and ring from outside.
    pushed: [f64; 3],
}

/// One planetary set.
struct Set {
    centre: Vec3,
    /// Sun, carrier and ring, their joints to the ground, and the planets.
    shafts: [Shaft; 3],
    joints: [JointHandle; 3],
    planets: Vec<BodyHandle>,
    totals: Totals,
    window: Option<[Totals; 2]>,
    /// Largest departure of the teeth from their count (rad).
    off: f64,
    /// Time and totals at the last video frames.
    recent: VecDeque<(f64, Totals)>,
}

struct PlanetaryModes {
    world: RigidWorld,
    parts: Vec<Part>,
    sets: Vec<Set>,
    time: f64,
}

/// Colours of sun, carrier and ring.
const COLOURS: [Color32; 3] = [palette::CORAL, palette::VIOLET, palette::SKY];
const HELD: Color32 = palette::STEEL;

impl Mode {
    fn colour(&self, part: usize) -> Color32 {
        if part == self.held {
            HELD
        } else {
            COLOURS[part]
        }
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let mut parts = Vec::new();
    let mut sets = Vec::new();
    for (k, mode) in MODES.iter().enumerate() {
        let centre = Vec3::new((k as f64 - 1.0) * APART, HEIGHT, 0.0);
        let mut gear = |world: &mut RigidWorld,
                        at: Vec3,
                        gear: Toothed,
                        phase: f64,
                        color: Color32|
         -> Result<BodyHandle> {
            let r = CUT.pitch(gear.teeth);
            let (mass, inertia) = if gear.internal {
                let (m, _) = disc(r, 2.0 * CUT.face);
                let axial = 0.4 * m * r * r;
                (0.4 * m, Vec3::new(0.6 * axial, 0.6 * axial, axial))
            } else {
                disc(r, 2.0 * CUT.face)
            };
            let body = rigid::body(world, Transform::from_translation(at), mass, inertia)?;
            let prisms = CUT.prisms(gear.teeth, phase, 0.0, gear.internal);
            teeth(world, body, &prisms, 1 << k)?;
            parts.push(Part {
                body,
                parts: prisms,
                color,
            });
            Ok(body)
        };
        let sun = gear(&mut world, centre, external(SUN), 0.0, mode.colour(SUNS))?;
        let ring = gear(&mut world, centre, internal(RING), 0.0, mode.colour(RINGS))?;
        let carrier = rigid::body(
            &mut world,
            Transform::from_translation(centre),
            2.0,
            Vec3::new(0.02, 0.02, 0.04),
        )?;
        let mut joints = Vec::new();
        for body in [sun, carrier, ring] {
            joints.push(rigid::joint(
                &mut world,
                None,
                body,
                JointType::Revolute,
                centre,
                Vec3::Z,
            )?);
        }
        let mut planets = Vec::new();
        for i in 0..PLANETS {
            let angle = TAU * i as f64 / PLANETS as f64;
            let at = centre + Vec3::new(angle.cos(), angle.sin(), 0.0) * CUT.pitch(SUN + PLANET);
            let phase = angle + PI + PI / PLANET as f64;
            let planet = gear(&mut world, at, external(PLANET), phase, palette::LIME)?;
            rigid::joint(
                &mut world,
                Some(carrier),
                planet,
                JointType::Revolute,
                at,
                Vec3::Z,
            )?;
            planets.push(planet);
        }
        let shaft = |body: BodyHandle| Shaft::new(&world, body, Vec3::Z);
        sets.push(Set {
            centre,
            shafts: [shaft(sun)?, shaft(carrier)?, shaft(ring)?],
            joints: [joints[0], joints[1], joints[2]],
            planets,
            totals: Totals::default(),
            window: None,
            off: 0.0,
            recent: VecDeque::from([(0.0, Totals::default())]),
        });
    }
    Ok(Box::new(PlanetaryModes {
        world,
        parts,
        sets,
        time: 0.0,
    }))
}

impl Scene for PlanetaryModes {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            for (set, mode) in self.sets.iter().zip(&MODES) {
                let rise = ease(self.time + h - mode.start, [0.0, RAMP]);
                let world = &mut self.world;
                let motor = [GAIN, MOTOR_LIMIT];
                drive(world, set.joints[mode.turned], SPEED * rise, motor)?;
                drive(world, set.joints[mode.out], 0.0, [GAIN, LOAD * rise])?;
                drive(world, set.joints[mode.held], 0.0, [CLAMP, f64::INFINITY])?;
            }
            self.world.step(h)?;
            self.time += h;
            for (set, mode) in self.sets.iter_mut().zip(&MODES) {
                for i in 0..3 {
                    set.shafts[i].follow(&self.world)?;
                    set.totals.angle[i] = set.shafts[i].angle;
                    set.totals.pushed[i] += effort(&self.world, set.joints[i])? * h;
                }
                let off: f64 = (0..3).map(|i| TIE[i] * set.totals.angle[i]).sum();
                set.off = set.off.max(off.abs());
                if (WINDOW[0]..=WINDOW[1]).contains(&(self.time - mode.start)) {
                    let first = set.window.map_or(set.totals, |w| w[0]);
                    set.window = Some([first, set.totals]);
                }
            }
        }
        for set in &mut self.sets {
            set.recent.push_back((self.time, set.totals));
            if set.recent.len() > SHOWN + 1 {
                set.recent.pop_front();
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for part in &self.parts {
            let at = self.pose(part.body);
            let gear = part.parts.len()
                / if part.parts.len() > PLANET {
                    RING
                } else {
                    PLANET
                };
            for (k, points) in part.parts.iter().enumerate() {
                let color = if k < gear { palette::IVORY } else { part.color };
                prism(canvas, at, points, color);
            }
        }
        for (set, mode) in self.sets.iter().zip(&MODES) {
            self.draw_set(canvas, set, mode);
        }
        for (set, mode) in self.sets.iter().zip(&MODES) {
            let (from, before) = set.recent[0];
            let span = (self.time - from).max(f64::MIN_POSITIVE);
            let rpm = |i: usize| (set.totals.angle[i] - before.angle[i]) / span * 60.0 / TAU;
            let torque = |i: usize| ((set.totals.pushed[i] - before.pushed[i]) / span).abs();
            let ratio = if self.time < mode.start + RAMP {
                "-".into()
            } else {
                format!("{:.2}", rpm(mode.turned) / rpm(mode.out))
            };
            canvas.text(format!(
                "{:<12} in {:5.1} rpm {:4.1} Nm   out {:5.1} rpm {:4.1} Nm   in / out {ratio:>5}",
                mode.name,
                rpm(mode.turned),
                torque(mode.turned),
                rpm(mode.out),
                torque(mode.out),
            ));
        }
        canvas.text("average over 0.5 s");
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
        for (set, mode) in self.sets.iter().zip(&MODES) {
            let [a, b] = set.window.unwrap_or([Totals::default(); 2]);
            let turned = |i: usize| b.angle[i] - a.angle[i];
            let pushed = |i: usize| b.pushed[i] - a.pushed[i];
            let (name, ratio) = (mode.name, mode.ratio());
            checks.push(Check::within(
                format!("{name}: in / out speed off {ratio:+.3}"),
                100.0 * (turned(mode.turned) / turned(mode.out) / ratio - 1.0),
                100.0 * mode.speed_limit(),
                "%",
            ));
            checks.push(Check::within(
                format!("{name}: out / in torque off {:+.3}", -ratio),
                100.0 * (pushed(mode.out) / pushed(mode.turned) / -ratio - 1.0),
                100.0 * mode.torque_limit(),
                "%",
            ));
            let clamp = TIE[mode.held] / TIE[mode.turned];
            checks.push(Check::within(
                format!("{name}: clamp / in torque off {clamp:+.3}"),
                100.0 * (pushed(mode.held) / pushed(mode.turned) / clamp - 1.0),
                100.0 * mode.torque_limit() * (1.0 + (ratio / clamp).abs()),
                "%",
            ));
            checks.push(Check::at_most(
                format!("{name}: gears off their teeth"),
                set.off / TAU,
                mode.slack() / TAU,
                "teeth",
            ));
        }
        checks
    }
}

const FRAME: Color32 = palette::STEEL;

impl PlanetaryModes {
    fn pose(&self, body: BodyHandle) -> Transform {
        self.world
            .scene
            .body_pose(body)
            .unwrap_or(Transform::IDENTITY)
    }

    fn draw_set(&self, canvas: &mut Canvas, set: &Set, mode: &Mode) {
        let [sun, carrier, ring] = set.shafts.map(|s| self.pose(s.body));
        let root = |n: usize| CUT.pitch(n) - 1.2 * CUT.module;
        let at = |z: f64| set.centre + Vec3::Z * z;
        band(
            canvas,
            sun,
            [0.02, root(SUN)],
            [0.0, CUT.face],
            mode.colour(SUNS),
        );
        let outer = CUT.pitch(RING) + 1.3 * CUT.module;
        band(
            canvas,
            ring,
            [outer - 0.001, outer + 0.045],
            [0.0, CUT.face],
            mode.colour(RINGS),
        );
        // Spider behind the gears that joins the ring to its shaft.
        let ring_color = mode.colour(RINGS);
        band(
            canvas,
            ring,
            [outer - 0.001, outer + 0.045],
            [-0.055, 0.025],
            ring_color,
        );
        let dark = palette::mix(ring_color, palette::GRAPHITE, 0.25);
        spokes(
            canvas,
            ring,
            4,
            [0.05, outer + 0.01],
            [-0.07, 0.022, 0.01],
            [dark, palette::IVORY],
        );
        band(canvas, ring, [0.03, 0.07], [-0.08, 0.02], dark);
        // Carrier plate in front of the planets, one arm marked.
        let front = CUT.face + 0.02;
        let reach = CUT.pitch(SUN + PLANET);
        let color = mode.colour(CARRIER);
        spokes(
            canvas,
            carrier,
            PLANETS,
            [0.03, reach],
            [front, 0.03, 0.01],
            [color, palette::IVORY],
        );
        band(canvas, carrier, [0.0251, 0.055], [front, 0.014], color);
        for &planet in &set.planets {
            let pose = self.pose(planet);
            band(
                canvas,
                pose,
                [0.02, root(PLANET)],
                [0.0, CUT.face],
                palette::LIME,
            );
            let p = pose.position;
            let out = |z: f64| p + Vec3::Z * z;
            canvas.cylinder(out(-0.03), out(front + 0.015), 0.022, color);
        }
        // Shafts, motor behind the set and stand.
        canvas.cylinder(at(-0.24), at(front + 0.03), 0.02, palette::IVORY);
        canvas.cylinder(at(-0.34), at(-0.14), 0.1, mode.colour(mode.turned));
        canvas.cuboid(
            Transform::from_translation(at(-0.24).with_y(0.5 * (HEIGHT - 0.09))),
            Vec3::new(0.05, 0.5 * (HEIGHT - 0.09), 0.05),
            FRAME,
        );
        self.draw_clamp(canvas, set, mode, outer + 0.045);
    }

    /// Dark clamp that holds one part of a set to the floor.
    fn draw_clamp(&self, canvas: &mut Canvas, set: &Set, mode: &Mode, outer: f64) {
        let post = |canvas: &mut Canvas, x: f64, z: f64, top: f64, half: Vec3| {
            canvas.cuboid(
                Transform::from_translation(set.centre + Vec3::new(x, 0.5 * top - HEIGHT, z)),
                Vec3::new(half.x, 0.5 * top, half.z),
                palette::GRAPHITE,
            );
        };
        if mode.held == RINGS {
            for side in [-1.0, 1.0] {
                let x = side * 0.17;
                let low = HEIGHT - (outer * outer - x * x).sqrt();
                post(canvas, x, 0.0, low + 0.03, Vec3::new(0.05, 0.0, 0.045));
            }
        } else {
            let z = CUT.face + 0.065;
            post(canvas, 0.0, z, HEIGHT + 0.05, Vec3::new(0.022, 0.0, 0.012));
            let hub = if mode.held == CARRIER { 0.06 } else { 0.045 };
            let at = |z: f64| set.centre + Vec3::Z * z;
            canvas.cylinder(at(z - 0.03), at(z + 0.016), hub, palette::GRAPHITE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planets_fit_and_share_the_load() {
        assert_eq!(SUN + 2 * PLANET, RING);
        assert_eq!((SUN + RING) % PLANETS, 0);
        assert_eq!(SUN % PLANETS, 0);
    }

    #[test]
    fn ratios_of_the_three_modes() {
        let ratios: Vec<f64> = MODES.iter().map(Mode::ratio).collect();
        for (got, wanted) in ratios.iter().zip([4.0, -3.0, 4.0 / 3.0]) {
            assert!((got - wanted).abs() < 1e-12, "{got} {wanted}");
        }
    }

    #[test]
    fn torques_on_the_three_parts_cancel() {
        assert_eq!(TIE.iter().sum::<f64>(), 0.0);
        for mode in &MODES {
            let mut parts = [mode.turned, mode.out, mode.held];
            parts.sort_unstable();
            assert_eq!(parts, [SUNS, CARRIER, RINGS]);
        }
    }

    #[test]
    fn limits_are_far_below_one_tooth() {
        for mode in &MODES {
            assert!(mode.slack() < 0.25 * TAU, "{}", mode.slack() / TAU);
            assert!(mode.speed_limit() < 0.02 && mode.torque_limit() < 0.05);
        }
        for mode in &MODES {
            assert!(mode.start + WINDOW[1] < SPEC.seconds);
        }
        assert!(SPEED / 30.0 * RING as f64 / TAU < 0.25);
    }
}
