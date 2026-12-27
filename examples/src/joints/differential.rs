use super::gears::{self, Bevel, Shaft, band, drive, ease, effort, lathe, prism, spokes, teeth};
use crate::harness::prelude::*;
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "differential",
    about: "Hold one wheel and the other turns twice as fast. The gears touch only at their teeth.",
    look_for: "with equal brakes the green planets ride around without spinning; brake one wheel harder and they roll, so the other speeds up; hold one wheel and the other turns twice as fast as the housing; clamp the planets and both wheels turn alike.",
    view: View::Orbit {
        start: camera([0.0, 0.72, 0.0], 2.75, 0.42, 0.24),
        rate: 0.008,
    },
    seconds: 25.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const PRESSURE: f64 = 25.0 * PI / 180.0;
/// Arc taken off each flank at the outer pitch circle (m).
const SLACK: f64 = 0.0006;
const PLANET: usize = 10;
const SIDE: usize = 16;
const PINION: usize = 12;
const CROWN: usize = 36;
const PLANETS: usize = 2;
/// Cone distances of the inner and outer ends of the two sets of teeth (m).
const INSIDE: [f64; 2] = [0.2, 0.3];
const DRIVE: [f64; 2] = [0.42, 0.56];
const CENTRE: Vec3 = Vec3::new(0.0, 0.95, 0.0);
/// Direction the housing and both wheels turn about, and the motor.
const AXLE: Vec3 = Vec3::NEG_X;
const UPRIGHT: Vec3 = Vec3::Y;
/// Speed of the housing (rad/s).
const SPEED: f64 = 0.19 * TAU;
const RAMP: f64 = 1.5;
/// Gain (N m s/rad) and torque limit (N m) of the motor.
const DRIVE_GAIN: f64 = 2000.0;
const MOTOR_LIMIT: f64 = 80.0;
/// Brake gains (N m s/rad): a wheel is braked with its gain times its speed.
const EVEN: f64 = 30.0;
const HARD: f64 = 90.0;
const HELD: f64 = 1.0e5;
/// Gain of the closed clamps on the planet pins (N m s/rad), and while they close (s).
const CLAMP: f64 = 1.0e5;
const CLOSING: [f64; 2] = [20.3, 21.0];
/// Wheels at the ends of the two shafts: distance from the centre, radius, half width, mass.
const WHEEL: f64 = 0.68;
const WHEEL_RADIUS: f64 = 0.3;
const WHEEL_HALF: f64 = 0.035;
const WHEEL_MASS: f64 = 8.0;
const SUBSTEPS: usize = 16;
/// Video frames the shown speeds, torques and power are averaged over: half a second.
const SHOWN: usize = 15;

struct Phase {
    name: &'static str,
    /// Gain of the right wheel's brake, reached during `easing`.
    brake: f64,
    easing: [f64; 2],
    /// Stretch over which speeds and torques are measured.
    window: [f64; 2],
    clamped: bool,
}

const PHASES: [Phase; 4] = [
    Phase {
        name: "same brake on both wheels",
        brake: EVEN,
        easing: [0.0, 0.1],
        window: [2.0, 6.0],
        clamped: false,
    },
    Phase {
        name: "right wheel braked harder",
        brake: HARD,
        easing: [6.0, 7.5],
        window: [8.0, 12.0],
        clamped: false,
    },
    Phase {
        name: "right wheel held",
        brake: HELD,
        easing: [12.0, 14.0],
        window: [14.5, 19.0],
        clamped: false,
    },
    Phase {
        name: "locked, both turn alike",
        brake: HARD,
        easing: [19.0, 20.3],
        window: [21.5, 24.9],
        clamped: true,
    },
];

fn right_brake(time: f64) -> f64 {
    let mut gain = EVEN;
    for phase in &PHASES {
        gain *= (phase.brake / gain).powf(ease(time, phase.easing));
    }
    gain
}

fn clamp_gain(time: f64) -> f64 {
    let s = ease(time, CLOSING);
    if s > 0.0 { CLAMP.powf(s) } else { 0.0 }
}

impl Phase {
    /// Share of twice the housing's speed that goes to the left wheel.
    fn share(&self) -> f64 {
        if self.clamped {
            0.5
        } else {
            self.brake / (EVEN + self.brake)
        }
    }

    fn seconds(&self) -> f64 {
        self.window[1] - self.window[0]
    }

    /// Torque on the left and right wheel (N m).
    fn torque(&self) -> [f64; 2] {
        let left = 2.0 * SPEED * self.share();
        [EVEN * left, self.brake * (2.0 * SPEED - left)]
    }
}

/// Tooth forms of the planets, side gears, motor pinion and crown gear.
struct Forms {
    planet: Bevel,
    side: Bevel,
    pinion: Bevel,
    crown: Bevel,
}

fn forms() -> Forms {
    let [planet, side] = Bevel::pair([PLANET, SIDE], INSIDE, PRESSURE, SLACK);
    let [pinion, crown] = Bevel::pair([PINION, CROWN], DRIVE, PRESSURE, SLACK);
    Forms {
        planet,
        side,
        pinion,
        crown,
    }
}

impl Forms {
    /// Largest torque one planet takes from one wheel in any phase (N m).
    fn planet_load(&self) -> f64 {
        let loads = PHASES.iter().flat_map(Phase::torque);
        loads.fold(0.0, f64::max) / PLANETS as f64
    }

    /// Largest angle the wheels' mean can stand off the housing, doubled (rad).
    fn sum_lag(&self) -> f64 {
        2.0 * self.side.lag(&self.planet, self.planet_load())
    }

    /// Largest angle the crown gear can stand off the motor (rad).
    fn crown_lag(&self) -> f64 {
        let loads = PHASES.iter().map(|p| p.torque().iter().sum::<f64>());
        self.crown.lag(&self.pinion, loads.fold(0.0, f64::max))
    }

    /// Largest relative difference of the two wheels' mean torques over a phase: one ripple
    /// at each side gear, of which only a part of one tooth's passing is left in the mean.
    fn unequal(&self, phase: &Phase) -> f64 {
        let rolled = (2.0 * phase.share() - 1.0).abs() * SPEED * phase.seconds();
        let passed = (rolled * SIDE as f64 / TAU).max(1.0);
        2.0 * self.side.ripple(&self.planet) / passed
    }

    /// Largest relative error of the left wheel's turns over a phase.
    fn speed_limit(&self, phase: &Phase) -> f64 {
        let housing = SPEED * phase.seconds();
        if phase.clamped {
            let [left, right] = phase.torque();
            let on_pin = 0.5 * (right - left) / PLANETS as f64 * PLANET as f64 / SIDE as f64;
            let slip = on_pin / CLAMP * phase.seconds() * PLANET as f64 / SIDE as f64;
            (2.0 * self.sum_lag() + slip) / housing
        } else {
            self.unequal(phase) * (1.0 - phase.share()) + self.sum_lag() / housing
        }
    }
}

/// A gear on its body, for drawing.
struct Gear {
    body: BodyHandle,
    parts: Vec<Vec<Vec3>>,
    color: Color32,
}

/// Everything summed since the start.
#[derive(Clone, Copy, Default)]
struct Totals {
    /// Angles of the motor, housing, left and right wheel.
    angle: [f64; 4],
    /// Braking torque times time on the left and right wheel.
    braked: [f64; 2],
    planet: f64,
}

struct Differential {
    world: RigidWorld,
    forms: Forms,
    gears: Vec<Gear>,
    shafts: [Shaft; 4],
    planets: Vec<BodyHandle>,
    motor: JointHandle,
    brakes: [JointHandle; 2],
    pins: Vec<JointHandle>,
    time: f64,
    totals: Totals,
    windows: [Option<[Totals; 2]>; 4],
    sum_error: f64,
    crown_error: f64,
    start_energy: f64,
    work_in: f64,
    work_out: f64,
    passing: f64,
    /// Time, totals and work of the motor at the last video frames.
    recent: VecDeque<(f64, Totals, f64)>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let forms = forms();
    let mut gears = Vec::new();
    let mut gear = |world: &mut RigidWorld,
                    form: &Bevel,
                    axis: Vec3,
                    toward: Option<Vec3>,
                    extra: f64,
                    group: u32,
                    color: Color32|
     -> Result<BodyHandle> {
        let (mass, mut inertia) = form.weight();
        let spin = 0.5 * extra * WHEEL_RADIUS * WHEEL_RADIUS;
        inertia += Vec3::new(0.5, 0.5, 1.0) * spin;
        let pose = Transform::new(CENTRE + axis * form.centre(), gears::along(axis));
        let body = rigid::body(world, pose, mass + extra, inertia)?;
        let phase = match toward {
            Some(mate) => gears::phase(form.teeth, axis, mate, true),
            None => gears::phase(form.teeth, axis, Vec3::X, false),
        };
        let parts = form.prisms(phase, Transform::from_translation(-Vec3::Z * form.centre()));
        teeth(world, body, &parts, group)?;
        gears.push(Gear { body, parts, color });
        Ok(body)
    };
    let left = gear(
        &mut world,
        &forms.side,
        Vec3::NEG_X,
        Some(Vec3::Z),
        WHEEL_MASS,
        1,
        palette::TEAL,
    )?;
    let right = gear(
        &mut world,
        &forms.side,
        Vec3::X,
        Some(Vec3::Z),
        WHEEL_MASS,
        1,
        palette::VIOLET,
    )?;
    let pinion = gear(
        &mut world,
        &forms.pinion,
        Vec3::NEG_Y,
        Some(Vec3::NEG_X),
        2.0,
        2,
        palette::CORAL,
    )?;
    let mut planets = Vec::new();
    for k in 0..PLANETS {
        let axis = Vec3::Z * if k == 0 { 1.0 } else { -1.0 };
        planets.push(gear(
            &mut world,
            &forms.planet,
            axis,
            None,
            0.0,
            1,
            palette::LIME,
        )?);
    }
    let (mass, inertia) = forms.crown.weight();
    let housing = rigid::body(
        &mut world,
        Transform::new(CENTRE, gears::along(Vec3::NEG_X)),
        mass,
        inertia,
    )?;
    let phase = gears::phase(CROWN, Vec3::NEG_X, Vec3::NEG_Y, false);
    let parts = forms.crown.prisms(phase, Transform::IDENTITY);
    teeth(&mut world, housing, &parts, 2)?;
    gears.push(Gear {
        body: housing,
        parts,
        color: palette::AMBER,
    });
    let mut hinge = |parent: Option<BodyHandle>, body: BodyHandle, axis: Vec3| {
        rigid::joint(&mut world, parent, body, JointType::Revolute, CENTRE, axis)
    };
    hinge(None, housing, AXLE)?;
    let brakes = [hinge(None, left, AXLE)?, hinge(None, right, AXLE)?];
    let motor = hinge(None, pinion, UPRIGHT)?;
    let pins = [
        hinge(Some(housing), planets[0], Vec3::Z)?,
        hinge(Some(housing), planets[1], Vec3::NEG_Z)?,
    ];
    let shafts = [
        Shaft::new(&world, pinion, UPRIGHT)?,
        Shaft::new(&world, housing, AXLE)?,
        Shaft::new(&world, left, AXLE)?,
        Shaft::new(&world, right, AXLE)?,
    ];
    let mut scene = Differential {
        world,
        forms,
        gears,
        shafts,
        planets,
        motor,
        brakes,
        pins: pins.to_vec(),
        time: 0.0,
        totals: Totals::default(),
        windows: [None; 4],
        sum_error: 0.0,
        crown_error: 0.0,
        start_energy: 0.0,
        work_in: 0.0,
        work_out: 0.0,
        passing: 0.0,
        recent: VecDeque::from([(0.0, Totals::default(), 0.0)]),
    };
    scene.start_energy = scene.energy()?;
    Ok(Box::new(scene))
}

impl Differential {
    fn energy(&self) -> Result<f64> {
        let bodies: Vec<_> = self.gears.iter().map(|g| g.body).collect();
        rigid::energy(&self.world, &bodies)
    }

    /// Rotation of planet `k` as seen from the housing.
    fn seated(&self, k: usize) -> Quat {
        self.pose(self.shafts[1].body).rotation.inverse() * self.pose(self.planets[k]).rotation
    }

    /// One world step with all sums and extremes over it.
    fn advance(&mut self, h: f64) -> Result<()> {
        let before = [self.seated(0), self.seated(1)];
        self.world.step(h)?;
        self.time += h;
        let mut turned = [0.0; 4];
        for (turn, shaft) in turned.iter_mut().zip(&mut self.shafts) {
            *turn = shaft.follow(&self.world)?;
        }
        let push = effort(&self.world, self.motor)?;
        let brake = [
            effort(&self.world, self.brakes[0])?,
            effort(&self.world, self.brakes[1])?,
        ];
        self.work_in += push * turned[0];
        self.work_out -= brake[0] * turned[2] + brake[1] * turned[3];
        for k in 0..PLANETS {
            let turn = before[k].inverse() * self.seated(k);
            let rolled = 2.0 * (turn.z / turn.w).atan();
            self.work_out -= effort(&self.world, self.pins[k])? * rolled;
            if k == 0 {
                self.totals.planet += rolled;
            }
        }
        for side in 0..2 {
            self.totals.braked[side] -= brake[side] * h;
            let load = brake[side] / PLANETS as f64;
            let passed = (turned[2 + side] - turned[1]).abs() * (SIDE * PLANETS) as f64 / TAU;
            self.passing += passed * self.forms.side.passing_loss(load);
        }
        self.passing +=
            turned[0].abs() * PINION as f64 / TAU * self.forms.pinion.passing_loss(push);
        self.totals.angle = self.shafts.map(|s| s.angle);
        let [motor, housing, left, right] = self.totals.angle;
        self.sum_error = self.sum_error.max((left + right - 2.0 * housing).abs());
        let geared = motor * PINION as f64 / CROWN as f64;
        self.crown_error = self.crown_error.max((housing - geared).abs());
        for (window, phase) in self.windows.iter_mut().zip(&PHASES) {
            if (phase.window[0]..=phase.window[1]).contains(&self.time) {
                let first = window.map_or(self.totals, |w| w[0]);
                *window = Some([first, self.totals]);
            }
        }
        Ok(())
    }

    /// Turns of the housing and the wheels, mean torques of the wheels and turn of a planet
    /// over a phase.
    fn measured(&self, k: usize) -> Option<([f64; 3], [f64; 2], f64)> {
        let [a, b] = self.windows[k]?;
        let turned = |i: usize| b.angle[i] - a.angle[i];
        let torque = [0, 1].map(|i| (b.braked[i] - a.braked[i]) / PHASES[k].seconds());
        Some((
            [turned(1), turned(2), turned(3)],
            torque,
            b.planet - a.planet,
        ))
    }

    fn phase(&self) -> usize {
        let started = PHASES.iter().rposition(|p| p.easing[0] <= self.time + 1e-9);
        started.unwrap_or(0)
    }
}

impl Scene for Differential {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            let now = self.time + h;
            let speed = SPEED * CROWN as f64 / PINION as f64 * ease(now, [0.0, RAMP]);
            drive(
                &mut self.world,
                self.motor,
                speed,
                [DRIVE_GAIN, MOTOR_LIMIT],
            )?;
            drive(&mut self.world, self.brakes[0], 0.0, [EVEN, f64::INFINITY])?;
            drive(
                &mut self.world,
                self.brakes[1],
                0.0,
                [right_brake(now), f64::INFINITY],
            )?;
            for k in 0..PLANETS {
                drive(
                    &mut self.world,
                    self.pins[k],
                    0.0,
                    [clamp_gain(now), f64::INFINITY],
                )?;
            }
            self.advance(h)?;
        }
        self.recent
            .push_back((self.time, self.totals, self.work_in));
        if self.recent.len() > SHOWN + 1 {
            self.recent.pop_front();
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let pose = |b: BodyHandle| self.world.scene.body_pose(b).unwrap_or(Transform::IDENTITY);
        for gear in &self.gears {
            let at = pose(gear.body);
            for (k, part) in gear.parts.iter().enumerate() {
                let color = if k == 0 { palette::IVORY } else { gear.color };
                prism(canvas, at, part, color);
            }
        }
        self.draw_wheels(canvas);
        self.draw_housing(canvas);
        self.draw_motor(canvas);
        let (from, before, spent) = self.recent[0];
        let span = (self.time - from).max(f64::MIN_POSITIVE);
        let rate = |k: usize| (self.totals.angle[k] - before.angle[k]) / span;
        let rpm = |k: usize| rate(k) * 60.0 / TAU;
        let power = (self.work_in - spent) / span;
        let k = self.phase();
        canvas.text(format!("{} of 4  {:<26}", k + 1, PHASES[k].name));
        canvas.text(format!("motor   {:5.1} rpm {:5.0} W", rpm(0), power));
        canvas.text(format!(
            "housing {:5.1} rpm      average over 0.5 s",
            rpm(1)
        ));
        let housing = rate(1);
        for (i, name) in ["left ", "right"].iter().enumerate() {
            let share = if housing > 0.1 {
                rate(2 + i) / housing
            } else {
                0.0
            };
            canvas.text(format!(
                "{name}   {:5.1} rpm = {:4.2} x housing {:5.1} Nm",
                rpm(2 + i).abs(),
                share.abs(),
                ((self.totals.braked[i] - before.braked[i]) / span).abs()
            ));
        }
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
        let degrees = |v: f64| v * 360.0 / TAU;
        let mut checks = vec![
            Check::at_most(
                "left + right - 2 housing",
                degrees(self.sum_error),
                degrees(self.forms.sum_lag()),
                "deg",
            ),
            Check::at_most(
                "housing off motor x 12/36",
                degrees(self.crown_error),
                degrees(self.forms.crown_lag()),
                "deg",
            ),
        ];
        for (k, phase) in PHASES.iter().enumerate() {
            let ([housing, left, right], torque, planet) =
                self.measured(k)
                    .unwrap_or(([f64::NAN; 3], [f64::NAN; 2], f64::NAN));
            let wanted = 2.0 * phase.share();
            let rolled = 0.5 * (left - right).abs() * SIDE as f64 / PLANET as f64;
            checks.push(Check::within(
                format!("{}: left / housing off {wanted:.1}", phase.name),
                100.0 * (left / housing / wanted - 1.0),
                100.0 * self.forms.speed_limit(phase),
                "%",
            ));
            let [left, right] = phase.torque();
            let split = if phase.clamped {
                2.0 * self.forms.speed_limit(phase)
            } else {
                self.forms.unequal(phase)
            };
            checks.push(Check::within(
                format!(
                    "{}: torque right / left off {:.0}",
                    phase.name,
                    right / left
                ),
                100.0 * (torque[1] / torque[0] / (right / left) - 1.0),
                100.0 * split,
                "%",
            ));
            checks.push(Check::within(
                format!(
                    "{}: planet's roll off {:.3} turns",
                    phase.name,
                    rolled / TAU
                ),
                (planet.abs() - rolled) / TAU,
                self.forms.sum_lag() * SIDE as f64 / PLANET as f64 / TAU,
                "turns",
            ));
        }
        let stored = self.energy().unwrap_or(f64::NAN) - self.start_energy;
        checks.push(Check::at_most(
            "energy not accounted for",
            (self.work_in - self.work_out - stored).abs(),
            self.passing,
            "J",
        ));
        checks
    }
}

const FRAME: Color32 = palette::STEEL;

impl Differential {
    fn pose(&self, body: BodyHandle) -> Transform {
        self.world
            .scene
            .body_pose(body)
            .unwrap_or(Transform::IDENTITY)
    }

    /// Side gears, their shafts, the wheels at the ends and the brakes that grip them.
    fn draw_wheels(&self, canvas: &mut Canvas) {
        let form = &self.forms.side;
        let gains = [EVEN, right_brake(self.time)];
        for (i, side) in [-1.0, 1.0].into_iter().enumerate() {
            let color = self.gears[i].color;
            let body = self.pose(self.shafts[2 + i].body);
            let gear = body.compose(&Transform::from_translation(-Vec3::Z * form.centre()));
            lathe(canvas, gear, &form.blank(0.03, 0.03), color);
            let out = |x: f64| CENTRE + Vec3::X * (side * x);
            canvas.cylinder(out(0.12), out(WHEEL + 0.06), 0.03, palette::IVORY);
            band(
                canvas,
                gear,
                [WHEEL_RADIUS - 0.05, WHEEL_RADIUS],
                [WHEEL, WHEEL_HALF],
                color,
            );
            band(canvas, gear, [0.03, 0.065], [WHEEL, WHEEL_HALF], color);
            spokes(
                canvas,
                gear,
                5,
                [0.06, WHEEL_RADIUS - 0.045],
                [WHEEL, 0.022, 0.018],
                [color, palette::IVORY],
            );
            let grip = (gains[i] / EVEN).ln() / (HELD / EVEN).ln();
            let gap = 0.028 * (1.0 - grip.sqrt());
            let low = CENTRE.y - WHEEL_RADIUS;
            for face in [-1.0, 1.0] {
                let pad = Vec3::new(face * (WHEEL_HALF + gap + 0.012), 0.0, 0.0);
                canvas.cuboid(
                    Transform::from_translation(out(WHEEL).with_y(low + 0.02) + pad),
                    Vec3::new(0.012, 0.045, 0.07),
                    palette::ROSE,
                );
            }
            canvas.cuboid(
                Transform::from_translation(out(WHEEL).with_y(low - 0.045)),
                Vec3::new(0.1, 0.018, 0.075),
                FRAME,
            );
            canvas.cuboid(
                Transform::from_translation(out(WHEEL).with_y(0.5 * (low - 0.06))),
                Vec3::new(0.03, 0.5 * (low - 0.06), 0.03),
                FRAME,
            );
            let bearing = if side < 0.0 { 0.42 } else { 0.46 };
            let foot = out(bearing).with_y(0.0);
            canvas.cylinder(foot, foot.with_y(CENTRE.y - 0.03), 0.022, FRAME);
            canvas.cylinder(out(bearing - 0.03), out(bearing + 0.03), 0.055, FRAME);
        }
    }

    /// Crown wheel, the two arms that carry the planets' pin, the planets and their clamps.
    fn draw_housing(&self, canvas: &mut Canvas) {
        let housing = self.pose(self.shafts[1].body);
        let form = &self.forms.crown;
        let [near, far] = DRIVE.map(|r| r * form.root().cos());
        let inner = DRIVE[0] * form.root().sin();
        lathe(
            canvas,
            housing,
            &form.blank(inner - 0.012, far - near + 0.025),
            palette::AMBER,
        );
        let dark = palette::mix(palette::AMBER, palette::GRAPHITE, 0.25);
        let plane = far + 0.005;
        spokes(
            canvas,
            housing,
            6,
            [0.05, inner + 0.01],
            [plane, 0.028, 0.014],
            [dark, dark],
        );
        band(canvas, housing, [0.032, 0.075], [plane, 0.03], dark);
        let form = &self.forms.planet;
        let closed = ease(self.time, CLOSING);
        for (k, &planet) in self.planets.iter().enumerate() {
            let body = self.pose(planet);
            let gear = body.compose(&Transform::from_translation(-Vec3::Z * form.centre()));
            lathe(canvas, gear, &form.blank(0.02, 0.05), palette::LIME);
            band(
                canvas,
                gear,
                [0.012, 0.075],
                [0.3, 0.008],
                palette::GRAPHITE,
            );
            let side = if k == 0 { 1.0 } else { -1.0 };
            // Frame with z out along the pin and y along the axle.
            let arm = Transform::new(housing.position, pin_frame(housing, side));
            let at = |v: Vec3| arm.compose(&Transform::from_translation(v));
            canvas.cylinder(
                at(Vec3::ZERO).position,
                at(Vec3::Z * 0.375).position,
                0.018,
                palette::IVORY,
            );
            canvas.cuboid(
                at(Vec3::new(0.0, 0.085, 0.358)),
                Vec3::new(0.045, 0.125, 0.012),
                dark,
            );
            canvas.cuboid(
                at(Vec3::new(0.0, 0.205, 0.378)),
                Vec3::new(0.045, 0.022, 0.03),
                dark,
            );
            for jaw in [-1.0, 1.0] {
                canvas.cuboid(
                    at(Vec3::new(jaw * (0.112 - 0.024 * closed), 0.0, 0.308)),
                    Vec3::new(0.012, 0.03, 0.03),
                    palette::ROSE,
                );
                canvas.cuboid(
                    at(Vec3::new(jaw * 0.08, 0.0, 0.352)),
                    Vec3::new(0.05, 0.02, 0.008),
                    dark,
                );
            }
        }
    }

    /// Motor on the floor, its shaft and its pinion.
    fn draw_motor(&self, canvas: &mut Canvas) {
        let form = &self.forms.pinion;
        let body = self.pose(self.shafts[0].body);
        let gear = body.compose(&Transform::from_translation(-Vec3::Z * form.centre()));
        lathe(canvas, gear, &form.blank(0.02, 0.02), palette::CORAL);
        let axis = |y: f64| CENTRE.with_y(y);
        canvas.cylinder(axis(0.26), axis(CENTRE.y - 0.4), 0.025, palette::IVORY);
        canvas.cylinder(axis(0.0), axis(0.27), 0.12, palette::CORAL);
        canvas.cylinder(axis(0.0), axis(0.02), 0.16, FRAME);
        let turned = Quat::from_rotation_y(self.shafts[0].angle);
        band(
            canvas,
            Transform::new(axis(0.3), gears::along(Vec3::Y)),
            [0.0251, 0.06],
            [0.0, 0.015],
            palette::GRAPHITE,
        );
        canvas.cuboid(
            Transform::new(axis(0.3) + turned * (Vec3::X * 0.045), turned),
            Vec3::new(0.018, 0.017, 0.008),
            palette::IVORY,
        );
    }
}

/// Turn of a frame on the housing with z along one end of the planets' pin and y along the
/// axle towards the crown wheel.
fn pin_frame(housing: Transform, side: f64) -> Quat {
    let start = gears::along(Vec3::NEG_X).inverse();
    let out = housing.rotation * (start * (Vec3::Z * side));
    let axle = housing.rotation * Vec3::Z;
    Quat::from_mat3(&Mat3::from_cols(axle.cross(out), axle, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teeth_fit_around_both_planets() {
        assert_eq!(SIDE % PLANETS, 0);
        assert_eq!(PLANET % 2, 0);
    }

    #[test]
    fn wheel_speeds_share_twice_the_housing() {
        let shares: Vec<f64> = PHASES.iter().map(Phase::share).collect();
        assert_eq!(shares[0], 0.5);
        assert_eq!(shares[1], 0.75);
        assert!((shares[2] - 1.0).abs() < 1e-3);
        for phase in PHASES.iter().filter(|p| !p.clamped) {
            let [left, right] = phase.torque();
            assert!((left - right).abs() < 1e-9 * left);
        }
        let [left, right] = PHASES[3].torque();
        assert!((right / left - HARD / EVEN).abs() < 1e-12);
    }

    #[test]
    fn brakes_reach_each_phase_before_it_is_measured() {
        for phase in &PHASES {
            assert!(phase.easing[1] <= phase.window[0]);
            let gain = right_brake(phase.window[0]);
            assert!((gain / phase.brake - 1.0).abs() < 1e-9);
            let closed = clamp_gain(phase.window[0]);
            assert_eq!(closed, if phase.clamped { CLAMP } else { 0.0 });
            assert!(phase.window[1] <= SPEC.seconds);
        }
    }

    /// No tooth moves further than a quarter of a pitch in one video frame.
    #[test]
    fn teeth_do_not_seem_to_run_backwards() {
        let frame = SPEED / 30.0;
        let pitches = [frame * CROWN as f64 / TAU, 2.0 * frame * SIDE as f64 / TAU];
        assert!(pitches.iter().all(|p| *p < 0.25), "{pitches:?}");
    }

    #[test]
    fn limits_stay_below_half_a_tooth() {
        let forms = forms();
        assert!(forms.sum_lag() < 0.2 * TAU / SIDE as f64);
        assert!(forms.crown_lag() < 0.2 * TAU / CROWN as f64);
        let speeds = PHASES.iter().map(|p| forms.speed_limit(p));
        assert!(speeds.fold(0.0, f64::max) < 0.05);
    }
}
