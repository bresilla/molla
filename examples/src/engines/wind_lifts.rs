use super::battery_to_wheels::whole_parts;
use super::motor_cut::two_way;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::joints::gears::{Rope, Shaft, along, band, ease, spokes};
use molla_electric::line::{Line, LineState};
use molla_electric::{Battery, Cell, Inverter, Machine, MachineState, Motor};
use molla_wind::rotor::{Polar, Station, Turbine, TurbineLoads, TurbinePose};
use molla_wind::{Gust, GustShape, Wind, WindSpec};
use std::f64::consts::{FRAC_PI_2, TAU};

pub const SPEC: Spec = Spec {
    name: "wind_lifts",
    about: "A windmill charges a battery; when the wind drops, the battery lifts the load alone.",
    look_for: "the wind turns the rotor, the rotor turns a generator, and its current goes to the winch that lifts 1.2 tonnes; what is left over charges the battery, whose cells are then green. After five seconds the wind drops to a third. The heavy rotor still delivers for a moment, then the cells turn orange. When the rotor is too slow the generator lets it go, as in real windmills, and for some seconds the battery lifts the load alone, without a jerk. When the wind returns the cells turn green again, and at the end the battery holds more than at the start: the wind has done all the lifting. The ribbons on the pole show the wind. Simulated: the wind with its gusts, the force of the air on every piece of the blades, the turning of rotor and winch, generator, motor and every cell. Lift and drag of the blades are published measurements, generator and motor follow measurements of a real motor, and the generator is braked with the square of the speed, a common published rule. The efficiency of the gears, 96 %, is assumed. The ribbons and the stripes in the cables are drawn, and the cells are drawn four times as large as they are. The whole film runs at real speed.",
    view: View::Fixed(camera([0.0, 4.9, -0.3], 21.0, -1.05, 0.13)),
    seconds: 20.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const STEP: f64 = 1.0 / 480.0;
const AIR: f64 = 1.225;
/// Mean wind at the hub, how much of it the lull takes away, m/s, and when the lull begins and
/// how long it lasts, s.
const WIND: f64 = 9.0;
const LULL: f64 = 6.0;
const CALM: [f64; 2] = [5.0, 10.0];
/// The rotor: middle, radius, hub, start of the profile, m, and its moment of inertia.
const HUB: Vec3 = Vec3::new(-0.9, 6.6, -4.6);
const TIP: f64 = 4.0;
const ROOT: f64 = 0.35;
const PROFILE: f64 = 0.7;
const INERTIA: f64 = 420.0;
/// Speed of the tips over that of the wind for which the blades are laid out, and the share of
/// the power of the wind that they take then.
const RATIO: f64 = 6.0;
const SHARE: f64 = 0.469;
const GEARS: f64 = 0.96;
const GENERATOR: f64 = 20.0;
const WINCH: f64 = 150.0;
/// The generator lets the rotor go below the first speed and takes it up again above the second,
/// turns a minute, each within this time, s.
const HOLD: [f64; 2] = [100.0, 110.0];
const GRIP: f64 = 0.5;
/// The blades turn out of the wind when the rotor is this much faster than laid out for.
const FAST: f64 = 1.2;
/// Fastest change of the blade angle, rad/s, and the largest angle.
const TURNING: f64 = 0.15;
const FEATHER: f64 = 1.45;
const LOAD: Rope = Rope {
    mass: 1200.0,
    half: Vec3::splat(0.42),
    drum: 0.25,
};
/// Axis of the drum, start of the load, m, its speed, m/s, and when the winch starts, s.
const DRUM: Vec3 = Vec3::new(0.0, 7.7, 4.2);
const LOW: f64 = 0.52;
const RISE: f64 = 0.33;
const START: [f64; 2] = [0.5, 1.5];
const SERIES: usize = 120;
const PARALLEL: usize = 3;
const CHARGE: f64 = 0.6;
const WARMTH: f64 = 298.15;
/// Current of a cell at full colour, A.
const FULL: f64 = 3.0;

/// Angle (degrees), lift and drag of the blade profile S809 at a Reynolds number of a million,
/// table A-7 of NREL/TP-500-29955.
const BLADE: [[f64; 3]; 29] = [
    [-20.1, -0.55, 0.2983],
    [-18.2, -0.65, 0.2955],
    [-16.2, -0.80, 0.1826],
    [-14.1, -0.79, 0.0793],
    [-12.1, -0.70, 0.0547],
    [-10.2, -0.63, 0.0750],
    [-8.2, -0.58, 0.0266],
    [-6.2, -0.61, 0.0193],
    [-4.1, -0.40, 0.0127],
    [-2.1, -0.16, 0.0090],
    [0.0, 0.07, 0.0085],
    [2.1, 0.30, 0.0088],
    [4.1, 0.55, 0.0088],
    [6.1, 0.79, 0.0090],
    [8.2, 0.90, 0.0167],
    [10.1, 0.94, 0.0487],
    [11.2, 0.93, 0.0236],
    [12.2, 0.97, 0.0368],
    [13.3, 1.00, 0.0551],
    [14.2, 1.02, 0.0618],
    [15.2, 1.03, 0.0705],
    [16.2, 1.01, 0.0880],
    [17.2, 0.95, 0.1043],
    [18.1, 0.90, 0.1325],
    [19.2, 0.78, 0.3474],
    [20.0, 0.67, 0.3211],
    [22.1, 0.70, 0.3699],
    [24.0, 0.77, 0.4348],
    [26.1, 0.91, 0.5356],
];

const WOOD: Color32 = palette::CORAL;
const BARS: [(&str, Color32); 6] = [
    ("wind through the rotor", palette::SKY),
    ("rotor shaft", palette::VIOLET),
    ("generator gives", palette::TEAL),
    ("battery gives", palette::AMBER),
    ("winch takes", palette::ROSE),
    ("lifting the load", palette::BRICK),
];

/// Work since the start, J.
#[derive(Clone, Copy, Default)]
struct Passed {
    wind: f64,
    air: f64,
    lift: f64,
    gears: f64,
    generated: f64,
    winched: f64,
}

/// Energy that came in and what became of it, J.
#[derive(Clone, Copy, Default)]
struct Books {
    through: f64,
    gap: f64,
}

struct WindLifts {
    world: RigidWorld,
    wind: Wind,
    turbine: Turbine,
    rotor: Shaft,
    drum: Shaft,
    weight: BodyHandle,
    line: Line,
    state: LineState,
    machines: [Machine; 2],
    turning: [MachineState; 2],
    /// Electrical power of generator and winch in the last step, W.
    drawn: [f64; 2],
    /// Power that the cells gave in the last step, W, and their work since the start, J.
    stored: f64,
    given: f64,
    /// Largest gap in one picture between the power of the cells and what the machines used, W.
    apart: f64,
    pitch: f64,
    /// The generator brakes the rotor, and with what share of its full torque.
    joined: bool,
    grip: f64,
    /// Sum of the speed error of the winch, rad.
    behind: f64,
    loads: TurbineLoads,
    passed: Passed,
    begun: f64,
    /// Energy in the battery and in the turning rotor when the film begins, J.
    first: [f64; 2],
    time: f64,
    /// Means for the bars, W.
    power: [f64; 6],
    /// Time, wind at the hub, and power of generator, winch and battery, kW.
    log: Vec<[f64; 5]>,
    /// Books at the start and the end of each phase.
    phases: Vec<Books>,
    flowed: [f64; 2],
    best: f64,
    stalled: f64,
    slowest: f64,
    lacking: f64,
    alone: f64,
}

/// Chord and twist after Schmitz: every ring takes as much as it can at this speed.
fn blade() -> Vec<Station> {
    let (lift, attack) = (0.79, 6.1_f64.to_radians());
    (0..12)
        .map(|i| {
            let radius = PROFILE + (TIP - PROFILE) * f64::from(i) / 11.0;
            let flow = 2.0 / 3.0 * (TIP / (RATIO * radius)).atan();
            let chord = 4.0 * TAU * radius / (3.0 * lift) * (1.0 - flow.cos());
            Station {
                radius,
                chord: chord.min(0.62),
                twist: flow - attack,
            }
        })
        .collect()
}

fn wind() -> Result<Wind> {
    let mut spec = WindSpec::new(Vec3::X * WIND, Vec3::Y);
    spec.reference_height = HUB.y;
    spec.turbulence = 0.06;
    spec.gusts = vec![Gust {
        shape: GustShape::Pulse,
        wind: Vec3::NEG_X * LULL,
        velocity: Vec3::X * WIND,
        arrival: CALM[0],
        length: WIND * CALM[1],
        height: 60.0,
    }];
    Ok(Wind::new(spec)?)
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(mill(wind()?, CHARGE)?))
}

/// The scene in this wind and with this charge of the battery.
fn mill(wind: Wind, charge: f64) -> Result<WindLifts> {
    let turbine = Turbine {
        blades: 3,
        hub: ROOT,
        tip: TIP,
        stations: blade(),
        polar: Polar::from_degrees(&BLADE)?,
        sections: 20,
    };
    turbine.validate()?;
    let machine = Machine::new(Inverter::traction_60kw(), Motor::traction_60kw())?;
    let cells = Battery::new(Cell::energy_21700(), SERIES, PARALLEL).scattered(0.005, 0.02, 7);
    let line = Line::new(cells)?;

    let mut world = RigidWorld::new()?;
    let geared = |ratio: f64| machine.motor.inertia * ratio * ratio;
    let axial = INERTIA + geared(GENERATOR);
    let rotor = rigid::body(
        &mut world,
        Transform::from_translation(HUB),
        260.0,
        Vec3::new(axial, 0.6 * axial, 0.6 * axial),
    )?;
    rigid::joint(&mut world, None, rotor, JointType::Revolute, HUB, Vec3::X)?;
    let turned = geared(WINCH) + 8.0;
    let drum = rigid::body(
        &mut world,
        Transform::from_translation(DRUM),
        250.0,
        Vec3::splat(turned) + LOAD.inertia(),
    )?;
    let hinge = rigid::joint(
        &mut world,
        None,
        drum,
        JointType::Revolute,
        DRUM,
        Vec3::NEG_Z,
    )?;
    let at = Vec3::new(DRUM.x - LOAD.drum, LOW, DRUM.z);
    let weight = LOAD.hang(&mut world, (drum, hinge), Vec3::NEG_Z, at, Vec3::Y)?;
    world.scene.set_body_velocity(
        rotor,
        SpatialVector::new(Vec3::ZERO, Vec3::X * (RATIO * WIND / TIP)),
    )?;

    let mut scene = WindLifts {
        rotor: Shaft::new(&world, rotor, Vec3::X)?,
        drum: Shaft::new(&world, drum, Vec3::NEG_Z)?,
        state: line.resting(charge, WARMTH),
        turning: [machine.resting(WARMTH); 2],
        machines: [machine.clone(), machine],
        wind,
        world,
        turbine,
        weight,
        line,
        drawn: [0.0; 2],
        stored: 0.0,
        given: 0.0,
        apart: 0.0,
        pitch: 0.0,
        joined: true,
        grip: 1.0,
        behind: 0.0,
        loads: TurbineLoads::default(),
        passed: Passed::default(),
        begun: 0.0,
        first: [0.0; 2],
        time: -2.0,
        power: [0.0; 6],
        log: Vec::new(),
        phases: Vec::new(),
        flowed: [0.0; 2],
        best: 0.0,
        stalled: 0.0,
        slowest: f64::INFINITY,
        lacking: 0.0,
        alone: f64::INFINITY,
    };
    // The generator settles before the film begins.
    for _ in 0..120 {
        scene.advance(1.0 / 60.0)?;
    }
    scene.time = 0.0;
    scene.log.clear();
    scene.passed = Passed::default();
    scene.begun = scene.held()?;
    scene.first = scene.kept();
    (scene.best, scene.stalled, scene.apart) = (0.0, 0.0, 0.0);
    scene.phases = vec![Books::default()];
    Ok(scene)
}

impl WindLifts {
    fn speeds(&self) -> [f64; 2] {
        [self.rotor.rate(&self.world), self.drum.rate(&self.world)]
    }

    fn pose(&self) -> TurbinePose {
        let (s, c) = self.rotor.angle.sin_cos();
        TurbinePose {
            centre: HUB,
            axis: Vec3::X,
            blade: Vec3::Y * c + Vec3::Z * s,
            speed: self.speeds()[0],
            pitch: self.pitch,
        }
    }

    /// Energy in the battery and in the turning rotor, J.
    fn kept(&self) -> [f64; 2] {
        let inertia = INERTIA + self.machines[0].motor.inertia * GENERATOR * GENERATOR;
        let speed = self.speeds()[0];
        [
            self.line.battery.stored(&self.state.battery),
            0.5 * inertia * speed * speed,
        ]
    }

    /// Change of both since the film began, J.
    fn gained(&self) -> [f64; 2] {
        let now = self.kept();
        [0, 1].map(|i| now[i] - self.first[i])
    }

    /// Everything that is stored or was turned into heat, J, but for the gears.
    fn held(&self) -> Result<f64> {
        let [rotor, drum] = self.speeds();
        let inertia = |ratio: f64| self.machines[0].motor.inertia * ratio * ratio;
        let moving = 0.5 * (INERTIA + inertia(GENERATOR)) * rotor * rotor
            + 0.5 * (inertia(WINCH) + 8.0 + LOAD.inertia().z) * drum * drum;
        let height = self.world.scene.body_pose(self.weight)?.position.y;
        let electric: f64 = (self.machines.iter().zip(&self.turning))
            .map(|(m, s)| {
                let t = s.tally;
                m.motor.field_energy(s.flux) + t.inverter + t.copper + t.iron + t.drag
            })
            .sum();
        let battery = self.line.battery.stored(&self.state.battery) + self.state.battery.tally.heat;
        let lost = self.state.tally.refused - self.state.tally.missing;
        Ok(moving + LOAD.mass * 9.81 * height + electric + battery + lost)
    }

    /// Power of all cells, from the current of each and the voltage of its group, W.
    fn cells(&self) -> f64 {
        let battery = &self.state.battery;
        let groups = battery.currents.chunks(PARALLEL).zip(&battery.groups);
        groups.map(|(i, u)| u * i.iter().sum::<f64>()).sum()
    }

    /// Shaft work, losses and field of both machines, J; the generator counts as negative.
    fn used(&self) -> f64 {
        (self.machines.iter().zip(&self.turning))
            .map(|(m, s)| {
                let t = s.tally;
                let lost = t.inverter + t.copper + t.iron + t.drag;
                t.driven - t.regained + lost + m.motor.field_energy(s.flux)
            })
            .sum()
    }

    fn books(&self) -> Result<Books> {
        let p = self.passed;
        Ok(Books {
            through: p.air + p.winched,
            gap: p.air - p.gears - (self.held()? - self.begun),
        })
    }

    fn advance(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / STEP).ceil().max(1.0);
        let h = dt / steps;
        let open = self.used() - self.given;
        for _ in 0..steps as usize {
            self.part(h)?;
        }
        let gap = (self.used() - self.given - open) / dt;
        self.apart = self.apart.max(gap.abs());
        let [generated, winched] = self.drawn;
        let speeds = self.speeds();
        let now = [
            self.loads.wind,
            self.loads.torque * speeds[0],
            -generated,
            self.stored,
            winched,
            LOAD.load() * speeds[1],
        ];
        let blend = 1.0 - (-dt / 0.15).exp();
        for (mean, now) in self.power.iter_mut().zip(now) {
            *mean += blend * (now - *mean);
        }
        let hub = self.wind.at(HUB, self.time).x;
        let kw = [2, 4, 3].map(|i| 1e-3 * self.power[i]);
        self.log.push([self.time, hub, kw[0], kw[1], kw[2]]);
        Ok(())
    }

    fn part(&mut self, h: f64) -> Result<()> {
        let time = self.time;
        let before = self.speeds();
        let wind = &self.wind;
        self.loads = self.turbine.loads(&self.pose(), AIR, |p| wind.at(p, time));

        // Generator: braked with the square of the speed.
        let brake = 0.5 * AIR * 0.5 * TAU * TIP.powi(5) * SHARE / RATIO.powi(3);
        let turns = before[0] * 60.0 / TAU;
        self.joined = turns > HOLD[usize::from(!self.joined)];
        let aim = f64::from(u8::from(self.joined));
        self.grip += (aim - self.grip).clamp(-h / GRIP, h / GRIP);
        let wanted = self.grip * brake * before[0] * before[0] * GEARS / GENERATOR;
        let supply = self.line.supply(&self.state, self.drawn[1], h);
        let turn = before[0] * GENERATOR;
        let split = self.machines[0].split_braking(&self.turning[0], supply, turn, wanted);
        let made = self.machines[0].advance(&mut self.turning[0], supply, split.pedal, turn, h);
        let braked = made.torque * GENERATOR / GEARS;

        // Winch: holds its speed.
        let target = RISE / LOAD.drum * ease(time, START);
        let error = target - before[1];
        self.behind += h * error;
        let inertia = self.machines[1].motor.inertia * WINCH * WINCH + 8.0 + LOAD.inertia().z;
        let pull = LOAD.load() + inertia * (8.0 * error + 16.0 * self.behind);
        let supply = self.line.supply(&self.state, made.power, h);
        let turn = before[1] * WINCH;
        let pedal = self.machines[1].pedal(&self.turning[1], turn, pull / (WINCH * GEARS));
        let used = self.machines[1].advance(&mut self.turning[1], supply, pedal, turn, h);
        let lifted = used.torque * WINCH * if used.torque > 0.0 { GEARS } else { 1.0 };

        self.drawn = [made.power, used.power];
        let step = self
            .line
            .step(&mut self.state, &[-made.power], &[used.power], h);
        self.stored = self.cells();
        self.given += h * self.stored;
        self.lacking = self.lacking.max(step.missing.max(step.refused));

        // Blades out of the wind when the rotor runs too fast or nobody takes the power.
        let laid = RATIO * WIND / TIP;
        let over = (before[0] / (FAST * laid) - 1.0).max(0.0) + 1e-4 * step.refused;
        let aim = (4.0 * over).min(FEATHER);
        self.pitch += (aim - self.pitch).clamp(-TURNING * h, TURNING * h);

        let index = |body| {
            let index = self.world.scene.body_index(body);
            index.map(|i| i.index()).ok_or("a body is missing")
        };
        let (rotor, drum) = (index(self.rotor.body)?, index(self.drum.body)?);
        let turning = Vec3::X * (self.loads.torque + braked);
        self.world.step_with_forces(
            h,
            |_, _| false,
            |_, _, _, wrenches| {
                wrenches[rotor].angular += turning;
                wrenches[drum].angular += Vec3::NEG_Z * lifted;
                Ok(())
            },
        )?;
        self.rotor.follow(&self.world)?;
        self.drum.follow(&self.world)?;
        self.time += h;

        let after = self.speeds();
        let mean = [0, 1].map(|i| 0.5 * (before[i] + after[i]));
        let p = &mut self.passed;
        p.wind += h * self.loads.wind;
        p.air += h * self.loads.torque * mean[0];
        p.lift += h * LOAD.load() * mean[1];
        p.gears -= h * (1.0 - GEARS) * braked * mean[0];
        p.gears += h * (1.0 - GEARS) * used.torque.max(0.0) * WINCH * mean[1];
        p.generated -= h * made.power;
        p.winched += h * used.power;
        for (flow, power) in self.flowed.iter_mut().zip([-made.power, used.power]) {
            *flow += h * 1.2e-4 * power;
        }
        if self.time > 0.0 {
            self.best = self
                .best
                .max(self.loads.torque * before[0] / self.loads.wind);
            self.stalled = self.stalled.max(self.loads.stalled);
        }
        if self.time > START[1] + 0.5 {
            self.slowest = self.slowest.min(after[1] * LOAD.drum / RISE);
        }
        if (CALM[0] + 5.5..CALM[0] + 7.5).contains(&self.time) {
            self.alone = self.alone.min(step.battery.power / used.power);
        }
        Ok(())
    }
}

/// Cable with stripes that move along it as the power does.
fn cable(canvas: &mut Canvas, corners: &[Vec3], flowed: f64, colour: Color32) {
    const EACH: f64 = 0.55;
    const RADIUS: f64 = 0.06;
    let mut start = 0.0;
    for w in corners.windows(2) {
        let long = (w[1] - w[0]).length();
        let along = (w[1] - w[0]) / long;
        canvas.rod(w[0], w[1], RADIUS, 12, colour);
        canvas.ball(w[1], RADIUS, colour);
        let first = ((start - flowed) / EACH).floor() as i64;
        let last = ((start + long - flowed) / EACH).ceil() as i64;
        for k in first..=last {
            let at = EACH * k as f64 + flowed - start;
            let (a, b) = ((at - 0.1).max(0.0), (at + 0.1).min(long));
            if b > a {
                let [a, b] = [a, b].map(|d| w[0] + along * d);
                canvas.rod(a, b, 1.25 * RADIUS, 12, palette::IVORY);
            }
        }
        start += long;
    }
}

/// Beam of wood between two points.
fn beam(canvas: &mut Canvas, a: Vec3, b: Vec3, half: f64) {
    let long = 0.5 * (b - a).length();
    let turn = Quat::from_rotation_arc(Vec3::Y, (b - a).normalize());
    let pose = Transform::new(a.midpoint(b), turn);
    canvas.cuboid(pose, Vec3::new(half, long, half), WOOD);
}

/// Four legs that lean together, with crossed boards on every side.
fn trestle(canvas: &mut Canvas, foot: Vec3, top: f64, [wide, narrow]: [f64; 2], floors: usize) {
    let corner = |k: usize, y: f64| {
        let half = wide + (narrow - wide) * y / top;
        let (s, c) = (FRAC_PI_2 * k as f64 + 0.5 * FRAC_PI_2).sin_cos();
        foot + Vec3::new(c * half, y, s * half)
    };
    for k in 0..4 {
        beam(canvas, corner(k, 0.0), corner(k, top), 0.09);
        for floor in 0..floors {
            let [low, high] = [floor, floor + 1].map(|f| top * f as f64 / floors as f64);
            beam(canvas, corner(k, high), corner(k + 1, high), 0.06);
            beam(canvas, corner(k, low), corner(k + 1, high), 0.045);
        }
    }
}

impl WindLifts {
    fn draw_blades(&self, canvas: &mut Canvas) {
        const AROUND: usize = 12;
        let pose = self.pose();
        for k in 0..3 {
            let turn = Quat::from_axis_angle(Vec3::X, TAU * k as f64 / 3.0);
            let along = turn * pose.blade;
            let ahead = Vec3::X.cross(along);
            let mut points = Vec::new();
            let stations = &self.turbine.stations;
            for station in stations {
                let (s, c) = (station.twist + self.pitch).sin_cos();
                let nose = ahead * c - Vec3::X * s;
                let side = ahead * s + Vec3::X * c;
                for j in 0..AROUND {
                    let (s, c) = (TAU * j as f64 / AROUND as f64).sin_cos();
                    let thick = 0.105 * (1.0 + 0.6 * c);
                    let place = nose * (0.5 * c - 0.2) + side * (s * thick);
                    points.push(HUB + along * station.radius + place * station.chord);
                }
            }
            let mut faces = Vec::new();
            for i in 0..stations.len() - 1 {
                for j in 0..AROUND {
                    let next = (j + 1) % AROUND;
                    let [a, b] = [i * AROUND + j, i * AROUND + next];
                    faces.push([a, b, a + AROUND]);
                    faces.push([b, b + AROUND, a + AROUND]);
                }
            }
            let last = (stations.len() - 1) * AROUND;
            faces.extend((1..AROUND - 1).map(|j| [last, last + j, last + j + 1]));
            let colour = [palette::AMBER, palette::SKY, palette::SKY][k];
            canvas.surface(&points, &faces, colour);
            canvas.rod(
                HUB,
                HUB + along * (PROFILE + 0.1),
                0.1,
                20,
                palette::GRAPHITE,
            );
        }
        canvas.ball(HUB - Vec3::X * 0.12, 0.36, palette::GRAPHITE);
    }

    fn draw_mill(&self, canvas: &mut Canvas) {
        let foot = Vec3::new(0.15, 0.0, HUB.z);
        trestle(canvas, foot, HUB.y - 0.4, [1.5, 0.45], 4);
        let house = Transform::from_translation(Vec3::new(0.25, HUB.y, HUB.z));
        canvas.cuboid(house, Vec3::new(0.75, 0.4, 0.42), palette::VIOLET);
        canvas.rod(HUB, HUB + Vec3::X * 0.6, 0.12, 24, palette::GRAPHITE);
        self.draw_blades(canvas);
    }

    /// The cells stand upright in a box, in the colour of their current.
    fn draw_battery(&self, canvas: &mut Canvas) {
        const COLUMNS: usize = 24;
        const PITCH: f64 = 0.094;
        let rows = SERIES * PARALLEL / COLUMNS;
        let wide = PITCH * COLUMNS as f64;
        let high = PITCH * rows as f64;
        let middle = Vec3::new(0.0, 0.5 * high + 0.22, 0.0);
        let back = Transform::from_translation(middle + Vec3::X * 0.13);
        let half = Vec3::new(0.12, 0.5 * high + 0.08, 0.5 * wide + 0.08);
        canvas.cuboid(back, half, palette::GRAPHITE);
        for (i, current) in self.state.battery.currents.iter().enumerate() {
            let (row, column) = (i / COLUMNS, i % COLUMNS);
            let at = |n: usize, count: usize| PITCH * (n as f64 + 0.5 - 0.5 * count as f64);
            let place = middle + Vec3::new(0.0, at(row, rows), at(column, COLUMNS));
            let colour = two_way(current / FULL, [palette::LIME, palette::AMBER]);
            canvas.rod(place - Vec3::X * 0.09, place, 0.042, 10, colour);
        }
    }

    fn draw_winch(&self, canvas: &mut Canvas) {
        let load = self.world.scene.body_pose(self.weight);
        let load = load.map_or(Vec3::ZERO, |p| p.position);
        for side in [-1.0, 1.0] {
            let z = DRUM.z + 0.95 * side;
            for x in [-1.5, 1.5] {
                let foot = Vec3::new(x, 0.0, z);
                beam(canvas, foot, Vec3::new(0.12 * x, DRUM.y + 0.35, z), 0.1);
            }
            let board = |y: f64| [-1.0, 1.0].map(|s| Vec3::new(s * (1.5 - 1.32 * y / 8.05), y, z));
            for y in [2.6, 5.2] {
                let [a, b] = board(y);
                beam(canvas, a, b, 0.07);
            }
        }
        for x in [-0.95, 0.95] {
            let y = 3.6;
            let [a, b] = [-0.95, 0.95].map(|z| Vec3::new(x, y, DRUM.z + z));
            beam(canvas, a, b, 0.07);
        }
        let pose = self.world.scene.body_pose(self.drum.body);
        let pose = pose.unwrap_or(Transform::IDENTITY);
        let turned = Transform::new(pose.position, pose.rotation * along(Vec3::Z));
        band(
            canvas,
            turned,
            [0.05, LOAD.drum - 0.02],
            [0.0, 0.5],
            palette::TEAL,
        );
        for z in [-0.5, 0.5] {
            band(canvas, turned, [0.05, 0.42], [z, 0.03], palette::TEAL);
        }
        let colours = [palette::IVORY, palette::GRAPHITE];
        spokes(
            canvas,
            turned,
            5,
            [0.06, 0.4],
            [-0.55, 0.035, 0.02],
            [colours[1], colours[0]],
        );
        canvas.rod(
            DRUM - Vec3::Z * 1.1,
            DRUM + Vec3::Z * 1.1,
            0.05,
            20,
            palette::GRAPHITE,
        );
        let motor = Transform::from_translation(DRUM + Vec3::Z * 1.45);
        canvas.cuboid(motor, Vec3::new(0.34, 0.34, 0.36), palette::VIOLET);
        let rope = load.with_x(DRUM.x - LOAD.drum);
        canvas.rod(rope, rope.with_y(DRUM.y), 0.03, 10, palette::GRAPHITE);
        canvas.cuboid(Transform::from_translation(load), LOAD.half, palette::ROSE);
    }

    /// Ribbons on a pole; the faster the air at their place, the flatter they fly.
    fn draw_ribbons(&self, canvas: &mut Canvas) {
        const LINKS: usize = 24;
        let foot = Vec3::new(-0.6, 0.0, -1.3);
        canvas.rod(foot, foot + Vec3::Y * 9.4, 0.05, 16, palette::GRAPHITE);
        for (k, colour) in [palette::ROSE, palette::LIME, palette::AMBER]
            .into_iter()
            .enumerate()
        {
            let top = foot + Vec3::Y * (9.3 - 1.1 * k as f64);
            let air = self.wind.at(top, self.time);
            let speed = air.length();
            let fall = (3.6 / speed.max(0.2)).powi(2).atan();
            let way = air.normalize_or_zero();
            let side = way.cross(Vec3::Y);
            let mut points = Vec::new();
            for i in 0..=LINKS {
                let l = 1.9 * i as f64 / LINKS as f64;
                let phase = 3.2 * l - 0.9 * self.time * speed + 2.0 * k as f64;
                let wave = side * (0.13 * l * phase.sin()) + Vec3::Y * (0.05 * l * phase.cos());
                let along = way * fall.cos() - Vec3::Y * fall.sin();
                let place = top + along * l + wave;
                points.extend([
                    place,
                    place - Vec3::Y * 0.26 * fall.cos() + side * 0.26 * fall.sin(),
                ]);
            }
            let faces: Vec<[usize; 3]> = (0..2 * LINKS).map(|i| [i, i + 1, i + 2]).collect();
            canvas.surface(&points, &faces, colour);
        }
    }

    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        let ticks = [0.0, 5.0, 10.0, 15.0, 20.0];
        let area = Area(80, 50, 802, 150);
        let axes = Axes {
            x: (0.0, 20.0),
            y: (0.0, 12.0),
            x_ticks: &ticks,
            y_ticks: &[0.0, 5.0, 10.0],
        };
        let map = sheet.axes(area, &axes);
        let curve = |k: usize| self.log.iter().map(move |p| (p[0], p[k]));
        sheet.curve(area, &map, curve(1), 4.0, palette::SKY);
        let at = |side: f64| self.wind.at(HUB + Vec3::Y * (side * TIP), self.time).x;
        let line = format!(
            "wind at the hub, m/s; now {:.1} at the top of the rotor, {:.1} at the bottom",
            at(1.0),
            at(-1.0)
        );
        sheet.text(80, 18, line, tone::INK);

        let area = Area(80, 268, 802, 230);
        let axes = Axes {
            x: (0.0, 20.0),
            y: (-8.0, 12.0),
            x_ticks: &ticks,
            y_ticks: &[-5.0, 0.0, 5.0, 10.0],
        };
        let map = sheet.axes(area, &axes);
        let zero = map(0.0, 0.0).1 as usize;
        for p in &self.log {
            let (x, y) = map(p[0], p[4]);
            let (x, y) = (x as usize, y as usize);
            let (colour, top, high) = if p[4] < 0.0 {
                (palette::LIME, zero, y.saturating_sub(zero))
            } else {
                (palette::AMBER, y, zero.saturating_sub(y))
            };
            sheet.fill(Area(x, top, 2, high), colour);
        }
        sheet.curve(area, &map, curve(2), 4.0, palette::TEAL);
        sheet.curve(area, &map, curve(3), 4.0, palette::ROSE);
        sheet.text(
            80,
            236,
            "kW: generator teal, winch pink; battery gives orange, takes green",
            tone::INK,
        );
        sheet.text(730, 526, "seconds of film", tone::INK);

        let area = Area(272, 584, 610, 286);
        let axes = Axes {
            x: (-8.0, 38.0),
            y: (0.0, 1.0),
            x_ticks: &[0.0, 10.0, 20.0, 30.0],
            y_ticks: &[],
        };
        let map = sheet.axes(area, &axes);
        // Tenths of a kilowatt. The roundings are matched only while the three powers agree.
        let tenths = self.power.map(|p| 1e-2 * p);
        let (mut sum, [mut made, mut stored]) = whole_parts([tenths[2], tenths[3]]);
        if (tenths[2] + tenths[3] - tenths[4]).abs() > 0.05 {
            [made, stored, sum] = [2, 3, 4].map(|i| tenths[i].round() as i64);
        }
        for (i, ((name, colour), power)) in BARS.into_iter().zip(self.power).enumerate() {
            let y = area.1 + 8 + 46 * i;
            let to = |power: f64| map((1e-3 * power).clamp(-8.0, 38.0), 0.0).0 as usize;
            let (start, end) = (to(power.min(0.0)), to(power.max(0.0)));
            let colour = if i == 3 && power < 0.0 {
                palette::LIME
            } else {
                colour
            };
            sheet.fill(Area(start, y, end - start, 36), colour);
            let name = if i == 3 && power < 0.0 {
                "battery takes"
            } else {
                name
            };
            sheet.text(24, y + 8, name, tone::INK);
            let shown = match i {
                2 => made,
                3 => stored.abs(),
                4 => sum,
                _ => tenths[i].round() as i64,
            };
            let at = (end + 12).min(area.0 + area.2 - 90);
            sheet.text(
                at,
                y + 8,
                format!("{:.1} kW", 0.1 * shown as f64),
                tone::INK,
            );
        }
        sheet.text(24, 552, "power now", tone::INK);
        let gained = 1e-3 * self.gained()[0];
        let lines = [
            "generator and battery together give what the winch takes".to_string(),
            format!("battery since the start: {gained:+.0} kJ"),
        ];
        for (i, line) in lines.into_iter().enumerate() {
            sheet.text(24, 896 + 25 * i, line, tone::INK);
        }
        sheet.into_panel("What the wind brings and what the battery adds")
    }
}

impl Scene for WindLifts {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.advance(dt)?;
        let ends = [
            CALM[0],
            CALM[0] + 0.5 * CALM[1],
            CALM[0] + CALM[1],
            SPEC.seconds - 0.05,
        ];
        if ends
            .get(self.phases.len() - 1)
            .is_some_and(|end| self.time >= *end)
        {
            self.phases.push(self.books()?);
        }
        Ok(())
    }

    fn moments(&self) -> usize {
        8
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        canvas.locked = true;
        canvas.hero(|canvas| {
            self.draw_mill(canvas);
            self.draw_battery(canvas);
            self.draw_winch(canvas);
        });
        self.draw_ribbons(canvas);
        let ground = 0.07;
        let down = [
            Vec3::new(0.5, HUB.y - 0.4, HUB.z),
            Vec3::new(0.5, ground, HUB.z),
            Vec3::new(0.5, ground, -0.6),
            Vec3::new(0.3, ground + 0.3, -0.6),
        ];
        cable(canvas, &down, self.flowed[0], palette::TEAL);
        let out = [
            Vec3::new(0.3, ground + 0.3, 0.6),
            Vec3::new(0.5, ground, 0.6),
            Vec3::new(0.5, ground, DRUM.z + 1.45),
            Vec3::new(0.0, ground, DRUM.z + 1.45),
            Vec3::new(0.0, DRUM.y - 0.3, DRUM.z + 1.45),
        ];
        cable(canvas, &out, self.flowed[1], palette::ROSE);
        canvas.panel_with(|| self.plots());
        canvas.reserve([
            "the battery lifts the load",
            "wind 12.0 m/s, rotor 129 rpm",
            "",
        ]);
        // A share of the winch's power counts from two percent.
        canvas.text(match self.power[3] / self.power[4] {
            share if share > 0.98 => "the battery lifts the load",
            share if share > 0.02 => "wind and battery together",
            share if share > -0.02 => "the wind lifts the load",
            _ => "the wind lifts and charges",
        });
        let wind = self.log.last().map_or(WIND, |p| p[1]);
        let turns = self.speeds()[0] * 60.0 / TAU;
        canvas.text(format!("wind {wind:4.1} m/s, rotor {turns:3.0} rpm"));
        let height = self.world.scene.body_pose(self.weight);
        let height = height.map_or(f64::NAN, |p| p.position.y - LOW);
        canvas.text(format!("load {height:3.1} m up"));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.passed.air.is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut checks = Vec::new();
        let names = ["wind", "wind falls", "wind returns", "wind is back"];
        for (name, pair) in names.into_iter().zip(self.phases.windows(2)) {
            let through = pair[1].through - pair[0].through;
            let gap = (pair[1].gap - pair[0].gap).abs();
            checks.push(Check::at_most(
                format!("{name}: energy missing between air and load"),
                100.0 * gap / through,
                0.5,
                "%",
            ));
        }
        checks.push(Check::at_least(
            "phases closed",
            self.phases.len() as f64 - 1.0,
            4.0,
            "",
        ));
        let all = self
            .books()
            .map_or(f64::NAN, |b| 100.0 * (b.gap / b.through).abs());
        checks.push(Check::at_most("whole film: energy missing", all, 0.5, "%"));
        checks.push(Check::at_most(
            "largest share of the wind taken / Betz",
            self.best * 27.0 / 16.0,
            1.0,
            "",
        ));
        checks.push(Check::at_least(
            "largest share of the wind taken / Betz",
            self.best * 27.0 / 16.0,
            0.6,
            "",
        ));
        checks.push(Check::at_most(
            "share of the blades beyond stall, any moment",
            self.stalled,
            0.3,
            "",
        ));
        checks.push(Check::at_least(
            "slowest rise of the load / wanted",
            self.slowest,
            0.95,
            "",
        ));
        checks.push(Check::at_most(
            "power nobody gives or takes",
            self.lacking,
            1.0,
            "W",
        ));
        checks.push(Check::at_most(
            "power of the cells against generator, winch and losses, worst picture",
            self.apart,
            10.0,
            "W",
        ));
        checks.push(Check::at_least(
            "battery's part of the winch in the middle of the lull",
            self.alone,
            0.9,
            "",
        ));
        let height = self.world.scene.body_pose(self.weight);
        let height = height.map_or(f64::NAN, |p| p.position.y - LOW);
        let [battery, rotor] = self.gained();
        checks.push(Check::at_least(
            "battery at the end, at least the starting charge",
            1e-3 * battery,
            0.0,
            "kJ",
        ));
        checks.push(Check::at_least(
            "the same less what the slower rotor gave",
            1e-3 * (battery + rotor),
            0.0,
            "kJ",
        ));
        checks.push(Check::at_least("height of the lift", height, 5.5, "m"));
        checks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_a_full_battery_the_blades_hold_the_rotor_back() {
        let mut spec = WindSpec::new(Vec3::X * WIND, Vec3::Y);
        (spec.reference_height, spec.roughness, spec.turbulence) = (HUB.y, 0.0, 0.0);
        let mut mill = mill(Wind::new(spec).unwrap(), 1.0).unwrap();
        let refused = mill.state.tally.refused;
        let (mut fastest, mut fullest): (f64, f64) = (0.0, 0.0);
        for _ in 0..1200 {
            mill.advance(1.0 / 60.0).unwrap();
            fastest = fastest.max(mill.speeds()[0] / (RATIO * WIND / TIP));
            fullest = fullest.max(mill.line.battery.fraction(&mill.state.battery));
        }
        let books = mill.books().unwrap();
        let missing = (books.gap / books.through).abs();
        let refused = (mill.state.tally.refused - refused) / books.through;
        println!(
            "speed {fastest:.3}, blades {:.1} degrees, charge {fullest:.6}, missing {missing:.1e}, refused {refused:.1e}, rise {:.3}",
            mill.pitch.to_degrees(),
            mill.slowest
        );
        assert!(fastest < 1.3, "{fastest}");
        assert!(missing < 0.005 && refused < 0.005);
        assert!(fullest < 1.0 + 1e-9 && mill.slowest > 0.95);
    }
}
