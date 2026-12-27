use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_fuelcell::cell::AIR;
use molla_fuelcell::{Cell, CellState, FARADAY, Feed, Load, saturation};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "hydrogen_cell",
    about: "Hydrogen and air make electricity and water, until the air runs short.",
    look_for: "green hydrogen comes in on the left and red oxygen with grey nitrogen on the right; at the dark catalyst hydrogen splits, its white protons go through the membrane and its yellow electrons take the wire and turn the motor; both meet the oxygen again and become blue water, which leaves with the air at the bottom. The load rises: more balls move, the voltage falls, oxygen gets scarce towards the bottom of the right channel, and in the end the motor stops. The number of balls comes from the simulated amounts, one ball for 10^19 molecules. The pace of the electrons follows the current but is far quicker than in a real wire; the size and speed of the other balls and the shape of the drops are only drawn: most of the water really leaves as vapour. The voltage is up to 43 millivolts off a measured cell.",
    view: View::Fixed(camera([0.0, 2.02, 0.0], 6.3, 0.0, 0.06)),
    seconds: 27.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Molecules, protons or electrons that one ball stands for, in mol.
const UNIT: f64 = 1e19 / 6.022_140_76e23;
const SEGMENTS: usize = 10;
/// Way of the electrons for each ampere, m/s.
const PACE: f64 = 0.08;
/// Area of the cell, m², its temperature, K, and the pressure of its gases, Pa.
const AREA: f64 = 25e-4;
const WARM: f64 = 343.15;
const PRESSURE: f64 = 1.5e5;
/// Currents that the fed oxygen and hydrogen would last for, A.
const FED: [f64; 2] = [23.0, 34.0];

/// Motor: voltage over speed, which is also torque over current, resistance and inertia.
const DRIVE: f64 = 0.02;
const COIL: f64 = 5e-3;
const INERTIA: f64 = 0.02;
/// Current that the brake asks for at the start and at the end of its rise, A, and the rise, s.
const BRAKE: [f64; 2] = [4.0, 24.0];
const RISE: [f64; 2] = [2.0, 23.0];

/// Heights of the channels, and depth of the parts.
const LOW: f64 = 0.50;
const HIGH: f64 = 2.70;
const BACK: f64 = -0.30;
/// Plane in which the balls move.
const FRONT: f64 = 0.10;
/// Edges of the parts from the middle outwards: membrane, catalyst, porous layer, channel, plate.
const EDGES: [f64; 6] = [0.0, 0.17, 0.25, 0.55, 0.95, 1.15];
/// Height of the wire and place of the motor.
const WIRE: f64 = 3.42;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Hydrogen,
    Oxygen,
    Nitrogen,
    Water,
    Proton,
    Electron,
}

impl Kind {
    fn colour(self) -> Color32 {
        match self {
            Self::Hydrogen => palette::LIME,
            Self::Proton => Color32::from_rgb(255, 250, 235),
            Self::Oxygen => palette::CORAL,
            Self::Nitrogen => palette::STEEL,
            Self::Water => Color32::from_rgb(30, 110, 255),
            Self::Electron => Color32::from_rgb(255, 232, 60),
        }
    }

    fn radius(self) -> f64 {
        match self {
            Self::Hydrogen => 0.030,
            Self::Oxygen | Self::Nitrogen => 0.037,
            Self::Water => 0.050,
            Self::Proton => 0.028,
            Self::Electron => 0.042,
        }
    }
}

/// Ball in a channel, which goes down until a segment takes it.
struct Drifter {
    kind: Kind,
    x: f64,
    y: f64,
}

/// Ball on a fixed way.
struct Mover {
    kind: Kind,
    way: Vec<[f64; 2]>,
    gone: f64,
    speed: f64,
    segment: usize,
}

/// Balls that wait at the air side of a segment for their partners.
#[derive(Clone, Copy, Default)]
struct Waiting {
    oxygen: usize,
    protons: usize,
    electrons: usize,
}

struct Balls {
    drifting: Vec<Drifter>,
    moving: Vec<Mover>,
    waiting: [Waiting; SEGMENTS],
    /// Amounts fed or used that are not yet shown by a ball, mol.
    fed: [f64; 3],
    used: [[f64; 2]; SEGMENTS],
    /// Balls taken as hydrogen and oxygen, and made as water.
    count: [usize; 3],
    placed: usize,
}

struct HydrogenCell {
    cell: Cell,
    state: CellState,
    feed: Feed,
    /// Speed and angle of the motor.
    speed: f64,
    angle: f64,
    current: f64,
    time: f64,
    balls: Balls,
    /// Current and voltage so far.
    trace: Vec<[f64; 2]>,
    begun: Begun,
    /// Work of the motor, heat in its coil and change of its motion, J.
    motor: [f64; 2],
    gap: f64,
    peak: f64,
}

struct Begun {
    held: [f64; 4],
    stored: f64,
    tally: molla_fuelcell::CellTally,
    spin: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cell = Cell::laboratory(AREA);
    cell.segments = SEGMENTS;
    cell.validate()?;
    let mut feed = Feed::default().air(FED[0] / (4.0 * FARADAY));
    feed.hydrogen = FED[1] / (2.0 * FARADAY);
    let steam = 0.7 * saturation(WARM);
    let damp = steam / (PRESSURE - steam);
    feed.damp = damp * feed.hydrogen;
    feed.moist = damp * (feed.oxygen + feed.nitrogen);
    feed.temperature = [WARM; 2];
    feed.pressure = [PRESSURE; 2];
    let state = cell.start(&feed, WARM);
    let mut scene = HydrogenCell {
        cell,
        state,
        feed,
        speed: 40.0,
        angle: 0.0,
        current: 0.0,
        time: 0.0,
        balls: Balls {
            drifting: Vec::new(),
            moving: Vec::new(),
            waiting: [Waiting::default(); SEGMENTS],
            fed: [0.0; 3],
            // The segments take their first balls one after the other.
            used: std::array::from_fn(|k| [UNIT * (0.618_034 * k as f64).fract(); 2]),
            count: [0; 3],
            placed: 0,
        },
        trace: Vec::new(),
        begun: Begun {
            held: [0.0; 4],
            stored: 0.0,
            tally: Default::default(),
            spin: 0.0,
        },
        motor: [0.0; 2],
        gap: 0.0,
        peak: 0.0,
    };
    // The cell and the balls run for a while before the film begins.
    for _ in 0..7200 {
        scene.run(1.0 / 240.0, 0.0);
    }
    scene.begun = Begun {
        held: scene.cell.held(&scene.state),
        stored: scene.cell.stored(&scene.state),
        tally: scene.state.tally,
        spin: scene.spin(),
    };
    scene.balls.count = [0; 3];
    scene.motor = [0.0; 2];
    scene.gap = 0.0;
    scene.trace.clear();
    Ok(Box::new(scene))
}

fn height(segment: f64) -> f64 {
    HIGH - (HIGH - LOW) * segment / SEGMENTS as f64
}

/// Torque of the brake over that of a current, at a time of the film.
fn asked(time: f64) -> f64 {
    let u = ((time - RISE[0]) / (RISE[1] - RISE[0])).clamp(0.0, 1.0);
    BRAKE[0] + (BRAKE[1] - BRAKE[0]) * u
}

impl Balls {
    /// Places across a channel, one after the other.
    fn lane(&mut self) -> f64 {
        self.placed += 1;
        let spread = (self.placed as f64 * 0.618_034).fract();
        EDGES[3] + 0.07 + (EDGES[4] - EDGES[3] - 0.14) * spread
    }

    /// Shows fed and used amounts as balls and moves all balls on by `dt`.
    fn step(&mut self, feed: &Feed, used: &[f64; SEGMENTS], current: f64, dt: f64) {
        let inflow = [feed.hydrogen, feed.oxygen, feed.nitrogen];
        let kinds = [Kind::Hydrogen, Kind::Oxygen, Kind::Nitrogen];
        for (k, kind) in kinds.into_iter().enumerate() {
            self.fed[k] += dt * inflow[k];
            while self.fed[k] >= UNIT {
                self.fed[k] -= UNIT;
                let side = if k == 0 { -1.0 } else { 1.0 };
                let x = side * self.lane();
                self.drifting.push(Drifter {
                    kind,
                    x,
                    y: HIGH + 0.32,
                });
            }
        }
        for ball in &mut self.drifting {
            ball.y -= dt * 0.95;
        }
        self.drifting.retain(|b| b.y > LOW - 0.40);
        for k in 0..SEGMENTS {
            self.used[k][0] += used[k];
            self.used[k][1] += 0.5 * used[k];
            for (side, kind) in [Kind::Hydrogen, Kind::Oxygen].into_iter().enumerate() {
                while self.used[k][side] >= UNIT {
                    let Some(from) = self.take(kind, k) else {
                        break;
                    };
                    self.used[k][side] -= UNIT;
                    self.count[side] += 1;
                    let y = height(k as f64 + 0.5);
                    let sign = if side == 0 { -1.0 } else { 1.0 };
                    self.moving.push(Mover {
                        kind,
                        way: vec![
                            from,
                            [sign * (EDGES[3] - 0.05), 0.5 * (from[1] + y)],
                            [sign * EDGES[2], y],
                        ],
                        gone: 0.0,
                        speed: 0.7,
                        segment: k,
                    });
                }
            }
        }
        let mut arrived = Vec::new();
        self.moving.retain_mut(|m| {
            let pace = if m.kind == Kind::Electron {
                PACE * current.max(0.0)
            } else {
                m.speed
            };
            m.gone += dt * pace;
            let done = m.gone >= length(&m.way);
            if done {
                arrived.push((m.kind, m.segment));
            }
            !done
        });
        for (kind, k) in arrived {
            self.arrive(kind, k);
        }
    }

    /// The ball of a kind in the channel that is nearest to a segment, if it is near enough.
    fn take(&mut self, kind: Kind, segment: usize) -> Option<[f64; 2]> {
        let y = height(segment as f64 + 0.5);
        let near = |b: &Drifter| (b.y - y).abs();
        let best = (0..self.drifting.len())
            .filter(|&i| self.drifting[i].kind == kind)
            .min_by(|&a, &b| near(&self.drifting[a]).total_cmp(&near(&self.drifting[b])))?;
        let reach = 2.5 * (HIGH - LOW) / SEGMENTS as f64;
        (near(&self.drifting[best]) < reach).then(|| {
            let b = self.drifting.swap_remove(best);
            [b.x, b.y]
        })
    }

    fn arrive(&mut self, kind: Kind, k: usize) {
        let y = height(k as f64 + 0.5);
        let gate = 0.5 * (EDGES[1] + EDGES[2]);
        let mut send = |kind, way: Vec<[f64; 2]>, gone, speed| {
            self.moving.push(Mover {
                kind,
                way,
                gone,
                speed,
                segment: k,
            });
        };
        match kind {
            Kind::Hydrogen => {
                for up in [-0.035, 0.035] {
                    let across = vec![[-gate, y + up], [gate, y + up]];
                    send(Kind::Proton, across, 0.0, 0.45);
                    let plate = 0.5 * (EDGES[4] + EDGES[5]);
                    let around = vec![
                        [-gate, y + up],
                        [-plate, y + up],
                        [-plate, WIRE],
                        [plate, WIRE],
                        [plate, y + up],
                        [gate, y + up],
                    ];
                    let lead = if up > 0.0 { 0.06 } else { 0.0 };
                    send(Kind::Electron, around, lead, 0.0);
                }
            }
            Kind::Oxygen => self.waiting[k].oxygen += 1,
            Kind::Proton => self.waiting[k].protons += 1,
            Kind::Electron => self.waiting[k].electrons += 1,
            Kind::Water | Kind::Nitrogen => {}
        }
        let w = &mut self.waiting[k];
        if w.oxygen >= 1 && w.protons >= 4 && w.electrons >= 4 {
            w.oxygen -= 1;
            w.protons -= 4;
            w.electrons -= 4;
            self.count[2] += 2;
            for up in [-0.05, 0.05] {
                self.placed += 1;
                let spread = (self.placed as f64 * 0.618_034).fract();
                let x = EDGES[3] + 0.05 + 0.10 * spread;
                self.moving.push(Mover {
                    kind: Kind::Water,
                    way: vec![[gate, y + up], [x, y + up - 0.05], [x, LOW - 0.42]],
                    gone: 0.0,
                    speed: 0.8,
                    segment: k,
                });
            }
        }
    }
}

fn length(way: &[[f64; 2]]) -> f64 {
    let part = |w: &[[f64; 2]]| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
    way.windows(2).map(part).sum()
}

/// Place at a distance along a way.
fn along(way: &[[f64; 2]], mut gone: f64) -> [f64; 2] {
    for w in way.windows(2) {
        let long = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        if gone < long {
            let u = gone / long;
            return [0, 1].map(|i| w[0][i] + u * (w[1][i] - w[0][i]));
        }
        gone -= long;
    }
    way[way.len() - 1]
}

impl HydrogenCell {
    fn spin(&self) -> f64 {
        0.5 * INERTIA * self.speed * self.speed
    }

    /// Runs cell and motor on by `dt` at a time of the film.
    fn run(&mut self, dt: f64, time: f64) {
        const PART: f64 = 1.0 / 960.0;
        let steps = (dt / PART).ceil().max(1.0);
        let h = dt / steps;
        for _ in 0..steps as usize {
            self.feed.cooling = 12.0 * (self.state.temperature - WARM);
            let load = Load::Against(DRIVE * self.speed, COIL);
            let before = self.state.tally;
            let step = self.cell.advance(&mut self.state, &self.feed, load, h);
            self.current = step.current;
            let brake = DRIVE * asked(time) * (self.speed / 0.5).tanh();
            let was = self.speed;
            self.speed = (was + h * (DRIVE * step.current - brake) / INERTIA).max(0.0);
            let middle = 0.5 * (was + self.speed);
            self.motor[0] += h * brake * middle;
            self.motor[1] += h * step.current * step.current * COIL;
            self.angle += h * middle;
            let total: f64 = self.state.density.iter().sum();
            let burnt = (self.state.tally.charge - before.charge) / (2.0 * FARADAY);
            let used: [f64; SEGMENTS] =
                std::array::from_fn(|k| burnt * self.state.density[k] / total.max(1e-9));
            self.balls.step(&self.feed, &used, step.current, h);
            let sum = self.state.losses.voltage();
            self.gap = self.gap.max((sum - self.state.voltage).abs());
        }
    }

    /// Oxygen over that of the fed air, in each segment.
    fn oxygen(&self) -> [f64; SEGMENTS] {
        std::array::from_fn(|k| {
            let [oxygen, nitrogen, _] = self.state.air[k];
            oxygen / (oxygen + nitrogen).max(1e-300) / AIR
        })
    }

    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        let balls = [
            (Kind::Hydrogen, "hydrogen"),
            (Kind::Oxygen, "oxygen in the air"),
            (Kind::Nitrogen, "nitrogen in the air"),
            (Kind::Proton, "protons"),
            (Kind::Electron, "electrons"),
            (Kind::Water, "water"),
        ];
        for (k, (kind, name)) in balls.into_iter().enumerate() {
            let place = Area(24 + 290 * (k % 3), 14 + 32 * (k / 3), 18, 18);
            sheet.fill(place, kind.colour());
            sheet.outline(place, tone::INK);
            sheet.text(place.0 + 28, place.1 - 1, name, tone::INK);
        }
        let area = Area(92, 112, 790, 278);
        let axes = Axes {
            x: (0.0, 25.0),
            y: (0.0, 1.2),
            x_ticks: &[0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
            y_ticks: &[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
        };
        let map = sheet.axes(area, &axes);
        let line = self.trace.iter().map(|p| (p[0], p[1]));
        sheet.curve(area, &map, line, 4.0, palette::VIOLET);
        let (x, y) = map(self.current, self.state.voltage);
        sheet.line(area, (x, y), (x, y), 16.0, tone::INK);
        sheet.text(98, 88, "voltage of the cell, V", tone::INK);
        sheet.text(760, 424, "current, A", tone::INK);

        let l = self.state.losses;
        let parts = [
            ("for the motor", l.voltage(), palette::VIOLET),
            ("to start the reactions", l.activation, palette::AMBER),
            ("in membrane and contacts", l.resistance, palette::TEAL),
            ("lack of gas at the catalyst", l.transport, palette::CORAL),
        ];
        sheet.text(
            24,
            474,
            format!("the full bar is the {:.2} V of the reaction", l.open),
            tone::INK,
        );
        let mut left = 24.0;
        for (_, part, colour) in parts {
            let wide = 858.0 * part.max(0.0) / l.open.max(1e-9);
            let (from, to) = (left as usize, (left + wide).round() as usize);
            sheet.fill(Area(from, 502, to.saturating_sub(from), 44), colour);
            left += wide;
        }
        for (k, (name, part, colour)) in parts.into_iter().enumerate() {
            let (x, y) = (24 + 430 * (k % 2), 562 + 32 * (k / 2));
            sheet.fill(Area(x, y + 2, 16, 16), colour);
            sheet.text(x + 26, y, format!("{part:.2} V {name}"), tone::INK);
        }

        sheet.text(
            24,
            668,
            format!(
                "oxygen left from inlet to outlet, %; air: {:.1} times what is needed",
                FED[0] / self.current.max(1.0)
            ),
            tone::INK,
        );
        let area = Area(92, 700, 790, 150);
        let axes = Axes {
            x: (0.0, SEGMENTS as f64),
            y: (0.0, 100.0),
            x_ticks: &[],
            y_ticks: &[0.0, 50.0, 100.0],
        };
        let map = sheet.axes(area, &axes);
        for (k, share) in self.oxygen().into_iter().enumerate() {
            let (left, top) = map(k as f64 + 0.12, 100.0 * share.clamp(0.0, 1.0));
            let (right, floor) = map(k as f64 + 0.88, 0.0);
            let place = Area(
                left as usize,
                top.round() as usize,
                (right - left) as usize,
                (floor - top).round().max(0.0) as usize,
            );
            sheet.fill(place, palette::CORAL);
        }
        sheet.text(
            24,
            884,
            "one ball = 10^19 simulated molecules, protons or electrons",
            tone::INK,
        );
        sheet.text(
            24,
            914,
            "how big the balls are and which way they take is only drawn",
            tone::INK,
        );
        sheet.into_panel("Where the voltage goes")
    }

    /// Plates, channels, porous layers, catalysts and membrane, cut open to the camera.
    fn draw_cell(&self, canvas: &mut Canvas) {
        let mut block = |x: [f64; 2], y: [f64; 2], z: [f64; 2], colour| {
            let mid = |v: [f64; 2]| 0.5 * (v[0] + v[1]);
            let half = |v: [f64; 2]| 0.5 * (v[1] - v[0]).abs();
            let pose = Transform::from_translation(Vec3::new(mid(x), mid(y), mid(z)));
            canvas.cuboid(pose, Vec3::new(half(x), half(y), half(z)), colour);
        };
        let whole = [LOW, HIGH];
        block([-EDGES[1], EDGES[1]], whole, [BACK, 0.0], palette::VIOLET);
        let oxygen = self.oxygen();
        for (side, plate) in [(-1.0, palette::TEAL), (1.0, palette::SKY)] {
            let span = |k: usize| [side * EDGES[k], side * EDGES[k + 1]];
            block(span(1), whole, [BACK, 0.02], palette::GRAPHITE);
            block(span(2), whole, [BACK, 0.0], palette::SAND);
            block(span(4), [LOW - 0.12, HIGH + 0.12], [BACK, 0.24], plate);
            for k in 0..SEGMENTS {
                let y = [height(k as f64 + 1.0), height(k as f64)];
                let share = if side < 0.0 {
                    let steam = self.state.fuel[k][1].min(0.35 * self.state.fuel[k][0]);
                    self.state.fuel[k][0] / (self.state.fuel[k][0] + steam).max(1e-300)
                } else {
                    oxygen[k]
                };
                let gas = if side < 0.0 {
                    palette::LIME
                } else {
                    palette::CORAL
                };
                let tint = palette::mix(palette::IVORY, gas, 0.62 * share.clamp(0.0, 1.0));
                block(span(3), y, [BACK, BACK + 0.12], tint);
            }
            for y in [[HIGH, HIGH + 0.12], [LOW - 0.12, LOW]] {
                block([side * EDGES[0], side * EDGES[3]], y, [BACK, 0.24], plate);
                block(span(3), y, [BACK, BACK + 0.12], palette::STEEL);
            }
            for y in [[HIGH + 0.12, HIGH + 0.36], [LOW - 0.42, LOW - 0.12]] {
                for x in [EDGES[3] - 0.04, EDGES[4]] {
                    let x = [side * x, side * (x + 0.04)];
                    block(x, y, [BACK, 0.16], palette::STEEL);
                }
                block(span(3), y, [BACK, BACK + 0.04], palette::STEEL);
            }
            block(
                [side * (EDGES[5] - 0.16), side * EDGES[5]],
                [0.0, LOW - 0.12],
                [BACK, 0.24],
                palette::GRAPHITE,
            );
        }
        // Grains of platinum on the catalysts.
        for side in [-1.0, 1.0] {
            for k in 0..44 {
                let y = LOW + (HIGH - LOW) * (f64::from(k) + 0.5) / 44.0;
                let x = EDGES[1] + 0.018 + 0.044 * (f64::from(k) * 0.618_034).fract();
                canvas.dot(Vec3::new(side * x, y, 0.022), 0.011, palette::STEEL);
            }
        }
    }

    /// Wire over the top with the motor and its turning disc.
    fn draw_motor(&self, canvas: &mut Canvas) {
        let plate = 0.5 * (EDGES[4] + EDGES[5]);
        let z = -0.02;
        for side in [-1.0, 1.0] {
            let line = [
                Vec3::new(side * plate, HIGH + 0.12, z),
                Vec3::new(side * plate, WIRE, z),
                Vec3::new(side * 0.20, WIRE, z),
            ];
            canvas.polyline(&line, 0.050, palette::BRICK);
        }
        let middle = Vec3::new(0.0, WIRE, 0.0);
        let at = |z: f64| middle + Vec3::Z * z;
        canvas.rod(at(-0.42), at(0.06), 0.20, 48, palette::ROSE);
        canvas.rod(at(0.06), at(0.24), 0.045, 24, palette::STEEL);
        for side in [-1.0, 1.0] {
            let half = Vec3::new(0.035, 0.5 * (WIRE - HIGH - 0.12), 0.12);
            let pose = Vec3::new(side * 0.13, 0.5 * (WIRE + HIGH + 0.12), -0.18);
            canvas.cuboid(Transform::from_translation(pose), half, palette::ROSE);
        }
        canvas.rod(at(0.18), at(0.23), 0.25, 64, palette::AMBER);
        for k in 0..3 {
            let turn = Quat::from_rotation_z(self.angle + TAU * f64::from(k) / 3.0);
            let spoke = Transform::new(at(0.235) + turn * Vec3::Y * 0.13, turn);
            let colour = if k == 0 {
                palette::GRAPHITE
            } else {
                palette::IVORY
            };
            canvas.cuboid(spoke, Vec3::new(0.028, 0.10, 0.012), colour);
        }
        canvas.rod(at(0.23), at(0.27), 0.06, 24, palette::GRAPHITE);
    }

    fn draw_balls(&self, canvas: &mut Canvas) {
        let mut ball = |kind: Kind, [x, y]: [f64; 2]| {
            let (r, colour) = (kind.radius(), kind.colour());
            // Electrons in a plate are drawn in front of it.
            let plate = kind == Kind::Electron && x.abs() > EDGES[4] && y < HIGH + 0.14;
            let at = Vec3::new(x, y, if plate { 0.28 } else { FRONT });
            match kind {
                Kind::Hydrogen | Kind::Oxygen | Kind::Nitrogen => {
                    let turn = Vec3::new((9.0 * x).cos(), (9.0 * x).sin(), 0.0) * (0.75 * r);
                    canvas.dot(at + turn, r, colour);
                    canvas.dot(at - turn, r, colour);
                }
                _ => canvas.dot(at, r, colour),
            }
        };
        for b in &self.balls.drifting {
            ball(b.kind, [b.x, b.y]);
        }
        for m in &self.balls.moving {
            ball(m.kind, along(&m.way, m.gone));
        }
        let gate = 0.5 * (EDGES[1] + EDGES[2]);
        for (k, w) in self.balls.waiting.iter().enumerate() {
            let y = height(k as f64 + 0.5);
            let groups = [
                (Kind::Oxygen, w.oxygen, 0.06),
                (Kind::Proton, w.protons, -0.03),
                (Kind::Electron, w.electrons, 0.0),
            ];
            for (kind, count, x) in groups {
                for j in 0..count.min(6) {
                    ball(kind, [gate + x, y + 0.045 * (j as f64 - 1.5)]);
                }
            }
        }
    }
}

impl Scene for HydrogenCell {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.run(dt, self.time);
        self.time += dt;
        self.peak = self.peak.max(self.current);
        let now = [self.current, self.state.voltage];
        let far = |p: &[f64; 2]| (p[0] - now[0]).abs() > 0.05 || (p[1] - now[1]).abs() > 0.002;
        if self.trace.last().is_none_or(far) {
            self.trace.push(now);
        }
        Ok(())
    }

    fn moments(&self) -> usize {
        ((self.speed / (30.0 * 0.12)).ceil() as usize).clamp(1, 16)
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        canvas.hero(|canvas| {
            self.draw_cell(canvas);
            self.draw_motor(canvas);
            self.draw_balls(canvas);
        });
        canvas.panel_with(|| self.plots());
        canvas.text("real speed of cell and motor");
        canvas.text(format!(
            "{:4.1} A, {:.2} V, {:4.1} W",
            self.current,
            self.state.voltage,
            self.current * self.state.voltage
        ));
        canvas.text(format!("motor {:3.0} turns/min", self.speed * 60.0 / TAU));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.state.voltage.is_finite()
                && self.speed.is_finite()
                && self.state.temperature.is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let (s, b) = (&self.state.tally, &self.begun);
        let now = self.cell.held(&self.state);
        let charge = s.charge - b.tally.charge;
        let used = charge / (2.0 * FARADAY) + s.seeped - b.tally.seeped;
        let gains = [-used, -0.5 * used, 0.0, used];
        let off = |k: usize| {
            let fed = s.fed[k] - b.tally.fed[k];
            let kept = now[k] - b.held[k] + s.left[k] - b.tally.left[k];
            1e6 * ((fed + gains[k] - kept) / fed).abs()
        };
        let electric = s.electric - b.tally.electric;
        let kept = self.cell.stored(&self.state) - b.stored;
        let energy = s.enthalpy_in
            - b.tally.enthalpy_in
            - (s.enthalpy_out - b.tally.enthalpy_out)
            - (s.cooling - b.tally.cooling)
            - electric
            - kept;
        let work = self.motor[0] + self.motor[1] + self.spin() - b.spin;
        let balls = |k: usize, amount: f64| (self.balls.count[k] as f64 - amount / UNIT).abs();
        let burnt = charge / (2.0 * FARADAY);
        vec![
            Check::at_most("hydrogen not accounted for", off(0), 0.01, "ppm"),
            Check::at_most("oxygen not accounted for", off(1), 0.01, "ppm"),
            Check::at_most("water not accounted for", off(3), 0.01, "ppm"),
            Check::at_most(
                "energy not accounted for / electric energy",
                1e6 * (energy / electric).abs(),
                0.01,
                "ppm",
            ),
            Check::at_most(
                "work, heat and motion of the motor / electric energy",
                100.0 * (work / electric - 1.0).abs(),
                0.5,
                "%",
            ),
            Check::at_most(
                "sum of the voltage bar / voltage of the cell",
                1e3 * self.gap,
                0.001,
                "mV",
            ),
            Check::at_most("hydrogen balls / simulated", balls(0, burnt), 10.0, "balls"),
            Check::at_most(
                "oxygen balls / simulated",
                balls(1, 0.5 * burnt),
                10.0,
                "balls",
            ),
            Check::at_most(
                "highest current / current the oxygen lasts for",
                100.0 * self.peak / FED[0],
                100.5,
                "%",
            ),
        ]
    }
}
