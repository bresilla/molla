use super::grass::Grass;
use crate::drones::drone_orchard::drone_asset;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_solvers::airflow::{Quadrotor, QuadrotorConfig};
use molla_solvers::devices::{CopterCommand, CopterLimits};
use molla_wind::{Gust, GustShape, Wind, WindSpec};

pub const SPEC: Spec = Spec {
    name: "wind_drones",
    about: "One drone holds its place in the wind, the other only its height.",
    look_for: "both drones start side by side over their pads, leaning into the wind. At 3 s the blue one stops holding its place and only keeps level at its height, as a drone with a barometer does: the wind carries it off, faster when the gust comes. The red one leans further into the gust and stays. The bent grass shows the gust before it reaches them.",
    view: View::Fixed(VIEW),
    seconds: 9.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const VIEW: crate::render::draw::Camera = camera([1.9, 1.5, -0.2], 10.0, -1.2, 0.22);
/// Mean wind 10 m over the ground (m/s).
const SPEED: f64 = 9.0;
const HEIGHT: f64 = 2.5;
/// Places of the two drones across the wind (m).
const ROWS: [f64; 2] = [-1.6, 1.6];
const COLOURS: [Color32; 2] = [palette::CORAL, palette::SKY];
/// Time at which the second drone lets go of its place (s).
const LET_GO: f64 = 3.0;
/// Climb rate the second drone then asks for, per height it is off (1/s) and per sum of that over
/// time (1/s²).
const HEIGHT_GAINS: [f64; 2] = [1.5, 0.8];
/// Air speed (m/s) and lean (deg) at which drag and rotor forces balance the weight of a drone at
/// rest, calculated apart from the solver.
const BALANCE: [[f64; 2]; 10] = [
    [0.0, 0.0],
    [2.0, 1.0],
    [4.0, 2.3],
    [6.0, 3.8],
    [8.0, 5.5],
    [10.0, 7.5],
    [12.0, 9.7],
    [14.0, 12.0],
    [16.0, 14.5],
    [18.0, 17.0],
];
const DT: f64 = 1.0 / 240.0;
const GRASS_STEPS: usize = 2;

struct Pair {
    wind: Wind,
    drones: [Quadrotor; 2],
    grass: Grass,
    time: f64,
    /// Lean of each drone (deg), every step.
    leans: [Vec<f64>; 2],
    /// Way of each drone from its place (m) and the wind there (m/s), every step.
    ways: [Vec<f64>; 2],
    winds: [Vec<f64>; 2],
    /// Height the second drone was off, summed over time (m s).
    missing: f64,
    /// Lowest height of either drone so far (m).
    lowest: f64,
    /// Lean predicted for the first drone from the mean wind of the last second at its pad (deg),
    /// every step of the scene, and the greatest one for the gust without eddies.
    predicted: Vec<f64>,
    planned: f64,
}

fn start(row: usize) -> Vec3 {
    Vec3::new(0.0, HEIGHT, ROWS[row])
}

fn balance(speed: f64) -> f64 {
    let i = BALANCE
        .partition_point(|b| b[0] <= speed)
        .clamp(1, BALANCE.len() - 1);
    let [[low, a], [high, b]] = [BALANCE[i - 1], BALANCE[i]];
    a + (b - a) * (speed - low) / (high - low)
}

fn build() -> Result<Box<dyn Scene>> {
    let spec = WindSpec {
        turbulence: 0.12,
        seed: 6,
        gusts: vec![Gust {
            shape: GustShape::Pulse,
            wind: Vec3::X * 8.0,
            velocity: Vec3::X * SPEED,
            arrival: 4.0,
            length: 42.0,
            height: 25.0,
        }],
        ..WindSpec::new(Vec3::X * SPEED, Vec3::Y)
    };
    let steps = (SPEC.seconds / DT) as i32;
    let second = (1.0 / DT) as i32;
    let even = Wind::new(WindSpec {
        turbulence: 0.0,
        ..spec.clone()
    })?;
    let speed = |wind: &Wind, step: i32| wind.at(start(0), f64::from(step) * DT).length();
    let planned = (0..steps).map(|i| balance(speed(&even, i)));
    let planned = planned.fold(0.0, f64::max);
    let wind = Wind::new(spec)?;
    let arriving: Vec<f64> = (-second..steps).map(|i| speed(&wind, i)).collect();
    let predicted = arriving
        .windows(second as usize)
        .map(|w| balance(w.iter().sum::<f64>() / w.len() as f64))
        .collect();
    let config = QuadrotorConfig {
        flight_limits: CopterLimits {
            max_speed: 6.0,
            attitude_frequency: 9.0,
            ..CopterLimits::default()
        },
        ..QuadrotorConfig::default()
    };
    let mut drones = [
        Quadrotor::new(start(0), config)?,
        Quadrotor::new(start(1), config)?,
    ];
    for drone in &mut drones {
        drone.world.devices.aero.set_wind(wind.clone())?;
        drone.world.devices.aero.set_time(-6.0);
    }
    let mut pair = Pair {
        wind,
        drones,
        grass: Grass::new(&[VIEW], [-8.0, 34.0], [-14.0, 14.0], 14_000, 0.45, 4.2),
        time: -6.0,
        leans: Default::default(),
        ways: Default::default(),
        winds: Default::default(),
        missing: 0.0,
        lowest: HEIGHT,
        predicted,
        planned,
    };
    while pair.time < -0.5 * DT {
        pair.advance()?;
    }
    pair.time = 0.0;
    pair.leans = Default::default();
    pair.ways = Default::default();
    pair.winds = Default::default();
    pair.lowest = HEIGHT;
    Ok(Box::new(pair))
}

impl Pair {
    fn advance(&mut self) -> Result<()> {
        for (row, drone) in self.drones.iter_mut().enumerate() {
            if row == 1 && self.time >= LET_GO {
                let off = HEIGHT - drone.pose()?.position.y;
                self.missing += off * DT;
                let level = CopterCommand::Attitude {
                    roll: 0.0,
                    pitch: 0.0,
                    yaw_rate: 0.0,
                    climb: HEIGHT_GAINS[0] * off + HEIGHT_GAINS[1] * self.missing,
                };
                drone
                    .world
                    .devices
                    .copters
                    .command(drone.controller, level)?;
            } else {
                drone.hold(start(row), 3.0)?;
            }
            drone.world.step(DT)?;
            let up = drone.pose()?.rotation * Vec3::Z;
            self.leans[row].push(up.y.clamp(-1.0, 1.0).acos().to_degrees());
        }
        self.time += DT;
        for row in 0..2 {
            let place = self.drones[row].pose()?.position;
            self.lowest = self.lowest.min(place.y);
            self.ways[row].push(place.distance(start(row)));
            self.winds[row].push(self.wind.at(place, self.time).length());
        }
        let step = (self.time / DT).round() as i64;
        if step % GRASS_STEPS as i64 == 0 {
            self.grass
                .advance(&self.wind, self.time, DT * GRASS_STEPS as f64);
        }
        Ok(())
    }

    fn graphs(&self) -> Panel {
        let mut sheet = Sheet::new(600, 800);
        let rows: [(&str, &[Vec<f64>; 2], f64, &[f64]); 2] = [
            ("Lean, degrees", &self.leans, 16.0, &[0.0, 5.0, 10.0, 15.0]),
            (
                "Moved from its pad, m",
                &self.ways,
                30.0,
                &[0.0, 10.0, 20.0],
            ),
        ];
        for (i, (title, lists, top, ticks)) in rows.into_iter().enumerate() {
            let y = 14 + 392 * i;
            sheet.text(20, y, title, tone::INK);
            let area = Area(60, y + 34, 520, 300);
            let axes = Axes {
                x: (0.0, SPEC.seconds),
                y: (0.0, top),
                x_ticks: &[0.0, 2.0, 4.0, 6.0, 8.0],
                y_ticks: ticks,
            };
            let map = sheet.axes(area, &axes);
            if i == 0 {
                let points = self.predicted.iter().enumerate().step_by(4);
                let points = points.map(|(k, &v)| (k as f64 * DT, v));
                sheet.curve(area, &map, points, 5.0, palette::STEEL);
                sheet.text(236, y, "grey: predicted from the wind", tone::INK);
            }
            for (list, colour) in lists.iter().zip(COLOURS) {
                let points = list.iter().enumerate().step_by(4);
                let points = points.map(|(k, &v)| ((k + 1) as f64 * DT, v));
                sheet.curve(area, &map, points, 2.5, colour);
            }
        }
        sheet.into_panel("Blue lets go of its place at 3 s")
    }
}

impl Scene for Pair {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.advance()?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.grass.draw(canvas, &VIEW);
        for (row, drone) in self.drones.iter().enumerate() {
            let pad = start(row).with_y(0.6);
            canvas.cylinder(pad.with_y(0.0), pad, 0.06, palette::IVORY);
            canvas.cylinder(pad, pad + Vec3::Y * 0.04, 0.6, COLOURS[row]);
            canvas
                .triangles
                .extend(drone_asset::flying(drone, COLOURS[row]));
        }
        for (row, name) in ["red drone ", "blue drone"].iter().enumerate() {
            canvas.text(format!(
                "{name}  wind {} m/s   leans {} deg   {} m from its pad",
                reading(self.winds[row].last().copied(), 4, 1),
                reading(self.leans[row].last().copied(), 4, 1),
                reading(self.ways[row].last().copied(), 5, 2)
            ));
        }
        canvas.side = Some(1.0 / 3.0);
        canvas.panel_with(|| self.graphs());
    }

    fn sample(&self) -> Result<Sample> {
        let mut finite = true;
        for drone in &self.drones {
            finite &= drone.pose()?.position.is_finite() && drone.velocity()?.is_finite();
        }
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let most = |list: &[f64]| list.iter().copied().fold(0.0, f64::max);
        let early = &self.leans[0][..self.leans[0].len().min((LET_GO / DT) as usize)];
        let mean = |list: &[f64]| list.iter().sum::<f64>() / list.len() as f64;
        let before = mean(early) - mean(&self.predicted[..early.len()]);
        let expected = most(&self.predicted);
        let away = self.ways[1].last().copied().unwrap_or(f64::NAN);
        let gust = most(&self.leans[0]);
        vec![
            Check::at_most("red drone from its place", most(&self.ways[0]), 0.6, "m"),
            Check::at_least("blue drone from its place at the end", away, 5.0, "m"),
            Check::at_least("lowest height of either drone", self.lowest, 2.0, "m"),
            Check::at_most(
                "mean lean of the red drone before the gust off the predicted one",
                before.abs(),
                1.0,
                "deg",
            ),
            Check::at_most(
                format!(
                    "largest lean of the red drone, {gust:.1}, off {expected:.1} predicted from the wind \
                     (without eddies {:.1})",
                    self.planned
                ),
                (gust - expected).abs(),
                2.5,
                "deg",
            ),
        ]
    }
}
