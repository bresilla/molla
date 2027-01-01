use super::flag::Flag;
use super::grass::{self, Grass};
use crate::contact::pea_crop::between_shots;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::render::draw::Camera;
use molla_wind::{Gust, GustShape, Wind, WindSpec};

pub const SPEC: Spec = Spec {
    name: "wind_meadow",
    about: "Each blade bends and each flag stretches when the gust reaches it.",
    look_for: "the golden band of bent blades enters at the left and crosses the meadow at 7 m/s; the three flags hang half down in the calm wind and stretch one after another as the gust passes, as the graph shows. The camera then moves in to the height of the grass for the second gust. The eddies drift more slowly than the gusts, so no two flags feel the same wind. Every simulated blade asks the library's wind field for the air at its own place, every flag for that at its middle. A blade is a flat strip of 0.2 kg/m2, clamped at its foot, that bends over its flat side only and catches the wind by how it faces it; 18 000 blades are computed, each drawn as ten that bend with it.",
    view: View::Fixed(VIEW),
    seconds: 14.0,
    limits: Limits {
        budget: 600.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const VIEW: Camera = camera([0.3, 0.66, 0.0], 9.2, -0.12, 0.2);
/// View from the height of the grass, and when the camera moves there and back (s).
const CLOSE: Camera = camera([-0.42, 0.72, 0.0], 3.3, -0.06, 0.02);
const IN: [f64; 2] = [4.6, 7.6];
const OUT: [f64; 2] = [9.8, 12.2];
/// Mean wind 10 m over the ground (m/s).
const SPEED: f64 = 5.0;
/// Speed at which the gusts travel (m/s).
const GUST_SPEED: f64 = 7.0;
/// Ends of the meadow along and across the wind (m) and the number of simulated blades.
const ENDS: [[f64; 2]; 2] = [[-8.4, 8.4], [-8.0, 6.4]];
const BLADES: usize = 18_000;
const DT: f64 = 1.0 / 120.0;
/// Steps of the grass between two of a flag.
const FLAG_STEPS: usize = 2;
/// Places of the flags along and across the wind, the height of the posts and of the gauges (m).
const POSTS: [[f64; 2]; 3] = [[-3.3, -0.4], [-0.1, 0.0], [3.1, -0.7]];
const POST: f64 = 1.7;
const GAUGE: f64 = 1.45;
/// Wind at a gauge between the calm and the strongest one of the first gust (m/s).
const HALF: f64 = 7.0;
const COLOURS: [Color32; 3] = [palette::VIOLET, palette::AMBER, palette::SKY];

struct Meadow {
    wind: Wind,
    grass: Grass,
    flags: Vec<Flag>,
    steps: i64,
    /// Wind speed at each gauge and sag of each flag (m), every step.
    gauges: [Vec<f64>; 3],
    sags: [Vec<f64>; 3],
}

fn build() -> Result<Box<dyn Scene>> {
    let gust = |arrival, strength| Gust {
        shape: GustShape::Pulse,
        wind: Vec3::X * strength,
        velocity: Vec3::X * GUST_SPEED,
        arrival,
        length: 8.0,
        height: 25.0,
    };
    let wind = Wind::new(WindSpec {
        turbulence: 0.2,
        seed: 4,
        gusts: vec![gust(2.8, 13.0), gust(7.9, 14.0), gust(11.9, 11.0)],
        ..WindSpec::new(Vec3::X * SPEED, Vec3::Y)
    })?;
    let [x, z] = ENDS;
    let flags = POSTS
        .into_iter()
        .zip(COLOURS)
        .map(|([x, z], colour)| Flag::new(Vec3::new(x, 0.0, z), POST, colour))
        .collect::<Result<_>>()?;
    let mut meadow = Meadow {
        wind,
        grass: Grass::new(&[VIEW, CLOSE], x, z, BLADES, 0.36, 3.4),
        flags,
        steps: -(3.0 / DT) as i64,
        gauges: Default::default(),
        sags: Default::default(),
    };
    while meadow.steps < 0 {
        meadow.advance()?;
    }
    meadow.gauges = Default::default();
    meadow.sags = Default::default();
    Ok(Box::new(meadow))
}

fn gauge([x, z]: [f64; 2]) -> Vec3 {
    Vec3::new(x, GAUGE, z)
}

impl Meadow {
    fn time(&self) -> f64 {
        self.steps as f64 * DT
    }

    fn advance(&mut self) -> Result<()> {
        let time = self.time();
        self.grass.advance(&self.wind, time, DT);
        if self.steps % FLAG_STEPS as i64 == 0 {
            for flag in &mut self.flags {
                flag.advance(&self.wind, time, DT * FLAG_STEPS as f64)?;
            }
        }
        self.steps += 1;
        for (list, post) in self.gauges.iter_mut().zip(POSTS) {
            list.push(self.wind.at(gauge(post), self.steps as f64 * DT).length());
        }
        for (list, flag) in self.sags.iter_mut().zip(&self.flags) {
            list.push(flag.sag()?);
        }
        Ok(())
    }

    fn graph(&self) -> Panel {
        let mut sheet = Sheet::new(600, 800);
        sheet.text(20, 14, "m/s", tone::INK);
        let area = Area(60, 44, 520, 600);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 15.0),
            x_ticks: &[2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            y_ticks: &[0.0, 5.0, 10.0],
        };
        let map = sheet.axes(area, &axes);
        for (list, colour) in self.gauges.iter().zip(COLOURS) {
            let points = list.iter().enumerate().step_by(2);
            let points = points.map(|(i, &v)| ((i + 1) as f64 * DT, v));
            sheet.curve(area, &map, points, 2.5, colour);
        }
        sheet.text(500, 676, "time, s", tone::INK);

        sheet.text(20, 724, "Tips:  at rest", tone::INK);
        let bar = 30;
        for i in 0..bar {
            let tilt = f64::from(i as u32) / (bar - 1) as f64 * grass::FULL;
            sheet.fill(Area(180 + 6 * i, 724, 6, 22), grass::colour(tilt));
        }
        let most = format!("bent {:.0} degrees", grass::FULL.to_degrees());
        sheet.text(376, 724, most, tone::INK);
        sheet.into_panel("Wind at each flag")
    }

    /// Time at which the first gust has brought half of its wind to flag `i` (s).
    fn arrival(&self, i: usize) -> f64 {
        let step = self.gauges[i].iter().position(|&speed| speed > HALF);
        step.map_or(f64::NAN, |step| (step + 1) as f64 * DT)
    }

    /// Sag of flag `i` just before the first gust, and the least one while it passes (m).
    fn rise(&self, i: usize) -> [f64; 2] {
        let step = |time: f64| ((time / DT) as usize).min(self.sags[i].len());
        let arrival = self.arrival(i);
        let before = self.sags[i][..step(arrival - 0.5)].last().copied();
        let during = self.sags[i][step(arrival - 0.2)..step(arrival + 1.3)].iter();
        [
            before.unwrap_or(f64::NAN),
            during.copied().fold(f64::INFINITY, f64::min),
        ]
    }
}

impl Scene for Meadow {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.advance()?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let time = self.time();
        let view = if time < 0.5 * (IN[1] + OUT[0]) {
            between_shots([VIEW, CLOSE], IN, time)
        } else {
            between_shots([CLOSE, VIEW], OUT, time)
        };
        canvas.camera = Some(view);
        self.grass.draw(canvas, &view);
        for flag in &self.flags {
            flag.draw(canvas);
        }
        let names = ["violet", "orange", "blue  "];
        for (name, list) in names.iter().zip(&self.gauges) {
            let speed = reading(list.last().copied(), 5, 1);
            canvas.text(format!("wind at the {name} flag {speed} m/s"));
        }
        canvas.side = Some(1.0 / 3.0);
        canvas.panel_with(|| self.graph());
    }

    fn sample(&self) -> Result<Sample> {
        let mut finite = self.grass.is_finite();
        for flag in &self.flags {
            finite &= flag.is_finite()?;
        }
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let peak = |i: usize| self.gauges[i].iter().copied().fold(0.0, f64::max);
        let lean = self.grass.lean().to_degrees();
        let late = self.arrival(2) - self.arrival(0);
        let rises = (0..3).map(|i| self.rise(i)).map(|[a, b]| a - b);
        vec![
            Check::at_most(
                "delay of the gust from the violet to the blue flag off 0.91 s",
                (late - (POSTS[2][0] - POSTS[0][0]) / GUST_SPEED).abs(),
                0.3,
                "s",
            ),
            Check::at_least("strongest wind at the violet flag", peak(0), 10.0, "m/s"),
            Check::at_most("bending of a tip at the end", lean, 120.0, "deg"),
            Check::at_least(
                "rise of a flag's free edge in the gust",
                rises.fold(f64::INFINITY, f64::min),
                0.1,
                "m",
            ),
        ]
    }
}
