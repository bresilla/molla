//! Film time of a fast machine: slow at first, then faster by the same factor
//! every second until it runs at real speed.

use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;

/// Turn of the shaft between two moments of a blurred video frame.
const TURN: f64 = 0.10;
/// Factor at which the video frames begin to run into each other.
const EVEN: f64 = 5.0;
const FRAME: f64 = 1.0 / 30.0;

#[derive(Clone, Copy, Debug)]
pub struct Pace {
    /// How many times slower than real time the film begins.
    slow: f64,
    /// Seconds of film at that speed, and seconds to real speed.
    hold: f64,
    ramp: f64,
    /// Seconds of film so far.
    film: f64,
}

impl Pace {
    pub const fn new(slow: f64, hold: f64, ramp: f64) -> Self {
        Self {
            slow,
            hold,
            ramp,
            film: 0.0,
        }
    }

    /// How much of the way to real speed is done.
    pub fn ramped(&self) -> f64 {
        ((self.film - self.hold) / self.ramp).clamp(0.0, 1.0)
    }

    pub fn factor(&self) -> f64 {
        self.slow.powf(1.0 - self.ramped())
    }

    /// Moves on by `dt` seconds of the simulation.
    pub fn advance(&mut self, dt: f64) {
        self.film += dt * self.factor();
    }

    /// Seconds of film so far.
    pub fn film(&self) -> f64 {
        self.film
    }

    /// The slow part is over.
    pub fn quick(&self) -> bool {
        self.film > self.hold
    }

    /// Simulated time from the start to the end of the slow part, and to real speed.
    pub fn marks(&self) -> [f64; 2] {
        let slow = self.hold / self.slow;
        [
            slow,
            slow + self.ramp / self.slow.ln() * (1.0 - 1.0 / self.slow),
        ]
    }

    /// Moments that a video frame averages when the shaft turns at `speed`.
    pub fn moments(&self, speed: f64) -> usize {
        let turn = speed.abs() * FRAME / self.factor();
        ((turn / TURN).ceil() as usize).clamp(1, 128)
    }

    /// Weight of the last video frame: a cycle takes two frames at real speed, so that its
    /// colours would flicker. It grows over the last part of the speed-up.
    pub fn afterglow(&self) -> f64 {
        let near = 1.0 - (self.factor().ln() / EVEN.ln()).clamp(0.0, 1.0);
        near * near * (3.0 - 2.0 * near)
    }

    pub fn words(&self) -> String {
        match self.factor() {
            f if f < 1.05 => "real speed".into(),
            f if f < 9.5 => format!("{f:.1} times slower"),
            f => format!("{f:.0} times slower"),
        }
    }
}

/// Torque of the brake and power of the shaft since the speed-up began.
#[derive(Default)]
pub struct History {
    /// Time in s, torque in N m and power in kW.
    points: Vec<[f64; 3]>,
}

impl History {
    /// Length of the shown time.
    const SHOWN: f64 = 11.0;

    pub fn push(&mut self, time: f64, torque: f64, speed: f64) {
        if self.points.last().is_some_and(|p| time < p[0] + 0.01) {
            return;
        }
        self.points.push([time, torque, 1e-3 * torque * speed]);
    }

    /// Both curves over an axis with these ticks, the last of which is its end.
    pub fn draw(&self, sheet: &mut Sheet, area: Area, ticks: &[f64]) {
        let begun = self.points.first().map_or(0.0, |p| p[0]);
        let axes = Axes {
            x: (0.0, Self::SHOWN),
            y: (0.0, ticks.last().copied().unwrap_or(1.0)),
            x_ticks: &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
            y_ticks: ticks,
        };
        let map = sheet.axes(area, &axes);
        for (column, colour) in [(1, palette::VIOLET), (2, palette::CORAL)] {
            let line = self.points.iter().map(|p| (p[0] - begun, p[column]));
            sheet.curve(area, &map, line, 4.0, colour);
        }
        let words = [
            (area.0, "torque of the brake, N m", palette::VIOLET),
            (area.0 + 330, "power of the shaft, kW", palette::CORAL),
        ];
        for (x, name, colour) in words {
            sheet.fill(Area(x, area.1 - 20, 14, 14), colour);
            sheet.text(x + 24, area.1 - 22, name, tone::INK);
        }
        let below = area.1 + area.3 + 32;
        sheet.text(area.0 + 500, below, "seconds since speeding up", tone::INK);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn film_runs_slow_then_steadily_faster_then_at_real_speed() {
        let mut pace = Pace::new(100.0, 2.0, 4.0);
        let marks = pace.marks();
        let (mut time, mut factors) = (0.0, Vec::new());
        for _ in 0..240 {
            let dt = FRAME / pace.factor();
            for _ in 0..50 {
                pace.advance(dt / 50.0);
            }
            time += dt;
            factors.push(pace.factor());
        }
        assert_eq!((factors[50], factors[200]), (100.0, 1.0));
        // A frame keeps the length it has at its start, so each divides the factor by this.
        let fall = 1.0 + FRAME * 100.0_f64.ln() / 4.0;
        let halfway = 100.0 * fall.powi(-60);
        assert!((factors[119] - halfway).abs() < 0.3, "{}", factors[119]);
        // The frames after the slow part and the ramp run at real speed.
        let left = (180.0 - 100.0_f64.ln() / fall.ln()) * FRAME;
        assert!((time - marks[1] - left).abs() < 0.05, "{time} {marks:?}");
        assert!((marks[1] - 0.02 - 4.0 * 0.99 / 100.0_f64.ln()).abs() < 1e-12);
    }
}
