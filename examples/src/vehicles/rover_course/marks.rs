//! What each part of the course is judged by.

use super::way::Part;
use crate::harness::prelude::*;
use crate::vehicles::rover::layout::LAYOUT;
use crate::vehicles::rover::machine::TRAVEL;

/// Sums over the time the rover spends on one part.
#[derive(Clone, Copy, Debug)]
pub struct Tally {
    pub time: f64,
    pub way: f64,
    /// Lowest and highest travel of each wheel (m), and the time each spends on a stop (s).
    pub travel: [[f64; 2]; 4],
    pub stopped: [f64; 4],
    pub lean: f64,
    /// Sliding of the tread over what it stands on, added up over all wheels and time (m).
    pub slid: f64,
}

impl Default for Tally {
    fn default() -> Self {
        Self {
            time: 0.0,
            way: 0.0,
            travel: [[f64::INFINITY, f64::NEG_INFINITY]; 4],
            stopped: [0.0; 4],
            lean: 0.0,
            slid: 0.0,
        }
    }
}

impl Tally {
    pub fn add(&mut self, h: f64, speed: f64, travel: [f64; 4], lean: f64, slip: f64) {
        self.time += h;
        self.way += speed * h;
        self.lean = self.lean.max(lean.abs());
        self.slid += slip * h;
        for k in 0..4 {
            let [low, high] = &mut self.travel[k];
            (*low, *high) = (low.min(travel[k]), high.max(travel[k]));
            if travel[k] < -TRAVEL[0] || travel[k] > TRAVEL[1] {
                self.stopped[k] += h;
            }
        }
    }

    pub fn speed(&self) -> f64 {
        self.way / self.time.max(1e-9)
    }

    /// Smallest range of travel among the wheels (m).
    pub fn least_range(&self) -> f64 {
        self.travel
            .iter()
            .map(|t| t[1] - t[0])
            .fold(f64::INFINITY, f64::min)
    }

    pub fn most_stopped(&self) -> f64 {
        self.stopped.iter().fold(0.0, |m: f64, s| m.max(*s)) / self.time.max(1e-9)
    }

    /// Mean sliding of one wheel per way driven.
    pub fn slip(&self) -> f64 {
        self.slid / 4.0 / self.way.max(1e-9)
    }
}

pub const PARTS: [Part; 7] = [
    Part::Rocks,
    Part::Swing,
    Part::Spin,
    Part::Logs,
    Part::Down,
    Part::Up,
    Part::Plank,
];

/// Highest step (m) an axle climbs that carries the share `load` of the weight, at friction
/// `mu`, while the other axle pushes on level ground with all its friction.
///
/// The edge of the step meets the tread at `angle` from the lowest point. The edge pushes with
/// `N` toward the hub and `mu N` along the tread; its level part must hold the push `mu R` of
/// the other axle, its upright part carries the load:
/// `N (sin a - mu cos a) = mu R`, `N (cos a + mu sin a) = load W`, `R = (1 - load) W`.
pub fn highest_step(load: f64, mu: f64) -> f64 {
    let can = |angle: f64| {
        let (sin, cos) = angle.sin_cos();
        let back = sin - mu * cos;
        back <= 0.0 || mu * (1.0 - load) * (cos + mu * sin) >= load * back
    };
    let (mut low, mut high) = (0.0, std::f64::consts::FRAC_PI_2);
    if can(high) {
        return LAYOUT.radius;
    }
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if can(middle) {
            low = middle
        } else {
            high = middle
        }
    }
    LAYOUT.radius * (1.0 - low.cos())
}

/// Share of the weight on the rear axle when the rover, its centre of mass `height` above the
/// ground, stands nose up at `pitch`.
pub fn rear_load(height: f64, pitch: f64) -> f64 {
    0.5 + height * pitch.tan() / (2.0 * LAYOUT.reach)
}

pub fn speed_check(name: &str, tally: &Tally, wanted: f64) -> Check {
    let off = 100.0 * (tally.speed() / wanted - 1.0);
    Check::within(format!("{name}: mean speed off the plan"), off, 5.0, "%")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn climbing_by_hand() {
        // At friction 1 and half the load an axle climbs a step as high as its radius.
        assert!((highest_step(0.5, 1.0) - LAYOUT.radius).abs() < 1e-9);
        let rear = rear_load(0.29, 18.0_f64.to_radians());
        assert!((rear - 0.605).abs() < 2e-3, "{rear}");
        let step = highest_step(rear, 1.0);
        assert!((step - 0.159).abs() < 2e-3, "{step}");
        assert!(
            highest_step(rear, 0.7) < 0.14,
            "{}",
            highest_step(rear, 0.7)
        );
    }
}
