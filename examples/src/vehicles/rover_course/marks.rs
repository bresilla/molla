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

/// The rover with its rear wheels at the foot of the last step up, by hand.
pub struct LastStep {
    /// Friction it needs, and with that its pitch (rad) and the share of the load in front.
    pub grip: f64,
    pub pitch: f64,
    pub share: f64,
}

/// Friction that the rover needs to lift its rear wheels over the last `step` (m), its front wheels
/// already on the top. All wheels push with all their grip, slowly.
///
/// The rear wheels touch the edge `r sin a` ahead of their hubs, which takes load off the front
/// wheels, and so do the nose-up pitch and the springs that give way (`rate` per wheel). With `F` on
/// the front wheels and `R = weight - F` on the rear ones, the edge pushes with `N` toward the hub
/// and `mu N` along the tread: `N (cos a + mu sin a) = R` and `mu F >= N (sin a - mu cos a)`.
/// The centre of mass lies `ahead` of the middle and `height` above the ground.
pub fn last_step(step: f64, ahead: f64, height: f64, weight: f64, rate: f64) -> LastStep {
    let (radius, base) = (LAYOUT.radius, 2.0 * LAYOUT.reach);
    let (sin, cos) = (1.0 - step / radius).acos().sin_cos();
    let stand = |mu: f64| {
        let mut pitch = (step / base).atan();
        let mut front = 0.0;
        for _ in 0..60 {
            let (up, along) = pitch.sin_cos();
            let reach = base * along - radius * sin;
            let back = (0.5 * base + ahead) * along - (height - radius) * up - radius * sin;
            front = weight * back / reach;
            let (rear, push) = (weight - front, mu * front);
            // Loads along the springs, against those at rest, on the two springs of each axle.
            let rest = weight * (0.5 + ahead / base);
            let drop = (rest - front * along + push * up) / (2.0 * rate);
            let squat = (rear * along + push * up - weight + rest) / (2.0 * rate);
            let give = drop.min(TRAVEL[0]) + squat.min(TRAVEL[1]);
            pitch = 0.5 * (pitch + (step / base).atan() + give / base);
        }
        [pitch, front]
    };
    let climbs = |mu: f64| {
        let front = stand(mu)[1];
        mu * front * (cos + mu * sin) >= (weight - front) * (sin - mu * cos)
    };
    let (mut low, mut high) = (0.0, 3.0);
    for _ in 0..50 {
        let middle = 0.5 * (low + high);
        if climbs(middle) {
            high = middle
        } else {
            low = middle
        }
    }
    let [pitch, front] = stand(high);
    LastStep {
        grip: high,
        pitch,
        share: front / weight,
    }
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
        let grip = |ahead, rate| last_step(0.14, ahead, 0.29, 647.0, rate).grip;
        // Weight in the middle: just enough on stiff wheels at friction 1, too little on springs.
        assert!((grip(0.0, 1e9) - 1.00).abs() < 0.01, "{}", grip(0.0, 1e9));
        assert!(
            (grip(0.0, 1700.0) - 1.04).abs() < 0.01,
            "{}",
            grip(0.0, 1700.0)
        );
        // Battery ahead: grip to spare at friction 1, still too little at 0.7.
        assert!((0.8..0.9).contains(&grip(0.067, 1700.0)));
    }
}
