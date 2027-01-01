//! The paths of both cranes and the control that keeps the bag still.

use super::estimator::{Estimator, GRAVITY, Reading};

/// Way of the trolley from start to target (m).
pub const WAY: f64 = 8.0;
pub const LIFT: f64 = 1.2;
pub const LIFT_FROM: f64 = 0.5;
pub const LIFT_FOR: f64 = 3.0;
/// From here on the bag hangs free and the sensor is listened to.
pub const HANGING: f64 = LIFT_FROM + LIFT_FOR;
/// Test push: the trolley goes out and back.
pub const PUSH_FROM: f64 = 4.0;
const PUSH_FOR: f64 = 3.0;
const PUSH_WAY: f64 = 0.5;
pub const TRAVEL_FROM: f64 = 14.0;
pub const TRAVEL_FOR: f64 = 9.0;
/// Time the plain crane takes to reach and to leave its cruising speed (s).
const RAMP: f64 = 1.25;
/// How fast a miss of the bag is taken back (1/s).
const HASTE: f64 = 2.0;
/// Strongest acceleration of the trolley (m/s^2).
const STRONGEST: f64 = 1.6;

/// What the crane is doing, in the words of the panel.
pub fn phase(time: f64) -> &'static str {
    match time {
        t if t < PUSH_FROM => "lifting",
        t if t < PUSH_FROM + PUSH_FOR => "measuring: test push",
        t if t < TRAVEL_FROM => "measuring: watching the swing",
        t if t < TRAVEL_FROM + TRAVEL_FOR => "travelling",
        _ => "steady",
    }
}

/// Lift height and speed.
pub fn lift(time: f64) -> [f64; 2] {
    let s = ((time - LIFT_FROM) / LIFT_FOR).clamp(0.0, 1.0);
    [
        LIFT * s * s * (3.0 - 2.0 * s),
        LIFT * 6.0 * s * (1.0 - s) / LIFT_FOR,
    ]
}

/// Acceleration of the test push.
fn test_push(time: f64) -> f64 {
    let s = (time - PUSH_FROM) / PUSH_FOR;
    if !(0.0..1.0).contains(&s) {
        return 0.0;
    }
    let turn = std::f64::consts::TAU / PUSH_FOR;
    0.5 * PUSH_WAY * turn * turn * (turn * (time - PUSH_FROM)).cos()
}

/// Acceleration of the crane that ignores the swing: speed up, cruise, slow down.
pub fn plain(time: f64) -> f64 {
    let t = time - TRAVEL_FROM;
    let rate = WAY / (TRAVEL_FOR - RAMP) / RAMP;
    if (0.0..RAMP).contains(&t) {
        rate
    } else if (TRAVEL_FOR - RAMP..TRAVEL_FOR).contains(&t) {
        -rate
    } else {
        test_push(time)
    }
}

/// Smooth step from 0 to 1 with its first four derivatives, all continuous.
fn smooth(s: f64) -> [f64; 5] {
    if s <= 0.0 {
        return [0.0; 5];
    }
    if s >= 1.0 {
        return [1.0, 0.0, 0.0, 0.0, 0.0];
    }
    let mut terms = [126.0, -420.0, 540.0, -315.0, 70.0];
    let mut out = [0.0; 5];
    for (n, value) in out.iter_mut().enumerate() {
        *value = (0..5).map(|k| terms[k] * s.powi((5 + k - n) as i32)).sum();
        for (k, term) in terms.iter_mut().enumerate() {
            *term *= (5 + k - n) as f64;
        }
    }
    out
}

/// Steers one crane by the readings of its hook sensor and by its own orders.
pub struct Pilot {
    pub estimator: Estimator,
    /// Bag place the travel starts from, once it has started.
    from: Option<f64>,
}

impl Pilot {
    pub fn new() -> Self {
        Self {
            estimator: Estimator::new(),
            from: None,
        }
    }

    /// Trolley acceleration for the next `h` seconds; `at` and `speed` are what the drive was
    /// told so far.
    pub fn order(&mut self, seen: Reading, time: f64, at: f64, speed: f64, h: f64) -> f64 {
        let hanging = time >= HANGING;
        if hanging {
            self.estimator.read(seen);
        }
        let mut drive = test_push(time);
        if time >= TRAVEL_FROM {
            if self.from.is_none() {
                self.estimator.settle();
            }
            drive = self.damp(time, at, speed);
        }
        if hanging {
            self.estimator.advance(drive, h);
        }
        drive
    }

    /// Follow a smooth path of the bag.
    fn damp(&mut self, time: f64, at: f64, speed: f64) -> f64 {
        let filter = self.estimator.best();
        let ahead = filter.ahead();
        let stiff = GRAVITY / filter.length;
        let aside = filter.push() / stiff;
        let from = *self.from.get_or_insert(at + aside);
        let path = smooth((time - TRAVEL_FROM) / TRAVEL_FOR);
        let way = WAY - from;
        let plan: [f64; 5] = std::array::from_fn(|n| way * path[n] / TRAVEL_FOR.powi(n as i32));
        let bag = from + plan[0];
        let miss = [
            at + ahead[0] - bag,
            speed + ahead[1] - plan[1],
            at - (bag + plan[2] / stiff - aside),
            speed - (plan[1] + plan[3] / stiff),
        ];
        let (pole, ease) = (HASTE, 0.7);
        let trolley = 2.0 * pole * pole * (1.0 + 2.0 * ease * ease) - stiff;
        let gains = [
            pole.powi(4) / stiff - trolley,
            4.0 * ease * pole.powi(3) / stiff - 4.0 * ease * pole,
            trolley,
            4.0 * ease * pole,
        ];
        let back: f64 = (0..4).map(|k| gains[k] * miss[k]).sum();
        (plan[2] + plan[4] / stiff - back).clamp(-STRONGEST, STRONGEST)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_paths_cover_the_way_and_stop() {
        let h = 1e-3;
        let (mut at, mut speed) = (0.0, 0.0);
        for i in 0..30_000 {
            speed += h * plain((i as f64 + 0.5) * h);
            at += h * speed;
        }
        assert!(
            (at - WAY).abs() < 0.01 && speed.abs() < 1e-3,
            "{at} {speed}"
        );
        assert_eq!(smooth(1.0)[0], 1.0);
        assert!((smooth(1.0 - 1e-9)[0] - 1.0).abs() < 1e-6);
        for n in 0..4 {
            let [a, b] = [smooth(0.4 - h)[n], smooth(0.4 + h)[n]];
            let slope = smooth(0.4)[n + 1];
            assert!(((b - a) / (2.0 * h) - slope).abs() < 1e-3 * slope.abs().max(1.0));
        }
    }
}
