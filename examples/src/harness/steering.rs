//! Steering laws of vehicles whose wheels all steer: the angle and rolling speed of every wheel
//! for one motion of the body.
//!
//! The body frame has X ahead, Y up and Z to the right. Angles are about +Y, so a positive
//! angle turns to the left.

use std::f64::consts::{PI, TAU};

/// Motion of a body over the ground: speed ahead and to the right (m/s), turning rate to the
/// left (rad/s).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Twist {
    pub ahead: f64,
    pub right: f64,
    pub turn: f64,
}

impl Twist {
    /// Velocity ahead and to the right of the body point `[x, z]`.
    pub fn at(&self, [x, z]: [f64; 2]) -> [f64; 2] {
        [self.ahead + self.turn * z, self.right - self.turn * x]
    }
}

/// `angle` in -pi..pi.
pub fn wrap(angle: f64) -> f64 {
    (angle + PI).rem_euclid(TAU) - PI
}

/// Smooth step from 0 to 1, level at both ends.
pub fn ease(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// One wheel with its own steering axis at `pivot`, standing `offset` to the right of it (to the
/// left when negative).
#[derive(Clone, Copy, Debug)]
pub struct Castor {
    pub pivot: [f64; 2],
    pub offset: f64,
    /// Largest steering angle to either side (rad).
    pub reach: f64,
}

impl Castor {
    /// Steering angle within reach that lets the wheel roll with the body, the one nearest to
    /// `before`; a wheel may also roll backwards. `None` while the pivot stands still.
    pub fn angle(&self, twist: Twist, before: f64) -> Option<f64> {
        let [ahead, right] = twist.at(self.pivot);
        if ahead.hypot(right) < 1e-3 {
            return None;
        }
        let rolling = (-right).atan2(ahead);
        [-1.0, 0.0, 1.0]
            .map(|half| rolling + PI * half)
            .into_iter()
            .filter(|a| a.abs() <= self.reach)
            .min_by(|a, b| (a - before).abs().total_cmp(&(b - before).abs()))
    }

    /// Speed of the hub along the wheel plane at steering angle `angle`, which changes at `rate`.
    pub fn roll(&self, twist: Twist, angle: f64, rate: f64) -> f64 {
        let [ahead, right] = twist.at(self.pivot);
        ahead * angle.cos() - right * angle.sin() + self.offset * (twist.turn + rate)
    }
}

/// Spacing of the stored moments of a plan (s) and the steps between two of them.
const TICK: f64 = 0.01;
const FINE: usize = 10;

/// Planned place, heading and motion over the ground at one moment. World X, Z and the angle
/// about +Y.
#[derive(Clone, Copy, Debug)]
pub struct Moment {
    pub at: [f64; 2],
    pub yaw: f64,
    /// Velocity in X and Z, and the turning rate.
    pub speed: [f64; 3],
    /// Motion the wheels are steered for; it differs from `speed` only while standing.
    pub steer: [f64; 3],
}

/// Planned drive, drawn stroke by stroke from where the last one ended.
pub struct Plan {
    moments: Vec<Moment>,
    pub at: [f64; 2],
    pub yaw: f64,
}

impl Plan {
    pub fn new(at: [f64; 2], yaw: f64) -> Self {
        Self {
            moments: Vec::new(),
            at,
            yaw,
        }
    }

    /// Adds `seconds` of motion. `speed` gives the world velocity and turning rate from the
    /// share of the time that has passed and the heading; `steer` replaces it for the wheels.
    pub fn go(
        &mut self,
        seconds: f64,
        steer: Option<[f64; 3]>,
        speed: impl Fn(f64, f64) -> [f64; 3],
    ) {
        let ticks = (seconds / TICK).round() as usize;
        for k in 0..ticks {
            let now = speed(k as f64 / ticks as f64, self.yaw);
            self.moments.push(Moment {
                at: self.at,
                yaw: self.yaw,
                speed: now,
                steer: steer.unwrap_or(now),
            });
            let h = TICK / FINE as f64;
            for j in 0..FINE {
                let u = |shift: f64| (k as f64 + (j as f64 + shift) / FINE as f64) / ticks as f64;
                let half = self.yaw + 0.5 * h * speed(u(0.0), self.yaw)[2];
                let v = speed(u(0.5), half);
                self.at = [self.at[0] + v[0] * h, self.at[1] + v[1] * h];
                self.yaw += v[2] * h;
            }
        }
    }

    /// Stands for `seconds` with the wheels steered for `steer`.
    pub fn stand(&mut self, seconds: f64, steer: [f64; 3]) {
        self.go(seconds, Some(steer), |_, _| [0.0; 3]);
    }

    pub fn seconds(&self) -> f64 {
        self.moments.len() as f64 * TICK
    }

    #[cfg(test)]
    pub fn moments(&self) -> &[Moment] {
        &self.moments
    }

    pub fn at(&self, time: f64) -> Moment {
        let last = self.moments.len() - 1;
        let s = (time / TICK).clamp(0.0, last as f64);
        let k = (s as usize).min(last.saturating_sub(1));
        let (a, b, u) = (self.moments[k], self.moments[k + 1], s - k as f64);
        let mix = |a: f64, b: f64| a + (b - a) * u;
        Moment {
            at: [mix(a.at[0], b.at[0]), mix(a.at[1], b.at[1])],
            yaw: mix(a.yaw, b.yaw),
            speed: std::array::from_fn(|i| mix(a.speed[i], b.speed[i])),
            steer: std::array::from_fn(|i| mix(a.steer[i], b.steer[i])),
        }
    }
}

/// Follows a plan by its own clock, which waits when the vehicle falls behind.
#[derive(Clone, Copy, Debug)]
pub struct Pilot {
    /// The steering looks this far ahead: the lag of the steering motors (s).
    pub lead: f64,
    pub clock: f64,
    /// Distance from the planned place (m), now and at most.
    pub lag: f64,
    pub most_lag: f64,
}

impl Default for Pilot {
    fn default() -> Self {
        Self {
            lead: 0.12,
            clock: 0.0,
            lag: 0.0,
            most_lag: 0.0,
        }
    }
}

/// Correction of the place and of the heading (1/s), and the largest correction (m/s).
const HOLD: [f64; 2] = [1.5, 2.0];
const LARGEST_PULL: f64 = 0.2;
/// Distance behind or beside the plan at which the clock begins to wait, and at which it nearly
/// stops (m).
const WAIT: [f64; 2] = [0.08, 0.20];

impl Pilot {
    /// Motion to steer for and motion to drive at over the next `h` seconds, in the frame of a
    /// vehicle at `at` with heading `yaw`.
    pub fn step(&mut self, plan: &Plan, at: [f64; 2], yaw: f64, h: f64) -> [Twist; 2] {
        let now = plan.at(self.clock);
        let off = [now.at[0] - at[0], now.at[1] - at[1]];
        self.lag = off[0].hypot(off[1]);
        self.most_lag = self.most_lag.max(self.lag);
        // A vehicle ahead of its plan lets the clock run and is caught up with.
        let speed = now.speed[0].hypot(now.speed[1]);
        let ahead = -(off[0] * now.speed[0] + off[1] * now.speed[1]) / speed.max(1e-9);
        let late = if ahead > 0.0 {
            (self.lag * self.lag - ahead * ahead).max(0.0).sqrt()
        } else {
            self.lag
        };
        let patience = 1.0 - (late - WAIT[0]) / (WAIT[1] - WAIT[0]);
        self.clock += h * patience.clamp(0.05, 1.0);
        let moving = now.speed.iter().any(|v| v.abs() > 0.02);
        let [mut pull, mut turn] = [0.0; 2];
        if moving {
            pull = HOLD[0].min(LARGEST_PULL / self.lag.max(1e-9));
            turn = HOLD[1] * wrap(now.yaw - yaw);
        }
        let motion = |speed: [f64; 3], yaw: f64| {
            let (vx, vz) = (speed[0] + pull * off[0], speed[1] + pull * off[1]);
            let (sin, cos) = yaw.sin_cos();
            Twist {
                ahead: cos * vx - sin * vz,
                right: sin * vx + cos * vz,
                turn: speed[2] + turn,
            }
        };
        let next = plan.at(self.clock + self.lead);
        [
            motion(next.steer, yaw + next.yaw - now.yaw),
            motion(now.speed, yaw),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wheel(x: f64, z: f64) -> Castor {
        Castor {
            pivot: [x, z],
            offset: 0.12 * z.signum(),
            reach: 1.65,
        }
    }

    #[test]
    fn the_clock_waits_for_a_late_vehicle_and_runs_for_an_early_one() {
        let mut plan = Plan::new([0.0; 2], 0.0);
        plan.go(4.0, None, |_, _| [0.5, 0.0, 0.0]);
        let run = |off: [f64; 2]| {
            let mut pilot = Pilot {
                clock: 2.0,
                ..Default::default()
            };
            let at = plan.at(2.0).at;
            pilot.step(&plan, [at[0] + off[0], at[1] + off[1]], 0.0, 0.01);
            pilot.clock - 2.0
        };
        assert!((run([0.3, 0.0]) - 0.01).abs() < 1e-9);
        assert!(run([-0.3, 0.0]) < 0.001 && run([0.0, 0.3]) < 0.001);
        assert!(run([0.3, 0.3]) < 0.001);
    }

    #[test]
    fn sliding_sideways_steers_every_wheel_alike() {
        let twist = Twist {
            ahead: 0.3,
            right: 0.4,
            turn: 0.0,
        };
        for w in [wheel(0.45, 0.3), wheel(-0.45, -0.3)] {
            let angle = w.angle(twist, 0.0).unwrap();
            assert!((angle + (4.0_f64 / 3.0).atan()).abs() < 1e-12);
            assert!((w.roll(twist, angle, 0.0) - 0.5).abs() < 1e-12);
        }
    }

    #[test]
    fn turning_on_the_spot_rolls_every_hub_round_the_middle() {
        let twist = Twist {
            turn: 1.0,
            ..Twist::default()
        };
        for (x, z) in [(0.45, 0.3), (0.45, -0.3), (-0.45, 0.3), (-0.45, -0.3)] {
            let w = wheel(x, z);
            let angle = w.angle(twist, 0.0).unwrap();
            assert!((angle.abs() - (0.45_f64 / 0.3).atan()).abs() < 1e-12);
            let hub = 0.45_f64.hypot(0.3) + 0.12;
            assert!((w.roll(twist, angle, 0.0).abs() - hub).abs() < 1e-12);
        }
    }

    #[test]
    fn the_nearest_angle_wins_and_stays_within_reach() {
        let back = Twist {
            ahead: -0.5,
            ..Twist::default()
        };
        let w = wheel(0.45, 0.3);
        assert!(w.angle(back, 0.2).unwrap().abs() < 1e-12);
        assert_eq!(w.angle(Twist::default(), 0.4), None);
        let side = Twist {
            right: 0.5,
            ..Twist::default()
        };
        assert!(w.angle(side, 1.0).unwrap() > 1.5);
        assert!(w.angle(side, -1.0).unwrap() < -1.5);
    }

    #[test]
    fn a_plan_of_half_a_circle_ends_a_diameter_away() {
        let mut plan = Plan::new([1.0, 2.0], 0.0);
        let (speed, radius) = (0.5, 0.8);
        plan.go(PI * radius / speed, None, |_, yaw| {
            [speed * yaw.cos(), -speed * yaw.sin(), -speed / radius]
        });
        assert!((plan.at[0] - 1.0).abs() < 5e-3 && (plan.at[1] - 3.6).abs() < 5e-3);
        assert!((plan.yaw + PI).abs() < 0.02);
    }

    /// A vehicle that moves exactly as it is told stays on the plan, and finds back to it.
    #[test]
    fn a_pilot_brings_a_shifted_vehicle_back_to_its_plan() {
        let mut plan = Plan::new([0.0; 2], 0.0);
        plan.go(8.0, None, |_, yaw| [0.5 * yaw.cos(), -0.5 * yaw.sin(), 0.4]);
        let mut pilot = Pilot::default();
        let (mut at, mut yaw, h) = ([0.05, -0.04], 0.1, 0.005);
        for _ in 0..1500 {
            let [_, go] = pilot.step(&plan, at, yaw, h);
            let (sin, cos) = yaw.sin_cos();
            at[0] += h * (cos * go.ahead + sin * go.right);
            at[1] += h * (-sin * go.ahead + cos * go.right);
            yaw += h * go.turn;
        }
        assert!(pilot.lag < 5e-3, "{pilot:?}");
        assert!((pilot.clock - 7.5).abs() < 0.1);
        assert!(wrap(plan.at(pilot.clock).yaw - yaw).abs() < 5e-3);
    }
}
