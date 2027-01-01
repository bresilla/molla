//! The bird's mission: fly, dive, swim, leap out of the water and fly on. The plan only tells
//! the pilot what to try; motors, air and water decide what comes of it.

use super::pilot::{Gains, Task};
use molla_math::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    /// Height of the water, and of the flight and the swim over it (m).
    pub level: f64,
    pub height: f64,
    pub depth: f64,
    /// Speed flown (m/s), place where the wings stop (m) and pitch of the dive (rad).
    pub speed: f64,
    pub dive: f64,
    pub dive_pitch: f64,
    /// Time from the dive to the first beat in the water, and time of swimming (s).
    pub sink: f64,
    pub swim_time: f64,
    pub swim: Gains,
    pub leap: Gains,
    /// Height over the water where the leap becomes a climb (m), pitch of the climb (rad), and
    /// speed at which the bird flies on (m/s).
    pub clear: f64,
    pub climb: f64,
    pub airspeed: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Leg {
    Flight,
    Dive,
    Swim,
    Leap,
    Climb,
    Onward,
}

pub struct Mission {
    pub plan: Plan,
    pub leg: Leg,
    /// Time since the present leg began (s).
    pub since: f64,
}

impl Mission {
    pub fn new(plan: Plan) -> Self {
        Self {
            plan,
            leg: Leg::Flight,
            since: 0.0,
        }
    }

    /// Task for the next `dt` of a bird at `place` with `velocity`.
    pub fn task(&mut self, place: Vec3, velocity: Vec3, dt: f64) -> Task {
        let p = self.plan;
        let over = place.y - p.level;
        let done = match self.leg {
            Leg::Flight => place.x > p.dive,
            Leg::Dive => self.since > p.sink,
            Leg::Swim => self.since > p.swim_time,
            Leg::Leap => over > p.clear,
            Leg::Climb => velocity.x.hypot(velocity.z) > p.airspeed || over < 0.0,
            Leg::Onward => false,
        };
        self.since += dt;
        if done {
            self.since = 0.0;
            self.leg = match self.leg {
                Leg::Flight => Leg::Dive,
                Leg::Dive => Leg::Swim,
                Leg::Swim => Leg::Leap,
                Leg::Leap => Leg::Climb,
                // A bird that falls back tries again.
                Leg::Climb if over < 0.0 => Leg::Leap,
                Leg::Climb | Leg::Onward => Leg::Onward,
            };
        }
        match self.leg {
            Leg::Flight | Leg::Onward => Task::Cruise {
                height: p.level + p.height,
                speed: p.speed,
            },
            Leg::Dive => Task::Glide {
                pitch: p.dive_pitch,
            },
            Leg::Swim => Task::Beat(Gains {
                pitch: p.swim.pitch + (0.8 * (p.depth - over)).clamp(-0.5, 0.5),
                ..p.swim
            }),
            Leg::Leap => Task::Beat(p.leap),
            Leg::Climb => Task::Climb { pitch: p.climb },
        }
    }
}

pub const PLAN: Plan = Plan {
    level: 2.4,
    height: 1.3,
    depth: -0.744,
    speed: 7.0,
    dive: 0.2,
    dive_pitch: -0.839,
    sink: 0.075,
    swim_time: 3.0,
    swim: Gains {
        throttle: 0.234,
        pitch: -0.211,
        push: 2.004,
        damp: 0.32,
        trim: 0.251,
        level: -1.511,
        course: 0.896,
    },
    leap: Gains {
        throttle: 1.0,
        pitch: 1.372,
        push: 0.499,
        damp: 0.248,
        trim: -0.046,
        level: 1.846,
        course: -0.264,
    },
    clear: 0.301,
    climb: 0.793,
    airspeed: 5.5,
};
