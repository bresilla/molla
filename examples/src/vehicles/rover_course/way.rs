//! Planned drive of the rover, and which part of the course it is on.

use crate::harness::steering::{Plan, ease};
use crate::vehicles::rover::layout::LAYOUT;
use std::f64::consts::{PI, TAU};

/// Planned speed over most of the course and on the steps (m/s).
pub const SPEED: f64 = 0.5;
pub const STAIR_SPEED: f64 = 0.4;
/// Direction of the slide over the rocks, to the right of straight ahead.
pub const SLIDE: f64 = 65.0 * PI / 180.0;
/// Largest swing of the body to either side.
pub const SWING: f64 = 26.0 * PI / 180.0;

/// Distances along the second leg, from the place of the turn (m).
pub const LOGS: [f64; 5] = [1.25, 2.0, 2.75, 3.5, 4.25];
pub const STEPS_DOWN: f64 = 5.5;
pub const TREAD: f64 = 0.5;
pub const GAP: f64 = 1.8;
pub const STEPS_UP: f64 = STEPS_DOWN + 3.0 * TREAD + GAP;
pub const PLANK: [f64; 2] = [STEPS_UP + 3.0 * TREAD + 0.9, STEPS_UP + 3.0 * TREAD + 4.0];
pub const FINISH: f64 = PLANK[1] + 0.85;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    Rocks,
    Swing,
    Spin,
    Logs,
    Down,
    Up,
    Plank,
}

pub struct Way {
    pub plan: Plan,
    /// Times at which the parts begin.
    parts: Vec<(f64, Part)>,
    /// Straight line that the front left wheel follows while the body swings: its ends.
    pub line: [[f64; 2]; 2],
    /// Place of the turn on the spot.
    pub corner: [f64; 2],
}

/// World velocity at `speed` in the direction `right` of the X axis.
fn toward(speed: f64, right: f64) -> [f64; 3] {
    [speed * right.cos(), speed * right.sin(), 0.0]
}

/// World velocity at `speed` along the second leg.
fn onward(speed: f64) -> [f64; 3] {
    [0.0, -speed, 0.0]
}

impl Way {
    pub fn new() -> Self {
        Self::with_plank(STAIR_SPEED)
    }

    /// The drive with its own speed (m/s) over the see-saw.
    pub fn with_plank(plank: f64) -> Self {
        let mut plan = Plan::new([0.0; 2], 0.0);
        let start = toward(SPEED, 0.0);
        plan.stand(0.8, start);
        plan.go(0.9, Some(start), |u, _| toward(SPEED * ease(u), 0.0));
        plan.go(1.2, None, |u, _| toward(SPEED, SLIDE * ease(u)));
        plan.go(6.2, None, |_, _| toward(SPEED, SLIDE));
        plan.go(1.2, None, |u, _| toward(SPEED, SLIDE * (1.0 - ease(u))));
        plan.go(1.8, None, |_, _| toward(SPEED, 0.0));
        let mut parts = vec![(0.0, Part::Rocks), (plan.seconds(), Part::Swing)];
        let line = swing(&mut plan);
        parts.push((plan.seconds(), Part::Spin));
        plan.go(0.8, None, |u, _| toward(SPEED * (1.0 - ease(u)), 0.0));
        let corner = plan.at;
        let round = [0.0, 0.0, -1.0];
        plan.stand(0.7, round);
        let seconds = 5.0;
        plan.go(seconds, Some(round), |u, _| {
            let ramp = 0.2;
            let rate = ease(u / ramp) * ease((1.0 - u) / ramp) / (1.0 - ramp);
            [0.0, 0.0, -1.5 * PI / seconds * rate]
        });
        plan.stand(0.7, onward(1.0));
        let mut way = Self {
            plan,
            parts,
            line,
            corner,
        };
        way.leg(plank);
        way
    }

    /// The second leg along -Z, over logs, steps and plank.
    fn leg(&mut self, plank: f64) {
        let Self {
            plan,
            parts,
            corner,
            ..
        } = self;
        let near = LAYOUT.reach + LAYOUT.radius;
        let top = STEPS_UP + 3.0 * TREAD;
        let mut before = 0.0;
        for (part, end, speed) in [
            (Part::Logs, STEPS_DOWN - near - 0.1, SPEED),
            (Part::Down, STEPS_UP - near - 0.15, STAIR_SPEED),
            (Part::Up, top + LAYOUT.reach + 0.1, STAIR_SPEED),
            (Part::Plank, FINISH - 0.625 * plank, plank),
        ] {
            parts.push((plan.seconds(), part));
            plan.go(0.8, Some(onward(1.0)), |u, _| {
                onward(before + (speed - before) * ease(u))
            });
            let left = end - (corner[1] - plan.at[1]);
            plan.go(left / speed, None, |_, _| onward(speed));
            before = speed;
        }
        plan.go(1.25, Some(onward(1.0)), |u, _| {
            onward(plank * (1.0 - ease(u)))
        });
        plan.stand(1.2, onward(1.0));
    }

    pub fn part(&self, time: f64) -> Part {
        let begun = self.parts.iter().rev().find(|p| p.0 <= time);
        begun.map_or(Part::Rocks, |p| p.1)
    }

    /// Time at which `part` begins.
    pub fn begin(&self, part: Part) -> f64 {
        let found = self.parts.iter().find(|p| p.1 == part);
        found.map_or(self.plan.seconds(), |p| p.0)
    }
}

/// The steering axis of the front left wheel keeps a straight line at constant speed while the
/// body turns about it, once to each side. Returns the line of that wheel's hub.
fn swing(plan: &mut Plan) -> [[f64; 2]; 2] {
    let seconds = 7.6;
    let castor = LAYOUT.castor(true, false);
    let pivot = castor.pivot;
    let from = [plan.at[0] + pivot[0], plan.at[1] + pivot[1] + castor.offset];
    let shape = |u: f64| SWING * ease(u / 0.2) * ease((1.0 - u) / 0.2) * (TAU * u).sin();
    plan.go(seconds, None, |u, yaw| {
        let d = 1e-5;
        let turn = (shape(u + d) - shape(u - d)) / (2.0 * d * seconds);
        let (sin, cos) = yaw.sin_cos();
        let arm = [
            cos * pivot[0] + sin * pivot[1],
            -sin * pivot[0] + cos * pivot[1],
        ];
        [SPEED - turn * arm[1], turn * arm[0], turn]
    });
    [from, [from[0] + SPEED * seconds, from[1]]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::steering::{Twist, wrap};
    use crate::vehicles::rover::layout::LAYOUT;
    use crate::vehicles::rover::machine::{CORNERS, STEER_RATE};

    #[test]
    fn the_plan_is_one_drive_without_jumps() {
        let way = Way::new();
        for pair in way.plan.moments().windows(2) {
            for i in 0..2 {
                assert!((pair[1].at[i] - pair[0].at[i]).abs() < 0.01);
                assert!((pair[1].speed[i] - pair[0].speed[i]).abs() < 0.03);
            }
        }
        let seconds = way.plan.seconds();
        assert!((40.0..=66.0).contains(&seconds), "{seconds}");
        assert!((way.plan.yaw + 1.5 * PI).abs() < 1e-3);
        let gone = way.corner[1] - way.plan.at[1];
        assert!((gone - FINISH).abs() < 0.05, "{gone}");
    }

    #[test]
    fn the_front_left_hub_stays_on_its_line_while_the_body_swings() {
        let way = Way::new();
        let castor = LAYOUT.castor(true, false);
        let mut widest: f64 = 0.0;
        let ends = [Part::Swing, Part::Spin].map(|p| way.begin(p));
        for k in 0..760 {
            let m = way.plan.at(ends[0] + 0.01 * f64::from(k));
            let (sin, cos) = m.yaw.sin_cos();
            let [x, z] = castor.pivot;
            let hub = m.at[1] - sin * x + cos * z + castor.offset;
            assert!((hub - way.line[0][1]).abs() < 1e-4);
            widest = widest.max(m.yaw.abs());
        }
        assert!((ends[1] - ends[0] - 7.6).abs() < 0.02);
        assert!(widest > 0.9 * SWING);
    }

    #[test]
    fn no_wheel_has_to_steer_faster_than_its_motor_while_the_body_swings() {
        let way = Way::new();
        let h = 0.01;
        for (front, right) in CORNERS {
            let castor = LAYOUT.castor(front, right);
            let (mut angle, mut time) = (0.0, way.begin(Part::Swing));
            while time < way.begin(Part::Spin) {
                let now = way.plan.at(time);
                let (sin, cos) = now.yaw.sin_cos();
                let [vx, vz, turn] = now.speed;
                let twist = Twist {
                    ahead: cos * vx - sin * vz,
                    right: sin * vx + cos * vz,
                    turn,
                };
                let next = castor.angle(twist, angle).unwrap();
                let rate = wrap(next - angle).abs() / h;
                assert!(rate < STEER_RATE, "{rate} at {time}");
                (angle, time) = (next, time + h);
            }
        }
    }
}
