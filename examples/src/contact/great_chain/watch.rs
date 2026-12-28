//! Watches that each stage is set off the intended way and exactly once.
//!
//! What counts as one event: the arm is off the cam once nothing presses on it and its tip has
//! dropped by [`DROP`] from where it lay at [`SETTLED`]. It has to lie still on the cam then, and
//! near its drawn place, or the start is a fault. The hook's openings count until the chain has started, and later ones
//! too unless the chain could not be stopped any more ([`SURE`]). Every start of the chain and
//! every closing of the switch counts. What does not count is told in the notes.

use super::clockwork::Clockwork;
use super::table_chain::TableChain;
use super::worm_cam::{TURN, WormCam};
use crate::harness::prelude::*;

/// What happens once each, in this order.
const EVENTS: [&str; 4] = [
    "arm left the cam",
    "hook opened",
    "chain started",
    "switch closed",
];
/// Tilt of the hook at which its teeth are clear of the block (rad).
const CLEAR: f64 = 0.16;
/// Way down after which the arm no longer rests on the cam (m), and how long nothing may press
/// on it while it is still up (s).
const DROP: f64 = 1.0e-3;
const GAP: f64 = 0.02;
/// When the arm's place on the cam is taken (s), over which time before that it may move by how
/// much (s, m), and how far from its drawn place it may lie (m).
const SETTLED: f64 = 0.5;
const STILL: (f64, f64) = (0.2, 1.0e-4);
const ASIDE: f64 = 2.0e-3;
/// Pull of the overhanging chain over what friction holds, from which on it runs off for sure.
const SURE: f64 = 1.2;
/// How far the time between two ticks may lie from their mean.
const UNEVEN: f64 = 0.1;

/// A push on the switch's arm: when (s), how hard (N), where along X (m), and how fast the ball
/// rose one step before (m/s).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Push {
    pub time: f64,
    pub force: f64,
    pub place: f64,
    pub rise: f64,
}

#[derive(Default)]
pub struct Watch {
    counts: [u32; 4],
    now: [bool; 4],
    /// When the clock ticked before the hook opened (s).
    pub ticks: Vec<f64>,
    /// When something began or ended (s), how far cam, hook and chain were then, and the
    /// heights of ball and switch.
    pub story: Vec<(f64, &'static str, bool, [f64; 5])>,
    lying: bool,
    /// Time, place (m) and speed (m/s) of the ball just before it hits the switch.
    pub impact: Option<(f64, Vec3, Vec3)>,
    before: (Vec3, Vec3),
    weight_down: bool,
    ball_first: Option<bool>,
    faults: Vec<&'static str>,
    /// What was seen but does not count.
    pub notes: Vec<String>,
    /// Highest and lowest place of the arm just before [`SETTLED`], and its place then (m).
    range: Option<[f64; 2]>,
    pub rest: Option<f64>,
    /// Since when nothing presses on the arm while it is up (s).
    loose: Option<f64>,
    /// Pull over hold when the chain started.
    pub overhang: Option<f64>,
    last: f64,
    /// Largest pushes on the switch: ball down and up, links down and up.
    pub pushes: [Push; 4],
    rise: f64,
    /// Lowest place of the ball (m).
    pub lowest: Option<f64>,
}

/// Whether two bodies press on each other.
fn touching(world: &RigidWorld, a: BodyHandle, b: BodyHandle) -> bool {
    world.contact_pairs().iter().any(|pair| {
        let [p, q] = pair.bodies;
        let both = [(Some(a), Some(b)), (Some(b), Some(a))].contains(&(p, q));
        both && pair.points.iter().any(|c| c.normal_impulse > 0.0)
    })
}

impl Watch {
    /// Looks at the machine after a step that ended at `time`. `arm` is the switch's arm and
    /// `closed` whether it is down.
    pub fn follow(
        &mut self,
        world: &RigidWorld,
        time: f64,
        (cam, clock, chain): (&WormCam, &Clockwork, &TableChain),
        (arm, closed): (BodyHandle, bool),
    ) {
        if self.ball_first.is_none() {
            let link = chain.links.iter().any(|&link| touching(world, link, arm));
            if link || touching(world, chain.ball, arm) {
                self.ball_first = Some(!link);
                self.impact = Some((time, self.before.0, self.before.1));
            }
            let pose = world.scene.body_pose(chain.ball);
            let speed = world.scene.body_velocity(chain.ball);
            if let (Ok(pose), Ok(speed)) = (pose, speed) {
                self.before = (pose.position, speed.linear);
            }
        }
        let weight = clock.weight;
        self.weight_down |= weight.is_some_and(|w| touching(world, w, chain.hook));
        if self.counts[1] == 0 {
            let seen = self.ticks.len() as f64;
            if clock.ticks() > seen + 0.9 {
                self.ticks.push(time);
            } else if clock.ticks() < seen - 0.5 {
                self.fault("clock ran back");
            }
        }
        self.feel(world, time, chain, arm);
        let held = touching(world, clock.anchor, cam.wheel);
        let place = clock.dropped();
        if self.rest.is_none() && time > SETTLED - STILL.0 {
            let [low, high] = self.range.unwrap_or([place; 2]);
            self.range = Some([low.min(place), high.max(place)]);
            if time >= SETTLED {
                self.settle(place, held);
            }
        }
        let up = self.rest.is_none_or(|rest| place - rest <= DROP);
        if up && !held && time > 0.1 {
            self.loose.get_or_insert(time);
        } else if let Some(since) = self.loose.take() {
            let gap = time - since;
            let long = 1000.0 * gap;
            self.notes.push(format!(
                "{since:.3} s: nothing presses on the arm for {long:.1} ms"
            ));
            if gap > GAP {
                self.fault("arm loose too long at the cam's corner");
            }
        }
        let off = !up && !held;
        if self.overhang.is_none() && chain.running(world) {
            self.overhang = Some(chain.overhang(world));
        }
        let now = [off, chain.tilt(world) > CLEAR, chain.running(world), closed];
        let lying = touching(world, chain.ball, arm);
        for (what, now, last) in (0..4).map(|i| (EVENTS[i], now[i], self.now[i])).chain([(
            "ball on the switch",
            lying,
            self.lying,
        )]) {
            if now != last {
                let high = |b| world.scene.body_pose(b).map_or(f64::NAN, |p| p.position.y);
                let far = [
                    cam.turned(world),
                    chain.tilt(world),
                    chain.run(world),
                    high(chain.ball),
                    high(arm),
                ];
                self.story.push((time, what, now, far));
            }
        }
        self.lying = lying;
        let new = self.count(now, time);
        for i in 0..4 {
            if new[i] {
                if i > 0 && self.counts[i - 1] == 0 {
                    self.fault("something happened before what sets it off");
                }
                match i {
                    0 if cam.turned(world) < 0.9 * TURN => self.fault("cam had not turned"),
                    1 if !self.weight_down => self.fault("hook opened without the weight"),
                    3 if self.ball_first != Some(true) => self.fault("ball did not hit the switch"),
                    _ => {}
                }
            }
        }
    }

    /// Takes the arm's place on the cam, if it lies there as it should.
    fn settle(&mut self, place: f64, held: bool) {
        let [low, high] = self.range.unwrap_or([f64::NAN; 2]);
        let moved = high - low;
        self.rest = Some(place);
        self.notes.push(format!(
            "arm lies {:.3} mm below its drawn place, moved {:.4} mm before",
            1000.0 * place,
            1000.0 * moved
        ));
        if !(held && moved < STILL.1 && place.abs() <= ASIDE) {
            self.fault("arm did not lie still in its place on the cam");
        }
    }

    /// Counts what has just begun, and returns it.
    fn count(&mut self, now: [bool; 4], time: f64) -> [bool; 4] {
        let gone = self.counts[2] > 0 && self.overhang.is_some_and(|pull| pull >= SURE);
        let mut new = [0, 1, 2, 3].map(|i| now[i] && !self.now[i]);
        if new[1] && gone {
            new[1] = false;
            self.notes.push(format!(
                "{time:.3} s: hook opened again, the chain had gone"
            ));
        }
        for i in 0..4 {
            self.counts[i] += u32::from(new[i]);
        }
        self.now = now;
        new
    }

    /// Notes the pushes of ball and links on the switch's arm and the ball's lowest place.
    fn feel(&mut self, world: &RigidWorld, time: f64, chain: &TableChain, arm: BodyHandle) {
        let step = time - self.last;
        self.last = time;
        let mut sums = [[0.0; 2]; 2];
        for pair in world.contact_pairs() {
            let (sign, other) = match pair.bodies {
                [other, Some(b)] if b == arm => (1.0, other),
                [Some(a), other] if a == arm => (-1.0, other),
                _ => continue,
            };
            let sum = &mut sums[usize::from(other != Some(chain.ball))];
            for contact in &pair.points {
                let up = sign * contact.normal.y * contact.normal_impulse / step;
                sum[0] += up;
                sum[1] += up * contact.point.x;
            }
        }
        for (i, slot) in self.pushes.iter_mut().enumerate() {
            let [up, turn] = sums[i / 2];
            let force = if i % 2 == 0 { -up } else { up };
            if force > slot.force {
                *slot = Push {
                    time,
                    force,
                    place: turn / up,
                    rise: self.rise,
                };
            }
        }
        let scene = &world.scene;
        if let (Ok(speed), Ok(pose)) =
            (scene.body_velocity(chain.ball), scene.body_pose(chain.ball))
        {
            self.rise = speed.linear.y;
            let y = pose.position.y;
            self.lowest = Some(self.lowest.map_or(y, |low| low.min(y)));
        }
    }

    fn fault(&mut self, what: &'static str) {
        if !self.faults.contains(&what) {
            self.faults.push(what);
        }
    }

    /// Everything that did not happen as intended.
    pub fn faults(&self) -> Vec<String> {
        let mut out: Vec<String> = self.faults.iter().map(|&f| f.into()).collect();
        for (name, count) in EVENTS.iter().zip(self.counts) {
            if count != 1 {
                out.push(format!("{name} {count} times"));
            }
        }
        let gaps: Vec<f64> = self.ticks.windows(2).map(|w| w[1] - w[0]).collect();
        let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
        if gaps.len() < 3 || gaps.iter().any(|g| (g / mean - 1.0).abs() > UNEVEN) {
            out.push(format!("uneven ticks at {:.2?} s", self.ticks));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const O: bool = false;
    const X: bool = true;

    /// Counts of a run of states; the chain pulls `overhang` times what friction holds.
    fn counted(overhang: f64, steps: &[[bool; 4]]) -> ([u32; 4], usize) {
        let mut watch = Watch {
            overhang: Some(overhang),
            ..Watch::default()
        };
        for &step in steps {
            watch.count(step, 0.0);
        }
        (watch.counts, watch.notes.len())
    }

    /// The hook opens again after the chain has started.
    const LATE: [[bool; 4]; 5] = [
        [X, O, O, O],
        [X, X, O, O],
        [X, X, X, X],
        [X, O, X, X],
        [X, X, X, X],
    ];

    #[test]
    fn a_hook_that_opens_behind_a_running_chain_is_a_note() {
        assert_eq!(counted(1.3, &LATE), ([1; 4], 1));
    }

    #[test]
    fn a_hook_that_opens_behind_a_chain_that_could_stop_is_a_fault() {
        assert_eq!(counted(1.1, &LATE), ([1, 2, 1, 1], 0));
    }

    #[test]
    fn the_arm_has_to_lie_still_in_its_place() {
        for (range, place, held, right) in [
            ([0.0010, 0.00105], 0.00102, true, true),
            ([0.0010, 0.00105], 0.00102, false, false),
            ([0.0010, 0.00120], 0.00110, true, false),
            ([0.0021, 0.00212], 0.00211, true, false),
            ([-0.0021, -0.00209], -0.0021, true, false),
        ] {
            let mut watch = Watch {
                range: Some(range),
                ..Watch::default()
            };
            watch.settle(place, held);
            assert_eq!(watch.faults.is_empty(), right, "{range:?} {place} {held}");
        }
    }

    #[test]
    fn a_second_time_is_noticed() {
        let arm = [[X, O, O, O], [O; 4], [X, O, O, O]];
        assert_eq!(counted(1.3, &arm).0[0], 2);
        let hook = [[X, X, O, O], [X, O, O, O], [X, X, O, O], [X; 4]];
        assert_eq!(counted(1.3, &hook).0[1], 2);
        let switch = [[X; 4], [X, X, X, O], [X; 4]];
        assert_eq!(counted(1.3, &switch).0[3], 2);
    }
}
