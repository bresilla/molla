//! Shape of the fleet's arm, and the goals and joint moves of every arm.

use crate::harness::prelude::*;
use molla_solvers::{BatchIkSolver, IkTarget};

pub const DOFS: usize = 7;
/// Height of the shoulder over the floor, and lengths from shoulder to elbow, elbow to wrist
/// and wrist to tip (m).
pub const SHOULDER: f64 = 0.30;
pub const UPPER: f64 = 0.26;
pub const FORE: f64 = 0.24;
pub const HAND: f64 = 0.14;
/// Joint stops, the same both ways (rad), and the room the plan leaves before them.
pub const STOPS: [f64; DOFS] = [2.9, 1.7, 2.9, 2.3, 2.9, 2.0, 2.9];
pub const STOP_ROOM: f64 = 0.1;
/// Time to move to a goal and time to rest on it (s).
pub const MOVE: f64 = 1.5;
pub const REST: f64 = 0.6;
pub const PERIOD: f64 = MOVE + REST;
/// Speed at which the starts of the moves run outwards through the field (m/s).
const WAVE: f64 = 20.0;
/// Largest random delay on top of the wave (s).
const JITTER: f64 = 0.3;
/// Largest distance between a goal and the tip of the joint angles planned for it (m).
pub const GOAL_FIT: f64 = 2.0e-4;
/// Shortest and longest straight way between two goals of an arm (m).
const HOP: [f64; 2] = [0.3, 0.8];
/// Largest turn of a joint in one move (rad).
pub const TURN: f64 = 2.6;
const TRIES: u32 = 64;

/// Repeatable random number in 0..1 for the parts of `key`.
fn random(key: [u64; 4]) -> f64 {
    let mut x = 0x9e37_79b9_7f4a_7c15_u64;
    for part in key {
        x = (x ^ part).wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
    }
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// Elbow, wrist and tip over the arm's own place, Z up, for joint angles `q`.
pub fn reach(q: &[f64; DOFS]) -> [Vec3; 3] {
    let mut turn = Quat::from_rotation_z(q[0]) * Quat::from_rotation_y(q[1]);
    let elbow = Vec3::Z * SHOULDER + turn * (Vec3::Z * UPPER);
    turn = turn * Quat::from_rotation_z(q[2]) * Quat::from_rotation_y(q[3]);
    let wrist = elbow + turn * (Vec3::Z * FORE);
    turn = turn * Quat::from_rotation_z(q[4]) * Quat::from_rotation_y(q[5]);
    [elbow, wrist, wrist + turn * (Vec3::Z * HAND)]
}

/// True when elbow, wrist and tip keep off the floor and the arm's own column.
fn clear(q: &[f64; DOFS]) -> bool {
    reach(q)
        .iter()
        .all(|p| p.z >= 0.10 && (p.z >= 0.45 || p.x.hypot(p.y) >= 0.14))
}

/// Share of a move done at the share `u` of its time, and its rate: no speed or acceleration
/// at either end.
fn ease(u: f64) -> [f64; 2] {
    let u = u.clamp(0.0, 1.0);
    [
        u * u * u * (10.0 - 15.0 * u + 6.0 * u * u),
        30.0 * u * u * (1.0 - u) * (1.0 - u),
    ]
}

/// Joint angles between `from` and `to` at the share `s` of the way.
fn between(from: &[f64; DOFS], to: &[f64; DOFS], s: f64) -> [f64; DOFS] {
    std::array::from_fn(|j| from[j] + (to[j] - from[j]) * s)
}

/// Random joint angles inside the planned range whose tip is a good place for a goal.
fn sample(name: u64, cycle: u32, attempt: u32) -> [f64; DOFS] {
    let mut round = 0;
    loop {
        let q = std::array::from_fn(|j| {
            let key = [
                name,
                u64::from(cycle),
                (u64::from(attempt) << 32) | round,
                j as u64,
            ];
            (2.0 * random(key) - 1.0) * (STOPS[j] - STOP_ROOM)
        });
        let tip = reach(&q)[2];
        let out = tip.x.hypot(tip.y);
        if clear(&q) && (0.25..=0.52).contains(&out) && (0.14..=0.72).contains(&tip.z) {
            return q;
        }
        round += 1;
    }
}

/// Moves of every arm: from one goal to the next by its own clock.
#[derive(Clone)]
pub struct Plan {
    /// Number each arm draws its random goals and its clock from.
    names: Vec<u64>,
    from: Vec<[f64; DOFS]>,
    to: Vec<[f64; DOFS]>,
    /// Time the current move starts, or the first one will (s).
    start: Vec<f64>,
    /// Goal over the arm's own place, Z up (m).
    pub goal: Vec<Vec3>,
    /// Goals given to each arm so far.
    pub cycle: Vec<u32>,
    /// Moves that took the sampled angles instead of the solved ones.
    pub fallbacks: usize,
}

impl Plan {
    /// Every arm at a random pose of its own, `far[i]` metres from the middle of the field.
    pub fn new(names: Vec<u64>, far: &[f64]) -> Self {
        let home: Vec<_> = names.iter().map(|&name| sample(name, 0, 0)).collect();
        let start = names
            .iter()
            .zip(far)
            .map(|(&name, far)| (far / WAVE + JITTER * random([name, 7, 7, 7])) % PERIOD)
            .collect();
        Self {
            goal: home.iter().map(|q| reach(q)[2]).collect(),
            cycle: vec![0; names.len()],
            names,
            from: home.clone(),
            to: home,
            start,
            fallbacks: 0,
        }
    }

    pub fn home(&self, arm: usize) -> [f64; DOFS] {
        self.from[arm]
    }

    /// Start `arm` from `home` instead of its random pose.
    pub fn set_home(&mut self, arm: usize, home: [f64; DOFS]) {
        self.from[arm] = home;
        self.to[arm] = home;
        self.goal[arm] = reach(&home)[2];
    }

    /// Joint angles and rates asked of `arm` at `time`.
    pub fn command(&self, arm: usize, time: f64) -> [[f64; DOFS]; 2] {
        let [s, rate] = ease((time - self.start[arm]) / MOVE);
        let (from, to) = (&self.from[arm], &self.to[arm]);
        [
            between(from, to, s),
            std::array::from_fn(|j| (to[j] - from[j]) * rate / MOVE),
        ]
    }

    /// Arms whose next move starts before `until`.
    pub fn due(&self, until: f64) -> Vec<usize> {
        let next = |a: usize| self.start[a] + if self.cycle[a] == 0 { 0.0 } else { PERIOD };
        (0..self.start.len()).filter(|&a| next(a) < until).collect()
    }

    /// Give each of `arms` a new goal: joint angles from one batch of inverse kinematics,
    /// tried again with other goals where the way is not free.
    pub fn renew(&mut self, arms: &[usize], ik: &mut BatchIkSolver) -> Result<()> {
        let mut open = arms.to_vec();
        for attempt in 0..TRIES {
            if open.is_empty() {
                break;
            }
            let picks: Vec<[f64; DOFS]> = open
                .iter()
                .map(|&a| {
                    let near = self.goal[a];
                    let hop = |q: &[f64; DOFS]| (reach(q)[2] - near).length();
                    let mut pick = (0..)
                        .map(|k| sample(self.names[a], self.cycle[a] + 1, (attempt << 16) | k))
                        .find(|q| (HOP[0]..=HOP[1]).contains(&hop(q)))
                        .unwrap_or_default();
                    let roll = self.to[a][DOFS - 1];
                    pick[DOFS - 1] = pick[DOFS - 1].clamp(roll - TURN, roll + TURN);
                    pick
                })
                .collect();
            let targets: Vec<IkTarget> = picks
                .iter()
                .map(|q| IkTarget::position(reach(q)[2]).with_point_local(super::fleet::TIP))
                .collect();
            let seeds: Vec<[f64; DOFS]> = open.iter().map(|&a| self.to[a]).collect();
            let solved = ik.solve_batch(&targets, &seeds)?;
            let mut left = Vec::new();
            for ((&a, pick), answer) in open.iter().zip(&picks).zip(&solved) {
                let goal = reach(pick)[2];
                let mut q: [f64; DOFS] = answer.q.as_slice().try_into()?;
                q[DOFS - 1] = pick[DOFS - 1];
                let fits = (reach(&q)[2] - goal).length() <= GOAL_FIT;
                if fits && self.free(a, &q) {
                    self.accept(a, q, goal);
                } else if self.free(a, pick) {
                    self.fallbacks += 1;
                    self.accept(a, *pick, goal);
                } else {
                    left.push(a);
                }
            }
            open = left;
        }
        if open.is_empty() {
            Ok(())
        } else {
            Err(format!("no free way to a goal for arms {open:?}").into())
        }
    }

    /// True when `arm` can go from where it is to `to` within the planned range, off the floor
    /// and off its own column.
    fn free(&self, arm: usize, to: &[f64; DOFS]) -> bool {
        let from = &self.to[arm];
        let near = |j: usize| to[j].abs() <= STOPS[j] - STOP_ROOM + 1e-6;
        (0..DOFS).all(|j| near(j) && (to[j] - from[j]).abs() <= TURN + 1e-9)
            && (1..=12).all(|k| clear(&between(from, to, f64::from(k) / 12.0)))
    }

    fn accept(&mut self, arm: usize, to: [f64; DOFS], goal: Vec3) {
        if self.cycle[arm] > 0 {
            self.start[arm] += PERIOD;
        }
        self.from[arm] = self.to[arm];
        self.to[arm] = to;
        self.goal[arm] = goal;
        self.cycle[arm] += 1;
    }
}
