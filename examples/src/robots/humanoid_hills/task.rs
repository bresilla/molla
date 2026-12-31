//! What a humanoid senses, what it is asked to do, and how well it does it.

use super::body::{self, ARMS, HINGES, JOINTS, ROOT_Q, ROOT_V, WAIST};
use super::net::Random;
use super::walker::Walker;
use super::world;
use molla_core::Result;
use molla_geometry::block_field::BlockField;
use molla_math::{Quat, Real, Vec3};
use molla_sim::Model;

/// Physics steps in one decision, and decisions per second.
pub const REPEAT: usize = 4;
pub const RATE: usize = 60;
pub const PERIOD: Real = 1.0 / RATE as Real;
/// Steps per second of each foot, asked for by the rhythm in the reward.
const RHYTHM: Real = 1.3;
/// Share of a stride that a foot should stand.
const STANCE: Real = 0.58;
/// Wanted height of a swinging sole over the ground around it (m).
const CLEAR: Real = 0.07;
/// Joint angle for an action of one (rad).
const REACH: Real = 0.3;

/// Ground points the robot measures, forwards and to its right (m).
const AHEAD: [Real; 10] = [-0.4, -0.2, -0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8];
const ACROSS: [Real; 5] = [-0.25, -0.12, 0.0, 0.12, 0.25];

pub const ACTIONS: usize = JOINTS;
const FIXED: usize = 14;
pub const SENSES: usize = FIXED + 3 * JOINTS + AHEAD.len() * ACROSS.len();

/// Largest heading at a start, to either side (rad).
#[allow(clippy::approx_constant)]
pub const AROUND: Real = 3.14;

/// Speed along the heading and heading that a robot should follow.
#[derive(Clone, Copy, Debug, Default)]
pub struct Order {
    pub speed: Real,
    pub heading: Real,
}

/// A walker with its order, its memory and its account.
pub struct Pupil {
    pub walker: Walker,
    pub order: Order,
    /// Position in the stride, 0..1; the right foot is half a stride later.
    pub phase: Real,
    pub action: [f32; ACTIONS],
    pub time: Real,
    /// Largest torque over its limit, joint speed over its limit and overlap of a sole (m)
    /// during the last action.
    pub strain: Real,
    pub pace: Real,
    pub sunk: Real,
    /// Way that loaded feet slid during the last action (m).
    pub slid: Real,
    /// Highest rise the robot took off for in the last action (m).
    pub jump: Real,
    /// Speed along the heading at the end of the last action (m/s).
    pub ahead: Real,
}

/// Angle brought into -pi..pi.
pub fn turn(angle: Real) -> Real {
    let tau = std::f64::consts::TAU;
    angle - tau * (angle / tau).round()
}

/// Heading of an attitude: the angle about the vertical from X, positive to the left.
pub fn heading(attitude: Quat) -> Real {
    let ahead = attitude * Vec3::X;
    (-ahead.z).atan2(ahead.x)
}

/// Rate of turning asked for by an order.
fn turning(order: &Order, yaw: Real) -> Real {
    (1.5 * turn(order.heading - yaw)).clamp(-1.0, 1.0)
}

/// Share of the reward sum in each term, for the log.
pub const TERMS: usize = 6;

pub struct Outcome {
    pub reward: f32,
    pub fell: bool,
    pub terms: [f32; TERMS],
}

impl Pupil {
    pub fn new(model: &Model) -> Result<Self> {
        Ok(Self {
            walker: Walker::new(model)?,
            order: Order::default(),
            phase: 0.0,
            action: [0.0; ACTIONS],
            time: 0.0,
            strain: 0.0,
            pace: 0.0,
            sunk: 0.0,
            slid: 0.0,
            jump: 0.0,
            ahead: 0.0,
        })
    }

    /// Stand at (x, z) facing `yaw`, with the joints and speeds off by up to `rough`.
    pub fn start(
        &mut self,
        model: &Model,
        field: &BlockField,
        at: [Real; 2],
        yaw: Real,
        rough: Real,
        random: &mut Random,
    ) -> Result<()> {
        let mut ground = Real::NEG_INFINITY;
        for x in [-0.15, -0.05, 0.05, 0.15] {
            for z in [-0.15, -0.05, 0.05, 0.15] {
                ground = ground.max(field.height(at[0] + x, at[1] + z));
            }
        }
        let mut q = body::home(Vec3::new(at[0], ground + body::STAND + 0.005, at[1]), yaw);
        let mut qd = vec![0.0; ROOT_V + JOINTS];
        for q in &mut q[ROOT_Q..] {
            *q += rough * random.between(-0.1, 0.1);
        }
        q[ROOT_Q + 3] = q[ROOT_Q + 3].max(0.02);
        q[ROOT_Q + 9] = q[ROOT_Q + 9].max(0.02);
        q[1] += 0.02 * rough;
        for v in &mut qd {
            *v = rough * random.between(-0.4, 0.4);
        }
        self.walker.place(model, &q, &qd)?;
        self.phase = random.unit();
        self.action = [0.0; ACTIONS];
        self.time = 0.0;
        Ok(())
    }

    /// Write what the robot senses into `out`.
    pub fn sense(&self, field: &BlockField, out: &mut [f32]) {
        let (at, attitude) = self.walker.root();
        let (q, qd) = (self.walker.q(), self.walker.qd());
        let back = attitude.inverse();
        let speed = back * Vec3::new(qd[0], qd[1], qd[2]);
        let spin = back * Vec3::new(qd[3], qd[4], qd[5]);
        let up = back * Vec3::Y;
        let yaw = heading(attitude);
        let stride = std::f64::consts::TAU * self.phase;
        let fixed = [
            speed.x,
            speed.y,
            speed.z,
            0.3 * spin.x,
            0.3 * spin.y,
            0.3 * spin.z,
            up.x,
            up.y,
            up.z,
            self.order.speed,
            turning(&self.order, yaw),
            stride.sin(),
            stride.cos(),
            0.0,
        ];
        for (o, v) in out.iter_mut().zip(fixed) {
            *o = v as f32;
        }
        let joints = &mut out[FIXED..FIXED + 3 * JOINTS];
        for (k, h) in HINGES.iter().enumerate() {
            joints[k] = (q[ROOT_Q + k] - h.home) as f32;
            joints[JOINTS + k] = (0.06 * qd[ROOT_V + k]) as f32;
            joints[2 * JOINTS + k] = 0.5 * self.action[k];
        }
        let (s, c) = yaw.sin_cos();
        let ground = &mut out[FIXED + 3 * JOINTS..];
        for (row, x) in ground.chunks_exact_mut(ACROSS.len()).zip(AHEAD) {
            for (o, z) in row.iter_mut().zip(ACROSS) {
                let h = field.height(at.x + c * x + s * z, at.z - s * x + c * z);
                *o = (3.0 * (at.y - body::STAND - h)).clamp(-2.0, 2.0) as f32;
            }
        }
    }

    /// Whether foot `side` should stand at this point of the stride, and how far it is through
    /// its swing (0..1).
    fn beat(&self, side: usize) -> (bool, Real) {
        let p = (self.phase + 0.5 * side as Real).fract();
        (p < STANCE, ((p - STANCE) / (1.0 - STANCE)).max(0.0))
    }

    /// Carry out `action` for one period and score it.
    pub fn act(
        &mut self,
        model: &Model,
        field: &BlockField,
        action: &[f32],
        halves: usize,
    ) -> Result<Outcome> {
        let mut change = 0.0;
        for (k, h) in HINGES.iter().enumerate() {
            let a = action[k].clamp(-5.0, 5.0);
            change += f64::from(a - self.action[k]).powi(2);
            self.action[k] = a;
            self.walker.aim[k] =
                (h.home + REACH * f64::from(a)).clamp(h.range[0] - 0.2, h.range[1] + 0.2);
        }
        let before = self.walker.qd()[ROOT_V..].to_vec();
        let dt = PERIOD / (REPEAT * halves) as Real;
        let (mut effort, mut down) = (0.0, false);
        let (mut struck, mut slide) = ([0.0_f64; 2], [0.0_f64; 2]);
        (self.strain, self.pace, self.sunk, self.slid) = (0.0, 0.0, 0.0, 0.0);
        self.jump = 0.0;
        for _ in 0..REPEAT * halves {
            self.walker.step(model, field, dt)?;
            effort += self.walker.torque.iter().map(|t| t * t).sum::<Real>();
            down |= self.walker.down;
            let rise = self.walker.qd()[1].max(0.0);
            if self.walker.free && !down {
                self.jump = self.jump.max(rise * rise / 19.62);
            }
            self.sunk = self.sunk.max(self.walker.sunk);
            for (k, h) in HINGES.iter().enumerate() {
                self.strain = self.strain.max(self.walker.torque[k].abs() / h.torque);
                self.pace = self.pace.max(self.walker.qd()[ROOT_V + k].abs() / h.speed);
            }
            for (s, v) in slide.iter_mut().zip(self.walker.slide) {
                *s += v / (REPEAT * halves) as Real;
            }
            for (s, l) in struck.iter_mut().zip(self.walker.load) {
                *s = s.max(l);
            }
        }
        effort /= (REPEAT * halves) as Real;
        self.phase = (self.phase + RHYTHM * PERIOD).fract();
        self.time += PERIOD;

        let (at, attitude) = self.walker.root();
        let (q, qd) = (self.walker.q(), self.walker.qd());
        let yaw = heading(attitude);
        let (s, c) = yaw.sin_cos();
        let (ahead, aside) = (c * qd[0] - s * qd[2], s * qd[0] + c * qd[2]);
        self.ahead = ahead;
        let spin = attitude.inverse() * Vec3::new(qd[3], qd[4], qd[5]);
        let up = attitude.inverse() * Vec3::Y;
        let miss = (self.order.speed - ahead).powi(2) + aside * aside;
        let off = (turning(&self.order, yaw) - qd[4]).powi(2);

        let (mut rhythm, mut lift, mut slip, mut twist, mut stood) =
            (0.0, 0.0, 0.0, 0.0, Real::INFINITY);
        for side in 0..2 {
            let pose = self.walker.pose(body::FEET[side]);
            let speed = self
                .walker
                .speed_at(body::FEET[side], pose.position - Vec3::Y * body::ANKLE);
            let (stand, through) = self.beat(side);
            let loaded = self.walker.load[side] > 5.0;
            self.slid += slide[side] * PERIOD;
            rhythm += if stand == loaded { 0.5 } else { -0.5 };
            let sole = pose.transform_point(Vec3::new(0.03, -body::ANKLE, 0.0));
            let mut ground = field.height(sole.x, sole.z);
            stood = stood.min(ground);
            if stand {
                slip += if loaded {
                    speed.with_y(0.0).length()
                } else {
                    0.0
                };
                slip += 2.0 * slide[side];
            } else {
                let toward = pose.rotation * Vec3::X * 0.22;
                ground = ground.max(field.height(sole.x + toward.x, sole.z + toward.z));
                let wanted = CLEAR * (std::f64::consts::PI * through).sin();
                lift += (wanted - (sole.y - ground)).clamp(0.0, 0.15) / CLEAR;
            }
            let flat = pose.rotation * Vec3::Y;
            twist += flat.x * flat.x + flat.z * flat.z;
        }
        let gap = |k: usize| q[ROOT_Q + k] - HINGES[k].home;
        let mut pose = 0.0;
        for leg in body::LEGS {
            pose += gap(leg + 1).powi(2) + gap(leg + 2).powi(2);
        }
        pose += 2.0 * gap(WAIST).powi(2);
        let arms: Real = ARMS
            .iter()
            .map(|&a| gap(a).powi(2) + gap(a + 1).powi(2))
            .sum();
        let mut limits = 0.0;
        for (k, h) in HINGES.iter().enumerate() {
            let slack = 0.05 * (h.range[1] - h.range[0]);
            let v = q[ROOT_Q + k];
            let below = if h.range[0] == 0.0 {
                0.0
            } else {
                h.range[0] + slack - v
            };
            limits += below.max(v - h.range[1] + slack).max(0.0);
        }
        let jerk: Real = before
            .iter()
            .zip(&qd[ROOT_V..])
            .map(|(a, b)| ((b - a) / PERIOD).powi(2))
            .sum();
        let hang = (0.93 * body::STAND - (at.y - stood)).max(0.0);
        let hard: Real = struck.iter().map(|l| (l - 1100.0).max(0.0)).sum();

        let follow = 2.0 * (-miss / 0.2).exp() + 1.0 * (-off / 0.25).exp();
        let steps = rhythm - 0.4 * lift - 0.3 * slip;
        let trunk = -2.5 * (up.x * up.x + up.z * up.z)
            - 0.08 * (spin.x * spin.x + spin.z * spin.z)
            - 40.0 * hang * hang;
        let shape = -0.6 * pose - 0.15 * arms - 2.0 * limits - 0.5 * twist;
        let calm = -0.006 * change - 1.2e-5 * effort - 0.8e-7 * jerk - 3.0e-4 * hard;
        let alive = 0.6;
        let terms = [follow, steps, trunk, shape, calm, alive].map(|t| (t * PERIOD) as f32);
        let fell = down || up.y < 0.5 || !self.walker.finite();
        let mut reward: f32 = terms.iter().sum::<f32>().max(0.0);
        if fell {
            reward -= 1.0;
        }
        Ok(Outcome {
            reward: if reward.is_finite() { reward } else { -1.0 },
            fell,
            terms,
        })
    }
}

/// The senses of the robot's mirror image.
pub fn mirror_senses(from: &[f32], to: &mut [f32]) {
    to.copy_from_slice(from);
    for k in [2, 3, 4, 8, 10, 11, 12] {
        to[k] = -from[k];
    }
    for block in 0..3 {
        let at = FIXED + block * JOINTS;
        mirror_action(&from[at..at + JOINTS], &mut to[at..at + JOINTS]);
    }
    let at = FIXED + 3 * JOINTS;
    for row in to[at..].chunks_exact_mut(ACROSS.len()) {
        row.reverse();
    }
}

/// The action of the robot's mirror image.
pub fn mirror_action(from: &[f32], to: &mut [f32]) {
    for k in 0..JOINTS {
        let (other, sign) = body::mirror(k);
        to[other] = sign * from[k];
    }
}

/// A pupil on the training ground: its row, its lane, and the rules for moving between rows.
pub struct Seat {
    pub pupil: Pupil,
    pub random: Random,
    pub grade: usize,
    /// Whether the network sees and moves the mirror image of the robot in this lesson.
    mirrored: bool,
    lane: usize,
    from: Vec3,
    asked: Real,
    until: Real,
    shove: Real,
}

/// Length of a lesson (s).
pub const LESSON: Real = 20.0;

impl Seat {
    pub fn new(model: &Model, field: &BlockField, index: usize, seed: u64) -> Result<Self> {
        let mut seat = Self {
            pupil: Pupil::new(model)?,
            random: Random(
                seed.wrapping_mul(0x5851_F42D_4C95_7F2D)
                    .wrapping_add(index as u64 * 0x9E37_79B9),
            ),
            grade: 0,
            mirrored: false,
            lane: index % world::LANES,
            from: Vec3::ZERO,
            asked: 0.0,
            until: 0.0,
            shove: 0.0,
        };
        seat.begin(model, field)?;
        seat.pupil.time = seat.random.between(0.0, LESSON * 0.9);
        Ok(seat)
    }

    /// Start a lesson in the middle of the tile, on its hill or down in its pit.
    pub fn begin(&mut self, model: &Model, field: &BlockField) -> Result<()> {
        let [x, z] = world::tile_middle(self.grade, self.lane);
        let r = &mut self.random;
        let at = [x + r.between(-0.4, 0.4), z + r.between(-0.4, 0.4)];
        let yaw = r.between(-AROUND, AROUND);
        self.mirrored = r.unit() < 0.5;
        self.pupil.start(model, field, at, yaw, 1.0, r)?;
        self.from = self.pupil.walker.root().0;
        self.asked = 0.0;
        self.order(yaw);
        self.shove = self.random.between(3.0, 10.0);
        Ok(())
    }

    fn order(&mut self, yaw: Real) {
        let r = &mut self.random;
        let still = r.unit() < 0.04;
        self.pupil.order = Order {
            speed: if still { 0.0 } else { r.between(0.35, 0.95) },
            heading: turn(yaw + r.between(-1.6, 1.6)),
        };
        self.until = self.pupil.time + r.between(6.0, 12.0);
    }

    /// Write what the network gets to see of the robot into `out`.
    pub fn sense(&self, field: &BlockField, out: &mut [f32]) {
        if self.mirrored {
            let mut own = [0.0; SENSES];
            self.pupil.sense(field, &mut own);
            mirror_senses(&own, out);
        } else {
            self.pupil.sense(field, out);
        }
    }

    /// One period of the lesson. The second value says that the lesson ended without a fall.
    pub fn act(
        &mut self,
        model: &Model,
        field: &BlockField,
        action: &[f32],
    ) -> Result<(Outcome, bool)> {
        let mut own = [0.0; ACTIONS];
        if self.mirrored {
            mirror_action(action, &mut own);
        } else {
            own.copy_from_slice(action);
        }
        let out = self.pupil.act(model, field, &own, 1)?;
        self.asked += self.pupil.order.speed * PERIOD;
        let t = self.pupil.time;
        if t >= self.until {
            let yaw = heading(self.pupil.walker.root().1);
            self.order(yaw);
        }
        if t >= self.shove {
            self.shove = t + self.random.between(4.0, 10.0);
            let push = [0; 2].map(|_| self.random.between(-0.5, 0.5));
            self.pupil.walker.shove(model, push)?;
        }
        Ok((out, t >= LESSON))
    }

    /// Move up a row after leaving the tile, down after covering less than half the way asked.
    pub fn grade(&mut self) {
        let way = (self.pupil.walker.root().0 - self.from)
            .with_y(0.0)
            .length();
        if way > 0.5 * world::TILE {
            self.grade += 1;
            if self.grade >= world::GRADES {
                self.grade = self.random.below(world::GRADES);
            }
        } else if way < 0.5 * self.asked.min(world::TILE) && self.grade > 0 {
            self.grade -= 1;
        }
        self.lane = self.random.below(world::LANES);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirrored_twice_is_the_same_and_the_mirror_robot_senses_the_mirror_senses() {
        let model = body::model().unwrap();
        let mut random = Random(4);
        let heights = (0..400)
            .map(|_| 0.05 * random.below(4) as f64)
            .collect::<Vec<_>>();
        let flip: Vec<f64> = (0..20)
            .rev()
            .flat_map(|j| heights[20 * j..20 * j + 20].to_vec())
            .collect();
        let field = |h: Vec<f64>| BlockField::new(20, 20, 0.2, [-2.0, -2.0], h).unwrap();
        let mut a = Pupil::new(&model).unwrap();
        a.start(
            &model,
            &field(heights.clone()),
            [0.03, 0.05],
            0.4,
            1.0,
            &mut random,
        )
        .unwrap();
        a.order = Order {
            speed: 0.7,
            heading: 0.9,
        };
        a.action = std::array::from_fn(|_| random.normal());
        let (q, qd) = (a.walker.q().to_vec(), a.walker.qd().to_vec());
        let mut b = Pupil::new(&model).unwrap();
        let mut p = q.clone();
        let mut pd = qd.clone();
        for (k, s) in [(2, -1.0), (3, -1.0), (4, -1.0)] {
            p[k] = s * q[k];
        }
        for k in [2, 3, 4] {
            pd[k] = -qd[k];
        }
        for k in 0..JOINTS {
            let (other, sign) = body::mirror(k);
            p[ROOT_Q + other] = f64::from(sign) * q[ROOT_Q + k];
            pd[ROOT_V + other] = f64::from(sign) * qd[ROOT_V + k];
        }
        b.walker.place(&model, &p, &pd).unwrap();
        b.order = Order {
            speed: 0.7,
            heading: -0.9,
        };
        b.phase = (a.phase + 0.5).fract();
        mirror_action(&a.action.clone(), &mut b.action);
        let (mut sa, mut sb, mut sm) = (vec![0.0; SENSES], vec![0.0; SENSES], vec![0.0; SENSES]);
        a.sense(&field(heights), &mut sa);
        b.sense(&field(flip), &mut sb);
        mirror_senses(&sa, &mut sm);
        for k in 0..SENSES {
            assert!((sb[k] - sm[k]).abs() < 1e-5, "{k}: {} {}", sb[k], sm[k]);
        }
        let mut again = vec![0.0; SENSES];
        mirror_senses(&sm, &mut again);
        assert_eq!(again, sa);
    }
}
