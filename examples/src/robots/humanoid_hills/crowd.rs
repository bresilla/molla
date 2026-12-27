//! Two hundred humanoids out in the open country, each in a world of its own on the same terrain.

use super::body;
use super::net::{Random, Trace};
use super::policy::Policy;
use super::task::{ACTIONS, AROUND, Order, PERIOD, Pupil, SENSES, turn};
use super::walker::Work;
use super::world::{self, Country};
use molla_core::Result;
use molla_math::{Real, Vec3};
use molla_sim::Model;
use rayon::prelude::*;

pub const ROBOTS: usize = 200;
/// Half sizes of the ground the robots start on, and of the one they turn back at (m).
const START: [Real; 2] = [27.0, 20.0];
const TURN_BACK: [Real; 2] = [38.0, 34.0];
/// Least distance between two starts (m).
const APART: Real = 1.7;
/// Time a fallen robot stays down before it starts again (s).
const LIE: Real = 1.6;
/// Smallest rise from one foothold to the next that counts as a step climbed (m).
const RISE: Real = 0.02;

/// Where a robot starts and which way it is sent.
#[derive(Clone, Copy, Debug)]
pub struct Start {
    pub at: [Real; 2],
    pub yaw: Real,
    pub speed: Real,
}

pub struct Member {
    pub pupil: Pupil,
    pub start: Start,
    /// Time since the fall, while the robot is down (s).
    pub down: Option<Real>,
    pub falls: usize,
    /// Steps climbed and height gained by them since the stage began.
    pub climbed: usize,
    pub gained: Real,
    ground: Real,
    air: [bool; 2],
    energy: Real,
    /// Energy that neither motors nor contacts account for, and the motors' work (J).
    pub stray: Real,
    pub effort: Real,
    /// Largest torque over its limit, joint speed over its limit, and overlap of a sole (m).
    pub strain: Real,
    pub pace: Real,
    pub sunk: Real,
}

pub struct Crowd {
    pub model: Model,
    pub country: Country,
    pub members: Vec<Member>,
    /// Physics steps per usual physics step.
    pub halves: usize,
}

/// Starts on level spots, each sent where the most steps lie ahead.
fn starts(country: &Country, seed: u64) -> Vec<Start> {
    let field = &country.field;
    let mut random = Random(seed);
    let mut out: Vec<Start> = Vec::new();
    while out.len() < ROBOTS {
        let at = [0, 1].map(|k| random.between(-START[k], START[k]));
        let near = |s: &Start| (s.at[0] - at[0]).hypot(s.at[1] - at[1]) < APART;
        let around = |r: Real| {
            let h = field.height(at[0], at[1]);
            let turns = (0..8).map(|k| std::f64::consts::FRAC_PI_4 * Real::from(k));
            turns
                .into_iter()
                .all(|a| field.height(at[0] + r * a.cos(), at[1] + r * a.sin()) == h)
        };
        if out.iter().any(near) || !around(0.16) || !around(0.26) {
            continue;
        }
        let ahead = |yaw: Real| {
            let mut rises = 0;
            let mut before = field.height(at[0], at[1]);
            for k in 1..90 {
                let d = 0.1 * Real::from(k);
                let h = field.height(at[0] + d * yaw.cos(), at[1] - d * yaw.sin());
                rises += i32::from(h > before + RISE);
                before = h;
            }
            rises
        };
        let ways: Vec<Real> = (0..6).map(|_| random.between(-AROUND, AROUND)).collect();
        let yaw = ways.into_iter().max_by_key(|&y| ahead(y)).unwrap_or(0.0);
        out.push(Start {
            at,
            yaw,
            speed: random.between(0.55, 0.85),
        });
    }
    out
}

impl Crowd {
    pub fn new(seed: u64, halves: usize) -> Result<Self> {
        let model = body::model()?;
        let country = world::country(seed)?;
        let members = starts(&country, seed)
            .into_iter()
            .map(|start| {
                let mut pupil = Pupil::new(&model)?;
                pupil.walker.audit = Some(Work::default());
                Ok(Member {
                    pupil,
                    start,
                    down: None,
                    falls: 0,
                    climbed: 0,
                    gained: 0.0,
                    ground: 0.0,
                    air: [false; 2],
                    energy: 0.0,
                    stray: 0.0,
                    effort: 0.0,
                    strain: 0.0,
                    pace: 0.0,
                    sunk: 0.0,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut crowd = Self {
            model,
            country,
            members,
            halves,
        };
        crowd.begin()?;
        Ok(crowd)
    }

    /// Put every robot at its start and clear its account.
    pub fn begin(&mut self) -> Result<()> {
        let (model, country) = (&self.model, &self.country);
        self.members
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(k, m)| {
                (m.falls, m.climbed, m.gained) = (0, 0, 0.0);
                (m.stray, m.effort, m.strain, m.pace, m.sunk) = (0.0, 0.0, 0.0, 0.0, 0.0);
                m.restart(model, country, k as u64)
            })
    }

    /// One decision of `policy` for every robot.
    pub fn step(&mut self, policy: &Policy) -> Result<()> {
        let (model, country, halves) = (&self.model, &self.country, self.halves);
        self.members
            .par_chunks_mut(16)
            .enumerate()
            .try_for_each(|(c, members)| {
                let field = &country.field;
                let mut senses = vec![0.0; members.len() * SENSES];
                for (m, x) in members.iter_mut().zip(senses.chunks_exact_mut(SENSES)) {
                    m.steer();
                    m.pupil.sense(field, x);
                }
                let mut trace = Trace::default();
                let actions = policy.decide(&mut senses, &mut trace);
                for (k, (m, action)) in members
                    .iter_mut()
                    .zip(actions.chunks_exact(ACTIONS))
                    .enumerate()
                {
                    m.act(model, country, action, halves, (16 * c + k) as u64)?;
                }
                Ok(())
            })
    }

    pub fn standing(&self) -> usize {
        self.members.iter().filter(|m| m.down.is_none()).count()
    }

    /// Robots that have not fallen since the stage began.
    pub fn never_fell(&self) -> usize {
        self.members.iter().filter(|m| m.falls == 0).count()
    }

    /// Mean speed of all robots along the way asked, zero for those that are down (m/s).
    pub fn speed(&self) -> Real {
        let up = self.members.iter().filter(|m| m.down.is_none());
        let along = |m: &Member| {
            let (sin, cos) = m.pupil.order.heading.sin_cos();
            let speed = m.pupil.walker.qd();
            speed[0] * cos - speed[2] * sin
        };
        up.map(along).sum::<Real>() / ROBOTS as Real
    }

    /// Mean speed asked for (m/s).
    pub fn asked(&self) -> Real {
        self.members.iter().map(|m| m.start.speed).sum::<Real>() / ROBOTS as Real
    }

    pub fn climbed(&self) -> usize {
        self.members.iter().map(|m| m.climbed).sum()
    }
}

impl Member {
    fn restart(&mut self, model: &Model, country: &Country, seed: u64) -> Result<()> {
        let mut random = Random(seed + 1000 * self.falls as u64);
        let Start { at, yaw, speed } = self.start;
        self.pupil
            .start(model, &country.field, at, yaw, 0.3, &mut random)?;
        self.pupil.order = Order {
            speed,
            heading: yaw,
        };
        self.down = None;
        self.ground = country.field.height(at[0], at[1]);
        self.air = [false; 2];
        self.energy = self.pupil.walker.energy(model)?;
        Ok(())
    }

    /// Send the robot back when it comes to the edge of the country.
    fn steer(&mut self) {
        let at = self.pupil.walker.root().0;
        let out = [at.x, at.z]
            .iter()
            .zip(TURN_BACK)
            .any(|(p, most)| p.abs() > most);
        if out {
            self.pupil.order.heading = turn(at.z.atan2(-at.x));
        }
    }

    fn act(
        &mut self,
        model: &Model,
        country: &Country,
        action: &[f32],
        halves: usize,
        seed: u64,
    ) -> Result<()> {
        if let Some(since) = &mut self.down {
            *since += PERIOD;
            if *since > LIE {
                return self.restart(model, country, seed);
            }
        }
        let out = self.pupil.act(model, &country.field, action, halves)?;
        let w = &self.pupil.walker;
        if let Some(work) = w.audit {
            let energy = w.energy(model)?;
            self.stray += energy - self.energy - work.motors - work.contacts;
            self.effort += work.motors.abs();
            self.energy = energy;
        }
        self.pupil.walker.audit = Some(Work::default());
        self.strain = self.strain.max(self.pupil.strain);
        self.pace = self.pace.max(self.pupil.pace);
        self.sunk = self.sunk.max(self.pupil.sunk);
        if self.down.is_some() {
            return Ok(());
        }
        if out.fell {
            self.down = Some(0.0);
            self.falls += 1;
            return Ok(());
        }
        for side in 0..2 {
            let w = &self.pupil.walker;
            let air = w.load[side] < 40.0;
            if self.air[side] && !air {
                let sole =
                    w.pose(body::FEET[side])
                        .transform_point(Vec3::new(0.03, -body::ANKLE, 0.0));
                let ground = country.field.height(sole.x, sole.z);
                if ground > self.ground + RISE {
                    self.climbed += 1;
                    self.gained += ground - self.ground;
                }
                self.ground = ground;
            }
            self.air[side] = air;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_robots_start_apart_on_level_ground_and_restarts_repeat() {
        let mut crowd = Crowd::new(3, 1).unwrap();
        assert_eq!(crowd.members.len(), ROBOTS);
        for (k, a) in crowd.members.iter().enumerate() {
            for b in &crowd.members[..k] {
                let d = (a.start.at[0] - b.start.at[0]).hypot(a.start.at[1] - b.start.at[1]);
                assert!(d >= APART);
            }
        }
        let place = |c: &Crowd| c.members[17].pupil.walker.q().to_vec();
        let before = place(&crowd);
        crowd.begin().unwrap();
        assert_eq!(place(&crowd), before);
    }
}
