//! Proximal policy optimisation over a class of humanoids, on the processor.
//!
//! Every update plays a stretch of 24 decisions with each robot, estimates advantages with
//! GAE and takes clipped policy-gradient steps with a learning rate held to a fixed change of
//! the policy. In half of the lessons the network sees and moves the robot's mirror image.

use super::net::{Adam, Net, Random, Trace};
use super::policy::{Policy, Scale};
use super::task::{ACTIONS, SENSES, Seat, TERMS};
use super::{body, world};
use molla_core::{Error, Result};
use molla_geometry::block_field::BlockField;
use molla_sim::Model;
use rayon::prelude::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const STRETCH: usize = 24;
/// Robots played by one task.
const GROUP: usize = 16;
const BATCH: usize = 8192;
const SHARD: usize = 256;
const EPOCHS: usize = 4;
const DISCOUNT: f32 = 0.99;
const TRACE: f32 = 0.95;
const CLIP: f32 = 0.2;
const ENTROPY: f32 = 0.004;
/// Wanted change of the policy per update.
const CHANGE: f32 = 0.01;
const RATES: [f32; 2] = [2.0e-5, 1.5e-3];
const HIDDEN: [usize; 3] = [192, 96, 64];
/// Spread of the actions tried at the start, and the least one.
const SPREAD: [f32; 2] = [0.8, 0.12];
const MAGIC: u32 = 0x4855_4d32;

/// Samples of one group of robots over one stretch, decision by decision.
#[derive(Default)]
struct Play {
    senses: Vec<f32>,
    actions: Vec<f32>,
    means: Vec<f32>,
    chance: Vec<f32>,
    value: Vec<f32>,
    reward: Vec<f32>,
    over: Vec<bool>,
    advantage: Vec<f32>,
    target: Vec<f32>,
    actor: Trace,
    critic: Trace,
    tally: Tally,
}

/// Sums over the lessons of a stretch.
#[derive(Clone, Copy, Default)]
struct Tally {
    ends: f64,
    falls: f64,
    length: f64,
    terms: [f64; TERMS],
    /// Way slid by standing feet (m), and deepest overlap of a sole (m).
    slid: f64,
    sunk: f64,
    jump: f64,
    /// Speed along the heading and the one asked for (m/s).
    speed: [f64; 2],
}

pub struct School {
    model: Model,
    field: BlockField,
    seats: Vec<Seat>,
    plays: Vec<Play>,
    actor: Net,
    critic: Net,
    spread: Vec<f32>,
    adam: [Adam; 3],
    pub scale: Scale,
    rate: f32,
    random: Random,
    pub updates: u64,
    pub steps: u64,
}

/// Logarithm of the chance of `action` under a normal distribution, without its constant.
fn chance(action: &[f32], mean: &[f32], spread: &[f32]) -> f32 {
    let mut sum = 0.0;
    for k in 0..ACTIONS {
        let z = (action[k] - mean[k]) * (-spread[k]).exp();
        sum -= 0.5 * z * z + spread[k];
    }
    sum
}

/// Gradients of one shard of a batch.
struct Pull {
    actor: Vec<f32>,
    critic: Vec<f32>,
    spread: Vec<f32>,
    change: f32,
    miss: f32,
}

impl School {
    pub fn new(robots: usize, seed: u64) -> Result<Self> {
        let model = body::model()?;
        let field = world::school(seed)?;
        let seats: Vec<Seat> = (0..robots)
            .into_par_iter()
            .map(|k| Seat::new(&model, &field, k, seed))
            .collect::<Result<_>>()?;
        let mut random = Random(seed);
        let sizes = |out: usize| [&[SENSES][..], &HIDDEN, &[out]].concat();
        let actor = Net::new(&sizes(ACTIONS), 0.05, &mut random);
        let critic = Net::new(&sizes(1), 0.5, &mut random);
        Ok(Self {
            model,
            field,
            plays: (0..robots.div_ceil(GROUP))
                .map(|_| Play::default())
                .collect(),
            seats,
            adam: [
                Adam::new(actor.weights.len()),
                Adam::new(critic.weights.len()),
                Adam::new(ACTIONS),
            ],
            actor,
            critic,
            spread: vec![SPREAD[0].ln(); ACTIONS],
            scale: Scale::plain(SENSES),
            rate: 5.0e-4,
            random,
            updates: 0,
            steps: 0,
        })
    }

    pub fn policy(&self) -> Policy {
        Policy {
            net: self.actor.clone(),
            scale: self.scale.clone(),
        }
    }

    /// Let every group play one stretch and rate its decisions.
    fn play(&mut self) -> Result<Tally> {
        let (model, field, scale) = (&self.model, &self.field, &self.scale);
        let (actor, critic, spread) = (&self.actor, &self.critic, &self.spread);
        self.seats
            .par_chunks_mut(GROUP)
            .zip(&mut self.plays)
            .try_for_each(|(seats, play)| {
                play.stretch(seats, model, field, scale, actor, critic, spread)
            })?;
        let mut all = Tally::default();
        for play in &self.plays {
            all.ends += play.tally.ends;
            all.falls += play.tally.falls;
            all.length += play.tally.length;
            all.slid += play.tally.slid;
            all.speed[0] += play.tally.speed[0];
            all.speed[1] += play.tally.speed[1];
            all.sunk = all.sunk.max(play.tally.sunk);
            all.jump = all.jump.max(play.tally.jump);
            for (a, b) in all.terms.iter_mut().zip(play.tally.terms) {
                *a += b;
            }
        }
        self.steps += (self.seats.len() * STRETCH) as u64;
        Ok(all)
    }

    /// Senses seen in the last stretch enter the running mean and spread.
    fn gauge(&mut self) {
        let sums: Vec<(Vec<f64>, Vec<f64>, f64)> = self
            .plays
            .par_iter()
            .map(|play| {
                let (mut a, mut b) = (vec![0.0; SENSES], vec![0.0; SENSES]);
                for x in play.senses.chunks_exact(SENSES) {
                    for k in 0..SENSES {
                        let v = f64::from(x[k]);
                        a[k] += v;
                        b[k] += v * v;
                    }
                }
                (a, b, (play.senses.len() / SENSES) as f64)
            })
            .collect();
        let n: f64 = sums.iter().map(|s| s.2).sum();
        let mean: Vec<f64> = (0..SENSES)
            .map(|k| sums.iter().map(|s| s.0[k]).sum::<f64>() / n)
            .collect();
        let spread: Vec<f64> = (0..SENSES)
            .map(|k| sums.iter().map(|s| s.1[k]).sum::<f64>() / n - mean[k] * mean[k])
            .collect();
        self.scale.add(&mean, &spread, n);
    }

    /// Gradients over the samples `picks`: group and sample in it.
    fn pull(&self, picks: &[(u32, u32)], gain: (f32, f32), used: &Scale, before: &[f32]) -> Pull {
        let mut senses = vec![0.0; picks.len() * SENSES];
        let mut wanted = Vec::with_capacity(picks.len());
        for (&(g, i), x) in picks.iter().zip(senses.chunks_exact_mut(SENSES)) {
            let (play, i) = (&self.plays[g as usize], i as usize);
            let from = &play.senses[i * SENSES..(i + 1) * SENSES];
            let part = i * ACTIONS..(i + 1) * ACTIONS;
            let (mut action, mut mean) = ([0.0; ACTIONS], [0.0; ACTIONS]);
            x.copy_from_slice(from);
            action.copy_from_slice(&play.actions[part.clone()]);
            mean.copy_from_slice(&play.means[part]);
            wanted.push((
                action,
                mean,
                play.chance[i],
                (play.advantage[i] - gain.0) * gain.1,
                play.target[i],
            ));
        }
        used.apply(&mut senses);
        let mut out = Pull {
            actor: vec![0.0; self.actor.weights.len()],
            critic: vec![0.0; self.critic.weights.len()],
            spread: vec![0.0; ACTIONS],
            change: 0.0,
            miss: 0.0,
        };
        let mut trace = Trace::default();
        let means = self.actor.run(&senses, &mut trace).to_vec();
        let mut seed = vec![0.0; means.len()];
        for ((mean, seed), (action, old, chance_old, advantage, _)) in means
            .chunks_exact(ACTIONS)
            .zip(seed.chunks_exact_mut(ACTIONS))
            .zip(&wanted)
        {
            let ratio = (chance(action, mean, &self.spread) - chance_old)
                .clamp(-10.0, 10.0)
                .exp();
            let stopped = (ratio > 1.0 + CLIP && *advantage > 0.0)
                || (ratio < 1.0 - CLIP && *advantage < 0.0);
            let pull = if stopped { 0.0 } else { advantage * ratio };
            for k in 0..ACTIONS {
                let tight = (-2.0 * self.spread[k]).exp();
                let away = action[k] - mean[k];
                seed[k] = -pull * away * tight;
                out.spread[k] -= pull * (away * away * tight - 1.0) + ENTROPY;
                let was = (2.0 * before[k]).exp();
                out.change += self.spread[k] - before[k] - 0.5
                    + 0.5 * tight * (was + (old[k] - mean[k]).powi(2));
            }
        }
        self.actor.pull(&mut trace, &seed, &mut out.actor);
        let values = self.critic.run(&senses, &mut trace);
        let seed: Vec<f32> = values.iter().zip(&wanted).map(|(v, w)| v - w.4).collect();
        out.miss = seed.iter().map(|s| s * s).sum();
        self.critic.pull(&mut trace, &seed, &mut out.critic);
        out
    }

    /// Improve the two networks on the last stretch. Returns the change of the policy and the
    /// error of the critic.
    fn learn(&mut self) -> (f32, f32) {
        let used = self.scale.clone();
        let before = self.spread.clone();
        let mut picks: Vec<(u32, u32)> = Vec::new();
        for (g, play) in self.plays.iter().enumerate() {
            picks.extend((0..play.reward.len()).map(|i| (g as u32, i as u32)));
        }
        let n = picks.len() as f32;
        let all = || self.plays.iter().flat_map(|p| &p.advantage);
        let mean = all().sum::<f32>() / n;
        let spread = (all().map(|a| (a - mean).powi(2)).sum::<f32>() / n).sqrt();
        let gain = (mean, 1.0 / (spread + 1.0e-6));
        let (mut change, mut miss, mut rounds) = (0.0, 0.0, 0.0);
        for _ in 0..EPOCHS {
            for i in (1..picks.len()).rev() {
                picks.swap(i, self.random.below(i + 1));
            }
            for batch in picks.chunks(BATCH) {
                if batch.len() < BATCH / 2 {
                    continue;
                }
                let pulls: Vec<Pull> = batch
                    .par_chunks(SHARD)
                    .map(|shard| self.pull(shard, gain, &used, &before))
                    .collect();
                let scale = 1.0 / batch.len() as f32;
                let sum = |part: fn(&Pull) -> &Vec<f32>| {
                    let mut total = vec![0.0; part(&pulls[0]).len()];
                    for pull in &pulls {
                        for (t, v) in total.iter_mut().zip(part(pull)) {
                            *t += scale * v;
                        }
                    }
                    let size = total.iter().map(|v| v * v).sum::<f32>().sqrt();
                    let cut = (1.0 / size).min(1.0);
                    total.iter_mut().for_each(|v| *v *= cut);
                    total
                };
                let grads = [sum(|p| &p.actor), sum(|p| &p.critic), sum(|p| &p.spread)];
                let moved = scale * pulls.iter().map(|p| p.change).sum::<f32>();
                if moved > 2.0 * CHANGE {
                    self.rate = (self.rate / 1.5).max(RATES[0]);
                } else if moved < 0.5 * CHANGE {
                    self.rate = (self.rate * 1.5).min(RATES[1]);
                }
                if grads.iter().flatten().all(|g| g.is_finite()) {
                    self.adam[0].step(&mut self.actor.weights, &grads[0], self.rate);
                    self.adam[1].step(&mut self.critic.weights, &grads[1], self.rate.max(3.0e-4));
                    self.adam[2].step(&mut self.spread, &grads[2], self.rate);
                }
                let even = self.spread.clone();
                for k in 0..ACTIONS {
                    let other = even[body::mirror(k).0];
                    self.spread[k] = (0.5 * (even[k] + other)).clamp(SPREAD[1].ln(), 0.2);
                }
                change += moved;
                miss += scale * pulls.iter().map(|p| p.miss).sum::<f32>();
                rounds += 1.0;
            }
        }
        (change / rounds, miss / rounds)
    }

    /// Learn the usual size of every sense from the untrained robots.
    pub fn warm_up(&mut self) -> Result<()> {
        for _ in 0..4 {
            self.play()?;
            self.gauge();
        }
        self.steps = 0;
        Ok(())
    }

    /// One update; returns a line for the log.
    pub fn update(&mut self) -> Result<String> {
        let start = Instant::now();
        let tally = self.play()?;
        let played = start.elapsed().as_secs_f64();
        let (change, miss) = self.learn();
        self.gauge();
        self.updates += 1;
        let n = (self.seats.len() * STRETCH) as f64;
        let ends = tally.ends.max(1.0);
        let grade =
            self.seats.iter().map(|s| s.grade).sum::<usize>() as f64 / self.seats.len() as f64;
        let mut rows = [0; world::GRADES];
        self.seats.iter().for_each(|s| rows[s.grade] += 1);
        let terms: Vec<String> = tally
            .terms
            .iter()
            .map(|t| format!("{:+.3}", super::task::RATE as f64 * t / n))
            .collect();
        let spread = self.spread.iter().map(|s| s.exp()).sum::<f32>() / ACTIONS as f32;
        Ok(format!(
            "{} steps {:.2}M reward {:.3} length {:.0} falls {:.2} grade {grade:.2} rows {rows:?} terms {} speed {:.2} of {:.2} slide {:.3} m/s sunk {:.1} mm jump {:.0} mm spread {spread:.3} change {change:.4} miss {miss:.3} rate {:.1e} play {played:.2} s all {:.2} s",
            self.updates,
            self.steps as f64 * 1e-6,
            super::task::RATE as f64 * tally.terms.iter().sum::<f64>() / n,
            tally.length / ends,
            tally.falls / ends,
            terms.join(" "),
            tally.speed[0] / n,
            tally.speed[1] / n,
            super::task::RATE as f64 * tally.slid / n,
            1000.0 * tally.sunk,
            1000.0 * tally.jump,
            self.rate,
            start.elapsed().as_secs_f64()
        ))
    }

    /// Everything the training needs to go on, apart from where the robots stand.
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut out: Vec<u8> = Vec::new();
        out.extend(MAGIC.to_le_bytes());
        for v in [
            self.updates,
            self.steps,
            self.random.0,
            self.scale.count.to_bits(),
        ] {
            out.extend(v.to_le_bytes());
        }
        out.extend(self.rate.to_le_bytes());
        self.adam
            .iter()
            .for_each(|a| out.extend(a.steps.to_le_bytes()));
        for block in self.blocks() {
            block.iter().for_each(|v| out.extend(v.to_le_bytes()));
        }
        out.extend(self.seats.iter().map(|s| s.grade as u8));
        let part = path.with_extension("part");
        let write = || -> std::io::Result<()> {
            let mut file = std::fs::File::create(&part)?;
            file.write_all(&out)?;
            file.sync_all()?;
            std::fs::rename(&part, path)
        };
        write().map_err(|e| Error::Build(format!("cannot write {}: {e}", path.display())))
    }

    fn blocks(&self) -> [&Vec<f32>; 11] {
        let [a, b, c] = &self.adam;
        [
            &self.actor.weights,
            &self.critic.weights,
            &self.spread,
            &self.scale.mean,
            &self.scale.square,
            &a.mean,
            &a.square,
            &b.mean,
            &b.square,
            &c.mean,
            &c.square,
        ]
    }

    /// Go on from a file written by [`Self::save`]; every robot starts a new lesson in its row.
    pub fn load(&mut self, path: &Path) -> Result<()> {
        let broken = |why: &str| Error::Build(format!("cannot read {}: {why}", path.display()));
        let bytes = std::fs::read(path).map_err(|e| broken(&e.to_string()))?;
        let numbers: usize = self.blocks().iter().map(|b| b.len()).sum();
        let head = 4 + 32 + 4 + 12;
        if bytes.len() < head + 4 * numbers || bytes[..4] != MAGIC.to_le_bytes() {
            return Err(broken("wrong size or kind"));
        }
        let long = |at: usize| u64::from_le_bytes(std::array::from_fn(|k| bytes[at + k]));
        let word = |at: usize| -> [u8; 4] { std::array::from_fn(|k| bytes[at + k]) };
        self.updates = long(4);
        self.steps = long(12);
        self.random = Random(long(20));
        self.scale.count = f64::from_bits(long(28));
        self.rate = f32::from_le_bytes(word(36));
        let mut at = head;
        let [a, b, c] = &mut self.adam;
        for (k, adam) in [&mut *a, &mut *b, &mut *c].into_iter().enumerate() {
            adam.steps = u32::from_le_bytes(word(40 + 4 * k));
        }
        for block in [
            &mut self.actor.weights,
            &mut self.critic.weights,
            &mut self.spread,
            &mut self.scale.mean,
            &mut self.scale.square,
            &mut a.mean,
            &mut a.square,
            &mut b.mean,
            &mut b.square,
            &mut c.mean,
            &mut c.square,
        ] {
            for v in block.iter_mut() {
                *v = f32::from_le_bytes(word(at));
                at += 4;
            }
        }
        let (model, field, updates) = (&self.model, &self.field, self.updates);
        let grades = &bytes[at..];
        self.seats
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(k, seat)| {
                seat.random.0 ^= updates.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let grade = grades.get(k % grades.len().max(1)).copied().unwrap_or(0);
                seat.grade = usize::from(grade).min(world::GRADES - 1);
                seat.begin(model, field)?;
                seat.pupil.time = seat.random.between(0.0, 18.0);
                Ok(())
            })
    }
}

impl Play {
    fn stretch(
        &mut self,
        seats: &mut [Seat],
        model: &Model,
        field: &BlockField,
        scale: &Scale,
        actor: &Net,
        critic: &Net,
        spread: &[f32],
    ) -> Result<()> {
        let n = seats.len();
        self.senses.resize(STRETCH * n * SENSES, 0.0);
        for v in [
            &mut self.actions,
            &mut self.means,
            &mut self.chance,
            &mut self.value,
            &mut self.reward,
        ] {
            v.clear();
        }
        self.over.clear();
        self.tally = Tally::default();
        let mut seen = vec![0.0; n * SENSES];
        for t in 0..STRETCH {
            let part = &mut self.senses[t * n * SENSES..(t + 1) * n * SENSES];
            for (seat, x) in seats.iter().zip(part.chunks_exact_mut(SENSES)) {
                seat.sense(field, x);
            }
            seen.copy_from_slice(part);
            scale.apply(&mut seen);
            self.value
                .extend_from_slice(critic.run(&seen, &mut self.critic));
            let means = actor.run(&seen, &mut self.actor);
            self.means.extend_from_slice(means);
            for (seat, mean) in seats.iter_mut().zip(means.chunks_exact(ACTIONS)) {
                let action: [f32; ACTIONS] =
                    std::array::from_fn(|k| mean[k] + spread[k].exp() * seat.random.normal());
                self.chance.push(chance(&action, mean, spread));
                self.actions.extend(action);
                let (out, done) = seat.act(model, field, &action)?;
                let mut reward = out.reward;
                self.tally.slid += seat.pupil.slid;
                self.tally.speed[0] += seat.pupil.ahead;
                self.tally.speed[1] += seat.pupil.order.speed;
                self.tally.sunk = self.tally.sunk.max(seat.pupil.sunk);
                self.tally.jump = self.tally.jump.max(seat.pupil.jump);
                for (a, b) in self.tally.terms.iter_mut().zip(out.terms) {
                    *a += if b.is_finite() { f64::from(b) } else { 0.0 };
                }
                if done && !out.fell {
                    let x = &mut seen[..SENSES];
                    seat.sense(field, x);
                    scale.apply(x);
                    reward += DISCOUNT * critic.run(x, &mut self.critic)[0];
                }
                self.reward.push(reward);
                self.over.push(done || out.fell);
                if done || out.fell {
                    self.tally.ends += 1.0;
                    self.tally.falls += f64::from(u8::from(out.fell));
                    self.tally.length += seat.pupil.time / super::task::PERIOD;
                    seat.grade();
                    seat.begin(model, field)?;
                }
            }
        }
        for (seat, x) in seats.iter().zip(seen.chunks_exact_mut(SENSES)) {
            seat.sense(field, x);
        }
        scale.apply(&mut seen);
        let last = critic.run(&seen, &mut self.critic);
        self.advantage.resize(STRETCH * n, 0.0);
        self.target.resize(STRETCH * n, 0.0);
        for w in 0..n {
            let (mut next, mut sum) = (last[w], 0.0);
            for t in (0..STRETCH).rev() {
                let i = t * n + w;
                let keep = if self.over[i] { 0.0 } else { DISCOUNT };
                let surprise = self.reward[i] + keep * next - self.value[i];
                sum = surprise + keep * TRACE * sum;
                self.advantage[i] = sum;
                self.target[i] = sum + self.value[i];
                next = self.value[i];
            }
        }
        Ok(())
    }
}

/// Settings of a training run.
pub struct Course {
    pub folder: PathBuf,
    pub robots: usize,
    pub seed: u64,
    /// Decisions of all robots together after which the run ends (millions).
    pub millions: f64,
    /// Updates between two saved states, and between two kept policies.
    pub save: u64,
    pub keep: u64,
}

/// Train until the wanted number of steps, going on from the last saved state in the folder.
pub fn run(course: &Course) -> Result<()> {
    let failed = |e: std::io::Error| Error::Build(format!("training folder: {e}"));
    std::fs::create_dir_all(&course.folder).map_err(failed)?;
    let state = course.folder.join("state.bin");
    let mut school = School::new(course.robots, course.seed)?;
    if state.exists() {
        school.load(&state)?;
    }
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(course.folder.join("log.txt"))
        .map_err(failed)?;
    let keep = |school: &School| {
        let name = format!("policy-{:05}-{}.bin", school.updates, school.steps);
        std::fs::write(course.folder.join(name), school.policy().pack()).map_err(failed)
    };
    if school.updates == 0 {
        school.warm_up()?;
        keep(&school)?;
    }
    while (school.steps as f64) < course.millions * 1.0e6 {
        let line = school.update()?;
        writeln!(log, "{line}").map_err(failed)?;
        if school.updates % course.save == 0 {
            school.save(&state)?;
        }
        if school.updates % course.keep == 0 {
            keep(&school)?;
        }
    }
    school.save(&state)
}
