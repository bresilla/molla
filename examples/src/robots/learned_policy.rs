use super::kit;
use crate::harness::look::z_up;
use crate::harness::prelude::*;
use molla_optim::{AdamConfig, AdamState};
use molla_solvers::rl_arm_env::{ArmActionMode, ArmEnvConfig, VectorizedArmEnv};

pub const SPEC: Spec = Spec {
    name: "learned_policy",
    about: "A small neural network learns to reach in 192 parallel arm worlds; the teal arm runs the trained one.",
    look_for: "three arms chase the same goals: the coral one with the untrained network, the amber \
               one part way through training, the teal one with the finished network.",
    view: View::Orbit {
        start: camera([1.0, 0.40, 0.40], 3.4, 0.80, 0.27),
        rate: 0.014,
    },
    seconds: 16.0,
    limits: Limits {
        build_budget: 130.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const DOFS: usize = 7;
const OBS: usize = 2 * DOFS + 9;
const INPUTS: usize = 2 * DOFS + 6;
const HIDDEN: usize = 32;
const PARAMS: usize = HIDDEN * (INPUTS + 1) + DOFS * (HIDDEN + 1);
const HOME: [f64; DOFS] = [0.0, -0.45, 0.0, 1.05, 0.0, 0.55, 0.0];
/// Size of the training and of the exam after it.
struct Course {
    /// Arms trained side by side, and training rounds.
    worlds: usize,
    iterations: usize,
    /// Control steps of one training episode.
    episode: usize,
    /// Goals to train on and goals held out.
    lessons: usize,
    tests: usize,
    /// Control steps given to reach a held-out goal.
    test_steps: usize,
}

const FULL: Course = Course {
    worlds: 192,
    iterations: 40,
    episode: 180,
    lessons: 1024,
    tests: 64,
    test_steps: 90,
};
/// Control steps of one goal inside a training episode.
const PER_GOAL: usize = 30;
const DISCOUNT: f64 = 0.9;
/// Exploration noise and learning rate at the start and the end of training.
const NOISE: (f64, f64) = (0.45, 0.15);
const RATE: (f64, f64) = (0.012, 0.0018);
/// Distance under which progress stops being scored by its logarithm (m), and the cost of bending
/// away from the home posture.
const NEAR: f64 = 0.03;
const BEND: f64 = 0.10;
/// Distance at which a goal counts as reached (m).
const CLOSE: f64 = 0.05;
/// Seconds between goals on show, and the lateral spacing of the arms (m).
const HOLD: f64 = 1.6;
const SPACING: f64 = 1.15;

/// Counter-based uniform and normal numbers.
struct Random(u64);

impl Random {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.unit()).cos()
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.unit() * n as f64) as usize).min(n - 1)
    }
}

/// Network inputs from one environment observation: posture, rates and the way to the goal.
fn inputs(obs: &[f32]) -> [f64; INPUTS] {
    let way: [f64; 3] = std::array::from_fn(|k| f64::from(obs[OBS - 3 + k]));
    let length = way.iter().map(|v| v * v).sum::<f64>().sqrt();
    std::array::from_fn(|i| match i {
        0..DOFS => f64::from(obs[i]) - HOME[i],
        i if i < 2 * DOFS => 0.2 * f64::from(obs[i]),
        i if i < 2 * DOFS + 3 => 2.0 * way[i - 2 * DOFS],
        i => way[i - 2 * DOFS - 3] / (length + 0.05),
    })
}

/// One hidden tanh layer and tanh outputs; weights are stored row by row, bias last.
fn forward(weights: &[f64], x: &[f64; INPUTS]) -> ([f64; HIDDEN], [f64; DOFS]) {
    let (first, second) = weights.split_at(HIDDEN * (INPUTS + 1));
    let layer = |row: &[f64], x: &[f64]| {
        let (bias, w) = row.split_last().unwrap_or((&0.0, &[]));
        (bias + w.iter().zip(x).map(|(a, b)| a * b).sum::<f64>()).tanh()
    };
    let hidden: [f64; HIDDEN] =
        std::array::from_fn(|i| layer(&first[i * (INPUTS + 1)..(i + 1) * (INPUTS + 1)], x));
    let out =
        std::array::from_fn(|i| layer(&second[i * (HIDDEN + 1)..(i + 1) * (HIDDEN + 1)], &hidden));
    (hidden, out)
}

/// Add the gradient of `seed . output` with respect to the weights into `grad`.
fn pull_back(
    weights: &[f64],
    x: &[f64; INPUTS],
    hidden: &[f64; HIDDEN],
    out: &[f64; DOFS],
    seed: &[f64; DOFS],
    grad: &mut [f64],
) {
    let split = HIDDEN * (INPUTS + 1);
    let mut inner = [0.0; HIDDEN];
    for i in 0..DOFS {
        let slope = seed[i] * (1.0 - out[i] * out[i]);
        let row = split + i * (HIDDEN + 1);
        for h in 0..HIDDEN {
            grad[row + h] += slope * hidden[h];
            inner[h] += slope * weights[row + h];
        }
        grad[row + HIDDEN] += slope;
    }
    for h in 0..HIDDEN {
        let slope = inner[h] * (1.0 - hidden[h] * hidden[h]);
        let row = h * (INPUTS + 1);
        for (g, v) in grad[row..].iter_mut().zip(x) {
            *g += slope * v;
        }
        grad[row + INPUTS] += slope;
    }
}

fn worlds(count: usize) -> Result<VectorizedArmEnv> {
    Ok(VectorizedArmEnv::new_cpu(ArmEnvConfig {
        num_envs: count,
        action_mode: ArmActionMode::JointPosition { max_delta: 0.16 },
        max_episode_steps: u32::MAX,
        success_threshold: 0.0,
        ..Default::default()
    })?)
}

/// Reachable goals drawn by the environment's own sampler, clear of the floor and the base.
fn goal_pool(env: &mut VectorizedArmEnv, count: usize) -> Result<Vec<Vec3>> {
    let mut pool = Vec::new();
    while pool.len() < count {
        env.reset_all()?;
        pool.extend(
            env.goals()
                .iter()
                .filter(|g| g.z > 0.15 && g.x > 0.25 && g.y.abs() < 0.45),
        );
    }
    pool.truncate(count);
    Ok(pool)
}

fn distances(env: &VectorizedArmEnv) -> Result<Vec<f64>> {
    let obs = env.observe()?;
    Ok(obs
        .chunks(OBS)
        .map(|o| {
            let d = &o[OBS - 3..];
            Vec3::new(d[0].into(), d[1].into(), d[2].into()).length()
        })
        .collect())
}

/// One recorded decision of the training rollout.
struct Choice {
    x: [f64; INPUTS],
    hidden: [f64; HIDDEN],
    mean: [f64; DOFS],
    noise: [f64; DOFS],
    before: f64,
    gain: f64,
}

/// Returns of each decision with a baseline linear in the distance to the goal, unit scale.
fn advantages(steps: &[Vec<Choice>]) -> Vec<Vec<f64>> {
    let count = steps[0].len();
    let mut value = vec![vec![0.0; count]; steps.len()];
    for t in (0..steps.len()).rev() {
        for w in 0..count {
            let later = if (t + 1) % PER_GOAL == 0 || t + 1 == steps.len() {
                0.0
            } else {
                value[t + 1][w]
            };
            value[t][w] = steps[t][w].gain + DISCOUNT * later;
        }
    }
    let n = count as f64;
    for (row, step) in value.iter_mut().zip(steps) {
        let mean = row.iter().sum::<f64>() / n;
        let middle = step.iter().map(|c| c.before).sum::<f64>() / n;
        let (mut top, mut low) = (0.0, 1e-9);
        for (v, c) in row.iter().zip(step) {
            top += (v - mean) * (c.before - middle);
            low += (c.before - middle).powi(2);
        }
        for (v, c) in row.iter_mut().zip(step) {
            *v -= mean + top / low * (c.before - middle);
        }
    }
    let all: f64 = value.iter().flatten().map(|v| v * v).sum();
    let scale = (all / (n * steps.len() as f64)).sqrt().max(1e-9);
    value.iter_mut().flatten().for_each(|v| *v /= scale);
    value
}

struct Lesson {
    start: Vec<f64>,
    middle: Vec<f64>,
    trained: Vec<f64>,
    curve: Vec<f64>,
}

/// Policy-gradient training with Adam over `iterations` batches of parallel episodes.
fn train(env: &mut VectorizedArmEnv, goals: &[Vec3], course: &Course) -> Result<Lesson> {
    let &Course {
        worlds,
        iterations,
        episode,
        ..
    } = course;
    let mut random = Random(11);
    let split = HIDDEN * (INPUTS + 1);
    let mut weights: Vec<f64> = (0..PARAMS)
        .map(|i| {
            let spread = if i < split { 0.35 } else { 0.18 };
            spread * random.normal()
        })
        .collect();
    let start = weights.clone();
    let mut middle = weights.clone();
    let mut adam = AdamState::new(PARAMS);
    let mut curve = Vec::new();
    for k in 0..iterations {
        let done = k as f64 / iterations as f64;
        let spread = NOISE.0 + (NOISE.1 - NOISE.0) * done;
        let config = AdamConfig {
            lr: RATE.0 + (RATE.1 - RATE.0) * done,
            ..Default::default()
        };
        env.reset_all()?;
        let mut steps = Vec::with_capacity(episode);
        let mut left = 0.0;
        for t in 0..episode {
            if t % PER_GOAL == 0 {
                let picks: Vec<Vec3> = (0..worlds)
                    .map(|_| goals[random.below(goals.len())])
                    .collect();
                env.set_goals(&picks)?;
            }
            let before = distances(env)?;
            let obs = env.observe()?;
            let mut actions = Vec::with_capacity(worlds * DOFS);
            let mut row = Vec::with_capacity(worlds);
            for (o, &before) in obs.chunks(OBS).zip(&before) {
                let x = inputs(o);
                let (hidden, mean) = forward(&weights, &x);
                let noise = std::array::from_fn(|_| random.normal());
                actions.extend((0..DOFS).map(|i| (mean[i] + spread * noise[i]) as f32));
                row.push(Choice {
                    x,
                    hidden,
                    mean,
                    noise,
                    before,
                    gain: 0.0,
                });
            }
            let after = env.step(&actions)?.ee_err;
            for (c, &d) in row.iter_mut().zip(&after) {
                let bend: f64 = c.x[..DOFS].iter().map(|v| v * v).sum();
                c.gain = ((c.before + NEAR) / (f64::from(d) + NEAR)).ln() - BEND * bend;
            }
            if (t + 1) % PER_GOAL == 0 {
                left += after.iter().map(|&d| f64::from(d)).sum::<f64>();
            }
            steps.push(row);
        }
        curve.push(left / (worlds * episode / PER_GOAL) as f64);
        let value = advantages(&steps);
        let mut grad = vec![0.0; PARAMS];
        let scale = -1.0 / (spread * (worlds * episode) as f64);
        for (row, value) in steps.iter().zip(&value) {
            for (c, v) in row.iter().zip(value) {
                let seed = c.noise.map(|n| scale * v * n);
                pull_back(&weights, &c.x, &c.hidden, &c.mean, &seed, &mut grad);
            }
        }
        adam.step(&mut weights, &grad, &config);
        if k + 1 == iterations.div_ceil(7) {
            middle.copy_from_slice(&weights);
        }
    }
    Ok(Lesson {
        start,
        middle,
        trained: weights,
        curve,
    })
}

/// Mean final distance and share of held-out goals reached from the home posture.
fn examine(weights: &[f64], goals: &[Vec3], steps: usize) -> Result<(f64, f64)> {
    let mut env = worlds(goals.len())?;
    env.reset_all()?;
    env.set_goals(goals)?;
    for _ in 0..steps {
        let actions: Vec<f32> = env
            .observe()?
            .chunks(OBS)
            .flat_map(|o| forward(weights, &inputs(o)).1.map(|a| a as f32))
            .collect();
        env.step(&actions)?;
    }
    let last = distances(&env)?;
    let n = last.len() as f64;
    let reached = last.iter().filter(|&&d| d < CLOSE).count() as f64;
    Ok((last.iter().sum::<f64>() / n, reached / n))
}

struct Reach {
    env: VectorizedArmEnv,
    policies: [Vec<f64>; 3],
    goals: Vec<Vec3>,
    curve: Vec<f64>,
    exam: [(f64, f64); 3],
    time: f64,
    goal: usize,
    now: Vec<f64>,
    ends: Vec<f64>,
    trail: Vec<Vec3>,
}

fn build() -> Result<Box<dyn Scene>> {
    school(&FULL)
}

/// The scene after a token course, for the gallery smoke test.
#[cfg(test)]
pub fn smoke() -> Result<Box<dyn Scene>> {
    school(&Course {
        worlds: 8,
        iterations: 2,
        episode: PER_GOAL,
        lessons: 16,
        tests: 16,
        test_steps: 5,
    })
}

fn school(course: &Course) -> Result<Box<dyn Scene>> {
    let mut env = worlds(course.worlds)?;
    let pool = goal_pool(&mut env, course.lessons + course.tests)?;
    let (lessons, tests) = pool.split_at(course.lessons);
    let lesson = train(&mut env, lessons, course)?;
    let policies = [lesson.start, lesson.middle, lesson.trained];
    let mut exam = [(0.0, 0.0); 3];
    for (result, weights) in exam.iter_mut().zip(&policies) {
        *result = examine(weights, tests, course.test_steps)?;
    }
    let mut goals = vec![tests[0]];
    for &g in tests {
        if g.distance(goals[goals.len() - 1]) > 0.55 && goals.len() < 12 {
            goals.push(g);
        }
    }
    let mut show = worlds(3)?;
    show.reset_all()?;
    show.set_goals(&[goals[0]; 3])?;
    let now = distances(&show)?;
    Ok(Box::new(Reach {
        env: show,
        policies,
        goals,
        curve: lesson.curve,
        exam,
        time: 0.0,
        goal: 0,
        now,
        ends: Vec::new(),
        trail: Vec::new(),
    }))
}

impl Scene for Reach {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt * 60.0).round() as usize {
            let goal = ((self.time + 1e-9) / HOLD) as usize;
            if goal != self.goal {
                self.goal = goal;
                self.ends.push(self.now[2]);
                self.env
                    .set_goals(&[self.goals[goal % self.goals.len()]; 3])?;
            }
            let obs = self.env.observe()?;
            let actions: Vec<f32> = obs
                .chunks(OBS)
                .zip(&self.policies)
                .flat_map(|(o, w)| forward(w, &inputs(o)).1.map(|a| a as f32))
                .collect();
            self.env.step(&actions)?;
            self.time += 1.0 / 60.0;
            self.now = distances(&self.env)?;
        }
        let tool = self.env.state().body_q.host()?[3 * DOFS - 1].position;
        self.trail.push(tool);
        if self.trail.len() > 26 {
            self.trail.remove(0);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let tints = [palette::CORAL, palette::AMBER, palette::TEAL];
        let goal = self.env.goals()[0];
        for (k, tint) in tints.into_iter().enumerate() {
            let shift = Vec3::Y * SPACING * (1.0 - k as f64);
            self.draw_arm(canvas, k, shift, tint);
            let near = self.now[k] < CLOSE;
            let color = if near { palette::LIME } else { palette::IVORY };
            kit::lamp(canvas, z_up(goal + shift), 0.032, color);
            canvas.cylinder(
                z_up((goal + shift).with_z(0.0)),
                z_up(goal + shift),
                0.0025,
                palette::STEEL,
            );
        }
        let last = self.trail.len();
        for (i, &p) in self.trail.iter().enumerate() {
            let size = 0.010 * (i + 1) as f64 / last as f64;
            kit::lamp(canvas, z_up(p - Vec3::Y * SPACING), size, palette::TEAL);
        }
        let names = ["coral  untrained", "amber  part way ", "teal   trained  "];
        for (name, (now, exam)) in names.iter().zip(self.now.iter().zip(&self.exam)) {
            canvas.text(format!(
                "{name} {:6.1} cm to goal   reaches {:3.0} % of single goals",
                100.0 * now,
                100.0 * exam.1
            ));
        }
        canvas.text(format!(
            "training  {} rounds, {:.1} million arm moves",
            self.curve.len(),
            1e-6 * (self.curve.len() * FULL.worlds * FULL.episode) as f64
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.now.iter().all(|d| d.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let shown = self.ends.iter().sum::<f64>() / self.ends.len() as f64;
        vec![
            Check::at_least(
                "untrained network: mean miss on held-out goals",
                100.0 * self.exam[0].0,
                25.0,
                "cm",
            ),
            Check::at_most(
                "trained network: mean miss on held-out goals",
                100.0 * self.exam[2].0,
                4.0,
                "cm",
            ),
            Check::at_least(
                "trained network: held-out goals reached",
                100.0 * self.exam[2].1,
                90.0,
                "%",
            ),
            Check::at_most(
                "trained arm: mean miss at the end of each goal",
                100.0 * shown,
                4.0,
                "cm",
            ),
        ]
    }
}

impl Reach {
    fn draw_arm(&self, canvas: &mut Canvas, k: usize, shift: Vec3, tint: Color32) {
        let Ok(poses) = self.env.state().body_q.host() else {
            return;
        };
        let poses = &poses[k * DOFS..(k + 1) * DOFS];
        let at = |i: usize| z_up(poses[i].position + shift);
        let axis = |i: usize, v: Vec3| z_up(poses[i].rotation * v);
        let up = Vec3::Y;
        let foot = z_up(shift);
        kit::hub(
            canvas,
            foot + up * 0.012,
            up,
            0.012,
            0.15,
            kit::METAL,
            kit::ALLOY,
        );
        kit::hub(canvas, foot + up * 0.22, up, 0.21, 0.075, kit::PAINT, tint);
        kit::hub(
            canvas,
            foot + up * 0.455,
            up,
            0.030,
            0.085,
            kit::PAINT,
            kit::CARBON,
        );
        for i in 0..DOFS - 1 {
            let (a, b) = (at(i), at(i + 1));
            let size = 0.062 - 0.0055 * i as f64;
            kit::link(
                canvas,
                a,
                b,
                axis(i, Vec3::Y),
                (size, size * 0.92),
                (size * 0.80, size * 0.76),
                kit::PAINT,
                kit::SHELL,
            );
            if i % 2 == 0 {
                let side = axis(i + 1, Vec3::Y);
                kit::hub(
                    canvas,
                    b,
                    side,
                    size * 1.12,
                    size * 0.98,
                    kit::PAINT,
                    kit::CARBON,
                );
                for s in [-1.0, 1.0] {
                    kit::hub(
                        canvas,
                        b + side * size * 1.16 * s,
                        side,
                        0.004,
                        size * 0.66,
                        kit::PAINT,
                        tint,
                    );
                }
            }
        }
        let tool = at(DOFS - 1);
        let ahead = axis(DOFS - 1, Vec3::X);
        kit::hub(
            canvas,
            tool - ahead * 0.012,
            ahead,
            0.012,
            0.030,
            kit::METAL,
            kit::ALLOY,
        );
        kit::lamp(canvas, tool, 0.017, tint);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn network_gradient_matches_central_differences() {
        let mut random = Random(5);
        let weights: Vec<f64> = (0..PARAMS).map(|_| 0.4 * random.normal()).collect();
        let x: [f64; INPUTS] = std::array::from_fn(|_| random.normal());
        let seed: [f64; DOFS] = std::array::from_fn(|_| random.normal());
        let value = |w: &[f64]| {
            let out = forward(w, &x).1;
            out.iter().zip(&seed).map(|(a, b)| a * b).sum::<f64>()
        };
        let (hidden, out) = forward(&weights, &x);
        let mut grad = vec![0.0; PARAMS];
        pull_back(&weights, &x, &hidden, &out, &seed, &mut grad);
        for i in (0..PARAMS).step_by(13) {
            let mut w = weights.clone();
            w[i] += 1e-5;
            let high = value(&w);
            w[i] -= 2e-5;
            let numeric = (high - value(&w)) / 2e-5;
            assert!(
                (numeric - grad[i]).abs() < 1e-8,
                "{i}: {numeric} {}",
                grad[i]
            );
        }
    }
}
