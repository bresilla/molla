use super::kit;
use crate::harness::follow::Film;
use crate::harness::prelude::*;
use crate::render::draw::Camera;
use molla_autograd::{FeatherstoneRecord, StateGrad, backward, final_seeds, gradcheck, rollout};
use molla_core::{BodyId, WorldId};
use molla_optim::{LbfgsConfig, LbfgsSolver};
use molla_sim::runtime::ColliderDesc;
use molla_sim::{BodyParams, Contacts, Control, Model, ModelBuilder, State, eval_fk};
use molla_solvers::{FeatherstoneSolver, Solver, gravity_torques};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "throw_to_target",
    about: "Each simulated miss tells the arm how to change its motion. The grip is a simple hold.",
    look_for: "the first throw drops at the robot's feet; each later one is a better set of motor \
               torques, until the ball falls through the ring into the basket.",
    view: View::Fixed(SHOTS[1].1),
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Views and the times the camera leaves for them (s): the arm, the whole flight, the basket.
const SHOTS: [(f64, Camera); 3] = [
    (0.0, camera([-1.27, 0.53, 0.12], 1.75, 0.42, 0.17)),
    (0.15, camera([-0.11, 0.66, -0.07], 2.50, 0.40, 0.17)),
    (11.9, camera([0.95, 0.60, -0.45], 1.75, 0.32, 0.17)),
];
const DT: f64 = 1.0 / 240.0;
const ROOT: Vec3 = Vec3::new(-1.35, 0.0, 0.15);
const SHOULDER: f64 = 0.46;
const LINKS: [f64; 2] = [0.38, 0.36];
const LIMIT: [f64; 3] = [12.0, 32.0, 16.0];
const WINDUP: [f64; 3] = [0.0, 0.75, 1.35];
const RANGE: [(f64, f64); 3] = [(-1.5, 1.5), (-1.3, 1.2), (0.05, 2.3)];
const BALL_R: f64 = 0.045;
const BALL_MASS: f64 = 0.15;
const RING: Vec3 = Vec3::new(1.25, 0.72, -0.55);
const RING_R: f64 = 0.125;
const BASKET: f64 = 0.34;
/// Steps from the start to release, and of the free flight to the ring.
const THROW: usize = 120;
const FLIGHT: usize = 144;
const KNOTS: usize = 8;
const PARAMS: usize = 3 * KNOTS;
const CYCLE: f64 = 1.65;
/// The first iterate under each of these misses is thrown on show (m).
const SHOWN: [f64; 7] = [f64::INFINITY, 3.0, 2.0, 1.2, 0.6, 0.25, 0.06];
const MISS_WEIGHT: f64 = 20.0;
const EFFORT_WEIGHT: f64 = 2e-3;
const RANGE_WEIGHT: f64 = 200.0;

/// Arm with the ball held at its tip.
fn arm_model() -> Result<Model> {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::Y * -9.81);
    let mut parent = BodyId::NONE;
    let spans = [0.10, LINKS[0], LINKS[1]];
    let mut offset = ROOT + Vec3::Y * (SHOULDER - 0.10);
    for (k, span) in spans.into_iter().enumerate() {
        let mass = [1.2, 1.1, 0.7][k];
        let body = b.add_body(rod(mass, span));
        let axis = if k == 0 { Vec3::Y } else { Vec3::Z };
        let joint = b.add_joint_revolute(
            parent,
            body,
            Transform::from_translation(offset),
            Transform::IDENTITY,
            axis,
        )?;
        b.set_joint_armature(joint, &[0.02])?;
        offset = Vec3::Y * span;
        parent = body;
    }
    let ball = b.add_body(sphere());
    b.add_joint_fixed(
        parent,
        ball,
        Transform::from_translation(offset),
        Transform::IDENTITY,
    )?;
    Ok(b.build()?)
}

fn rod(mass: f64, span: f64) -> BodyParams {
    let side = mass * (span * span + 0.07 * 0.07) / 12.0;
    BodyParams::new().with_spatial_inertia(molla_math::SpatialInertia {
        mass,
        com: Vec3::Y * (0.5 * span),
        inertia: Mat3::from_diagonal(Vec3::new(side, mass * 0.07 * 0.07 / 6.0, side)),
    })
}

fn sphere() -> BodyParams {
    BodyParams::new()
        .with_mass(BALL_MASS)
        .with_inertia(Mat3::from_diagonal(rigid::ball_inertia(BALL_MASS, BALL_R)))
}

/// Free ball: three sliding joints along the world axes.
fn flight_model() -> Result<Model> {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::Y * -9.81);
    let mut parent = BodyId::NONE;
    for (k, axis) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
        let body = b.add_body(if k == 2 {
            sphere()
        } else {
            BodyParams::new()
                .with_mass(1e-6)
                .with_inertia(Mat3::from_diagonal(Vec3::splat(1e-9)))
        });
        b.add_joint_prismatic(parent, body, Transform::IDENTITY, Transform::IDENTITY, axis)?;
        parent = body;
    }
    Ok(b.build()?)
}

/// The throw as a function of its torque knots.
struct Throw {
    arm: Model,
    flight: Model,
    start: State,
    contacts: Contacts,
    solver: FeatherstoneSolver,
}

struct Run {
    loss: f64,
    miss: Vec3,
    arm: molla_autograd::differentiable::Rollout<FeatherstoneRecord>,
    flight: molla_autograd::differentiable::Rollout<FeatherstoneRecord>,
}

/// Knot weights at step `t` of the throw.
fn weights(t: usize) -> [(usize, f64); 2] {
    let at = t as f64 / THROW as f64 * (KNOTS - 1) as f64;
    let k = (at as usize).min(KNOTS - 2);
    let s = at - k as f64;
    [(k, 1.0 - s), (k + 1, s)]
}

/// Smooth command of joint `j` at step `t` before the torque limit is applied.
fn command(u: &[f64], j: usize, t: usize) -> f64 {
    weights(t).iter().map(|&(k, w)| w * u[KNOTS * j + k]).sum()
}

impl Throw {
    fn new() -> Result<Self> {
        let arm = arm_model()?;
        let mut start = arm.state()?;
        start.joint_q.host_mut()?.copy_from_slice(&WINDUP);
        eval_fk(&arm, &mut start)?;
        Ok(Self {
            flight: flight_model()?,
            start,
            contacts: Contacts::with_capacity(0),
            solver: FeatherstoneSolver::new_cpu(),
            arm,
        })
    }

    /// Knots that only hold the arm against gravity in the wind-up pose.
    fn hold(&self) -> Result<Vec<f64>> {
        let weight = gravity_torques(&self.arm, &self.start, 0)?;
        Ok((0..PARAMS)
            .map(|i| (weight[i / KNOTS] / LIMIT[i / KNOTS]).atanh())
            .collect())
    }

    fn control(&self, u: &[f64], t: usize) -> Result<Control> {
        let mut control = self.arm.control();
        for (j, f) in control.joint_force.host_mut()?.iter_mut().enumerate() {
            *f = LIMIT[j] * command(u, j, t).tanh();
        }
        Ok(control)
    }

    fn run(&mut self, u: &[f64]) -> Result<Run> {
        let controls = (0..THROW)
            .map(|t| self.control(u, t))
            .collect::<Result<Vec<_>>>()?;
        let arm = rollout(
            &mut self.solver,
            &self.arm,
            &self.start,
            &controls,
            &self.contacts,
            DT,
        )?;
        let (at, velocity) = ball(&arm.states[THROW])?;
        let mut free = self.flight.state()?;
        free.joint_q.host_mut()?.copy_from_slice(&at.to_array());
        free.joint_qd
            .host_mut()?
            .copy_from_slice(&velocity.to_array());
        eval_fk(&self.flight, &mut free)?;
        let idle: Vec<Control> = (0..FLIGHT).map(|_| self.flight.control()).collect();
        let flight = rollout(
            &mut self.solver,
            &self.flight,
            &free,
            &idle,
            &self.contacts,
            DT,
        )?;
        let miss = Vec3::from_slice(flight.states[FLIGHT].joint_q.host()?) - RING;
        let mut loss = 0.5 * MISS_WEIGHT * miss.length_squared()
            + 0.5 * EFFORT_WEIGHT * u.iter().map(|v| v * v).sum::<f64>();
        for state in &arm.states {
            for v in excess(state)? {
                loss += 0.5 * RANGE_WEIGHT * DT * v * v;
            }
        }
        Ok(Run {
            loss,
            miss,
            arm,
            flight,
        })
    }

    /// Loss gradient: back through the flight, across the release, back through the arm.
    fn gradient(&mut self, u: &[f64], run: &Run) -> Result<Vec<f64>> {
        let landing = StateGrad {
            joint_q: (run.miss * MISS_WEIGHT).to_array().to_vec(),
            ..Default::default()
        };
        let free = backward(
            &mut self.solver,
            &self.flight,
            &run.flight,
            &final_seeds(FLIGHT, landing),
        )?;
        let bodies = self.arm.body_count;
        let mut release = StateGrad {
            body_q: vec![0.0; 7 * bodies],
            body_qd: vec![0.0; 6 * bodies],
            ..Default::default()
        };
        release.body_q[7 * (bodies - 1)..][..3].copy_from_slice(&free.initial.joint_q);
        release.body_qd[6 * (bodies - 1)..][..3].copy_from_slice(&free.initial.joint_qd);
        let mut seeds = final_seeds(THROW, release);
        for (seed, state) in seeds.iter_mut().zip(&run.arm.states) {
            seed.joint_q = excess(state)?
                .iter()
                .map(|v| RANGE_WEIGHT * DT * v)
                .collect();
        }
        let back = backward(&mut self.solver, &self.arm, &run.arm, &seeds)?;
        let mut grad: Vec<f64> = u.iter().map(|v| EFFORT_WEIGHT * v).collect();
        for (t, control) in back.controls.iter().enumerate() {
            for j in 0..3 {
                let slope = 1.0 - command(u, j, t).tanh().powi(2);
                for (k, w) in weights(t) {
                    grad[KNOTS * j + k] += control.joint_force[j] * LIMIT[j] * slope * w;
                }
            }
        }
        Ok(grad)
    }
}

/// Position and velocity of the ball held by the arm.
fn ball(state: &State) -> Result<(Vec3, Vec3)> {
    let pose = state.body_q.host()?.last().ok_or("no ball")?;
    let twist = state.body_qd.host()?.last().ok_or("no ball")?;
    Ok((pose.position, twist.linear))
}

/// Signed distance of each joint angle outside its range.
fn excess(state: &State) -> Result<[f64; 3]> {
    let q = state.joint_q.host()?;
    Ok(std::array::from_fn(|j| {
        let (low, high) = RANGE[j];
        (q[j] - high).max(0.0) + (q[j] - low).min(0.0)
    }))
}

struct Attempt {
    iteration: usize,
    knots: Vec<f64>,
    miss: f64,
}

struct Shot {
    body: BodyHandle,
    trail: Vec<Vec3>,
    nearest: f64,
}

struct Scenario {
    plan: Throw,
    attempts: Vec<Attempt>,
    gradient_error: f64,
    film: Film,
    camera: Camera,
    evaluations: usize,
    world: RigidWorld,
    shots: Vec<Shot>,
    arm: State,
    next: State,
    steps: usize,
}

/// Iterates of one L-BFGS run from the holding torques, best loss so far.
fn learn(plan: &mut Throw) -> Result<(Vec<Attempt>, usize)> {
    let mut knots = plan.hold()?;
    let mut found: Vec<Attempt> = Vec::new();
    let mut best = f64::INFINITY;
    let mut failure = None;
    let config = LbfgsConfig {
        max_iters: 40,
        max_step_norm: Some(0.6),
        ..Default::default()
    };
    let result = LbfgsSolver::minimize(&mut knots, &config, |u, grad| {
        let outcome = plan.run(u).and_then(|run| {
            let g = plan.gradient(u, &run)?;
            Ok((run, g))
        });
        match outcome {
            Ok((run, g)) => {
                grad.copy_from_slice(&g);
                if run.loss < best {
                    best = run.loss;
                    found.push(Attempt {
                        iteration: found.len(),
                        knots: u.to_vec(),
                        miss: run.miss.length(),
                    });
                }
                run.loss
            }
            Err(error) => {
                failure = Some(error);
                grad.fill(0.0);
                f64::INFINITY
            }
        }
    });
    match failure {
        Some(error) => Err(error),
        None => Ok((found, result.evals)),
    }
}

/// Largest gap between the adjoint gradient and central differences, over its largest entry.
fn compare(plan: &mut Throw, u: &[f64]) -> Result<f64> {
    let run = plan.run(u)?;
    let exact = plan.gradient(u, &run)?;
    let scale = exact.iter().fold(0.0_f64, |a, g| a.max(g.abs()));
    let mut worst = 0.0_f64;
    for i in 0..PARAMS {
        let mut at = u.to_vec();
        let numeric = gradcheck::derivative(
            |x| {
                at[i] = x;
                plan.run(&at)
                    .map(|r| r.loss)
                    .map_err(|e| molla_core::Error::Solver(e.to_string()))
            },
            u[i],
            1e-4,
        )?;
        worst = worst.max((numeric - exact[i]).abs() / scale);
    }
    Ok(worst)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut plan = Throw::new()?;
    let (found, evaluations) = learn(&mut plan)?;
    let mut picks: Vec<usize> = SHOWN
        .iter()
        .filter_map(|&miss| found.iter().position(|a| a.miss <= miss))
        .collect();
    picks.push(found.len() - 1);
    picks.dedup();
    let attempts: Vec<Attempt> = found
        .into_iter()
        .enumerate()
        .filter(|(k, _)| picks.contains(k))
        .map(|(_, a)| a)
        .collect();
    let middle = attempts[attempts.len() / 3].knots.clone();
    let gradient_error = compare(&mut plan, &middle)?;
    let (arm, next) = (plan.start.clone_host()?, plan.start.clone_host()?);
    Ok(Box::new(Scenario {
        world: yard()?,
        plan,
        attempts,
        gradient_error,
        evaluations,
        shots: Vec::new(),
        arm,
        next,
        steps: 0,
        film: Film::default(),
        camera: SHOTS[0].1,
    }))
}

/// Floor and basket of the contact world.
fn yard() -> Result<RigidWorld> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    rigid::ground(&mut world, 0.6)?;
    let basket = rigid::fixed(&mut world, Transform::from_translation(RING))?;
    for (pose, half) in staves() {
        world.scene.insert_collider(ColliderDesc {
            parent: Some(basket),
            pose,
            friction: 0.6,
            restitution: 0.2,
            ..ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half })
        })?;
    }
    Ok(world)
}

/// Wall staves and floor of the basket relative to the ring centre.
fn staves() -> Vec<(Transform, Vec3)> {
    let count = 16;
    let width = (RING_R + 0.008) * (std::f64::consts::PI / f64::from(count)).tan();
    let mut parts: Vec<_> = (0..count)
        .map(|k| {
            let turn = Quat::from_rotation_y(TAU * f64::from(k) / f64::from(count));
            let at = turn * Vec3::X * (RING_R + 0.004) - Vec3::Y * (0.5 * BASKET);
            (
                Transform::new(at, turn),
                Vec3::new(0.004, 0.5 * BASKET, width),
            )
        })
        .collect();
    parts.push((
        Transform::from_translation(Vec3::Y * -BASKET),
        Vec3::new(RING_R, 0.006, RING_R),
    ));
    parts
}

impl Scenario {
    /// Attempt on show and the step inside its cycle.
    fn moment(&self) -> (usize, usize) {
        let cycle = (CYCLE / DT).round() as usize;
        let k = (self.steps / cycle).min(self.attempts.len() - 1);
        (k, self.steps - k * cycle)
    }

    /// Torques that brake after release and bring the arm back to the wind-up pose.
    fn recover(&self) -> Result<Control> {
        let mut control = self.plan.arm.control();
        let weight = gravity_torques(&self.plan.arm, &self.arm, 0)?;
        let (q, v) = (self.arm.joint_q.host()?, self.arm.joint_qd.host()?);
        for (j, f) in control.joint_force.host_mut()?.iter_mut().enumerate() {
            let (kp, kd) = [(16.0, 2.6), (60.0, 11.0), (18.0, 2.6)][j];
            let servo = weight[j] + kp * (WINDUP[j] - q[j]) - kd * v[j];
            *f = servo.clamp(-LIMIT[j], LIMIT[j]);
        }
        Ok(control)
    }

    fn in_basket(&self, shot: &Shot) -> bool {
        self.world.scene.body_pose(shot.body).is_ok_and(|p| {
            let d = p.position - RING;
            d.x.hypot(d.z) < RING_R && (-BASKET..0.0).contains(&d.y)
        })
    }
}

impl Scene for Scenario {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let (k, t) = self.moment();
            if t == 0 {
                self.arm = self.plan.start.clone_host()?;
            }
            if t == THROW && self.shots.len() == k {
                let (at, velocity) = ball(&self.arm)?;
                let body = self.world.scene.insert_body(molla_sim::runtime::BodyDesc {
                    params: BodyParams::new().with_pose(Transform::from_translation(at)),
                    velocity: SpatialVector::new(velocity, Vec3::ZERO),
                    ..Default::default()
                })?;
                let geometry = ColliderGeometry::Ball { radius: BALL_R };
                self.world.scene.insert_collider(ColliderDesc {
                    parent: Some(body),
                    friction: 0.6,
                    restitution: 0.35,
                    mass: molla_sim::ColliderMass::Mass(BALL_MASS),
                    ..ColliderDesc::new(geometry)
                })?;
                self.world.recompute_body_mass(body)?;
                self.shots.push(Shot {
                    body,
                    trail: vec![at],
                    nearest: f64::INFINITY,
                });
            }
            let control = if t < THROW {
                self.plan.control(&self.attempts[k].knots, t)?
            } else {
                self.recover()?
            };
            self.plan.solver.step(
                &self.plan.arm,
                &self.arm,
                &control,
                &self.plan.contacts,
                DT,
                &mut self.next,
            )?;
            std::mem::swap(&mut self.arm, &mut self.next);
            self.world.step(DT)?;
            self.steps += 1;
            if self.shots.len() == k + 1 && t < THROW + FLIGHT + 8 {
                let at = self.world.scene.body_pose(self.shots[k].body)?.position;
                let shot = &mut self.shots[k];
                shot.nearest = shot.nearest.min(at.distance(RING));
                if shot.trail.last().is_some_and(|p| p.distance(at) > 0.045) && at.y > BALL_R * 1.3
                {
                    shot.trail.push(at);
                }
            }
        }
        let time = self.steps as f64 * DT;
        let number = SHOTS
            .iter()
            .rposition(|(from, _)| time >= *from)
            .unwrap_or(0);
        self.camera = self.film.step(number as u32, SHOTS[number].1, dt);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.camera = Some(self.camera);
        let (k, t) = self.moment();
        draw_basket(canvas);
        self.draw_arm(canvas, t < THROW);
        let far = self.attempts[0].miss;
        let tint = |miss: f64| {
            let s = (1.0 - (miss / far).sqrt()).clamp(0.0, 1.0);
            if s < 0.5 {
                palette::mix(palette::CORAL, palette::AMBER, 2.0 * s)
            } else {
                palette::mix(palette::AMBER, palette::TEAL, 2.0 * s - 1.0)
            }
        };
        for (i, shot) in self.shots.iter().enumerate() {
            let color = tint(self.attempts[i].miss);
            let age = (k - i) as f64;
            let size = if i + 1 == self.attempts.len() {
                0.010
            } else {
                0.0065 / (1.0 + 0.15 * age)
            };
            for &p in &shot.trail {
                kit::lamp(canvas, p, size, color);
            }
            if let Ok(pose) = self.world.scene.body_pose(shot.body) {
                canvas.ball(pose.position, BALL_R, color);
            }
        }
        let attempt = &self.attempts[k];
        canvas.text(format!(
            "throw            {:3} of {}   corrections so far {}",
            k + 1,
            self.attempts.len(),
            attempt.iteration
        ));
        canvas.text(format!("planned miss     {:7.1} mm", 1e3 * attempt.miss));
        canvas.text(format!(
            "practice throws  {:3} in the simulator, in all",
            self.evaluations
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world)
                && self.arm.joint_q.host()?.iter().all(|q| q.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let last = &self.attempts[self.attempts.len() - 1];
        let shot = self.shots.get(self.attempts.len() - 1);
        let scored = shot.is_some_and(|s| self.in_basket(s));
        vec![
            Check::at_most(
                "adjoint gradient against central differences",
                self.gradient_error,
                1e-5,
                "",
            ),
            Check::at_least("miss of the first throw", self.attempts[0].miss, 0.5, "m"),
            Check::at_most(
                "planned miss of the last throw",
                1e3 * last.miss,
                10.0,
                "mm",
            ),
            Check::at_most(
                "miss of the last ball in the contact world",
                1e3 * shot.map_or(f64::NAN, |s| s.nearest),
                25.0,
                "mm",
            ),
            Check::at_least("last ball rests in the basket", f64::from(scored), 1.0, ""),
        ]
    }
}

impl Scenario {
    fn draw_arm(&self, canvas: &mut Canvas, holding: bool) {
        let Ok(poses) = self.arm.body_q.host() else {
            return;
        };
        let up = Vec3::Y;
        kit::hub(
            canvas,
            ROOT + up * 0.012,
            up,
            0.012,
            0.15,
            kit::METAL,
            kit::ALLOY,
        );
        kit::hub(
            canvas,
            ROOT + up * 0.16,
            up,
            0.15,
            0.085,
            kit::PAINT,
            palette::VIOLET,
        );
        kit::hub(
            canvas,
            ROOT + up * 0.33,
            up,
            0.030,
            0.095,
            kit::PAINT,
            kit::SHELL,
        );
        let side = poses[1].rotation * Vec3::Z;
        let (shoulder, elbow) = (poses[1].position, poses[2].position);
        kit::link(
            canvas,
            ROOT + up * 0.34,
            shoulder,
            side,
            (0.075, 0.075),
            (0.050, 0.060),
            kit::PAINT,
            kit::SHELL,
        );
        kit::hub(
            canvas,
            shoulder,
            side,
            0.080,
            0.062,
            kit::PAINT,
            kit::CARBON,
        );
        kit::hub(canvas, elbow, side, 0.058, 0.046, kit::PAINT, kit::CARBON);
        for s in [-1.0, 1.0] {
            kit::hub(
                canvas,
                shoulder + side * 0.083 * s,
                side,
                0.005,
                0.044,
                kit::PAINT,
                palette::VIOLET,
            );
            kit::hub(
                canvas,
                elbow + side * 0.061 * s,
                side,
                0.005,
                0.032,
                kit::PAINT,
                palette::VIOLET,
            );
        }
        kit::link(
            canvas,
            shoulder,
            elbow,
            side,
            (0.054, 0.048),
            (0.040, 0.038),
            kit::PAINT,
            kit::SHELL,
        );
        let hand = poses[3];
        let ahead = hand.rotation * Vec3::Y;
        let wrist = hand.position - ahead * 0.085;
        kit::link(
            canvas,
            elbow,
            wrist,
            side,
            (0.038, 0.036),
            (0.026, 0.026),
            kit::PAINT,
            kit::SHELL,
        );
        kit::hub(canvas, wrist, ahead, 0.012, 0.036, kit::PAINT, kit::CARBON);
        let spread = if holding { 0.0 } else { 0.022 };
        for s in [-1.0, 1.0] {
            let root = wrist + side * 0.026 * s;
            let knuckle = root + ahead * 0.045 + side * (0.026 + spread) * s;
            let tip = knuckle + ahead * 0.055 - side * (0.006 - 0.3 * spread) * s;
            canvas.cylinder(root, knuckle, 0.0085, kit::ALLOY);
            canvas.ball(knuckle, 0.0095, kit::ALLOY);
            canvas.cylinder(knuckle, tip, 0.0085, kit::RUBBER);
            canvas.ball(tip, 0.0085, kit::RUBBER);
        }
        if holding {
            canvas.ball(hand.position, BALL_R, palette::IVORY);
        }
    }
}

/// Ring, open basket ribs, floor plate and stand.
fn draw_basket(canvas: &mut Canvas) {
    let up = Vec3::Y;
    let count = 48;
    let rim = |k: usize, r: f64| {
        let (s, c) = (TAU * k as f64 / count as f64).sin_cos();
        RING + Vec3::new(r * c, 0.0, r * s)
    };
    for k in 0..count {
        canvas.cylinder(
            rim(k, RING_R + 0.006),
            rim(k + 1, RING_R + 0.006),
            0.008,
            palette::AMBER,
        );
    }
    for k in (0..count).step_by(3) {
        let top = rim(k, RING_R + 0.004);
        canvas.cylinder(top, top - up * BASKET, 0.0028, kit::ALLOY);
    }
    for level in [0.33, 0.66] {
        for k in 0..count {
            let drop = up * (BASKET * level);
            canvas.cylinder(
                rim(k, RING_R + 0.004) - drop,
                rim(k + 1, RING_R + 0.004) - drop,
                0.0028,
                kit::ALLOY,
            );
        }
    }
    let floor = RING - up * BASKET;
    kit::hub(
        canvas,
        floor,
        up,
        0.007,
        RING_R + 0.010,
        kit::PAINT,
        kit::CARBON,
    );
    canvas.cylinder(floor.with_y(0.0), floor, 0.022, kit::ALLOY);
    kit::hub(
        canvas,
        floor.with_y(0.012),
        up,
        0.012,
        0.13,
        kit::PAINT,
        kit::CARBON,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flight_follows_the_discrete_ballistic_sum() {
        let mut plan = Throw::new().expect("plan");
        let knots = plan.hold().expect("hold");
        let run = plan.run(&knots).expect("run");
        let (at, velocity) = ball(&run.arm.states[THROW]).expect("ball");
        let n = FLIGHT as f64;
        let fall = 9.81 * DT * DT * 0.5 * n * (n + 1.0);
        let expected = at + velocity * (n * DT) - Vec3::Y * fall;
        assert!((run.miss + RING - expected).length() < 1e-9);
    }
}
