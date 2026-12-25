use crate::harness::look::z_up;
use crate::harness::prelude::*;
use molla_core::{BodyId, SiteId, WorldId};
use molla_sim::{
    BodyParams, Contacts, Control, Model, ModelBuilder, State, eval_body_velocities, eval_fk,
};
use molla_solvers::analysis::{bias_forces, full_mass_matrix, site_jacobian, site_jacobian_dot};
use molla_solvers::{FeatherstoneSolver, Solver};

pub const SPEC: Spec = Spec {
    name: "osc_arm",
    about: "7-DOF arm on Featherstone tracking a moving target by operational-space control: a \
            task-space PD through the site Jacobian and M(q), with the Jacobian-rate term and \
            gravity from the analysis queries.",
    look_for: "the tool tip rides the glowing target around a tilted figure eight while the \
               spare joints hold their posture; a sideways push on the forearm at 8 s knocks it \
               off by a few millimetres and it recovers; the plot shows the tracking error.",
    view: View::Orbit {
        start: camera([0.85, 0.4, 0.0], 2.0, 0.95, 0.3),
        rate: 0.02,
    },
    seconds: 14.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 960.0;
const DOFS: usize = 7;
const LENGTHS: [f64; DOFS] = [0.28, 0.30, 0.25, 0.25, 0.20, 0.16, 0.12];
const AXES: [Vec3; DOFS] = [
    Vec3::Z,
    Vec3::Y,
    Vec3::Z,
    Vec3::Y,
    Vec3::Z,
    Vec3::Y,
    Vec3::Z,
];
const HOME: [f64; DOFS] = [0.0, -0.45, 0.0, 1.05, 0.0, 0.55, 0.0];
const KP: f64 = 400.0;
const KD: f64 = 40.0;
const POSTURE_KP: f64 = 30.0;
const POSTURE_KD: f64 = 8.0;
const AMPLITUDE: Vec3 = Vec3::new(0.06, 0.22, 0.12);
const PERIOD: f64 = 5.0;
const RAMP: f64 = 1.5;
const PUSH_AT: f64 = 8.0;
const PUSH_FOR: f64 = 0.15;
const RECOVER: f64 = 1.0;
const PUSH: Vec3 = Vec3::new(0.0, 30.0, 0.0);
const PUSHED: usize = 3;
const TRAIL: usize = 120;
const STYLUS: f64 = 0.08;

/// Target position, velocity and acceleration at `t`: a figure eight faded in over `RAMP`.
fn reference(centre: Vec3, t: f64) -> (Vec3, Vec3, Vec3) {
    let (a, da, dda) = if t < RAMP {
        let u = t / RAMP;
        (
            u * u * (3.0 - 2.0 * u),
            6.0 * u * (1.0 - u) / RAMP,
            6.0 * (1.0 - 2.0 * u) / (RAMP * RAMP),
        )
    } else {
        (1.0, 0.0, 0.0)
    };
    let w = std::f64::consts::TAU / PERIOD;
    let (s1, c1) = (w * t).sin_cos();
    let (s2, c2) = (2.0 * w * t).sin_cos();
    let f = AMPLITUDE * Vec3::new(s2, s1, s2);
    let df = AMPLITUDE * Vec3::new(2.0 * w * c2, w * c1, 2.0 * w * c2);
    let ddf = -AMPLITUDE * Vec3::new(4.0 * w * w * s2, w * w * s1, 4.0 * w * w * s2);
    (
        centre + f * a,
        df * a + f * da,
        ddf * a + df * (2.0 * da) + f * dda,
    )
}

/// Lower Cholesky factor of the symmetric positive definite `n × n` row-major `m`.
fn cholesky(m: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum();
            l[i * n + j] = if i == j {
                (m[i * n + i] - s).sqrt()
            } else {
                (m[i * n + j] - s) / l[j * n + j]
            };
        }
    }
    l
}

/// Solution of `L Lᵀ x = b`.
fn solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = b.to_vec();
    for i in 0..n {
        for k in 0..i {
            x[i] -= l[i * n + k] * x[k];
        }
        x[i] /= l[i * n + i];
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            x[i] -= l[k * n + i] * x[k];
        }
        x[i] /= l[i * n + i];
    }
    x
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// One control evaluation: joint torques plus the task quantities behind them.
struct Command {
    torque: Vec<f64>,
    tool: Vec3,
    velocity: Vec3,
    accel: Vec3,
    target: Vec3,
    speed: f64,
}

struct OscArm {
    model: Model,
    tool: SiteId,
    centre: Vec3,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: FeatherstoneSolver,
    time: f64,
    last: Option<(Vec3, Vec3, bool)>,
    error: f64,
    speed: f64,
    worst: f64,
    squares: f64,
    count: usize,
    push_worst: f64,
    accel_gap: f64,
    accel_peak: f64,
    path: f64,
    trail: Vec<Vec3>,
    plot: Vec<(f64, f64)>,
    curve: Vec<Vec3>,
}

fn build_model() -> Result<(Model, SiteId)> {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -9.81));
    b.begin_articulation();
    let mut parent = BodyId::NONE;
    for d in 0..DOFS {
        let mass = 2.5 - 0.25 * d as f64;
        let body = b.add_body(
            BodyParams::new()
                .with_world(WorldId(0))
                .with_mass(mass)
                .with_com(Vec3::new(0.5 * LENGTHS[d], 0.0, 0.0))
                .with_inertia(Mat3::from_diagonal(Vec3::splat(0.02 * mass))),
        );
        let offset = if d == 0 {
            Transform::from_translation(Vec3::new(0.0, 0.0, 0.5))
        } else {
            Transform::from_translation(Vec3::new(LENGTHS[d - 1], 0.0, 0.0))
        };
        let joint = b.add_joint_revolute(parent, body, offset, Transform::IDENTITY, AXES[d])?;
        b.set_joint_limits(joint, &[-2.8], &[2.8])?;
        b.set_joint_armature(joint, &[0.08])?;
        parent = body;
    }
    let tool = b.add_site(
        "tool",
        parent,
        Transform::from_translation(Vec3::X * (LENGTHS[DOFS - 1] + STYLUS)),
    )?;
    Ok((b.build()?, tool))
}

fn build() -> Result<Box<dyn Scene>> {
    let (model, tool) = build_model()?;
    let mut state = model.state()?;
    state.joint_q.host_mut()?.copy_from_slice(&HOME);
    eval_fk(&model, &mut state)?;
    eval_body_velocities(&model, &mut state)?;
    let centre = model.site_world_pose(tool, &state)?.position;
    let curve = (0..=240)
        .map(|i| reference(centre, RAMP + PERIOD * f64::from(i) / 240.0).0)
        .collect();
    let next = state.clone_host()?;
    Ok(Box::new(OscArm {
        control: model.control(),
        model,
        tool,
        centre,
        state,
        next,
        contacts: Contacts::with_capacity(0),
        solver: FeatherstoneSolver::new_cpu(),
        time: 0.0,
        last: None,
        error: 0.0,
        speed: 0.0,
        worst: 0.0,
        squares: 0.0,
        count: 0,
        push_worst: 0.0,
        accel_gap: 0.0,
        accel_peak: 0.0,
        path: 0.0,
        trail: vec![centre],
        plot: Vec::new(),
        curve,
    }))
}

impl OscArm {
    fn pushing(t: f64) -> bool {
        (PUSH_AT..PUSH_AT + PUSH_FOR).contains(&t)
    }

    fn disturbed(t: f64) -> bool {
        (PUSH_AT..PUSH_AT + PUSH_FOR + RECOVER).contains(&t)
    }

    /// Operational-space law `τ = Jᵀ Λ (ẍ* − J̇q̇) + Nᵀ M q̈_posture + c`.
    fn command(&self) -> Result<Command> {
        let (model, state) = (&self.model, &self.state);
        let q = state.joint_q.host()?;
        let qd = state.joint_qd.host()?;
        let jac = site_jacobian(model, state, self.tool)?;
        let (drift, _) = site_jacobian_dot(model, state, self.tool)?.mul(qd);
        let m = full_mass_matrix(model, state)?;
        let l = cholesky(&m, DOFS);
        let bias = bias_forces(model, state)?;
        let tool = model.site_world_pose(self.tool, state)?.position;
        let (velocity, _) = jac.mul(qd);
        let (target, target_velocity, target_accel) = reference(self.centre, self.time);
        let accel = target_accel + (target - tool) * KP + (target_velocity - velocity) * KD;

        let row = |r: usize| &jac.linear[r * DOFS..(r + 1) * DOFS];
        let mobility: [Vec<f64>; 3] = std::array::from_fn(|r| solve(&l, DOFS, row(r)));
        let inverse_lambda = Mat3::from_cols_array_2d(&std::array::from_fn(|c| {
            std::array::from_fn(|r| dot(row(r), &mobility[c]))
        }));
        let lambda = inverse_lambda.inverse();
        let task = jac.transpose_mul(lambda * (accel - drift), Vec3::ZERO);

        let posture: Vec<f64> = (0..DOFS)
            .map(|k| POSTURE_KP * (HOME[k] - q[k]) - POSTURE_KD * qd[k])
            .collect();
        let effort: Vec<f64> = (0..DOFS)
            .map(|r| dot(&m[r * DOFS..(r + 1) * DOFS], &posture))
            .collect();
        let leak = Vec3::from_array(std::array::from_fn(|r| dot(&mobility[r], &effort)));
        let held = jac.transpose_mul(lambda * leak, Vec3::ZERO);

        let torque = (0..DOFS)
            .map(|k| task[k] + effort[k] - held[k] + bias[k])
            .collect();
        Ok(Command {
            torque,
            tool,
            velocity,
            accel,
            target,
            speed: target_velocity.length(),
        })
    }

    fn rms(&self) -> f64 {
        (self.squares / self.count.max(1) as f64).sqrt()
    }

    fn poses(&self) -> Vec<Transform> {
        self.state
            .body_q
            .host()
            .map(<[Transform]>::to_vec)
            .unwrap_or_default()
    }
}

impl Scene for OscArm {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / DT).round() as usize;
        for _ in 0..steps {
            let c = self.command()?;
            let pushed = Self::pushing(self.time);
            if let Some((velocity, accel, was_pushed)) = self.last
                && !was_pushed
            {
                let realised = (c.velocity - velocity) / DT;
                self.accel_gap = self.accel_gap.max((realised - accel).length());
                self.accel_peak = self.accel_peak.max(accel.length());
            }
            self.last = Some((c.velocity, c.accel, pushed));
            self.error = (c.tool - c.target).length();
            self.speed = c.speed;
            if Self::disturbed(self.time) {
                self.push_worst = self.push_worst.max(self.error);
            } else {
                self.worst = self.worst.max(self.error);
                self.squares += self.error * self.error;
                self.count += 1;
            }
            if let Some(previous) = self.trail.last() {
                self.path += (c.tool - *previous).length();
            }
            self.trail.push(c.tool);

            self.control
                .joint_force
                .host_mut()?
                .copy_from_slice(&c.torque);
            let wrench = if pushed {
                SpatialVector::new(PUSH, Vec3::ZERO)
            } else {
                SpatialVector::ZERO
            };
            self.control.body_external_f.host_mut()?[PUSHED] = wrench;
            self.solver.step(
                &self.model,
                &self.state,
                &self.control,
                &self.contacts,
                DT,
                &mut self.next,
            )?;
            std::mem::swap(&mut self.state, &mut self.next);
            eval_fk(&self.model, &mut self.state)?;
            eval_body_velocities(&self.model, &mut self.state)?;
            self.time += DT;
        }
        let keep = self.trail.len().saturating_sub(TRAIL * steps.max(1));
        self.trail.drain(..keep);
        self.plot.push((self.time, self.error * 1e3));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.cylinder(Vec3::ZERO, Vec3::Y * 0.06, 0.16, palette::GRAPHITE);
        canvas.cylinder(Vec3::Y * 0.06, Vec3::Y * 0.5, 0.075, palette::STEEL);
        let colours = [
            palette::IVORY,
            palette::AMBER,
            palette::IVORY,
            palette::AMBER,
            palette::IVORY,
            palette::SKY,
            palette::GRAPHITE,
        ];
        let poses = self.poses();
        for (d, pose) in poses.iter().enumerate().take(DOFS) {
            let start = pose.position;
            let end = start + pose.rotation * Vec3::X * LENGTHS[d];
            let radius = 0.044 - 0.0032 * d as f64;
            canvas.ball(z_up(start), radius * 1.3, palette::GRAPHITE);
            canvas.capsule(z_up(start), z_up(end), radius, colours[d]);
        }
        let curve: Vec<Vec3> = self.curve.iter().map(|p| z_up(*p)).collect();
        canvas.polyline(
            &curve,
            0.003,
            palette::mix(palette::VIOLET, palette::GRAPHITE, 0.5),
        );
        let stride = (self.trail.len() / TRAIL).max(1);
        let trail: Vec<Vec3> = self
            .trail
            .iter()
            .step_by(stride)
            .map(|p| z_up(*p))
            .collect();
        canvas.polyline(&trail, 0.004, palette::SKY);
        let (target, _, _) = reference(self.centre, self.time);
        let hit = self.error < 0.003;
        canvas.ball(
            z_up(target),
            0.03,
            if hit { palette::LIME } else { palette::CORAL },
        );
        if let (Some(tip), Some(hand)) = (self.trail.last(), poses.get(DOFS - 1)) {
            let root = hand.position + hand.rotation * Vec3::X * LENGTHS[DOFS - 1];
            canvas.cylinder(z_up(root), z_up(*tip), 0.008, palette::IVORY);
            canvas.ball(z_up(*tip), 0.012, palette::IVORY);
        }
        if Self::pushing(self.time)
            && let Some(pose) = poses.get(PUSHED)
        {
            let at = pose.position + pose.rotation * Vec3::X * (0.5 * LENGTHS[PUSHED]);
            canvas.capsule(
                z_up(at - PUSH.normalize() * 0.25),
                z_up(at),
                0.012,
                palette::CORAL,
            );
        }

        canvas.text(format!(
            "operational-space control   Kp {KP:.0}  Kd {KD:.0}   t {:5.2} s",
            self.time
        ));
        canvas.text(format!(
            "tracking error {:7.3} mm   target speed {:4.2} m/s",
            self.error * 1e3,
            self.speed
        ));
        canvas.text(format!(
            "worst {:6.3} mm   rms {:6.3} mm   (push window: {:6.3} mm)",
            self.worst * 1e3,
            self.rms() * 1e3,
            self.push_worst * 1e3
        ));
        if Self::pushing(self.time) {
            canvas.text(format!(
                "push {:.0} N on link {}",
                PUSH.length(),
                PUSHED + 1
            ));
        }
        let top = self.plot.iter().map(|p| p.1).fold(0.5_f64, f64::max) * 1.15;
        let dots: Vec<(f64, f64, Color32)> = self
            .plot
            .iter()
            .map(|&(t, e)| {
                let colour = if Self::disturbed(t - DT) {
                    palette::CORAL
                } else {
                    palette::SKY
                };
                (t, e, colour)
            })
            .collect();
        canvas.panel(Panel::scatter(
            format!("tracking error, 0 to {top:.2} mm"),
            420,
            150,
            &dots,
            (0.0, SPEC.seconds),
            (0.0, top),
            2,
        ));
    }

    fn sample(&self) -> Result<Sample> {
        let finite = self.state.joint_q.host()?.iter().all(|q| q.is_finite())
            && self.state.joint_qd.host()?.iter().all(|q| q.is_finite());
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_most(
                "tracking error outside the push window",
                self.worst * 1e3,
                3.0,
                "mm",
            ),
            Check::at_most("rms tracking error", self.rms() * 1e3, 1.0, "mm"),
            Check::at_least("push deflection", self.push_worst * 1e3, 1.0, "mm"),
            Check::at_most(
                "realised minus commanded task acceleration / peak",
                self.accel_gap / self.accel_peak.max(f64::MIN_POSITIVE),
                0.01,
                "",
            ),
            Check::at_least("tool path length", self.path, 2.0, "m"),
        ]
    }
}
