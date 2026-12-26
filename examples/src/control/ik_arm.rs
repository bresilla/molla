use crate::harness::follow::passing;
use crate::harness::look::z_up;
use crate::harness::prelude::*;
use molla_core::{BodyId, WorldId};
use molla_sim::{BodyParams, Contacts, Control, Model, ModelBuilder, State, eval_fk};
use molla_solvers::{
    ArmController, ArmPdConfig, BatchIkConfig, FeatherstoneSolver, IkTarget, Solver,
};

pub const SPEC: Spec = Spec {
    name: "ik_arm",
    about: "A seven-joint arm moves its gripper to four targets in turn and holds still on each.",
    look_for: "the gripper moves to each glowing target and holds still on it; the HUD shows the remaining error in millimetres.",
    view: View::Orbit {
        start: camera([0.38, 0.62, 0.0], 2.1, 0.75, 0.28),
        rate: 0.03,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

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
const TARGETS: [Vec3; 4] = [
    Vec3::new(0.75, -0.32, 0.56),
    Vec3::new(0.75, -0.32, 0.95),
    Vec3::new(0.70, 0.32, 0.95),
    Vec3::new(0.80, 0.30, 0.60),
];
const HOLD: f64 = 2.5;
/// Time the commanded point takes from one target to the next (s).
const MOVE: f64 = 1.5;
const SETTLED: f64 = 0.25;
const DT: f64 = 1.0 / 240.0;

struct IkArm {
    model: Model,
    ee: BodyId,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: FeatherstoneSolver,
    controller: ArmController,
    /// Wrist position at the start.
    start: Vec3,
    time: f64,
    errors: [f64; 4],
    samples: [usize; 4],
}

fn build_model() -> Result<(Model, BodyId)> {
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
    Ok((b.build()?, parent))
}

fn build() -> Result<Box<dyn Scene>> {
    let (model, ee) = build_model()?;
    let mut state = model.state()?;
    state.joint_q.host_mut()?.copy_from_slice(&HOME);
    eval_fk(&model, &mut state)?;
    let start = state.body_q.host()?[ee.0 as usize].position;
    let next = state.clone_host()?;
    let mut ik = BatchIkConfig::realtime_rl();
    ik.max_iter = 20;
    ik.hjcd_sweeps = 2;
    ik.posture_weight = 0.02;
    ik.pos_tol = 1.0e-5;
    let pd = ArmPdConfig::uniform(DOFS, 260.0, 32.0, 300.0);
    let controller = ArmController::new_cpu(&model, vec![0], ee, ik, pd)?;
    let mut control = model.control();
    controller.configure_drives(&mut control)?;
    controller.set_joint_targets(&HOME, &mut control)?;
    Ok(Box::new(IkArm {
        model,
        ee,
        state,
        next,
        control,
        contacts: Contacts::with_capacity(0),
        solver: FeatherstoneSolver::new_cpu().with_stable_motor_feedback(true),
        controller,
        start,
        time: 0.0,
        errors: [0.0; 4],
        samples: [0; 4],
    }))
}

impl IkArm {
    fn active(&self) -> usize {
        ((self.time / HOLD) as usize).min(TARGETS.len() - 1)
    }

    /// Point the wrist is sent to now, on the line from the last target to the active one.
    fn command(&self) -> Vec3 {
        let i = self.active();
        let from = if i == 0 { self.start } else { TARGETS[i - 1] };
        let since = self.time - i as f64 * HOLD;
        from.lerp(TARGETS[i], passing(since / MOVE))
    }

    fn poses(&self) -> Vec<Transform> {
        self.state
            .body_q
            .host()
            .map(<[Transform]>::to_vec)
            .unwrap_or_default()
    }

    fn ee_position(&self) -> Vec3 {
        self.poses()
            .get(self.ee.0 as usize)
            .map_or(Vec3::NAN, |p| p.position)
    }

    fn error(&self) -> f64 {
        (self.ee_position() - TARGETS[self.active()]).length()
    }
}

impl Scene for IkArm {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / DT).round() as usize;
        let target = IkTarget::position(self.command());
        self.controller
            .set_cartesian_targets(&self.state, &[target], &mut self.control)?;
        for _ in 0..steps {
            self.controller
                .apply_feedforward_cpu(&self.model, &self.state, &mut self.control)?;
            self.solver.step(
                &self.model,
                &self.state,
                &self.control,
                &self.contacts,
                DT,
                &mut self.next,
            )?;
            std::mem::swap(&mut self.state, &mut self.next);
            self.time += DT;
        }
        let i = self.active();
        let phase = self.time - i as f64 * HOLD;
        if phase > HOLD - SETTLED && phase <= HOLD {
            self.errors[i] = self.errors[i].max(self.error());
            self.samples[i] += 1;
        }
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
        if let Some(ee) = poses.get(self.ee.0 as usize) {
            let side = ee.rotation * Vec3::Y * 0.05;
            let tip = ee.rotation * Vec3::X * (LENGTHS[DOFS - 1] + 0.07);
            let palm = ee.position + ee.rotation * Vec3::X * LENGTHS[DOFS - 1];
            canvas.capsule(
                z_up(palm - side),
                z_up(palm + side),
                0.016,
                palette::GRAPHITE,
            );
            for s in [-1.0, 1.0] {
                let root = ee.position + ee.rotation * Vec3::X * LENGTHS[DOFS - 1] + side * s;
                canvas.cylinder(
                    z_up(root),
                    z_up(ee.position + tip + side * s),
                    0.01,
                    palette::IVORY,
                );
            }
        }
        let active = self.active();
        for (i, &target) in TARGETS.iter().enumerate() {
            let colour = if i == active {
                if self.error() < 0.005 {
                    palette::LIME
                } else {
                    palette::CORAL
                }
            } else {
                palette::mix(palette::VIOLET, palette::GRAPHITE, 0.4)
            };
            canvas.ball(
                z_up(target),
                if i == active { 0.035 } else { 0.022 },
                colour,
            );
        }
        canvas.text(format!("target {} of {}", active + 1, TARGETS.len()));
        canvas.text(format!("wrist error  {:8.3} mm", self.error() * 1e3));
        let settled = (0..TARGETS.len())
            .filter(|&i| self.samples[i] > 0)
            .map(|i| self.errors[i] * 1e3)
            .reduce(f64::max);
        if let Some(error) = settled {
            canvas.text(format!("largest error at rest {error:.3} mm"));
        }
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
        let mut checks: Vec<Check> = (0..TARGETS.len())
            .map(|i| {
                let error = if self.samples[i] > 0 {
                    self.errors[i] * 1e3
                } else {
                    f64::NAN
                };
                Check::at_most(
                    format!("settled wrist error, target {}", i + 1),
                    error,
                    1.0,
                    "mm",
                )
            })
            .collect();
        checks.push(Check::at_least(
            "targets reached",
            self.samples.iter().filter(|&&n| n > 0).count() as f64,
            TARGETS.len() as f64,
            "",
        ));
        checks
    }
}
