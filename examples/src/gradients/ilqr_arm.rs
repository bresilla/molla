use crate::harness::prelude::*;
use molla_autograd::differentiable::{ControlField, StateField};
use molla_autograd::trajopt::{Problem, QuadraticCost, ilqr};
use molla_core::BodyId;
use molla_math::SpatialInertia;
use molla_optim::IlqrConfig;
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder, eval_fk};
use molla_solvers::{FeatherstoneSolver, gravity_torques};

pub const SPEC: Spec = Spec {
    name: "ilqr_arm",
    about: "An optimiser improves an arm's motion step by step until the tool stops on the red target.",
    look_for: "the tool paths of successive plans fade in and bend toward the red target; then the final plan plays back and the tool stops on the target and holds it against gravity.",
    view: View::Orbit {
        start: camera([0.2, 0.86, 0.2], 3.0, -0.45, 0.25),
        rate: 0.03,
    },
    seconds: 12.5,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const LINKS: usize = 7;
const TOOL: usize = LINKS;
const DT: f64 = 0.03;
const HORIZON: usize = 50;
const SEARCH: f64 = 10.0;
const TARGET: Vec3 = Vec3::new(0.7, 1.1, 0.4);
const Q0: [f64; LINKS] = [0.0, 0.4, 0.0, -0.8, 0.0, 0.6, 0.0];
const ITERATIONS: [usize; 14] = [1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 28, 37, 49, 64];
/// Offset of the body poses in the packed state `[q, qd, body_q]`.
const POSES: usize = 2 * LINKS;

struct Plan {
    iteration: usize,
    cost: f64,
    xs: Vec<Vec<f64>>,
}

struct IlqrArm {
    plans: Vec<Plan>,
    converged: bool,
    time: f64,
}

fn length(k: usize) -> f64 {
    0.32 - 0.03 * k as f64
}

fn link(mass: f64, len: f64) -> BodyParams {
    let side = mass * (0.08 * 0.08 + len * len) / 12.0;
    let axial = mass * 2.0 * 0.08 * 0.08 / 12.0;
    BodyParams::new().with_spatial_inertia(SpatialInertia {
        mass,
        com: Vec3::new(0.0, 0.5 * len, 0.0),
        inertia: Mat3::from_diagonal(Vec3::new(side, axial, side)),
    })
}

fn model() -> Result<Model> {
    let mut b = ModelBuilder::new();
    let mut parent = BodyId::NONE;
    for k in 0..LINKS {
        let body = b.add_body(link(2.0 - 0.2 * k as f64, length(k)));
        let offset = if k == 0 { 0.1 } else { length(k - 1) };
        let axis = if k % 2 == 0 { Vec3::Y } else { Vec3::Z };
        b.add_joint_revolute(
            parent,
            body,
            Transform::from_translation(Vec3::new(0.0, offset, 0.0)),
            Transform::IDENTITY,
            axis,
        )?;
        parent = body;
    }
    let tool = b.add_body(link(0.3, 0.1));
    b.add_joint_fixed(
        parent,
        tool,
        Transform::from_translation(Vec3::new(0.0, length(LINKS - 1), 0.0)),
        Transform::IDENTITY,
    )?;
    Ok(b.build()?)
}

fn position(x: &[f64], body: usize) -> Vec3 {
    let i = POSES + 7 * body;
    Vec3::new(x[i], x[i + 1], x[i + 2])
}

fn build() -> Result<Box<dyn Scene>> {
    search(&ITERATIONS)
}

/// The scene with only its first two plans, for the gallery smoke test.
#[cfg(test)]
pub fn smoke() -> Result<Box<dyn Scene>> {
    search(&ITERATIONS[..2])
}

/// The scene whose plans end at each total iteration count in `iterations`.
fn search(iterations: &[usize]) -> Result<Box<dyn Scene>> {
    let model = model()?;
    let mut state = model.state()?;
    state.joint_q.host_mut()?.copy_from_slice(&Q0);
    eval_fk(&model, &mut state)?;
    let hold = gravity_torques(&model, &state, 0)?;
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    let nx = POSES + 7 * (LINKS + 1);
    let tool = POSES + 7 * TOOL;
    let mut target = vec![0.0; nx];
    target[tool..tool + 3].copy_from_slice(&TARGET.to_array());
    let mut state_weight = vec![0.0; nx];
    state_weight[LINKS..POSES].fill(0.01);
    let mut terminal_weight = vec![0.0; nx];
    terminal_weight[LINKS..POSES].fill(30.0);
    terminal_weight[tool..tool + 3].fill(3000.0);
    let cost = QuadraticCost {
        target,
        state_weight,
        control_weight: vec![1e-4; LINKS],
        terminal_weight,
    };
    let problem = Problem {
        model: &model,
        initial: &state,
        control: &control,
        contacts: &contacts,
        dt: DT,
        x: &[StateField::JointQ, StateField::JointQd, StateField::BodyQ],
        u: &[ControlField::JointForce],
        cost: &cost,
        bounds: None,
    };
    let mut us = vec![hold; HORIZON];
    let mut plans = Vec::new();
    let mut done = 0;
    let mut converged = false;
    let mut solver = FeatherstoneSolver::new_cpu();
    for &target in iterations {
        let config = IlqrConfig {
            max_iters: target - done,
            ..IlqrConfig::default()
        };
        let result = ilqr(&mut solver, &problem, &us, &config)?;
        done += result.iters.max(1);
        us = result.us;
        plans.push(Plan {
            iteration: done,
            cost: result.cost,
            xs: result.xs,
        });
        if result.converged {
            converged = true;
            break;
        }
    }
    Ok(Box::new(IlqrArm {
        plans,
        converged,
        time: 0.0,
    }))
}

impl IlqrArm {
    fn shown(&self) -> (usize, usize) {
        let per = SEARCH / self.plans.len() as f64;
        if self.time < SEARCH {
            let k = ((self.time / per) as usize).min(self.plans.len() - 1);
            let phase = (self.time - k as f64 * per) / per;
            (k, (phase * HORIZON as f64) as usize)
        } else {
            let t = ((self.time - SEARCH) / DT) as usize;
            (self.plans.len() - 1, t.min(HORIZON))
        }
    }

    fn last(&self) -> &[f64] {
        &self.plans[self.plans.len() - 1].xs[HORIZON]
    }
}

impl Scene for IlqrArm {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let (k, t) = self.shown();
        canvas.cylinder(
            Vec3::ZERO,
            Vec3::new(0.0, 0.1, 0.0),
            0.12,
            palette::GRAPHITE,
        );
        canvas.ball(TARGET, 0.04, palette::CORAL);
        for (i, plan) in self.plans.iter().enumerate().take(k + 1) {
            let path: Vec<Vec3> = plan.xs.iter().map(|x| position(x, TOOL)).collect();
            let age = (k - i) as f64 / self.plans.len().max(1) as f64;
            let color = if i == k {
                palette::AMBER
            } else {
                palette::mix(palette::SKY, palette::IVORY, (0.3 + 2.0 * age).min(0.9))
            };
            canvas.polyline(&path, if i == k { 0.01 } else { 0.005 }, color);
        }
        let x = &self.plans[k].xs[t];
        for body in 0..LINKS {
            let radius = 0.05 - 0.004 * body as f64;
            canvas.capsule(
                position(x, body),
                position(x, body + 1),
                radius,
                palette::CYCLE[body % palette::CYCLE.len()],
            );
        }
        canvas.ball(position(x, TOOL), 0.035, palette::IVORY);
        let plan = &self.plans[k];
        canvas.text(format!(
            "improvement      {:4} of {}",
            plan.iteration,
            self.plans[self.plans.len() - 1].iteration
        ));
        canvas.text(format!(
            "penalty          {:8.2}   (lower is better)",
            plan.cost
        ));
        canvas.text(format!(
            "tool to target   {:8.1} mm",
            1e3 * (position(x, TOOL) - TARGET).length()
        ));
        canvas.text("the simulator tells how to change each motor");
    }

    fn sample(&self) -> Result<Sample> {
        let finite = self
            .plans
            .iter()
            .all(|p| p.xs.iter().flatten().all(|v| v.is_finite()));
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let end = self.last();
        let speed = end[LINKS..POSES]
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        vec![
            Check::at_least(
                "iLQR converged",
                if self.converged { 1.0 } else { 0.0 },
                1.0,
                "",
            ),
            Check::at_most(
                "final tool error",
                (position(end, TOOL) - TARGET).length(),
                0.01,
                "m",
            ),
            Check::at_most("final joint speed", speed, 0.1, "rad/s"),
        ]
    }
}
