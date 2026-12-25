use crate::harness::prelude::*;
use molla_autograd::differentiable::{ControlField, StateField};
use molla_autograd::trajopt::{Problem, QuadraticCost, ilqr};
use molla_core::BodyId;
use molla_math::SpatialInertia;
use molla_optim::IlqrConfig;
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder};
use molla_solvers::FeatherstoneSolver;
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "ilqr_cartpole",
    about: "iLQR swing-up of a cart-pole whose every linearisation comes from the FeatherstoneSolver adjoint.",
    look_for: "pole-tip paths of successive iLQR iterations fade in, each reaching closer to upright; then the final plan plays back and the pole ends balanced above the cart, which is the only actuated joint.",
    view: View::Fixed(camera([0.0, 0.9, 0.0], 3.4, 0.0, 0.1)),
    seconds: 16.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const RAIL_Y: f64 = 0.9;
const POLE: f64 = 0.6;
const DT: f64 = 0.03;
const HORIZON: usize = 100;
const SEARCH: f64 = 10.0;
const ITERATIONS: [usize; 18] = [
    1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 113, 150, 200, 300,
];

struct Plan {
    iteration: usize,
    cost: f64,
    xs: Vec<Vec<f64>>,
}

struct IlqrCartpole {
    plans: Vec<Plan>,
    converged: bool,
    time: f64,
}

fn inertia(mass: f64, com: Vec3, size: Vec3) -> BodyParams {
    let i = |a: f64, b: f64| mass * (a * a + b * b) / 12.0;
    BodyParams::new().with_spatial_inertia(SpatialInertia {
        mass,
        com,
        inertia: Mat3::from_diagonal(Vec3::new(
            i(size.y, size.z),
            i(size.x, size.z),
            i(size.x, size.y),
        )),
    })
}

fn model() -> Result<Model> {
    let mut b = ModelBuilder::new();
    let cart = b.add_body(inertia(1.0, Vec3::ZERO, Vec3::new(0.4, 0.2, 0.2)));
    let pole = b.add_body(inertia(
        0.3,
        Vec3::new(0.0, -0.5 * POLE, 0.0),
        Vec3::new(0.05, POLE, 0.05),
    ));
    b.add_joint_prismatic(
        BodyId::NONE,
        cart,
        Transform::IDENTITY,
        Transform::IDENTITY,
        Vec3::X,
    )?;
    b.add_joint_revolute(
        cart,
        pole,
        Transform::IDENTITY,
        Transform::IDENTITY,
        Vec3::Z,
    )?;
    Ok(b.build()?)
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
    let state = model.state()?;
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    let cost = QuadraticCost {
        target: vec![0.0, PI, 0.0, 0.0],
        state_weight: vec![0.0; 4],
        control_weight: vec![1e-2, 1e6],
        terminal_weight: vec![10.0, 200.0, 20.0, 20.0],
    };
    let (lower, upper) = ([-60.0, 0.0], [60.0, 0.0]);
    let problem = Problem {
        model: &model,
        initial: &state,
        control: &control,
        contacts: &contacts,
        dt: DT,
        x: &[StateField::JointQ, StateField::JointQd],
        u: &[ControlField::JointForce],
        cost: &cost,
        bounds: Some((&lower, &upper)),
    };
    let mut us: Vec<Vec<f64>> = (0..HORIZON)
        .map(|t| vec![3.0 * (t as f64 * 0.2).sin(), 0.0])
        .collect();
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
    Ok(Box::new(IlqrCartpole {
        plans,
        converged,
        time: 0.0,
    }))
}

fn tip(x: &[f64]) -> Vec3 {
    Vec3::new(x[0] + POLE * x[1].sin(), RAIL_Y - POLE * x[1].cos(), 0.0)
}

impl IlqrCartpole {
    /// Plan on screen and the state index along it.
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

impl Scene for IlqrCartpole {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let (k, t) = self.shown();
        for z in [-0.09, 0.09] {
            canvas.cylinder(
                Vec3::new(-1.4, RAIL_Y - 0.1, z),
                Vec3::new(1.4, RAIL_Y - 0.1, z),
                0.018,
                palette::STEEL,
            );
        }
        for (i, plan) in self.plans.iter().enumerate().take(k + 1) {
            let path: Vec<Vec3> = plan.xs.iter().map(|x| tip(x)).collect();
            let age = (k - i) as f64 / self.plans.len().max(1) as f64;
            let color = if i == k {
                palette::AMBER
            } else {
                palette::mix(palette::SKY, palette::GRAPHITE, (0.3 + 2.0 * age).min(0.9))
            };
            canvas.polyline(&path, if i == k { 0.012 } else { 0.006 }, color);
        }
        let x = &self.plans[k].xs[t];
        let cart = Vec3::new(x[0], RAIL_Y, 0.0);
        canvas.cuboid(
            Transform::from_translation(cart),
            Vec3::new(0.2, 0.08, 0.14),
            palette::TEAL,
        );
        canvas.cylinder(cart, tip(x), 0.025, palette::AMBER);
        canvas.ball(tip(x), 0.05, palette::CORAL);
        let plan = &self.plans[k];
        canvas.text(format!(
            "iLQR iteration   {:4} of {}",
            plan.iteration,
            self.plans[self.plans.len() - 1].iteration
        ));
        canvas.text(format!("trajectory cost  {:10.3e}", plan.cost));
        canvas.text(format!(
            "pole from upright {:7.1} deg",
            (x[1] - PI).to_degrees()
        ));
        canvas.text("dynamics Jacobians: FeatherstoneSolver adjoint");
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
        vec![
            Check::at_least(
                "iLQR converged",
                if self.converged { 1.0 } else { 0.0 },
                1.0,
                "",
            ),
            Check::at_most("final pole error", (end[1] - PI).abs(), 0.05, "rad"),
            Check::at_most(
                "final speed",
                end[2].abs().max(end[3].abs()),
                0.1,
                "m/s or rad/s",
            ),
        ]
    }
}
