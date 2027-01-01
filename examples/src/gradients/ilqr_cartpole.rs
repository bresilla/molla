use crate::harness::follow::passing;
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
    about: "An optimiser works out how to swing a pole upright by pushing only the cart.",
    look_for: "three early attempts play in turn, each getting the pole closer to upright, and the tip paths of the plans in between appear while the cart returns; the final plan ends with the pole balanced above the cart, which is the only actuated joint.",
    view: View::Fixed(camera([0.0, 0.85, 0.0], 2.95, 0.0, 0.1)),
    seconds: 17.5,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const RAIL_Y: f64 = 0.9;
const POLE: f64 = 0.6;
const DT: f64 = 0.03;
const HORIZON: usize = 100;
/// Iteration counts of the plans that play before the final one.
const ATTEMPTS: [usize; 3] = [1, 3, 8];
/// Pause at the end of an attempt, and time the cart takes back to the start (s).
const REST: f64 = 0.4;
const RETURN: f64 = 0.9;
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
    /// Plan on screen, cart and pole state, and how far the cart is on its way back.
    fn shown(&self) -> (usize, [f64; 2], f64) {
        let last = self.plans.len() - 1;
        let played: Vec<usize> = (0..last)
            .filter(|&k| ATTEMPTS.contains(&self.plans[k].iteration))
            .chain([last])
            .collect();
        let run = HORIZON as f64 * DT;
        let whole = run + REST + RETURN;
        let n = ((self.time / whole) as usize).min(played.len() - 1);
        let since = self.time - n as f64 * whole;
        let k = played[n];
        let next = played.get(n + 1).copied().unwrap_or(k);
        let back = if next > k {
            passing((since - run - REST) / RETURN)
        } else {
            0.0
        };
        let at = (since / DT).min(HORIZON as f64);
        let i = (at as usize).min(HORIZON - 1);
        let xs = &self.plans[k].xs;
        let state = std::array::from_fn(|j| {
            let now = xs[i][j] + (xs[i + 1][j] - xs[i][j]) * (at - i as f64);
            now + (xs[0][j] - now) * back
        });
        (k + (back * (next - k) as f64) as usize, state, back)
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
        let (k, x, back) = self.shown();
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
                palette::mix(palette::SKY, palette::IVORY, (0.3 + 2.0 * age).min(0.9))
            };
            canvas.polyline(&path, if i == k { 0.012 } else { 0.006 }, color);
        }
        let fade = |color| palette::mix(color, palette::IVORY, 0.6 * (PI * back).sin());
        let cart = Vec3::new(x[0], RAIL_Y, 0.0);
        canvas.cuboid(
            Transform::from_translation(cart),
            Vec3::new(0.2, 0.08, 0.14),
            fade(palette::TEAL),
        );
        canvas.cylinder(cart, tip(&x), 0.025, fade(palette::AMBER));
        canvas.ball(tip(&x), 0.05, fade(palette::CORAL));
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
            "pole from upright {:7.1} deg",
            (x[1] - PI).to_degrees()
        ));
        canvas.text(if back > 0.0 {
            "back to the start with better pushes"
        } else {
            "the simulator tells how to change each push"
        });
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
