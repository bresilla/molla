//! iLQR on the adjoint of the real `SemiImplicitSolver`.

use molla_autograd::differentiable::{
    ControlField, Differentiable, StateField, StateGrad, StepGrads,
};
use molla_autograd::semi_implicit::{self, SemiImplicitRecord};
use molla_autograd::trajopt::{Problem, QuadraticCost, ilqr};
use molla_core::Result;
use molla_math::{Real, SpatialInertia, Transform, Vec3};
use molla_optim::IlqrConfig;
use molla_sim::{BodyParams, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::{SemiImplicitSolver, Solver};

struct Semi(SemiImplicitSolver);

impl Differentiable for Semi {
    type Record = SemiImplicitRecord;

    fn forward(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<SemiImplicitRecord> {
        let record = semi_implicit::record(model, state_in, control, dt)?;
        self.0
            .step(model, state_in, control, contacts, dt, state_out)?;
        Ok(record)
    }

    fn vjp(
        &mut self,
        model: &Model,
        record: &SemiImplicitRecord,
        adjoint: &StateGrad,
    ) -> Result<StepGrads> {
        semi_implicit::vjp(model, record, adjoint)
    }
}

#[test]
fn ilqr_flies_a_body_to_a_target_on_the_semi_implicit_adjoint() {
    let mut b = ModelBuilder::new();
    b.set_angular_damping(0.0);
    b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia::cuboid(1.5, Vec3::new(0.4, 0.2, 0.3)))
            .with_pose(Transform::from_translation(Vec3::new(0.0, 1.0, 0.0))),
    );
    let model = b.build().unwrap();
    let state = model.state().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    let x = [StateField::BodyQ, StateField::BodyQd];
    let u = [ControlField::BodyExternalF];
    let mut target = vec![0.0; 13];
    target[..3].copy_from_slice(&[1.0, 2.0, -0.5]);
    target[6] = 1.0;
    let mut state_weight = vec![0.0; 13];
    state_weight[7..13].fill(0.01);
    let mut terminal_weight = vec![0.0; 13];
    terminal_weight[..3].fill(1e3);
    terminal_weight[7..13].fill(1e2);
    let cost = QuadraticCost {
        target: target.clone(),
        state_weight,
        control_weight: vec![1e-3; 6],
        terminal_weight,
    };
    let problem = Problem {
        model: &model,
        initial: &state,
        control: &control,
        contacts: &contacts,
        dt: 0.05,
        x: &x,
        u: &u,
        cost: &cost,
        bounds: None,
    };
    let horizon = 30;
    let result = ilqr(
        &mut Semi(SemiImplicitSolver::new_cpu()),
        &problem,
        &vec![vec![0.0; 6]; horizon],
        &IlqrConfig::default(),
    )
    .unwrap();
    let end = &result.xs[horizon];
    let miss = Vec3::new(end[0] - target[0], end[1] - target[1], end[2] - target[2]).length();
    let speed = Vec3::new(end[7], end[8], end[9]).length();
    println!(
        "ilqr: iters={} cost={:.4e} miss={miss:.3e} speed={speed:.3e}",
        result.iters, result.cost
    );
    assert!(
        result.converged,
        "iLQR did not converge in {} iterations",
        result.iters
    );
    assert!(miss < 1e-2 && speed < 5e-2, "miss {miss}, speed {speed}");
}
