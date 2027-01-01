//! Adjoint of the real `FeatherstoneSolver` against finite differences of the
//! same solver object, against its plain trajectories, and driving iLQR.

use molla_autograd::differentiable::{
    ControlField, Differentiable, ModelField, StateField, StateGrad, rollout,
};
use molla_autograd::gradcheck::{GradCheckConfig, GradCheckReport, Input, check_rollout};
use molla_autograd::trajopt::{Problem, QuadraticCost, ilqr};
use molla_core::BodyId;
use molla_math::{Mat3, Real, SpatialInertia, SpatialVector, Transform, Vec3};
use molla_optim::IlqrConfig;
use molla_sim::{BodyParams, Contacts, Control, JointTargetMode, Model, ModelBuilder, State};
use molla_solvers::{FeatherstoneSolver, Integrator, Solver};

fn link(mass: Real, com: Vec3, size: Vec3) -> BodyParams {
    let i = |a: Real, b: Real| mass * (a * a + b * b) / 12.0;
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

fn pendulum() -> Model {
    let mut b = ModelBuilder::new();
    let bob = b.add_body(link(
        1.2,
        Vec3::new(0.05, -0.4, 0.02),
        Vec3::new(0.1, 0.8, 0.1),
    ));
    b.add_joint_revolute(
        BodyId::NONE,
        bob,
        Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        Transform::IDENTITY,
        Vec3::new(0.2, 0.1, 1.0).normalize(),
    )
    .unwrap();
    b.build().unwrap()
}

fn cartpole() -> Model {
    let mut b = ModelBuilder::new();
    let cart = b.add_body(link(1.0, Vec3::ZERO, Vec3::new(0.4, 0.2, 0.2)));
    let pole = b.add_body(link(
        0.3,
        Vec3::new(0.0, -0.3, 0.0),
        Vec3::new(0.05, 0.6, 0.05),
    ));
    b.add_joint_prismatic(
        BodyId::NONE,
        cart,
        Transform::IDENTITY,
        Transform::IDENTITY,
        Vec3::X,
    )
    .unwrap();
    b.add_joint_revolute(
        cart,
        pole,
        Transform::IDENTITY,
        Transform::IDENTITY,
        Vec3::Z,
    )
    .unwrap();
    b.build().unwrap()
}

/// Seven revolute joints with alternating axes and a fixed tool body.
fn arm7() -> Model {
    let mut b = ModelBuilder::new();
    let axes = [
        Vec3::Z,
        Vec3::Y,
        Vec3::Z,
        Vec3::Y,
        Vec3::Z,
        Vec3::Y,
        Vec3::Z,
    ];
    let mut parent = BodyId::NONE;
    for (k, axis) in axes.into_iter().enumerate() {
        let len = 0.32 - 0.03 * k as Real;
        let body = b.add_body(link(
            2.0 - 0.2 * k as Real,
            Vec3::new(0.01, 0.0, 0.5 * len),
            Vec3::new(0.08, 0.08, len),
        ));
        let offset = if k == 0 {
            0.1
        } else {
            0.32 - 0.03 * (k - 1) as Real
        };
        b.add_joint_revolute(
            parent,
            body,
            Transform::from_translation(Vec3::new(0.0, 0.0, offset)),
            Transform::IDENTITY,
            axis,
        )
        .unwrap();
        parent = body;
    }
    let tool = b.add_body(link(
        0.3,
        Vec3::new(0.0, 0.02, 0.05),
        Vec3::new(0.05, 0.05, 0.1),
    ));
    b.add_joint_fixed(
        parent,
        tool,
        Transform::from_translation(Vec3::new(0.0, 0.0, 0.14)),
        Transform::IDENTITY,
    )
    .unwrap();
    b.build().unwrap()
}

fn seeded_state(model: &Model, q: &[Real], qd: &[Real]) -> State {
    let mut state = model.state().unwrap();
    state.joint_q.host_mut().unwrap().copy_from_slice(q);
    state.joint_qd.host_mut().unwrap().copy_from_slice(qd);
    let bodies = model.body_count;
    let f = state.body_f.host_mut().unwrap();
    for (i, w) in f.iter_mut().enumerate().take(bodies) {
        let s = 0.3 * (i as Real + 1.0);
        *w = SpatialVector::new(Vec3::new(s, -0.5 * s, 0.2), Vec3::new(0.1, s * 0.2, -0.15));
    }
    state
}

fn weights(model: &Model, seed: Real) -> StateGrad {
    let wave = |n: usize, k: Real| -> Vec<Real> {
        (0..n)
            .map(|i| ((i as Real + 1.0) * k + seed).sin())
            .collect()
    };
    StateGrad {
        joint_q: wave(model.joint_dof_total, 1.3),
        joint_qd: wave(model.joint_dof_total, 0.7),
        body_q: wave(model.body_count * 7, 0.9),
        body_qd: wave(model.body_count * 6, 1.7),
        ..StateGrad::default()
    }
}

/// Controls with forces, drives and external wrenches that change every step.
fn controls(model: &Model, steps: usize, drive: bool) -> Vec<Control> {
    let n = model.joint_dof_total;
    (0..steps)
        .map(|t| {
            let mut c = model.control();
            let phase = t as Real * 0.37;
            let force = c.joint_force.host_mut().unwrap();
            for (i, f) in force.iter_mut().enumerate() {
                *f = 0.4 * (phase + i as Real).sin();
            }
            if drive {
                let modes = [
                    JointTargetMode::Position,
                    JointTargetMode::Velocity,
                    JointTargetMode::PositionVelocity,
                    JointTargetMode::Effort,
                ];
                for i in 0..n {
                    c.joint_target_mode.host_mut().unwrap()[i] = modes[i % 4] as u32;
                    c.joint_target_kp.host_mut().unwrap()[i] = 6.0 + i as Real;
                    c.joint_target_kd.host_mut().unwrap()[i] = 0.8 + 0.1 * i as Real;
                    c.joint_target_pos.host_mut().unwrap()[i] = 0.3 * (phase - i as Real).cos();
                    c.joint_target_vel.host_mut().unwrap()[i] = 0.2 * (phase + i as Real).sin();
                }
            }
            c.body_external_f = molla_storage::Buffer::from_vec(
                (0..model.body_count)
                    .map(|b| {
                        let s = (phase + b as Real).cos();
                        SpatialVector::new(
                            Vec3::new(0.2 * s, 0.1, -0.3 * s),
                            Vec3::new(-0.05, 0.04 * s, 0.1),
                        )
                    })
                    .collect(),
                molla_storage::BufferUsage::Storage,
            );
            c
        })
        .collect()
}

fn tune(model: &mut Model) {
    for (i, a) in model
        .joint_armature
        .host_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *a = 0.02 + 0.01 * i as Real;
    }
    for (i, mu) in model
        .joint_friction
        .host_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *mu = 0.05 + 0.02 * i as Real;
    }
}

fn all_inputs() -> Vec<Input> {
    vec![
        Input::State(StateField::JointQ),
        Input::State(StateField::JointQd),
        Input::State(StateField::BodyF),
        Input::Control(ControlField::JointForce),
        Input::Control(ControlField::JointTargetPos),
        Input::Control(ControlField::JointTargetVel),
        Input::Control(ControlField::BodyExternalF),
        Input::Model(ModelField::Gravity),
        Input::Model(ModelField::JointArmature),
        Input::Model(ModelField::JointFriction),
    ]
}

fn gradcheck(
    mut model: Model,
    q: &[Real],
    qd: &[Real],
    steps: usize,
    drive: bool,
) -> GradCheckReport {
    tune(&mut model);
    let state = seeded_state(&model, q, qd);
    let mut controls = controls(&model, steps, drive);
    let mut solver = FeatherstoneSolver::new_cpu();
    let seeds = weights(&model, 0.4);
    let report = check_rollout(
        &mut solver,
        &mut model,
        &state,
        &mut controls,
        &Contacts::with_capacity(0),
        0.01,
        &seeds,
        &all_inputs(),
        GradCheckConfig {
            step: 1e-3,
            ..GradCheckConfig::default()
        },
    )
    .unwrap();
    println!("{report:?}");
    report
}

#[test]
fn pendulum_gradients_match_finite_differences_of_the_solver() {
    let report = gradcheck(pendulum(), &[0.7], &[-0.4], 30, true);
    report.require(1e-5).unwrap();
    assert!(report.checked > 250, "{report:?}");
}

#[test]
fn cartpole_gradients_match_finite_differences_of_the_solver() {
    let report = gradcheck(cartpole(), &[0.2, 2.6], &[0.5, -1.1], 30, true);
    report.require(1e-5).unwrap();
    assert!(report.checked > 500, "{report:?}");
}

#[test]
fn arm7_gradients_match_finite_differences_of_the_solver() {
    let q = [0.3, -0.6, 0.9, 1.1, -0.4, 0.7, 0.2];
    let qd = [0.2, -0.3, 0.5, -0.1, 0.4, -0.6, 0.3];
    let report = gradcheck(arm7(), &q, &qd, 12, true);
    report.require(1e-5).unwrap();
    assert!(report.checked > 800, "{report:?}");
}

#[test]
fn rollout_matches_plain_solver_steps_bitwise() {
    let mut model = arm7();
    tune(&mut model);
    let q = [0.3, -0.6, 0.9, 1.1, -0.4, 0.7, 0.2];
    let state = seeded_state(&model, &q, &[0.1; 7]);
    let controls = controls(&model, 25, true);
    let contacts = Contacts::with_capacity(0);
    let mut solver = FeatherstoneSolver::new_cpu().with_substeps(3);
    let run = rollout(&mut solver, &model, &state, &controls, &contacts, 0.01).unwrap();
    let mut plain = FeatherstoneSolver::new_cpu().with_substeps(3);
    let mut current = state.clone_host().unwrap();
    for (t, control) in controls.iter().enumerate() {
        let mut next = current.clone_host().unwrap();
        plain
            .step(&model, &current, control, &contacts, 0.01, &mut next)
            .unwrap();
        let recorded = &run.states[t + 1];
        assert_eq!(
            next.joint_q.host().unwrap(),
            recorded.joint_q.host().unwrap()
        );
        assert_eq!(
            next.joint_qd.host().unwrap(),
            recorded.joint_qd.host().unwrap()
        );
        assert_eq!(next.body_q.host().unwrap(), recorded.body_q.host().unwrap());
        assert_eq!(
            next.body_qd.host().unwrap(),
            recorded.body_qd.host().unwrap()
        );
        current = next;
    }
}

#[test]
fn substepped_gradients_match_finite_differences() {
    let mut model = cartpole();
    tune(&mut model);
    let state = seeded_state(&model, &[0.1, 0.4], &[0.2, 0.3]);
    let mut controls = controls(&model, 10, true);
    let seeds = weights(&model, 1.1);
    let report = check_rollout(
        &mut FeatherstoneSolver::new_cpu().with_substeps(4),
        &mut model,
        &state,
        &mut controls,
        &Contacts::with_capacity(0),
        0.02,
        &seeds,
        &[
            Input::State(StateField::JointQ),
            Input::State(StateField::JointQd),
            Input::Control(ControlField::JointForce),
        ],
        GradCheckConfig::default(),
    )
    .unwrap();
    report.require(1e-5).unwrap();
}

#[test]
fn unsupported_features_are_errors() {
    let model = cartpole();
    let state = model.state().unwrap();
    let control = model.control();
    let mut out = model.state().unwrap();
    let mut contacts = Contacts::with_capacity(1);
    contacts.count = 1;
    let mut solver = FeatherstoneSolver::new_cpu();
    let error = solver
        .forward(&model, &state, &control, &contacts, 0.01, &mut out)
        .unwrap_err();
    assert!(
        error.to_string().contains("contact is not differentiable"),
        "{error}"
    );
    let mut feedback = FeatherstoneSolver::new_cpu().with_stable_motor_feedback(true);
    let none = Contacts::with_capacity(0);
    assert!(
        feedback
            .forward(&model, &state, &control, &none, 0.01, &mut out)
            .is_err()
    );
    let mut rk4 = FeatherstoneSolver::new_cpu().with_integrator(Integrator::Rk4);
    let error = rk4
        .forward(&model, &state, &control, &none, 0.01, &mut out)
        .unwrap_err();
    assert!(error.to_string().contains("RK4"), "{error}");
    let mut symplectic = FeatherstoneSolver::new_cpu().with_integrator(Integrator::SymplecticEuler);
    let error = symplectic
        .forward(&model, &state, &control, &none, 0.01, &mut out)
        .unwrap_err();
    assert!(error.to_string().contains("symplectic Euler"), "{error}");
    let mut refining = FeatherstoneSolver::new_cpu().with_refine_above(Some(20.0));
    let error = refining
        .forward(&model, &state, &control, &none, 0.01, &mut out)
        .unwrap_err();
    assert!(error.to_string().contains("refined substeps"), "{error}");
    let mut damped = cartpole();
    damped.angular_damping = 0.1;
    let error = solver
        .forward(&damped, &state, &control, &none, 0.01, &mut out)
        .unwrap_err();
    assert!(error.to_string().contains("global body damping"), "{error}");
    let mut b = ModelBuilder::new();
    let ball = b.add_body(link(1.0, Vec3::ZERO, Vec3::ONE));
    b.add_joint_ball(BodyId::NONE, ball, Transform::IDENTITY, Transform::IDENTITY)
        .unwrap();
    let ball_model = b.build().unwrap();
    let ball_state = ball_model.state().unwrap();
    let mut ball_out = ball_model.state().unwrap();
    assert!(
        solver
            .forward(
                &ball_model,
                &ball_state,
                &ball_model.control(),
                &none,
                0.01,
                &mut ball_out
            )
            .is_err()
    );
}

#[test]
fn ilqr_swings_up_the_cartpole_on_the_featherstone_adjoint() {
    let model = cartpole();
    let state = model.state().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    let x = [StateField::JointQ, StateField::JointQd];
    let u = [ControlField::JointForce];
    let target = vec![0.0, std::f64::consts::PI, 0.0, 0.0];
    let cost = QuadraticCost {
        target: target.clone(),
        state_weight: vec![0.0, 0.0, 0.0, 0.0],
        control_weight: vec![1e-2, 1e6],
        terminal_weight: vec![10.0, 200.0, 20.0, 20.0],
    };
    let lower = [-60.0, 0.0];
    let upper = [60.0, 0.0];
    let horizon = 100;
    let problem = Problem {
        model: &model,
        initial: &state,
        control: &control,
        contacts: &contacts,
        dt: 0.03,
        x: &x,
        u: &u,
        cost: &cost,
        bounds: Some((&lower, &upper)),
    };
    let config = IlqrConfig {
        max_iters: 200,
        ..IlqrConfig::default()
    };
    let warm: Vec<Vec<Real>> = (0..horizon)
        .map(|t| vec![3.0 * (t as Real * 0.2).sin(), 0.0])
        .collect();
    let result = ilqr(&mut FeatherstoneSolver::new_cpu(), &problem, &warm, &config).unwrap();
    let end = &result.xs[horizon];
    println!(
        "cartpole ilqr: iters={} cost={:.4e} end={end:?}",
        result.iters, result.cost
    );
    assert!(
        result.converged,
        "iLQR did not converge in {} iterations",
        result.iters
    );
    assert!(
        (end[1] - std::f64::consts::PI).abs() < 0.05,
        "pole at {}",
        end[1]
    );
    assert!(
        end[2].abs() < 0.1 && end[3].abs() < 0.1,
        "still moving: {end:?}"
    );
}
