#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, JointType, Model, ModelBuilder, State, eval_fk};
use molla_solvers::{FeatherstoneSolver, Solver};

#[path = "common/gpu_readback.rs"]
#[allow(dead_code)]
mod gpu_readback;

const LINKS: usize = 32;
const STEPS: usize = 40;
const DT: Real = 1.0 / 240.0;

/// One joint of a 32-link revolute chain replaced by `kind`; `locked` holds the first two axes of a
/// ball and leaves the third angular axis of a D6 without stops.
#[derive(Clone, Copy, Debug)]
struct Case {
    kind: JointType,
    at: usize,
    locked: bool,
}

const fn case(kind: JointType, at: usize, locked: bool) -> Case {
    Case { kind, at, locked }
}

fn chain(case: Case, limited: bool) -> Model {
    let mut builder = ModelBuilder::new();
    let mut parent = BodyId::NONE;
    for link in 0..LINKS {
        let body = builder
            .add_body(BodyParams::new().with_spatial_inertia(SpatialInertia::sphere(1.0, 0.04)));
        let anchor = if link == 0 {
            Vec3::Y * 4.0
        } else {
            Vec3::NEG_Y * 0.06
        };
        let (xp, xc) = (
            Transform::from_translation(anchor),
            Transform::from_translation(Vec3::Y * 0.06),
        );
        let kind = if link == case.at {
            case.kind
        } else {
            JointType::Revolute
        };
        let (joint, lower, upper) = match kind {
            JointType::Ball => {
                let (first, second) = if case.locked { (0.0, 0.0) } else { (0.2, 0.15) };
                (
                    builder.add_joint_ball(parent, body, xp, xc).unwrap(),
                    vec![-first, -second, -0.25],
                    vec![first, second, 0.25],
                )
            }
            JointType::Free => (
                builder.add_joint_free(parent, body, xp, xc).unwrap(),
                vec![Real::NAN; 6],
                vec![Real::NAN; 6],
            ),
            JointType::D6 => {
                // A root floats behind angular stops; a link inside the chain keeps its anchors together.
                let hold = if link == 0 { Real::NAN } else { 0.0 };
                let third = if case.locked { Real::NAN } else { 0.25 };
                (
                    builder.add_joint_d6(parent, body, xp, xc).unwrap(),
                    vec![-hold, -hold, -hold, -0.2, -0.15, -third],
                    vec![hold, hold, hold, 0.2, 0.15, third],
                )
            }
            JointType::Distance => {
                let mut upper = vec![Real::NAN; 6];
                upper[0] = 0.08;
                (
                    builder.add_joint_distance(parent, body, xp, xc).unwrap(),
                    vec![Real::NAN; 6],
                    upper,
                )
            }
            _ => (
                builder
                    .add_joint_revolute(parent, body, xp, xc, Vec3::Z)
                    .unwrap(),
                vec![-0.4],
                vec![0.4],
            ),
        };
        if limited {
            builder.set_joint_limits(joint, &lower, &upper).unwrap();
        }
        parent = body;
    }
    builder.build().unwrap()
}

fn initial(model: &Model, case: Case) -> State {
    let mut state = model.state().unwrap();
    let offsets = model.joint_dof_offset.host().unwrap().to_vec();
    let coords = model.joint_coord_offset.host().unwrap().to_vec();
    for link in 0..LINKS {
        let (coord, dof) = (coords[link] as usize, offsets[link] as usize);
        match (link == case.at, case.kind) {
            (true, JointType::Ball) => {
                state.joint_qd.host_mut().unwrap()[dof..dof + 3].copy_from_slice(&[6.0, -5.0, 9.0])
            }
            (true, JointType::D6) => state.joint_qd.host_mut().unwrap()[dof + 3..dof + 6]
                .copy_from_slice(&[6.0, -5.0, 9.0]),
            (true, JointType::Free) => state.joint_qd.host_mut().unwrap()[dof..dof + 6]
                .copy_from_slice(&[0.4, 1.0, -0.3, 2.0, -1.5, 0.8]),
            (true, JointType::Distance) => {
                state.joint_q.host_mut().unwrap()[coord] = 0.06;
                state.joint_qd.host_mut().unwrap()[dof] = 1.0;
            }
            _ => {
                state.joint_q.host_mut().unwrap()[coord] = 0.35;
                state.joint_qd.host_mut().unwrap()[dof] = 0.5;
            }
        }
    }
    eval_fk(model, &mut state).unwrap();
    state
}

fn run_cpu(case: Case, limited: bool) -> Vec<Real> {
    let model = chain(case, limited);
    let state = initial(&model, case);
    step_cpu(&model, state)
}

fn step_cpu(model: &Model, mut state: State) -> Vec<Real> {
    let mut next = state.clone_host().unwrap();
    let (control, contacts) = (model.control(), Contacts::with_capacity(0));
    let mut solver = FeatherstoneSolver::new_cpu();
    for _ in 0..STEPS {
        solver
            .step(model, &state, &control, &contacts, DT, &mut next)
            .unwrap();
        std::mem::swap(&mut state, &mut next);
    }
    state.joint_q.host().unwrap().to_vec()
}

fn run_gpu(engine: &Engine, case: Case) -> Vec<Real> {
    let model = chain(case, true);
    let state = initial(&model, case);
    step_gpu(engine, model, state, &format!("{case:?}"))
}

fn step_gpu(engine: &Engine, mut model: Model, mut state: State, label: &str) -> Vec<Real> {
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let mut next = state.clone_host().unwrap();
    let mut control = model.control();
    model.upload_to_device(device, queue).unwrap();
    state.upload_to_device(device, queue).unwrap();
    next.upload_to_device(device, queue).unwrap();
    control.upload_to_device(device, queue).unwrap();
    let contacts = Contacts::with_capacity(0);
    let mut solver = FeatherstoneSolver::new_gpu(engine, &model).unwrap();
    for step in 0..STEPS {
        solver
            .step(&model, &state, &control, &contacts, DT, &mut next)
            .unwrap();
        let status = gpu_readback::read::<u32>(engine, solver.gpu_status_buffer().unwrap(), 1)[0];
        assert_eq!(status, 0, "{label} step={step}");
        std::mem::swap(&mut state, &mut next);
    }
    state.joint_q.download(device, queue).unwrap();
    state.joint_q.host().unwrap().to_vec()
}

/// A four-link revolute chain beside a lone ball pendulum and a lone spinning free body.
fn lone_roots() -> (Model, State) {
    let mut builder = ModelBuilder::new();
    let sphere = || BodyParams::new().with_spatial_inertia(SpatialInertia::sphere(1.0, 0.04));
    let mut parent = BodyId::NONE;
    for link in 0..4 {
        let body = builder.add_body(sphere());
        let anchor = if link == 0 {
            Vec3::Y * 4.0
        } else {
            Vec3::NEG_Y * 0.06
        };
        let (xp, xc) = (
            Transform::from_translation(anchor),
            Transform::from_translation(Vec3::Y * 0.06),
        );
        builder
            .add_joint_revolute(parent, body, xp, xc, Vec3::Z)
            .unwrap();
        parent = body;
    }
    builder.begin_articulation();
    let ball = builder.add_body(sphere());
    let (xp, xc) = (
        Transform::from_translation(Vec3::new(1.0, 4.0, 0.0)),
        Transform::from_translation(Vec3::new(0.05, 0.3, 0.02)),
    );
    builder.add_joint_ball(BodyId::NONE, ball, xp, xc).unwrap();
    builder.begin_articulation();
    let free = builder.add_body(sphere());
    let xp = Transform::from_translation(Vec3::new(-1.0, 4.0, 0.0));
    builder
        .add_joint_free(BodyId::NONE, free, xp, Transform::IDENTITY)
        .unwrap();
    let model = builder.build().unwrap();
    let mut state = model.state().unwrap();
    let qd = state.joint_qd.host_mut().unwrap();
    for dof in 0..4 {
        qd[dof] = 2.0;
    }
    qd[4..7].copy_from_slice(&[6.0, -5.0, 9.0]);
    qd[7..13].copy_from_slice(&[0.4, 1.0, -0.3, 2.0, -1.5, 0.8]);
    state.joint_q.host_mut().unwrap()[..4].fill(0.3);
    eval_fk(&model, &mut state).unwrap();
    (model, state)
}

fn max_difference(a: &[Real], b: &[Real]) -> Real {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, |most, d| if d.is_nan() || d > most { d } else { most })
}

const CASES: [Case; 8] = [
    case(JointType::Revolute, 15, false),
    case(JointType::Ball, 15, false),
    case(JointType::Ball, 15, true),
    case(JointType::Free, 0, false),
    case(JointType::Distance, 15, false),
    case(JointType::D6, 0, false),
    case(JointType::D6, 15, false),
    case(JointType::D6, 15, true),
];

#[test]
fn limits_change_every_cpu_reference() {
    for case in CASES {
        let reference = run_cpu(case, true);
        let unlimited = run_cpu(case, false);
        let difference = max_difference(&reference, &unlimited);
        assert!(
            difference > 0.05,
            "{case:?}: limits stay inactive ({difference})"
        );
    }
    let open = run_cpu(CASES[1], true);
    let locked = run_cpu(CASES[2], true);
    assert!(
        max_difference(&open, &locked) > 0.05,
        "ball locks stay inactive"
    );
}

#[test]
fn max_difference_carries_nan() {
    assert!(max_difference(&[0.0, Real::NAN, 1.0], &[0.0, 0.0, 0.0]).is_nan());
    assert_eq!(max_difference(&[0.0, 3.0, 1.0], &[0.0, 1.0, 0.5]), 2.0);
}

fn matches_cpu(engine: &Engine, case: Case) {
    let reference = run_cpu(case, true);
    let gpu = run_gpu(engine, case);
    let difference = max_difference(&reference, &gpu);
    eprintln!("{case:?}: max |q_gpu - q_cpu| = {difference:.3e}");
    assert!(difference < 1e-3, "{case:?}: difference={difference}");
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn revolute_chain_matches_cpu() {
    let engine = Engine::new_gpu().unwrap();
    matches_cpu(&engine, case(JointType::Revolute, 15, false));
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn one_ball_among_revolutes_matches_cpu() {
    let engine = Engine::new_gpu().unwrap();
    matches_cpu(&engine, case(JointType::Ball, 15, false));
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn ball_with_two_locked_axes_selects_partial_locks_and_matches_cpu() {
    let engine = Engine::new_gpu().unwrap();
    matches_cpu(&engine, case(JointType::Ball, 15, true));
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn d6_joints_with_two_or_three_angular_stops_match_cpu() {
    let engine = Engine::new_gpu().unwrap();
    matches_cpu(&engine, case(JointType::D6, 0, false));
    matches_cpu(&engine, case(JointType::D6, 15, false));
    matches_cpu(&engine, case(JointType::D6, 15, true));
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn free_root_over_revolutes_matches_cpu() {
    let engine = Engine::new_gpu().unwrap();
    matches_cpu(&engine, case(JointType::Free, 0, false));
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn one_distance_joint_among_revolutes_matches_cpu() {
    let engine = Engine::new_gpu().unwrap();
    matches_cpu(&engine, case(JointType::Distance, 15, false));
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn lone_ball_and_free_roots_beside_a_chain_match_cpu() {
    let engine = Engine::new_gpu().unwrap();
    let (model, state) = lone_roots();
    assert_eq!(model.articulation_count, 3);
    let reference = step_cpu(&model, state.clone_host().unwrap());
    let gpu = step_gpu(&engine, model, state, "lone roots");
    let difference = max_difference(&reference, &gpu);
    eprintln!("lone roots: max |q_gpu - q_cpu| = {difference:.3e}");
    assert!(difference < 1e-3, "lone roots: difference={difference}");
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn kernel_rejects_a_model_that_gains_a_joint_kind_it_was_compiled_without() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let revolute = case(JointType::Revolute, 15, false);
    for gained in [JointType::Ball, JointType::Free] {
        let mut model = chain(revolute, true);
        let mut input = initial(&model, revolute);
        let mut output = input.clone_host().unwrap();
        let mut control = model.control();
        model.upload_to_device(device, queue).unwrap();
        input.upload_to_device(device, queue).unwrap();
        output.upload_to_device(device, queue).unwrap();
        control.upload_to_device(device, queue).unwrap();
        let mut kernel = molla_kernels::FeatherstoneKernel::new(device, queue, &model);
        model.joint_type.host_mut().unwrap()[LINKS - 1] = gained as u32;
        let error = kernel
            .dispatch(
                device,
                queue,
                &model,
                &input,
                &control,
                &Contacts::with_capacity(0),
                DT,
                false,
                &mut output,
                None,
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("compiled without"),
            "{gained:?}: {error}"
        );
    }
}
