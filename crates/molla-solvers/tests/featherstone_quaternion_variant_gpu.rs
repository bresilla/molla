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
const SPECIAL: usize = 15;
const STEPS: usize = 40;
const DT: Real = 1.0 / 240.0;

/// A 32-link revolute chain whose link 15 may be a limited ball or distance joint instead.
fn chain(special: JointType, limited: bool) -> Model {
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
        let kind = if link == SPECIAL {
            special
        } else {
            JointType::Revolute
        };
        let (joint, lower, upper) = match kind {
            JointType::Ball => (
                builder.add_joint_ball(parent, body, xp, xc).unwrap(),
                vec![-0.2, -0.15, -0.25],
                vec![0.2, 0.15, 0.25],
            ),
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

fn initial(model: &Model, special: JointType) -> State {
    let mut state = model.state().unwrap();
    let offsets = model.joint_dof_offset.host().unwrap().to_vec();
    let coords = model.joint_coord_offset.host().unwrap().to_vec();
    for link in 0..LINKS {
        let (coord, dof) = (coords[link] as usize, offsets[link] as usize);
        match (link == SPECIAL, special) {
            (true, JointType::Ball) => {
                state.joint_qd.host_mut().unwrap()[dof..dof + 3].copy_from_slice(&[6.0, -5.0, 9.0])
            }
            (true, JointType::Distance) => {
                state.joint_q.host_mut().unwrap()[coord] = 0.06;
                state.joint_qd.host_mut().unwrap()[dof] = 1.0;
            }
            _ => {
                state.joint_q.host_mut().unwrap()[coord] = 0.3;
                state.joint_qd.host_mut().unwrap()[dof] = 2.0;
            }
        }
    }
    eval_fk(model, &mut state).unwrap();
    state
}

fn run_cpu(special: JointType, limited: bool) -> Vec<Real> {
    let model = chain(special, limited);
    let mut state = initial(&model, special);
    let mut next = state.clone_host().unwrap();
    let (control, contacts) = (model.control(), Contacts::with_capacity(0));
    let mut solver = FeatherstoneSolver::new_cpu();
    for _ in 0..STEPS {
        solver
            .step(&model, &state, &control, &contacts, DT, &mut next)
            .unwrap();
        std::mem::swap(&mut state, &mut next);
    }
    state.joint_q.host().unwrap().to_vec()
}

fn run_gpu(engine: &Engine, special: JointType) -> Vec<Real> {
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let mut model = chain(special, true);
    let mut state = initial(&model, special);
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
        assert_eq!(status, 0, "{special:?} step={step}");
        std::mem::swap(&mut state, &mut next);
    }
    state.joint_q.download(device, queue).unwrap();
    state.joint_q.host().unwrap().to_vec()
}

fn max_difference(a: &[Real], b: &[Real]) -> Real {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, Real::max)
}

fn matches_cpu(engine: &Engine, special: JointType) {
    let reference = run_cpu(special, true);
    let unlimited = run_cpu(special, false);
    assert!(
        max_difference(&reference, &unlimited) > 0.05,
        "{special:?}: limits stay inactive"
    );
    let gpu = run_gpu(engine, special);
    let difference = max_difference(&reference, &gpu);
    eprintln!("{special:?} at link {SPECIAL}: max |q_gpu - q_cpu| = {difference:.3e}");
    assert!(difference < 1e-3, "{special:?}: difference={difference}");
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn revolute_chain_and_one_ball_among_revolutes_match_cpu() {
    let engine = Engine::new_gpu().unwrap();
    matches_cpu(&engine, JointType::Revolute);
    matches_cpu(&engine, JointType::Ball);
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn one_distance_joint_among_revolutes_matches_cpu() {
    let engine = Engine::new_gpu().unwrap();
    matches_cpu(&engine, JointType::Distance);
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn revolute_kernel_rejects_a_model_that_gains_a_ball_joint() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let mut model = chain(JointType::Revolute, true);
    let mut input = initial(&model, JointType::Revolute);
    let mut output = input.clone_host().unwrap();
    let mut control = model.control();
    model.upload_to_device(device, queue).unwrap();
    input.upload_to_device(device, queue).unwrap();
    output.upload_to_device(device, queue).unwrap();
    control.upload_to_device(device, queue).unwrap();
    let mut kernel = molla_kernels::FeatherstoneKernel::new(device, queue, &model);
    model.joint_type.host_mut().unwrap()[LINKS - 1] = JointType::Ball as u32;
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
        error.to_string().contains("quaternion-joint kernel"),
        "{error}"
    );
}
