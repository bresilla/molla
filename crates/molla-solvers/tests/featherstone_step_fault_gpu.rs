#![cfg(feature = "gpu")]
use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Real, SpatialInertia, SpatialVector, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder, State, eval_fk};
use molla_solvers::{FeatherstoneSolver, Solver};

#[path = "common/gpu_readback.rs"]
#[allow(dead_code)]
mod gpu_readback;

const DT: Real = 1.0 / 240.0;

fn pendulum() -> Model {
    let mut builder = ModelBuilder::new();
    let mut parent = BodyId::NONE;
    for link in 0..2 {
        let body = builder
            .add_body(BodyParams::new().with_spatial_inertia(SpatialInertia::sphere(1.0, 0.05)));
        let anchor = if link == 0 {
            Vec3::Y
        } else {
            Vec3::NEG_Y * 0.3
        };
        builder
            .add_joint_revolute(
                parent,
                body,
                Transform::from_translation(anchor),
                Transform::from_translation(Vec3::Y * 0.3),
                Vec3::Z,
            )
            .unwrap();
        parent = body;
    }
    builder.build().unwrap()
}

/// Sets body 0's external force in the device copy of `state`.
fn load(engine: &Engine, state: &mut State, force: Vec3) {
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    state.body_f.download(device, queue).unwrap();
    state.body_f.host_mut().unwrap()[0] = SpatialVector::new(force, Vec3::ZERO);
    state.body_f.upload(queue).unwrap();
}

#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn a_failed_gpu_step_is_reported_and_refused_until_reset() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let mut model = pendulum();
    let mut a = model.state().unwrap();
    a.joint_q.host_mut().unwrap()[0] = 0.4;
    eval_fk(&model, &mut a).unwrap();
    let mut b = a.clone_host().unwrap();
    let mut control = model.control();
    model.upload_to_device(device, queue).unwrap();
    a.upload_to_device(device, queue).unwrap();
    b.upload_to_device(device, queue).unwrap();
    control.upload_to_device(device, queue).unwrap();
    let contacts = Contacts::with_capacity(0);
    let mut solver = FeatherstoneSolver::new_gpu(&engine, &model).unwrap();
    let q = |state: &State| {
        gpu_readback::read::<f32>(&engine, state.joint_q.device_buffer().unwrap(), 2)
    };
    let status = |solver: &FeatherstoneSolver| {
        gpu_readback::read::<u32>(&engine, solver.gpu_status_buffer().unwrap(), 1)[0]
    };

    for _ in 0..4 {
        solver
            .step(&model, &a, &control, &contacts, DT, &mut b)
            .unwrap();
        assert!(q(&b).iter().all(|v| v.is_finite()));
        std::mem::swap(&mut a, &mut b);
    }
    assert_eq!(status(&solver), 0);

    load(&engine, &mut a, Vec3::splat(Real::NAN));
    solver
        .step(&model, &a, &control, &contacts, DT, &mut b)
        .unwrap();
    let frozen = q(&b);
    let error = solver
        .step(&model, &a, &control, &contacts, DT, &mut b)
        .unwrap_err()
        .to_string();
    assert!(error.contains("status 0x20"), "{error}");
    assert_eq!(status(&solver), 32);
    load(&engine, &mut a, Vec3::ZERO);
    for _ in 0..2 {
        assert!(
            solver
                .step(&model, &a, &control, &contacts, DT, &mut b)
                .is_err()
        );
    }
    assert_eq!(q(&b), frozen);

    solver.reset_gpu_status().unwrap();
    assert_eq!(status(&solver), 0);
    for _ in 0..4 {
        solver
            .step(&model, &a, &control, &contacts, DT, &mut b)
            .unwrap();
        let next = q(&b);
        assert!(next.iter().all(|v| v.is_finite()));
        assert_ne!(next, q(&a));
        std::mem::swap(&mut a, &mut b);
    }
    assert_eq!(status(&solver), 0);
}
