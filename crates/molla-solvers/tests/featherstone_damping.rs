//! Global body damping on a free spinning body under the articulated and
//! semi-implicit solvers.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder};
#[cfg(feature = "gpu")]
use molla_solvers::Integrator;
use molla_solvers::{FeatherstoneSolver, SemiImplicitSolver, Solver};

const H: Real = 1.0 / 240.0;

fn spinning_body(linear: Real, angular: Real) -> Model {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    b.set_linear_damping(linear);
    b.set_angular_damping(angular);
    let body = b.add_body(
        BodyParams::new()
            .with_mass(2.0)
            .with_inertia(Mat3::IDENTITY * 0.1),
    );
    b.add_joint_free(BodyId::NONE, body, Transform::IDENTITY, Transform::IDENTITY)
        .unwrap();
    b.build().unwrap()
}

/// Body velocity after each of `steps` steps of `solver`.
fn history(
    solver: &mut dyn Solver,
    model: &Model,
    start: SpatialVector,
    steps: usize,
) -> Vec<SpatialVector> {
    let mut state = model.state().unwrap();
    state.joint_qd.host_mut().unwrap()[..3].copy_from_slice(&start.linear.to_array());
    state.joint_qd.host_mut().unwrap()[3..6].copy_from_slice(&start.angular.to_array());
    state.body_qd.host_mut().unwrap()[0] = start;
    let mut next = state.clone_host().unwrap();
    let control = model.control();
    let contacts = Contacts::with_capacity(0);
    (0..steps)
        .map(|_| {
            solver
                .step(model, &state, &control, &contacts, H, &mut next)
                .unwrap();
            std::mem::swap(&mut state, &mut next);
            state.body_qd.host().unwrap()[0]
        })
        .collect()
}

#[test]
fn global_damping_decays_a_free_spin_on_both_solvers() {
    let start = SpatialVector::new(Vec3::new(1.0, -0.5, 0.25), Vec3::new(0.0, 0.0, 3.0));
    let steps = (1.0 / H).round() as usize;
    let model = spinning_body(0.5, 2.0);
    let articulated = history(&mut FeatherstoneSolver::new_cpu(), &model, start, steps);
    for (n, velocity) in articulated.iter().enumerate() {
        let spin = start.angular / (1.0 + 2.0 * H).powi(n as i32 + 1);
        let drift = start.linear / (1.0 + 0.5 * H).powi(n as i32 + 1);
        assert!(
            (velocity.angular - spin).length() < 1e-12 * spin.length(),
            "step {n}: {velocity:?}"
        );
        assert!(
            (velocity.linear - drift).length() < 1e-12 * drift.length(),
            "step {n}: {velocity:?}"
        );
    }
    let semi = history(
        &mut SemiImplicitSolver::new_cpu(),
        &spinning_body(0.0, 2.0),
        start,
        steps,
    );
    let exact = start.angular.z * (-2.0_f64).exp();
    for spin in [articulated[steps - 1].angular.z, semi[steps - 1].angular.z] {
        assert!((spin / exact - 1.0).abs() < 0.01, "spin {spin} vs {exact}");
    }
}

#[test]
fn global_damping_must_be_finite_and_nonnegative() {
    let control_contacts = Contacts::with_capacity(0);
    for (linear, angular) in [(-1.0, 0.0), (0.0, Real::NAN)] {
        let model = spinning_body(linear, angular);
        let state = model.state().unwrap();
        let mut next = state.clone_host().unwrap();
        assert!(
            FeatherstoneSolver::new_cpu()
                .step(
                    &model,
                    &state,
                    &model.control(),
                    &control_contacts,
                    H,
                    &mut next
                )
                .is_err()
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn gpu_featherstone_rejects_global_damping_and_rk4() {
    let engine = molla_compute::Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    for (damping, integrator, refusal) in [
        (0.0, Integrator::Euler, None),
        (0.5, Integrator::Euler, Some("global body damping")),
        (0.0, Integrator::Rk4, Some("Euler only")),
    ] {
        let mut model = spinning_body(0.0, damping);
        model.upload_to_device(device, queue).unwrap();
        let mut state = model.state().unwrap();
        state.upload_to_device(device, queue).unwrap();
        let mut next = model.state().unwrap();
        next.upload_to_device(device, queue).unwrap();
        let mut control = model.control();
        control.upload_to_device(device, queue).unwrap();
        let mut solver = FeatherstoneSolver::new_gpu(&engine, &model)
            .unwrap()
            .with_integrator(integrator);
        let result = solver.step(
            &model,
            &state,
            &control,
            &Contacts::with_capacity(0),
            H,
            &mut next,
        );
        match refusal {
            None => result.unwrap(),
            Some(reason) => assert!(result.unwrap_err().to_string().contains(reason)),
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a real GPU through make test-gpu"]
fn gpu_rigid_world_rejects_rk4() {
    use molla_sim::runtime::{BodyDesc, RigidScene};
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    let mut scene = RigidScene::new().unwrap();
    scene.insert_body(BodyDesc::default()).unwrap();
    let mut world = molla_solvers::rigid_world::RigidWorld::from_scene_gpu(scene, engine).unwrap();
    world.step(H).unwrap();
    world.solver.integrator = Integrator::Rk4;
    let error = world.step(H).unwrap_err().to_string();
    assert!(error.contains("RK4"), "{error}");
}
