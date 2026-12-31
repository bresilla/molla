#![cfg(feature = "gpu")]
//! Wheel angles of the full Featherstone kernel against the exact sum of rate times step.

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, ModelBuilder};
use molla_solvers::{FeatherstoneSolver, Solver};

#[path = "common/gpu_readback.rs"]
mod gpu_readback;

const WHEELS: usize = 12;
const STEPS: usize = 7;
const DT: f64 = 0.0005;

#[test]
#[ignore = "requires a hardware GPU"]
fn compensated_wheel_angles_follow_exact_products() {
    let engine = Engine::new_gpu().unwrap();
    assert!(!engine.adapter_info().unwrap().is_software);
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let mut builder = ModelBuilder::new();
    builder.set_world_gravity(WorldId(0), Vec3::ZERO);
    for _ in 0..WHEELS {
        builder.begin_articulation();
        let wheel = builder.add_body(
            BodyParams::new()
                .with_mass(35.0)
                .with_inertia(Mat3::IDENTITY * 3.0),
        );
        builder
            .add_joint_revolute(
                BodyId::NONE,
                wheel,
                Transform::IDENTITY,
                Transform::IDENTITY,
                Vec3::Z,
            )
            .unwrap();
    }
    let mut model = builder.build().unwrap();
    let mut source = model.state().unwrap();
    let mut control = model.control();
    for i in 0..WHEELS {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        source.joint_q.host_mut().unwrap()[i] = [0.0, 0.7, 1e3][i % 3];
        source.joint_qd.host_mut().unwrap()[i] = sign * 0.0137 * (i + 1) as f64;
        control.joint_force.host_mut().unwrap()[i] = 2.3 * sign * (i + 1) as f64;
    }
    molla_sim::eval_fk(&model, &mut source).unwrap();
    model.upload_to_device(device, queue).unwrap();
    control.upload_to_device(device, queue).unwrap();
    let mut states = [source.clone_host().unwrap(), source.clone_host().unwrap()];
    for state in &mut states {
        state.upload_to_device(device, queue).unwrap();
    }
    let mut solver = FeatherstoneSolver::new_gpu(&engine, &model).unwrap();
    solver
        .prepare_gpu_coordinate_compensation(&states.each_ref())
        .unwrap();
    for state in &states {
        solver.seed_gpu_coordinate_compensation(state).unwrap();
    }
    let read = |buffer: &wgpu::Buffer| gpu_readback::read::<f32>(&engine, buffer, WHEELS);
    let angles = |solver: &FeatherstoneSolver, state: &molla_sim::State| -> Vec<[f64; 2]> {
        let high = read(state.joint_q.device_buffer_current().unwrap());
        let low = read(solver.gpu_coordinate_compensation_buffer(state).unwrap());
        high.iter()
            .zip(&low)
            .map(|(&h, &l)| [f64::from(h), f64::from(l)])
            .collect()
    };
    let mut before = angles(&solver, &states[0]);
    let mut worst = 0.0f64;
    for step in 0..STEPS {
        let [a, b] = &mut states;
        let (input, output) = if step % 2 == 0 { (a, b) } else { (b, a) };
        solver
            .step(
                &model,
                input,
                &control,
                &Contacts::with_capacity(0),
                DT,
                output,
            )
            .unwrap();
        let after = angles(&solver, output);
        let rates = read(output.joint_qd.device_buffer_current().unwrap());
        for wheel in 0..WHEELS {
            let product = f64::from(rates[wheel]) * f64::from(DT as f32);
            let moved = (after[wheel][0] - before[wheel][0]) + (after[wheel][1] - before[wheel][1]);
            let allowed = 2f64.powi(-46) * after[wheel][0].abs().max(before[wheel][0].abs());
            let error = (moved - product).abs();
            worst = worst.max(error / allowed);
            assert!(
                error <= allowed,
                "step {step} wheel {wheel}: moved {moved:e} instead of {product:e}, error {error:e} above {allowed:e}"
            );
        }
        before = after;
    }
    println!(
        "{} wheel updates, worst error {worst:.3} of the allowed",
        WHEELS * STEPS
    );
}
