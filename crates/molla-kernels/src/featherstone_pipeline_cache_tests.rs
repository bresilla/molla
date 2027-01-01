use super::*;
use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Mat3, SpatialVector, Transform, Vec3};
use molla_sim::{BodyParams, ModelBuilder};
use std::time::Instant;

fn run(engine: &Engine, label: &str) -> (Vec<Vec<u32>>, f64) {
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut builder = ModelBuilder::new();
    let body = builder.add_body(
        BodyParams::new()
            .with_mass(2.0)
            .with_inertia(Mat3::IDENTITY),
    );
    builder
        .add_joint_free(BodyId::NONE, body, Transform::IDENTITY, Transform::IDENTITY)
        .unwrap();
    let mut model = builder.build().unwrap();
    let mut input = State::for_model(&model).unwrap();
    input.joint_qd.host_mut().unwrap()[0] = 0.25;
    input.body_qd.host_mut().unwrap()[0] = SpatialVector::linear(Vec3::X * 0.25);
    let mut output = input.clone_host().unwrap();
    let mut control = Control::for_model(&model);
    model.upload_to_device(device, queue).unwrap();
    input.upload_to_device(device, queue).unwrap();
    output.upload_to_device(device, queue).unwrap();
    control.upload_to_device(device, queue).unwrap();
    let started = Instant::now();
    let mut kernel = FeatherstoneKernel::new_cached(engine, &model).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    eprintln!("compiler cache {label}: one-joint full-program construction {seconds:.6}s");
    let reused = FeatherstoneKernel::new_cached(engine, &model).unwrap();
    assert_eq!(kernel.pipeline, reused.pipeline);
    assert_ne!(kernel.velocity_delta, reused.velocity_delta);
    let initial =
        rounding_tests::words(device, queue, input.body_q.device_buffer_current().unwrap());
    let mut result = Vec::new();
    for _ in 0..4 {
        kernel
            .dispatch(
                device,
                queue,
                &model,
                &input,
                &control,
                &Contacts::with_capacity(0),
                0.001,
                true,
                &mut output,
                None,
            )
            .unwrap();
        assert_eq!(
            rounding_tests::words(device, queue, kernel.status_buffer()),
            [0]
        );
        for buffer in [
            output.body_q.device_buffer_current().unwrap(),
            output.body_qd.device_buffer_current().unwrap(),
            output.joint_q.device_buffer_current().unwrap(),
            output.joint_qd.device_buffer_current().unwrap(),
        ] {
            let words = rounding_tests::words(device, queue, buffer);
            assert!(words.iter().all(|&word| f32::from_bits(word).is_finite()));
            result.push(words);
        }
        std::mem::swap(&mut input, &mut output);
    }
    assert_ne!(result[0], initial);
    (result, seconds)
}

#[test]
#[ignore = "requires real GPU with PIPELINE_CACHE; two cold one-joint builds with the driver disk cache off"]
fn compiler_cache_bytes_rebuild_featherstone_in_a_tenth_of_cold_time() {
    // SAFETY: set before the first driver load while no other test thread reads the environment.
    unsafe { std::env::set_var("__GL_SHADER_DISK_CACHE", "0") };
    let mut engine = Engine::new_gpu().unwrap();
    assert!(!engine.adapter_info().unwrap().is_software);
    // SAFETY: no bytes are supplied.
    assert!(unsafe { engine.load_pipeline_cache(None) }.unwrap());
    let (cold, cold_seconds) = run(&engine, "empty");
    let data = engine.pipeline_cache_data().unwrap();
    assert!(!data.is_empty());
    engine.destroy_device().unwrap();
    drop(engine);
    let mut engine = Engine::new_gpu().unwrap();
    // SAFETY: the bytes come from pipeline_cache_data above.
    assert!(unsafe { engine.load_pipeline_cache(Some(&data)) }.unwrap());
    let (warm, warm_seconds) = run(&engine, "restored");
    assert_eq!(warm, cold);
    assert!(
        warm_seconds < 0.1 * cold_seconds,
        "restored build {warm_seconds:.3} s against cold {cold_seconds:.3} s"
    );
    engine.clear_gpu_program_cache();
    engine.disable_pipeline_cache();
    let (uncached, uncached_seconds) = run(&engine, "disabled");
    assert_eq!(uncached, cold);
    assert!(
        uncached_seconds > 0.5 * cold_seconds,
        "uncached build {uncached_seconds:.3} s against cold {cold_seconds:.3} s"
    );
    eprintln!(
        "cache bytes {}, cold {cold_seconds:.3} s, restored {warm_seconds:.3} s, uncached {uncached_seconds:.3} s; {} state words exact",
        data.len(),
        cold.iter().map(Vec::len).sum::<usize>()
    );
}
