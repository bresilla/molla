//! Compensated coordinate steps against sums kept in higher precision.

use super::*;
use molla_compute::Engine;

const STEPS: usize = 84;
const DT: f32 = 0.0005;

const PROBE: &str = "
@compute @workgroup_size(1)
fn coordinate_probe(@builtin(global_invocation_id) id: vec3<u32>) {
    joint_q[id.x] = rate_coordinate_advance(id.x, id.x, joint_qd[id.x]);
}";

/// Start angles and rates: from rest, a large angle with a tiny step, and both signs.
fn cases() -> Vec<[f32; 2]> {
    let mut seed = 0x71468ac3u32;
    let mut mantissa = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f32::from_bits(0x3f800000 | (seed & 0x007fffff))
    };
    let mut cases = Vec::new();
    for angle in [0.0f32, 0.7, -3.1, 1e4, -1e5] {
        for scale in [1e-6f32, 1e-2, 1.0, 40.0] {
            for sign in [1.0f32, -1.0] {
                cases.push([angle, sign * scale * mantissa()]);
                cases.push([angle, sign * scale * mantissa()]);
            }
        }
    }
    cases
}

/// Coordinates and their low parts after `STEPS` steps of `source`.
fn advance(engine: &Engine, source: &str, cases: &[[f32; 2]]) -> Vec<f64> {
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let buffer = |bytes: &[u8], usage| {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytes);
        buffer
    };
    let storage = wgpu::BufferUsages::STORAGE;
    let column = |k: usize| cases.iter().map(|c| c[k]).collect::<Vec<_>>();
    let q = buffer(bytemuck::cast_slice(&column(0)), storage);
    let qd = buffer(bytemuck::cast_slice(&column(1)), storage);
    let low = buffer(&vec![0; cases.len() * 4], storage);
    let pairs = buffer(&vec![0; cases.len() * 8], storage);
    let uniforms = Uniforms {
        dt: DT,
        joint_count: cases.len() as u32,
        articulation_count: 1,
        rigorous_distance: 0,
        drift_only: 0,
        stable_motor_feedback: 0,
        external_scalar_bounds: 0,
        compensated_coordinates: 1,
        control_body_wrenches: 0,
        paired_rates: 0,
        stop_iterations: 16,
    };
    let params = buffer(bytemuck::bytes_of(&uniforms), wgpu::BufferUsages::UNIFORM);
    let uniform = wgpu::BindGroupLayoutEntry {
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        ..storage_entries(1, true)[0]
    };
    let sets: [Vec<(u32, &wgpu::Buffer)>; 5] = [
        vec![],
        vec![(6, &q), (7, &qd)],
        vec![],
        vec![(4, &low), (6, &pairs)],
        vec![(0, &params)],
    ];
    let layouts: Vec<_> = [
        vec![],
        state_entries(),
        vec![],
        storage_entries(8, false),
        vec![uniform],
    ]
    .into_iter()
    .zip(&sets)
    .map(|(mut entries, buffers)| {
        entries.retain(|entry| buffers.iter().any(|(binding, _)| *binding == entry.binding));
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        })
    })
    .collect();
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &layouts.iter().map(Some).collect::<Vec<_>>(),
        immediate_size: 0,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("coordinate product probe"),
        source: wgpu::ShaderSource::Wgsl(format!("{source}\n{PROBE}").into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("coordinate product probe"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("coordinate_probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let groups: Vec<_> = sets
        .iter()
        .zip(&layouts)
        .map(|(buffers, layout)| {
            let entries: Vec<_> = buffers
                .iter()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries: &entries,
            })
        })
        .collect();
    let mut encoder = device.create_command_encoder(&Default::default());
    for _ in 0..STEPS {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        for (i, group) in groups.iter().enumerate() {
            pass.set_bind_group(i as u32, group, &[]);
        }
        pass.dispatch_workgroups(cases.len() as u32, 1, 1);
    }
    queue.submit([encoder.finish()]);
    rounding_tests::words(device, queue, &q)
        .into_iter()
        .zip(rounding_tests::words(device, queue, &low))
        .map(|(high, low)| f64::from(f32::from_bits(high)) + f64::from(f32::from_bits(low)))
        .collect()
}

fn follow_exact_products(native: bool) {
    let features = if native {
        wgpu::Features::SHADER_F64
    } else {
        wgpu::Features::empty()
    };
    let engine = Engine::new_gpu_with_features(features).unwrap();
    assert!(!engine.adapter_info().unwrap().is_software);
    let mut source = program_source(6, 1, false, JointShape::FULL);
    if native {
        source = native_sum_test_source(&source, false, FeatherstonePasses::GenericOnly);
    }
    let cases = cases();
    let mut worst = 0.0f64;
    for (&[angle, rate], actual) in cases.iter().zip(advance(&engine, &source, &cases)) {
        let step = f64::from(rate) * f64::from(DT);
        let expected = f64::from(angle) + STEPS as f64 * step;
        // Each step may round the low part once, at 2^-48 of the largest angle on the way.
        let allowed = STEPS as f64 * 2f64.powi(-47) * expected.abs().max(f64::from(angle).abs());
        let error = (actual - expected).abs();
        worst = worst.max(error / allowed);
        assert!(
            error <= allowed,
            "angle {angle} rate {rate}: {actual} instead of {expected}, error {error:e} above {allowed:e}"
        );
    }
    println!(
        "native={native}: {} cases over {STEPS} steps, worst error {worst:.3} of the allowed",
        cases.len()
    );
}

#[test]
#[ignore = "requires GPU"]
fn barrier_coordinate_steps_follow_exact_products() {
    follow_exact_products(false);
}

#[test]
#[ignore = "requires GPU f64"]
fn native_coordinate_steps_follow_exact_products() {
    follow_exact_products(true);
}
