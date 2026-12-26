use super::create_concurrently;
use super::rounding_tests::words;
use molla_compute::Engine;

const SOURCE: &str = "
@group(0) @binding(0) var<storage, read_write> out: array<u32, 8>;
@compute @workgroup_size(1) fn e0() { out[0] = 10u; }
@compute @workgroup_size(1) fn e1() { out[1] = 11u; }
@compute @workgroup_size(1) fn e2() { out[2] = 12u; }
@compute @workgroup_size(1) fn e3() { out[3] = 13u; }
@compute @workgroup_size(1) fn e4() { out[4] = 14u; }
@compute @workgroup_size(1) fn e5() { out[5] = 15u; }
@compute @workgroup_size(1) fn e6() { out[6] = 16u; }
@compute @workgroup_size(1) fn e7() { out[7] = 17u; }
";

fn build(
    device: &wgpu::Device,
    entries: &[String],
) -> (Vec<wgpu::ComputePipeline>, wgpu::BindGroupLayout) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("concurrent creation"),
        source: wgpu::ShaderSource::Wgsl(SOURCE.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let create = |entry: &String| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("concurrent creation"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    (create_concurrently(device, entries, &create), layout)
}

#[test]
#[ignore = "requires a real GPU"]
fn concurrent_creation_keeps_entry_order_and_reports_errors_to_the_caller() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let entries: Vec<String> = (0..8).rev().map(|k| format!("e{k}")).collect();
    let (pipelines, layout) = engine
        .checked_gpu_setup(|device| Ok(build(device, &entries)))
        .unwrap();
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 32,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    for (slot, pipeline) in pipelines.iter().enumerate() {
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit([encoder.finish()]);
        let written: Vec<_> = words(device, queue, &out)
            .into_iter()
            .filter(|&w| w != 0)
            .collect();
        assert_eq!(written.len(), slot + 1);
        assert!(
            written.contains(&(17 - slot as u32)),
            "slot {slot} ran {written:?}"
        );
    }
    let broken: Vec<String> = ["e0", "e1", "missing", "e3"].map(String::from).into();
    let error = engine
        .checked_gpu_setup(|device| Ok(build(device, &broken)))
        .expect_err("a missing entry point reaches the caller's error scopes");
    assert!(error.to_string().contains("GPU resource setup"), "{error}");
}
