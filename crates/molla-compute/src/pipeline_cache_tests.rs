use crate::{AdapterInfo, Engine};

#[test]
fn compiler_cache_api_is_inert_without_the_feature() {
    let mut engine = Engine::new_cpu();
    // SAFETY: no bytes are supplied.
    assert!(!unsafe { engine.load_pipeline_cache(None) }.unwrap());
    // SAFETY: arbitrary bytes are never read without a device that has the feature.
    assert!(!unsafe { engine.load_pipeline_cache(Some(&[1, 2, 3])) }.unwrap());
    assert!(engine.pipeline_cache().is_none());
    assert!(engine.pipeline_cache_data().unwrap().is_empty());
    engine.disable_pipeline_cache();
    assert!(engine.pipeline_cache_data().unwrap().is_empty());
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Engine>();
}

#[test]
fn adapter_cache_key_is_file_name_safe_and_driver_specific() {
    let info = AdapterInfo {
        vendor: 0x10de,
        name: "NVIDIA GeForce RTX 4090".into(),
        backend: "Vulkan".into(),
        is_software: false,
        driver: "NVIDIA".into(),
        driver_info: "580.95.05".into(),
    };
    assert_eq!(
        info.cache_key(),
        "Vulkan-10de-NVIDIA_GeForce_RTX_4090-580.95.05"
    );
    let mut other = info.clone();
    other.driver_info = "590.1 /beta".into();
    assert_eq!(
        other.cache_key(),
        "Vulkan-10de-NVIDIA_GeForce_RTX_4090-590.1__beta"
    );
}

fn dispatch(engine: &Engine, factor: u32, addend: u32) -> Vec<u32> {
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("compiler-cache output contract"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "override factor: u32 = 1u;
            @group(0) @binding(0) var<storage, read_write> output: array<u32>;
            @compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
                if id.x < arrayLength(&output) {{ output[id.x] = factor * id.x + {addend}u; }}
            }}"
            )
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("compiler-cache output contract"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &[("factor", f64::from(factor))],
            ..Default::default()
        },
        cache: engine.pipeline_cache(),
    });
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 68,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 68,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(3, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&buffer, 0, &readback, 0, 68);
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let view = readback
        .slice(..)
        .get_mapped_range()
        .expect("mapped GPU buffer range");
    let words = view
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    drop(view);
    readback.unmap();
    words
}

#[test]
#[ignore = "requires real GPU with PIPELINE_CACHE"]
fn pipeline_cache_data_preserves_outputs_variants_and_device_lifecycle() {
    let mut first = Engine::new_gpu().unwrap();
    assert!(!first.adapter_info().unwrap().is_software);
    assert!(first.pipeline_cache().is_none());
    assert!(first.pipeline_cache_data().unwrap().is_empty());
    let expected = dispatch(&first, 7, 13);
    assert_eq!(expected, (0..17).map(|i| 7 * i + 13).collect::<Vec<_>>());
    // SAFETY: no bytes are supplied.
    assert!(unsafe { first.load_pipeline_cache(None) }.unwrap());
    assert_eq!(dispatch(&first, 7, 13), expected);
    let saved = first.pipeline_cache_data().unwrap();
    assert!(!saved.is_empty());
    first.clear_gpu_program_cache();
    assert!(first.pipeline_cache().is_some());
    first.destroy_device().unwrap();
    assert!(first.pipeline_cache_data().is_err());
    // SAFETY: the bytes come from pipeline_cache_data above.
    assert!(unsafe { first.load_pipeline_cache(Some(&saved)) }.is_err());
    drop(first);

    let mut second = Engine::new_gpu().unwrap();
    // SAFETY: the bytes come from pipeline_cache_data above.
    assert!(unsafe { second.load_pipeline_cache(Some(&saved)) }.unwrap());
    assert_eq!(dispatch(&second, 7, 13), expected);
    assert_eq!(
        dispatch(&second, 19, 13),
        (0..17).map(|i| 19 * i + 13).collect::<Vec<_>>()
    );
    assert_eq!(
        dispatch(&second, 7, 29),
        (0..17).map(|i| 7 * i + 29).collect::<Vec<_>>()
    );
    let renewed = second.pipeline_cache_data().unwrap();
    second.disable_pipeline_cache();
    assert!(second.pipeline_cache().is_none());
    assert!(second.pipeline_cache_data().unwrap().is_empty());
    assert_eq!(dispatch(&second, 7, 13), expected);
    // SAFETY: the bytes come from pipeline_cache_data above.
    assert!(unsafe { second.load_pipeline_cache(Some(&renewed)) }.unwrap());
    assert_eq!(dispatch(&second, 7, 13), expected);
    eprintln!(
        "compiler cache data bytes={}, renewed={}; outputs exact",
        saved.len(),
        renewed.len()
    );
}
