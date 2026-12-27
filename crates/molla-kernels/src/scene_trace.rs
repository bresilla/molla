//! Closest-hit traversal over a refitted instance hierarchy and shared mesh atlas.

use molla_core::{Error, Result};
use wgpu::util::DeviceExt;

pub struct SceneTraceKernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::BindGroupLayout,
}

pub struct SceneTraceBindings {
    buffers: [wgpu::Buffer; 13],
    groups: [wgpu::BindGroup; 2],
    parameters: [u32; 8],
}

impl SceneTraceBindings {
    pub fn matches(&self, buffers: [&wgpu::Buffer; 13], parameters: [u32; 8]) -> bool {
        self.parameters == parameters && self.buffers.iter().zip(buffers).all(|(a, b)| a == b)
    }
}

impl SceneTraceKernel {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        if device.limits().max_storage_buffers_per_shader_stage < 13 {
            return Err(Error::Gpu(
                "scene trace requires thirteen storage bindings".into(),
            ));
        }
        let entries = std::array::from_fn::<_, 13, _>(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: i < 8 || i == 12,
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::scene trace"),
            entries: &entries,
        });
        let params = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::scene trace params"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::scene trace"),
            bind_group_layouts: &[Some(&layout), Some(&params)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::scene trace"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}\n{}",
                    molla_geometry::MeshBvhRaycastKernel::TRIANGLE_SHADER,
                    include_str!("../shaders/ray_shapes.wgsl"),
                    include_str!("../shaders/scene_trace.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("molla::scene trace"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("trace"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            pipeline,
            layout,
            params,
        })
    }

    /// Parameters are immutable: ray count, range bits, root, plane offset/count, view mask,
    /// whether to count the work in place of hits, and
    /// padding. Buffers end with the per-shape sensor masks.
    /// Topology records are [left, right, shape, escape]; leaf children and terminal escapes are u32::MAX.
    /// Mesh node word seven contains its mesh-local escape index.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        buffers: [&wgpu::Buffer; 13],
        parameters: [u32; 8],
    ) -> SceneTraceBindings {
        let entries = std::array::from_fn::<_, 13, _>(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buffers[i].as_entire_binding(),
        });
        let uniform = molla_core::gpu_buffer_init!(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("molla::scene trace immutable params"),
                contents: bytemuck::cast_slice(&parameters),
                usage: wgpu::BufferUsages::UNIFORM,
            }
        );
        SceneTraceBindings {
            buffers: buffers.map(Clone::clone),
            parameters,
            groups: [
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("molla::scene trace buffers"),
                    layout: &self.layout,
                    entries: &entries,
                }),
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("molla::scene trace params"),
                    layout: &self.params,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    }],
                }),
            ],
        }
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, bindings: &SceneTraceBindings) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::scene trace"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bindings.groups[0], &[]);
        pass.set_bind_group(1, &bindings.groups[1], &[]);
        pass.dispatch_workgroups(bindings.parameters[0].div_ceil(64), 1, 1);
    }
}

/// Tight and loose pixel boxes of labelled shapes over one traced camera frame.
pub struct SceneFootprintKernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::BindGroupLayout,
}

pub struct SceneFootprintBindings {
    buffers: [wgpu::Buffer; 12],
    groups: [wgpu::BindGroup; 2],
    parameters: [u32; 12],
}

impl SceneFootprintBindings {
    pub fn matches(&self, buffers: [&wgpu::Buffer; 12], parameters: [u32; 12]) -> bool {
        self.parameters == parameters && self.buffers.iter().zip(buffers).all(|(a, b)| a == b)
    }
}

const FOOTPRINT_BINDINGS: [(u32, bool); 12] = [
    (0, true),
    (1, true),
    (2, true),
    (3, true),
    (4, true),
    (5, true),
    (6, true),
    (7, true),
    (9, false),
    (12, true),
    (13, true),
    (14, false),
];

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl SceneFootprintKernel {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        if device.limits().max_storage_buffers_per_shader_stage < 12 {
            return Err(Error::Gpu(
                "scene footprints require twelve storage bindings".into(),
            ));
        }
        let entries = FOOTPRINT_BINDINGS.map(|(binding, read_only)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::scene footprint"),
            entries: &entries,
        });
        let params = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::scene footprint params"),
            entries: &[uniform_entry(0), uniform_entry(1)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::scene footprint"),
            bind_group_layouts: &[Some(&layout), Some(&params)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::scene footprint"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}\n{}",
                    molla_geometry::MeshBvhRaycastKernel::TRIANGLE_SHADER,
                    include_str!("../shaders/ray_shapes.wgsl"),
                    include_str!("../shaders/scene_trace.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("molla::scene footprint"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("footprint"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            pipeline,
            layout,
            params,
        })
    }

    /// Buffers: shapes, meshes, topology, lower and upper bounds, body poses, ray origins and
    /// directions, nearest hit shapes, sensor masks, the label of every shape id (u32::MAX
    /// unlabelled) and the box words. Parameters: the eight scene trace parameters, then image
    /// width, height, label count and label map length.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        buffers: [&wgpu::Buffer; 12],
        parameters: [u32; 12],
    ) -> SceneFootprintBindings {
        let entries: Vec<_> = FOOTPRINT_BINDINGS
            .iter()
            .zip(buffers)
            .map(|(&(binding, _), buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let uniform = |label, words: &[u32]| {
            molla_core::gpu_buffer_init!(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(words),
                    usage: wgpu::BufferUsages::UNIFORM,
                }
            )
        };
        let trace = uniform("molla::scene footprint trace params", &parameters[..8]);
        let frame = uniform("molla::scene footprint frame", &parameters[8..]);
        SceneFootprintBindings {
            buffers: buffers.map(Clone::clone),
            parameters,
            groups: [
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("molla::scene footprint buffers"),
                    layout: &self.layout,
                    entries: &entries,
                }),
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("molla::scene footprint params"),
                    layout: &self.params,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: trace.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: frame.as_entire_binding(),
                        },
                    ],
                }),
            ],
        }
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, bindings: &SceneFootprintBindings) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::scene footprint"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bindings.groups[0], &[]);
        pass.set_bind_group(1, &bindings.groups[1], &[]);
        pass.dispatch_workgroups(bindings.parameters[0].div_ceil(64), 1, 1);
    }
}
