//! Rust dispatch wrapper for `shaders/contact_aggregate.wgsl` —
//! the GPU contact-summary kernel.

use crate::sensor_bindings::SensorBindings;

/// Retained contact/CSR/force/output bindings and one parameter buffer.
pub struct ContactAggregateBindings(SensorBindings<14, 2>);

impl ContactAggregateBindings {
    pub fn matches(&self, buffers: [&wgpu::Buffer; 14]) -> bool {
        self.0.matches(buffers)
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    body_count: u32,
    has_forces: u32,
    _pad1: u32,
    _pad2: u32,
}

const WORKGROUP_SIZE: u32 = 64;

pub struct ContactAggregateKernel {
    pipeline: wgpu::ComputePipeline,
    layout_contacts: wgpu::BindGroupLayout,
    layout_out: wgpu::BindGroupLayout,
    layout_uniforms: wgpu::BindGroupLayout,
}

impl ContactAggregateKernel {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::contact_aggregate"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/contact_aggregate.wgsl").into(),
            ),
        });

        let layout_contacts = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::contact_aggregate contacts"),
            entries: &storage_entries(8, true),
        });
        let layout_out = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::contact_aggregate out"),
            entries: &storage_entries(6, false),
        });
        let layout_uniforms = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::contact_aggregate uniforms"),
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
            label: Some("molla::contact_aggregate layout"),
            bind_group_layouts: &[
                Some(&layout_contacts),
                Some(&layout_out),
                Some(&layout_uniforms),
            ],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("molla::contact_aggregate::aggregate_contacts"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("aggregate_contacts"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            pipeline,
            layout_contacts,
            layout_out,
            layout_uniforms,
        }
    }

    /// Buffer order: a/b indices, normals, depths, points, CSR offsets/indices,
    /// per-contact forces on side b, then output counts/depths/normals/centroids/
    /// net forces/pressing normal forces. All belong to `device`.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        buffers: [&wgpu::Buffer; 14],
    ) -> ContactAggregateBindings {
        ContactAggregateBindings(SensorBindings::new(
            device,
            buffers,
            [(&self.layout_contacts, 0..8), (&self.layout_out, 8..14)],
            &self.layout_uniforms,
            "molla::contact_aggregate prepared",
        ))
    }

    /// Encode without submitting. Submit before rewriting these bindings' parameters;
    /// use separate bindings for differing parameters in the same pending batch.
    /// The caller validates active lengths/CSR and marks outputs device-authoritative.
    /// With `has_forces` false the force binding is not read and force outputs are zero.
    pub fn encode_prepared(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &ContactAggregateBindings,
        body_count: u32,
        has_forces: bool,
    ) {
        if body_count == 0 {
            return;
        }
        let uniforms = Uniforms {
            body_count,
            has_forces: u32::from(has_forces),
            _pad1: 0,
            _pad2: 0,
        };
        bindings.0.encode(
            queue,
            encoder,
            &self.pipeline,
            bytemuck::cast_ref(&uniforms),
            body_count.div_ceil(WORKGROUP_SIZE),
        );
    }
}

fn storage_entries(count: u32, read_only: bool) -> Vec<wgpu::BindGroupLayoutEntry> {
    (0..count)
        .map(|i| wgpu::BindGroupLayoutEntry {
            binding: i,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect()
}
