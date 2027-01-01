//! Closest-hit overlay of soft-surface triangles and particle spheres on traced scene hits.

use molla_core::{Error, Result};
use wgpu::util::DeviceExt;

/// Primitives per chunk and chunks per group of the overlay bounds.
pub const DEFORMABLE_FAN: u32 = 32;
const BINDINGS: usize = 12;

/// Bounds array length for `tri_count` triangles and `sphere_count` spheres.
pub fn deformable_bounds_len(tri_count: u32, sphere_count: u32) -> u32 {
    let [tc, sc] = [tri_count, sphere_count].map(|n| n.div_ceil(DEFORMABLE_FAN));
    tc + sc + tc.div_ceil(DEFORMABLE_FAN) + sc.div_ceil(DEFORMABLE_FAN)
}

/// Ray count, range and primitives of one overlay pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeformableCounts {
    pub rays: u32,
    pub max_distance: f32,
    pub tris: u32,
    pub spheres: u32,
    /// Shape id, radius and world shared by spheres `0..spheres`, read as particles
    /// `0..spheres` instead of entries of the sphere buffer.
    pub cloud: Option<(u32, f32, i32)>,
    /// Sensor mask bits a primitive's shape must share to be seen.
    pub view_mask: u32,
}

impl DeformableCounts {
    fn parameters(&self) -> [u32; 16] {
        let [tc, sc] = [self.tris, self.spheres].map(|n| n.div_ceil(DEFORMABLE_FAN));
        let (shape, radius, world) = self.cloud.unwrap_or((0, 0.0, -1));
        [
            self.rays,
            self.max_distance.to_bits(),
            self.tris,
            self.spheres,
            tc,
            sc,
            tc.div_ceil(DEFORMABLE_FAN),
            sc.div_ceil(DEFORMABLE_FAN),
            u32::from(self.cloud.is_some()),
            shape,
            radius.to_bits(),
            world as u32,
            self.view_mask,
            0,
            0,
            0,
        ]
    }
}

pub struct SceneDeformableKernel {
    chunks: wgpu::ComputePipeline,
    groups: wgpu::ComputePipeline,
    trace: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::BindGroupLayout,
}

pub struct SceneDeformableBindings {
    buffers: [wgpu::Buffer; BINDINGS],
    groups: [wgpu::BindGroup; 2],
    parameters: [u32; 16],
}

impl SceneDeformableBindings {
    /// Same buffers and counts.
    pub fn matches(&self, buffers: [&wgpu::Buffer; BINDINGS], counts: &DeformableCounts) -> bool {
        self.parameters == counts.parameters()
            && self.buffers.iter().zip(buffers).all(|(a, b)| a == b)
    }
}

impl SceneDeformableKernel {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        if device.limits().max_storage_buffers_per_shader_stage < BINDINGS as u32 {
            return Err(Error::Gpu(
                "deformable overlay requires twelve storage bindings".into(),
            ));
        }
        let entries = std::array::from_fn::<_, BINDINGS, _>(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: i < 6 || i == 11,
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::scene deformable"),
            entries: &entries,
        });
        let params = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::scene deformable params"),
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
            label: Some("molla::scene deformable"),
            bind_group_layouts: &[Some(&layout), Some(&params)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::scene deformable"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}",
                    molla_geometry::MeshBvhRaycastKernel::TRIANGLE_SHADER,
                    include_str!("../shaders/scene_deformable.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("molla::scene deformable"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Ok(Self {
            chunks: pipeline("chunk_bounds"),
            groups: pipeline("group_bounds"),
            trace: pipeline("trace"),
            layout,
            params,
        })
    }

    /// Buffers: particle positions, triangles `[a, b, c, shape]`, spheres
    /// `[particle, shape, radius bits, 0]`, primitive worlds (triangles then spheres), ray
    /// origins, ray directions, bounds scratch, hit distance, shape, point and normal, then
    /// per-shape sensor masks.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        buffers: [&wgpu::Buffer; BINDINGS],
        counts: &DeformableCounts,
    ) -> SceneDeformableBindings {
        let parameters = counts.parameters();
        let entries = std::array::from_fn::<_, BINDINGS, _>(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buffers[i].as_entire_binding(),
        });
        let uniform = molla_core::gpu_buffer_init!(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("molla::scene deformable params"),
                contents: bytemuck::cast_slice(&parameters),
                usage: wgpu::BufferUsages::UNIFORM,
            }
        );
        SceneDeformableBindings {
            buffers: buffers.map(Clone::clone),
            parameters,
            groups: [
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("molla::scene deformable buffers"),
                    layout: &self.layout,
                    entries: &entries,
                }),
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("molla::scene deformable params"),
                    layout: &self.params,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    }],
                }),
            ],
        }
    }

    /// Refresh bounds from live particles when `refresh_bounds`, then overlay every ray.
    /// Returns the number of dispatches.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &SceneDeformableBindings,
        refresh_bounds: bool,
    ) -> u64 {
        let p = bindings.parameters;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::scene deformable"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bindings.groups[0], &[]);
        pass.set_bind_group(1, &bindings.groups[1], &[]);
        let mut dispatches = 0;
        if refresh_bounds {
            pass.set_pipeline(&self.chunks);
            pass.dispatch_workgroups((p[4] + p[5]).div_ceil(64), 1, 1);
            pass.set_pipeline(&self.groups);
            pass.dispatch_workgroups((p[6] + p[7]).div_ceil(64), 1, 1);
            dispatches += 2;
        }
        if p[0] != 0 {
            pass.set_pipeline(&self.trace);
            pass.dispatch_workgroups(p[0].div_ceil(64), 1, 1);
            dispatches += 1;
        }
        dispatches
    }
}
