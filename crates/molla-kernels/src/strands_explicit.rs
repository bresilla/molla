//! Explicit strand stepping: one pass over the bonds and one over the cells per step, with a
//! hashed grid that lists possible contacts once per batch.

use molla_core::Result;
use std::sync::Arc;

pub const SHADER: &str = include_str!("../shaders/strands_explicit.wgsl");
const ENTRIES: [&str; 6] = [
    "load_links",
    "integrate",
    "clear_grid",
    "fill_grid",
    "find_pairs",
    "halt",
];
const BINDINGS: usize = 12;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ExplicitParams {
    /// Gravity and the step.
    pub gravity: [f32; 4],
    /// Ground height, whether there is ground, friction and rolling resistance.
    pub ground: [f32; 4],
    /// Relaxing branch ratio, its decay per step, bond damping time and whether cells collide.
    pub relax: [f32; 4],
    /// Contact stiffness and damping per effective mass, grid spacing and search horizon.
    pub contact: [f32; 4],
    /// Cells, links, hash mask and neighbours per cell.
    pub counts: [u32; 4],
    /// One over the fastest rebound of a contact, or zero for no limit.
    pub more: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CellRecord {
    /// Inverse inertia columns, with inverse mass, ball radius and half segment in `w`.
    pub inverse: [[f32; 4]; 3],
    /// Contact radius against cells without a common link.
    pub more: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LinkRecord {
    pub cells: [u32; 4],
    /// First anchor and damage rate.
    pub anchor0: [f32; 4],
    /// Second anchor and contact distance of the torn link.
    pub anchor1: [f32; 4],
    /// Rest offset and tension.
    pub rest_offset: [f32; 4],
    pub rest_rotation: [f32; 4],
    /// Translation stiffness and compression.
    pub translation: [f32; 4],
    /// Rotation stiffness and shear.
    pub rotation: [f32; 4],
    /// Normal and bending.
    pub normal: [f32; 4],
    /// Twist.
    pub more: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LoadRecord {
    /// Air velocity and drag.
    pub air: [f32; 4],
    pub force: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct StateRecord {
    pub center: [f32; 4],
    pub center_low: [f32; 4],
    pub rotation: [f32; 4],
    pub rotation_low: [f32; 4],
    pub velocity: [f32; 4],
    pub momentum: [f32; 4],
    pub omega: [f32; 4],
    pub slip: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LinkStateRecord {
    /// Relaxing strain or sliding spring, and damage.
    pub slip: [f32; 4],
    /// Relaxing rotation and plastic shortening.
    pub turn: [f32; 4],
    /// Lasting strains of the points of a joint that can be crushed.
    pub crushed: [[f32; 4]; 5],
}
/// Bytes of one `LinkLoad`.
pub const LINK_LOAD_BYTES: u64 = 48;

pub struct ExplicitProgram {
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
}

impl ExplicitProgram {
    pub fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Result<Self> {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("strands.explicit.layout"),
            entries: &(0..BINDINGS as u32)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    count: None,
                    ty: wgpu::BindingType::Buffer {
                        ty: if binding == 0 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage {
                                read_only: binding < 6,
                            }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                })
                .collect::<Vec<_>>(),
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strands.explicit"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("strands.explicit.pipeline"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = ENTRIES
            .iter()
            .map(|entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache,
                })
            })
            .collect();
        Ok(Self { layout, pipelines })
    }
}

/// Bindings of one lattice: `sides[k]` reads state buffer `k` and writes the other.
pub struct ExplicitDispatch {
    program: Arc<ExplicitProgram>,
    sides: [wgpu::BindGroup; 2],
    /// Workgroups over the cells, the links and the hash table.
    groups: [u32; 3],
}

impl ExplicitDispatch {
    /// Buffers in binding order, the two state buffers at 5 and 6.
    pub fn new(
        device: &wgpu::Device,
        program: Arc<ExplicitProgram>,
        buffers: [&wgpu::Buffer; BINDINGS],
        [cells, links, table]: [u32; 3],
    ) -> Result<Self> {
        let groups = [cells, links, table].map(|n| n.div_ceil(64));
        let limit = device.limits().max_compute_workgroups_per_dimension;
        if cells == 0 || groups.iter().any(|&n| n > limit) {
            return Err(molla_core::Error::Gpu(
                "invalid explicit strand dispatch capacity".into(),
            ));
        }
        let sides = [false, true].map(|swap| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("strands.explicit.bindings"),
                layout: &program.layout,
                entries: &(0..BINDINGS)
                    .map(|i| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: buffers[if swap && (i == 5 || i == 6) {
                            11 - i
                        } else {
                            i
                        }]
                        .as_entire_binding(),
                    })
                    .collect::<Vec<_>>(),
            })
        });
        Ok(Self {
            program,
            sides,
            groups,
        })
    }

    /// Encode taking all motion out of the cells of state buffer `side`; returns the other one.
    pub fn encode_halt(&self, encoder: &mut wgpu::CommandEncoder, side: usize) -> usize {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("strands.explicit.halt"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.program.pipelines[5]);
        pass.set_bind_group(0, &self.sides[side], &[]);
        pass.dispatch_workgroups(self.groups[0], 1, 1);
        molla_core::gpu_metrics::record_dispatch();
        1 - side
    }

    /// Encode `steps` steps that start from state buffer `side`, after a contact search when
    /// `search`; returns the buffer that holds the result.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        mut side: usize,
        steps: usize,
        search: bool,
    ) -> usize {
        let [cells, links, table] = self.groups;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("strands.explicit"),
            timestamp_writes: None,
        });
        let mut run = |entry: usize, side: usize, groups: u32| {
            if groups > 0 {
                pass.set_pipeline(&self.program.pipelines[entry]);
                pass.set_bind_group(0, &self.sides[side], &[]);
                pass.dispatch_workgroups(groups, 1, 1);
                molla_core::gpu_metrics::record_dispatch();
            }
        };
        if search {
            run(2, side, table);
            run(3, side, cells);
            run(4, side, cells);
        }
        for _ in 0..steps {
            run(0, side, links);
            run(1, side, cells);
            side = 1 - side;
        }
        side
    }
}
