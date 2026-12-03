//! Masked per-world GPU reset + forward kinematics kernel (`shaders/world_reset.wgsl`).
//!
//! Resets only worlds whose `reset_mask[w] != 0` in a single GPU submission,
//! leaving all running (unmasked) worlds bit-for-bit untouched.

use molla_compute::Engine;
use molla_core::{Error, Result};
use molla_math::GpuTransform;
use molla_sim::{Model, State};

const WORKGROUP_SIZE: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct ResetUniforms {
    body_count: u32,
    articulation_count: u32,
    world_count: u32,
    _pad0: u32,
}

/// Persistent GPU kernel for asynchronous masked per-world episode resets.
pub struct WorldResetKernel {
    device: wgpu::Device,
    queue: wgpu::Queue,
    reset_bodies_pipeline: wgpu::ComputePipeline,
    reset_arts_pipeline: wgpu::ComputePipeline,
    layout_model: wgpu::BindGroupLayout,
    layout_state: wgpu::BindGroupLayout,
    layout_reset: wgpu::BindGroupLayout,
    art_offsets_buf: wgpu::Buffer,
    mask_buf: wgpu::Buffer,
    reset_body_q_buf: wgpu::Buffer,
    reset_joint_q_buf: wgpu::Buffer,
    reset_joint_qd_buf: wgpu::Buffer,
    uniforms_buf: wgpu::Buffer,
    dummy_buf: wgpu::Buffer,
    body_count: u32,
    articulation_count: u32,
    world_count: u32,
    coord_total: usize,
    dof_total: usize,
}

impl WorldResetKernel {
    /// Construct a `WorldResetKernel` initialized with template reset poses from `initial_state`.
    pub fn new(engine: &Engine, model: &Model, initial_state: &State) -> Result<Self> {
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("WorldResetKernel: no GPU device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("WorldResetKernel: no GPU queue".into()))?
            .clone();
        Self::new_on_device(&device, &queue, model, initial_state)
    }

    pub fn new_on_device(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        model: &Model,
        initial_state: &State,
    ) -> Result<Self> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::world_reset"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/world_reset.wgsl").into()),
        });

        let layout_model = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::world_reset model"),
            entries: &storage_entries(12, true),
        });
        let layout_state = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::world_reset state"),
            entries: &storage_entries(5, false),
        });
        let layout_reset = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::world_reset reset"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::world_reset layout"),
            bind_group_layouts: &[
                Some(&layout_model),
                Some(&layout_state),
                Some(&layout_reset),
            ],
            immediate_size: 0,
        });

        let reset_bodies_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("molla::world_reset bodies"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("reset_bodies"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let reset_arts_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("molla::world_reset articulations"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("reset_articulations"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let joint_count = model.joint_count as u32;
        let art_offsets: Vec<u32> = if model.articulation_count == 0 {
            if joint_count == 0 {
                vec![0u32]
            } else {
                vec![0u32, joint_count]
            }
        } else {
            model
                .articulation_start
                .host()
                .map(|s| s.to_vec())
                .unwrap_or_else(|_| vec![0u32, joint_count])
        };
        let articulation_count = art_offsets.len().saturating_sub(1) as u32;
        let world_count = model.world_count.max(1) as u32;
        let body_count = model.body_count as u32;
        let coord_total = model.joint_coord_total;
        let dof_total = model.joint_dof_total;

        let art_offsets_buf = make_buffer(
            device,
            "molla::world_reset art_offsets",
            (art_offsets.len() * 4).max(16),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        molla_core::gpu_write_buffer!(
            queue,
            &art_offsets_buf,
            0,
            bytemuck::cast_slice(&art_offsets)
        );

        let mask_buf = make_buffer(
            device,
            "molla::world_reset mask",
            (world_count as usize * 4).max(16),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let body_q_gpu: Vec<GpuTransform> = initial_state
            .body_q
            .host()?
            .iter()
            .map(|&t| GpuTransform::from(t))
            .collect();
        let reset_body_q_buf = make_buffer(
            device,
            "molla::world_reset body_q",
            (body_q_gpu.len() * core::mem::size_of::<GpuTransform>()).max(32),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        if !body_q_gpu.is_empty() {
            molla_core::gpu_write_buffer!(
                queue,
                &reset_body_q_buf,
                0,
                bytemuck::cast_slice(&body_q_gpu)
            );
        }

        let joint_q_f32: Vec<f32> = initial_state
            .joint_q
            .host()?
            .iter()
            .map(|&v| v as f32)
            .collect();
        let reset_joint_q_buf = make_buffer(
            device,
            "molla::world_reset joint_q",
            (joint_q_f32.len() * 4).max(16),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        if !joint_q_f32.is_empty() {
            molla_core::gpu_write_buffer!(
                queue,
                &reset_joint_q_buf,
                0,
                bytemuck::cast_slice(&joint_q_f32)
            );
        }

        let joint_qd_f32: Vec<f32> = initial_state
            .joint_qd
            .host()?
            .iter()
            .map(|&v| v as f32)
            .collect();
        let reset_joint_qd_buf = make_buffer(
            device,
            "molla::world_reset joint_qd",
            (joint_qd_f32.len() * 4).max(16),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        if !joint_qd_f32.is_empty() {
            molla_core::gpu_write_buffer!(
                queue,
                &reset_joint_qd_buf,
                0,
                bytemuck::cast_slice(&joint_qd_f32)
            );
        }

        let uniforms = ResetUniforms {
            body_count,
            articulation_count,
            world_count,
            _pad0: 0,
        };
        let uniforms_buf = make_buffer(
            device,
            "molla::world_reset uniforms",
            core::mem::size_of::<ResetUniforms>(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        molla_core::gpu_write_buffer!(queue, &uniforms_buf, 0, bytemuck::bytes_of(&uniforms));

        let dummy_buf = make_buffer(
            device,
            "molla::world_reset dummy",
            64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            reset_bodies_pipeline,
            reset_arts_pipeline,
            layout_model,
            layout_state,
            layout_reset,
            art_offsets_buf,
            mask_buf,
            reset_body_q_buf,
            reset_joint_q_buf,
            reset_joint_qd_buf,
            uniforms_buf,
            dummy_buf,
            body_count,
            articulation_count,
            world_count,
            coord_total,
            dof_total,
        })
    }

    /// Update the template `joint_q` / `joint_qd` buffers on the GPU (e.g. for
    /// randomized episode initial poses). Pass `None` to keep the current buffer.
    pub fn set_reset_joints(&self, joint_q: Option<&[f32]>, joint_qd: Option<&[f32]>) -> Result<()> {
        if let Some(q) = joint_q {
            if q.len() != self.coord_total {
                return Err(Error::Gpu(format!(
                    "WorldResetKernel: reset joint_q len {} != model coord_total {}",
                    q.len(),
                    self.coord_total
                )));
            }
            if !q.is_empty() {
                molla_core::gpu_write_buffer!(
                    &self.queue,
                    &self.reset_joint_q_buf,
                    0,
                    bytemuck::cast_slice(q)
                );
            }
        }
        if let Some(qd) = joint_qd {
            if qd.len() != self.dof_total {
                return Err(Error::Gpu(format!(
                    "WorldResetKernel: reset joint_qd len {} != model dof_total {}",
                    qd.len(),
                    self.dof_total
                )));
            }
            if !qd.is_empty() {
                molla_core::gpu_write_buffer!(
                    &self.queue,
                    &self.reset_joint_qd_buf,
                    0,
                    bytemuck::cast_slice(qd)
                );
            }
        }
        Ok(())
    }

    /// Encode masked body + articulation reset into `encoder` (zero CPU readback).
    pub fn encode_reset(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        model: &Model,
        state: &State,
        world_mask: &[u32],
    ) -> Result<()> {
        if world_mask.len() != self.world_count as usize {
            return Err(Error::Gpu(format!(
                "WorldResetKernel: mask len {} != world_count {}",
                world_mask.len(),
                self.world_count
            )));
        }
        if world_mask.iter().all(|&m| m == 0) {
            return Ok(());
        }
        molla_core::gpu_write_buffer!(
            &self.queue,
            &self.mask_buf,
            0,
            bytemuck::cast_slice(world_mask)
        );

        let dummy = &self.dummy_buf;

        let bg_model = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::world_reset model bg"),
            layout: &self.layout_model,
            entries: &[
                entry(0, model.joint_type.device_buffer().unwrap_or(dummy)),
                entry(1, model.joint_parent.device_buffer().unwrap_or(dummy)),
                entry(2, model.joint_child.device_buffer().unwrap_or(dummy)),
                entry(3, model.joint_x_p.device_buffer().unwrap_or(dummy)),
                entry(4, model.joint_x_c.device_buffer().unwrap_or(dummy)),
                entry(5, model.joint_axis.device_buffer().unwrap_or(dummy)),
                entry(6, model.joint_coord_offset.device_buffer().unwrap_or(dummy)),
                entry(7, model.joint_dof_offset.device_buffer().unwrap_or(dummy)),
                entry(8, model.joint_reversed.device_buffer().unwrap_or(dummy)),
                entry(9, model.body_world.device_buffer().unwrap_or(dummy)),
                entry(10, model.body_flags.device_buffer().unwrap_or(dummy)),
                entry(11, &self.art_offsets_buf),
            ],
        });

        let bg_state = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::world_reset state bg"),
            layout: &self.layout_state,
            entries: &[
                entry(0, state.body_q.device_buffer().unwrap_or(dummy)),
                entry(1, state.body_qd.device_buffer().unwrap_or(dummy)),
                entry(2, state.body_f.device_buffer().unwrap_or(dummy)),
                entry(3, state.joint_q.device_buffer().unwrap_or(dummy)),
                entry(4, state.joint_qd.device_buffer().unwrap_or(dummy)),
            ],
        });

        let bg_reset = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::world_reset reset bg"),
            layout: &self.layout_reset,
            entries: &[
                entry(0, &self.mask_buf),
                entry(1, &self.reset_body_q_buf),
                entry(2, &self.reset_joint_q_buf),
                entry(3, &self.reset_joint_qd_buf),
                entry(4, &self.uniforms_buf),
            ],
        });

        if self.body_count > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("molla::world_reset bodies"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.reset_bodies_pipeline);
            pass.set_bind_group(0, &bg_model, &[]);
            pass.set_bind_group(1, &bg_state, &[]);
            pass.set_bind_group(2, &bg_reset, &[]);
            pass.dispatch_workgroups(self.body_count.div_ceil(WORKGROUP_SIZE), 1, 1);
            molla_core::gpu_metrics::record_dispatch();
        }
        if self.articulation_count > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("molla::world_reset articulations"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.reset_arts_pipeline);
            pass.set_bind_group(0, &bg_model, &[]);
            pass.set_bind_group(1, &bg_state, &[]);
            pass.set_bind_group(2, &bg_reset, &[]);
            pass.dispatch_workgroups(self.articulation_count.div_ceil(WORKGROUP_SIZE), 1, 1);
            molla_core::gpu_metrics::record_dispatch();
        }
        Ok(())
    }

    /// Submit a masked per-world reset on the GPU in a single command buffer.
    pub fn dispatch_reset(
        &self,
        model: &Model,
        state: &State,
        world_mask: &[u32],
    ) -> Result<()> {
        if world_mask.iter().all(|&m| m == 0) {
            return Ok(());
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_reset(&mut encoder, model, state, world_mask)?;
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
}

fn entry(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buf.as_entire_binding(),
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entries(count: u32, read_only: bool) -> Vec<wgpu::BindGroupLayoutEntry> {
    (0..count).map(|i| storage_entry(i, read_only)).collect()
}

fn make_buffer(
    device: &wgpu::Device,
    label: &str,
    size: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    molla_core::gpu_create_buffer!(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16) as u64,
            usage,
            mapped_at_creation: false,
        }
    )
}
