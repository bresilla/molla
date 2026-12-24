//! Rust dispatch wrapper for `shaders/actuator_bank.wgsl`.

use molla_core::{Error, Result};
use molla_math::Real;
use molla_sim::{Control, State};
use molla_storage::Buffer;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    actuator_count: u32,
    dof_count: u32,
    list_offset: u32,
    dt: f32,
}

const WORKGROUP_SIZE: u32 = 64;

/// Per-actuator float parameters in the `params` buffer.
pub const ACTUATOR_BANK_PARAMS: usize = 20;
/// Per-actuator integer fields in the `info` buffer.
pub const ACTUATOR_BANK_INFO: usize = 10;

/// Device buffers of one actuator bank, laid out as `actuator_bank.wgsl` documents.
pub struct ActuatorBankBuffers<'a> {
    pub ctrl: &'a Buffer<Real>,
    pub params: &'a Buffer<Real>,
    pub info: &'a Buffer<u32>,
    pub state: &'a mut Buffer<Real>,
    pub ring: &'a mut Buffer<u32>,
}

/// Sizes of one actuator bank.
#[derive(Clone, Copy, Debug)]
pub struct ActuatorBankShape {
    pub actuator_count: u32,
    pub dof_count: u32,
    pub list_offset: u32,
    /// Zero `joint_force` before adding the actuator forces.
    pub overwrite: bool,
}

pub struct ActuatorBankKernel {
    force: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    layouts: [wgpu::BindGroupLayout; 4],
}

impl ActuatorBankKernel {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::actuator_bank"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/actuator_bank.wgsl").into()),
        });
        let storage = |label, count, read_only| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &storage_entries(count, read_only),
            })
        };
        let uniforms = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::actuator_bank uniforms"),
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
        let layouts = [
            storage("molla::actuator_bank inputs", 3, true),
            storage("molla::actuator_bank model", 2, true),
            storage("molla::actuator_bank state", 3, false),
            uniforms,
        ];
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::actuator_bank layout"),
            bind_group_layouts: &[
                Some(&layouts[0]),
                Some(&layouts[1]),
                Some(&layouts[2]),
                Some(&layouts[3]),
            ],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        Self {
            force: pipeline("actuator_force"),
            scatter: pipeline("actuator_scatter"),
            layouts,
        }
    }

    /// Evaluate every actuator and add its joint force into `control.joint_force`
    /// (cleared first when `shape.overwrite` is set).
    pub fn dispatch(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        state: &State,
        control: &mut Control,
        bank: ActuatorBankBuffers<'_>,
        shape: ActuatorBankShape,
        dt: f32,
    ) -> Result<()> {
        if shape.actuator_count == 0 {
            return Ok(());
        }
        let group = |layout, label, buffers: &[Option<&wgpu::Buffer>]| -> Result<wgpu::BindGroup> {
            let entries = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| buffer_entry(i as u32, *b))
                .collect::<Result<Vec<_>>>()?;
            Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            }))
        };
        let inputs = group(
            &self.layouts[0],
            "molla::actuator_bank inputs bg",
            &[
                state.joint_q.device_buffer(),
                state.joint_qd.device_buffer(),
                bank.ctrl.device_buffer(),
            ],
        )?;
        let model = group(
            &self.layouts[1],
            "molla::actuator_bank model bg",
            &[bank.params.device_buffer(), bank.info.device_buffer()],
        )?;
        let live = group(
            &self.layouts[2],
            "molla::actuator_bank state bg",
            &[
                bank.state.device_buffer(),
                bank.ring.device_buffer(),
                control.joint_force.device_buffer(),
            ],
        )?;
        let uniforms = Uniforms {
            actuator_count: shape.actuator_count,
            dof_count: shape.dof_count,
            list_offset: shape.list_offset,
            dt,
        };
        let uniform_buf = molla_core::gpu_create_buffer!(
            device,
            &wgpu::BufferDescriptor {
                label: Some("molla::actuator_bank uniforms"),
                size: core::mem::size_of::<Uniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }
        );
        molla_core::gpu_write_buffer!(queue, &uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        let constants = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::actuator_bank uniforms bg"),
            layout: &self.layouts[3],
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::actuator_bank encoder"),
        });
        if shape.overwrite {
            let force = control.joint_force.device_buffer().ok_or_else(|| {
                Error::Gpu("actuator_bank: joint_force has no device mirror".into())
            })?;
            encoder.clear_buffer(force, 0, None);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("molla::actuator_bank"),
                timestamp_writes: None,
            });
            for (pipeline, threads) in [
                (&self.force, shape.actuator_count),
                (&self.scatter, shape.dof_count),
            ] {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &inputs, &[]);
                pass.set_bind_group(1, &model, &[]);
                pass.set_bind_group(2, &live, &[]);
                pass.set_bind_group(3, &constants, &[]);
                pass.dispatch_workgroups(threads.div_ceil(WORKGROUP_SIZE), 1, 1);
            }
        }
        queue.submit(std::iter::once(encoder.finish()));

        control.joint_force.mark_device_dirty();
        bank.state.mark_device_dirty();
        bank.ring.mark_device_dirty();
        Ok(())
    }
}

fn buffer_entry(binding: u32, buf: Option<&wgpu::Buffer>) -> Result<wgpu::BindGroupEntry<'_>> {
    let buf = buf
        .ok_or_else(|| Error::Gpu(format!("actuator_bank binding {binding}: no device mirror")))?;
    Ok(wgpu::BindGroupEntry {
        binding,
        resource: buf.as_entire_binding(),
    })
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
