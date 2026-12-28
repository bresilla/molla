//! Writes the wind at every particle of a device buffer into another one.

use molla_core::{Error, Result};
use molla_math::{Real, Vec3};
use molla_wind::{GpuWind, WGSL, Wind};

/// Pipeline and uniforms of the sampling pass.
pub(crate) struct WindSamples {
    pipeline: wgpu::ComputePipeline,
    field: wgpu::Buffer,
    settings: wgpu::Buffer,
}

impl WindSamples {
    pub fn new(device: &wgpu::Device) -> Self {
        let source = include_str!("../../molla-kernels/shaders/wind_samples.wgsl");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wind samples"),
            source: wgpu::ShaderSource::Wgsl(format!("{WGSL}{source}").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wind samples"),
            layout: None,
            module: &module,
            entry_point: Some("sample_wind"),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniform = |size| {
            molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("wind samples settings"),
                    size,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }
            )
        };
        Self {
            pipeline,
            field: uniform(size_of::<GpuWind>() as u64),
            settings: uniform(16),
        }
    }

    /// Submits the pass for `count` positions, `stride` vectors of four apart in `particles`.
    pub fn write(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        (wind, time): (&Wind, Real),
        particles: (&wgpu::Buffer, u32),
        count: u32,
        air: &wgpu::Buffer,
    ) -> Result<()> {
        let groups = count.div_ceil(64);
        if groups > device.limits().max_compute_workgroups_per_dimension {
            return Err(Error::Gpu("too many particles for the wind".into()));
        }
        let field = wind.gpu(time, Vec3::ZERO);
        molla_core::gpu_write_buffer!(queue, &self.field, 0, bytemuck::bytes_of(&field));
        let settings = [count, particles.1, 0, 0];
        molla_core::gpu_write_buffer!(queue, &self.settings, 0, bytemuck::cast_slice(&settings));
        let buffers = [&self.field, &self.settings, particles.0, air];
        let entries: Vec<_> = (0u32..)
            .zip(buffers)
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wind samples"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut commands = device.create_command_encoder(&Default::default());
        {
            let mut pass = commands.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        queue.submit([commands.finish()]);
        Ok(())
    }
}
