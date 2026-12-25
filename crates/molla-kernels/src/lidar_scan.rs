//! Batched LiDAR pulse generation (patterns, firing times, sensor motion) and per-pulse
//! return selection.

/// One scan of a batch; layout shared with `shaders/lidar_scan.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LidarScanDescriptor {
    /// Ray offset, pulse offset, pulse count, sub-rays per pulse.
    pub counts: [u32; 4],
    /// Columns, rows, pattern (0 grid, 1 aerial), firing (0 columns, 1 sequential, 2 simultaneous).
    pub grid: [u32; 4],
    /// Scan origin, maximum range.
    pub origin: [f32; 4],
    /// Forward axis, beam divergence.
    pub forward: [f32; 4],
    /// Up axis, aerial cone angle.
    pub up: [f32; 4],
    /// Right axis, intensity attenuation (1/m).
    pub right: [f32; 4],
    /// Zenith range, azimuth range.
    pub angles: [f32; 4],
    /// Aerial footprint size (x, z), range-noise seed (u32 bits), minimum range.
    pub extent: [f32; 4],
    /// Sensor linear velocity, scan duration.
    pub linear: [f32; 4],
    /// Sensor angular velocity, range-noise standard deviation (m).
    pub angular: [f32; 4],
    /// Beam table offset and length, beam origin radius and height (f32 bits).
    pub beams: [u32; 4],
    /// Ray world plus one (zero sees every world), excluded body plus one (zero excludes
    /// none), then padding.
    pub world: [u32; 4],
    /// Detection limit on intensity over range squared, dropout chance at zero and at
    /// maximum range, dropout seed (u32 bits).
    pub dropout: [f32; 4],
}

pub struct LidarScanKernel {
    generate: wgpu::ComputePipeline,
    reduce: wgpu::ComputePipeline,
    layouts: Vec<wgpu::BindGroupLayout>,
    uniform: wgpu::Buffer,
}

/// Buffers in binding order: descriptors, beams, colors; ray origin, direction; hit distance,
/// shape, point, normal, intensity; pulse first, last, count, time, strongest, flags.
pub const LIDAR_SCAN_BUFFERS: usize = 16;

pub struct LidarScanBindings {
    groups: [wgpu::BindGroup; 4],
    buffers: [wgpu::Buffer; LIDAR_SCAN_BUFFERS],
}

impl LidarScanBindings {
    pub fn matches(&self, buffers: [&wgpu::Buffer; LIDAR_SCAN_BUFFERS]) -> bool {
        self.buffers.iter().zip(buffers).all(|(a, b)| a == b)
    }
}

const GROUP_SIZES: [usize; 4] = [4, 2, 5, 6];

impl LidarScanKernel {
    pub fn new(device: &wgpu::Device) -> Self {
        let uniform = molla_core::gpu_create_buffer!(
            device,
            &wgpu::BufferDescriptor {
                label: Some("molla::lidar sizes"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }
        );
        let layouts: Vec<_> = GROUP_SIZES
            .iter()
            .enumerate()
            .map(|(group, &count)| {
                let entries: Vec<_> = (0..count)
                    .map(|binding| wgpu::BindGroupLayoutEntry {
                        binding: binding as u32,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: if group == 0 && binding == 1 {
                                wgpu::BufferBindingType::Uniform
                            } else {
                                wgpu::BufferBindingType::Storage {
                                    read_only: group == 0,
                                }
                            },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    })
                    .collect();
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("molla::lidar bindings"),
                    entries: &entries,
                })
            })
            .collect();
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::lidar pipeline"),
            bind_group_layouts: &layouts.iter().map(Some).collect::<Vec<_>>(),
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::lidar scan"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("../shaders/lidar_scan.wgsl"),
                    include_str!("../shaders/texture_sample.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = |name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            generate: pipeline("generate"),
            reduce: pipeline("reduce"),
            layouts,
            uniform,
        }
    }

    /// Bind one descriptor/beam/color set and one output set, in [`LIDAR_SCAN_BUFFERS`] order.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        buffers: [&wgpu::Buffer; LIDAR_SCAN_BUFFERS],
    ) -> LidarScanBindings {
        let inputs = [buffers[0], &self.uniform, buffers[1], buffers[2]];
        let slices: [&[&wgpu::Buffer]; 4] =
            [&inputs, &buffers[3..5], &buffers[5..10], &buffers[10..16]];
        let groups = std::array::from_fn(|i| {
            let entries: Vec<_> = slices[i]
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("molla::lidar bindings"),
                layout: &self.layouts[i],
                entries: &entries,
            })
        });
        LidarScanBindings {
            groups,
            buffers: buffers.map(Clone::clone),
        }
    }

    /// Encode pulse generation; `colors` is the bound color count, bit 31 set when the buffer
    /// holds scene appearance entries. Submit before the next write.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_generate(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &LidarScanBindings,
        scans: u32,
        rays: u32,
        pulses: u32,
        colors: u32,
    ) {
        molla_core::gpu_write_buffer!(
            queue,
            &self.uniform,
            0,
            bytemuck::cast_slice(&[scans, rays, pulses, colors]),
        );
        self.encode(encoder, &self.generate, bindings, rays);
    }

    pub fn encode_reduce(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &LidarScanBindings,
        pulses: u32,
    ) {
        self.encode(encoder, &self.reduce, bindings, pulses);
    }

    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        bindings: &LidarScanBindings,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::lidar scan"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        for (index, group) in bindings.groups.iter().enumerate() {
            pass.set_bind_group(index as u32, group, &[]);
        }
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
    }
}
