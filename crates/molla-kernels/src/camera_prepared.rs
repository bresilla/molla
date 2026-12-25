use super::*;
use std::num::NonZeroU64;

struct UniformSlots {
    buffer: wgpu::Buffer,
    stride: u32,
    count: u32,
    size: u64,
}

impl UniformSlots {
    fn new(device: &wgpu::Device, size: u64, count: u32) -> Result<Self> {
        let alignment = device.limits().min_uniform_buffer_offset_alignment.max(1) as u64;
        let stride = size.div_ceil(alignment) * alignment;
        let bytes = stride * count as u64;
        if count == 0
            || count > 1024
            || bytes > device.limits().max_buffer_size
            || bytes > u32::MAX as u64
        {
            return Err(Error::Gpu("camera: invalid uniform slot capacity".into()));
        }
        Ok(Self {
            buffer: molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("molla::camera parameter slots"),
                    size: bytes,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }
            ),
            stride: stride as u32,
            count,
            size,
        })
    }

    fn binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: 0,
            size: NonZeroU64::new(self.size),
        })
    }

    fn write(&self, queue: &wgpu::Queue, slot: u32, bytes: &[u8]) -> Result<u32> {
        if slot >= self.count || bytes.len() as u64 != self.size {
            return Err(Error::Gpu("camera: invalid parameter slot or size".into()));
        }
        let offset = self.stride * slot;
        molla_core::gpu_write_buffer!(queue, &self.buffer, offset as u64, bytes);
        Ok(offset)
    }
}

/// Camera ray-generation parameters for one aperture and time sample.
#[derive(Clone, Copy, Debug)]
pub struct CameraRaysParams {
    pub width: u32,
    pub height: u32,
    pub camera_count: u32,
    /// `fx, fy, cx, cy` in pixels.
    pub intrinsics: [f32; 4],
    /// 0 pinhole, 1 Brown-Conrady `k1, k2, p1, p2, k3`, 2 Kannala-Brandt `k1, k2, k3, k4`,
    /// 3 orthographic.
    pub lens: u32,
    pub coefficients: [f32; 8],
    pub near: f32,
    pub lens_radius: f32,
    pub focal_distance: f32,
    pub aperture_offset: [f32; 2],
    /// Seconds between the exposures of successive image rows.
    pub line_time: f32,
    /// Exposure time of the sample in row 0 (s).
    pub time: f32,
    /// Cameras move with the velocities bound beside their poses.
    pub moving: bool,
}

/// Camera trace/shading parameters for one channel selection.
#[derive(Clone, Copy, Debug)]
pub struct CameraTraceParams {
    pub width: u32,
    pub height: u32,
    pub camera_count: u32,
    pub shape_count: u32,
    pub max_distance: f32,
    pub channels: u32,
    pub ambient: Vec3,
    pub light_dir: Vec3,
    pub light_color: Vec3,
}

/// Retained pose/ray bindings with independently writable aperture parameter slots.
pub struct CameraRaysBindings {
    buffers: [wgpu::Buffer; 4],
    group: wgpu::BindGroup,
    uniforms: UniformSlots,
}

impl CameraRaysBindings {
    pub fn matches(&self, buffers: [&wgpu::Buffer; 4]) -> bool {
        self.buffers.iter().zip(buffers).all(|(a, b)| a == b)
    }
}

/// Retained scene/ray/channel bindings with independently writable trace parameter slots.
pub struct CameraTraceBindings {
    buffers: [wgpu::Buffer; 15],
    groups: [wgpu::BindGroup; 4],
    uniforms: UniformSlots,
}

impl CameraTraceBindings {
    pub fn matches(&self, buffers: [&wgpu::Buffer; 15]) -> bool {
        self.buffers.iter().zip(buffers).all(|(a, b)| a == b)
    }
}

/// Most lights the shade kernel evaluates per pixel.
pub const MAX_SHADE_LIGHTS: usize = 8;

/// One packed camera light of the shade and shadow kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CameraShadeLight {
    /// Position, then kind: 0 directional, 1 point, 2 spot.
    pub position: [f32; 4],
    /// Unit direction of travel (directional) or cone axis (spot).
    pub direction: [f32; 4],
    pub color: [f32; 4],
    /// Spot cosine of the outer half-angle, then `1 / max(cos inner - cos outer, 1e-3)`.
    pub cone: [f32; 4],
}

/// Camera shading parameters for one channel selection and aperture sample.
#[derive(Clone, Copy, Debug)]
pub struct CameraShadeParams {
    pub width: u32,
    pub height: u32,
    pub camera_count: u32,
    pub shape_count: u32,
    pub max_distance: f32,
    pub channels: u32,
    pub ambient: Vec3,
    pub lights: [CameraShadeLight; MAX_SHADE_LIGHTS],
    pub light_count: u32,
    /// The shadow mask is bound: bit `k` of a pixel hides light `k`.
    pub shadows: bool,
    /// Weight of this sample in the HDR mean.
    pub hdr_weight: f32,
    /// Add to the HDR channel instead of overwriting it.
    pub accumulate_hdr: bool,
    /// Depth along the camera axis instead of along the ray.
    pub planar_depth: bool,
    /// Row exposure times of the sample and camera motion, as in [`CameraRaysParams`].
    pub line_time: f32,
    pub time: f32,
    pub moving: bool,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadeUniforms {
    width: u32,
    height: u32,
    camera_count: u32,
    shape_count: u32,
    max_distance: f32,
    channels: u32,
    light_count: u32,
    flags: u32,
    hdr_weight: f32,
    line_time: f32,
    time: f32,
    moving: u32,
    ambient: [f32; 4],
    lights: [CameraShadeLight; MAX_SHADE_LIGHTS],
}

/// Shading of shared scene-query results into the camera channels.
pub struct CameraShadeKernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

pub struct CameraShadeBindings {
    buffers: [wgpu::Buffer; 14],
    group: wgpu::BindGroup,
    uniforms: UniformSlots,
}

impl CameraShadeBindings {
    pub fn matches(&self, buffers: [&wgpu::Buffer; 14]) -> bool {
        self.buffers.iter().zip(buffers).all(|(a, b)| a == b)
    }
}

/// Bind group layout of `storage` buffers, the first `read` read-only, then a uniform.
fn slotted_layout(
    device: &wgpu::Device,
    label: &str,
    storage: u32,
    read: impl Fn(u32) -> bool,
) -> wgpu::BindGroupLayout {
    let mut entries: Vec<_> = (0..storage).map(|b| storage_entry(b, read(b))).collect();
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: storage,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    });
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

fn slotted_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn slotted_group<const N: usize>(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buffers: [&wgpu::Buffer; N],
    uniforms: &UniformSlots,
) -> wgpu::BindGroup {
    let mut entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(i, buffer)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    entries.push(wgpu::BindGroupEntry {
        binding: N as u32,
        resource: uniforms.binding(),
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

impl CameraShadeKernel {
    pub fn new(device: &wgpu::Device) -> Self {
        let label = "molla::camera shade";
        let layout = slotted_layout(device, label, 14, |b| !(6..12).contains(&b));
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("../shaders/camera_shade.wgsl"),
                    include_str!("../shaders/texture_sample.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = slotted_pipeline(device, label, &layout, &shader, "shade");
        Self { pipeline, layout }
    }

    /// Buffers: query distance/shape/normal/point, shape colors, shadow mask, output
    /// depth/color/normal/albedo/ID/HDR color, camera poses, and camera velocities as in
    /// [`CameraRaysKernel::prepare`].
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        buffers: [&wgpu::Buffer; 14],
    ) -> Result<CameraShadeBindings> {
        let uniforms = UniformSlots::new(device, size_of::<ShadeUniforms>() as u64, 2)?;
        let group = slotted_group(
            device,
            "molla::camera shade",
            &self.layout,
            buffers,
            &uniforms,
        );
        Ok(CameraShadeBindings {
            buffers: buffers.map(Clone::clone),
            group,
            uniforms,
        })
    }

    /// Encode with slot 0/1. Submit before changing parameters already used by pending
    /// commands; caller validates buffers/dimensions and tracks output authority.
    pub fn encode_prepared(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &CameraShadeBindings,
        slot: u32,
        params: CameraShadeParams,
    ) -> Result<()> {
        if params.width == 0 || params.height == 0 || params.camera_count == 0 {
            return Ok(());
        }
        if params.light_count as usize > MAX_SHADE_LIGHTS {
            return Err(Error::Gpu("camera shade: too many lights".into()));
        }
        let a = params.ambient;
        let uniforms = ShadeUniforms {
            width: params.width,
            height: params.height,
            camera_count: params.camera_count,
            shape_count: params.shape_count,
            max_distance: params.max_distance,
            channels: params.channels,
            light_count: params.light_count,
            flags: u32::from(params.accumulate_hdr)
                | u32::from(params.shadows) << 1
                | u32::from(params.planar_depth) << 2,
            hdr_weight: params.hdr_weight,
            line_time: params.line_time,
            time: params.time,
            moving: u32::from(params.moving),
            ambient: [a.x as f32, a.y as f32, a.z as f32, 0.0],
            lights: params.lights,
        };
        let offset = bindings
            .uniforms
            .write(queue, slot, bytemuck::bytes_of(&uniforms))?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::camera shade"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bindings.group, &[offset]);
        pass.dispatch_workgroups(
            params.width.div_ceil(8),
            params.height.div_ceil(8),
            params.camera_count,
        );
        Ok(())
    }
}

/// Shadow ray generation toward one light and the per-pixel hidden-light mask.
pub struct CameraShadowKernel {
    rays: wgpu::ComputePipeline,
    mask: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

pub struct CameraShadowBindings {
    buffers: [wgpu::Buffer; 10],
    group: wgpu::BindGroup,
    uniforms: UniformSlots,
}

impl CameraShadowBindings {
    pub fn matches(&self, buffers: [&wgpu::Buffer; 10]) -> bool {
        self.buffers.iter().zip(buffers).all(|(a, b)| a == b)
    }
}

/// Shadow pass parameters of one light.
#[derive(Clone, Copy, Debug)]
pub struct CameraShadowParams {
    pub count: u32,
    /// Mask bit of this light.
    pub bit: u32,
    /// Clear the mask before setting this light's bit.
    pub first: bool,
    pub max_distance: f32,
    /// Ray origin offset along the normal per metre of hit distance, at least one metre.
    pub bias: f32,
    pub light: CameraShadeLight,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowUniforms {
    count: u32,
    bit: u32,
    first: u32,
    _pad0: u32,
    max_distance: f32,
    bias: f32,
    _pad1: [f32; 2],
    light: CameraShadeLight,
}

impl CameraShadowKernel {
    pub fn new(device: &wgpu::Device) -> Self {
        let label = "molla::camera shadow";
        let layout = slotted_layout(device, label, 10, |b| !matches!(b, 5 | 6 | 9));
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/camera_shadow.wgsl").into()),
        });
        let rays = slotted_pipeline(device, label, &layout, &shader, "shadow_rays");
        let mask = slotted_pipeline(device, label, &layout, &shader, "shadow_mask");
        Self { rays, mask, layout }
    }

    /// Buffers: primary hit distance/shape/point/normal and ray origins, shadow ray
    /// origins/directions, shadow hit distance/shape, hidden-light mask. One slot per light.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        buffers: [&wgpu::Buffer; 10],
    ) -> Result<CameraShadowBindings> {
        let uniforms = UniformSlots::new(
            device,
            size_of::<ShadowUniforms>() as u64,
            MAX_SHADE_LIGHTS as u32,
        )?;
        let group = slotted_group(
            device,
            "molla::camera shadow",
            &self.layout,
            buffers,
            &uniforms,
        );
        Ok(CameraShadowBindings {
            buffers: buffers.map(Clone::clone),
            group,
            uniforms,
        })
    }

    /// Write shadow rays toward `params.light` from every lit primary hit; misses and unlit
    /// pixels get a placeholder ray. The slot keeps `params` for [`Self::encode_mask`].
    pub fn encode_rays(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &CameraShadowBindings,
        slot: u32,
        params: CameraShadowParams,
    ) -> Result<()> {
        let uniforms = ShadowUniforms {
            count: params.count,
            bit: params.bit,
            first: u32::from(params.first),
            _pad0: 0,
            max_distance: params.max_distance,
            bias: params.bias,
            _pad1: [0.0; 2],
            light: params.light,
        };
        bindings
            .uniforms
            .write(queue, slot, bytemuck::bytes_of(&uniforms))?;
        self.encode(encoder, bindings, slot, params.count, &self.rays);
        Ok(())
    }

    /// Set the light's mask bit where its shadow ray hit before the light.
    pub fn encode_mask(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &CameraShadowBindings,
        slot: u32,
        count: u32,
    ) {
        self.encode(encoder, bindings, slot, count, &self.mask);
    }

    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &CameraShadowBindings,
        slot: u32,
        count: u32,
        pipeline: &wgpu::ComputePipeline,
    ) {
        if count == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::camera shadow"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bindings.group, &[bindings.uniforms.stride * slot]);
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
    }
}

impl CameraRaysKernel {
    /// Buffers: poses, ray origins, ray directions, and the linear and angular velocity of
    /// each camera as two vec4 entries, all on `device`.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        buffers: [&wgpu::Buffer; 4],
        slots: u32,
    ) -> Result<CameraRaysBindings> {
        let uniforms = UniformSlots::new(device, size_of::<RaysUniforms>() as u64, slots)?;
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::camera rays prepared"),
            layout: &self.layout_main,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffers[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buffers[1].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buffers[2].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: buffers[3].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniforms.binding(),
                },
            ],
        });
        Ok(CameraRaysBindings {
            buffers: buffers.map(Clone::clone),
            group,
            uniforms,
        })
    }

    /// Encode without submission. Do not overwrite a slot before submitting its
    /// pending commands. Caller validates dimensions/indices and tracks output authority.
    pub fn encode_prepared(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &CameraRaysBindings,
        slot: u32,
        params: CameraRaysParams,
    ) -> Result<()> {
        if params.width == 0 || params.height == 0 || params.camera_count == 0 {
            return Ok(());
        }
        let uniforms = RaysUniforms::from(params);
        let offset = bindings
            .uniforms
            .write(queue, slot, bytemuck::bytes_of(&uniforms))?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::camera rays"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bindings.group, &[offset]);
        pass.dispatch_workgroups(
            params.width.div_ceil(RAYS_WG_X),
            params.height.div_ceil(RAYS_WG_Y),
            params.camera_count,
        );
        Ok(())
    }
}

impl CameraTraceKernel {
    /// Buffers: shape kind/data/body/pose, body poses, color/metallic/roughness,
    /// ray origins/directions, output depth/color/normal/albedo/shape ID, all on `device`.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        buffers: [&wgpu::Buffer; 15],
        slots: u32,
    ) -> Result<CameraTraceBindings> {
        let uniforms = UniformSlots::new(device, size_of::<TraceUniforms>() as u64, slots)?;
        let make_group = |layout, range: std::ops::Range<usize>| {
            let entries: Vec<_> = buffers[range]
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("molla::camera trace prepared"),
                layout,
                entries: &entries,
            })
        };
        let groups = [
            make_group(&self.layout_model, 0..8),
            make_group(&self.layout_rays, 8..10),
            make_group(&self.layout_out, 10..15),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("molla::camera trace parameter slots"),
                layout: &self.layout_uniforms,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.binding(),
                }],
            }),
        ];
        Ok(CameraTraceBindings {
            buffers: buffers.map(Clone::clone),
            groups,
            uniforms,
        })
    }

    /// Encode without submission. Do not overwrite a slot before submitting its
    /// pending commands. Caller validates dimensions/indices and tracks output authority.
    pub fn encode_prepared(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &CameraTraceBindings,
        slot: u32,
        params: CameraTraceParams,
    ) -> Result<()> {
        if params.width == 0 || params.height == 0 || params.camera_count == 0 {
            return Ok(());
        }
        let rgba = |v: Vec3| [v.x as f32, v.y as f32, v.z as f32, 0.0];
        let uniforms = TraceUniforms {
            width: params.width,
            height: params.height,
            camera_count: params.camera_count,
            shape_count: params.shape_count,
            max_distance: params.max_distance,
            channels: params.channels,
            _pad0: 0.0,
            _pad1: 0.0,
            ambient: rgba(params.ambient),
            light_dir: rgba(params.light_dir),
            light_color: rgba(params.light_color),
        };
        let offset = bindings
            .uniforms
            .write(queue, slot, bytemuck::bytes_of(&uniforms))?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::camera trace"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        for i in 0..3 {
            pass.set_bind_group(i as u32, &bindings.groups[i], &[]);
        }
        pass.set_bind_group(3, &bindings.groups[3], &[offset]);
        pass.dispatch_workgroups(
            params.width.div_ceil(TRACE_WG_X),
            params.height.div_ceil(TRACE_WG_Y),
            params.camera_count,
        );
        Ok(())
    }
}

/// Motion vector and body id parameters of one camera frame.
#[derive(Clone, Copy, Debug)]
pub struct CameraMotionParams {
    /// Image size, camera count and lens of the frame's rays.
    pub rays: CameraRaysParams,
    pub shape_count: u32,
    pub body_count: u32,
    /// Bit 64 writes motion vectors, bit 128 body ids.
    pub channels: u32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct MotionUniforms {
    width: u32,
    height: u32,
    camera_count: u32,
    lens: u32,
    intrinsics: [f32; 4],
    coefficients: [f32; 8],
    shape_count: u32,
    body_count: u32,
    channels: u32,
    undefined: f32,
}

/// Per-pixel motion vectors and body ids of the primary hits.
pub struct CameraMotionKernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

pub struct CameraMotionBindings {
    buffers: [wgpu::Buffer; 9],
    group: wgpu::BindGroup,
    uniforms: UniformSlots,
}

impl CameraMotionBindings {
    pub fn matches(&self, buffers: [&wgpu::Buffer; 9]) -> bool {
        self.buffers.iter().zip(buffers).all(|(a, b)| a == b)
    }
}

impl CameraMotionKernel {
    pub fn new(device: &wgpu::Device) -> Self {
        let label = "molla::camera motion";
        let layout = slotted_layout(device, label, 9, |b| b < 7);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/camera_motion.wgsl").into()),
        });
        let pipeline = slotted_pipeline(device, label, &layout, &shader, "motion");
        Self { pipeline, layout }
    }

    /// Buffers: hit shape/point, shape bodies, current and previous body poses, current and
    /// previous camera poses, output motion vectors and body ids.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        buffers: [&wgpu::Buffer; 9],
    ) -> Result<CameraMotionBindings> {
        let uniforms = UniformSlots::new(device, size_of::<MotionUniforms>() as u64, 1)?;
        let group = slotted_group(
            device,
            "molla::camera motion",
            &self.layout,
            buffers,
            &uniforms,
        );
        Ok(CameraMotionBindings {
            buffers: buffers.map(Clone::clone),
            group,
            uniforms,
        })
    }

    /// Encode one frame. Submit before changing parameters already used by pending commands.
    pub fn encode_prepared(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &CameraMotionBindings,
        params: CameraMotionParams,
    ) -> Result<()> {
        let rays = params.rays;
        if rays.width == 0 || rays.height == 0 || rays.camera_count == 0 {
            return Ok(());
        }
        let uniforms = MotionUniforms {
            width: rays.width,
            height: rays.height,
            camera_count: rays.camera_count,
            lens: rays.lens,
            intrinsics: rays.intrinsics,
            coefficients: rays.coefficients,
            shape_count: params.shape_count,
            body_count: params.body_count,
            channels: params.channels,
            undefined: f32::NAN,
        };
        let offset = bindings
            .uniforms
            .write(queue, 0, bytemuck::bytes_of(&uniforms))?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::camera motion"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bindings.group, &[offset]);
        pass.dispatch_workgroups(
            rays.width.div_ceil(8),
            rays.height.div_ceil(8),
            rays.camera_count,
        );
        Ok(())
    }
}

/// Sensor noise of one camera frame; see `camera_noise.wgsl`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CameraNoiseParams {
    pub width: u32,
    pub height: u32,
    pub camera_count: u32,
    /// Bit 1 colour, bit 2 depth, bit 32 HDR colour.
    pub channels: u32,
    pub seed: u32,
    pub frame: u32,
    pub photons: f32,
    pub read: f32,
    /// Constant and quadratic depth noise terms.
    pub depth: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct NoiseUniforms {
    width: u32,
    height: u32,
    camera_count: u32,
    channels: u32,
    seed: u32,
    frame: u32,
    pad: [u32; 2],
    photons: f32,
    read: f32,
    depth: [f32; 2],
}

/// In-place sensor noise on the colour, HDR colour and depth images of a camera batch.
pub struct CameraNoiseKernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

pub struct CameraNoiseBindings {
    buffers: [wgpu::Buffer; 3],
    group: wgpu::BindGroup,
    uniforms: UniformSlots,
}

impl CameraNoiseBindings {
    pub fn matches(&self, buffers: [&wgpu::Buffer; 3]) -> bool {
        self.buffers.iter().zip(buffers).all(|(a, b)| a == b)
    }
}

impl CameraNoiseKernel {
    pub fn new(device: &wgpu::Device) -> Self {
        let label = "molla::camera noise";
        let layout = slotted_layout(device, label, 3, |_| false);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/camera_noise.wgsl").into()),
        });
        let pipeline = slotted_pipeline(device, label, &layout, &shader, "noise");
        Self { pipeline, layout }
    }

    /// Buffers: packed colour, HDR colour and depth.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        buffers: [&wgpu::Buffer; 3],
    ) -> Result<CameraNoiseBindings> {
        let uniforms = UniformSlots::new(device, size_of::<NoiseUniforms>() as u64, 1)?;
        let group = slotted_group(
            device,
            "molla::camera noise",
            &self.layout,
            buffers,
            &uniforms,
        );
        Ok(CameraNoiseBindings {
            buffers: buffers.map(Clone::clone),
            group,
            uniforms,
        })
    }

    /// Encode one frame. Submit before changing parameters already used by pending commands.
    pub fn encode_prepared(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &CameraNoiseBindings,
        params: CameraNoiseParams,
    ) -> Result<()> {
        if params.width == 0 || params.height == 0 || params.camera_count == 0 {
            return Ok(());
        }
        let uniforms = NoiseUniforms {
            width: params.width,
            height: params.height,
            camera_count: params.camera_count,
            channels: params.channels,
            seed: params.seed,
            frame: params.frame,
            pad: [0; 2],
            photons: params.photons,
            read: params.read,
            depth: params.depth,
        };
        let offset = bindings
            .uniforms
            .write(queue, 0, bytemuck::bytes_of(&uniforms))?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::camera noise"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bindings.group, &[offset]);
        pass.dispatch_workgroups(
            params.width.div_ceil(8),
            params.height.div_ceil(8),
            params.camera_count,
        );
        Ok(())
    }
}
