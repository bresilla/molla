//! Wheel ground forces on the device, one dispatch before every GPU substep.
//!
//! A frame uploads the wheels, the cuboid grounds and the relaxed slips, adds
//! each wheel's ground wrench into `body_f` before every substep, and reads the
//! per-substep samples and the slips back once at its end.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use molla_compute::Engine;
use molla_core::{Error, Result};
use molla_math::{Real, SpatialVector, Vec3};
use molla_sim::State;
use molla_sim::runtime::{BodyHandle, ColliderGeometry, ColliderHandle, RigidScene};
use molla_vehicle::{TireOutput, TireTransient};

use super::{WheelForces, WheelSample, WheelStep, active, invalid, query_ground, wheel_axle};
use crate::articulated_response::ArticulatedResponse;
use crate::tire_gpu::TireTable;

const WORKGROUP_SIZE: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuWheel {
    hub: [f32; 4],
    heading: [f32; 4],
    axle: [f32; 4],
    com: [f32; 4],
    ids: [u32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuGround {
    position: [f32; 4],
    rotation: [f32; 4],
    half: [f32; 4],
    grid: [f32; 4],
    dims: [u32; 4],
    bounds: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuSample {
    force: [f32; 4],
    point: [f32; 4],
    normal: [f32; 4],
    axle: [f32; 4],
    slips: [f32; 4],
    ground: [f32; 4],
    torque: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    count: u32,
    grounds: u32,
    substep: u32,
    _p0: u32,
    dt: f32,
    _p1: [f32; 3],
}

struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layouts: [wgpu::BindGroupLayout; 3],
}

impl Kernel {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::wheel_forces"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("../../shaders/tire_models.wgsl"),
                    include_str!("../../shaders/wheel_forces.wgsl")
                )
                .into(),
            ),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage =
            |binding, read_only| entry(binding, wgpu::BufferBindingType::Storage { read_only });
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let layouts = [
            layout(
                "molla::wheel_forces state",
                &[
                    storage(0, true),
                    storage(1, true),
                    storage(2, false),
                    storage(3, true),
                    storage(4, true),
                    storage(5, true),
                    storage(6, false),
                    storage(7, false),
                ],
            ),
            layout(
                "molla::wheel_forces tyres",
                &[storage(0, true), storage(1, true), storage(2, true)],
            ),
            layout(
                "molla::wheel_forces uniforms",
                &[entry(0, wgpu::BufferBindingType::Uniform)],
            ),
        ];
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::wheel_forces layout"),
            bind_group_layouts: &[Some(&layouts[0]), Some(&layouts[1]), Some(&layouts[2])],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("molla::wheel_forces"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("wheel_forces"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self { pipeline, layouts }
    }
}

/// Device buffers of one frame, kept for the next while its layout holds.
struct Frame {
    wheels: Vec<BodyHandle>,
    grounds: Vec<ColliderHandle>,
    /// Tyre model of each wheel, by address.
    tyre_ids: Vec<usize>,
    friction_len: usize,
    /// Sample slots of the samples buffer.
    capacity: usize,
    _table: TireTable,
    tyres: wgpu::BindGroup,
    wheel_buffer: wgpu::Buffer,
    ground_buffer: wgpu::Buffer,
    friction: wgpu::Buffer,
    transients: wgpu::Buffer,
    samples: wgpu::Buffer,
    base: Option<wgpu::Buffer>,
    stage: Option<wgpu::Buffer>,
    uniforms: wgpu::Buffer,
    substeps: usize,
    sub_dt: Real,
    dispatched: usize,
}

/// Device wheel pass of a world; kept across frames for its pipeline.
#[derive(Default)]
pub(crate) struct DeviceWheels {
    kernel: Option<Arc<Kernel>>,
    frame: Option<Frame>,
    spare: Option<Frame>,
    disabled: bool,
}

fn gpu(engine: &Engine) -> Result<(&wgpu::Device, &wgpu::Queue)> {
    match (engine.device(), engine.queue()) {
        (Some(d), Some(q)) => Ok((d.as_ref(), q.as_ref())),
        _ => Err(Error::Gpu("device wheel forces need a GPU engine".into())),
    }
}

fn storage(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let buffer = molla_core::gpu_create_buffer!(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.len().max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }
    );
    if !bytes.is_empty() {
        molla_core::gpu_write_buffer!(queue, &buffer, 0, bytes);
    }
    buffer
}

fn empty(device: &wgpu::Device, label: &str, size: usize) -> wgpu::Buffer {
    molla_core::gpu_create_buffer!(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }
    )
}

fn vec4(v: Vec3, w: Real) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, w as f32]
}

fn quat4(q: molla_math::Quat) -> [f32; 4] {
    [q.x as f32, q.y as f32, q.z as f32, q.w as f32]
}

fn bind(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

impl WheelForces {
    /// Turns the device wheel pass on or off; it is on by default.
    pub fn set_device(&mut self, enabled: bool) {
        self.device.disabled = !enabled;
    }

    /// Whether the device can evaluate every wheel this frame: built-in tyre
    /// models, no pressure tyres and cuboid grounds only.
    pub(crate) fn device_ready(&self, scene: &RigidScene) -> bool {
        !self.device.disabled
            && !self.wheels.is_empty()
            && !self.grounds.is_empty()
            && self.pressure_states.is_empty()
            && self.height_range.is_some()
            && self
                .wheels
                .values()
                .filter(|w| active(scene, w))
                .all(|w| w.tire.params().is_some())
            && self.grounds.keys().all(|&id| {
                scene
                    .collider(id)
                    .is_some_and(|c| matches!(c.geometry, ColliderGeometry::Cuboid { .. }))
            })
    }

    /// Uploads the wheels, the grounds and the relaxed slips of `step` for a
    /// frame of `substeps` substeps of `sub_dt`. The contact mass of each wheel
    /// comes from `state`, the frame's starting state.
    pub(crate) fn begin_device_frame(
        &mut self,
        engine: &Engine,
        scene: &RigidScene,
        state: &State,
        step: &WheelStep,
        substeps: usize,
        sub_dt: Real,
    ) -> Result<()> {
        let (device, queue) = gpu(engine)?;
        let kernel = self
            .device
            .kernel
            .get_or_insert_with(|| Arc::new(Kernel::new(device)))
            .clone();
        let range = self
            .height_range
            .ok_or_else(|| invalid("device wheels without a ground range"))?;
        let model = scene.model();
        let poses = state.body_q.host()?;
        let coms = model.body_com.host()?;
        let mut response = ArticulatedResponse::new(model, state);
        let grounds: Vec<ColliderHandle> = self.grounds.keys().copied().collect();
        let mut wheels = Vec::new();
        let mut packed = Vec::new();
        let mut params = Vec::new();
        let mut transients = Vec::new();
        let mut tyre_ids = Vec::new();
        for w in self.wheels.values().filter(|w| active(scene, w)) {
            let body = scene
                .body_index(w.body)
                .ok_or_else(|| invalid("missing wheel body"))?
                .index();
            let heading = scene
                .body_index(w.heading_body)
                .ok_or_else(|| invalid("missing wheel heading body"))?
                .index();
            let joint = scene
                .joint_index(w.spin_joint)
                .ok_or_else(|| invalid("missing wheel joint"))?
                .index();
            let pose = poses[body];
            let local_axle = pose.rotation.inverse() * wheel_axle(model, joint, pose.rotation)?;
            let hub = pose.transform_point(w.local_hub);
            let hit = query_ground(
                &mut self.queries,
                scene,
                &self.grounds,
                &self.ground_bounds,
                range,
                hub,
                |_| true,
            )?;
            let contact_mass = match hit {
                Some(hit) => {
                    let center = pose.transform_point(coms[body]);
                    let heading = poses[heading].rotation * w.local_heading.normalize();
                    let rolling =
                        (heading - hit.normal * heading.dot(hit.normal)).normalize_or_zero();
                    let point = hub - hit.normal * w.radius;
                    let mobility = response.quadratic(
                        body,
                        SpatialVector::new(rolling, (point - center).cross(rolling)),
                    )?;
                    if mobility > 0.0 { 1.0 / mobility } else { 0.0 }
                }
                None => 0.0,
            };
            packed.push(GpuWheel {
                hub: vec4(w.local_hub, w.radius),
                heading: vec4(w.local_heading.normalize(), w.spin_sign),
                axle: vec4(local_axle, w.normal_stiffness),
                com: vec4(coms[body], w.normal_damping),
                ids: [body as u32, heading as u32, wheels.len() as u32, 0],
                params: [
                    contact_mass as f32,
                    w.tire.low_speed() as f32,
                    range.0 as f32,
                    range.1 as f32,
                ],
            });
            params.push(
                w.tire
                    .params()
                    .ok_or_else(|| invalid("device wheel without a built-in tyre"))?,
            );
            let t = step.transients.get(&w.body).copied().unwrap_or_default();
            transients.push([t.kappa as f32, t.tan_alpha as f32]);
            tyre_ids.push(Arc::as_ptr(&w.tire) as *const () as usize);
            wheels.push(w.body);
        }
        if wheels.is_empty() {
            self.device.frame = None;
            return Ok(());
        }
        let mut ground_rows = Vec::new();
        let mut friction = Vec::new();
        for &id in &grounds {
            let collider = scene
                .collider(id)
                .ok_or_else(|| invalid("missing terrain collider"))?;
            let ColliderGeometry::Cuboid { half_extents } = collider.geometry else {
                return Err(invalid("device wheels need cuboid grounds"));
            };
            let pose = scene.collider_world_pose(id)?;
            let bounds = self
                .ground_bounds
                .get(&id)
                .ok_or_else(|| invalid("missing ground bounds"))?;
            let (grid, dims) = match &self.grounds[&id].grid {
                Some(g) => {
                    let first = friction.len() as u32;
                    friction.extend(g.values.iter().map(|&v| v as f32));
                    (
                        [
                            g.origin[0] as f32,
                            g.origin[1] as f32,
                            g.cell_size[0] as f32,
                            g.cell_size[1] as f32,
                        ],
                        [g.cols as u32, g.rows as u32, first, 1],
                    )
                }
                None => ([0.0, 0.0, 1.0, 1.0], [0; 4]),
            };
            ground_rows.push(GpuGround {
                position: vec4(pose.position, 0.0),
                rotation: quat4(pose.rotation),
                half: vec4(half_extents, collider.friction),
                grid,
                dims,
                bounds: [
                    bounds.min.x as f32,
                    bounds.min.z as f32,
                    bounds.max.x as f32,
                    bounds.max.z as f32,
                ],
            });
        }
        let slots = substeps * wheels.len();
        let reused = self.device.spare.take().filter(|f| {
            f.tyre_ids == tyre_ids
                && f.grounds == grounds
                && f.friction_len == friction.len()
                && f.capacity >= slots
        });
        let frame = match reused {
            Some(mut f) => {
                for (buffer, bytes) in [
                    (&f.wheel_buffer, bytemuck::cast_slice::<_, u8>(&packed)),
                    (&f.ground_buffer, bytemuck::cast_slice(&ground_rows)),
                    (&f.friction, bytemuck::cast_slice(&friction)),
                    (&f.transients, bytemuck::cast_slice(&transients)),
                ] {
                    if !bytes.is_empty() {
                        molla_core::gpu_write_buffer!(queue, buffer, 0, bytes);
                    }
                }
                f.wheels = wheels;
                f
            }
            None => {
                let table = TireTable::new(device, queue, &params)?;
                let tyres = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("molla::wheel_forces tyres"),
                    layout: &kernel.layouts[1],
                    entries: &[
                        bind(0, &table.models),
                        bind(1, &table.brushes),
                        bind(2, &table.mfs),
                    ],
                });
                Frame {
                    wheels,
                    grounds,
                    tyre_ids,
                    friction_len: friction.len(),
                    capacity: slots,
                    _table: table,
                    tyres,
                    wheel_buffer: storage(
                        device,
                        queue,
                        "molla::wheel_forces wheels",
                        bytemuck::cast_slice(&packed),
                    ),
                    ground_buffer: storage(
                        device,
                        queue,
                        "molla::wheel_forces grounds",
                        bytemuck::cast_slice(&ground_rows),
                    ),
                    friction: storage(
                        device,
                        queue,
                        "molla::wheel_forces friction",
                        bytemuck::cast_slice(&friction),
                    ),
                    transients: storage(
                        device,
                        queue,
                        "molla::wheel_forces transients",
                        bytemuck::cast_slice(&transients),
                    ),
                    samples: empty(
                        device,
                        "molla::wheel_forces samples",
                        slots * size_of::<GpuSample>(),
                    ),
                    base: None,
                    stage: None,
                    uniforms: molla_core::gpu_create_buffer!(
                        device,
                        &wgpu::BufferDescriptor {
                            label: Some("molla::wheel_forces uniforms"),
                            size: size_of::<Uniforms>() as u64,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        }
                    ),
                    substeps,
                    sub_dt,
                    dispatched: 0,
                }
            }
        };
        self.device.frame = Some(Frame {
            substeps,
            sub_dt,
            dispatched: 0,
            ..frame
        });
        Ok(())
    }

    /// Writes `input.body_f` as the frame's applied wrenches plus every wheel's
    /// ground wrench at `input`, for substep `substep`.
    pub(crate) fn dispatch_device(
        &mut self,
        engine: &Engine,
        input: &State,
        substep: usize,
    ) -> Result<()> {
        let (device, queue) = gpu(engine)?;
        let Some(kernel) = self.device.kernel.clone() else {
            return Ok(());
        };
        let Some(frame) = self.device.frame.as_mut() else {
            return Ok(());
        };
        if substep >= frame.substeps {
            return Err(invalid("device wheel substep past its frame"));
        }
        let body_f = input.body_f.device_buffer_current()?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::wheel_forces"),
        });
        if frame
            .base
            .as_ref()
            .is_some_and(|b| b.size() != body_f.size())
        {
            frame.base = None;
        }
        let base = frame.base.get_or_insert_with(|| {
            molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("molla::wheel_forces base wrenches"),
                    size: body_f.size(),
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }
            )
        });
        if frame.dispatched == 0 {
            encoder.copy_buffer_to_buffer(body_f, 0, base, 0, body_f.size());
        } else {
            encoder.copy_buffer_to_buffer(base, 0, body_f, 0, body_f.size());
        }
        let uniforms = Uniforms {
            count: frame.wheels.len() as u32,
            grounds: frame.grounds.len() as u32,
            substep: substep as u32,
            _p0: 0,
            dt: frame.sub_dt as f32,
            _p1: [0.0; 3],
        };
        molla_core::gpu_write_buffer!(queue, &frame.uniforms, 0, bytemuck::bytes_of(&uniforms));
        let state = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::wheel_forces state"),
            layout: &kernel.layouts[0],
            entries: &[
                bind(0, input.body_q.device_buffer_current()?),
                bind(1, input.body_qd.device_buffer_current()?),
                bind(2, body_f),
                bind(3, &frame.wheel_buffer),
                bind(4, &frame.ground_buffer),
                bind(5, &frame.friction),
                bind(6, &frame.transients),
                bind(7, &frame.samples),
            ],
        });
        let uniform_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::wheel_forces uniforms"),
            layout: &kernel.layouts[2],
            entries: &[bind(0, &frame.uniforms)],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("molla::wheel_forces"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, &state, &[]);
            pass.set_bind_group(1, &frame.tyres, &[]);
            pass.set_bind_group(2, &uniform_group, &[]);
            pass.dispatch_workgroups((frame.wheels.len() as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        queue.submit([encoder.finish()]);
        frame.dispatched += 1;
        Ok(())
    }

    /// Closes the device frame: reads the samples of its `completed` substeps
    /// and the relaxed slips back into `step`.
    pub(crate) fn end_device_frame(
        &mut self,
        engine: &Engine,
        step: &mut WheelStep,
        completed: usize,
    ) -> Result<()> {
        let Some(mut frame) = self.device.frame.take() else {
            return Ok(());
        };
        let (device, queue) = gpu(engine)?;
        let count = frame.wheels.len();
        let completed = completed.min(frame.dispatched);
        let sample_bytes = (completed * count * size_of::<GpuSample>()) as u64;
        let slip_bytes = (count * 8) as u64;
        let size = ((frame.capacity * size_of::<GpuSample>()) as u64 + slip_bytes).max(16);
        if frame.stage.as_ref().is_none_or(|s| s.size() < size) {
            frame.stage = Some(molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("molla::wheel_forces readback"),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }
            ));
        }
        let stage = frame
            .stage
            .take()
            .ok_or_else(|| invalid("missing readback buffer"))?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::wheel_forces readback"),
        });
        if sample_bytes > 0 {
            encoder.copy_buffer_to_buffer(&frame.samples, 0, &stage, 0, sample_bytes);
        }
        encoder.copy_buffer_to_buffer(&frame.transients, 0, &stage, sample_bytes, slip_bytes);
        queue.submit([encoder.finish()]);
        let slice = stage.slice(..sample_bytes + slip_bytes);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            sender.send(r).ok();
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Gpu(format!("wheel_forces poll: {e:?}")))?;
        receiver
            .recv()
            .map_err(|e| Error::Gpu(format!("wheel_forces readback: {e:?}")))?
            .map_err(|e| Error::Gpu(format!("wheel_forces map: {e:?}")))?;
        let data = molla_core::gpu_readback!(slice);
        let bytes: &[u8] = &data;
        let samples: &[GpuSample] = bytemuck::cast_slice(&bytes[..sample_bytes as usize]);
        let slips: &[[f32; 2]] = bytemuck::cast_slice(&bytes[sample_bytes as usize..]);
        for substep in 0..completed {
            for (k, &wheel) in frame.wheels.iter().enumerate() {
                let s = &samples[substep * count + k];
                if s.ground[3] < 0.0 {
                    continue;
                }
                let sample = read_sample(wheel, &frame.grounds, s, frame.sub_dt)?;
                step.samples.push(sample);
            }
        }
        for (k, &wheel) in frame.wheels.iter().enumerate() {
            let [kappa, tan_alpha] = slips[k];
            step.transients.insert(
                wheel,
                TireTransient {
                    kappa: Real::from(kappa),
                    tan_alpha: Real::from(tan_alpha),
                },
            );
        }
        drop(data);
        stage.unmap();
        frame.stage = Some(stage);
        self.device.spare = Some(frame);
        Ok(())
    }
}

fn v3(v: [f32; 4]) -> Vec3 {
    Vec3::new(Real::from(v[0]), Real::from(v[1]), Real::from(v[2]))
}

fn read_sample(
    wheel: BodyHandle,
    grounds: &[ColliderHandle],
    s: &GpuSample,
    dt: Real,
) -> Result<WheelSample> {
    let ground = grounds
        .get(s.ground[3] as usize)
        .copied()
        .ok_or_else(|| invalid("device wheel sample outside the grounds"))?;
    let output = if s.point[3] > 0.5 {
        TireOutput {
            in_contact: true,
            force: v3(s.force),
            contact_point: v3(s.point),
            normal: v3(s.normal),
            axle: v3(s.axle),
            aligning_moment: Real::from(s.axle[3]),
            rolling_moment: Real::from(s.torque[3]),
            fz: Real::from(s.force[3]),
            slip_ratio: Real::from(s.slips[0]),
            slip_angle: Real::from(s.slips[1]),
            camber: Real::from(s.slips[2]),
            speed: Real::from(s.slips[3]),
        }
    } else {
        TireOutput::default()
    };
    if !output.force.is_finite() || !output.fz.is_finite() || !output.slip_ratio.is_finite() {
        return Err(Error::Solver("non-finite device tyre force output".into()));
    }
    Ok(WheelSample {
        wheel,
        ground,
        ground_point: v3(s.ground),
        dt,
        normal: v3(s.normal),
        friction: Real::from(s.normal[3]),
        output,
        pressure: None,
    })
}

#[cfg(test)]
#[path = "device_tests.rs"]
mod tests;
