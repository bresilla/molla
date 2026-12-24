//! Soft vertex-triangle pairs on the GPU, solved inside the VBD iterations.
//!
//! Before a step [`SoftVtContactKernel::gather`] writes swept triangle bounds into the
//! [`SoftBvhGpu`] primitives, refits it and collects every pair the free-flight motion can bring
//! within twice the margin, with the room each particle has toward the pair's division plane
//! and last step's normal force. [`SoftVtContactKernel::binding`] hands the pairs to the VBD
//! kernel. After the step [`SoftVtContactKernel::finish`] records the normal forces of pairs in
//! contact and restores the closing speed of restitutive pairs.

use std::sync::Arc;

use molla_core::{Error, Result};
use molla_sim::{Model, State};

use super::SoftBvhGpu;

const WORKGROUP_SIZE: u32 = 64;
/// Pair entries each particle holds; further pairs of the particle are dropped.
const SLOTS: u32 = 32;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    particle_count: u32,
    tri_count: u32,
    surface_count: u32,
    slots: u32,
    pair_capacity: u32,
    primitive_count: u32,
    pad0: u32,
    pad1: u32,
    dt: f32,
    margin: f32,
    stiffness: f32,
    pad2: f32,
}

/// Device buffers of the pairs of one step, as the VBD kernel binds them.
#[derive(Clone, Debug)]
pub struct SoftPairBinding {
    pub pairs: wgpu::Buffer,
    pub entries: wgpu::Buffer,
    pub entry_count: wgpu::Buffer,
    pub tris: wgpu::Buffer,
    pub slots: u32,
    pub margin: f32,
}

/// Gathers soft vertex-triangle pairs before a VBD step and keeps their loads after it.
pub struct SoftVtContactKernel {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    layouts: [wgpu::BindGroupLayout; 4],
    pipe_swept: wgpu::ComputePipeline,
    pipe_clear_pairs: wgpu::ComputePipeline,
    pipe_gather: wgpu::ComputePipeline,
    pipe_clear_loads: wgpu::ComputePipeline,
    pipe_record: wgpu::ComputePipeline,
    pipe_restitute: wgpu::ComputePipeline,
    surfaces: wgpu::Buffer,
    materials: wgpu::Buffer,
    incident_offsets: wgpu::Buffer,
    incident: wgpu::Buffer,
    pairs: wgpu::Buffer,
    slots: wgpu::Buffer,
    slot_count: wgpu::Buffer,
    load_keys: wgpu::Buffer,
    load_values: wgpu::Buffer,
    load_count: wgpu::Buffer,
    uniforms: wgpu::Buffer,
    /// Output positions and velocities bound while gathering.
    placeholders: [wgpu::Buffer; 2],
    particle_count: u32,
    pair_capacity: u32,
    margin: f32,
}

impl SoftVtContactKernel {
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, model: &Model) -> Result<Self> {
        let particle_count = model.particle_count as u32;
        let pair_capacity = particle_count.saturating_mul(SLOTS / 4).max(1024);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::soft_vt_contact"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("../shaders/soft_vt_geometry.wgsl"),
                    "\n",
                    include_str!("../shaders/soft_vt_contact.wgsl"),
                )
                .into(),
            ),
        });
        let layout = |label: &str, kinds: &[Kind]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &kinds
                    .iter()
                    .enumerate()
                    .map(|(i, kind)| entry(i as u32, *kind))
                    .collect::<Vec<_>>(),
            })
        };
        use Kind::{Read, Uniform, Write};
        let layouts = [
            layout(
                "molla::soft_vt_contact state",
                &[Read, Read, Read, Read, Read, Write, Write],
            ),
            layout("molla::soft_vt_contact topology", &[Read; 5]),
            layout("molla::soft_vt_contact bvh", &[Write, Read, Read, Read]),
            layout(
                "molla::soft_vt_contact pairs",
                &[Write, Write, Write, Write, Write, Write, Uniform],
            ),
        ];
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::soft_vt_contact layout"),
            bind_group_layouts: &layouts.iter().map(Some).collect::<Vec<_>>(),
            immediate_size: 0,
        });
        let make = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("molla::soft_vt_contact"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let surfaces: Vec<[u32; 4]> = model
            .soft_surfaces
            .iter()
            .map(|s| {
                [
                    s.vertex_offset,
                    s.vertex_count,
                    u32::from(s.self_collision),
                    0,
                ]
            })
            .collect();
        let materials: Vec<[f32; 4]> = model
            .soft_surfaces
            .iter()
            .map(|s| [s.friction as f32, s.restitution as f32, 0.0, 0.0])
            .collect();
        let n = particle_count as u64;
        let upload = |label: &str, bytes: &[u8]| {
            let buffer = molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: (bytes.len() as u64).max(16),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }
            );
            if !bytes.is_empty() {
                molla_core::gpu_write_buffer!(queue, &buffer, 0, bytes);
            }
            buffer
        };
        let scratch = |label: &str, size: u64| upload(label, &vec![0u8; size.max(16) as usize]);
        Ok(Self {
            pipe_swept: make("swept_tri_aabbs"),
            pipe_clear_pairs: make("clear_pairs"),
            pipe_gather: make("gather_pairs"),
            pipe_clear_loads: make("clear_loads"),
            pipe_record: make("record_loads"),
            pipe_restitute: make("restitute"),
            surfaces: upload(
                "molla::soft_vt_contact surfaces",
                bytemuck::cast_slice(&surfaces),
            ),
            materials: upload(
                "molla::soft_vt_contact materials",
                bytemuck::cast_slice(&materials),
            ),
            incident_offsets: upload(
                "molla::soft_vt_contact incident offsets",
                bytemuck::cast_slice(&model.soft_vertex_incident_tris_offsets),
            ),
            incident: upload(
                "molla::soft_vt_contact incident",
                bytemuck::cast_slice(&model.soft_vertex_incident_tris),
            ),
            pairs: scratch(
                "molla::soft_vt_contact pairs",
                u64::from(pair_capacity) * 64,
            ),
            slots: scratch("molla::soft_vt_contact slots", n * u64::from(SLOTS) * 4),
            slot_count: scratch("molla::soft_vt_contact slot count", (n + 1) * 4),
            load_keys: scratch("molla::soft_vt_contact load keys", n * u64::from(SLOTS) * 4),
            load_values: scratch(
                "molla::soft_vt_contact load values",
                n * u64::from(SLOTS) * 4,
            ),
            load_count: scratch("molla::soft_vt_contact load count", (n + 1) * 4),
            uniforms: molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("molla::soft_vt_contact uniforms"),
                    size: std::mem::size_of::<Uniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }
            ),
            placeholders: [
                scratch("molla::soft_vt_contact output placeholder", 16),
                scratch("molla::soft_vt_contact output placeholder", 16),
            ],
            layouts,
            device,
            queue,
            particle_count,
            pair_capacity,
            margin: 0.0,
        })
    }

    /// Pairs of the last [`Self::gather`] for the VBD kernel.
    pub fn binding(&self, model: &Model) -> Result<SoftPairBinding> {
        Ok(SoftPairBinding {
            pairs: self.pairs.clone(),
            entries: self.slots.clone(),
            entry_count: self.slot_count.clone(),
            tris: soft_tris(model)?.clone(),
            slots: SLOTS,
            margin: self.margin,
        })
    }

    /// Collects the pairs of a step of length `dt` from `state_in`.
    pub fn gather(
        &mut self,
        model: &Model,
        state_in: &State,
        soft_bvh: &mut SoftBvhGpu,
        margin: f32,
        dt: f32,
    ) -> Result<()> {
        self.margin = margin;
        self.write_uniforms(model, soft_bvh, dt, 0.0);
        let groups = self.groups(model, state_in, None, soft_bvh)?;
        let tri_count = model.soft_surface_tris.len() as u32;
        self.encode(&groups, &[(&self.pipe_swept, tri_count)]);
        soft_bvh.refit(model)?;
        let groups = self.groups(model, state_in, None, soft_bvh)?;
        self.encode(
            &groups,
            &[
                (&self.pipe_clear_pairs, self.particle_count + 1),
                (&self.pipe_gather, self.particle_count),
            ],
        );
        Ok(())
    }

    /// Records the loads of pairs in contact at `state_out`, restitutes its velocities and
    /// returns the number of pairs in contact.
    pub fn finish(
        &mut self,
        model: &Model,
        state_in: &State,
        state_out: &State,
        soft_bvh: &SoftBvhGpu,
        stiffness: f32,
        dt: f32,
    ) -> Result<u32> {
        self.write_uniforms(model, soft_bvh, dt, stiffness);
        let groups = self.groups(model, state_in, Some(state_out), soft_bvh)?;
        self.encode(
            &groups,
            &[
                (&self.pipe_clear_loads, self.particle_count + 1),
                (&self.pipe_record, self.pair_capacity),
            ],
        );
        self.encode(&groups, &[(&self.pipe_restitute, 1)]);
        self.read_count()
    }

    fn write_uniforms(&self, model: &Model, soft_bvh: &SoftBvhGpu, dt: f32, stiffness: f32) {
        let u = Uniforms {
            particle_count: self.particle_count,
            tri_count: model.soft_surface_tris.len() as u32,
            surface_count: model.soft_surfaces.len() as u32,
            slots: SLOTS,
            pair_capacity: self.pair_capacity,
            primitive_count: soft_bvh.tri_count() as u32,
            pad0: 0,
            pad1: 0,
            dt,
            margin: self.margin,
            stiffness,
            pad2: 0.0,
        };
        molla_core::gpu_write_buffer!(self.queue, &self.uniforms, 0, bytemuck::bytes_of(&u));
    }

    fn groups(
        &self,
        model: &Model,
        state_in: &State,
        state_out: Option<&State>,
        soft_bvh: &SoftBvhGpu,
    ) -> Result<[wgpu::BindGroup; 4]> {
        let device = |b: Option<&wgpu::Buffer>, name: &str| {
            b.cloned()
                .ok_or_else(|| Error::Gpu(format!("soft_vt_contact: {name} has no device mirror")))
        };
        let lbvh = soft_bvh.lbvh();
        let sets: [Vec<wgpu::Buffer>; 4] = [
            vec![
                device(state_in.particle_q.device_buffer(), "particle_q")?,
                device(state_in.particle_qd.device_buffer(), "particle_qd")?,
                device(model.particle_inv_mass.device_buffer(), "particle_inv_mass")?,
                device(model.particle_world.device_buffer(), "particle_world")?,
                device(model.gravity.device_buffer(), "gravity")?,
                match state_out {
                    Some(out) => device(out.particle_q.device_buffer(), "output particle_q")?,
                    None => self.placeholders[0].clone(),
                },
                match state_out {
                    Some(out) => device(out.particle_qd.device_buffer(), "output particle_qd")?,
                    None => self.placeholders[1].clone(),
                },
            ],
            vec![
                soft_tris(model)?.clone(),
                self.surfaces.clone(),
                self.materials.clone(),
                self.incident_offsets.clone(),
                self.incident.clone(),
            ],
            vec![
                lbvh.primitive_aabb_buffer().clone(),
                lbvh.nodes_buffer().clone(),
                lbvh.sorted_idx_buffer().clone(),
                lbvh.pair_count_buffer().clone(),
            ],
            vec![
                self.pairs.clone(),
                self.slots.clone(),
                self.slot_count.clone(),
                self.load_keys.clone(),
                self.load_values.clone(),
                self.load_count.clone(),
                self.uniforms.clone(),
            ],
        ];
        let mut out = Vec::with_capacity(4);
        for (layout, buffers) in self.layouts.iter().zip(&sets) {
            out.push(
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("molla::soft_vt_contact bg"),
                    layout,
                    entries: &buffers
                        .iter()
                        .enumerate()
                        .map(|(i, b)| wgpu::BindGroupEntry {
                            binding: i as u32,
                            resource: b.as_entire_binding(),
                        })
                        .collect::<Vec<_>>(),
                }),
            );
        }
        Ok(out.try_into().expect("four bind groups"))
    }

    fn encode(&self, groups: &[wgpu::BindGroup; 4], passes: &[(&wgpu::ComputePipeline, u32)]) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("molla::soft_vt_contact"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("molla::soft_vt_contact"),
                timestamp_writes: None,
            });
            for (i, group) in groups.iter().enumerate() {
                pass.set_bind_group(i as u32, group, &[]);
            }
            for &(pipeline, work) in passes {
                if work == 0 {
                    continue;
                }
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(work.div_ceil(WORKGROUP_SIZE), 1, 1);
            }
        }
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    fn read_count(&self) -> Result<u32> {
        let staging = molla_core::gpu_create_buffer!(
            self.device,
            &wgpu::BufferDescriptor {
                label: Some("molla::soft_vt_contact count staging"),
                size: 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("molla::soft_vt_contact count readback"),
            });
        encoder.copy_buffer_to_buffer(
            &self.load_count,
            u64::from(self.particle_count) * 4,
            &staging,
            0,
            4,
        );
        self.queue.submit(std::iter::once(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Gpu(format!("device poll: {e:?}")))?;
        rx.recv()
            .map_err(|e| Error::Gpu(format!("recv: {e}")))?
            .map_err(|e| Error::Gpu(format!("map: {e:?}")))?;
        let mapped = molla_core::gpu_readback!(slice);
        let count = bytemuck::cast_slice::<u8, u32>(&mapped)[0];
        drop(mapped);
        staging.unmap();
        Ok(count)
    }
}

fn soft_tris(model: &Model) -> Result<&wgpu::Buffer> {
    model.soft_surface_tris_gpu.as_ref().ok_or_else(|| {
        Error::Gpu(
            "soft_vt_contact: soft_surface_tris_gpu missing, call Model::upload_to_device".into(),
        )
    })
}

#[derive(Clone, Copy)]
enum Kind {
    Read,
    Write,
    Uniform,
}

fn entry(binding: u32, kind: Kind) -> wgpu::BindGroupLayoutEntry {
    let ty = match kind {
        Kind::Uniform => wgpu::BufferBindingType::Uniform,
        Kind::Read => wgpu::BufferBindingType::Storage { read_only: true },
        Kind::Write => wgpu::BufferBindingType::Storage { read_only: false },
    };
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
