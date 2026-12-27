//! Soft contact pairs on the GPU, solved inside the VBD iterations.
//!
//! Before a step [`SoftVtContactKernel::gather`] writes padded triangle bounds into the
//! [`SoftBvhGpu`] primitives, refits it and pairs every vertex with the triangles and every edge
//! with the edges whose clearance is under two margins, with each particle's room toward the
//! pair's division plane, its travel bound and last step's normal force.
//! [`SoftVtContactKernel::binding`] hands the pairs to the VBD kernel, and
//! [`SoftVtContactKernel::encode_redetect`] gathers them again from the current iterate when the
//! solve raised the capped flag. After the step [`SoftVtContactKernel::finish`] records the
//! normal forces of pairs in contact and restores the closing speed of restitutive pairs.

use std::sync::Arc;

use molla_core::{Error, Result};
use molla_sim::{Model, State};

use super::SoftBvhGpu;

const WORKGROUP_SIZE: u32 = 64;
/// Pair entries each particle holds at first; [`SoftVtContactKernel::finish`] raises it.
const SLOTS: u32 = 32;
/// Lagged loads each load owner keeps; further loads of the owner are dropped.
const LOAD_SLOTS: u32 = 32;
/// Bytes of one pair record.
const PAIR_BYTES: u64 = 80;
const NONE: u32 = u32::MAX;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    particle_count: u32,
    tri_count: u32,
    surface_count: u32,
    slots: u32,
    pair_capacity: u32,
    primitive_count: u32,
    edge_count: u32,
    redetect: u32,
    dt: f32,
    margin: f32,
    stiffness: f32,
    damping: f32,
    load_slots: u32,
    rings: u32,
    pad: [u32; 2],
}

const PLAN: &str = "
@group(0) @binding(0) var<storage, read_write> capped: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> plan: array<u32>;
@group(0) @binding(2) var<uniform> work: vec4<u32>;

@compute @workgroup_size(1)
fn plan_redetect() {
    let on = atomicExchange(&capped[0], 0u) != 0u;
    plan[0] = select(0u, work.x, on);
    plan[1] = 1u;
    plan[2] = 1u;
    plan[3] = select(0u, work.y, on);
    plan[4] = 1u;
    plan[5] = 1u;
}
";

/// Device buffers of the pairs of one step, as the VBD kernel binds them.
#[derive(Clone, Debug)]
pub struct SoftPairBinding {
    pub pairs: wgpu::Buffer,
    pub entries: wgpu::Buffer,
    pub entry_count: wgpu::Buffer,
    pub frames: wgpu::Buffer,
    pub capped: wgpu::Buffer,
    pub slots: u32,
    pub capacity: u32,
    pub margin: f32,
}

/// Bind groups of one step's re-detection from the iterate in its output state.
pub struct RedetectGroups {
    groups: [wgpu::BindGroup; 4],
    plan: wgpu::BindGroup,
}

/// Gathers soft contact pairs before a VBD step, again within it, and keeps their loads after it.
pub struct SoftVtContactKernel {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    layouts: [wgpu::BindGroupLayout; 4],
    plan_layout: wgpu::BindGroupLayout,
    pipe_padded: wgpu::ComputePipeline,
    pipe_clear_pairs: wgpu::ComputePipeline,
    pipe_gather: wgpu::ComputePipeline,
    pipe_gather_edges: wgpu::ComputePipeline,
    pipe_frames: wgpu::ComputePipeline,
    pipe_clear_loads: wgpu::ComputePipeline,
    pipe_record: wgpu::ComputePipeline,
    pipe_restitute: wgpu::ComputePipeline,
    pipe_plan: wgpu::ComputePipeline,
    surfaces: wgpu::Buffer,
    materials: wgpu::Buffer,
    edges: wgpu::Buffer,
    tri_edges: wgpu::Buffer,
    ring_offsets: wgpu::Buffer,
    ring: wgpu::Buffer,
    pairs: wgpu::Buffer,
    slots: wgpu::Buffer,
    slot_count: wgpu::Buffer,
    load_keys: wgpu::Buffer,
    load_values: wgpu::Buffer,
    load_count: wgpu::Buffer,
    clearance: wgpu::Buffer,
    frames: wgpu::Buffer,
    capped: wgpu::Buffer,
    indirect: wgpu::Buffer,
    work: wgpu::Buffer,
    uniforms: wgpu::Buffer,
    redetect_uniforms: wgpu::Buffer,
    /// Output positions and velocities bound while gathering.
    placeholders: [wgpu::Buffer; 2],
    particle_count: u32,
    edge_count: u32,
    slot_capacity: u32,
    pair_capacity: u32,
    margin: f32,
    rings: bool,
}

impl SoftVtContactKernel {
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, model: &Model) -> Result<Self> {
        let particle_count = model.particle_count as u32;
        let edge_count = model.soft_surface_edges.len() as u32;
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
            layout("molla::soft_vt_contact topology", &[Read; 7]),
            layout("molla::soft_vt_contact bvh", &[Write, Read, Read, Read]),
            layout(
                "molla::soft_vt_contact pairs",
                &[
                    Write, Write, Write, Write, Write, Write, Uniform, Write, Write, Write,
                ],
            ),
        ];
        let plan_layout = layout("molla::soft_vt_contact plan", &[Write, Write, Uniform]);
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
        let plan_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::soft_vt_contact plan"),
            source: wgpu::ShaderSource::Wgsl(PLAN.into()),
        });
        let plan_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::soft_vt_contact plan layout"),
            bind_group_layouts: &[Some(&plan_layout)],
            immediate_size: 0,
        });
        let pipe_plan = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("molla::soft_vt_contact plan"),
            layout: Some(&plan_pipeline_layout),
            module: &plan_shader,
            entry_point: Some("plan_redetect"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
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
        let (edges, tri_edges) = edge_tables(model);
        let n = u64::from(particle_count);
        let owners = n + u64::from(edge_count);
        let upload = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
            let buffer = molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: (bytes.len() as u64).max(16),
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }
            );
            if !bytes.is_empty() {
                molla_core::gpu_write_buffer!(queue, &buffer, 0, bytes);
            }
            buffer
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let scratch =
            |label: &str, size: u64| upload(label, &vec![0u8; size.max(16) as usize], storage);
        let uniform = |label: &str| {
            molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: std::mem::size_of::<Uniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }
            )
        };
        let work = [
            (particle_count + 2).div_ceil(WORKGROUP_SIZE),
            edge_count.div_ceil(WORKGROUP_SIZE),
            0,
            0,
        ];
        Ok(Self {
            pipe_padded: make("padded_tri_aabbs"),
            pipe_clear_pairs: make("clear_pairs"),
            pipe_gather: make("gather_pairs"),
            pipe_gather_edges: make("gather_edges"),
            pipe_frames: make("finalize_frames"),
            pipe_clear_loads: make("clear_loads"),
            pipe_record: make("record_loads"),
            pipe_restitute: make("restitute"),
            pipe_plan,
            surfaces: upload(
                "molla::soft_vt_contact surfaces",
                bytemuck::cast_slice(&surfaces),
                storage,
            ),
            materials: upload(
                "molla::soft_vt_contact materials",
                bytemuck::cast_slice(&materials),
                storage,
            ),
            edges: upload(
                "molla::soft_vt_contact edges",
                bytemuck::cast_slice(&edges),
                storage,
            ),
            tri_edges: upload(
                "molla::soft_vt_contact triangle edges",
                bytemuck::cast_slice(&tri_edges),
                storage,
            ),
            ring_offsets: upload(
                "molla::soft_vt_contact ring offsets",
                bytemuck::cast_slice(&model.soft_vertex_ring_offsets),
                storage,
            ),
            ring: upload(
                "molla::soft_vt_contact rings",
                bytemuck::cast_slice(&model.soft_vertex_ring),
                storage,
            ),
            pairs: scratch(
                "molla::soft_vt_contact pairs",
                u64::from(pair_capacity) * PAIR_BYTES,
            ),
            slots: scratch("molla::soft_vt_contact slots", n * u64::from(SLOTS) * 4),
            slot_count: upload(
                "molla::soft_vt_contact slot count",
                &vec![0u8; ((n + 2) * 4).max(16) as usize],
                storage | wgpu::BufferUsages::COPY_SRC,
            ),
            load_keys: scratch(
                "molla::soft_vt_contact load keys",
                owners * u64::from(LOAD_SLOTS) * 4,
            ),
            load_values: scratch(
                "molla::soft_vt_contact load values",
                owners * u64::from(LOAD_SLOTS) * 8,
            ),
            load_count: upload(
                "molla::soft_vt_contact load count",
                &vec![0u8; ((owners + 1) * 4).max(16) as usize],
                storage | wgpu::BufferUsages::COPY_SRC,
            ),
            clearance: scratch("molla::soft_vt_contact clearance", n * 4),
            frames: scratch("molla::soft_vt_contact frames", n * 16),
            capped: scratch("molla::soft_vt_contact capped", 16),
            indirect: upload(
                "molla::soft_vt_contact redetect dispatch",
                &[0u8; 32],
                storage | wgpu::BufferUsages::INDIRECT,
            ),
            work: upload(
                "molla::soft_vt_contact redetect work",
                bytemuck::cast_slice(&work),
                wgpu::BufferUsages::UNIFORM,
            ),
            uniforms: uniform("molla::soft_vt_contact uniforms"),
            redetect_uniforms: uniform("molla::soft_vt_contact redetect uniforms"),
            placeholders: [
                scratch("molla::soft_vt_contact output placeholder", 16),
                scratch("molla::soft_vt_contact output placeholder", 16),
            ],
            layouts,
            plan_layout,
            device,
            queue,
            particle_count,
            edge_count,
            slot_capacity: SLOTS,
            pair_capacity,
            margin: 0.0,
            rings: true,
        })
    }

    /// Whether self-colliding surfaces keep the model's self-contact rings apart, or only
    /// incident primitives.
    pub fn set_rings(&mut self, rings: bool) {
        self.rings = rings;
    }

    /// Pairs of the last [`Self::gather`] for the VBD kernel.
    pub fn binding(&self) -> SoftPairBinding {
        SoftPairBinding {
            pairs: self.pairs.clone(),
            entries: self.slots.clone(),
            entry_count: self.slot_count.clone(),
            frames: self.frames.clone(),
            capped: self.capped.clone(),
            slots: self.slot_capacity,
            capacity: self.pair_capacity,
            margin: self.margin,
        }
    }

    /// Collects the pairs of a step of length `dt` with linear damping `damping` from
    /// `state_in`.
    pub fn gather(
        &mut self,
        model: &Model,
        state_in: &State,
        soft_bvh: &mut SoftBvhGpu,
        margin: f32,
        dt: f32,
        damping: f32,
    ) -> Result<()> {
        self.margin = margin;
        self.write_uniforms(&self.uniforms, model, soft_bvh, dt, 0.0, damping, false);
        self.write_uniforms(
            &self.redetect_uniforms,
            model,
            soft_bvh,
            dt,
            0.0,
            damping,
            true,
        );
        let groups = self.groups(model, state_in, None, soft_bvh, &self.uniforms)?;
        let tri_count = model.soft_surface_tris.len() as u32;
        self.encode(&groups, &[(&self.pipe_padded, tri_count)]);
        soft_bvh.refit(model)?;
        self.encode(
            &groups,
            &[
                (&self.pipe_clear_pairs, self.particle_count + 2),
                (&self.pipe_gather, self.particle_count),
                (&self.pipe_gather_edges, self.edge_count),
                (&self.pipe_frames, self.particle_count),
            ],
        );
        Ok(())
    }

    /// Bind groups for [`Self::encode_redetect`] within the step from `state_in` to
    /// `state_out`.
    pub fn redetect_groups(
        &self,
        model: &Model,
        state_in: &State,
        state_out: &State,
        soft_bvh: &SoftBvhGpu,
    ) -> Result<RedetectGroups> {
        let groups = self.groups(
            model,
            state_in,
            Some(state_out),
            soft_bvh,
            &self.redetect_uniforms,
        )?;
        let plan = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::soft_vt_contact plan bg"),
            layout: &self.plan_layout,
            entries: &[&self.capped, &self.indirect, &self.work]
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        Ok(RedetectGroups { groups, plan })
    }

    /// Encodes a gather from the iterate of the output state with zero reach, run only when the
    /// solve raised the capped flag since the last detection.
    pub fn encode_redetect(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        model: &Model,
        redetect: &RedetectGroups,
        soft_bvh: &SoftBvhGpu,
    ) -> Result<()> {
        let tri_count = model.soft_surface_tris.len() as u32;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("molla::soft_vt_contact redetect plan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_plan);
            pass.set_bind_group(0, &redetect.plan, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            for (i, group) in redetect.groups.iter().enumerate() {
                pass.set_bind_group(i as u32, group, &[]);
            }
            if tri_count > 0 {
                pass.set_pipeline(&self.pipe_padded);
                pass.dispatch_workgroups(tri_count.div_ceil(WORKGROUP_SIZE), 1, 1);
            }
        }
        if tri_count > 0 {
            soft_bvh.lbvh().encode_refit_bounds(encoder, tri_count)?;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("molla::soft_vt_contact redetect"),
            timestamp_writes: None,
        });
        for (i, group) in redetect.groups.iter().enumerate() {
            pass.set_bind_group(i as u32, group, &[]);
        }
        for (pipeline, offset) in [
            (&self.pipe_clear_pairs, 0),
            (&self.pipe_gather, 0),
            (&self.pipe_gather_edges, 12),
            (&self.pipe_frames, 0),
        ] {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups_indirect(&self.indirect, offset);
        }
        Ok(())
    }

    /// Records the loads of pairs in contact at `state_out`, restitutes its velocities and
    /// returns the number of pairs in contact. When the last detection filled more than three
    /// quarters of the pair capacity or of a particle's entries, both grow to twice the demand
    /// for the next step.
    pub fn finish(
        &mut self,
        model: &Model,
        state_in: &State,
        state_out: &State,
        soft_bvh: &SoftBvhGpu,
        stiffness: f32,
        dt: f32,
    ) -> Result<u32> {
        self.write_uniforms(&self.uniforms, model, soft_bvh, dt, stiffness, 0.0, false);
        let groups = self.groups(model, state_in, Some(state_out), soft_bvh, &self.uniforms)?;
        self.encode(
            &groups,
            &[
                (
                    &self.pipe_clear_loads,
                    self.particle_count + self.edge_count + 1,
                ),
                (&self.pipe_record, self.pair_capacity),
            ],
        );
        // One invocation walks every pair in order.
        if model.soft_surfaces.iter().any(|s| s.restitution > 0.0) {
            self.encode(&groups, &[(&self.pipe_restitute, 1)]);
        }
        let words = self.read_words(&[
            (&self.load_count, self.particle_count + self.edge_count),
            (&self.slot_count, self.particle_count),
            (&self.slot_count, self.particle_count + 1),
        ])?;
        self.grow(words[1], words[2]);
        Ok(words[0])
    }

    /// Reallocates the pair records for twice `pairs` and the per-particle entries for twice
    /// `entries` when either exceeds three quarters of its capacity.
    fn grow(&mut self, pairs: u32, entries: u32) {
        let full = |demand: u32, capacity: u32| u64::from(demand) * 4 > u64::from(capacity) * 3;
        let scratch = |label: &str, size: u64| {
            molla_core::gpu_create_buffer!(
                self.device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: size.max(16),
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }
            )
        };
        if full(pairs, self.pair_capacity) {
            self.pair_capacity = pairs.saturating_mul(2);
            self.pairs = scratch(
                "molla::soft_vt_contact pairs",
                u64::from(self.pair_capacity) * PAIR_BYTES,
            );
        }
        if full(entries, self.slot_capacity) {
            self.slot_capacity = entries.saturating_mul(2).next_power_of_two();
            self.slots = scratch(
                "molla::soft_vt_contact slots",
                u64::from(self.particle_count) * u64::from(self.slot_capacity) * 4,
            );
        }
    }

    /// Pairs of the last gather or re-detection, before the capacity cut.
    pub fn pair_count(&self) -> Result<u32> {
        Ok(self.read_words(&[(&self.slot_count, self.particle_count)])?[0])
    }

    #[allow(clippy::too_many_arguments)]
    fn write_uniforms(
        &self,
        target: &wgpu::Buffer,
        model: &Model,
        soft_bvh: &SoftBvhGpu,
        dt: f32,
        stiffness: f32,
        damping: f32,
        redetect: bool,
    ) {
        let u = Uniforms {
            particle_count: self.particle_count,
            tri_count: model.soft_surface_tris.len() as u32,
            surface_count: model.soft_surfaces.len() as u32,
            slots: self.slot_capacity,
            pair_capacity: self.pair_capacity,
            primitive_count: soft_bvh.tri_count() as u32,
            edge_count: self.edge_count,
            redetect: u32::from(redetect),
            dt,
            margin: self.margin,
            stiffness,
            damping,
            load_slots: LOAD_SLOTS,
            rings: u32::from(self.rings),
            pad: [0; 2],
        };
        molla_core::gpu_write_buffer!(self.queue, target, 0, bytemuck::bytes_of(&u));
    }

    fn groups(
        &self,
        model: &Model,
        state_in: &State,
        state_out: Option<&State>,
        soft_bvh: &SoftBvhGpu,
        uniforms: &wgpu::Buffer,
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
                self.edges.clone(),
                self.tri_edges.clone(),
                self.ring_offsets.clone(),
                self.ring.clone(),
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
                uniforms.clone(),
                self.clearance.clone(),
                self.frames.clone(),
                self.capped.clone(),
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

    /// Reads word `index` of each buffer in `words` in one readback.
    fn read_words(&self, words: &[(&wgpu::Buffer, u32)]) -> Result<Vec<u32>> {
        let staging = molla_core::gpu_create_buffer!(
            self.device,
            &wgpu::BufferDescriptor {
                label: Some("molla::soft_vt_contact count staging"),
                size: 4 * words.len() as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("molla::soft_vt_contact count readback"),
            });
        for (k, (buffer, index)) in words.iter().enumerate() {
            encoder.copy_buffer_to_buffer(buffer, u64::from(*index) * 4, &staging, 4 * k as u64, 4);
        }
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
        let values = bytemuck::cast_slice::<u8, u32>(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        Ok(values)
    }
}

/// Per soft edge its ends, lowest containing triangle and surface; per soft triangle its edges.
fn edge_tables(model: &Model) -> (Vec<[u32; 4]>, Vec<[u32; 4]>) {
    let edges = &model.soft_surface_edges;
    let mut lookup = std::collections::HashMap::with_capacity(edges.len());
    let mut table: Vec<[u32; 4]> = edges.iter().map(|e| [e[0], e[1], NONE, 0]).collect();
    for (s, surface) in model.soft_surfaces.iter().enumerate() {
        let lo = surface.edge_offset as usize;
        for row in &mut table[lo..lo + surface.edge_count as usize] {
            row[3] = s as u32;
        }
    }
    for (i, e) in edges.iter().enumerate() {
        lookup.insert((e[0].min(e[1]), e[0].max(e[1])), i as u32);
    }
    let tri_edges = model
        .soft_surface_tris
        .iter()
        .enumerate()
        .map(|(t, tri)| {
            let mut row = [NONE; 4];
            for (k, (a, b)) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]
                .into_iter()
                .enumerate()
            {
                if let Some(&e) = lookup.get(&(a.min(b), a.max(b))) {
                    row[k] = e;
                    let owner = &mut table[e as usize][2];
                    *owner = (*owner).min(t as u32);
                }
            }
            row
        })
        .collect();
    (table, tri_edges)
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
