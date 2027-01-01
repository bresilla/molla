//! GPU granular world: buffers, pipelines and stepping.

mod grains;
mod ground;
mod off_card;
mod shader;
#[cfg(test)]
mod sort_tests;
#[cfg(test)]
mod variation_tests;

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};
use molla_compute::Engine;
use molla_compute_primitives::{RadixSortDispatch, RadixSortKernel};
use molla_core::{Error, Result};

use self::grains::{GrainCopy, Grains, Reorder, STRIDES, encode_copy};
use self::ground::CardGround;
use crate::body::{Body, BodyId, GpuBody};
use crate::collider::{Collider, ColliderShape, GpuCollider, HOLDING_CELLS, ThinCollider, Wrench};
use crate::config::GranularConfig;
use crate::emitter::{Emitter, EmitterState, box_lattice, nozzle_layer};
use crate::grid::{BlockGrid, COUNTERS, GridUsage, grown_capacity};
use crate::material::{GranularMaterial, YieldSurface};
use crate::sdf::{GpuSdfHead, SdfGrid, SdfId};
use crate::{GrainStrain, MAX_TAG, MaterialId, Particle};

mod saved;

const WG: u32 = 128;
const MAX_MATERIALS: usize = 16;
/// The material word of a grain holds its material plus this many times its variation code.
const CODES: u32 = 256;
const _: () = assert!(MAX_MATERIALS <= CODES as usize);
const MAX_COLLIDERS: usize = 64;
const PARAM_STRIDE: u64 = 256;
const SORT_BUCKET: u32 = 1 << 15;
const SUBMIT_CHUNK: u32 = 16;

/// Handle to an emitter of a [`GranularWorld`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EmitterId(pub usize);

/// GPU engine for granular work, with native float atomics when the adapter has them.
pub fn engine() -> Result<Engine> {
    let atomics = wgpu::Features::SHADER_FLOAT32_ATOMIC;
    Engine::new_gpu_with_features(atomics | wgpu::Features::TIMESTAMP_QUERY)
        .or_else(|_| Engine::new_gpu_with_features(atomics))
        .or_else(|_| Engine::new_gpu())
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Params {
    origin: [f32; 3],
    dx: f32,
    dims: [u32; 3],
    count: u32,
    gravity: [f32; 3],
    dt: f32,
    domain_min: [f32; 3],
    inv_dx: f32,
    domain_max: [f32; 3],
    wall_friction: f32,
    particle_volume: f32,
    time: f32,
    colliders: u32,
    sort_len: u32,
    table_mask: u32,
    floor_friction: f32,
    bodies: u32,
    capacity: u32,
    mirror: u32,
    exact: u32,
    pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuMaterial {
    elastic: [f32; 4],
    hardening: [f32; 4],
    cohesion: [f32; 4],
    spread: [f32; 4],
    tear: [f32; 4],
}

impl GpuMaterial {
    fn new(m: &GranularMaterial, noise: f32) -> Self {
        let (mu, lambda) = m.lame();
        let hardening = m
            .hardening
            .map_or([-1.0, 0.0, 0.0, 0.0], |h| [h.h0, h.h1, h.h2, h.h3]);
        Self {
            elastic: [mu, lambda, m.density, m.friction_angle],
            hardening,
            cohesion: [
                m.cohesion,
                m.tensile_strength,
                f32::from(u8::from(m.yield_surface == YieldSurface::DruckerPrager)),
                m.tear_strain.map_or(0.0, |q| 1.0 / q),
            ],
            spread: m
                .variation
                .map_or([0.0; 4], |v| [v.log_spread(), v.friction, v.density, 0.0]),
            tear: [
                m.tear_pressure.map_or(0.0, |p| 1.0 / p),
                m.loose_density.map_or(0.0, |s| s * m.density),
                noise,
                0.0,
            ],
        }
    }
}

/// Host state at the start of a step, restored when the step outgrows the grid.
struct Checkpoint {
    count: u32,
    next_id: u32,
    substeps: u64,
    time: f64,
    colliders: Vec<Collider>,
    bodies: Vec<Body>,
    body_loads: Vec<Wrench>,
    emitters: Vec<(Emitter, EmitterState)>,
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    molla_core::gpu_create_buffer!(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }
    )
}

/// Bind group 0: params at a dynamic offset, materials, colliders, SDF grids,
/// bodies, the ground at rest and the tile counters.
fn params_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: [&wgpu::Buffer; 8],
) -> wgpu::BindGroup {
    let mut entries = vec![wgpu::BindGroupEntry {
        binding: 0,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: buffers[0],
            offset: 0,
            size: wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64),
        }),
    }];
    for (b, buffer) in buffers.iter().enumerate().skip(1) {
        entries.push(wgpu::BindGroupEntry {
            binding: b as u32,
            resource: buffer.as_entire_binding(),
        });
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("granular params"),
        layout,
        entries: &entries,
    })
}

fn layout_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

/// The bindings of the grains for each of their turns.
fn particle_groups(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    grains: &Grains,
) -> [wgpu::BindGroup; 3] {
    [0, 1, 2].map(|turn| bind_group(device, layout, &grains.buffers_at(turn)))
}

fn bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("granular"),
        layout,
        entries: &entries,
    })
}

fn shader_prelude(native: bool) -> &'static str {
    if native {
        "alias GridAtom = atomic<f32>;\n\
         fn grid_add(i: u32, v: f32) { atomicAdd(&grid[i], v); }\n\
         fn grid_get(i: u32) -> f32 { return atomicLoad(&grid[i]); }\n\
         fn grid_zero(i: u32) { atomicStore(&grid[i], 0.0); }\n\
         fn wrench_add(i: u32, v: f32) { atomicAdd(&wrench[i], v); }\n\
         fn wrench_get(i: u32) -> f32 { return atomicLoad(&wrench[i]); }\n"
    } else {
        "alias GridAtom = atomic<u32>;\n\
         fn grid_add(i: u32, v: f32) {\n\
             var old = atomicLoad(&grid[i]);\n\
             loop {\n\
                 let r = atomicCompareExchangeWeak(&grid[i], old, bitcast<u32>(bitcast<f32>(old) + v));\n\
                 if r.exchanged { break; }\n\
                 old = r.old_value;\n\
             }\n\
         }\n\
         fn grid_get(i: u32) -> f32 { return bitcast<f32>(atomicLoad(&grid[i])); }\n\
         fn grid_zero(i: u32) { atomicStore(&grid[i], 0u); }\n\
         fn wrench_get(i: u32) -> f32 { return bitcast<f32>(atomicLoad(&wrench[i])); }\n\
         fn wrench_add(i: u32, v: f32) {\n\
             var old = atomicLoad(&wrench[i]);\n\
             loop {\n\
                 let r = atomicCompareExchangeWeak(&wrench[i], old, bitcast<u32>(bitcast<f32>(old) + v));\n\
                 if r.exchanged { break; }\n\
                 old = r.old_value;\n\
             }\n\
         }\n"
    }
}

struct Pipelines {
    mark: wgpu::ComputePipeline,
    assign: wgpu::ComputePipeline,
    args: wgpu::ComputePipeline,
    link: wgpu::ComputePipeline,
    p2g: wgpu::ComputePipeline,
    grid: wgpu::ComputePipeline,
    g2p: wgpu::ComputePipeline,
    /// With the parts for tight bodies, from the first one on.
    g2p_tight: Option<wgpu::ComputePipeline>,
    layout: wgpu::PipelineLayout,
    body: wgpu::ComputePipeline,
    keys: wgpu::ComputePipeline,
    tops: wgpu::ComputePipeline,
    activity: wgpu::ComputePipeline,
    leaving: wgpu::ComputePipeline,
}

/// Particle reordering by grid block through the shared radix sort.
struct Sorter {
    kernel: RadixSortKernel,
    keys: wgpu::Buffer,
    ids: wgpu::Buffer,
    prepared: Option<(u32, RadixSortDispatch)>,
}

/// A granular medium simulated on the GPU.
pub struct GranularWorld {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    config: GranularConfig,
    native_atomics: bool,
    materials: Vec<GranularMaterial>,
    material_buf: wgpu::Buffer,
    collider_buf: wgpu::Buffer,
    body_buf: wgpu::Buffer,
    params: wgpu::Buffer,
    grains: Grains,
    grid: BlockGrid,
    layout_grid: wgpu::BindGroupLayout,
    layout_particles: wgpu::BindGroupLayout,
    layout_sort: wgpu::BindGroupLayout,
    peak_blocks: u32,
    blocks_stale: bool,
    wrench: wgpu::Buffer,
    layout_params: wgpu::BindGroupLayout,
    bg_params: wgpu::BindGroup,
    sdfs: Vec<SdfGrid>,
    sdf_deepest: Vec<f32>,
    thin_warned: Vec<ThinCollider>,
    sdf_heads: wgpu::Buffer,
    sdf_values: wgpu::Buffer,
    ground: CardGround,
    /// By the turn of the grains.
    bg_particles: [wgpu::BindGroup; 3],
    bg_grid: wgpu::BindGroup,
    bg_sort: wgpu::BindGroup,
    reorder: Reorder,
    pipelines: Pipelines,
    sorter: Sorter,
    colliders: Vec<Collider>,
    bodies: Vec<Body>,
    body_loads: Vec<Wrench>,
    emitters: Vec<(Emitter, EmitterState)>,
    count: u32,
    next_id: u32,
    time: f64,
    substeps: u64,
    wrench_time: f32,
    /// Upward impulse on every collider and body since the last look, N s, and
    /// the time it took; `None` while nobody asks for it.
    pushes: Option<(Vec<f32>, f32)>,
    backup: Option<GrainCopy>,
    redone_steps: u32,
    /// Why no further step is possible.
    stopped: Option<String>,
    /// Room for grains and blocks of the grid to make again while the grains are off the card.
    away: Option<(u64, u32)>,
}

impl GranularWorld {
    /// World with `material` as [`MaterialId(0)`](MaterialId).
    pub fn new(
        engine: &Engine,
        config: GranularConfig,
        material: GranularMaterial,
    ) -> Result<Self> {
        config.validate()?;
        material.validate()?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("granular world needs a GPU engine".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("granular world needs a GPU engine".into()))?
            .clone();
        let native_atomics = device
            .features()
            .contains(wgpu::Features::SHADER_FLOAT32_ATOMIC);
        let limits = device.limits();
        let capacity = u64::from(config.max_particles);
        if capacity * 48 > limits.max_storage_buffer_binding_size {
            return Err(Error::Gpu(format!(
                "granular buffers exceed the device binding limit of {} bytes",
                limits.max_storage_buffer_binding_size
            )));
        }

        let source = shader::source(shader_prelude(native_atomics), false);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::granular"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let layout_params = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("granular params"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<Params>() as u64
                        ),
                    },
                    count: None,
                },
                layout_entry(1, true),
                layout_entry(2, false),
                layout_entry(3, true),
                layout_entry(4, true),
                layout_entry(5, false),
                layout_entry(6, true),
                layout_entry(7, false),
            ],
        });
        let layout_particles = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("granular particles"),
            entries: &(0..6).map(|b| layout_entry(b, false)).collect::<Vec<_>>(),
        });
        let layout_grid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("granular grid"),
            entries: &(0..8).map(|b| layout_entry(b, false)).collect::<Vec<_>>(),
        });
        let layout_sort = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("granular sort"),
            entries: &(0..2).map(|b| layout_entry(b, false)).collect::<Vec<_>>(),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("granular"),
            bind_group_layouts: &[
                Some(&layout_params),
                Some(&layout_particles),
                Some(&layout_grid),
                Some(&layout_sort),
            ],
            immediate_size: 0,
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = Pipelines {
            mark: pipeline("mark_blocks"),
            assign: pipeline("assign_slots"),
            args: pipeline("grid_args"),
            link: pipeline("link_blocks"),
            p2g: pipeline("p2g"),
            grid: pipeline("grid_update"),
            g2p: pipeline("g2p"),
            g2p_tight: None,
            body: pipeline("body_update"),
            keys: pipeline("sort_keys"),
            tops: pipeline("column_tops"),
            activity: pipeline("tile_activity"),
            leaving: pipeline("leaving_keys"),
            layout: pipeline_layout,
        };

        let params = molla_core::gpu_create_buffer!(
            device,
            &wgpu::BufferDescriptor {
                label: Some("granular params"),
                size: PARAM_STRIDE * u64::from(SUBMIT_CHUNK),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }
        );
        let material_buf = storage(
            &device,
            "granular materials",
            (MAX_MATERIALS * std::mem::size_of::<GpuMaterial>()) as u64,
        );
        let collider_buf = storage(
            &device,
            "granular colliders",
            (MAX_COLLIDERS * std::mem::size_of::<GpuCollider>()) as u64,
        );
        let grains = Grains::new(&device, capacity);
        let grid = BlockGrid::new(&device, config.block_capacity);
        let wrench = storage(
            &device,
            "granular wrench",
            ((MAX_COLLIDERS + 1) * 32) as u64,
        );
        let sort_keys = storage(&device, "granular sort keys", capacity * 4);
        let sort_ids = storage(&device, "granular sort ids", capacity * 4);

        let body_buf = storage(
            &device,
            "granular bodies",
            (MAX_COLLIDERS * std::mem::size_of::<GpuBody>()) as u64,
        );
        let sdf_heads = storage(&device, "granular sdf heads", 32);
        let sdf_values = storage(&device, "granular sdf values", 16);
        let ground = CardGround::new(&device);
        let bg_params = params_bind_group(
            &device,
            &layout_params,
            [
                &params,
                &material_buf,
                &collider_buf,
                &sdf_heads,
                &sdf_values,
                &body_buf,
                &ground.words,
                &ground.tiles,
            ],
        );
        let bg_particles = particle_groups(&device, &layout_particles, &grains);
        let bg_grid = grid.bind_group(&device, &layout_grid, &wrench);
        let bg_sort = bind_group(&device, &layout_sort, &[&sort_keys, &sort_ids]);
        let reorder = Reorder::new(&device, &module, &layout_params, &grains, &sort_ids);
        let kernel = RadixSortKernel::new(device.clone(), queue.clone(), SORT_BUCKET as usize)?;

        let mut world = Self {
            device,
            queue,
            config,
            native_atomics,
            materials: Vec::new(),
            material_buf,
            collider_buf,
            body_buf,
            params,
            grains,
            grid,
            layout_grid,
            layout_particles,
            layout_sort,
            peak_blocks: 0,
            blocks_stale: true,
            wrench,
            layout_params,
            bg_params,
            sdfs: Vec::new(),
            sdf_deepest: Vec::new(),
            thin_warned: Vec::new(),
            sdf_heads,
            sdf_values,
            ground,
            bg_particles,
            bg_grid,
            bg_sort,
            reorder,
            pipelines,
            sorter: Sorter {
                kernel,
                keys: sort_keys,
                ids: sort_ids,
                prepared: None,
            },
            colliders: Vec::new(),
            bodies: Vec::new(),
            body_loads: Vec::new(),
            emitters: Vec::new(),
            count: 0,
            next_id: 0,
            time: 0.0,
            substeps: 0,
            wrench_time: 0.0,
            pushes: None,
            backup: None,
            redone_steps: 0,
            stopped: None,
            away: None,
        };
        world.add_material(material)?;
        Ok(world)
    }

    pub fn config(&self) -> &GranularConfig {
        &self.config
    }

    /// Whether grid transfers use native `f32` atomics instead of compare-exchange loops.
    pub fn uses_native_atomics(&self) -> bool {
        self.native_atomics
    }

    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    pub fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }

    /// Particles held, the frozen grains at the edge of ground at rest included.
    pub fn particle_count(&self) -> u32 {
        self.count
    }

    /// Simulated time, s.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Substeps advanced since creation.
    pub fn substeps(&self) -> u64 {
        self.substeps
    }

    /// Per-particle `vec4<f32>` positions with the tag in `w`, valid for the first
    /// [`particle_count`](Self::particle_count) entries. The buffer changes when
    /// particles are reordered, so fetch it again after every step.
    pub fn position_buffer(&self) -> &wgpu::Buffer {
        &self.grains.x
    }

    /// Per-particle `vec4<f32>` velocities, same order as [`position_buffer`](Self::position_buffer).
    pub fn velocity_buffer(&self) -> &wgpu::Buffer {
        &self.grains.v
    }

    /// Per-particle `u32` spawn ids, same order as [`position_buffer`](Self::position_buffer).
    pub fn id_buffer(&self) -> &wgpu::Buffer {
        &self.grains.id
    }

    /// Sparse grid occupancy of the last step and the memory held by grid and particles.
    pub fn grid_usage(&self) -> GridUsage {
        let particles = u64::from(self.config.max_particles);
        GridUsage {
            peak_blocks: self.peak_blocks,
            capacity_blocks: self.grid.capacity,
            grid_bytes: self.grid.bytes(),
            particle_bytes: particles * (Grains::BYTES + 8)
                + self
                    .backup
                    .as_ref()
                    .map_or(0, |copy| copy.room * STRIDES.iter().sum::<u64>()),
            redone_steps: self.redone_steps,
        }
    }

    pub fn materials(&self) -> &[GranularMaterial] {
        &self.materials
    }

    pub fn add_material(&mut self, material: GranularMaterial) -> Result<MaterialId> {
        material.validate()?;
        if self.materials.len() >= MAX_MATERIALS {
            return Err(Error::Build(format!(
                "granular world holds at most {MAX_MATERIALS} materials"
            )));
        }
        let id = MaterialId(self.materials.len() as u32);
        self.materials.push(material);
        self.upload_material(id);
        Ok(id)
    }

    pub fn set_material(&mut self, id: MaterialId, material: GranularMaterial) -> Result<()> {
        material.validate()?;
        let slot = self
            .materials
            .get_mut(id.0 as usize)
            .ok_or_else(|| Error::Build(format!("unknown material {id:?}")))?;
        *slot = material;
        self.upload_material(id);
        Ok(())
    }

    fn upload_material(&self, id: MaterialId) {
        let row = GpuMaterial::new(&self.materials[id.0 as usize], self.config.density_noise());
        molla_core::gpu_write_buffer!(
            self.queue,
            &self.material_buf,
            u64::from(id.0) * std::mem::size_of::<GpuMaterial>() as u64,
            bytemuck::bytes_of(&row)
        );
    }

    /// Fill the box `[min, max]` with particles at the configured spacing.
    pub fn spawn_box(
        &mut self,
        min: [f32; 3],
        max: [f32; 3],
        material: MaterialId,
        tag: u32,
        velocity: [f32; 3],
    ) -> Result<u32> {
        let points = box_lattice(
            Vec3::from(min),
            Vec3::from(max),
            self.config.particle_spacing(),
        );
        let points: Vec<[f32; 3]> = points.iter().map(|p| p.to_array()).collect();
        self.spawn(&points, velocity, material, tag)
    }

    /// Add particles at `positions` (each representing one particle volume).
    /// Returns how many fitted in the remaining capacity.
    pub fn spawn(
        &mut self,
        positions: &[[f32; 3]],
        velocity: [f32; 3],
        material: MaterialId,
        tag: u32,
    ) -> Result<u32> {
        let particles: Vec<Particle> = positions
            .iter()
            .map(|&position| Particle {
                position,
                velocity,
                material,
                tag,
                id: 0,
                variation: 0,
            })
            .collect();
        self.spawn_particles(&particles)
    }

    /// Add undeformed particles with individual velocities, materials and tags.
    /// Returns how many fitted in the remaining capacity.
    pub fn spawn_particles(&mut self, particles: &[Particle]) -> Result<u32> {
        for p in particles {
            if p.material.0 as usize >= self.materials.len() {
                return Err(Error::Build(format!("unknown material {:?}", p.material)));
            }
            if p.tag > MAX_TAG {
                return Err(Error::Build(format!(
                    "particle tag {} exceeds {MAX_TAG}",
                    p.tag
                )));
            }
        }
        let free = (self.config.max_particles - self.count) as usize;
        let n = particles.len().min(free);
        if n == 0 {
            return Ok(0);
        }
        let lo = Vec3::from(self.config.domain_min);
        let hi = Vec3::from(self.config.domain_max);
        let particles = &particles[..n];
        let x: Vec<[f32; 4]> = particles
            .iter()
            .map(|p| {
                let q = Vec3::from(p.position).clamp(lo, hi);
                [q.x, q.y, q.z, p.tag as f32]
            })
            .collect();
        let v: Vec<[f32; 4]> = particles
            .iter()
            .map(|p| [p.velocity[0], p.velocity[1], p.velocity[2], 0.0])
            .collect();
        let c: Vec<[f32; 12]> = vec![[0.0; 12]; n];
        let f: Vec<[f32; 12]> =
            vec![[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]; n];
        let codes = self.variation_codes(particles);
        let s: Vec<[f32; 8]> = particles
            .iter()
            .zip(codes)
            .map(|(p, code)| {
                let word = p.material.0 + CODES * u32::from(code);
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, word as f32]
            })
            .collect();
        let set = &self.grains;
        let base = u64::from(self.count);
        let q = &self.queue;
        molla_core::gpu_write_buffer!(q, &set.x, base * 16, bytemuck::cast_slice(&x));
        molla_core::gpu_write_buffer!(q, &set.v, base * 16, bytemuck::cast_slice(&v));
        molla_core::gpu_write_buffer!(q, set.c(), base * 48, bytemuck::cast_slice(&c));
        molla_core::gpu_write_buffer!(q, set.f(), base * 48, bytemuck::cast_slice(&f));
        molla_core::gpu_write_buffer!(q, &set.s, base * 32, bytemuck::cast_slice(&s));
        let ids: Vec<u32> = (0..n as u32)
            .map(|k| self.next_id.wrapping_add(k))
            .collect();
        molla_core::gpu_write_buffer!(q, &set.id, base * 4, bytemuck::cast_slice(&ids));
        self.next_id = self.next_id.wrapping_add(n as u32);
        self.count += n as u32;
        self.blocks_stale = true;
        Ok(n as u32)
    }

    /// The variation each grain brings along, or else has by its position.
    fn variation_codes(&self, particles: &[Particle]) -> Vec<u16> {
        let mut codes: Vec<u16> = particles.iter().map(|p| p.variation).collect();
        for (id, material) in self.materials.iter().enumerate() {
            let Some(variation) = material.variation else {
                continue;
            };
            let new = |p: &Particle| p.material.0 as usize == id && p.variation == 0;
            let open: Vec<usize> = (0..codes.len()).filter(|&i| new(&particles[i])).collect();
            let places: Vec<[f64; 3]> = open
                .iter()
                .map(|&i| particles[i].position.map(f64::from))
                .collect();
            for (i, code) in open.into_iter().zip(variation.codes_at(&places)) {
                codes[i] = code;
            }
        }
        codes
    }

    /// Add a nozzle. A step seeds every layer it emits at the start, placed and
    /// timed so that free flight brings it to where it would be had it left the
    /// opening at its own emission instant.
    pub fn add_emitter(&mut self, emitter: Emitter) -> EmitterId {
        self.emitters.push((emitter, EmitterState::default()));
        EmitterId(self.emitters.len() - 1)
    }

    pub fn emitter_mut(&mut self, id: EmitterId) -> Option<&mut Emitter> {
        self.emitters.get_mut(id.0).map(|(e, _)| e)
    }

    /// Replace the kinematic collider set. Colliders move with their velocities
    /// during a step and their poses are advanced with it.
    pub fn set_colliders(&mut self, colliders: &[Collider]) -> Result<()> {
        if colliders.len() + self.bodies.len() > MAX_COLLIDERS {
            return Err(Error::Build(format!(
                "granular world holds at most {MAX_COLLIDERS} colliders and bodies"
            )));
        }
        for c in colliders {
            self.check_shape(c)?;
        }
        self.colliders = colliders.to_vec();
        self.prepare_tight();
        self.warn_thin();
        Ok(())
    }

    /// Colliders and bodies thinner than [`HOLDING_CELLS`] grid cells, which grains can
    /// pass through.
    pub fn thin_colliders(&self) -> Vec<ThinCollider> {
        let cell = self.config.cell_size;
        let kinematic = self.colliders.iter().map(|c| (false, c));
        let bodies = self.bodies.iter().map(|b| (true, &b.collider));
        let mut counts = [0usize; 2];
        let mut thin = Vec::new();
        for (body, c) in kinematic.chain(bodies) {
            let index = counts[usize::from(body)];
            counts[usize::from(body)] += 1;
            if c.tight {
                continue;
            }
            let Some(t) = c.shape.thickness(&self.sdf_deepest) else {
                continue;
            };
            if t < HOLDING_CELLS * cell {
                thin.push(ThinCollider {
                    index,
                    body,
                    cells: t / cell,
                });
            }
        }
        thin
    }

    fn sink_limit(&self, c: &Collider) -> f32 {
        c.sink_limit(&self.sdf_deepest, self.config.cell_size)
    }

    /// Build the program that minds tight bodies when the first one appears.
    fn prepare_tight(&mut self) {
        let bodies = self.bodies.iter().map(|b| &b.collider);
        if self.pipelines.g2p_tight.is_some()
            || !self.colliders.iter().chain(bodies).any(|c| c.tight)
        {
            return;
        }
        let text = shader::source(shader_prelude(self.native_atomics), true);
        let module = (self.device).create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::granular tight"),
            source: wgpu::ShaderSource::Wgsl(text.into()),
        });
        let pipeline = (self.device).create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("g2p tight"),
            layout: Some(&self.pipelines.layout),
            module: &module,
            entry_point: Some("g2p"),
            compilation_options: Default::default(),
            cache: None,
        });
        self.pipelines.g2p_tight = Some(pipeline);
    }

    fn warn_thin(&mut self) {
        let thin = self.thin_colliders();
        for t in thin.iter().filter(|t| !self.thin_warned.contains(t)) {
            tracing::warn!(
                "granular {} {} is {:.1} cells thick; grains can pass through walls under \
                 {HOLDING_CELLS} cells",
                if t.body { "body" } else { "collider" },
                t.index,
                t.cells
            );
        }
        self.thin_warned = thin;
    }

    fn check_shape(&self, c: &Collider) -> Result<()> {
        if c.thin {
            return Err(Error::Build("thin blades run on `CpuGranular` only".into()));
        }
        match c.shape {
            ColliderShape::Grid { sdf } if sdf.0 as usize >= self.sdfs.len() => {
                Err(Error::Build(format!(
                    "granular collider uses SDF grid {} that was never added",
                    sdf.0
                )))
            }
            _ => Ok(()),
        }
    }

    /// Register a signed-distance grid for [`ColliderShape::Grid`] colliders.
    pub fn add_sdf(&mut self, grid: SdfGrid) -> Result<SdfId> {
        let samples = grid.dims.iter().map(|&d| d as usize).product::<usize>();
        if grid.dims.iter().any(|&d| d < 2)
            || grid.values.len() != samples
            || grid.cell.is_nan()
            || grid.cell <= 0.0
            || grid.values.iter().any(|v| !v.is_finite())
        {
            return Err(Error::Build(
                "granular SDF grid needs at least 2 samples per axis, finite values and a positive cell"
                    .into(),
            ));
        }
        self.sdfs.push(grid);
        let mut heads = Vec::with_capacity(self.sdfs.len());
        let mut values: Vec<f32> = Vec::new();
        for g in &self.sdfs {
            heads.push(g.head(values.len() as u32));
            values.extend_from_slice(&g.values);
        }
        let bytes = (values.len() * 4) as u64;
        if bytes > self.device.limits().max_storage_buffer_binding_size {
            self.sdfs.pop();
            return Err(Error::Gpu(format!(
                "granular SDF grids need {bytes} bytes, above the device binding limit"
            )));
        }
        let deepest = self.sdfs.last().map_or(0.0, |g| {
            g.values.iter().copied().fold(f32::INFINITY, f32::min)
        });
        self.sdf_deepest.push(deepest);
        self.sdf_heads = storage(
            &self.device,
            "granular sdf heads",
            (heads.len() * 32) as u64,
        );
        self.sdf_values = storage(&self.device, "granular sdf values", bytes);
        let heads: &[GpuSdfHead] = &heads;
        molla_core::gpu_write_buffer!(self.queue, &self.sdf_heads, 0, bytemuck::cast_slice(heads));
        molla_core::gpu_write_buffer!(
            self.queue,
            &self.sdf_values,
            0,
            bytemuck::cast_slice(&values)
        );
        self.rebind_params();
        Ok(SdfId(self.sdfs.len() as u32 - 1))
    }

    fn rebind_params(&mut self) {
        self.bg_params = params_bind_group(
            &self.device,
            &self.layout_params,
            [
                &self.params,
                &self.material_buf,
                &self.collider_buf,
                &self.sdf_heads,
                &self.sdf_values,
                &self.body_buf,
                &self.ground.words,
                &self.ground.tiles,
            ],
        );
    }

    pub fn sdfs(&self) -> &[SdfGrid] {
        &self.sdfs
    }

    pub fn colliders(&self) -> &[Collider] {
        &self.colliders
    }

    /// Add a rigid body coupled two ways with the medium. The world will
    /// integrate it on the GPU every substep and read its pose and load back once.
    pub fn add_body(&mut self, body: Body) -> Result<BodyId> {
        if self.colliders.len() + self.bodies.len() >= MAX_COLLIDERS {
            return Err(Error::Build(format!(
                "granular world holds at most {MAX_COLLIDERS} colliders and bodies"
            )));
        }
        self.check_shape(&body.collider)?;
        if !(body.mass > 0.0 && body.inertia.iter().all(|&i| i > 0.0)) {
            return Err(Error::Build(
                "granular body needs positive mass and inertia".into(),
            ));
        }
        if let Some((min, max)) = body.collider.bounds(&self.sdfs)
            && let Some(where_) = body.beyond(&self.config, min, max)
        {
            tracing::warn!(
                "granular body {} sticks out of the domain box and is pushed back into it: {where_}; \
                 make the box larger or the body unconfined",
                self.bodies.len()
            );
        }
        self.bodies.push(body);
        self.prepare_tight();
        self.body_loads.push(Wrench::default());
        self.warn_thin();
        Ok(BodyId(self.bodies.len() - 1))
    }

    pub fn body(&self, id: BodyId) -> Option<&Body> {
        self.bodies.get(id.0)
    }

    pub fn body_mut(&mut self, id: BodyId) -> Option<&mut Body> {
        self.bodies.get_mut(id.0)
    }

    pub fn bodies(&self) -> &[Body] {
        &self.bodies
    }

    /// Force and torque the medium exerted on a body, averaged over the last step.
    pub fn body_load(&self, id: BodyId) -> Option<Wrench> {
        self.body_loads.get(id.0).copied()
    }

    /// Largest distance of a corner of a distance grid from the axis it turns about: a long rotor is
    /// no faster at its ends.
    fn farthest_from_axis(&self, c: &Collider) -> f32 {
        let axis = Vec3::from(c.angular_velocity).normalize_or_zero();
        let at = Collider {
            position: [0.0; 3],
            ..*c
        };
        at.bounds(&self.sdfs).map_or(0.0, |(low, high)| {
            let corner = |n: usize| {
                let pick = |a: usize| if n >> a & 1 == 0 { low[a] } else { high[a] };
                axis.cross(Vec3::new(pick(0), pick(1), pick(2))).length()
            };
            (0..8).map(corner).fold(0.0, f32::max)
        })
    }

    /// Largest stable substep from the wave speed and the known boundary speeds.
    pub fn stable_substep(&self) -> f32 {
        let wave = self
            .materials
            .iter()
            .map(GranularMaterial::fastest_wave)
            .fold(0.0f32, f32::max);
        let mut speed = 3.0f32;
        for (e, _) in &self.emitters {
            if e.enabled {
                speed = speed.max(e.speed);
            }
        }
        for c in self
            .colliders
            .iter()
            .chain(self.bodies.iter().map(|b| &b.collider))
        {
            let reach = match c.shape {
                crate::ColliderShape::HalfSpace => 0.0,
                crate::ColliderShape::Sphere { radius } => radius,
                crate::ColliderShape::Box { half_extents } => Vec3::from(half_extents).length(),
                crate::ColliderShape::Capsule {
                    radius,
                    half_height,
                }
                | crate::ColliderShape::Cylinder {
                    radius,
                    half_height,
                } => radius + half_height,
                crate::ColliderShape::Grid { .. } => self.farthest_from_axis(c),
            };
            let v = Vec3::from(c.linear_velocity).length()
                + Vec3::from(c.angular_velocity).length() * reach;
            speed = speed.max(v);
        }
        (self.config.cfl * self.config.cell_size / (wave + speed)).min(self.config.max_substep)
    }

    /// Advance by `dt` using as many substeps as stability needs. Returns the substep count.
    pub fn step(&mut self, dt: f32) -> Result<u32> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(Error::Solver(format!("invalid granular step {dt}")));
        }
        let n = (dt / self.stable_substep()).ceil().max(1.0) as u32;
        self.step_substeps(dt / n as f32, n)?;
        Ok(n)
    }

    /// Advance `n` substeps of `substep` seconds each; emitters release grains
    /// before every submitted chunk of substeps.
    pub fn step_substeps(&mut self, substep: f32, n: u32) -> Result<()> {
        self.run_substeps(substep, n, None)
    }

    /// Advance like [`step_substeps`](Self::step_substeps) and measure GPU time per stage.
    /// Needs a device with `TIMESTAMP_QUERY`; at most 128 substeps.
    pub fn profile_substeps(&mut self, substep: f32, n: u32) -> Result<StepProfile> {
        if !self
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return Err(Error::Gpu("profiling needs TIMESTAMP_QUERY".into()));
        }
        if n > 128 {
            return Err(Error::Solver("profile at most 128 substeps".into()));
        }
        let capacity = 10 * n;
        let set = self.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("granular profile"),
            ty: wgpu::QueryType::Timestamp,
            count: capacity,
        });
        let mut stamps = Stamps {
            set,
            next: 0,
            spans: Vec::new(),
        };
        self.run_substeps(substep, n, Some(&mut stamps))?;
        let resolve = molla_core::gpu_create_buffer!(
            self.device,
            &wgpu::BufferDescriptor {
                label: Some("granular profile resolve"),
                size: u64::from(capacity) * 8,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("granular profile resolve"),
            });
        encoder.resolve_query_set(&stamps.set, 0..stamps.next, &resolve, 0);
        self.queue.submit(Some(encoder.finish()));
        let raw = self.read_buffer(&resolve, u64::from(stamps.next) * 8)?;
        let ticks: &[u64] = bytemuck::cast_slice(&raw);
        let period = f64::from(self.queue.get_timestamp_period()) * 1e-6;
        let mut profile = StepProfile {
            substeps: n,
            ..Default::default()
        };
        for &(stage, begin, end) in &stamps.spans {
            let ms = ticks[end as usize].saturating_sub(ticks[begin as usize]) as f64 * period;
            match stage {
                Stage::Sort => {
                    profile.sort_ms += ms;
                    profile.sorts += 1;
                }
                Stage::Blocks => profile.blocks_ms += ms,
                Stage::P2g => profile.p2g_ms += ms,
                Stage::Grid => profile.grid_ms += ms,
                Stage::G2p => profile.g2p_ms += ms,
            }
        }
        let n = f64::from(n);
        profile.sort_ms /= n;
        profile.blocks_ms /= n;
        profile.p2g_ms /= n;
        profile.grid_ms /= n;
        profile.g2p_ms /= n;
        Ok(profile)
    }

    /// Run `n` substeps; a run that outgrows the grid is rolled back to its
    /// checkpoint and repeated on the grown grid.
    fn run_substeps(
        &mut self,
        substep: f32,
        n: u32,
        mut stamps: Option<&mut Stamps>,
    ) -> Result<()> {
        if !(substep.is_finite() && substep > 0.0) || n == 0 {
            return Err(Error::Solver(format!(
                "invalid granular substeps {n} x {substep}"
            )));
        }
        if let Some(why) = &self.stopped {
            return Err(Error::Solver(why.clone()));
        }
        loop {
            if self.blocks_stale {
                self.measure_blocks()?;
            }
            let saved = self.checkpoint();
            if let Some(s) = stamps.as_deref_mut() {
                s.next = 0;
                s.spans.clear();
            }
            if self.try_substeps(substep, n, &saved, stamps.as_deref_mut())? {
                return self.add_pushes();
            }
            self.rewind(saved);
        }
    }

    /// Host state a step changes, and room on the GPU for the particles it starts from.
    fn checkpoint(&mut self) -> Checkpoint {
        let need = u64::from(self.count);
        if self.config.redo_steps && self.backup.as_ref().is_none_or(|b| b.room < need) {
            let len = need
                .next_power_of_two()
                .min(u64::from(self.config.max_particles));
            self.backup = Some(GrainCopy::new(&self.device, len));
        }
        Checkpoint {
            count: self.count,
            next_id: self.next_id,
            substeps: self.substeps,
            time: self.time,
            colliders: self.colliders.clone(),
            bodies: self.bodies.clone(),
            body_loads: self.body_loads.clone(),
            emitters: self.emitters.clone(),
        }
    }

    /// Return the particles and the host state to `saved`.
    fn rewind(&mut self, saved: Checkpoint) {
        if let Some(backup) = &self.backup {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("granular restore"),
                });
            encode_copy(
                &mut encoder,
                backup.buffers(),
                self.grains.buffers(),
                saved.count,
            );
            self.queue.submit(Some(encoder.finish()));
        }
        self.count = saved.count;
        self.next_id = saved.next_id;
        self.substeps = saved.substeps;
        self.time = saved.time;
        self.colliders = saved.colliders;
        self.bodies = saved.bodies;
        self.body_loads = saved.body_loads;
        self.emitters = saved.emitters;
        self.blocks_stale = true;
    }

    /// One attempt at `n` substeps from `saved`; false when the grid was
    /// outgrown, after growing it.
    fn try_substeps(
        &mut self,
        substep: f32,
        n: u32,
        saved: &Checkpoint,
        mut stamps: Option<&mut Stamps>,
    ) -> Result<bool> {
        let total = n as f32 * substep;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("granular step"),
            });
        if let Some(backup) = &self.backup {
            encode_copy(
                &mut encoder,
                self.grains.buffers(),
                backup.buffers(),
                saved.count,
            );
        }
        encoder.clear_buffer(&self.wrench, 0, None);
        encoder.clear_buffer(&self.grid.counters, 4, None);
        if !self.bodies.is_empty() {
            let first = (self.colliders.len() * std::mem::size_of::<GpuCollider>()) as u64;
            let poses: Vec<GpuCollider> = self
                .bodies
                .iter()
                .map(|b| {
                    let mut g = b.collider.gpu(self.sink_limit(&b.collider));
                    g.angular[3] = 1.0;
                    g
                })
                .collect();
            let records: Vec<GpuBody> = self.bodies.iter().map(Body::gpu).collect();
            molla_core::gpu_write_buffer!(
                self.queue,
                &self.collider_buf,
                first,
                bytemuck::cast_slice(&poses)
            );
            molla_core::gpu_write_buffer!(
                self.queue,
                &self.body_buf,
                0,
                bytemuck::cast_slice(&records)
            );
        }
        let mut done = 0u32;
        while done < n {
            let chunk = (n - done).min(SUBMIT_CHUNK);
            if done > 0 {
                let full = std::mem::replace(
                    &mut encoder,
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("granular step"),
                        }),
                );
                self.queue.submit(Some(full.finish()));
            }
            let gpu: Vec<GpuCollider> = (self.colliders.iter())
                .map(|c| c.gpu(self.sink_limit(c)))
                .collect();
            if !gpu.is_empty() {
                molla_core::gpu_write_buffer!(
                    self.queue,
                    &self.collider_buf,
                    0,
                    bytemuck::cast_slice(&gpu)
                );
            }
            self.emit(chunk as f32 * substep)?;
            let sort_len = self.count.div_ceil(SORT_BUCKET).max(1) * SORT_BUCKET;
            let sort_len = sort_len.min(self.config.max_particles);
            let params: Vec<u8> = (0..chunk)
                .flat_map(|k| {
                    let mut bytes = vec![0u8; PARAM_STRIDE as usize];
                    let p = self.params_at(substep, k as f32 * substep, sort_len);
                    bytes[..std::mem::size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(&p));
                    bytes
                })
                .collect();
            molla_core::gpu_write_buffer!(self.queue, &self.params, 0, &params);
            let bodies = (self.bodies.len() as u32).div_ceil(64);
            for k in 0..chunk {
                let offset = (u64::from(k) * PARAM_STRIDE) as u32;
                if self
                    .substeps
                    .is_multiple_of(u64::from(self.config.sort_interval))
                    && self.count > 1
                {
                    self.encode_sort(&mut encoder, offset, sort_len, stamps.as_deref_mut())?;
                }
                self.encode_blocks(&mut encoder, offset, stamps.as_deref_mut());
                let stages = [Stage::P2g, Stage::Grid, Stage::G2p];
                match stamps.as_deref_mut() {
                    None => {
                        let mut pass = begin_pass(&mut encoder, "granular substep", None);
                        self.bind(&mut pass, offset);
                        for stage in stages {
                            self.dispatch_stage(&mut pass, stage);
                        }
                        if bodies > 0 {
                            pass.set_pipeline(&self.pipelines.body);
                            dispatch_groups(&mut pass, bodies);
                        }
                    }
                    Some(s) => {
                        for stage in stages {
                            let (begin, end) = s.span(stage);
                            let mut pass = begin_pass(
                                &mut encoder,
                                "granular stage",
                                Some((&s.set, begin, end)),
                            );
                            self.bind(&mut pass, offset);
                            self.dispatch_stage(&mut pass, stage);
                        }
                        if bodies > 0 {
                            let mut pass = begin_pass(&mut encoder, "granular bodies", None);
                            self.bind(&mut pass, offset);
                            pass.set_pipeline(&self.pipelines.body);
                            dispatch_groups(&mut pass, bodies);
                        }
                    }
                }
                self.substeps += 1;
            }
            done += chunk;
            self.advance_colliders(chunk as f32 * substep);
        }
        encoder.copy_buffer_to_buffer(&self.grid.counters, 0, &self.grid.readback, 0, COUNTERS * 4);
        self.queue.submit(Some(encoder.finish()));
        self.time += f64::from(total);
        self.wrench_time = total;
        if !self.bodies.is_empty() {
            self.read_bodies(total)?;
        }
        let [_, peak, overflow, broken, grains, x, y, z] = self.read_counters()?;
        self.peak_blocks = peak;
        let capacity = self.grid.capacity;
        let lost = overflow != 0 || peak > capacity;
        if broken != 0 && !lost {
            let first = [x, y, z].map(f32::from_bits);
            let whose = if grains == 0 {
                "none had one when the step began".into()
            } else {
                format!("{grains} lost theirs, the first one at {first:.4?} m")
            };
            let why = format!(
                "granular world stopped in the step from {:.4} s: the state of grains was no number; {whose}; a step too long for the stiffness does this, or a grain added with such a state",
                saved.time
            );
            self.stopped = Some(why.clone());
            return Err(Error::Solver(why));
        }
        if lost && !self.config.redo_steps {
            let why = format!(
                "granular world stopped at {:.4} s: a step needed {} grid slots and had {capacity}, and with redo_steps off there is no copy of the grains to redo it from; their number is unchanged, their places and speeds are not usable; start with a larger block_capacity, take shorter steps or turn redo_steps on",
                saved.time,
                if peak > capacity {
                    peak.to_string()
                } else {
                    "more".into()
                }
            );
            self.stopped = Some(why.clone());
            return Err(Error::Solver(why));
        }
        if lost || peak > capacity / 2 {
            self.grow_grid(grown_capacity(peak.max(capacity)))?;
        }
        if lost {
            self.redone_steps += 1;
        }
        Ok(!lost)
    }

    /// Clear the block table and activate the blocks under every particle stencil.
    fn encode_blocks(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        offset: u32,
        stamps: Option<&mut Stamps>,
    ) {
        encoder.clear_buffer(&self.grid.table, 0, None);
        encoder.clear_buffer(&self.grid.counters, 0, Some(4));
        {
            let span = stamps.map(|s| {
                let (begin, end) = s.span(Stage::Blocks);
                (&s.set, begin, end)
            });
            let mut pass = begin_pass(encoder, "granular blocks", span);
            self.bind(&mut pass, offset);
            pass.set_pipeline(&self.pipelines.mark);
            dispatch_groups(&mut pass, self.count.div_ceil(WG));
            pass.set_pipeline(&self.pipelines.assign);
            dispatch_groups(&mut pass, self.grid.table_len.div_ceil(WG));
            pass.set_pipeline(&self.pipelines.args);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&self.pipelines.link);
            dispatch_groups(&mut pass, (8 * self.grid.capacity).div_ceil(WG));
        }
        encoder.copy_buffer_to_buffer(&self.grid.args, 0, &self.grid.indirect, 0, 12);
    }

    fn dispatch_stage(&self, pass: &mut wgpu::ComputePass<'_>, stage: Stage) {
        match stage {
            Stage::P2g => {
                pass.set_pipeline(&self.pipelines.p2g);
                dispatch_groups(pass, self.count.div_ceil(WG));
            }
            Stage::Grid => {
                pass.set_pipeline(&self.pipelines.grid);
                pass.dispatch_workgroups_indirect(&self.grid.indirect, 0);
                molla_core::gpu_metrics::record_dispatch();
            }
            Stage::G2p => {
                let p = &self.pipelines;
                pass.set_pipeline(p.g2p_tight.as_ref().unwrap_or(&p.g2p));
                dispatch_groups(pass, self.count.div_ceil(WG));
            }
            Stage::Sort | Stage::Blocks => {}
        }
    }

    /// Active blocks, peak blocks, overflow flag and padding from the last submitted step.
    fn read_counters(&self) -> Result<[u32; COUNTERS as usize]> {
        let slice = self.grid.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Gpu(format!("granular block readback: {e}")))?;
        rx.recv()
            .map_err(|e| Error::Gpu(format!("granular block readback: {e}")))?
            .map_err(|e| Error::Gpu(format!("granular block readback: {e}")))?;
        let counters = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| Error::Gpu(format!("granular block readback: {e}")))?;
            let words: &[u32] = bytemuck::cast_slice(&mapped);
            std::array::from_fn(|i| words[i])
        };
        self.grid.readback.unmap();
        Ok(counters)
    }

    /// Count the blocks under the current particles and grow the grid until
    /// they fill at most half of it; a full table counts only its own length.
    fn measure_blocks(&mut self) -> Result<()> {
        self.blocks_stale = false;
        if self.count == 0 {
            return Ok(());
        }
        let sort_len = self.count.div_ceil(SORT_BUCKET).max(1) * SORT_BUCKET;
        loop {
            let p = self.params_at(
                self.config.max_substep,
                0.0,
                sort_len.min(self.config.max_particles),
            );
            molla_core::gpu_write_buffer!(self.queue, &self.params, 0, bytemuck::bytes_of(&p));
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("granular block count"),
                });
            encoder.clear_buffer(&self.grid.counters, 0, None);
            self.encode_blocks(&mut encoder, 0, None);
            encoder.copy_buffer_to_buffer(
                &self.grid.counters,
                0,
                &self.grid.readback,
                0,
                COUNTERS * 4,
            );
            self.queue.submit(Some(encoder.finish()));
            let [active, _, overflow, ..] = self.read_counters()?;
            if overflow == 0 && active <= self.grid.capacity / 2 {
                return Ok(());
            }
            self.grow_grid(grown_capacity(active.max(self.grid.capacity)))?;
        }
    }

    /// Replace the grid storage with `capacity` empty block slots.
    fn grow_grid(&mut self, capacity: u32) -> Result<()> {
        let limit = self.device.limits().max_storage_buffer_binding_size;
        if u64::from(capacity) * crate::grid::BLOCK_NODES * 16 > limit {
            return Err(Error::Gpu(format!(
                "a granular grid of {capacity} blocks exceeds the device binding limit of {limit} bytes"
            )));
        }
        self.grid = BlockGrid::new(&self.device, capacity);
        self.bg_grid = self
            .grid
            .bind_group(&self.device, &self.layout_grid, &self.wrench);
        Ok(())
    }

    /// Copy the GPU-integrated body poses and twists back, with the step-averaged loads.
    fn read_bodies(&mut self, total: f32) -> Result<()> {
        let first = self.colliders.len();
        let count = first + self.bodies.len();
        let size = std::mem::size_of::<GpuCollider>();
        let both = self.read_ranges(&[
            (&self.collider_buf, 0, (count * size) as u64),
            (&self.wrench, 0, (count * 32) as u64),
        ])?;
        let (poses, raw) = (&both[0], &both[1]);
        let poses: &[GpuCollider] = bytemuck::cast_slice(poses);
        let raw: &[[f32; 8]] = bytemuck::cast_slice(raw);
        for (i, (body, load)) in self.bodies.iter_mut().zip(&mut self.body_loads).enumerate() {
            let g = &poses[first + i];
            let c = &mut body.collider;
            c.position = [g.position_kind[0], g.position_kind[1], g.position_kind[2]];
            c.rotation = g.rotation;
            c.linear_velocity = [
                g.linear_friction[0],
                g.linear_friction[1],
                g.linear_friction[2],
            ];
            c.angular_velocity = [g.angular[0], g.angular[1], g.angular[2]];
            let a = raw[first + i];
            *load = Wrench {
                force: [a[0] / total, a[1] / total, a[2] / total],
                torque: [a[4] / total, a[5] / total, a[6] / total],
            };
        }
        Ok(())
    }

    fn params_at(&self, dt: f32, time: f32, sort_len: u32) -> Params {
        let c = &self.config;
        Params {
            origin: c.grid_origin(),
            dx: c.cell_size,
            dims: c.grid_dims(),
            count: self.count,
            gravity: c.gravity,
            dt,
            domain_min: c.domain_min,
            inv_dx: 1.0 / c.cell_size,
            domain_max: c.domain_max,
            wall_friction: c.wall_friction,
            particle_volume: c.particle_volume(),
            time,
            colliders: (self.colliders.len() + self.bodies.len()) as u32,
            sort_len,
            table_mask: self.grid.table_len - 1,
            floor_friction: c.floor_friction,
            bodies: self.bodies.len() as u32,
            capacity: self.grid.capacity,
            mirror: c.mirror_mask(),
            exact: u32::from(c.exact_places),
            pad: [0; 2],
        }
    }

    fn bind(&self, pass: &mut wgpu::ComputePass<'_>, offset: u32) {
        pass.set_bind_group(0, &self.bg_params, &[offset]);
        pass.set_bind_group(1, &self.bg_particles[self.grains.turn()], &[]);
        pass.set_bind_group(2, &self.bg_grid, &[]);
        pass.set_bind_group(3, &self.bg_sort, &[]);
    }

    fn encode_sort(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        offset: u32,
        sort_len: u32,
        stamps: Option<&mut Stamps>,
    ) -> Result<()> {
        let keys = self.pipelines.keys.clone();
        self.encode_sort_by(encoder, offset, sort_len, stamps, &keys)
    }

    /// Reorders the particles by the keys that the pipeline `keys` gives them.
    fn encode_sort_by(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        offset: u32,
        sort_len: u32,
        stamps: Option<&mut Stamps>,
        keys: &wgpu::ComputePipeline,
    ) -> Result<()> {
        if self.sorter.prepared.as_ref().map(|(len, _)| *len) != Some(sort_len) {
            let dispatch = self.sorter.kernel.prepare_parallel(
                &self.sorter.keys,
                &self.sorter.ids,
                sort_len as usize,
            )?;
            self.sorter.prepared = Some((sort_len, dispatch));
        }
        let span = stamps.map(|s| {
            let (begin, end) = s.span(Stage::Sort);
            (&s.set, begin, end)
        });
        {
            let mut pass = begin_pass(
                encoder,
                "granular sort keys",
                span.map(|(q, b, _)| (q, b, u32::MAX)),
            );
            self.bind(&mut pass, offset);
            pass.set_pipeline(keys);
            dispatch(&mut pass, sort_len);
        }
        if let Some((_, sort)) = &self.sorter.prepared {
            sort.encode(encoder);
        }
        self.reorder.encode(
            encoder,
            &mut self.grains,
            (&self.bg_params, offset),
            self.count,
            span.map(|(q, _, e)| (q, e)),
        );
        Ok(())
    }

    fn emit(&mut self, dt: f32) -> Result<()> {
        let spacing = self.config.particle_spacing();
        let gravity = Vec3::from(self.config.gravity);
        for i in 0..self.emitters.len() {
            let (e, mut state) = self.emitters[i];
            if !e.enabled || e.speed <= 0.0 || e.radius <= 0.0 {
                continue;
            }
            state.travelled += f64::from(e.speed * dt);
            let d = Vec3::from(e.direction).normalize_or(Vec3::NEG_Y);
            while (state.layers + 1) as f64 * f64::from(spacing) <= state.travelled {
                state.layers += 1;
                let ahead = (state.travelled - state.layers as f64 * f64::from(spacing)) as f32;
                let delay = (dt - ahead / e.speed).max(0.0);
                let offset = -d * (e.speed * delay) + gravity * (0.5 * delay * delay);
                let velocity = d * e.speed - gravity * delay;
                // The stream varies as a rod of soil pushed through the opening would.
                let variation = self
                    .materials
                    .get(e.material.0 as usize)
                    .and_then(|m| m.variation);
                let rod = d.as_dvec3() * (state.layers as f64 * f64::from(spacing));
                let grains: Vec<Particle> = nozzle_layer(&e, spacing, state.layers, offset)
                    .iter()
                    .map(|p| Particle {
                        position: p.to_array(),
                        velocity: velocity.to_array(),
                        material: e.material,
                        tag: e.tag,
                        id: 0,
                        variation: variation
                            .map_or(0, |v| v.code_at((p.as_dvec3() - rod).to_array())),
                    })
                    .collect();
                if self.spawn_particles(&grains)? == 0 {
                    break;
                }
            }
            self.emitters[i].1 = state;
        }
        Ok(())
    }

    fn advance_colliders(&mut self, dt: f32) {
        for c in self.colliders.iter_mut() {
            let p = Vec3::from(c.position) + Vec3::from(c.linear_velocity) * dt;
            c.position = p.to_array();
            let w = Vec3::from(c.angular_velocity);
            if w.length() > 0.0 {
                let q = Quat::from_scaled_axis(w * dt) * Quat::from_array(c.rotation);
                c.rotation = q.normalize().to_array();
            }
        }
    }

    /// Block until all submitted work has finished.
    pub fn wait(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| Error::Gpu(format!("granular wait: {e:?}")))
    }

    fn read_buffer(&self, buffer: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>> {
        self.read_range(buffer, 0, bytes)
    }

    fn read_range(&self, buffer: &wgpu::Buffer, from: u64, bytes: u64) -> Result<Vec<u8>> {
        let mut all = self.read_ranges(&[(buffer, from, bytes)])?;
        Ok(all.pop().unwrap_or_default())
    }

    /// Bytes from several buffers, each given with its start and length, after one wait for the card.
    fn read_ranges(&self, ranges: &[(&wgpu::Buffer, u64, u64)]) -> Result<Vec<Vec<u8>>> {
        let size = ranges.iter().map(|r| r.2).sum();
        if size == 0 {
            return Ok(vec![Vec::new(); ranges.len()]);
        }
        let staging = molla_core::gpu_create_buffer!(
            self.device,
            &wgpu::BufferDescriptor {
                label: Some("granular readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("granular readback"),
            });
        let mut at = 0;
        for &(buffer, from, bytes) in ranges.iter().filter(|r| r.2 > 0) {
            encoder.copy_buffer_to_buffer(buffer, from, &staging, at, bytes);
            at += bytes;
        }
        self.queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv()
            .map_err(|e| Error::Gpu(format!("granular readback: {e}")))?
            .map_err(|e| Error::Gpu(format!("granular readback: {e:?}")))?;
        let data = molla_core::gpu_readback!(slice).to_vec();
        staging.unmap();
        let mut left = data.as_slice();
        Ok(ranges
            .iter()
            .map(|r| {
                let (now, later) = left.split_at(r.2 as usize);
                left = later;
                now.to_vec()
            })
            .collect())
    }

    /// Blocking readback of every particle that moves; the frozen grains at the
    /// edge of ground at rest are left out.
    pub fn read_particles(&self) -> Result<Vec<Particle>> {
        if self.count == 0 {
            return Ok(Vec::new());
        }
        let n = u64::from(self.count);
        let set = &self.grains;
        let x = self.read_buffer(&set.x, n * 16)?;
        let v = self.read_buffer(&set.v, n * 16)?;
        let s = self.read_buffer(&set.s, n * 32)?;
        let id = self.read_buffer(&set.id, n * 4)?;
        let id: &[u32] = bytemuck::cast_slice(&id);
        let x: &[[f32; 4]] = bytemuck::cast_slice(&x);
        let v: &[[f32; 4]] = bytemuck::cast_slice(&v);
        let s: &[[f32; 8]] = bytemuck::cast_slice(&s);
        Ok((0..self.count as usize)
            .filter(|&i| s[i][3] >= 0.0 || s[i][3].is_nan())
            .map(|i| Particle {
                position: [x[i][0], x[i][1], x[i][2]],
                velocity: [v[i][0], v[i][1], v[i][2]],
                material: MaterialId(s[i][7] as u32 % CODES),
                tag: x[i][3] as u32,
                id: id[i],
                variation: (s[i][7] as u32 / CODES) as u16,
            })
            .collect())
    }

    /// Blocking readback of what each particle has been strained by, in the order of
    /// [`GranularWorld::read_particles`].
    pub fn read_strain(&self) -> Result<Vec<GrainStrain>> {
        if self.count == 0 {
            return Ok(Vec::new());
        }
        let n = u64::from(self.count);
        let set = &self.grains;
        let s = self.read_buffer(&set.s, n * 32)?;
        let v = self.read_buffer(&set.v, n * 16)?;
        let f = self.read_buffer(set.f(), n * 48)?;
        let s: &[[f32; 8]] = bytemuck::cast_slice(&s);
        let v: &[[f32; 4]] = bytemuck::cast_slice(&v);
        let f: &[[[f32; 4]; 3]] = bytemuck::cast_slice(&f);
        let volume = |f: &[[f32; 4]; 3]| {
            let [a, b, c] = f.map(|c| Vec3::new(c[0], c[1], c[2]));
            a.dot(b.cross(c))
        };
        Ok((0..self.count as usize)
            .map(|i| GrainStrain {
                plastic: s[i][3],
                gain: v[i][3],
                volume: volume(&f[i]),
            })
            .collect())
    }

    /// Blocking readback of particle positions.
    pub fn read_positions(&self) -> Result<Vec<[f32; 3]>> {
        if self.count == 0 {
            return Ok(Vec::new());
        }
        let x = self.read_buffer(&self.grains.x, u64::from(self.count) * 16)?;
        Ok(bytemuck::cast_slice::<u8, [f32; 4]>(&x)
            .iter()
            .map(|p| [p[0], p[1], p[2]])
            .collect())
    }

    /// Average force and torque on each collider over the last step.
    pub fn read_wrenches(&self) -> Result<Vec<Wrench>> {
        if self.colliders.is_empty() {
            return Ok(Vec::new());
        }
        let n = self.colliders.len() as u64;
        let raw = self.read_buffer(&self.wrench, n * 32)?;
        let raw: &[[f32; 8]] = bytemuck::cast_slice(&raw);
        let inv = if self.wrench_time > 0.0 {
            1.0 / self.wrench_time
        } else {
            0.0
        };
        Ok(raw
            .iter()
            .map(|w| Wrench {
                force: [w[0] * inv, w[1] * inv, w[2] * inv],
                torque: [w[4] * inv, w[5] * inv, w[6] * inv],
            })
            .collect())
    }
}

fn dispatch(pass: &mut wgpu::ComputePass<'_>, threads: u32) {
    dispatch_groups(pass, threads.div_ceil(WG));
}

fn dispatch_groups(pass: &mut wgpu::ComputePass<'_>, groups: u32) {
    if groups == 0 {
        return;
    }
    let x = groups.min(65_535);
    pass.dispatch_workgroups(x, groups.div_ceil(x), 1);
    molla_core::gpu_metrics::record_dispatch();
}

fn begin_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    stamps: Option<(&wgpu::QuerySet, u32, u32)>,
) -> wgpu::ComputePass<'e> {
    let writes = stamps.map(|(query_set, begin, end)| wgpu::ComputePassTimestampWrites {
        query_set,
        beginning_of_pass_write_index: (begin != u32::MAX).then_some(begin),
        end_of_pass_write_index: (end != u32::MAX).then_some(end),
    });
    encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: writes,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Sort,
    Blocks,
    P2g,
    Grid,
    G2p,
}

struct Stamps {
    set: wgpu::QuerySet,
    next: u32,
    spans: Vec<(Stage, u32, u32)>,
}

impl Stamps {
    fn span(&mut self, stage: Stage) -> (u32, u32) {
        let begin = self.next;
        self.next += 2;
        self.spans.push((stage, begin, begin + 1));
        (begin, begin + 1)
    }
}

/// GPU time per substep stage, averaged over the profiled substeps, ms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepProfile {
    pub substeps: u32,
    /// Reorderings performed (key build, radix sort and permutation).
    pub sorts: u32,
    pub sort_ms: f64,
    /// Block activation: table clear, stencil marking and slot assignment.
    pub blocks_ms: f64,
    pub p2g_ms: f64,
    pub grid_ms: f64,
    pub g2p_ms: f64,
}

impl StepProfile {
    pub fn total_ms(&self) -> f64 {
        self.sort_ms + self.blocks_ms + self.p2g_ms + self.grid_ms + self.g2p_ms
    }
}
