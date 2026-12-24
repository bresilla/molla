//! Weakly-compressible SPH (WCSPH) liquid on the GPU, with rigid boundaries.
//!
//! Particle state lives in `wgpu` storage buffers; neighbour search is a
//! fixed-capacity uniform grid; the kernels are in `shaders/sph.wgsl` and
//! the `f64` reference for the same math is [`crate::sph_oracle`].
//!
//! A scene is fluid particles followed by boundary samples. Boundaries
//! follow Akinci et al. 2012: each sample carries the mass
//! `psi = rho0 / sum_k W` over its boundary neighbourhood, so one layer of
//! samples at any spacing closes a wall, and every sample receives the
//! pressure and viscous reaction of the fluid it holds back. A sample's
//! pressure is the fluid pressure extrapolated hydrostatically to it
//! (Adami et al. 2012), so a body takes the pressure at its own surface. Static walls
//! come from [`box_tank_walls`]; moving bodies are [`SphRigidBody`] sample
//! sets whose pose the caller sets before each [`SphSimulation::step_fsi`],
//! which returns the mean fluid wrench on every body.
//! `crate::coupling::SphRigid` drives those bodies with `RigidWorld`.
//!
//! ```rust,ignore
//! use molla_solvers::{SphConfig, SphSimulation, box_tank_walls};
//! let engine = molla_compute::Engine::new_gpu()?;
//! let cfg = SphConfig::water();
//! let mut sim = SphSimulation::new(&engine, cfg)?;
//! let walls = box_tank_walls(cfg.domain_min, cfg.domain_max, cfg.h);
//! sim.set_scene(engine.queue().unwrap(), &fluid, &walls)?;
//! for _ in 0..240 { sim.step_n(&engine, 2.0e-4, 4)?; }
//! ```

use crate::compute::Engine;
use crate::core::{Error, Result};
use crate::math::Vec3;
pub use crate::sph_scene::{
    BOUNDARY_INSET, SphConfig, SphRigidBody, SphWrench, box_tank_walls, surface_box,
    surface_capsule, surface_cylinder, surface_sphere,
};
use bytemuck::{Pod, Zeroable};

const WORKGROUP_SIZE: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Uniforms {
    particle_count: u32,
    grid_res: u32,
    grid_total: u32,
    max_per_cell: u32,

    grid_origin: [f32; 3],
    cell_size: f32,

    domain_min: [f32; 3],
    h: f32,

    domain_max: [f32; 3],
    dt: f32,

    mass: f32,
    rest_density: f32,
    stiffness_b: f32,
    gamma: f32,

    viscosity: f32,
    wall_restitution: f32,
    sound_speed: f32,
    n_fluid: u32,

    gravity: [f32; 3],
    friction: f32,

    boundary_viscosity: f32,
    _pad: [f32; 3],
}

/// Owns the particle and grid GPU buffers and the WCSPH compute pipelines.
pub struct SphSimulation {
    cfg: SphConfig,
    grid_res: u32,
    grid_origin: [f32; 3],
    cell_size: f32,

    pipe_reset: wgpu::ComputePipeline,
    pipe_build: wgpu::ComputePipeline,
    pipe_psi: wgpu::ComputePipeline,
    pipe_density: wgpu::ComputePipeline,
    pipe_stress: wgpu::ComputePipeline,
    pipe_forces: wgpu::ComputePipeline,
    pipe_integrate: wgpu::ComputePipeline,

    p_pos: wgpu::Buffer,
    p_vel: wgpu::Buffer,
    p_density: wgpu::Buffer,
    p_pressure: wgpu::Buffer,
    p_accel: wgpu::Buffer,
    p_stress: wgpu::Buffer,
    p_force: wgpu::Buffer,
    _grid: [wgpu::Buffer; 2],

    uniform_buf: wgpu::Buffer,
    bg_uniforms: wgpu::BindGroup,
    bg_particles: wgpu::BindGroup,
    bg_grid: wgpu::BindGroup,

    stage_pos: wgpu::Buffer,
    stage_vel: wgpu::Buffer,
    stage_scalar: wgpu::Buffer,

    n_fluid: u32,
    particle_count: u32,
    bodies: Vec<SphRigidBody>,
    body_starts: Vec<u32>,
}

impl SphSimulation {
    /// Build a simulation against the GPU [`Engine`].
    pub fn new(engine: &Engine, cfg: SphConfig) -> Result<Self> {
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("SphSimulation needs a GPU engine".into()))?
            .clone();
        Self::new_with_device(&device, cfg)
    }

    /// Build a simulation against a raw `wgpu::Device`.
    pub fn new_with_device(device: &wgpu::Device, cfg: SphConfig) -> Result<Self> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::sph"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/sph.wgsl").into()),
        });

        let layout_uniforms = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::sph uniforms"),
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
        let layout_particles = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::sph particles"),
            entries: &storage_entries(7, false),
        });
        let layout_grid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::sph grid"),
            entries: &storage_entries(2, false),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::sph pipeline layout"),
            bind_group_layouts: &[
                Some(&layout_uniforms),
                Some(&layout_particles),
                Some(&layout_grid),
            ],
            immediate_size: 0,
        });

        let mk = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let pipe_reset = mk("reset_grid");
        let pipe_build = mk("build_grid");
        let pipe_psi = mk("compute_psi");
        let pipe_density = mk("compute_density");
        let pipe_stress = mk("compute_stress");
        let pipe_forces = mk("compute_forces");
        let pipe_integrate = mk("integrate");

        // Grid over the domain plus a margin for boundary samples just outside it.
        let cell_size = cfg.cell_size();
        let margin = 4.0 * cfg.h;
        let grid_origin = [
            cfg.domain_min[0] - margin,
            cfg.domain_min[1] - margin,
            cfg.domain_min[2] - margin,
        ];
        let extent = [
            cfg.domain_max[0] - cfg.domain_min[0] + 2.0 * margin,
            cfg.domain_max[1] - cfg.domain_min[1] + 2.0 * margin,
            cfg.domain_max[2] - cfg.domain_min[2] + 2.0 * margin,
        ];
        let max_ext = extent[0].max(extent[1]).max(extent[2]).max(cell_size);
        let grid_res = ((max_ext / cell_size).ceil() as u32 + 1).max(1);
        let grid_total = (grid_res as u64).pow(3);
        let n = cfg.max_particles.max(1) as u64;

        let mk_buf = |label: &str, size: u64, usage: wgpu::BufferUsages| -> wgpu::Buffer {
            molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                }
            )
        };
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;

        let p_pos = mk_buf("sph.p_pos", n * 16, storage);
        let p_vel = mk_buf("sph.p_vel", n * 16, storage);
        let p_density = mk_buf("sph.p_density", n * 4, storage);
        let p_pressure = mk_buf("sph.p_pressure", n * 4, storage);
        let p_accel = mk_buf("sph.p_accel", n * 16, storage);
        let p_stress = mk_buf("sph.p_stress", n * 24, storage);
        let p_force = mk_buf("sph.p_force", n * 16, storage);
        let g_count = mk_buf("sph.g_count", grid_total * 4, storage);
        let g_cell = mk_buf(
            "sph.g_cell",
            grid_total * (cfg.max_per_cell as u64) * 4,
            storage,
        );

        let uniform_buf = molla_core::gpu_create_buffer!(
            device,
            &wgpu::BufferDescriptor {
                label: Some("molla::sph uniforms"),
                size: std::mem::size_of::<Uniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }
        );
        let bg_uniforms = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::sph uniforms bg"),
            layout: &layout_uniforms,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let mk_stage = |label: &str, size: u64| -> wgpu::Buffer {
            molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }
            )
        };
        let stage_pos = mk_stage("molla::sph stage_pos", n * 16);
        let stage_vel = mk_stage("molla::sph stage_vel", n * 16);
        let stage_scalar = mk_stage("molla::sph stage_scalar", n * 4);

        let bg_particles = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::sph particles bg"),
            layout: &layout_particles,
            entries: &[
                buffer_entry(0, &p_pos),
                buffer_entry(1, &p_vel),
                buffer_entry(2, &p_density),
                buffer_entry(3, &p_pressure),
                buffer_entry(4, &p_accel),
                buffer_entry(5, &p_stress),
                buffer_entry(6, &p_force),
            ],
        });
        let bg_grid = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::sph grid bg"),
            layout: &layout_grid,
            entries: &[buffer_entry(0, &g_count), buffer_entry(1, &g_cell)],
        });

        Ok(Self {
            cfg,
            grid_res,
            grid_origin,
            cell_size,
            pipe_reset,
            pipe_build,
            pipe_psi,
            pipe_density,
            pipe_stress,
            pipe_forces,
            pipe_integrate,
            p_pos,
            p_vel,
            p_density,
            p_pressure,
            p_accel,
            p_stress,
            p_force,
            _grid: [g_count, g_cell],
            uniform_buf,
            bg_uniforms,
            bg_particles,
            bg_grid,
            stage_pos,
            stage_vel,
            stage_scalar,
            n_fluid: 0,
            particle_count: 0,
            bodies: Vec::new(),
            body_starts: Vec::new(),
        })
    }

    /// Solver configuration.
    pub fn config(&self) -> &SphConfig {
        &self.cfg
    }

    /// Live fluid (moving) particle count.
    pub fn fluid_count(&self) -> u32 {
        self.n_fluid
    }

    /// Total particle count (fluid + boundary).
    pub fn particle_count(&self) -> u32 {
        self.particle_count
    }

    /// Replace the scene with fluid particles only, at rest.
    pub fn set_particles(&mut self, queue: &wgpu::Queue, positions: &[[f32; 3]]) -> Result<()> {
        self.set_scene(queue, positions, &[])
    }

    /// Replace the scene with `fluid` particles and static `boundary` samples, at rest.
    pub fn set_scene(
        &mut self,
        queue: &wgpu::Queue,
        fluid: &[[f32; 3]],
        boundary: &[[f32; 3]],
    ) -> Result<()> {
        self.set_fsi_scene(queue, fluid, boundary, Vec::new())
    }

    /// Replace the scene with `fluid`, static `walls`, and rigid `bodies`
    /// whose samples follow the walls; advance it with [`Self::step_fsi`].
    pub fn set_fsi_scene(
        &mut self,
        queue: &wgpu::Queue,
        fluid: &[[f32; 3]],
        walls: &[[f32; 3]],
        bodies: Vec<SphRigidBody>,
    ) -> Result<()> {
        let samples: usize = bodies.iter().map(|b| b.samples.len()).sum();
        let total = fluid.len() + walls.len() + samples;
        if total as u32 > self.cfg.max_particles {
            return Err(Error::Gpu(format!(
                "set_fsi_scene: total={total} > max_particles={}",
                self.cfg.max_particles
            )));
        }
        let mut pos: Vec<[f32; 4]> = Vec::with_capacity(total);
        pos.extend(fluid.iter().chain(walls).map(|p| [p[0], p[1], p[2], 0.0]));
        let mut vel = vec![[0.0f32; 4]; pos.len()];
        let mut starts = Vec::with_capacity(bodies.len());
        for body in &bodies {
            starts.push(pos.len() as u32);
            for (p, v) in body.world_samples() {
                pos.push(vec4(p));
                vel.push(vec4(v));
            }
        }
        let zeros = vec![[0.0f32; 4]; total];
        molla_core::gpu_write_buffer!(queue, &self.p_pos, 0, bytemuck::cast_slice(&pos));
        molla_core::gpu_write_buffer!(queue, &self.p_vel, 0, bytemuck::cast_slice(&vel));
        molla_core::gpu_write_buffer!(queue, &self.p_accel, 0, bytemuck::cast_slice(&zeros));
        molla_core::gpu_write_buffer!(queue, &self.p_force, 0, bytemuck::cast_slice(&zeros));
        molla_core::gpu_write_buffer!(
            queue,
            &self.p_density,
            0,
            bytemuck::cast_slice(&vec![self.cfg.rest_density; total]),
        );
        molla_core::gpu_write_buffer!(
            queue,
            &self.p_pressure,
            0,
            bytemuck::cast_slice(&vec![0.0f32; total]),
        );
        molla_core::gpu_write_buffer!(
            queue,
            &self.p_stress,
            0,
            bytemuck::cast_slice(&vec![0.0f32; total * 6]),
        );
        self.n_fluid = fluid.len() as u32;
        self.particle_count = total as u32;
        self.bodies = bodies;
        self.body_starts = starts;
        Ok(())
    }

    /// Number of coupled rigid bodies.
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// A coupled rigid body.
    pub fn body(&self, i: usize) -> &SphRigidBody {
        &self.bodies[i]
    }

    /// A coupled rigid body, to set its state before the next [`Self::step_fsi`].
    pub fn body_mut(&mut self, i: usize) -> &mut SphRigidBody {
        &mut self.bodies[i]
    }

    /// Place every body's samples from its state, run `substeps` substeps
    /// of `dt`, and return the mean fluid wrench on each body over them.
    pub fn step_fsi(&mut self, engine: &Engine, dt: f32, substeps: u32) -> Result<Vec<SphWrench>> {
        let (device, queue) = self.engine_handles(engine)?;
        if substeps == 0 {
            return Ok(vec![SphWrench::default(); self.bodies.len()]);
        }
        let mut anchors = Vec::with_capacity(self.bodies.len());
        for (body, &start) in self.bodies.iter().zip(&self.body_starts) {
            let (pos, vel): (Vec<_>, Vec<_>) = body.world_samples().unzip();
            let world: Vec<[f32; 4]> = pos.iter().map(|p| vec4(*p)).collect();
            let speed: Vec<[f32; 4]> = vel.iter().map(|v| vec4(*v)).collect();
            molla_core::gpu_write_buffer!(
                queue,
                &self.p_pos,
                start as u64 * 16,
                bytemuck::cast_slice(&world)
            );
            molla_core::gpu_write_buffer!(
                queue,
                &self.p_vel,
                start as u64 * 16,
                bytemuck::cast_slice(&speed)
            );
            anchors.push(pos);
        }
        self.clear_boundary_forces(&queue);
        self.step_with(&device, &queue, dt, substeps)?;
        let forces = self.read_boundary_forces_with(&device, &queue)?;
        let scale = 1.0 / substeps as f64;
        Ok(self
            .bodies
            .iter()
            .zip(&self.body_starts)
            .zip(&anchors)
            .map(|((body, &start), anchor)| {
                let base = (start - self.n_fluid) as usize;
                let mut wrench = SphWrench::default();
                for (k, x) in anchor.iter().enumerate() {
                    let f = forces[base + k] * scale;
                    wrench.force += f;
                    wrench.torque += (*x - body.com).cross(f);
                }
                wrench
            })
            .collect())
    }

    /// Zero the per-sample force sums.
    pub fn clear_boundary_forces(&self, queue: &wgpu::Queue) {
        let count = (self.particle_count - self.n_fluid) as usize;
        if count > 0 {
            molla_core::gpu_write_buffer!(
                queue,
                &self.p_force,
                self.n_fluid as u64 * 16,
                bytemuck::cast_slice(&vec![[0.0f32; 4]; count]),
            );
        }
    }

    /// Force on every boundary sample (walls, then bodies), summed over the
    /// substeps since the last [`Self::clear_boundary_forces`].
    pub fn read_boundary_forces_with(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<Vec3>> {
        let count = self.particle_count - self.n_fluid;
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = count as u64 * 16;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::sph read_forces"),
        });
        encoder.copy_buffer_to_buffer(
            &self.p_force,
            self.n_fluid as u64 * 16,
            &self.stage_pos,
            0,
            bytes,
        );
        queue.submit(std::iter::once(encoder.finish()));
        let data = map_blocking(device, &self.stage_pos, bytes)?;
        let raw: Vec<[f32; 4]> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        self.stage_pos.unmap();
        Ok(raw
            .iter()
            .map(|f| Vec3::new(f[0] as f64, f[1] as f64, f[2] as f64))
            .collect())
    }

    /// Advance one substep.
    pub fn step(&mut self, engine: &Engine, dt: f32) -> Result<()> {
        self.step_n(engine, dt, 1)
    }

    /// Advance `substeps` substeps of size `dt` in one GPU submission.
    pub fn step_n(&mut self, engine: &Engine, dt: f32, substeps: u32) -> Result<()> {
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("step_n: no device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("step_n: no queue".into()))?
            .clone();
        self.step_with(&device, &queue, dt, substeps)
    }

    /// Advance `substeps` substeps against raw `wgpu` handles.
    pub fn step_with(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt: f32,
        substeps: u32,
    ) -> Result<()> {
        if self.particle_count == 0 || substeps == 0 {
            return Ok(());
        }
        let grid_total = (self.grid_res as u64).pow(3) as u32;
        let uniforms = Uniforms {
            particle_count: self.particle_count,
            grid_res: self.grid_res,
            grid_total,
            max_per_cell: self.cfg.max_per_cell,
            grid_origin: self.grid_origin,
            cell_size: self.cell_size,
            domain_min: self.cfg.domain_min,
            h: self.cfg.h,
            domain_max: self.cfg.domain_max,
            dt,
            mass: self.cfg.particle_mass,
            rest_density: self.cfg.rest_density,
            stiffness_b: self.cfg.stiffness_b,
            gamma: self.cfg.gamma,
            viscosity: self.cfg.viscosity,
            wall_restitution: self.cfg.wall_restitution,
            sound_speed: self.cfg.sound_speed(),
            n_fluid: self.n_fluid,
            gravity: self.cfg.gravity,
            friction: self.cfg.friction,
            boundary_viscosity: self.cfg.boundary_viscosity,
            _pad: [0.0; 3],
        };
        molla_core::gpu_write_buffer!(queue, &self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let groups_grid = grid_total.div_ceil(WORKGROUP_SIZE).max(1);
        let groups_part = self.particle_count.div_ceil(WORKGROUP_SIZE).max(1);
        let groups_fluid = self.n_fluid.div_ceil(WORKGROUP_SIZE).max(1);
        let groups_boundary = (self.particle_count - self.n_fluid)
            .div_ceil(WORKGROUP_SIZE)
            .max(1);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::sph encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("molla::sph step"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bg_uniforms, &[]);
            pass.set_bind_group(1, &self.bg_particles, &[]);
            pass.set_bind_group(2, &self.bg_grid, &[]);
            for _ in 0..substeps {
                pass.set_pipeline(&self.pipe_reset);
                pass.dispatch_workgroups(groups_grid, 1, 1);
                pass.set_pipeline(&self.pipe_build);
                pass.dispatch_workgroups(groups_part, 1, 1);
                pass.set_pipeline(&self.pipe_psi);
                pass.dispatch_workgroups(groups_boundary, 1, 1);
                pass.set_pipeline(&self.pipe_density);
                pass.dispatch_workgroups(groups_fluid, 1, 1);
                pass.set_pipeline(&self.pipe_stress);
                pass.dispatch_workgroups(groups_part, 1, 1);
                pass.set_pipeline(&self.pipe_forces);
                pass.dispatch_workgroups(groups_part, 1, 1);
                pass.set_pipeline(&self.pipe_integrate);
                pass.dispatch_workgroups(groups_part, 1, 1);
            }
        }
        queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }

    /// Read fluid particle positions back to the host (blocking).
    pub fn read_positions(&mut self, engine: &Engine) -> Result<Vec<[f32; 3]>> {
        let (device, queue) = self.engine_handles(engine)?;
        self.read_positions_with(&device, &queue)
    }

    /// Read fluid particle positions back against raw `wgpu` handles.
    pub fn read_positions_with(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[f32; 3]>> {
        let raw = read_vec4(device, queue, &self.p_pos, &self.stage_pos, self.n_fluid)?;
        Ok(raw.iter().map(|p| [p[0], p[1], p[2]]).collect())
    }

    /// Read fluid particle velocities back against raw `wgpu` handles.
    pub fn read_velocities_with(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[f32; 3]>> {
        let raw = read_vec4(device, queue, &self.p_vel, &self.stage_vel, self.n_fluid)?;
        Ok(raw.iter().map(|v| [v[0], v[1], v[2]]).collect())
    }

    /// Read per-fluid-particle densities back to the host (blocking).
    pub fn read_densities(&mut self, engine: &Engine) -> Result<Vec<f32>> {
        let (device, queue) = self.engine_handles(engine)?;
        self.read_densities_with(&device, &queue)
    }

    /// Read per-fluid-particle densities back against raw `wgpu` handles.
    pub fn read_densities_with(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<f32>> {
        if self.n_fluid == 0 {
            return Ok(vec![]);
        }
        let bytes = (self.n_fluid as u64) * 4;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::sph read_densities"),
        });
        encoder.copy_buffer_to_buffer(&self.p_density, 0, &self.stage_scalar, 0, bytes);
        queue.submit(std::iter::once(encoder.finish()));
        let data = map_blocking(device, &self.stage_scalar, bytes)?;
        let out: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&data).to_vec();
        drop(data);
        self.stage_scalar.unmap();
        Ok(out)
    }

    fn engine_handles(
        &self,
        engine: &Engine,
    ) -> Result<(std::sync::Arc<wgpu::Device>, std::sync::Arc<wgpu::Queue>)> {
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("sph readback: no device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("sph readback: no queue".into()))?
            .clone();
        Ok((device, queue))
    }
}

fn vec4(v: Vec3) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, 0.0]
}

fn read_vec4(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    stage: &wgpu::Buffer,
    count: u32,
) -> Result<Vec<[f32; 4]>> {
    if count == 0 {
        return Ok(vec![]);
    }
    let bytes = (count as u64) * 16;
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("molla::sph readback"),
    });
    encoder.copy_buffer_to_buffer(src, 0, stage, 0, bytes);
    queue.submit(std::iter::once(encoder.finish()));
    let data = map_blocking(device, stage, bytes)?;
    let raw: Vec<[f32; 4]> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    stage.unmap();
    Ok(raw[..count as usize].to_vec())
}

fn map_blocking(
    device: &wgpu::Device,
    stage: &wgpu::Buffer,
    bytes: u64,
) -> Result<wgpu::BufferView> {
    let slice = stage.slice(0..bytes);
    let (sender, receiver) = std::sync::mpsc::channel::<Result<()>>();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        sender
            .send(r.map_err(|e| Error::Gpu(format!("sph readback: {e:?}"))))
            .ok();
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| Error::Gpu(format!("sph readback poll: {e:?}")))?;
    receiver
        .recv()
        .map_err(|e| Error::Gpu(format!("sph readback recv: {e:?}")))??;
    Ok(molla_core::gpu_readback!(slice))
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

fn buffer_entry(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buf.as_entire_binding(),
    }
}
