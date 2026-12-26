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
//!
//! The pressure comes from one of two solvers ([`PressureSolver`]): the
//! Tait equation of state (WCSPH, explicit, `dt <= SphConfig::stable_dt`),
//! or divergence-free SPH (DFSPH), which solves for the pressure that keeps
//! density and its rate at rest, with steps set by the CFL condition on the
//! flow speed instead of the sound speed. Its Jacobi iterations run on the
//! GPU with indirect dispatches that a check pass zeroes once the mean
//! residual is under the tolerance. [`SphSimulation::step_coupled`] moves
//! the bodies with the fluid inside the density iterations (strong two-way
//! coupling): every iteration it hands the fluid's impulse on each body to
//! a rigid solver the caller gives, and each body's twist that solver
//! returns moves the body's samples for the next residual.
//! `crate::coupling::SphRigid` uses `RigidWorld` as that solver.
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
use crate::math::{SpatialVector, Vec3};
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
    solver: u32,
    fluid_groups: u32,
    min_iterations: u32,

    max_error: f32,
    max_error_v: f32,
    max_iterations: u32,
    max_iterations_v: u32,

    n_bodies: u32,
    body_first: u32,
    sample_groups: u32,
    coupled: u32,
}

/// Rigid body state on the GPU; matches `Body` in `sph.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct GpuBody {
    com: [f32; 4],
    rot: [f32; 4],
    vel: [f32; 4],
    omega: [f32; 4],
    force: [f32; 4],
    torque: [f32; 4],
    dv: [f32; 4],
    dw: [f32; 4],
    range: [u32; 4],
}

/// Most rigid bodies in one scene.
const MAX_BODIES: usize = 256;

/// Words of the DFSPH control buffer: dispatch arguments, solve state, stats.
const CTRL_WORDS: usize = 20;
const CTRL_DONE: usize = 10;
const CTRL_DENSITY: usize = 11;
const CTRL_DIVERGENCE: usize = 14;
/// Byte offset of the indirect arguments over the body samples.
const ARGS_SAMPLES: u64 = 12;

/// Pressure solver of an [`SphSimulation`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PressureSolver {
    /// Tait equation of state, explicit: stable up to [`SphConfig::stable_dt`].
    Wcsph,
    /// Divergence-free SPH: constant-density and divergence-free pressure solves.
    Dfsph(DfsphSettings),
}

/// Tolerances and iteration caps of the DFSPH solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DfsphSettings {
    /// Mean compression left by the density solve, as a fraction of `rho0`.
    pub max_density_error: f32,
    /// Mean compression the divergence left after the solve would build up over one step,
    /// as a fraction of `rho0`.
    pub max_divergence_error: f32,
    /// Fewest density-solve iterations per step.
    pub min_iterations: u32,
    /// Most density-solve iterations per step.
    pub max_iterations: u32,
    /// Most divergence-solve iterations per step; at least one runs.
    pub max_divergence_iterations: u32,
    /// Run the divergence-free solve before the non-pressure forces.
    pub divergence_solve: bool,
}

impl Default for DfsphSettings {
    fn default() -> Self {
        Self {
            max_density_error: 1e-4,
            max_divergence_error: 1e-3,
            min_iterations: 2,
            max_iterations: 100,
            max_divergence_iterations: 100,
            divergence_solve: true,
        }
    }
}

/// What the DFSPH solves did: the last substep, and the most iterations since the last read.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DfsphStats {
    pub density_iterations: u32,
    /// Mean compression left, as a fraction of `rho0`.
    pub density_error: f32,
    pub max_density_iterations: u32,
    pub divergence_iterations: u32,
    /// Mean compression rate left, as a fraction of `rho0` per second.
    pub divergence_error: f32,
    pub max_divergence_iterations: u32,
}

/// Compute pipelines of the DFSPH passes.
struct DfsphPipelines {
    factor: wgpu::ComputePipeline,
    divergence_init: wgpu::ComputePipeline,
    density_init: wgpu::ComputePipeline,
    accel_density: wgpu::ComputePipeline,
    accel_divergence: wgpu::ComputePipeline,
    density_update: wgpu::ComputePipeline,
    divergence_update: wgpu::ComputePipeline,
    begin: wgpu::ComputePipeline,
    check_density: wgpu::ComputePipeline,
    check_divergence: wgpu::ComputePipeline,
    reaction_density: wgpu::ComputePipeline,
    reaction_divergence: wgpu::ComputePipeline,
    kick: wgpu::ComputePipeline,
    store: wgpu::ComputePipeline,
    body_sum: wgpu::ComputePipeline,
    body_probe_density: wgpu::ComputePipeline,
    body_probe_divergence: wgpu::ComputePipeline,
    body_sample_change: wgpu::ComputePipeline,
    body_place: wgpu::ComputePipeline,
}

/// Workgroup counts of one step.
#[derive(Clone, Copy)]
struct Groups {
    grid: u32,
    particles: u32,
    fluid: u32,
    boundary: u32,
    samples: u32,
    bodies: u32,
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

    solver: PressureSolver,
    dfsph: DfsphPipelines,
    d_kappa: wgpu::Buffer,
    d_kappa_v: wgpu::Buffer,
    d_ctrl: wgpu::Buffer,
    _dfsph: [wgpu::Buffer; 3],
    b_body: wgpu::Buffer,
    b_local: wgpu::Buffer,
    bg_dfsph: wgpu::BindGroup,
    bg_dfsph_ctrl: wgpu::BindGroup,
    stage_ctrl: wgpu::Buffer,
    stage_body: wgpu::Buffer,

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
        // Group 3 without and with the control buffer, which is also the
        // indirect dispatch argument and is bound only for begin and check.
        let layout_dfsph = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::sph dfsph"),
            entries: &storage_entries(7, false),
        });
        let layout_dfsph_ctrl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::sph dfsph control"),
            entries: &storage_entries(8, false),
        });

        let layout = |dfsph: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("molla::sph pipeline layout"),
                bind_group_layouts: &[
                    Some(&layout_uniforms),
                    Some(&layout_particles),
                    Some(&layout_grid),
                    Some(dfsph),
                ],
                immediate_size: 0,
            })
        };
        let pipeline_layout = layout(&layout_dfsph);
        let pipeline_layout_ctrl = layout(&layout_dfsph_ctrl);

        let mk_with = |entry: &str, layout: &wgpu::PipelineLayout| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let mk = |entry: &str| mk_with(entry, &pipeline_layout);
        let dfsph = DfsphPipelines {
            factor: mk("dfsph_factor"),
            divergence_init: mk("dfsph_divergence_init"),
            density_init: mk("dfsph_density_init"),
            accel_density: mk("dfsph_accel_density"),
            accel_divergence: mk("dfsph_accel_divergence"),
            density_update: mk("dfsph_density_update"),
            divergence_update: mk("dfsph_divergence_update"),
            begin: mk_with("dfsph_begin", &pipeline_layout_ctrl),
            check_density: mk_with("dfsph_check_density", &pipeline_layout_ctrl),
            check_divergence: mk_with("dfsph_check_divergence", &pipeline_layout_ctrl),
            reaction_density: mk("dfsph_reaction_density"),
            reaction_divergence: mk("dfsph_reaction_divergence"),
            kick: mk("dfsph_kick"),
            store: mk("dfsph_store"),
            body_sum: mk("body_sum"),
            body_probe_density: mk("body_probe_density"),
            body_probe_divergence: mk("body_probe_divergence"),
            body_sample_change: mk("body_sample_change"),
            body_place: mk("body_place"),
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

        let d_factor = mk_buf("sph.d_factor", n * 4, storage);
        let d_rho_adv = mk_buf("sph.d_rho_adv", n * 4, storage);
        let d_kappa = mk_buf("sph.d_kappa", n * 4, storage);
        let d_kappa_v = mk_buf("sph.d_kappa_v", n * 4, storage);
        let d_err = mk_buf("sph.d_err", n * 4, storage);
        let d_ctrl = mk_buf(
            "sph.d_ctrl",
            (CTRL_WORDS * 4) as u64,
            storage | wgpu::BufferUsages::INDIRECT,
        );
        let body_bytes = (MAX_BODIES * std::mem::size_of::<GpuBody>()) as u64;
        let b_body = mk_buf("sph.b_body", body_bytes, storage);
        let b_local = mk_buf("sph.b_local", n * 16, storage);
        let dfsph_entries = [
            buffer_entry(0, &d_factor),
            buffer_entry(1, &d_rho_adv),
            buffer_entry(2, &d_kappa),
            buffer_entry(3, &d_kappa_v),
            buffer_entry(4, &d_err),
            buffer_entry(5, &b_body),
            buffer_entry(6, &b_local),
            buffer_entry(7, &d_ctrl),
        ];
        let bg_dfsph = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::sph dfsph bg"),
            layout: &layout_dfsph,
            entries: &dfsph_entries[..7],
        });
        let bg_dfsph_ctrl = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::sph dfsph control bg"),
            layout: &layout_dfsph_ctrl,
            entries: &dfsph_entries,
        });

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
        let stage_ctrl = mk_stage("molla::sph stage_ctrl", (CTRL_WORDS * 4) as u64);
        let stage_body = mk_stage("molla::sph stage_body", body_bytes);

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
            solver: PressureSolver::Wcsph,
            dfsph,
            d_kappa,
            d_kappa_v,
            d_ctrl,
            _dfsph: [d_factor, d_rho_adv, d_err],
            b_body,
            b_local,
            bg_dfsph,
            bg_dfsph_ctrl,
            stage_ctrl,
            stage_body,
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

    /// Pressure solver in use.
    pub fn pressure_solver(&self) -> PressureSolver {
        self.solver
    }

    /// Choose the pressure solver; DFSPH is for liquids (`friction == 0`).
    pub fn set_pressure_solver(&mut self, solver: PressureSolver) -> Result<()> {
        if let PressureSolver::Dfsph(s) = solver {
            if self.cfg.friction > 0.0 {
                return Err(Error::Solver(
                    "DFSPH solves liquids; the granular preset needs WCSPH".into(),
                ));
            }
            if s.min_iterations > s.max_iterations
                || !(s.max_density_error > 0.0 && s.max_divergence_error > 0.0)
            {
                return Err(Error::Solver(format!("invalid DFSPH settings {s:?}")));
            }
        }
        self.solver = solver;
        Ok(())
    }

    /// DFSPH solve statistics; clears the most-iterations counters.
    pub fn read_dfsph_stats(&mut self, engine: &Engine) -> Result<DfsphStats> {
        let (device, queue) = self.engine_handles(engine)?;
        let bytes = (CTRL_WORDS * 4) as u64;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::sph read_dfsph_stats"),
        });
        encoder.copy_buffer_to_buffer(&self.d_ctrl, 0, &self.stage_ctrl, 0, bytes);
        queue.submit(std::iter::once(encoder.finish()));
        let data = map_blocking(&device, &self.stage_ctrl, bytes)?;
        let w: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        self.stage_ctrl.unmap();
        for at in [CTRL_DENSITY + 2, CTRL_DIVERGENCE + 2] {
            molla_core::gpu_write_buffer!(queue, &self.d_ctrl, (at * 4) as u64, &[0u8; 4]);
        }
        Ok(DfsphStats {
            density_iterations: w[CTRL_DENSITY],
            density_error: f32::from_bits(w[CTRL_DENSITY + 1]),
            max_density_iterations: w[CTRL_DENSITY + 2],
            divergence_iterations: w[CTRL_DIVERGENCE],
            divergence_error: f32::from_bits(w[CTRL_DIVERGENCE + 1]),
            max_divergence_iterations: w[CTRL_DIVERGENCE + 2],
        })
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
        if bodies.len() > MAX_BODIES {
            return Err(Error::Gpu(format!(
                "set_fsi_scene: {} bodies > {MAX_BODIES}",
                bodies.len()
            )));
        }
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
        let rest = vec![0.0f32; total];
        molla_core::gpu_write_buffer!(queue, &self.d_kappa, 0, bytemuck::cast_slice(&rest));
        molla_core::gpu_write_buffer!(queue, &self.d_kappa_v, 0, bytemuck::cast_slice(&rest));
        molla_core::gpu_write_buffer!(
            queue,
            &self.d_ctrl,
            0,
            bytemuck::cast_slice(&[0u32; CTRL_WORDS])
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
    /// of `dt` with the bodies held on their velocities, and return the
    /// mean fluid wrench on each body over them.
    pub fn step_fsi(&mut self, engine: &Engine, dt: f32, substeps: u32) -> Result<Vec<SphWrench>> {
        let (device, queue) = self.engine_handles(engine)?;
        if substeps == 0 {
            return Ok(vec![SphWrench::default(); self.bodies.len()]);
        }
        let anchors = self.place_samples(&queue);
        self.clear_boundary_forces(&queue);
        self.step_encoded(&device, &queue, dt, substeps)?;
        let forces = self.read_boundary_forces_with(&device, &queue)?;
        let scale = 1.0 / substeps as f64;
        let wrenches = self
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
            .collect();
        Ok(wrenches)
    }

    /// One DFSPH substep of `dt` with every body moved by `rigid`. Given the
    /// fluid's impulse on each body over the step (world axes, at its centre
    /// of mass), `rigid` returns each body's twist at the end of the step
    /// (world axes, linear at the centre of mass). The density solve asks it
    /// once per iteration, then once more for the final pressure, whose
    /// answer the step ends on. Returns the fluid's mean wrench on each body
    /// over the step from that last call, and keeps the last twists as the
    /// bodies' velocities.
    pub fn step_coupled(
        &mut self,
        engine: &Engine,
        dt: f32,
        rigid: &mut dyn FnMut(&[SpatialVector]) -> Result<Vec<SpatialVector>>,
    ) -> Result<Vec<SphWrench>> {
        let (device, queue) = self.engine_handles(engine)?;
        let PressureSolver::Dfsph(s) = self.solver else {
            return Err(Error::Solver("step_coupled needs the DFSPH solver".into()));
        };
        if !(dt.is_finite() && dt > 0.0) {
            return Err(Error::Solver(format!("step_coupled: invalid dt {dt}")));
        }
        if self.particle_count == 0 || self.bodies.is_empty() {
            self.step_encoded(&device, &queue, dt, 1)?;
            return Ok(Vec::new());
        }
        self.place_samples(&queue);
        self.clear_boundary_forces(&queue);
        self.write_local(&queue);
        let g = self.write_uniforms(&queue, dt, true);
        let mut gpu = self.gpu_bodies();
        let dt64 = f64::from(dt);
        let impulse = |held: &[SpatialVector], forces: &[SpatialVector]| -> Vec<SpatialVector> {
            held.iter()
                .zip(forces)
                .map(|(&h, &f)| h + f * dt64)
                .collect()
        };

        // Divergence solve with the bodies on their velocities, then the
        // non-pressure forces: the impulse the bodies hold before the density solve.
        molla_core::gpu_write_buffer!(queue, &self.b_body, 0, bytemuck::cast_slice(&gpu));
        self.submit(&device, &queue, |sim, pass| {
            let p = &sim.dfsph;
            sim.encode_density(pass, g);
            run(pass, &p.factor, g.fluid);
            run(pass, &p.body_sample_change, g.samples);
            if s.divergence_solve {
                run(pass, &p.divergence_init, g.fluid);
                sim.encode_solve(
                    pass,
                    [
                        &p.accel_divergence,
                        &p.divergence_update,
                        &p.check_divergence,
                    ],
                    s.max_divergence_iterations.max(1),
                );
                run(pass, &p.accel_divergence, g.fluid);
                run(pass, &p.reaction_divergence, g.boundary);
                run(pass, &p.body_probe_divergence, g.samples);
                run(pass, &p.body_sum, g.bodies);
                run(pass, &p.kick, g.fluid);
            }
            run(pass, &sim.pipe_forces, g.particles);
            run(pass, &p.body_sum, g.bodies);
            run(pass, &p.kick, g.fluid);
        });
        let (forces, _) = self.read_loads(&device, &queue)?;
        let held = impulse(&vec![SpatialVector::ZERO; forces.len()], &forces);
        let base = self.ask(rigid, &held)?;
        for (b, t) in gpu.iter_mut().zip(&base) {
            b.vel = vec4(t.linear);
            b.omega = vec4(t.angular);
        }

        // Density solve, asking `rigid` for the bodies' response every iteration.
        molla_core::gpu_write_buffer!(queue, &self.b_body, 0, bytemuck::cast_slice(&gpu));
        self.submit(&device, &queue, |sim, pass| {
            let p = &sim.dfsph;
            run(pass, &p.body_place, g.samples);
            run(pass, &p.density_init, g.fluid);
            pass.set_bind_group(3, &sim.bg_dfsph_ctrl, &[]);
            run(pass, &p.begin, 1);
            pass.set_bind_group(3, &sim.bg_dfsph, &[]);
            sim.encode_pressure(pass, g);
        });
        let mut last = None;
        for _ in 0..=s.max_iterations {
            let (forces, done) = self.read_loads(&device, &queue)?;
            if done {
                last = Some(forces);
                break;
            }
            let twists = self.ask(rigid, &impulse(&held, &forces))?;
            for ((b, t), o) in gpu.iter_mut().zip(&twists).zip(&base) {
                b.dv = vec4(t.linear - o.linear);
                b.dw = vec4(t.angular - o.angular);
            }
            molla_core::gpu_write_buffer!(queue, &self.b_body, 0, bytemuck::cast_slice(&gpu));
            self.submit(&device, &queue, |sim, pass| {
                let p = &sim.dfsph;
                pass.set_pipeline(&p.body_sample_change);
                pass.dispatch_workgroups_indirect(&sim.d_ctrl, ARGS_SAMPLES);
                pass.set_pipeline(&p.density_update);
                pass.dispatch_workgroups_indirect(&sim.d_ctrl, 0);
                pass.set_bind_group(3, &sim.bg_dfsph_ctrl, &[]);
                run(pass, &p.check_density, 1);
                pass.set_bind_group(3, &sim.bg_dfsph, &[]);
                sim.encode_pressure(pass, g);
            });
        }
        let forces = match last {
            Some(forces) => forces,
            None => self.read_loads(&device, &queue)?.0,
        };

        // The final pressure's impulse, read with the converged flag, and the fluid's position update.
        self.submit(&device, &queue, |sim, pass| {
            let p = &sim.dfsph;
            run(pass, &p.reaction_density, g.boundary);
            run(pass, &sim.pipe_integrate, g.particles);
            run(pass, &p.store, g.fluid);
        });
        let total = impulse(&held, &forces);
        let end = self.ask(rigid, &total)?;
        for (body, t) in self.bodies.iter_mut().zip(&end) {
            body.linear_velocity = t.linear;
            body.angular_velocity = t.angular;
        }
        Ok(total
            .iter()
            .map(|j| SphWrench {
                force: j.linear * (1.0 / dt64),
                torque: j.angular * (1.0 / dt64),
            })
            .collect())
    }

    /// `rigid`'s twists for `impulses`, one finite twist per body.
    fn ask(
        &self,
        rigid: &mut dyn FnMut(&[SpatialVector]) -> Result<Vec<SpatialVector>>,
        impulses: &[SpatialVector],
    ) -> Result<Vec<SpatialVector>> {
        let twists = rigid(impulses)?;
        if twists.len() != self.bodies.len() {
            return Err(Error::Solver(format!(
                "step_coupled: {} twists for {} bodies",
                twists.len(),
                self.bodies.len()
            )));
        }
        if twists
            .iter()
            .any(|t| !t.linear.is_finite() || !t.angular.is_finite())
        {
            return Err(Error::Solver("step_coupled: non-finite twist".into()));
        }
        Ok(twists)
    }

    /// Write every body's sample positions and velocities from its state;
    /// returns the positions.
    fn place_samples(&self, queue: &wgpu::Queue) -> Vec<Vec<Vec3>> {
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
        anchors
    }

    /// Every body's state for the GPU, with no force or velocity change.
    fn gpu_bodies(&self) -> Vec<GpuBody> {
        self.bodies
            .iter()
            .zip(&self.body_starts)
            .map(|(body, &start)| {
                let q = body.pose.rotation;
                GpuBody {
                    com: vec4(body.com),
                    rot: [q.x as f32, q.y as f32, q.z as f32, q.w as f32],
                    vel: vec4(body.linear_velocity),
                    omega: vec4(body.angular_velocity),
                    range: [start, body.samples.len() as u32, 0, 0],
                    ..GpuBody::default()
                }
            })
            .collect()
    }

    /// Upload every body sample's offset from its body's centre of mass.
    fn write_local(&self, queue: &wgpu::Queue) {
        for (k, (body, &start)) in self.bodies.iter().zip(&self.body_starts).enumerate() {
            let local_com = body.pose.rotation.inverse() * (body.com - body.pose.position);
            let local: Vec<[f32; 4]> = body
                .samples
                .iter()
                .map(|s| {
                    let r = *s - local_com;
                    [r.x as f32, r.y as f32, r.z as f32, f32::from_bits(k as u32)]
                })
                .collect();
            molla_core::gpu_write_buffer!(
                queue,
                &self.b_local,
                start as u64 * 16,
                bytemuck::cast_slice(&local)
            );
        }
    }

    /// Every body's summed fluid force and torque, and whether the running
    /// solve has stopped.
    fn read_loads(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(Vec<SpatialVector>, bool)> {
        let bytes = (self.bodies.len() * std::mem::size_of::<GpuBody>()) as u64;
        let words = (CTRL_WORDS * 4) as u64;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::sph read_loads"),
        });
        encoder.copy_buffer_to_buffer(&self.b_body, 0, &self.stage_body, 0, bytes);
        encoder.copy_buffer_to_buffer(&self.d_ctrl, 0, &self.stage_ctrl, 0, words);
        queue.submit(std::iter::once(encoder.finish()));
        let [ctrl, body] = map_all(
            device,
            [(&self.stage_ctrl, words), (&self.stage_body, bytes)],
        )?;
        let done = bytemuck::cast_slice::<u8, u32>(&ctrl)[CTRL_DONE] != 0;
        let gpu: Vec<GpuBody> = bytemuck::cast_slice(&body).to_vec();
        drop((ctrl, body));
        self.stage_ctrl.unmap();
        self.stage_body.unmap();
        let v = |a: [f32; 4]| Vec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
        let loads = gpu
            .iter()
            .map(|b| SpatialVector::new(v(b.force), v(b.torque)))
            .collect();
        Ok((loads, done))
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
        self.step_encoded(device, queue, dt, substeps)
    }

    /// Advance `substeps` substeps of `dt` in one submission.
    fn step_encoded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt: f32,
        substeps: u32,
    ) -> Result<()> {
        if self.particle_count == 0 || substeps == 0 {
            return Ok(());
        }
        let groups = self.write_uniforms(queue, dt, false);
        let dfsph = match self.solver {
            PressureSolver::Dfsph(s) => Some(s),
            PressureSolver::Wcsph => None,
        };
        self.submit(device, queue, |sim, pass| {
            for _ in 0..substeps {
                match dfsph {
                    None => sim.encode_wcsph(pass, groups),
                    Some(s) => sim.encode_dfsph(pass, groups, &s),
                }
            }
        });
        Ok(())
    }

    /// Upload the uniforms of a substep of `dt`, with the body samples
    /// following their bodies' velocity changes when `coupled`; returns the
    /// workgroup counts.
    fn write_uniforms(&self, queue: &wgpu::Queue, dt: f32, coupled: bool) -> Groups {
        let grid_total = (self.grid_res as u64).pow(3) as u32;
        let body_first = self
            .body_starts
            .first()
            .copied()
            .unwrap_or(self.particle_count);
        let groups = Groups {
            grid: grid_total.div_ceil(WORKGROUP_SIZE).max(1),
            particles: self.particle_count.div_ceil(WORKGROUP_SIZE).max(1),
            fluid: self.n_fluid.div_ceil(WORKGROUP_SIZE).max(1),
            boundary: (self.particle_count - self.n_fluid)
                .div_ceil(WORKGROUP_SIZE)
                .max(1),
            samples: (self.particle_count - body_first)
                .div_ceil(WORKGROUP_SIZE)
                .max(1),
            bodies: self.bodies.len() as u32,
        };
        let settings = match self.solver {
            PressureSolver::Dfsph(s) => s,
            PressureSolver::Wcsph => DfsphSettings::default(),
        };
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
            solver: u32::from(matches!(self.solver, PressureSolver::Dfsph(_))),
            fluid_groups: groups.fluid,
            min_iterations: settings.min_iterations,
            max_error: settings.max_density_error,
            max_error_v: settings.max_divergence_error,
            max_iterations: settings.max_iterations,
            max_iterations_v: settings.max_divergence_iterations.max(1),
            n_bodies: groups.bodies,
            body_first,
            sample_groups: groups.samples,
            coupled: u32::from(coupled),
        };
        molla_core::gpu_write_buffer!(queue, &self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        groups
    }

    /// Encode one compute pass with every bind group set, and submit it.
    fn submit(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encode: impl FnOnce(&Self, &mut wgpu::ComputePass<'_>),
    ) {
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
            pass.set_bind_group(3, &self.bg_dfsph, &[]);
            encode(self, &mut pass);
        }
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Grid, boundary psi and fluid density, shared by both solvers.
    fn encode_density(&self, pass: &mut wgpu::ComputePass<'_>, g: Groups) {
        run(pass, &self.pipe_reset, g.grid);
        run(pass, &self.pipe_build, g.particles);
        run(pass, &self.pipe_psi, g.boundary);
        run(pass, &self.pipe_density, g.fluid);
    }

    fn encode_wcsph(&self, pass: &mut wgpu::ComputePass<'_>, g: Groups) {
        self.encode_density(pass, g);
        run(pass, &self.pipe_stress, g.particles);
        run(pass, &self.pipe_forces, g.particles);
        run(pass, &self.pipe_integrate, g.particles);
    }

    /// One DFSPH step: divergence solve, non-pressure forces, density
    /// solve, then the pressure reaction on every boundary sample and the
    /// position update.
    fn encode_dfsph(&self, pass: &mut wgpu::ComputePass<'_>, g: Groups, s: &DfsphSettings) {
        let p = &self.dfsph;
        self.encode_density(pass, g);
        run(pass, &p.factor, g.fluid);
        if s.divergence_solve {
            run(pass, &p.divergence_init, g.fluid);
            self.encode_solve(
                pass,
                [
                    &p.accel_divergence,
                    &p.divergence_update,
                    &p.check_divergence,
                ],
                s.max_divergence_iterations.max(1),
            );
            run(pass, &p.accel_divergence, g.fluid);
            run(pass, &p.reaction_divergence, g.boundary);
            run(pass, &p.kick, g.fluid);
        }
        run(pass, &self.pipe_forces, g.particles);
        run(pass, &p.kick, g.fluid);
        run(pass, &p.density_init, g.fluid);
        self.encode_solve(
            pass,
            [&p.accel_density, &p.density_update, &p.check_density],
            s.max_iterations,
        );
        run(pass, &p.accel_density, g.fluid);
        run(pass, &p.reaction_density, g.boundary);
        run(pass, &self.pipe_integrate, g.particles);
        run(pass, &p.store, g.fluid);
    }

    /// Up to `iterations` Jacobi sweeps, each a pressure acceleration over
    /// the fluid, the pressure update and the convergence check.
    fn encode_solve(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        [accel, update, check]: [&wgpu::ComputePipeline; 3],
        iterations: u32,
    ) {
        pass.set_bind_group(3, &self.bg_dfsph_ctrl, &[]);
        run(pass, &self.dfsph.begin, 1);
        for _ in 0..iterations {
            pass.set_bind_group(3, &self.bg_dfsph, &[]);
            pass.set_pipeline(accel);
            pass.dispatch_workgroups_indirect(&self.d_ctrl, 0);
            pass.set_pipeline(update);
            pass.dispatch_workgroups_indirect(&self.d_ctrl, 0);
            pass.set_bind_group(3, &self.bg_dfsph_ctrl, &[]);
            run(pass, check, 1);
        }
        pass.set_bind_group(3, &self.bg_dfsph, &[]);
    }

    /// After each density iteration, converged or not: the pressure
    /// acceleration over the fluid and the pressure force each body's
    /// samples hold, summed.
    fn encode_pressure(&self, pass: &mut wgpu::ComputePass<'_>, g: Groups) {
        let p = &self.dfsph;
        run(pass, &p.accel_density, g.fluid);
        run(pass, &p.body_probe_density, g.samples);
        run(pass, &p.body_sum, g.bodies);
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

fn run(pass: &mut wgpu::ComputePass<'_>, pipeline: &wgpu::ComputePipeline, groups: u32) {
    pass.set_pipeline(pipeline);
    pass.dispatch_workgroups(groups, 1, 1);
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
    let [view] = map_all(device, [(stage, bytes)])?;
    Ok(view)
}

/// Map the first `bytes` of every staging buffer for reading, with one wait on the device.
fn map_all<const N: usize>(
    device: &wgpu::Device,
    stages: [(&wgpu::Buffer, u64); N],
) -> Result<[wgpu::BufferView; N]> {
    let slices = stages.map(|(stage, bytes)| stage.slice(0..bytes));
    let (sender, receiver) = std::sync::mpsc::channel::<Result<()>>();
    for slice in &slices {
        let sender = sender.clone();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            sender
                .send(r.map_err(|e| Error::Gpu(format!("sph readback: {e:?}"))))
                .ok();
        });
    }
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| Error::Gpu(format!("sph readback poll: {e:?}")))?;
    for _ in 0..N {
        receiver
            .recv()
            .map_err(|e| Error::Gpu(format!("sph readback recv: {e:?}")))??;
    }
    Ok(slices.map(|slice| molla_core::gpu_readback!(slice)))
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
