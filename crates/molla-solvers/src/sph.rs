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
//! coupling) under a rigid solver the caller gives, which returns each
//! body's twist for the fluid's impulse on it. The iterations run on the
//! GPU, each body moving on a linear prediction of that solver's answer
//! anchored on one of its answers; the solver is asked once the solve
//! converges, and the step ends on its answer when the prediction held,
//! else re-anchors (interface quasi-Newton) and solves again, and after
//! [`DfsphSettings::coupling_rounds`] asks it every iteration.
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
use crate::math::{Mat3, SpatialVector, Vec3};
pub use crate::sph_scene::{
    BOUNDARY_INSET, SphConfig, SphRigidBody, SphWrench, box_tank_walls, surface_box,
    surface_capsule, surface_cylinder, surface_sphere,
};
use bytemuck::{Pod, Zeroable};

mod saved;

const WORKGROUP_SIZE: u32 = 64;
/// Most substeps encoded in one GPU submission; longer runs are split.
const SUBMIT_SUBSTEPS: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Uniforms {
    particle_count: u32,
    grid_x: u32,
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

    grid_y: u32,
    grid_z: u32,
    grid_pad: [u32; 2],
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
    held_force: [f32; 4],
    held_torque: [f32; 4],
    anchor_force: [f32; 4],
    anchor_torque: [f32; 4],
    anchor_vel: [f32; 4],
    anchor_omega: [f32; 4],
    /// Response off the anchor: blocks of [`Response`], columns padded to four.
    response: [[f32; 4]; 12],
    /// The free body's inverse inertia in world axes, columns padded to four.
    inverse_inertia: [[f32; 4]; 3],
    /// Its inverse mass, then padding.
    inverse_mass: [f32; 4],
}

/// Byte offset of a body's anchor and response, which the host rewrites between rounds.
const BODY_ANCHOR: usize = std::mem::offset_of!(GpuBody, anchor_force);

/// A body's linear response: twist change (linear, angular) per impulse
/// change (force, torque), row-major.
type Response = [[f64; 6]; 6];

/// Host state of one coupled body across steps.
#[derive(Clone, Copy, Debug, Default)]
struct BodyCoupling {
    /// The fluid's impulse on the body over the last step.
    last: SpatialVector,
    /// Response learned on top of the free body's, in the body's frame.
    correction: Response,
}

/// Most rigid bodies in one scene.
const MAX_BODIES: usize = 256;

/// Words of the DFSPH control buffer: dispatch arguments, solve state, stats.
const CTRL_WORDS: usize = 20;
const CTRL_DONE: usize = 10;
const CTRL_DENSITY: usize = 11;
const CTRL_DIVERGENCE: usize = 14;
const CTRL_LEAST: usize = 17;
/// A density error this many times the least of its solve is rising.
const RISING: f32 = 2.0;
/// Byte offsets of the indirect arguments over the body samples and the bodies.
const ARGS_SAMPLES: u64 = 12;
const ARGS_BODIES: u64 = 24;
/// Workgroups clearing the bodies' diagonal shares and the overflow share.
const SHARE_GROUPS: u32 = (MAX_BODIES as u32 + 1).div_ceil(WORKGROUP_SIZE);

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
    /// Most GPU-side rounds of a coupled density solve before it asks the
    /// rigid solver every iteration; 0 always asks every iteration.
    pub coupling_rounds: u32,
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
            coupling_rounds: 4,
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

/// What the coupled steps did since the scene was set.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CouplingStats {
    pub steps: u64,
    /// GPU-side rounds of the density solve.
    pub rounds: u64,
    /// Rounds that ran out of density iterations off the prediction, their
    /// density error rising, and started again on half the response.
    pub restarts: u64,
    /// Restarted rounds not asked about, a body's load not finite.
    pub refused: u64,
    /// Density iterations, over every round and the iterations asking every time.
    pub iterations: u64,
    /// Steps that ran out of rounds and finished asking every iteration.
    pub fallbacks: u64,
    /// Calls of the rigid solver.
    pub asks: u64,
    /// Waits for the bodies' loads from the GPU.
    pub reads: u64,
    /// Density solves that went on after the GPU stopped them, `rigid`'s
    /// twists for the final pressure off the ones the last iteration moved
    /// the samples on by more than the tolerance.
    pub resumes: u64,
    /// Most such resumes in one step.
    pub most_resumes: u64,
    /// Steps whose density solve reached [`DfsphSettings::max_iterations`]
    /// with those twists still off by more than the tolerance.
    pub unsettled: u64,
    /// Density solves that reached [`DfsphSettings::max_iterations`].
    pub capped: u64,
    /// Furthest a step's last twists were off those ones, over the tolerance.
    pub most_off: f64,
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
    resume: wgpu::ComputePipeline,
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
    body_hold: wgpu::ComputePipeline,
    body_respond: wgpu::ComputePipeline,
    body_clear: wgpu::ComputePipeline,
    body_share_clear: wgpu::ComputePipeline,
    body_share: wgpu::ComputePipeline,
    body_factor: wgpu::ComputePipeline,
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
    grid_res: [u32; 3],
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
    d_kappa_saved: wgpu::Buffer,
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
    coupling: Vec<BodyCoupling>,
    coupling_stats: CouplingStats,
    /// Density iterations encoded per submission of a GPU-side round.
    chunk: u32,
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
        let mut dfsph_layout = storage_entries(7, false);
        dfsph_layout.extend(storage_entries(9, false).pop());
        let layout_dfsph = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::sph dfsph"),
            entries: &dfsph_layout,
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
            resume: mk_with("dfsph_resume", &pipeline_layout_ctrl),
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
            body_hold: mk("body_hold"),
            body_respond: mk("body_respond"),
            body_clear: mk("body_clear"),
            body_share_clear: mk("body_share_clear"),
            body_share: mk("dfsph_body_share"),
            body_factor: mk("dfsph_body_factor"),
        };
        let pipe_reset = mk("reset_grid");
        let pipe_build = mk("build_grid");
        let pipe_psi = mk("compute_psi");
        let pipe_density = mk("compute_density");
        let pipe_stress = mk("compute_stress");
        let pipe_forces = mk("compute_forces");
        let pipe_integrate = mk("integrate");

        let cell_size = cfg.cell_size();
        let (grid_origin, grid_res) = grid(&cfg);
        let grid_total: u64 = grid_res.iter().map(|&n| u64::from(n)).product();
        let cell_bytes = grid_bytes(grid_res, cfg.max_per_cell, &device.limits())?;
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
        let g_cell = mk_buf("sph.g_cell", cell_bytes, storage);

        let d_factor = mk_buf("sph.d_factor", n * 4, storage);
        let d_rho_adv = mk_buf("sph.d_rho_adv", n * 4, storage);
        let d_kappa = mk_buf("sph.d_kappa", n * 4, storage);
        let d_kappa_v = mk_buf("sph.d_kappa_v", n * 4, storage);
        let d_kappa_saved = mk_buf("sph.d_kappa_saved", n * 4, storage);
        let d_err = mk_buf("sph.d_err", n * 4, storage);
        let d_ctrl = mk_buf(
            "sph.d_ctrl",
            (CTRL_WORDS * 4) as u64,
            storage | wgpu::BufferUsages::INDIRECT,
        );
        let body_bytes = (MAX_BODIES * std::mem::size_of::<GpuBody>()) as u64;
        let b_body = mk_buf("sph.b_body", body_bytes, storage);
        let b_local = mk_buf("sph.b_local", n * 16, storage);
        let b_share = mk_buf("sph.b_share", ((MAX_BODIES + 1) * 4) as u64, storage);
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
        let mut held_entries = dfsph_entries[..7].to_vec();
        held_entries.push(buffer_entry(8, &b_share));
        let bg_dfsph = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::sph dfsph bg"),
            layout: &layout_dfsph,
            entries: &held_entries,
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
            d_kappa_saved,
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
            coupling: Vec::new(),
            coupling_stats: CouplingStats::default(),
            chunk: 8,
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
        self.coupling = vec![BodyCoupling::default(); bodies.len()];
        self.coupling_stats = CouplingStats::default();
        self.bodies = bodies;
        self.body_starts = starts;
        Ok(())
    }

    /// Set the velocity of every fluid particle, in the order the scene placed them.
    pub fn set_fluid_velocities(
        &mut self,
        queue: &wgpu::Queue,
        velocities: &[[f32; 3]],
    ) -> Result<()> {
        if velocities.len() != self.n_fluid as usize {
            return Err(Error::Gpu(format!(
                "set_fluid_velocities: {} velocities for {} fluid particles",
                velocities.len(),
                self.n_fluid
            )));
        }
        let vel: Vec<[f32; 4]> = velocities.iter().map(|v| [v[0], v[1], v[2], 0.0]).collect();
        molla_core::gpu_write_buffer!(queue, &self.p_vel, 0, bytemuck::cast_slice(&vel));
        Ok(())
    }

    /// Number of coupled rigid bodies.
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// What the coupled steps did since the scene was set.
    pub fn coupling_stats(&self) -> CouplingStats {
        self.coupling_stats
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
    /// (world axes, linear at the centre of mass).
    ///
    /// With [`DfsphSettings::coupling_rounds`] above 0, `rigid` is first
    /// asked for the impulse of the body's last step, the anchor. The
    /// density solve then runs on the GPU, each body moving on the anchor's
    /// twist plus its response to the impulse since: its free response from
    /// [`SphRigidBody::inverse_mass`] and [`SphRigidBody::inverse_inertia`]
    /// plus what earlier rounds learned. Once the solve converges `rigid`
    /// is asked for its impulse; when every body's answer is the predicted
    /// twist to within the sample speed that would change the density next
    /// to the body by [`DfsphSettings::max_density_error`] over the step,
    /// the step ends on it. Otherwise the answer becomes the anchor, the
    /// response takes BFGS's update through both, its twist change damped
    /// to keep the response positive and left out where a passive body
    /// could not make it, and the solve runs another round; a
    /// round that ran out of iterations instead starts again from the
    /// solve's first pressure on half the response of each body it missed,
    /// and one that loads a body beyond what is finite is not asked about
    /// and starts again on half that body's free response.
    /// Past the last round, keeping what that round taught the response,
    /// the solve starts again from its first pressure and, as with 0 rounds
    /// throughout, asks `rigid` every iteration, then once more for the
    /// final pressure. In a round as in that solve, when a body's twist for
    /// the final pressure is off the one the last
    /// iteration moved its samples on by more than that tolerance, the
    /// samples move on the new twists and the solve goes on, up to
    /// [`DfsphSettings::max_iterations`] in all; [`CouplingStats::resumes`]
    /// counts these, and [`CouplingStats::unsettled`] the steps that reach
    /// the cap still off.
    /// Returns the fluid's mean wrench on each body over the step from the
    /// last call, and keeps the last twists as the bodies' velocities.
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
        let step = Step {
            g: self.write_uniforms(&queue, dt, true),
            device: &device,
            queue: &queue,
            s,
            dt,
        };
        self.coupling_stats.steps += 1;
        let (total, end) = if s.coupling_rounds == 0 {
            self.step_exact(&step, rigid)?
        } else {
            self.step_predicted(&step, rigid)?
        };
        for ((body, c), (t, j)) in self
            .bodies
            .iter_mut()
            .zip(&mut self.coupling)
            .zip(end.iter().zip(&total))
        {
            body.linear_velocity = t.linear;
            body.angular_velocity = t.angular;
            c.last = *j;
        }
        let dt64 = f64::from(dt);
        Ok(total
            .iter()
            .map(|j| SphWrench {
                force: j.linear * (1.0 / dt64),
                torque: j.angular * (1.0 / dt64),
            })
            .collect())
    }

    /// The coupled step asking `rigid` every density iteration; returns the
    /// fluid's impulse on each body and `rigid`'s last answer for it.
    fn step_exact(
        &mut self,
        step: &Step<'_>,
        rigid: &mut dyn FnMut(&[SpatialVector]) -> Result<Vec<SpatialVector>>,
    ) -> Result<(Vec<SpatialVector>, Vec<SpatialVector>)> {
        let (device, queue, g, s) = (step.device, step.queue, step.g, step.s);
        let mut gpu = self.gpu_bodies();

        // Divergence solve with the bodies on their velocities, then the
        // non-pressure forces: the impulse the bodies hold before the density solve.
        molla_core::gpu_write_buffer!(queue, &self.b_body, 0, bytemuck::cast_slice(&gpu));
        self.submit(device, queue, |sim, pass| sim.encode_held(pass, g, s));
        let (bodies, ..) = self.read_bodies(device, queue)?;
        let held = impulse(
            &vec![SpatialVector::ZERO; bodies.len()],
            &loads(&bodies),
            step.dt,
        );
        let base = self.ask(rigid, &held)?;
        for (b, t) in gpu.iter_mut().zip(&base) {
            b.vel = vec4(t.linear);
            b.omega = vec4(t.angular);
        }

        // Density solve, asking `rigid` for the bodies' response every iteration.
        molla_core::gpu_write_buffer!(queue, &self.b_body, 0, bytemuck::cast_slice(&gpu));
        self.submit(device, queue, |sim, pass| {
            let p = &sim.dfsph;
            run(pass, &p.body_place, g.samples);
            run(pass, &p.density_init, g.fluid);
            pass.set_bind_group(3, &sim.bg_dfsph_ctrl, &[]);
            run(pass, &p.begin, 1);
            pass.set_bind_group(3, &sim.bg_dfsph, &[]);
            sim.encode_pressure(pass, g);
        });
        let (bodies, done, ..) = self.read_bodies(device, queue)?;
        let exact = Exact {
            held: &held,
            base: &base,
            gpu,
        };
        let (pressure, end) = self.iterate_exact(step, rigid, exact, loads(&bodies), done)?;
        self.submit_final(step);
        Ok((impulse(&held, &pressure, step.dt), end))
    }

    /// Density iterations from `pressure`, the load the current pressure
    /// puts on each body: each asks `rigid` for the twists for the held
    /// impulse plus the pressure's and moves the samples by their change
    /// over the base. Once the GPU stops the solve, the twists for the final
    /// pressure end it when each is within the tolerance of the one the last
    /// iteration moved the samples on; otherwise the samples move on them
    /// and the solve resumes, up to `max_iterations` in all. Returns the
    /// final pressure's loads and `rigid`'s twists for them.
    fn iterate_exact(
        &mut self,
        step: &Step<'_>,
        rigid: &mut dyn FnMut(&[SpatialVector]) -> Result<Vec<SpatialVector>>,
        mut exact: Exact<'_>,
        mut pressure: Vec<SpatialVector>,
        mut done: bool,
    ) -> Result<(Vec<SpatialVector>, Vec<SpatialVector>)> {
        let (device, queue, g, most) = (step.device, step.queue, step.g, step.s.max_iterations);
        let tolerance = self.twist_tolerance(step);
        let reach: Vec<f64> = self.bodies.iter().map(|b| self.reach(b)).collect();
        let mut judged = exact.base.to_vec();
        let (mut iterations, mut sweeps, mut resumes) = (0, 0, 0);
        loop {
            let twists = self.ask(rigid, &impulse(exact.held, &pressure, step.dt))?;
            if done || sweeps > most {
                let off = (0..twists.len())
                    .map(|k| twist_miss(twists[k] - judged[k], reach[k]))
                    .fold(0.0, f64::max);
                let capped = iterations >= most || sweeps > most;
                if off <= tolerance || capped {
                    let stats = &mut self.coupling_stats;
                    stats.iterations += u64::from(iterations);
                    stats.resumes += resumes;
                    stats.most_resumes = stats.most_resumes.max(resumes);
                    stats.unsettled += u64::from(off > tolerance);
                    stats.capped += u64::from(capped);
                    stats.most_off = stats.most_off.max(off / tolerance);
                    return Ok((pressure, twists));
                }
                resumes += 1;
            }
            for ((b, t), o) in exact.gpu.iter_mut().zip(&twists).zip(exact.base) {
                b.dv = vec4(t.linear - o.linear);
                b.dw = vec4(t.angular - o.angular);
            }
            molla_core::gpu_write_buffer!(queue, &self.b_body, 0, bytemuck::cast_slice(&exact.gpu));
            let resume = done;
            self.submit(device, queue, |sim, pass| {
                let p = &sim.dfsph;
                if resume {
                    pass.set_bind_group(3, &sim.bg_dfsph_ctrl, &[]);
                    run(pass, &p.resume, 1);
                    pass.set_bind_group(3, &sim.bg_dfsph, &[]);
                }
                pass.set_pipeline(&p.body_sample_change);
                pass.dispatch_workgroups_indirect(&sim.d_ctrl, ARGS_SAMPLES);
                pass.set_pipeline(&p.density_update);
                pass.dispatch_workgroups_indirect(&sim.d_ctrl, 0);
                pass.set_bind_group(3, &sim.bg_dfsph_ctrl, &[]);
                run(pass, &p.check_density, 1);
                pass.set_bind_group(3, &sim.bg_dfsph, &[]);
                sim.encode_pressure(pass, g);
            });
            judged = twists;
            sweeps += 1;
            let (bodies, converged, count, _) = self.read_bodies(device, queue)?;
            pressure = loads(&bodies);
            (done, iterations) = (converged, count);
        }
    }

    /// Twist change that changes the density next to a body by
    /// [`DfsphSettings::max_density_error`] over the step, as a sample speed.
    fn twist_tolerance(&self, step: &Step<'_>) -> f64 {
        f64::from(step.s.max_density_error) * f64::from(self.cfg.h) / f64::from(step.dt)
    }

    /// The coupled step on the GPU-side prediction, in rounds; returns the
    /// fluid's impulse on each body and `rigid`'s last answer for it.
    fn step_predicted(
        &mut self,
        step: &Step<'_>,
        rigid: &mut dyn FnMut(&[SpatialVector]) -> Result<Vec<SpatialVector>>,
    ) -> Result<(Vec<SpatialVector>, Vec<SpatialVector>)> {
        let (device, queue, g, s) = (step.device, step.queue, step.g, step.s);
        let reach: Vec<f64> = self.bodies.iter().map(|b| self.reach(b)).collect();
        let tolerance = self.twist_tolerance(step);
        let mut response: Vec<Response> = self
            .bodies
            .iter()
            .zip(&self.coupling)
            .map(|(b, c)| add_response(&free_response(b), &resumed(b, &c.correction)))
            .collect();
        let mut anchor: Vec<SpatialVector> = self.coupling.iter().map(|c| c.last).collect();
        let mut answer = self.ask(rigid, &anchor)?;
        let mut gpu = self.gpu_bodies();
        for (k, b) in gpu.iter_mut().enumerate() {
            set_anchor(b, anchor[k], answer[k], &response[k]);
        }

        // Divergence solve and non-pressure forces, the held impulse and the
        // samples on its predicted twist, the first pressure kept, then the
        // first round's iterations.
        molla_core::gpu_write_buffer!(queue, &self.b_body, 0, bytemuck::cast_slice(&gpu));
        let chunk = self.chunk;
        self.submit(device, queue, |sim, pass| {
            let p = &sim.dfsph;
            sim.encode_held(pass, g, s);
            run(pass, &p.body_hold, g.bodies);
            run(pass, &p.body_place, g.samples);
            run(pass, &p.density_init, g.fluid);
        });
        self.keep_kappa(device, queue, true);
        self.submit(device, queue, |sim, pass| {
            sim.encode_pressure(pass, g);
            sim.encode_round(pass, g, chunk, true);
        });
        self.coupling_stats.rounds += 1;
        let mut round = 1;
        let mut encoded = chunk;
        let (mut counted, mut resumes) = (0, 0);
        loop {
            let (bodies, done, iterations, rising) = self.read_bodies(device, queue)?;
            if !done {
                if encoded >= s.max_iterations {
                    return Err(Error::Solver(
                        "step_coupled: the density solve never stopped".into(),
                    ));
                }
                self.submit(device, queue, |sim, pass| {
                    sim.encode_round(pass, g, chunk, false)
                });
                encoded += chunk;
                continue;
            }
            self.coupling_stats.iterations += u64::from(iterations - counted);
            counted = iterations;
            let held: Vec<SpatialVector> = bodies.iter().map(held_impulse).collect();
            let pressure = loads(&bodies);
            let total = impulse(&held, &pressure, step.dt);

            // A round that loads a body beyond what is finite is not asked
            // about, and each such body goes to half its free response.
            let wild: Vec<bool> = total
                .iter()
                .map(|j| !(j.linear.length() + j.angular.length()).is_finite())
                .collect();
            let tame = !wild.contains(&true);
            let capped = iterations >= s.max_iterations;
            self.coupling_stats.capped += u64::from(capped);
            let stalled = capped && rising || !tame;
            if !stalled {
                self.chunk = next_chunk(iterations, s);
            }
            let twists = if tame {
                self.ask(rigid, &total)?
            } else {
                self.coupling_stats.refused += 1;
                for k in (0..total.len()).filter(|&k| wild[k]) {
                    response[k] = free_response(&self.bodies[k]).map(|row| row.map(|x| 0.5 * x));
                }
                answer.clone()
            };
            let missed: Vec<f64> = (0..total.len())
                .map(|k| {
                    let miss = twists[k] - predict(anchor[k], answer[k], &response[k], total[k]);
                    twist_miss(miss, reach[k])
                })
                .map(|m| if tame { m } else { f64::INFINITY })
                .collect();
            let off = missed.iter().copied().fold(0.0, f64::max);
            if off <= tolerance {
                // The prediction holds for the final pressure; the density
                // was judged on the last iteration's twists, and the round
                // goes on where the final ones are off those.
                let lag = (0..total.len())
                    .map(|k| twist_miss(twists[k] - judged_twist(&bodies[k]), reach[k]))
                    .fold(0.0, f64::max);
                let last = capped && (rising || round >= s.coupling_rounds);
                if lag > tolerance && !capped {
                    resumes += 1;
                    self.coupling_stats.resumes += 1;
                    self.submit(device, queue, |sim, pass| {
                        pass.set_bind_group(3, &sim.bg_dfsph_ctrl, &[]);
                        run(pass, &sim.dfsph.resume, 1);
                        pass.set_bind_group(3, &sim.bg_dfsph, &[]);
                        sim.encode_round(pass, g, chunk, false);
                    });
                    encoded = iterations + chunk;
                    continue;
                }
                if lag <= tolerance || last {
                    let stats = &mut self.coupling_stats;
                    stats.most_resumes = stats.most_resumes.max(resumes);
                    stats.unsettled += u64::from(lag > tolerance);
                    stats.most_off = stats.most_off.max(lag / tolerance);
                    self.submit_final(step);
                    self.learn(&response);
                    return Ok((total, twists));
                }
            }

            // What the round teaches the response: half of it for each body
            // a stalled round missed, else the twist change from the anchor
            // to the answer, which becomes the anchor.
            for k in 0..total.len() {
                if stalled {
                    if tame && missed[k] > tolerance {
                        response[k] = response[k].map(|row| row.map(|x| 0.5 * x));
                    }
                } else {
                    reanchor(
                        &self.bodies[k],
                        &mut response[k],
                        (&mut anchor[k], &mut answer[k]),
                        total[k],
                        twists[k],
                    );
                }
            }
            if round >= s.coupling_rounds {
                self.coupling_stats.fallbacks += 1;
                self.learn(&response);
                let base: Vec<SpatialVector> = bodies.iter().map(body_twist).collect();
                let mut mirror = bodies;
                for b in &mut mirror {
                    b.force = [0.0; 4];
                    b.torque = [0.0; 4];
                }
                self.keep_kappa(device, queue, false);
                self.submit(device, queue, |sim, pass| {
                    run(pass, &sim.dfsph.body_clear, g.bodies);
                    pass.set_bind_group(3, &sim.bg_dfsph_ctrl, &[]);
                    run(pass, &sim.dfsph.begin, 1);
                    pass.set_bind_group(3, &sim.bg_dfsph, &[]);
                    sim.encode_pressure(pass, g);
                });
                let (first, ..) = self.read_bodies(device, queue)?;
                let exact = Exact {
                    held: &held,
                    base: &base,
                    gpu: mirror,
                };
                let (pressure, end) =
                    self.iterate_exact(step, rigid, exact, loads(&first), false)?;
                self.submit_final(step);
                return Ok((impulse(&held, &pressure, step.dt), end));
            }

            // A stalled round starts again from the first pressure; otherwise
            // the solve runs again from the new anchor.
            let size = std::mem::size_of::<GpuBody>();
            for k in 0..total.len() {
                set_anchor(&mut gpu[k], anchor[k], answer[k], &response[k]);
                molla_core::gpu_write_buffer!(
                    queue,
                    &self.b_body,
                    (k * size + BODY_ANCHOR) as u64,
                    &bytemuck::bytes_of(&gpu[k])[BODY_ANCHOR..]
                );
            }
            if stalled {
                self.coupling_stats.restarts += 1;
                self.keep_kappa(device, queue, false);
            }
            self.submit(device, queue, |sim, pass| {
                if stalled {
                    run(pass, &sim.dfsph.body_clear, g.bodies);
                    sim.encode_pressure(pass, g);
                }
                sim.encode_round(pass, g, chunk, true)
            });
            self.coupling_stats.rounds += 1;
            round += 1;
            encoded = chunk;
            counted = 0;
        }
    }

    /// Copy the density solve's pressure stiffness into its kept copy, or back.
    fn keep_kappa(&self, device: &wgpu::Device, queue: &wgpu::Queue, keep: bool) {
        let bytes = u64::from(self.n_fluid) * 4;
        if bytes == 0 {
            return;
        }
        let (from, to) = if keep {
            (&self.d_kappa, &self.d_kappa_saved)
        } else {
            (&self.d_kappa_saved, &self.d_kappa)
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::sph keep_kappa"),
        });
        encoder.copy_buffer_to_buffer(from, 0, to, 0, bytes);
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Keep what the rounds learned of each body's response over its free one.
    fn learn(&mut self, response: &[Response]) {
        for ((c, body), w) in self.coupling.iter_mut().zip(&self.bodies).zip(response) {
            c.correction = carried(body, w);
        }
    }

    /// The divergence solve with the bodies on their velocities and the
    /// non-pressure forces, each body's load from both summed.
    fn encode_held(&self, pass: &mut wgpu::ComputePass<'_>, g: Groups, s: DfsphSettings) {
        let p = &self.dfsph;
        self.encode_density(pass, g);
        run(pass, &p.factor, g.fluid);
        run(pass, &p.body_sample_change, g.samples);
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
            run(pass, &p.body_probe_divergence, g.samples);
            run(pass, &p.body_sum, g.bodies);
            run(pass, &p.kick, g.fluid);
        }
        run(pass, &self.pipe_forces, g.particles);
        run(pass, &p.body_sum, g.bodies);
        run(pass, &p.kick, g.fluid);
        run(pass, &p.body_share_clear, SHARE_GROUPS);
        run(pass, &p.body_share, g.fluid);
        run(pass, &p.body_factor, g.fluid);
    }

    /// `iterations` density iterations, each body moving on its predicted
    /// twist, stopping once the solve converges, then the converged
    /// pressure's load on each body; `begin` starts a new solve.
    fn encode_round(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        g: Groups,
        iterations: u32,
        begin: bool,
    ) {
        let p = &self.dfsph;
        let args = &self.d_ctrl;
        if begin {
            pass.set_bind_group(3, &self.bg_dfsph_ctrl, &[]);
            run(pass, &p.begin, 1);
            pass.set_bind_group(3, &self.bg_dfsph, &[]);
        }
        for _ in 0..iterations {
            indirect(pass, &p.body_respond, args, ARGS_BODIES);
            indirect(pass, &p.body_sample_change, args, ARGS_SAMPLES);
            indirect(pass, &p.density_update, args, 0);
            pass.set_bind_group(3, &self.bg_dfsph_ctrl, &[]);
            run(pass, &p.check_density, 1);
            pass.set_bind_group(3, &self.bg_dfsph, &[]);
            indirect(pass, &p.accel_density, args, 0);
            indirect(pass, &p.body_probe_density, args, ARGS_SAMPLES);
            indirect(pass, &p.body_sum, args, ARGS_BODIES);
        }
        run(pass, &p.body_clear, g.bodies);
        self.encode_pressure(pass, g);
    }

    /// The final pressure's reaction on the boundary, and the fluid's position update.
    fn submit_final(&self, step: &Step<'_>) {
        let g = step.g;
        self.submit(step.device, step.queue, |sim, pass| {
            let p = &sim.dfsph;
            run(pass, &p.reaction_density, g.boundary);
            run(pass, &sim.pipe_integrate, g.particles);
            run(pass, &p.store, g.fluid);
        });
    }

    /// `rigid`'s twists for `impulses`, one finite twist per body.
    fn ask(
        &mut self,
        rigid: &mut dyn FnMut(&[SpatialVector]) -> Result<Vec<SpatialVector>>,
        impulses: &[SpatialVector],
    ) -> Result<Vec<SpatialVector>> {
        self.coupling_stats.asks += 1;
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
                let w = free_response(body);
                GpuBody {
                    com: vec4(body.com),
                    rot: [q.x as f32, q.y as f32, q.z as f32, q.w as f32],
                    vel: vec4(body.linear_velocity),
                    omega: vec4(body.angular_velocity),
                    range: [start, body.samples.len() as u32, 0, 0],
                    inverse_inertia: std::array::from_fn(|c| {
                        [
                            w[3][3 + c] as f32,
                            w[4][3 + c] as f32,
                            w[5][3 + c] as f32,
                            0.0,
                        ]
                    }),
                    inverse_mass: [body.inverse_mass as f32, 0.0, 0.0, 0.0],
                    ..GpuBody::default()
                }
            })
            .collect()
    }

    /// Distance from `body`'s centre of mass to its farthest sample, at
    /// least a kernel radius.
    fn reach(&self, body: &SphRigidBody) -> f64 {
        body_reach(body).max(f64::from(self.cfg.h))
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

    /// Every body as the GPU holds it, whether the running density solve
    /// has stopped, its iterations so far, and whether its error is
    /// [`rising`].
    fn read_bodies(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(Vec<GpuBody>, bool, u32, bool)> {
        self.coupling_stats.reads += 1;
        let bytes = (self.bodies.len() * std::mem::size_of::<GpuBody>()) as u64;
        let words = (CTRL_WORDS * 4) as u64;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::sph read_bodies"),
        });
        encoder.copy_buffer_to_buffer(&self.b_body, 0, &self.stage_body, 0, bytes);
        encoder.copy_buffer_to_buffer(&self.d_ctrl, 0, &self.stage_ctrl, 0, words);
        queue.submit(std::iter::once(encoder.finish()));
        let [ctrl, body] = map_all(
            device,
            [(&self.stage_ctrl, words), (&self.stage_body, bytes)],
        )?;
        let words = bytemuck::cast_slice::<u8, u32>(&ctrl);
        let (done, iterations) = (words[CTRL_DONE] != 0, words[CTRL_DENSITY]);
        let error = |at: usize| f32::from_bits(words[at]);
        let rising = rising(error(CTRL_LEAST), error(CTRL_DENSITY + 1));
        let gpu: Vec<GpuBody> = bytemuck::cast_slice(&body).to_vec();
        drop((ctrl, body));
        self.stage_ctrl.unmap();
        self.stage_body.unmap();
        Ok((gpu, done, iterations, rising))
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

    /// Advance `substeps` substeps of size `dt`, at most 64 to a GPU submission.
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

    /// Advance `substeps` substeps of `dt`, at most [`SUBMIT_SUBSTEPS`] to a submission.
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
        let mut left = substeps;
        while left > 0 {
            let count = left.min(SUBMIT_SUBSTEPS);
            self.submit(device, queue, |sim, pass| {
                for _ in 0..count {
                    match dfsph {
                        None => sim.encode_wcsph(pass, groups),
                        Some(s) => sim.encode_dfsph(pass, groups, &s),
                    }
                }
            });
            left -= count;
        }
        Ok(())
    }

    /// Upload the uniforms of a substep of `dt`, with the body samples
    /// following their bodies' velocity changes when `coupled`; returns the
    /// workgroup counts.
    fn write_uniforms(&self, queue: &wgpu::Queue, dt: f32, coupled: bool) -> Groups {
        let grid_total = self.grid_res.iter().product::<u32>();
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
            grid_x: self.grid_res[0],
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
            grid_y: self.grid_res[1],
            grid_z: self.grid_res[2],
            grid_pad: [0; 2],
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

fn indirect(
    pass: &mut wgpu::ComputePass<'_>,
    pipeline: &wgpu::ComputePipeline,
    args: &wgpu::Buffer,
    offset: u64,
) {
    pass.set_pipeline(pipeline);
    pass.dispatch_workgroups_indirect(args, offset);
}

fn run(pass: &mut wgpu::ComputePass<'_>, pipeline: &wgpu::ComputePipeline, groups: u32) {
    pass.set_pipeline(pipeline);
    pass.dispatch_workgroups(groups, 1, 1);
}

fn vec4(v: Vec3) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, 0.0]
}

fn vec3(a: [f32; 4]) -> Vec3 {
    Vec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]))
}

/// What one coupled step runs with.
struct Step<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    g: Groups,
    s: DfsphSettings,
    dt: f32,
}

/// A density solve asking the rigid solver every iteration.
struct Exact<'a> {
    /// Impulse each body holds before the density solve.
    held: &'a [SpatialVector],
    /// Twist each body's samples were placed on.
    base: &'a [SpatialVector],
    /// The bodies as the GPU holds them, force cleared.
    gpu: Vec<GpuBody>,
}

/// The twist the last density iteration moved the body's samples on.
fn judged_twist(b: &GpuBody) -> SpatialVector {
    SpatialVector::new(vec3(b.vel) + vec3(b.dv), vec3(b.omega) + vec3(b.dw))
}

/// Whether a density solve that has come down to the error `least` moves away
/// from its solution at `last`.
fn rising(least: f32, last: f32) -> bool {
    !(last <= RISING * least)
}

/// Size of a twist change as the fastest sample speed it gives within `reach`.
fn twist_miss(miss: SpatialVector, reach: f64) -> f64 {
    miss.linear.length() + miss.angular.length() * reach
}

/// Each body's summed load from the pressure, force and torque.
fn loads(bodies: &[GpuBody]) -> Vec<SpatialVector> {
    bodies
        .iter()
        .map(|b| SpatialVector::new(vec3(b.force), vec3(b.torque)))
        .collect()
}

fn held_impulse(b: &GpuBody) -> SpatialVector {
    SpatialVector::new(vec3(b.held_force), vec3(b.held_torque))
}

fn body_twist(b: &GpuBody) -> SpatialVector {
    SpatialVector::new(vec3(b.vel), vec3(b.omega))
}

/// `held` plus `loads` over `dt`, per body.
fn impulse(held: &[SpatialVector], loads: &[SpatialVector], dt: f32) -> Vec<SpatialVector> {
    let dt = f64::from(dt);
    held.iter().zip(loads).map(|(&h, &f)| h + f * dt).collect()
}

/// Farthest sample from the body's centre of mass.
fn body_reach(body: &SphRigidBody) -> f64 {
    body.world_samples()
        .map(|(p, _)| (p - body.com).length())
        .fold(0.0, f64::max)
}

/// Bytes of the grid's list of particles per cell, refused if a device with `limits` cannot bind
/// them in one piece.
fn grid_bytes(cells: [u32; 3], per_cell: u32, limits: &wgpu::Limits) -> Result<u64> {
    let bytes = cells
        .iter()
        .chain([&per_cell])
        .fold(4_u64, |all, &n| all.saturating_mul(u64::from(n)));
    let most = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if bytes > most {
        let [x, y, z] = cells;
        let mib = |bytes: u64| bytes.div_ceil(1 << 20);
        return Err(Error::Solver(format!(
            "SPH grid of {x} x {y} x {z} cells needs {} MiB, this device binds {} MiB at most: \
             take a smaller domain or a larger spacing",
            mib(bytes),
            most >> 20
        )));
    }
    Ok(bytes)
}

/// Origin of the grid and its cells per axis: the domain, with a margin for boundary samples just
/// outside it.
fn grid(cfg: &SphConfig) -> ([f32; 3], [u32; 3]) {
    let margin = 4.0 * cfg.h;
    let cells = |axis: usize| {
        let extent = cfg.domain_max[axis] - cfg.domain_min[axis] + 2.0 * margin;
        (extent / cfg.cell_size()).ceil().max(1.0) as u32 + 1
    };
    (
        cfg.domain_min.map(|x| x - margin),
        std::array::from_fn(cells),
    )
}

/// The free body's response: inverse mass, and inverse inertia in world axes.
fn free_response(body: &SphRigidBody) -> Response {
    let r = Mat3::from_quat(body.pose.rotation);
    let inertia = r * body.inverse_inertia * r.transpose();
    let mut w = [[0.0; 6]; 6];
    for i in 0..3 {
        w[i][i] = body.inverse_mass;
        for j in 0..3 {
            w[3 + i][3 + j] = inertia.col(j)[i];
        }
    }
    w
}

fn add_response(a: &Response, b: &Response) -> Response {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}

fn six(v: SpatialVector) -> [f64; 6] {
    [
        v.linear.x,
        v.linear.y,
        v.linear.z,
        v.angular.x,
        v.angular.y,
        v.angular.z,
    ]
}

fn respond(w: &Response, j: SpatialVector) -> SpatialVector {
    let x = six(j);
    let y: [f64; 6] = std::array::from_fn(|i| (0..6).map(|k| w[i][k] * x[k]).sum());
    SpatialVector::new(Vec3::new(y[0], y[1], y[2]), Vec3::new(y[3], y[4], y[5]))
}

fn work(a: SpatialVector, b: SpatialVector) -> f64 {
    a.linear.dot(b.linear) + a.angular.dot(b.angular)
}

/// `w` with each 3x3 block turned by `r`.
fn turn(w: &Response, r: Mat3) -> Response {
    let mut out = [[0.0; 6]; 6];
    for (bi, bj) in [(0, 0), (0, 3), (3, 0), (3, 3)] {
        let block = Mat3::from_cols_array_2d(&std::array::from_fn(|j| {
            std::array::from_fn(|i| w[bi + i][bj + j])
        }));
        let t = r * block * r.transpose();
        for i in 0..3 {
            for j in 0..3 {
                out[bi + i][bj + j] = t.col(j)[i];
            }
        }
    }
    out
}

/// The body's response `w` over its free one, in the body's frame.
fn carried(body: &SphRigidBody, w: &Response) -> Response {
    let free = free_response(body);
    let over = std::array::from_fn(|i| std::array::from_fn(|j| w[i][j] - free[i][j]));
    turn(&over, Mat3::from_quat(body.pose.rotation).transpose())
}

/// A correction kept by [`carried`], back in world axes at the body's pose.
fn resumed(body: &SphRigidBody, correction: &Response) -> Response {
    turn(correction, Mat3::from_quat(body.pose.rotation))
}

/// The twist `w` predicts for the impulse `j`, from the anchor impulse
/// `anchor` and its answer `answer`.
fn predict(
    anchor: SpatialVector,
    answer: SpatialVector,
    w: &Response,
    j: SpatialVector,
) -> SpatialVector {
    answer + respond(w, j - anchor)
}

/// Teach `w` the answer `twist` to the impulse `j` from the anchor and its
/// answer, then make them the anchor and its answer.
fn reanchor(
    body: &SphRigidBody,
    w: &mut Response,
    (anchor, answer): (&mut SpatialVector, &mut SpatialVector),
    j: SpatialVector,
    twist: SpatialVector,
) {
    teach(body, w, j - *anchor, twist - *answer);
    *anchor = j;
    *answer = twist;
}

/// Teach `w` the twist change `dt` for the impulse change `dj`, and say
/// whether it learned. A `w` with no response along `dj` first takes
/// [`seed`]'s. A change doing less work than a fifth of what `w` does along
/// `dj` is moved toward `w`'s own to that fifth (Powell's damping); one
/// whose kinetic energy on the body's free mass is above twice that work,
/// or for a body with no free response one doing no positive work, is one
/// no passive body makes and teaches nothing.
fn teach(body: &SphRigidBody, w: &mut Response, dj: SpatialVector, dt: SpatialVector) -> bool {
    if !(work(dj, respond(w, dj)) > 0.0) {
        seed(w, dj, dt);
    }
    let own = respond(w, dj);
    let (along, done) = (work(dj, own), work(dj, dt));
    let dt = if done < 0.2 * along {
        let theta = 0.8 * along / (along - done);
        dt * theta + own * (1.0 - theta)
    } else {
        dt
    };
    let done = work(dj, dt);
    if !(done > 0.0) || kinetic(body, dt).is_some_and(|made| made > 2.0 * done) {
        return false;
    }
    secant(w, dj, dt);
    true
}

/// Each linear and angular block of `w` gains the multiple of the identity
/// doing the work of `dt` along `dj` in it, where that is positive (Shanno
/// and Phua's start).
fn seed(w: &mut Response, dj: SpatialVector, dt: SpatialVector) {
    for (b, (j, t)) in [(dj.linear, dt.linear), (dj.angular, dt.angular)]
        .into_iter()
        .enumerate()
    {
        let scale = j.dot(t) / j.length_squared();
        if scale > 0.0 {
            for i in 3 * b..3 * b + 3 {
                w[i][i] += scale;
            }
        }
    }
}

/// Twice the kinetic energy of the twist `t` on the body's free mass, for a
/// body with one.
fn kinetic(body: &SphRigidBody, t: SpatialVector) -> Option<f64> {
    if body.inverse_mass <= 0.0 || body.inverse_inertia.determinant() <= 0.0 {
        return None;
    }
    let r = Mat3::from_quat(body.pose.rotation);
    let inertia = r * body.inverse_inertia.inverse() * r.transpose();
    Some(t.linear.length_squared() / body.inverse_mass + t.angular.dot(inertia * t.angular))
}

/// BFGS's update of `w` to map the impulse change `dj` to the twist change
/// `dt`: `w`'s response along `dj` swapped for `dt`'s. Symmetric positive
/// semidefinite `w` with a response along `dj` stays so for `dj·dt > 0`,
/// and definite stays definite.
fn secant(w: &mut Response, dj: SpatialVector, dt: SpatialVector) {
    let (wy, s) = (respond(w, dj), six(dt));
    let (along, done) = (work(dj, wy), work(dj, dt));
    let wy = six(wy);
    for (i, row) in w.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x += s[i] * s[j] / done - wy[i] * wy[j] / along;
        }
    }
}

/// Write the anchor and response into a GPU body.
fn set_anchor(b: &mut GpuBody, j: SpatialVector, t: SpatialVector, w: &Response) {
    b.anchor_force = vec4(j.linear);
    b.anchor_torque = vec4(j.angular);
    b.anchor_vel = vec4(t.linear);
    b.anchor_omega = vec4(t.angular);
    for (block, (r, c)) in [(0, 0), (0, 3), (3, 0), (3, 3)].into_iter().enumerate() {
        for col in 0..3 {
            b.response[block * 3 + col] = [
                w[r][c + col] as f32,
                w[r + 1][c + col] as f32,
                w[r + 2][c + col] as f32,
                0.0,
            ];
        }
    }
}

/// Iterations to encode per submission of a round after one took `iterations`.
fn next_chunk(iterations: u32, s: DfsphSettings) -> u32 {
    (iterations + iterations / 2 + 2)
        .max(s.min_iterations + 1)
        .min(s.max_iterations.max(1))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Quat;
    use std::collections::BTreeSet;

    /// An error still coming down, or level with small swings, is no reason
    /// to doubt the response; one well above its least, or not finite, is.
    #[test]
    fn a_density_error_rises_only_well_above_its_least() {
        assert!(!rising(1e-3, 1e-3));
        assert!(!rising(1e-3, 1.5e-3));
        assert!(rising(1e-3, 3e-3));
        assert!(rising(1e-3, f32::INFINITY));
        assert!(rising(1e-3, f32::NAN));
    }

    #[test]
    fn the_grid_is_as_long_wide_and_high_as_the_domain() {
        let cfg = SphConfig {
            domain_min: [0.0; 3],
            domain_max: [2.4, 0.5, 0.2],
            ..SphConfig::water().with_spacing(0.0125)
        };
        let (origin, cells) = grid(&cfg);
        for axis in 0..3 {
            let end = origin[axis] + cells[axis] as f32 * cfg.cell_size();
            let over = end - cfg.domain_max[axis] - 4.0 * cfg.h;
            assert!(origin[axis] == -4.0 * cfg.h && (0.0..=2.1 * cfg.cell_size()).contains(&over));
        }
    }

    /// Neighbours of every point within the reach of the kernel, found as `sph.wgsl` finds them
    /// in a grid of `cells`.
    fn neighbours(
        points: &[[f32; 3]],
        cfg: &SphConfig,
        origin: [f32; 3],
        cells: [i32; 3],
    ) -> Vec<BTreeSet<usize>> {
        let cell = |p: &[f32; 3]| -> [i32; 3] {
            std::array::from_fn(|k| {
                let c = ((p[k] - origin[k]) / cfg.cell_size()).floor() as i32;
                c.clamp(0, cells[k] - 1)
            })
        };
        let index = |[x, y, z]: [i32; 3]| (x + cells[0] * (y + cells[1] * z)) as usize;
        let mut held = vec![Vec::new(); cells.iter().product::<i32>() as usize];
        for (i, p) in points.iter().enumerate() {
            held[index(cell(p))].push(i);
        }
        let near = |p: &[f32; 3]| {
            let mut near = BTreeSet::new();
            let at = cell(p);
            for step in 0..27 {
                let c = [
                    at[0] + step % 3 - 1,
                    at[1] + step / 3 % 3 - 1,
                    at[2] + step / 9 - 1,
                ];
                if (0..3).all(|k| (0..cells[k]).contains(&c[k])) {
                    near.extend(
                        held[index(c)]
                            .iter()
                            .filter(|&&j| within(cfg, p, &points[j])),
                    );
                }
            }
            near
        };
        points.iter().map(near).collect()
    }

    fn within(cfg: &SphConfig, a: &[f32; 3], b: &[f32; 3]) -> bool {
        (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt() < 2.0 * cfg.h
    }

    /// Points on the corners of every other cell, on the edges of the domain, half the margin
    /// outside it, and scattered in it.
    fn points(cfg: &SphConfig, origin: [f32; 3], cells: [i32; 3]) -> Vec<[f32; 3]> {
        let mut points = Vec::new();
        for x in (0..cells[0]).step_by(2) {
            for y in (0..cells[1]).step_by(2) {
                for z in (0..cells[2]).step_by(2) {
                    let corner = [x, y, z].map(|c| c as f32 * cfg.cell_size());
                    points.push(std::array::from_fn(|k| origin[k] + corner[k]));
                }
            }
        }
        let (low, high) = (cfg.domain_min, cfg.domain_max);
        for corner in 0..8 {
            for out in [0.0, 2.0 * cfg.h] {
                points.push(std::array::from_fn(|k| {
                    if corner >> k & 1 == 0 {
                        low[k] - out
                    } else {
                        high[k] + out
                    }
                }));
            }
        }
        let mut seed = 7_u32;
        for _ in 0..3000 {
            points.push(std::array::from_fn(|k| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                low[k] + (high[k] - low[k]) * (seed >> 8) as f32 / (1 << 24) as f32
            }));
        }
        points
    }

    /// A grid with a size of its own on each axis finds the neighbours that a cube as long as the
    /// longest side finds, and that a look at every pair finds.
    #[test]
    fn every_axis_with_its_own_size_keeps_the_neighbours() {
        for domain_max in [[0.3, 0.3, 0.3], [0.9, 0.13, 0.06], [0.07, 0.11, 0.8]] {
            let cfg = SphConfig {
                domain_min: [0.0; 3],
                domain_max,
                ..SphConfig::water().with_spacing(0.0125)
            };
            let (origin, cells) = grid(&cfg);
            let cells = cells.map(|n| n as i32);
            let cube = [cells.into_iter().max().unwrap(); 3];
            let points = points(&cfg, origin, cells);
            let own = neighbours(&points, &cfg, origin, cells);
            assert_eq!(own, neighbours(&points, &cfg, origin, cube));
            for (p, near) in points.iter().zip(&own).step_by(7) {
                let all = (0..points.len()).filter(|&j| within(&cfg, p, &points[j]));
                assert_eq!(*near, all.collect::<BTreeSet<_>>());
            }
        }
    }

    #[test]
    fn a_grid_that_the_device_cannot_bind_is_refused_by_its_size() {
        let limits = wgpu::Limits::default();
        assert_eq!(grid_bytes([101, 31, 17], 64, &limits).unwrap(), 13_626_112);
        let error = grid_bytes([102, 102, 102], 64, &limits).unwrap_err();
        let error = error.to_string();
        assert!(
            error.contains("102 x 102 x 102 cells needs 260 MiB"),
            "{error}"
        );
        assert!(error.contains("128 MiB at most"), "{error}");
        assert!(grid_bytes([u32::MAX; 3], u32::MAX, &limits).is_err());
    }

    #[test]
    fn the_shader_validates_and_lays_out_bodies_and_uniforms_as_the_host() {
        let module = naga::front::wgsl::parse_str(include_str!("../shaders/sph.wgsl"))
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string("sph.wgsl")));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
        let layout = |name: &str| {
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("no {name} in sph.wgsl"));
            let naga::TypeInner::Struct { members, span } = &ty.inner else {
                panic!("{name} is not a struct");
            };
            let offsets: std::collections::HashMap<String, usize> = members
                .iter()
                .map(|m| (m.name.clone().unwrap_or_default(), m.offset as usize))
                .collect();
            (offsets, *span as usize)
        };
        let (body, span) = layout("Body");
        assert_eq!(span, std::mem::size_of::<GpuBody>());
        for (name, offset) in [
            ("anchor_force", std::mem::offset_of!(GpuBody, anchor_force)),
            ("vel_force", std::mem::offset_of!(GpuBody, response)),
            (
                "inverse_inertia",
                std::mem::offset_of!(GpuBody, inverse_inertia),
            ),
            ("inverse_mass", std::mem::offset_of!(GpuBody, inverse_mass)),
        ] {
            assert_eq!(body[name], offset, "Body.{name}");
        }
        let (uniforms, span) = layout("Uniforms");
        assert_eq!(span, std::mem::size_of::<Uniforms>());
        for (name, offset) in [
            ("grid_x", std::mem::offset_of!(Uniforms, grid_x)),
            ("grid_y", std::mem::offset_of!(Uniforms, grid_y)),
            ("grid_z", std::mem::offset_of!(Uniforms, grid_z)),
        ] {
            assert_eq!(uniforms[name], offset, "Uniforms.{name}");
        }
    }

    fn body() -> SphRigidBody {
        let mut body = SphRigidBody::new(vec![Vec3::new(0.1, 0.0, 0.0)]);
        body.inverse_mass = 0.5;
        body.inverse_inertia = Mat3::from_diagonal(Vec3::new(40.0, 20.0, 10.0));
        body.pose.rotation = Quat::from_rotation_y(0.7) * Quat::from_rotation_x(0.3);
        body
    }

    fn twist(values: [f64; 6]) -> SpatialVector {
        SpatialVector::new(
            Vec3::new(values[0], values[1], values[2]),
            Vec3::new(values[3], values[4], values[5]),
        )
    }

    fn close(a: SpatialVector, b: SpatialVector) -> bool {
        (a.linear - b.linear).length() + (a.angular - b.angular).length()
            <= 1e-12 * (1.0 + b.linear.length() + b.angular.length())
    }

    fn scaled(w: &Response, by: f64) -> Response {
        w.map(|row| row.map(|x| x * by))
    }

    /// Broyden's update with the torque impulse unscaled, the response
    /// learned before BFGS's.
    fn broyden(w: &mut Response, dj: SpatialVector, dt: SpatialVector) {
        let (miss, d) = (six(dt - respond(w, dj)), six(dj));
        let norm = work(dj, dj);
        for (i, row) in w.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x += miss[i] * d[j] / norm;
            }
        }
    }

    /// The lower Cholesky factor of a symmetric positive definite `w`.
    fn cholesky(w: &Response) -> Option<Response> {
        let size = w.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
        if (0..6).any(|i| (0..6).any(|j| (w[i][j] - w[j][i]).abs() > 1e-9 * size)) {
            return None;
        }
        let mut l = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..=i {
                let sum: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
                if i == j {
                    let d = w[i][i] - sum;
                    if !(d > 0.0) {
                        return None;
                    }
                    l[i][i] = d.sqrt();
                } else {
                    l[i][j] = (w[i][j] - sum) / l[j][j];
                }
            }
        }
        Some(l)
    }

    /// `tr(A⁻¹W) - ln det(A⁻¹W)` for the body's free response `A`: 6 at
    /// `W = A`, more for any other positive definite `W`.
    fn psi(body: &SphRigidBody, w: &Response) -> f64 {
        let Some(l) = cholesky(w) else {
            return f64::INFINITY;
        };
        let r = Mat3::from_quat(body.pose.rotation);
        let inertia = r * body.inverse_inertia.inverse() * r.transpose();
        let mut inverse = [[0.0; 6]; 6];
        for i in 0..3 {
            inverse[i][i] = 1.0 / body.inverse_mass;
            for j in 0..3 {
                inverse[3 + i][3 + j] = inertia.col(j)[i];
            }
        }
        let trace: f64 = (0..6)
            .map(|i| (0..6).map(|j| inverse[i][j] * w[j][i]).sum::<f64>())
            .sum();
        let free = free_response(body);
        let log_det = |l: &Response| (0..6).map(|i| 2.0 * l[i][i].ln()).sum::<f64>();
        trace - log_det(&l) + log_det(&cholesky(&free).unwrap())
    }

    #[test]
    fn bfgs_maps_the_impulse_change_and_keeps_the_response_symmetric_and_definite() {
        let body = body();
        let mut w = free_response(&body);
        let dj = twist([0.3, -0.1, 0.2, 0.01, 0.02, -0.03]);
        let dt = respond(&w, dj) * 0.8 + twist([0.02, 0.05, -0.01, 0.1, 0.0, -0.05]);
        assert!(teach(&body, &mut w, dj, dt));
        assert!(close(respond(&w, dj), dt));
        assert!(cholesky(&w).is_some(), "{w:?}");
        let before = w;
        assert!(!teach(&body, &mut w, SpatialVector::ZERO, dt));
        assert_eq!(w, before);
    }

    #[test]
    fn on_a_floor_broyden_moves_the_body_against_the_push_and_bfgs_stays_definite() {
        let mut body = SphRigidBody::new(vec![Vec3::new(0.1, 0.0, 0.0)]);
        body.inverse_mass = 1.0;
        body.inverse_inertia = Mat3::IDENTITY;
        let floor = |dj: SpatialVector| {
            SpatialVector::new(Vec3::new(dj.linear.x, 0.0, dj.linear.z), dj.angular)
        };
        let (mut old, mut w) = (free_response(&body), free_response(&body));
        for dj in [
            twist([-0.6, -1.0, 0.0, 0.0, 0.0, 0.0]),
            twist([0.5, -1.0, 0.0, 0.0, 0.0, 0.0]),
        ] {
            broyden(&mut old, dj, floor(dj));
            assert!(teach(&body, &mut w, dj, floor(dj)));
            assert!(close(respond(&w, dj), floor(dj)));
        }
        let up = twist([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(old[1][1] < -0.1, "{old:?}");
        assert!(respond(&old, up).linear.y < 0.0);
        assert!(cholesky(&w).is_some(), "{w:?}");
        assert!(respond(&w, up).linear.y > 0.0);
    }

    #[test]
    fn bfgs_learns_a_free_response_from_any_start_without_straying() {
        let body = body();
        let free = free_response(&body);
        let mut seed = 7_u64;
        let mut draw = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        for start in [2.0, 0.5, 0.0] {
            let mut w = scaled(&free, start);
            let mut last = psi(&body, &w);
            for _ in 0..40 {
                let r: [f64; 6] = std::array::from_fn(|_| draw());
                let dj = twist([r[0], r[1], r[2], 0.2 * r[3], 0.2 * r[4], 0.2 * r[5]]);
                assert!(teach(&body, &mut w, dj, respond(&free, dj)));
                let now = psi(&body, &w);
                assert!(now <= last + 1e-9, "from {start}x: {now} after {last}");
                last = now;
            }
            assert!(last - 6.0 < 1e-4, "from {start}x: {last}");
        }
    }

    #[test]
    fn a_contrary_or_pinned_twist_is_damped_and_a_fast_one_teaches_nothing() {
        let body = body();
        let free = free_response(&body);
        let dj = twist([0.3, -0.1, 0.2, 0.01, 0.02, -0.03]);
        let own = respond(&free, dj);
        for dt in [SpatialVector::ZERO, own * -1.0] {
            let mut w = free;
            assert!(teach(&body, &mut w, dj, dt));
            let along = work(dj, respond(&w, dj));
            assert!((along - 0.2 * work(dj, own)).abs() <= 1e-12 * along);
            assert!(cholesky(&w).is_some(), "{w:?}");
        }
        let mut w = free;
        assert!(teach(&body, &mut w, dj, own * 1.9));
        for (dj, dt) in [(dj, own * 2.1), (dj * 1e-9, own)] {
            let mut w = free;
            assert!(!teach(&body, &mut w, dj, dt));
            assert_eq!(w, free);
        }
        let mut still = body.clone();
        still.inverse_mass = 0.0;
        still.inverse_inertia = Mat3::ZERO;
        let push = twist([0.3, -0.1, 0.2, 0.0, 0.0, 0.0]);
        let mut w = free_response(&still);
        assert!(!teach(&still, &mut w, push, push * -1.0));
        assert_eq!(w, [[0.0; 6]; 6]);
        assert!(teach(&still, &mut w, push, push * 30.0));
        assert!(close(respond(&w, push), push * 30.0));
    }

    /// Rounds until a body whose upward answer is clamped at 1 m/s meets
    /// within 1e-4 m/s a fluid whose impulse falls by half the twist it is
    /// predicted to move at, the anchor moving to each answer or `kept` on
    /// the first.
    fn rounds_to_meet(kept: bool) -> usize {
        let mut body = SphRigidBody::new(vec![Vec3::new(0.1, 0.0, 0.0)]);
        body.inverse_mass = 1.0;
        body.inverse_inertia = Mat3::IDENTITY;
        let rigid = |j: SpatialVector| {
            SpatialVector::new(
                Vec3::new(j.linear.x, j.linear.y.min(1.0), j.linear.z),
                j.angular,
            )
        };
        let fluid = |t: SpatialVector| twist([0.0, 2.0, 0.0, 0.0, 0.0, 0.0]) - t * 0.5;
        let (mut anchor, mut answer) = (SpatialVector::ZERO, rigid(SpatialVector::ZERO));
        let mut w = free_response(&body);
        for round in 1..=20 {
            let mut j = anchor;
            for _ in 0..200 {
                j = fluid(predict(anchor, answer, &w, j));
            }
            let twist = rigid(j);
            if (twist - predict(anchor, answer, &w, j)).linear.length() <= 1e-4 {
                return round;
            }
            if kept {
                teach(&body, &mut w, j - anchor, twist - answer);
            } else {
                reanchor(&body, &mut w, (&mut anchor, &mut answer), j, twist);
            }
        }
        usize::MAX
    }

    /// Every round is checked against the real answer, so where the anchor
    /// sits changes only how many rounds a nonlinear answer takes; no GPU
    /// scene shows the difference.
    #[test]
    fn re_anchoring_meets_a_clamped_answer_in_fewer_rounds() {
        let (moved, kept) = (rounds_to_meet(false), rounds_to_meet(true));
        println!("clamped answer: {moved} rounds re-anchored, {kept} on the first anchor");
        assert!(moved < kept, "{moved} rounds re-anchored, {kept} kept");
    }

    #[test]
    fn the_learned_response_turns_with_the_body() {
        let mut body = body();
        let mut w = free_response(&body);
        let dj = twist([0.3, -0.1, 0.2, 0.01, 0.02, -0.03]);
        let half = respond(&w, dj) * 0.5;
        assert!(teach(&body, &mut w, dj, half));
        let kept = carried(&body, &w);
        let was = Mat3::from_quat(body.pose.rotation);
        body.pose.rotation = Quat::from_rotation_z(0.9) * body.pose.rotation;
        let now = Mat3::from_quat(body.pose.rotation);
        let back = add_response(&free_response(&body), &resumed(&body, &kept));
        let turned = turn(&w, now * was.transpose());
        for (a, b) in back.iter().flatten().zip(turned.iter().flatten()) {
            assert!(
                (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                "{back:?} vs {turned:?}"
            );
        }
        assert!(cholesky(&back).is_some());
    }
}
