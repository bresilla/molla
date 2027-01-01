//! Featherstone forward dynamics for articulated rigid bodies — full
//! Articulated Body Algorithm (ABA) per Featherstone (2008) ch. 7,
//! mirroring the structure of Newton's
//! `solvers/featherstone/kernels.py` (with spatial-vector primitives
//! ported from Warp's `_src/math.py` / `builtins.py`).
//!
//! Three passes over the chain:
//!
//! 1. **Forward kinematics + body kinematics** (root → leaf):
//!    transforms, body spatial velocity `v_i = v_p + Σ_k S_ik · q̇_ik`,
//!    Coriolis term `c_i = v_i × v_j`, body spatial inertia in world
//!    frame, bias force `p_i = v_i ×* (I_i · v_i) - f_grav_i`.
//! 2. **Articulated inertia accumulation** (leaf → root):
//!    For each DOF column `S_k` of the joint's motion subspace, apply
//!    a sequential rank-1 update `I^A := I^A − U_k U_k^T / D_k`. After
//!    processing all DOFs, propagate `I^A_p += I^a`, `p^A_p += p^a`
//!    to the parent. (Sequential per-column rank-1 updates handle the
//!    multi-DOF case correctly even when the D matrix is non-diagonal.)
//! 3. **Forward acceleration solve** (root → leaf):
//!    For each DOF: `q̈_k = (u_k − U_k · a_p) / D_k`, accumulating
//!    `a_i = a_p + Σ_k S_k · q̈_k + c_i`.
//!
//! Then the selected [`Integrator`] advances `q̇` and `q`. Final FK pass
//! refreshes `body_q` for downstream consumers.
//!
//! Supported joint types: Revolute, Prismatic (1-DOF), Ball (3 angular
//! DOF), Free / Distance (6 DOF), D6 (6 DOF with per-axis locks via
//! `lower == upper == 0` sentinel), Cable (Stage 39E — 2 DOF: 1 linear
//! stretch along joint-local +z + 1 bend about joint-local +x; per-joint
//! spring + damper coefficients live in `Model.joint_cable_*`). Fixed
//! passes through.

use crate::core::Error;
use crate::core::Result;
use crate::math::{
    Mat3, Quat, Real, SpatialMatrix6, SpatialVector, Transform, Vec3, spatial_cross,
    spatial_cross_dual,
};
use crate::sim::{
    BodyFlags, Contacts, Control, EqualityType, JointTargetMode, JointType, Model, State,
    eval_body_velocities, eval_fk,
};

use super::Solver;

#[path = "featherstone_activation.rs"]
mod activation;

#[path = "featherstone_scratch.rs"]
mod scratch;
use scratch::JointScratch;

#[path = "featherstone_singular_root.rs"]
mod singular_root;

#[path = "featherstone_integrate.rs"]
mod integration;

#[path = "featherstone_carry.rs"]
mod carry;
#[path = "featherstone_rk4.rs"]
mod rk4;
pub(crate) use rk4::Trace as StagedTrace;

#[path = "featherstone_gyroscopic.rs"]
mod gyroscopic;
pub use gyroscopic::ImplicitStats;

#[path = "featherstone_symplectic.rs"]
mod symplectic;
pub use symplectic::{SymplecticSettings, SymplecticStats};

#[path = "featherstone_checks.rs"]
mod checks;
#[path = "featherstone_refine.rs"]
mod refine;
pub use refine::RefineStats;
pub(crate) use refine::Refinement;

/// Maximum DOFs in any single joint — Free/Distance/D6 hit 6.
pub(crate) const MAX_JOINT_DOFS: usize = 6;

/// Backend selector for [`FeatherstoneSolver`].
#[allow(
    clippy::large_enum_variant,
    reason = "GPU variant holds Arcs / kernel; one solver instance, fine"
)]
pub enum FeatherstoneBackend {
    Cpu,
    #[cfg(feature = "gpu")]
    Gpu(GpuBackend),
}

#[cfg(feature = "gpu")]
pub struct GpuBackend {
    pub(crate) device: std::sync::Arc<wgpu::Device>,
    pub(crate) queue: std::sync::Arc<wgpu::Queue>,
    pub(crate) kernel: crate::kernels::FeatherstoneKernel,
    /// Stage 42 v3 — pre-pass that fills the per-DOF muscle torque
    /// accumulator before each Featherstone step. `None` when the
    /// model has no muscles, so empty scenes pay zero overhead.
    pub(crate) muscle_kernel: Option<crate::kernels::MuscleKernel>,
}

/// Actuation of one joint degree of freedom (N·m or N): the drive after its
/// cap and the brake, time-averaged over the last step's substeps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointEffort {
    pub drive: Real,
    pub brake: Real,
    /// Gains of the implicit drive and brake rows that ended inside their bounds.
    pub(crate) drive_gain: Real,
    pub(crate) brake_gain: Real,
    /// Laws of the implicit drive and brake rows, for row solves that follow.
    pub(crate) drive_law: Option<crate::joint_drives::DriveLaw>,
    pub(crate) brake_law: Option<crate::joint_drives::DriveLaw>,
}

/// Time integration of the articulated CPU substep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Integrator {
    /// Semi-implicit Euler: rates from the substep acceleration, then coordinates from the new rates.
    #[default]
    Euler,
    /// Classic fourth-order Runge-Kutta over four dynamics evaluations per substep.
    Rk4,
    /// First-order symplectic Euler in joint momentum `p = M(q)·q̇`: the variational integrator
    /// of the left-point discrete Lagrangian `h·L(q_n, ξ)`, with `ξ = (q_{n+1} − q_n)/h` on scalar
    /// and translation coordinates and `ξ = log(R_{n+1}·R_nᵀ)/h` on ball and free rotations.
    /// Each substep solves `M(q_n)·ξ = D(ξ)·(p_n + h·(∂L/∂q(q_n, ξ) + f_n))` by quasi-Newton
    /// iteration, where `D` is `dexp_{h·ω}ᵀ` on each rotation and identity elsewhere, moves the
    /// coordinates with `ξ` (rotations by the exponential map) and stores the rates
    /// `M(q_{n+1})⁻¹·p_{n+1}`. Applied and constraint forces `f_n` come from one Euler
    /// evaluation at the start of the substep. Iteration controls are
    /// [`FeatherstoneSolver::symplectic`]; counters are [`FeatherstoneSolver::symplectic_stats`].
    /// CPU only.
    SymplecticEuler,
    /// [`Integrator::Euler`] with the whole velocity-product bias `C(q, q̇)·q̇` (Coriolis,
    /// centrifugal and gyroscopic terms) taken at the end-of-substep rates. Each substep solves
    /// `M(q_n)·(q̇⁺ − q̇*) + h·Σᵢ Sᵢᵀ·(Iᵢ·aᵢ⁺ + vᵢ⁺ ×* Iᵢ·vᵢ⁺) = 0` for every articulation by
    /// Newton iteration, where `q̇*` is the Euler rate without that bias, `Sᵢ` maps joint rates
    /// to the spatial velocity `vᵢ` of body `i`, `Iᵢ` is its spatial inertia at `q_n` and `aᵢ`
    /// is its acceleration at zero joint accelerations. A solve converges when the
    /// kinetic-energy norm of its Newton correction is at most `1e-12` of that of the rates. A
    /// solve that does not converge in 16 iterations retries as two half steps, up to three
    /// deep; a piece that still fails keeps its starting rates, dropping the velocity-product
    /// bias over that piece, and counts as a fallback, so a substep whose every piece fails
    /// keeps `q̇*`. The step never returns an error for non-convergence. The
    /// step cannot add kinetic energy where the joint velocity products do no work: a single
    /// body on a fixed-base hinge, slider or ball joint, and a body on a free joint whose
    /// centre of mass sits at the joint. With momentum transport, the runtime moves each
    /// floating articulation to its start momentum plus the substep's external impulses,
    /// read from the bias-free rates `q̇*` and the impulses applied after the solve, so world
    /// momentum is kept exactly and a free body's kinetic energy is bounded by
    /// `|L|²/(2·I_min)` rather than by its start. Everything else is as
    /// [`Integrator::Euler`]. Counters are [`FeatherstoneSolver::implicit_stats`]. CPU only.
    ImplicitGyroscopic,
}

impl Integrator {
    /// Every integrator.
    pub const ALL: [Self; 4] = [
        Self::Euler,
        Self::Rk4,
        Self::SymplecticEuler,
        Self::ImplicitGyroscopic,
    ];

    /// Whether the integrator's own update conserves the momentum of a free
    /// articulation, so runtime corrections keep it rather than rebuild it.
    pub(crate) fn conserves_momentum(self) -> bool {
        match self {
            Self::Euler | Self::Rk4 | Self::ImplicitGyroscopic => false,
            Self::SymplecticEuler => true,
        }
    }
}

/// Forward-dynamics solver for articulated rigid bodies.
/// State and control body wrenches add once per substep, in world axes at COM.
/// Control wrenches are not accumulated into the output state's force buffer.
pub struct FeatherstoneSolver {
    contact_forces: Vec<crate::penalty_contact::ContactForce>,
    /// Per-DOF efforts of the last step, averaged over its substeps.
    joint_efforts: Vec<JointEffort>,
    /// Per-DOF efforts of the latest substep.
    substep_efforts: Vec<JointEffort>,
    /// Stages and end rates of the latest RK4 or implicit gyroscopic substep.
    rk4_trace: StagedTrace,
    row_stats: crate::rigid_rows::RowSolveStats,
    /// Number of substeps per outer `step` call. Each substep advances
    /// `dt/substeps`. Default 1.
    pub substeps: usize,
    /// Position and velocity drives act implicitly, solved with the brakes in one
    /// bounded joint solve per articulation.
    pub stable_motor_feedback: bool,
    /// Solve radial bounds and caps through coupled anchor effective mass.
    /// Enabled by default; false selects the standalone position-clamp path.
    pub rigorous_distance: bool,
    /// Move each unrestricted floating articulation to the world momentum its
    /// substep impulses imply after the runtime corrections; under an
    /// integrator whose own update conserves momentum, such as
    /// [`Integrator::SymplecticEuler`], keep the momentum of that update plus
    /// the corrections' impulses. Default `true`.
    pub momentum_transport: bool,
    /// Arrest each new contact with a velocity impact and a position projection
    /// after the substep, beside its penalty force. Default `true`.
    pub contact_impacts: bool,
    /// Time integration of the CPU backend; the GPU backend steps [`Integrator::Euler`] only.
    pub integrator: Integrator,
    /// Rate `Ω` (rad/s) above which [`Integrator::Euler`] refines an articulation's substep, or
    /// `None` for the plain Euler step. The substep's velocity-product error
    /// `e = h·(a(q, v + ½·h·a) − a(q, v))` is held against `(Ω·h)²·max(|v|, h·|a|)` in the
    /// kinetic-energy norm, without the part of the centre of mass of a floating articulation.
    /// An articulation above it is integrated over the substep by fourth-order Runge-Kutta
    /// steps with that error per substep, its joint torques and external forces held, and its
    /// stops act at the pose it reaches. One below it steps as plain Euler, bit for bit, and so
    /// does one that 64 steps do not carry over the substep or with a ball or free joint that
    /// turns past half a turn in it; both count as [`RefineStats::exhausted`].
    /// While a contact pushes on the articulation, `e` also has to exceed the tolerance with the
    /// part of `a` that comes from `v` alone in place of `a`.
    /// `None` by default; [`RigidWorld`](crate::rigid_world::RigidWorld) sets 20. CPU only: the
    /// GPU backend always takes the plain step. Counters are [`Self::refine_stats`].
    pub refine_above: Option<Real>,
    /// Fixed-point controls of [`Integrator::SymplecticEuler`].
    pub symplectic: SymplecticSettings,
    symplectic_stats: SymplecticStats,
    implicit_stats: ImplicitStats,
    refinement: refine::Refinement,
    checks: checks::StepChecks,
    backend: FeatherstoneBackend,
}

impl Default for FeatherstoneSolver {
    fn default() -> Self {
        Self::new_cpu()
    }
}

impl FeatherstoneSolver {
    /// CPU backend.
    #[must_use]
    pub fn new_cpu() -> Self {
        Self {
            substeps: 1,
            stable_motor_feedback: false,
            rigorous_distance: true,
            momentum_transport: true,
            contact_impacts: true,
            integrator: Integrator::Euler,
            symplectic: SymplecticSettings::default(),
            symplectic_stats: SymplecticStats::default(),
            implicit_stats: ImplicitStats::default(),
            backend: FeatherstoneBackend::Cpu,
            contact_forces: Vec::new(),
            joint_efforts: Vec::new(),
            substep_efforts: Vec::new(),
            rk4_trace: StagedTrace::default(),
            refine_above: None,
            refinement: refine::Refinement::default(),
            checks: checks::StepChecks::default(),
            row_stats: crate::rigid_rows::RowSolveStats::default(),
        }
    }

    /// GPU backend. Caller must already have uploaded `model` /
    /// `state` / `control` device mirrors before stepping.
    #[cfg(feature = "gpu")]
    pub fn new_gpu(engine: &crate::compute::Engine, model: &Model) -> Result<Self> {
        Self::new_gpu_with_rounding(engine, model, crate::kernels::FeatherstoneRounding::Storage)
    }

    #[cfg(feature = "gpu")]
    pub fn new_gpu_with_rounding(
        engine: &crate::compute::Engine,
        model: &Model,
        rounding: crate::kernels::FeatherstoneRounding,
    ) -> Result<Self> {
        Self::new_gpu_with_options(
            engine,
            model,
            rounding,
            crate::kernels::FeatherstoneExecution::Generic,
        )
    }

    #[cfg(feature = "gpu")]
    pub fn new_gpu_with_options(
        engine: &crate::compute::Engine,
        model: &Model,
        rounding: crate::kernels::FeatherstoneRounding,
        execution: crate::kernels::FeatherstoneExecution,
    ) -> Result<Self> {
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("engine has no GPU device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("engine has no GPU queue".into()))?
            .clone();
        crate::kinematic_motion::validate_gpu_layout(model)?;
        let kernel = crate::kernels::FeatherstoneKernel::new_cached_with_options(
            engine, model, rounding, execution,
        )?;
        Ok(Self::from_gpu_kernel(device, queue, model, kernel))
    }

    /// Construct experimental paired-rate dynamics on the caller's GPU engine.
    #[cfg(feature = "gpu")]
    pub fn new_gpu_with_paired_rates(
        engine: &crate::compute::Engine,
        model: &Model,
        rounding: crate::kernels::FeatherstoneRounding,
        execution: crate::kernels::FeatherstoneExecution,
    ) -> Result<Self> {
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("engine has no GPU device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("engine has no GPU queue".into()))?
            .clone();
        crate::kinematic_motion::validate_gpu_layout(model)?;
        let kernel = crate::kernels::FeatherstoneKernel::new_cached_with_paired_rates(
            engine, model, rounding, execution,
        )?;
        Ok(Self::from_gpu_kernel(device, queue, model, kernel))
    }

    /// Creates paired drift/refresh without ABA; use a prepared native predictor to step.
    #[cfg(feature = "gpu")]
    pub fn new_gpu_for_native_prediction(
        engine: &crate::compute::Engine,
        model: &Model,
    ) -> Result<Self> {
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("native prediction requires GPU".into()))?
            .clone();
        let queue = engine.queue().unwrap().clone();
        crate::kinematic_motion::validate_gpu_layout(model)?;
        let kernel =
            crate::kernels::FeatherstoneKernel::new_cached_for_external_prediction(engine, model)?;
        Ok(Self::from_gpu_kernel(device, queue, model, kernel))
    }

    /// Construct articulated dynamics on the caller's matching device and queue.
    #[cfg(feature = "gpu")]
    pub fn new_gpu_on_device(
        device: std::sync::Arc<wgpu::Device>,
        queue: std::sync::Arc<wgpu::Queue>,
        model: &Model,
    ) -> Result<Self> {
        crate::kinematic_motion::validate_gpu_layout(model)?;
        let kernel = crate::kernels::FeatherstoneKernel::new(&device, &queue, model);
        Ok(Self::from_gpu_kernel(device, queue, model, kernel))
    }

    #[cfg(feature = "gpu")]
    fn from_gpu_kernel(
        device: std::sync::Arc<wgpu::Device>,
        queue: std::sync::Arc<wgpu::Queue>,
        model: &Model,
        kernel: crate::kernels::FeatherstoneKernel,
    ) -> Self {
        let muscle_kernel = if model.muscle_count > 0 {
            Some(crate::kernels::MuscleKernel::new(&device, model))
        } else {
            None
        };
        Self {
            substeps: 1,
            stable_motor_feedback: false,
            rigorous_distance: true,
            momentum_transport: true,
            contact_impacts: true,
            integrator: Integrator::Euler,
            symplectic: SymplecticSettings::default(),
            symplectic_stats: SymplecticStats::default(),
            implicit_stats: ImplicitStats::default(),
            backend: FeatherstoneBackend::Gpu(GpuBackend {
                device,
                queue,
                kernel,
                muscle_kernel,
            }),
            contact_forces: Vec::new(),
            joint_efforts: Vec::new(),
            substep_efforts: Vec::new(),
            rk4_trace: StagedTrace::default(),
            refine_above: None,
            refinement: refine::Refinement::default(),
            checks: checks::StepChecks::default(),
            row_stats: crate::rigid_rows::RowSolveStats::default(),
        }
    }

    /// Integrate input coordinates using output velocities without evaluating
    /// dynamics; returns the residuals of the joint stop reactions.
    pub fn drift_cpu(
        &self,
        model: &Model,
        state_in: &State,
        dt: Real,
        state_out: &mut State,
    ) -> Result<crate::RowSolveStats> {
        self.drift_cpu_selected(model, state_in, dt, state_out, None)
    }

    pub(crate) fn drift_cpu_selected(
        &self,
        model: &Model,
        state_in: &State,
        dt: Real,
        state_out: &mut State,
        selected: Option<&[bool]>,
    ) -> Result<crate::RowSolveStats> {
        self.drift_cpu_mode(model, state_in, dt, state_out, selected, false)
    }

    fn drift_cpu_mode(
        &self,
        model: &Model,
        state_in: &State,
        dt: Real,
        state_out: &mut State,
        selected: Option<&[bool]>,
        external_scalar_bounds: bool,
    ) -> Result<crate::RowSolveStats> {
        let mut stats = crate::RowSolveStats::default();
        if !dt.is_finite() || dt <= 0.0 {
            return Err(Error::Solver("invalid articulated drift timestep".into()));
        }
        let count = model
            .articulation_count
            .max(usize::from(model.joint_count > 0));
        if selected.is_some_and(|mask| mask.len() != count) {
            return Err(Error::Solver("invalid drift articulation selection".into()));
        }
        let q_in = state_in.joint_q.host()?;
        let qd_in = state_out.joint_qd.host()?.to_vec();
        let mut q = q_in.to_vec();
        let mut qd = qd_in.clone();
        let mut acceleration = vec![0.0; model.joint_dof_total];
        for (body, &flags) in model.body_flags.host()?.iter().enumerate() {
            if flags & BodyFlags::KINEMATIC_DRIVEN != 0 {
                state_out.body_q.host_mut()?[body] = state_in.body_q.host()?[body];
                state_out.body_qd.host_mut()?[body] = state_in.body_qd.host()?[body];
            }
        }
        if model.joint_count > 0 && !external_scalar_bounds {
            state_out.joint_q.host_mut()?.copy_from_slice(q_in);
            eval_fk(model, state_out)?;
            let mut mass = crate::joint_mass::JointMass::new(model, state_out);
            for art in 0..count {
                if selected.is_some_and(|mask| !mask[art]) {
                    continue;
                }
                stats.absorb(crate::joint_limits::react_scalar_stops(
                    model,
                    state_out,
                    art,
                    &mut acceleration,
                    dt,
                    self.rigorous_distance,
                    &mut mass,
                )?);
            }
        }
        let starts = model.articulation_start.host()?;
        for art in 0..count {
            if selected.is_some_and(|mask| !mask[art]) {
                continue;
            }
            let range = if model.articulation_count == 0 {
                0..model.joint_count
            } else {
                starts[art] as usize..starts[art + 1] as usize
            };
            let mixed =
                crate::joint_limits::has_mixed_stops(model, range.clone(), self.rigorous_distance)?;
            integration::integrate(
                model,
                range,
                q_in,
                &qd_in,
                &acceleration,
                dt,
                self.rigorous_distance,
                external_scalar_bounds || mixed,
                true,
                &mut q,
                &mut qd,
            )?;
        }
        let selected_joints = selected.map(|mask| {
            let mut joints = vec![true; model.joint_count];
            for (art, &active) in mask.iter().enumerate() {
                if model.articulation_count == 0 {
                    joints.fill(active);
                } else {
                    joints[starts[art] as usize..starts[art + 1] as usize].fill(active);
                }
            }
            joints
        });
        apply_joint_equalities(model, &mut q, &mut qd, selected_joints.as_deref())?;
        state_out.joint_q.host_mut()?.copy_from_slice(&q);
        state_out.joint_qd.host_mut()?.copy_from_slice(&qd);
        drift_kinematic(model, state_in, dt, state_out)?;
        eval_fk(model, state_out)?;
        eval_body_velocities(model, state_out)?;
        if let Some(selected) = selected {
            let children = model.joint_child.host()?;
            for (art, &active) in selected.iter().enumerate() {
                if active {
                    continue;
                }
                let range = if model.articulation_count == 0 {
                    0..model.joint_count
                } else {
                    starts[art] as usize..starts[art + 1] as usize
                };
                for &body in &children[range] {
                    let body = body as usize;
                    state_out.body_q.host_mut()?[body] = state_in.body_q.host()?[body];
                    state_out.body_qd.host_mut()?[body] = state_in.body_qd.host()?[body];
                }
            }
        }
        Ok(stats)
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_active_articulations_buffer(&self) -> Result<&wgpu::Buffer> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => Ok(gpu.kernel.active_articulations_buffer()),
            _ => Err(Error::Solver(
                "GPU active mask requested from CPU solver".into(),
            )),
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn validate_gpu_prediction_device(&self, device: &wgpu::Device) -> Result<()> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => {
                crate::kernels::validate_soil_device(device, &gpu.device)
            }
            _ => Err(Error::Gpu(
                "native prediction requires GPU Featherstone".into(),
            )),
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn set_gpu_active_articulations(&mut self, active: &[bool]) -> Result<()> {
        match &mut self.backend {
            FeatherstoneBackend::Gpu(gpu) => {
                gpu.kernel.set_active_articulations(&gpu.queue, active)
            }
            _ => Err(Error::Gpu("GPU activation requires a GPU backend".into())),
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn set_external_scalar_bounds(&mut self, enabled: bool) -> Result<()> {
        match &mut self.backend {
            FeatherstoneBackend::Gpu(gpu) => {
                gpu.kernel.set_external_scalar_bounds(enabled);
                Ok(())
            }
            _ => Err(Error::Gpu(
                "external scalar bounds require a GPU backend".into(),
            )),
        }
    }

    /// Prepare coordinate and FK translation residues for a fixed set of device states.
    /// Reset after coordinate/pose edits or foreign writes; rebuild after topology changes.
    /// Empty state lists disable compensation. Zero-coordinate bodies retain pose residues.
    /// Free quaternion integration retains normalized high/low coordinates.
    #[cfg(feature = "gpu")]
    pub fn prepare_gpu_coordinate_compensation(&mut self, states: &[&State]) -> Result<()> {
        match &mut self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu
                .kernel
                .prepare_coordinate_compensation(&gpu.device, states),
            _ => Err(Error::Gpu(
                "coordinate compensation requires a GPU backend".into(),
            )),
        }
    }

    /// Seed prepared GPU low parts from current uploaded host coordinates and translations.
    #[cfg(feature = "gpu")]
    pub fn seed_gpu_coordinate_compensation(&self, state: &State) -> Result<()> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => {
                gpu.kernel.seed_coordinate_compensation(&gpu.queue, state)
            }
            _ => Err(Error::Gpu(
                "coordinate compensation requires a GPU backend".into(),
            )),
        }
    }

    /// Per-coordinate f32 residues; checkpoint and restore together with coordinates.
    #[cfg(feature = "gpu")]
    pub fn gpu_coordinate_compensation_buffer(&self, state: &State) -> Result<&wgpu::Buffer> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.coordinate_compensation_buffer(state),
            _ => Err(Error::Gpu(
                "coordinate compensation requires a GPU backend".into(),
            )),
        }
    }

    /// Per-body xyz translation residues in `vec4<f32>`; checkpoint with body poses.
    #[cfg(feature = "gpu")]
    pub fn gpu_position_compensation_buffer(&self, state: &State) -> Result<&wgpu::Buffer> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.position_compensation_buffer(state),
            _ => Err(Error::Gpu(
                "position compensation requires a GPU backend".into(),
            )),
        }
    }

    /// Whether the GPU program uses retained high/low rates.
    #[cfg(feature = "gpu")]
    pub fn gpu_uses_paired_rates(&self) -> bool {
        matches!(&self.backend, FeatherstoneBackend::Gpu(gpu) if gpu.kernel.uses_paired_rates())
    }

    /// Prepared GPU backend for eligible unrestricted drift.
    #[cfg(feature = "gpu")]
    pub fn gpu_unrestricted_drift_backend(&self) -> Option<&'static str> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => Some(gpu.kernel.unrestricted_drift_backend()),
            FeatherstoneBackend::Cpu => None,
        }
    }

    /// Prepare paired generalized/body velocities on an experimental paired-rate backend.
    #[cfg(feature = "gpu")]
    pub fn prepare_gpu_paired_rates(
        &mut self,
        states: &[&State],
        max_owned_bytes: u64,
    ) -> Result<()> {
        match &mut self.backend {
            FeatherstoneBackend::Gpu(gpu) => {
                gpu.kernel
                    .prepare_paired_rates(&gpu.device, &gpu.queue, states, max_owned_bytes)
            }
            _ => Err(Error::Gpu("paired rates require a GPU backend".into())),
        }
    }

    #[cfg(feature = "gpu")]
    pub fn gpu_paired_rates_buffer(&self, state: &State) -> Result<&wgpu::Buffer> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.paired_rates_buffer(state),
            _ => Err(Error::Gpu("paired rates require a GPU backend".into())),
        }
    }

    /// Seed retained generalized/body low parts after uploading a host rate edit.
    #[cfg(feature = "gpu")]
    pub fn seed_gpu_paired_rates(&self, state: &State) -> Result<()> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.seed_paired_rates(&gpu.queue, state),
            _ => Err(Error::Gpu("paired rates require a GPU backend".into())),
        }
    }

    #[cfg(feature = "gpu")]
    pub fn gpu_paired_rate_owned_bytes(&self) -> Option<u64> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => Some(gpu.kernel.paired_rate_owned_bytes()),
            _ => None,
        }
    }

    #[cfg(feature = "gpu")]
    pub fn gpu_body_velocity_compensation_buffer(&self, state: &State) -> Result<&wgpu::Buffer> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.body_velocity_compensation_buffer(state),
            _ => Err(Error::Gpu("paired rates require a GPU backend".into())),
        }
    }

    #[cfg(feature = "gpu")]
    pub fn gpu_paired_velocity_delta_buffer(&self) -> Option<&wgpu::Buffer> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.paired_velocity_delta_buffer(),
            _ => None,
        }
    }

    /// Clear prepared rounding residues after host edits or external coordinate writes.
    #[cfg(feature = "gpu")]
    pub fn encode_reset_gpu_coordinate_compensation(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => {
                gpu.kernel.encode_reset_coordinate_compensation(encoder);
                Ok(())
            }
            _ => Err(Error::Gpu(
                "coordinate compensation requires a GPU backend".into(),
            )),
        }
    }

    /// Apply generalized position displacements without advancing physical time.
    #[cfg(feature = "gpu")]
    pub fn apply_position_displacement_gpu(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        displacement: &wgpu::Buffer,
        state_out: &mut State,
    ) -> Result<()> {
        match &mut self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.apply_position_displacement(
                &gpu.device,
                &gpu.queue,
                model,
                state_in,
                control,
                displacement,
                state_out,
            ),
            _ => Err(Error::Gpu(
                "position displacement requires a GPU backend".into(),
            )),
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn encode_refresh_gpu(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        model: &Model,
        state_in: &State,
        control: &Control,
        state_out: &mut State,
    ) -> Result<()> {
        match &mut self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.encode_refresh(
                &gpu.device,
                &gpu.queue,
                encoder,
                model,
                state_in,
                control,
                state_out,
            ),
            _ => Err(Error::Gpu(
                "GPU state refresh requires a GPU backend".into(),
            )),
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn encode_step_gpu(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        model: &Model,
        state_in: &State,
        control: &Control,
        dt: Real,
        state_out: &mut State,
    ) -> Result<()> {
        crate::require_no_elastic_elements(model)?;
        self.require_gpu_integration(model)?;
        self.contact_forces.clear();
        if !dt.is_finite() || dt <= 0.0 {
            return Err(crate::core::Error::Solver(
                "step dt must be positive and finite".into(),
            ));
        }
        if control.joint_motor_model.host()?.iter().any(|&m| m > 1) {
            return Err(crate::core::Error::Solver("unknown GPU motor model".into()));
        }
        if control
            .joint_motor_max_force
            .host()?
            .iter()
            .any(|cap| cap.is_nan() || *cap < 0.0)
        {
            return Err(crate::core::Error::Solver(
                "motor-only caps must be nonnegative and not NaN".into(),
            ));
        }
        match &mut self.backend {
            FeatherstoneBackend::Gpu(gpu) => {
                if gpu.muscle_kernel.is_some() {
                    return Err(Error::Gpu(
                        "batched GPU Featherstone step does not support muscles".into(),
                    ));
                }
                gpu.kernel
                    .set_stable_motor_feedback(self.stable_motor_feedback);
                gpu.kernel.encode_dispatch(
                    &gpu.device,
                    &gpu.queue,
                    encoder,
                    model,
                    state_in,
                    control,
                    &Contacts::with_capacity(0),
                    dt,
                    self.rigorous_distance,
                    state_out,
                    None,
                )
            }
            _ => Err(Error::Gpu(
                "batched GPU Featherstone step requires a GPU backend".into(),
            )),
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn encode_drift_gpu(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        model: &Model,
        state_in: &State,
        control: &Control,
        dt: Real,
        state_out: &mut State,
    ) -> Result<()> {
        if !dt.is_finite() || !(dt as f32).is_finite() || dt as f32 <= 0.0 {
            return Err(Error::Solver("invalid articulated drift timestep".into()));
        }
        match &mut self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.encode_drift(
                &gpu.device,
                &gpu.queue,
                encoder,
                model,
                state_in,
                control,
                dt,
                self.rigorous_distance,
                state_out,
            ),
            _ => Err(Error::Gpu(
                "articulated drift requires a GPU backend".into(),
            )),
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn refresh_gpu(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        state_out: &mut State,
    ) -> Result<()> {
        match &mut self.backend {
            FeatherstoneBackend::Gpu(gpu) => {
                gpu.kernel
                    .refresh(&gpu.device, &gpu.queue, model, state_in, control, state_out)
            }
            _ => Err(Error::Gpu(
                "GPU state refresh requires a GPU backend".into(),
            )),
        }
    }

    /// Integrate input coordinates using contact-corrected output velocities on the GPU.
    #[cfg(feature = "gpu")]
    pub fn drift_gpu(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        dt: Real,
        state_out: &mut State,
    ) -> Result<()> {
        if !dt.is_finite() || !(dt as f32).is_finite() || dt as f32 <= 0.0 {
            return Err(Error::Solver("invalid articulated drift timestep".into()));
        }
        match &mut self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.drift(
                &gpu.device,
                &gpu.queue,
                model,
                state_in,
                control,
                dt,
                self.rigorous_distance,
                state_out,
            ),
            _ => Err(Error::Gpu(
                "articulated drift requires a GPU backend".into(),
            )),
        }
    }

    /// Enable effective-inertia stabilization of velocity drives.
    #[must_use]
    pub fn with_stable_motor_feedback(mut self, enabled: bool) -> Self {
        self.stable_motor_feedback = enabled;
        self
    }

    /// Configure substepping: each outer `step(dt)` runs `n` inner
    /// substeps with `dt/n`.
    #[must_use]
    pub fn with_substeps(mut self, n: usize) -> Self {
        self.substeps = n.max(1);
        self
    }

    /// Select the time integration of the CPU backend.
    #[must_use]
    pub fn with_integrator(mut self, integrator: Integrator) -> Self {
        self.integrator = integrator;
        self
    }

    /// Select the rate above which Euler substeps are refined, [`Self::refine_above`].
    #[must_use]
    pub fn with_refine_above(mut self, rate: Option<Real>) -> Self {
        self.refine_above = rate;
        self
    }

    /// Rejects what the GPU backend does not integrate: integrators other than Euler and global
    /// body damping.
    pub(crate) fn require_gpu_integration(&self, model: &Model) -> Result<()> {
        if self.integrator != Integrator::Euler {
            return Err(Error::Solver(
                "GPU Featherstone integrates with Euler only".into(),
            ));
        }
        if model.angular_damping != 0.0 || model.linear_damping != 0.0 {
            return Err(Error::Solver(
                "GPU Featherstone does not apply global body damping".into(),
            ));
        }
        Ok(())
    }

    /// Select coupled radial response or standalone position clamping.
    #[must_use]
    pub fn with_rigorous_distance(mut self, on: bool) -> Self {
        self.rigorous_distance = on;
        self
    }

    /// In-place setter for [`Self::with_rigorous_distance`].
    pub fn set_rigorous_distance(&mut self, on: bool) {
        self.rigorous_distance = on;
    }

    /// Stage 42 v3 — run the GPU activation filter on every muscle.
    /// Mirrors the CPU [`crate::actuators::update_muscle_activation`]
    /// helper. No-op on the CPU backend (caller should invoke the
    /// host function directly) or on a GPU model without muscles.
    /// Must be called by the user before each step, just like the
    /// CPU path expects.
    ///
    /// # Errors
    ///
    /// Returns `Error::Gpu` if the muscle buffers haven't been
    /// uploaded.
    #[cfg(feature = "gpu")]
    pub fn update_muscle_activation_gpu(
        &mut self,
        model: &Model,
        state: &State,
        dt: Real,
    ) -> Result<()> {
        match &mut self.backend {
            FeatherstoneBackend::Cpu => Ok(()),
            FeatherstoneBackend::Gpu(gpu) => {
                if let Some(mk) = &gpu.muscle_kernel {
                    mk.dispatch_activation(&gpu.device, &gpu.queue, model, state, dt as f32)?;
                }
                Ok(())
            }
        }
    }

    /// Sticky GPU stop status word. A failed [`Solver::step`] is reported as an error by the first
    /// step after it finishes on the GPU, and every step fails until [`Self::reset_gpu_status`].
    #[cfg(feature = "gpu")]
    pub fn gpu_status_buffer(&self) -> Option<&wgpu::Buffer> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => Some(gpu.kernel.status_buffer()),
            FeatherstoneBackend::Cpu => None,
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_velocity_delta_buffer(&self) -> Option<&wgpu::Buffer> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => Some(gpu.kernel.velocity_delta_buffer()),
            FeatherstoneBackend::Cpu => None,
        }
    }

    /// Counts of [`crate::kernels::FeatherstoneKernel::motor_solve_counts`].
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_motor_solve_counts(&self) -> Option<(&wgpu::Buffer, u64)> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.motor_solve_counts(),
            FeatherstoneBackend::Cpu => None,
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_bind_groups_created(&self) -> Option<u64> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => Some(gpu.kernel.bind_groups_created()),
            FeatherstoneBackend::Cpu => None,
        }
    }

    /// Clears the GPU stop status and any failure a step has reported, so stepping resumes.
    #[cfg(feature = "gpu")]
    pub fn reset_gpu_status(&mut self) -> Result<()> {
        match &mut self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.reset_status(&gpu.device, &gpu.queue),
            FeatherstoneBackend::Cpu => Err(crate::core::Error::Solver(
                "GPU status requires GPU Featherstone".into(),
            )),
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn set_gpu_status_buffer(&mut self, buffer: &wgpu::Buffer) -> Result<()> {
        match &mut self.backend {
            FeatherstoneBackend::Gpu(gpu) => gpu.kernel.set_status_buffer(buffer),
            FeatherstoneBackend::Cpu => Err(crate::core::Error::Solver(
                "GPU status requires GPU Featherstone".into(),
            )),
        }
    }

    /// `true` if the solver runs on a GPU backend.
    #[must_use]
    pub fn is_gpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            matches!(self.backend, FeatherstoneBackend::Gpu(_))
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    #[cfg(feature = "gpu")]
    pub fn gpu_execution(&self) -> Option<crate::kernels::FeatherstoneExecution> {
        match &self.backend {
            FeatherstoneBackend::Gpu(gpu) => Some(gpu.kernel.execution()),
            _ => None,
        }
    }
}

impl Solver for FeatherstoneSolver {
    fn step(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<()> {
        crate::require_no_elastic_elements(model)?;
        let consumes = if self.is_gpu() {
            crate::Consumes {
                joints: &crate::ALL_JOINT_TYPES,
                equalities: &[],
                contacts: false,
            }
        } else {
            crate::Consumes {
                joints: &crate::ALL_JOINT_TYPES,
                equalities: &[EqualityType::Joint],
                contacts: true,
            }
        };
        self.checks.consumable(model, contacts, consumes)?;
        self.step_unchecked(model, state_in, control, contacts, dt, state_out)
    }
}

impl FeatherstoneSolver {
    /// [`Solver::step`] without its input check, for callers that solve equality rows themselves.
    pub(crate) fn step_unchecked(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<()> {
        self.contact_forces.clear();
        if !dt.is_finite() || dt <= 0.0 {
            return Err(crate::core::Error::Solver(
                "step dt must be positive and finite".into(),
            ));
        }
        let n_sub = self.substeps.max(1);
        let dt_sub = dt / n_sub as Real;

        if n_sub == 1 {
            return self.step_inner(model, state_in, control, contacts, dt_sub, state_out);
        }

        let mut scratch = state_in.clone_host()?;
        self.step_inner(model, state_in, control, contacts, dt_sub, state_out)?;
        let mut samples = Vec::new();
        samples.append(&mut self.contact_forces);
        let mut output_in_scratch = false;
        for _ in 1..n_sub {
            if output_in_scratch {
                self.step_inner(model, &scratch, control, contacts, dt_sub, state_out)?;
            } else {
                self.step_inner(model, state_out, control, contacts, dt_sub, &mut scratch)?;
            }
            output_in_scratch = !output_in_scratch;
            samples.append(&mut self.contact_forces);
        }
        if output_in_scratch {
            state_out.copy_host_from(&scratch)?;
        }
        self.contact_forces = samples;
        Ok(())
    }
}

impl FeatherstoneSolver {
    /// Counters of the [`Integrator::SymplecticEuler`] substeps this solver has taken.
    #[must_use]
    pub fn symplectic_stats(&self) -> SymplecticStats {
        self.symplectic_stats
    }

    /// Counters of the [`Integrator::ImplicitGyroscopic`] articulation solves this solver has
    /// run.
    #[must_use]
    pub fn implicit_stats(&self) -> ImplicitStats {
        self.implicit_stats
    }

    /// Counters of the substeps [`Self::refine_above`] has checked and refined.
    #[must_use]
    pub fn refine_stats(&self) -> RefineStats {
        self.refinement.stats
    }

    /// Articulations refined in the latest substep.
    pub(crate) fn refinement(&self) -> &Refinement {
        &self.refinement
    }

    /// Whether runtime corrections transport floating momentum after a substep.
    pub(crate) fn transports_momentum(&self) -> bool {
        self.momentum_transport && !self.integrator.conserves_momentum()
    }

    /// Whether runtime corrections keep the integrator's floating momentum.
    pub(crate) fn anchors_momentum(&self) -> bool {
        self.momentum_transport && self.integrator.conserves_momentum()
    }

    /// Stages and end rates of the latest RK4 or implicit gyroscopic substep,
    /// when it recorded them.
    pub(crate) fn staged_trace(&self) -> Option<&StagedTrace> {
        (matches!(
            self.integrator,
            Integrator::Rk4 | Integrator::ImplicitGyroscopic
        ) && !self.rk4_trace.stages.is_empty())
        .then_some(&self.rk4_trace)
    }

    /// Friction row solves since the last call.
    pub(crate) fn take_row_stats(&mut self) -> crate::rigid_rows::RowSolveStats {
        std::mem::take(&mut self.row_stats)
    }

    /// Contact samples from every substep of the latest step; impulses sum over time.
    pub fn contact_forces(&self) -> &[crate::penalty_contact::ContactForce] {
        &self.contact_forces
    }

    pub(crate) fn set_contact_forces(&mut self, forces: Vec<crate::penalty_contact::ContactForce>) {
        self.contact_forces = forces;
    }

    pub(crate) fn publish_frame_readouts(
        &mut self,
        contacts: Vec<crate::penalty_contact::ContactForce>,
        efforts: Vec<JointEffort>,
    ) {
        self.contact_forces = contacts;
        self.joint_efforts = efforts;
    }

    /// Per-DOF drive and brake efforts of the last CPU step, averaged over
    /// its substeps (indexed like `Control`'s per-DOF buffers).
    pub fn joint_efforts(&self) -> &[JointEffort] {
        &self.joint_efforts
    }

    /// Adds the latest substep's efforts, weighted by `weight`, into `sum`.
    pub(crate) fn accumulate_efforts(&self, sum: &mut Vec<JointEffort>, weight: Real) {
        sum.resize(self.substep_efforts.len(), JointEffort::default());
        for (total, effort) in sum.iter_mut().zip(&self.substep_efforts) {
            total.drive += effort.drive * weight;
            total.brake += effort.brake * weight;
        }
    }

    /// CPU stepping with fresh collision detection and pair filtering on every substep.
    pub fn step_with_collision(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        pipeline: &mut crate::geometry::CollisionPipeline,
        contacts: &mut Contacts,
        dt: Real,
        state_out: &mut State,
        excluded: impl FnMut(Option<molla_core::BodyId>, Option<molla_core::BodyId>) -> bool,
    ) -> Result<()> {
        self.step_with_collision_and_forces(
            model,
            state_in,
            control,
            pipeline,
            contacts,
            dt,
            state_out,
            excluded,
            |_, _, _, _| Ok(()),
        )
    }

    /// Refresh collision and transient COM wrenches every substep without accumulating them.
    pub fn step_with_collision_and_forces(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        pipeline: &mut crate::geometry::CollisionPipeline,
        contacts: &mut Contacts,
        dt: Real,
        state_out: &mut State,
        excluded: impl FnMut(Option<molla_core::BodyId>, Option<molla_core::BodyId>) -> bool,
        forces: impl FnMut(&Model, &State, Real, &mut [SpatialVector]) -> Result<()>,
    ) -> Result<()> {
        self.step_with_collision_bounds(
            model, state_in, control, pipeline, contacts, dt, state_out, excluded, forces, None,
        )
    }

    pub(crate) fn step_with_collision_bounds(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        pipeline: &mut crate::geometry::CollisionPipeline,
        contacts: &mut Contacts,
        dt: Real,
        state_out: &mut State,
        excluded: impl FnMut(Option<molla_core::BodyId>, Option<molla_core::BodyId>) -> bool,
        mut forces: impl FnMut(&Model, &State, Real, &mut [SpatialVector]) -> Result<()>,
        bounds: Option<&crate::geometry::shape_world::PreparedShapeBounds<'_>>,
    ) -> Result<()> {
        self.step_with_collision_response(
            model,
            state_in,
            control,
            pipeline,
            contacts,
            dt,
            state_out,
            excluded,
            |model, state, dt, wrenches, _, _| forces(model, state, dt, wrenches),
            bounds,
        )
    }

    pub(crate) fn step_with_collision_response(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        pipeline: &mut crate::geometry::CollisionPipeline,
        contacts: &mut Contacts,
        dt: Real,
        state_out: &mut State,
        excluded: impl FnMut(Option<molla_core::BodyId>, Option<molla_core::BodyId>) -> bool,
        forces: impl FnMut(
            &Model,
            &State,
            Real,
            &mut [SpatialVector],
            &mut crate::joint_mass::MassSeed<'_>,
            &mut Contacts,
        ) -> Result<()>,
        bounds: Option<&crate::geometry::shape_world::PreparedShapeBounds<'_>>,
    ) -> Result<()> {
        self.step_with_collision_constraints(
            model,
            state_in,
            control,
            pipeline,
            contacts,
            dt,
            state_out,
            excluded,
            forces,
            bounds,
            false,
            |_, _, _, _, _| Ok(()),
        )
    }

    pub(crate) fn step_with_collision_constraints(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        pipeline: &mut crate::geometry::CollisionPipeline,
        contacts: &mut Contacts,
        dt: Real,
        state_out: &mut State,
        mut excluded: impl FnMut(Option<molla_core::BodyId>, Option<molla_core::BodyId>) -> bool,
        mut forces: impl FnMut(
            &Model,
            &State,
            Real,
            &mut [SpatialVector],
            &mut crate::joint_mass::MassSeed<'_>,
            &mut Contacts,
        ) -> Result<()>,
        bounds: Option<&crate::geometry::shape_world::PreparedShapeBounds<'_>>,
        defer_constraints: bool,
        mut constraints: impl FnMut(
            &mut Self,
            &State,
            &mut State,
            Real,
            &crate::joint_mass::MassSeed<'_>,
        ) -> Result<()>,
    ) -> Result<()> {
        self.contact_forces.clear();
        if !dt.is_finite() || dt <= 0.0 {
            return Err(crate::core::Error::Solver(
                "step dt must be positive and finite".into(),
            ));
        }
        if !matches!(self.backend, FeatherstoneBackend::Cpu) {
            return Err(crate::core::Error::Solver(
                "contact-refreshed Featherstone stepping requires the CPU backend".into(),
            ));
        }
        let n = self.substeps.max(1);
        let sub_dt = dt / n as Real;
        let mut scratch = state_in.clone_host()?;
        eval_fk(model, &mut scratch)?;
        eval_body_velocities(model, &mut scratch)?;
        let mut samples = Vec::new();
        let mut efforts = Vec::new();
        let persistent = state_in.body_f.host()?.to_vec();
        let mut applied = persistent.clone();
        let owned_bounds;
        let bounds = match bounds {
            Some(bounds) if std::ptr::eq(bounds.model(), model) => bounds,
            Some(_) => return Err(crate::core::Error::Solver("bounds model mismatch".into())),
            None => {
                owned_bounds = crate::geometry::shape_world::PreparedShapeBounds::new(model);
                &owned_bounds
            }
        };
        for substep in 0..n {
            // Momentum transport shifts poses off their coordinates; the step reads
            // them from the coordinates, so the mass the forces seed matches it.
            if substep > 0 && self.transports_momentum() {
                eval_fk(model, &mut scratch)?;
            }
            tracing::debug_span!("collision").in_scope(|| {
                pipeline.collide_prepared(bounds, &scratch, contacts, &mut excluded)
            })?;
            applied.copy_from_slice(&persistent);
            let mut mass_seed = crate::joint_mass::MassSeed::new(model);
            tracing::debug_span!("external_forces").in_scope(|| {
                forces(
                    model,
                    &scratch,
                    sub_dt,
                    &mut applied,
                    &mut mass_seed,
                    contacts,
                )
            })?;
            if applied
                .iter()
                .any(|f| !f.linear.is_finite() || !f.angular.is_finite())
            {
                return Err(crate::core::Error::Solver(
                    "non-finite transient body force".into(),
                ));
            }
            scratch.body_f.host_mut()?.copy_from_slice(&applied);
            tracing::debug_span!("featherstone_substep").in_scope(|| {
                self.step_inner_seeded(
                    model,
                    &scratch,
                    control,
                    contacts,
                    sub_dt,
                    state_out,
                    &mut mass_seed,
                    defer_constraints,
                )
            })?;
            // The deferred corrections respond at the same substep state.
            let response = if defer_constraints {
                mass_seed
            } else {
                crate::joint_mass::MassSeed::new(model)
            };
            constraints(self, &scratch, state_out, sub_dt, &response)?;
            for reading in &mut self.contact_forces {
                reading.normal_impulse = reading.normal_force * sub_dt;
            }
            state_out.body_f.host_mut()?.copy_from_slice(&persistent);
            samples.append(&mut self.contact_forces);
            self.accumulate_efforts(&mut efforts, 1.0 / n as Real);
            if substep + 1 < n {
                std::mem::swap(&mut scratch, state_out);
            }
        }
        self.contact_forces = samples;
        self.joint_efforts = efforts;
        Ok(())
    }

    pub(crate) fn correct_mixed_cpu(
        &mut self,
        scene: &molla_sim::runtime::RigidScene,
        input: &State,
        output: &mut State,
        dt: Real,
        selected: Option<&[bool]>,
        seed: Option<&crate::joint_mass::MassSeed<'_>>,
        loops: &[crate::loop_forces::LoopRow],
    ) -> Result<crate::distance_constraints::ConstraintReadings> {
        let mask: Vec<_> = (0..scene.model().articulation_count)
            .map(|art| selected.is_none_or(|mask| mask[art]))
            .collect();
        let integrated = self.integrated(scene.model(), input, output, dt, &mask)?;
        // Held implicit rows resist the correction as `dt·gain` on their rate.
        let implicit: Option<Vec<Real>> = (self.substep_efforts.len()
            == scene.model().joint_dof_total
            && self
                .substep_efforts
                .iter()
                .any(|e| e.drive_gain > 0.0 || e.brake_gain > 0.0))
        .then(|| {
            self.substep_efforts
                .iter()
                .map(|e| dt * (e.drive_gain + e.brake_gain))
                .collect()
        });
        let before = output.joint_qd.host()?.to_vec();
        let mut readings = crate::mixed_constraints::apply(
            scene,
            input,
            output,
            dt,
            &mut self.contact_forces,
            selected,
            seed,
            implicit.as_deref(),
            &self.substep_efforts,
            loops,
        )?;
        if implicit.is_some() || !readings.couplings.is_empty() {
            // Their torques follow the corrected rates, or the coupled rows' impulses.
            let coupled: std::collections::BTreeSet<usize> =
                readings.couplings.iter().map(|(row, _)| row.dof).collect();
            let after = output.joint_qd.host()?;
            for (dof, effort) in self.substep_efforts.iter_mut().enumerate() {
                if implicit.is_none() || coupled.contains(&dof) {
                    continue;
                }
                let change = after[dof] - before[dof];
                effort.drive -= effort.drive_gain * change;
                effort.brake -= effort.brake_gain * change;
            }
            crate::joint_drives::absorb(&mut self.substep_efforts, &readings.couplings, dt);
            self.joint_efforts.clone_from(&self.substep_efforts);
        }
        readings.rows.absorb(self.drift_cpu_mode(
            scene.model(),
            input,
            dt,
            output,
            selected,
            true,
        )?);
        if let Some(integrated) = &integrated {
            integrated.restore(scene.model(), output)?;
        }
        crate::distance_constraints::refresh_readings(scene, output, &mut readings)?;
        Ok(readings)
    }

    /// For integrators other than Euler and for refined Euler substeps, the poses and rates
    /// `output` holds for the articulations in `mask`, after scaling each one's rates in
    /// `output` so their kinetic energy at `input`'s pose equals that at the
    /// pose from which the Euler map of the rates over `dt` reaches `output`'s
    /// pose; `None` when no articulation qualifies. A floating articulation scales
    /// only the part of its rates that carries no momentum at `input`'s pose.
    fn integrated(
        &self,
        model: &Model,
        input: &State,
        output: &mut State,
        dt: Real,
        mask: &[bool],
    ) -> Result<Option<Integrated>> {
        let mask: Vec<bool> = mask
            .iter()
            .enumerate()
            .map(|(art, &on)| {
                on && (self.integrator != Integrator::Euler || self.refinement.of(art).is_some())
            })
            .collect();
        if !mask.contains(&true) {
            return Ok(None);
        }
        let q = output.joint_q.host()?.to_vec();
        let qd = output.joint_qd.host()?.to_vec();
        let back: Vec<Real> = qd.iter().map(|rate| -rate).collect();
        let zeros = vec![0.0; qd.len()];
        let starts = model.articulation_start.host()?;
        let dofs = model.joint_dof_offset.host()?;
        let mut origin = input.clone_host()?;
        {
            let mut base = origin.joint_q.host()?.to_vec();
            let mut unused = back.clone();
            for art in (0..mask.len()).filter(|&art| mask[art]) {
                integration::integrate(
                    model,
                    starts[art] as usize..starts[art + 1] as usize,
                    &q,
                    &back,
                    &zeros,
                    dt,
                    self.rigorous_distance,
                    true,
                    false,
                    &mut base,
                    &mut unused,
                )?;
            }
            origin.joint_q.host_mut()?.copy_from_slice(&base);
        }
        eval_fk(model, &mut origin)?;
        let mut start = crate::joint_mass::JointMass::new(model, input);
        let mut reached = crate::joint_mass::JointMass::new(model, &origin);
        let energy = |matrix: &[Real], rates: &[Real]| {
            let n = rates.len();
            (0..n)
                .map(|i| rates[i] * (0..n).map(|j| matrix[i * n + j] * rates[j]).sum::<Real>())
                .sum::<Real>()
        };
        let floating = crate::rigid_momentum::floating_articulations(model)?;
        let mut scaled = qd.clone();
        for art in (0..mask.len()).filter(|&art| mask[art]) {
            let span = dofs[starts[art] as usize] as usize..dofs[starts[art + 1] as usize] as usize;
            let rates = &qd[span.clone()];
            let matrix = start.matrix(art)?;
            let n = rates.len();
            // Root rates that carry the articulation's momentum rigidly at the start pose.
            let mut locked = vec![0.0; n];
            if floating.get(art).copied().unwrap_or(false) && n >= 6 {
                let root: Vec<Real> = (0..36).map(|k| matrix[(k / 6) * n + k % 6]).collect();
                let momentum: Vec<Real> = (0..6)
                    .map(|i| (0..n).map(|j| matrix[i * n + j] * rates[j]).sum())
                    .collect();
                locked[..6]
                    .copy_from_slice(&crate::rigid_impulse::solve_mass(&root, &momentum, 6)?);
            }
            let moving: Vec<Real> = rates.iter().zip(&locked).map(|(v, l)| v - l).collect();
            let at_start = energy(matrix, &moving);
            let at_origin = energy(reached.matrix(art)?, rates) - energy(matrix, &locked);
            if at_start > 1e-12 * energy(matrix, rates) && at_origin.is_finite() {
                let scale = (at_origin.max(0.) / at_start).sqrt();
                for ((rate, lock), motion) in scaled[span].iter_mut().zip(&locked).zip(&moving) {
                    *rate = lock + scale * motion;
                }
            }
        }
        output.joint_qd.host_mut()?.copy_from_slice(&scaled);
        eval_body_velocities(model, output)?;
        Ok(Some(Integrated {
            mask: mask.to_vec(),
            q,
            qd,
            scaled,
        }))
    }

    /// Corrects one substep of the articulations in `selected`: the resting
    /// rows, then the impacts of new contacts. An impact whose response does
    /// not converge leaves its articulations to the resting rows, solved again
    /// from the integrator's end state together with the others. Returns the
    /// readings and the impact's position reference.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn correct_substep_cpu(
        &mut self,
        cache: &mut crate::rigid_impact::ImpactCache,
        scene: &molla_sim::runtime::RigidScene,
        input: &State,
        output: &mut State,
        dt: Real,
        seed: &crate::joint_mass::MassSeed<'_>,
        common: bool,
        selected: Option<&[bool]>,
        loops: &[crate::loop_forces::LoopRow],
    ) -> Result<(
        crate::distance_constraints::ConstraintReadings,
        Option<State>,
    )> {
        let resting = cache.resting_selection(scene, selected)?;
        let saved = if cache.selection().contains(&true) {
            Some((
                output.clone_host()?,
                self.contact_forces.clone(),
                cache.clone(),
                (self.substep_efforts.clone(), self.joint_efforts.clone()),
            ))
        } else {
            None
        };
        let mut readings = self.correct_resting_cpu(
            scene,
            input,
            output,
            dt,
            Some(&resting),
            seed,
            common,
            loops,
        )?;
        match self.correct_impact_cpu(cache, scene, input, output, dt, &mut readings, selected)? {
            Impact::Applied(reference) => return Ok((readings, Some(*reference))),
            Impact::Absent => return Ok((readings, None)),
            Impact::Stalled => {}
        }
        let (state, forces, before, (substep, efforts)) = saved.ok_or_else(|| {
            Error::Solver("stalled impact without impacting articulations".into())
        })?;
        *cache = before;
        output.copy_host_from(&state)?;
        self.contact_forces = forces;
        self.substep_efforts = substep;
        self.joint_efforts = efforts;
        let mut readings =
            self.correct_resting_cpu(scene, input, output, dt, selected, seed, common, loops)?;
        readings.rows.stalled_impacts += 1;
        Ok((readings, None))
    }

    /// The deferred rows of the articulations in `selected`: the common solve,
    /// or the distance rows alone.
    #[allow(clippy::too_many_arguments)]
    fn correct_resting_cpu(
        &mut self,
        scene: &molla_sim::runtime::RigidScene,
        input: &State,
        output: &mut State,
        dt: Real,
        selected: Option<&[bool]>,
        seed: &crate::joint_mass::MassSeed<'_>,
        common: bool,
        loops: &[crate::loop_forces::LoopRow],
    ) -> Result<crate::distance_constraints::ConstraintReadings> {
        if common {
            self.correct_mixed_cpu(scene, input, output, dt, selected, Some(seed), loops)
        } else {
            crate::distance_constraints::apply_selected(scene, self, input, output, dt, selected)
        }
    }

    fn correct_impact_cpu(
        &mut self,
        cache: &mut crate::rigid_impact::ImpactCache,
        scene: &molla_sim::runtime::RigidScene,
        input: &State,
        output: &mut State,
        dt: Real,
        readings: &mut crate::distance_constraints::ConstraintReadings,
        selected: Option<&[bool]>,
    ) -> Result<Impact> {
        if cache.apply(
            scene,
            input,
            output,
            dt,
            &mut self.contact_forces,
            readings,
            &mut self.substep_efforts,
            selected,
        )? {
            self.joint_efforts.clone_from(&self.substep_efforts);
            let model = scene.model();
            let mut projected = input.clone_host()?;
            projected.joint_qd.host_mut()?.fill(0.);
            projected.body_qd.host_mut()?.fill(SpatialVector::ZERO);
            let rows = cache.position_rows(scene, &projected, selected)?;
            let drives = cache.position_drives(scene, selected)?;
            match crate::rigid_impulse::apply_impact_with_drives(
                model,
                &mut projected,
                &rows,
                &drives,
            ) {
                Ok(_) => {}
                Err(Error::Solver(message)) if message.contains("did not converge") => {
                    // The impact stands and its bodies stay where they are.
                    projected.joint_qd.host_mut()?.fill(0.);
                    readings.rows.stalled_moves += 1;
                }
                Err(e) => {
                    return Err(Error::Solver(format!(
                        "runtime impact position correction: {e}"
                    )));
                }
            }
            let mut q = input.joint_q.host()?.to_vec();
            let mut rates = projected.joint_qd.host()?.to_vec();
            let acceleration = vec![0.; model.joint_dof_total];
            let starts = model.articulation_start.host()?;
            for art in 0..model.articulation_count {
                if !cache.selection()[art] {
                    continue;
                }
                integration::integrate(
                    model,
                    starts[art] as usize..starts[art + 1] as usize,
                    input.joint_q.host()?,
                    projected.joint_qd.host()?,
                    &acceleration,
                    1.,
                    self.rigorous_distance,
                    true,
                    false,
                    &mut q,
                    &mut rates,
                )?;
            }
            projected.joint_q.host_mut()?.copy_from_slice(&q);
            projected
                .joint_qd
                .host_mut()?
                .copy_from_slice(input.joint_qd.host()?);
            projected
                .body_qd
                .host_mut()?
                .copy_from_slice(input.body_qd.host()?);
            eval_fk(model, &mut projected)?;
            eval_body_velocities(model, &mut projected)?;
            // Coupled angular stops react to the impact rates from the projected rotations.
            let mut reacted = projected.clone_host()?;
            reacted
                .joint_qd
                .host_mut()?
                .copy_from_slice(output.joint_qd.host()?);
            let impacting: Vec<_> = (0..model.articulation_count)
                .map(|art| cache.selection()[art] && selected.is_none_or(|mask| mask[art]))
                .collect();
            readings
                .rows
                .absorb(crate::mixed_constraints::react_angular_stops(
                    scene,
                    &reacted,
                    output,
                    dt,
                    Some(&impacting),
                )?);
            readings
                .rows
                .absorb(self.drift_cpu_mode(model, &projected, dt, output, selected, true)?);
            crate::distance_constraints::refresh_readings(scene, output, readings)?;
            return Ok(Impact::Applied(Box::new(projected)));
        }
        Ok(if cache.stalled() {
            Impact::Stalled
        } else {
            Impact::Absent
        })
    }

    fn step_inner(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<()> {
        self.step_inner_seeded(
            model,
            state_in,
            control,
            contacts,
            dt,
            state_out,
            &mut crate::joint_mass::MassSeed::new(model),
            false,
        )
    }

    fn step_inner_seeded<'m>(
        &mut self,
        model: &'m Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
        mass_seed: &mut crate::joint_mass::MassSeed<'m>,
        defer_constraints: bool,
    ) -> Result<()> {
        self.contact_forces.clear();
        if self.is_gpu() {
            self.require_gpu_integration(model)?;
        }
        #[cfg(feature = "gpu")]
        if self.is_gpu() {
            self.checks.motors(control)?;
        }
        match &mut self.backend {
            FeatherstoneBackend::Cpu => {
                cpu_step(
                    self.integrator,
                    &self.symplectic,
                    &mut self.symplectic_stats,
                    &mut self.implicit_stats,
                    model,
                    state_in,
                    control,
                    contacts,
                    dt,
                    state_out,
                    self.stable_motor_feedback,
                    self.rigorous_distance,
                    &mut self.contact_forces,
                    &mut self.substep_efforts,
                    None,
                    mass_seed,
                    defer_constraints,
                    &mut self.row_stats,
                    self.momentum_transport.then_some(&mut self.rk4_trace),
                    self.refine_above,
                    &mut self.refinement,
                )?;
                for reading in &mut self.contact_forces {
                    reading.sample_dt = dt;
                    reading.normal_impulse = reading.normal_force * dt;
                }
                self.joint_efforts.clone_from(&self.substep_efforts);
                Ok(())
            }
            #[cfg(feature = "gpu")]
            FeatherstoneBackend::Gpu(gpu) => {
                let GpuBackend {
                    device,
                    queue,
                    kernel,
                    muscle_kernel,
                } = gpu;
                // Stage 42 v3 — Hill-type muscle pre-pass. Compute
                // the per-joint torque sum from the *current*
                // activation (the caller must have already called
                // [`crate::actuators::update_muscle_activation`] —
                // either the CPU helper that mutates host memory, or
                // the GPU [`crate::kernels::MuscleKernel::
                // dispatch_activation`] entry point — to filter the
                // excitation into activation before stepping). The
                // CPU `cpu_step` makes the same assumption, so we
                // intentionally don't run the filter here.
                let muscle_buf = if let Some(mk) = muscle_kernel {
                    mk.dispatch_torque_sum(device, queue, model, state_in)?;
                    Some(mk.torque_buffer())
                } else {
                    None
                };
                kernel.set_stable_motor_feedback(self.stable_motor_feedback);
                kernel.dispatch(
                    device,
                    queue,
                    model,
                    state_in,
                    control,
                    contacts,
                    dt,
                    self.rigorous_distance,
                    state_out,
                    muscle_buf,
                )
            }
        }
    }
}

/// Build the per-DOF motion subspace (in world frame) for joint `j`.
/// Returns the count of effective DOFs (after lock filtering for D6)
/// and writes columns into `s_cols[0..count]`. Locked DOF indices are
/// recorded as `dof_active[k] = false` so the integrator skips them.
///
/// Conventions:
/// - Revolute: 1 column = (0; axis_world)
/// - Prismatic: 1 column = (axis_world; 0)
/// - Ball: 3 angular columns, joint_world rotation columns ex/ey/ez
/// - Free / Distance: 6 columns = ex/ey/ez (linear) + ex/ey/ez (angular)
///   in the joint-world frame
/// - D6: linear locks and fully locked angular motion have zero columns;
///   partial Euler angular locks retain Cartesian response columns.
/// - Cable (Stage 39E): 2 columns — col 0 = (ez; 0) linear stretch along
///   the joint-world +z (cable axis), col 1 = (0; ex) bend about the
///   joint-world +x (bend axis).
pub(crate) fn build_motion_subspace(
    jt: JointType,
    joint_world: Transform,
    axis_local: Vec3,
    dof_idx: usize,
    limit_lower: &[Real],
    limit_upper: &[Real],
    s_cols: &mut [SpatialVector; MAX_JOINT_DOFS],
    dof_active: &mut [bool; MAX_JOINT_DOFS],
) -> usize {
    for k in 0..MAX_JOINT_DOFS {
        s_cols[k] = SpatialVector::ZERO;
        dof_active[k] = false;
    }
    let r = joint_world.rotation;
    let ex = (r * Vec3::new(1.0, 0.0, 0.0)).normalize_or_zero();
    let ey = (r * Vec3::new(0.0, 1.0, 0.0)).normalize_or_zero();
    let ez = (r * Vec3::new(0.0, 0.0, 1.0)).normalize_or_zero();
    // Every spatial quantity in this solver (body inertia, gravity
    // wrench, external wrench) is referenced at the WORLD ORIGIN, so
    // the joint motion subspace must be too. A unit rotation `ω` about
    // an axis through the joint origin `p` produces, at the world
    // origin, the spatial velocity `(ω × (-p); ω)` — the linear part
    // is the moment-arm term. Omitting it (treating `S` as the twist
    // at a point *on* the axis) makes the solver origin-dependent and
    // wrong for any joint not sitting at the world origin. Pure
    // translations (prismatic / free-linear / cable stretch) carry no
    // moment arm and are left as `(axis; 0)`. Matches the verified
    // CRBA/RNEA `spatial_jacobian_column`.
    let p = joint_world.position;
    let twist = |axis: Vec3| SpatialVector::new(axis.cross(-p), axis);
    let locked = |k| {
        let lo = limit_lower
            .get(dof_idx + k)
            .copied()
            .unwrap_or(Real::NEG_INFINITY);
        let hi = limit_upper
            .get(dof_idx + k)
            .copied()
            .unwrap_or(Real::INFINITY);
        lo.is_finite() && hi.is_finite() && (hi - lo).abs() < 1e-12
    };
    match jt {
        JointType::Revolute => {
            let axis_world = (r * axis_local).normalize_or_zero();
            if !locked(0) {
                s_cols[0] = twist(axis_world);
                dof_active[0] = true;
            }
            1
        }
        JointType::Prismatic => {
            let axis_world = (r * axis_local).normalize_or_zero();
            if !locked(0) {
                s_cols[0] = SpatialVector::new(axis_world, Vec3::ZERO);
                dof_active[0] = true;
            }
            1
        }
        JointType::Ball => {
            let fixed = (0..3).all(locked);
            for (k, axis) in [ex, ey, ez].into_iter().enumerate() {
                if !fixed {
                    s_cols[k] = twist(axis);
                    dof_active[k] = true;
                }
            }
            3
        }
        JointType::Free | JointType::Distance => {
            // 3 linear + 3 angular columns in joint world frame.
            s_cols[0] = SpatialVector::new(ex, Vec3::ZERO);
            s_cols[1] = SpatialVector::new(ey, Vec3::ZERO);
            s_cols[2] = SpatialVector::new(ez, Vec3::ZERO);
            s_cols[3] = twist(ex);
            s_cols[4] = twist(ey);
            s_cols[5] = twist(ez);
            for k in 0..6 {
                dof_active[k] = true;
            }
            6
        }
        JointType::D6 => {
            let angular_locks = (3..6).filter(|&k| locked(k)).count();
            let columns = [
                SpatialVector::new(ex, Vec3::ZERO),
                SpatialVector::new(ey, Vec3::ZERO),
                SpatialVector::new(ez, Vec3::ZERO),
                twist(ex),
                twist(ey),
                twist(ez),
            ];
            for k in 0..6 {
                let lo = limit_lower.get(dof_idx + k).copied().unwrap_or(Real::NAN);
                let hi = limit_upper.get(dof_idx + k).copied().unwrap_or(Real::NAN);
                let locked = lo.is_finite()
                    && hi.is_finite()
                    && (hi - lo).abs() < 1e-12
                    && (k < 3 || angular_locks == 3);
                if locked {
                    s_cols[k] = SpatialVector::ZERO;
                    dof_active[k] = false;
                } else {
                    s_cols[k] = columns[k];
                    dof_active[k] = true;
                }
            }
            6
        }
        JointType::Cable => {
            // Stage 39E — 2-column motion subspace:
            //   col 0: linear stretch along joint-world +z (cable axis)
            //   col 1: bend rotation about joint-world +x (bend axis)
            // Both axes are joint-frame canonical (deterministic) — the
            // child body inherits whatever rotation `joint_x_p` applies
            // when laying out the cable in the parent's body frame.
            s_cols[0] = SpatialVector::new(ez, Vec3::ZERO);
            s_cols[1] = twist(ex);
            dof_active[0] = true;
            dof_active[1] = true;
            2
        }
        JointType::Fixed => 0,
    }
}

/// One Featherstone substep with `integrator`. `mass_seed` brings matrices recorded
/// at `state_in` and takes back every matrix the step used there.
#[allow(clippy::too_many_arguments)]
fn cpu_step<'m>(
    integrator: Integrator,
    symplectic: &SymplecticSettings,
    symplectic_stats: &mut SymplecticStats,
    implicit_stats: &mut ImplicitStats,
    model: &'m Model,
    state_in: &State,
    control: &Control,
    contacts: &Contacts,
    dt: Real,
    state_out: &mut State,
    stable_motor_feedback: bool,
    rigorous_distance: bool,
    contact_forces: &mut Vec<crate::penalty_contact::ContactForce>,
    efforts: &mut Vec<JointEffort>,
    activation: Option<&activation::ActiveSet>,
    mass_seed: &mut crate::joint_mass::MassSeed<'m>,
    defer_constraints: bool,
    row_stats: &mut crate::rigid_rows::RowSolveStats,
    recorded: Option<&mut StagedTrace>,
    refine_above: Option<Real>,
    refinement: &mut Refinement,
) -> Result<()> {
    refinement.records.clear();
    if refine_above.is_some_and(|rate| !rate.is_finite() || rate <= 0.0) {
        return Err(Error::Solver(
            "refine_above must be positive and finite".into(),
        ));
    }
    match integrator {
        Integrator::Euler | Integrator::ImplicitGyroscopic => cpu_euler_step(
            model,
            state_in,
            control,
            contacts,
            dt,
            state_out,
            stable_motor_feedback,
            rigorous_distance,
            contact_forces,
            efforts,
            activation,
            mass_seed,
            defer_constraints,
            row_stats,
            (integrator == Integrator::ImplicitGyroscopic).then_some((implicit_stats, recorded)),
            refine_above
                .filter(|_| model.body_medium.is_empty())
                .filter(|_| integrator == Integrator::Euler)
                .map(|rate| (rate, refinement)),
        ),
        Integrator::Rk4 => rk4::step(
            &rk4::Stages {
                model,
                control,
                contacts,
                dt,
                stable_motor_feedback,
                rigorous_distance,
                activation,
                defer_constraints,
            },
            state_in,
            state_out,
            contact_forces,
            efforts,
            mass_seed,
            recorded,
        ),
        Integrator::SymplecticEuler => symplectic::step(
            &rk4::Stages {
                model,
                control,
                contacts,
                dt,
                stable_motor_feedback,
                rigorous_distance,
                activation,
                defer_constraints,
            },
            symplectic,
            symplectic_stats,
            state_in,
            state_out,
            contact_forces,
            efforts,
            mass_seed,
        ),
    }
}

/// One semi-implicit Euler substep. `implicit`, when given, solves the
/// velocity-product bias implicitly, counts the solves, and records into its
/// trace the bias-free stage at zero rates and the rates the solve ends at.
/// `refine`, when given, refines the articulations it finds too fast above its
/// rate and records them.
#[allow(clippy::too_many_arguments)]
fn cpu_euler_step<'m>(
    model: &'m Model,
    state_in: &State,
    control: &Control,
    contacts: &Contacts,
    dt: Real,
    state_out: &mut State,
    stable_motor_feedback: bool,
    rigorous_distance: bool,
    contact_forces: &mut Vec<crate::penalty_contact::ContactForce>,
    efforts: &mut Vec<JointEffort>,
    activation: Option<&activation::ActiveSet>,
    mass_seed: &mut crate::joint_mass::MassSeed<'m>,
    defer_constraints: bool,
    row_stats: &mut crate::rigid_rows::RowSolveStats,
    implicit: Option<(&mut ImplicitStats, Option<&mut StagedTrace>)>,
    refine: Option<(Real, &mut Refinement)>,
) -> Result<()> {
    efforts.clear();
    efforts.resize(model.joint_dof_total, JointEffort::default());
    if model.articulation_count <= 1 {
        cpu_step_inner::<false>(
            model,
            state_in,
            control,
            contacts,
            dt,
            state_out,
            stable_motor_feedback,
            rigorous_distance,
            contact_forces,
            efforts,
            activation,
            mass_seed,
            defer_constraints,
            row_stats,
            implicit,
            refine,
        )
    } else {
        cpu_step_inner::<true>(
            model,
            state_in,
            control,
            contacts,
            dt,
            state_out,
            stable_motor_feedback,
            rigorous_distance,
            contact_forces,
            efforts,
            activation,
            mass_seed,
            defer_constraints,
            row_stats,
            implicit,
            refine,
        )
    }
}

fn cpu_step_inner<'m, const LOCAL: bool>(
    model: &'m Model,
    state_in: &State,
    control: &Control,
    contacts: &Contacts,
    dt: Real,
    state_out: &mut State,
    stable_motor_feedback: bool,
    rigorous_distance: bool,
    contact_forces: &mut Vec<crate::penalty_contact::ContactForce>,
    efforts: &mut [JointEffort],
    activation: Option<&activation::ActiveSet>,
    mass_seed: &mut crate::joint_mass::MassSeed<'m>,
    defer_constraints: bool,
    row_stats: &mut crate::rigid_rows::RowSolveStats,
    mut implicit: Option<(&mut ImplicitStats, Option<&mut StagedTrace>)>,
    refine: Option<(Real, &mut Refinement)>,
) -> Result<()> {
    let setup_span = tracing::debug_span!("aba_setup").entered();
    if let Some((_, Some(trace))) = implicit.as_mut() {
        trace.stages.clear();
        trace.rates.clear();
    }
    if model.joint_count == 0 {
        state_out.copy_host_from(state_in)?;
        for (i, &flags) in model.body_flags.host()?.iter().enumerate() {
            if flags & BodyFlags::FIXED != 0 {
                state_out.body_qd.host_mut()?[i] = SpatialVector::ZERO;
            }
        }
        drift_kinematic(model, state_in, dt, state_out)?;
        return Ok(());
    }

    // Snapshot input + run FK so `state_out.body_q` reflects the
    // input poses (we'll integrate q,qd below and re-FK at the end).
    let mut q_in = state_in.joint_q.host()?.to_vec();
    let mut qd_in = state_in.joint_qd.host()?.to_vec();

    let active_joints = activation.map(|active| active.joints.as_slice());
    apply_joint_equalities(model, &mut q_in, &mut qd_in, active_joints)?;
    state_out.joint_q.host_mut()?.copy_from_slice(&q_in);
    state_out.joint_qd.host_mut()?.copy_from_slice(&qd_in);
    state_out
        .body_q
        .host_mut()?
        .copy_from_slice(state_in.body_q.host()?);
    state_out
        .body_qd
        .host_mut()?
        .copy_from_slice(state_in.body_qd.host()?);
    eval_fk(model, state_out)?;
    eval_body_velocities(model, state_out)?;

    let seed = std::mem::replace(mass_seed, crate::joint_mass::MassSeed::new(model));
    let mut joint_mass = crate::joint_mass::JointMass::with_seed(model, state_out, Some(seed))?;
    let active_articulations = activation.map(|active| active.articulations.as_slice());
    let parts = if LOCAL {
        articulation_parts(model, active_articulations)?
    } else {
        Vec::new()
    };
    let mut masses: Vec<_> = parts
        .iter()
        .map(|part| joint_mass.split_off(part.clone()))
        .collect();
    let motor_inertias = if parts.is_empty() {
        effective_drive_inertias(
            model,
            control,
            stable_motor_feedback,
            &mut joint_mass,
            active_articulations,
        )?
    } else {
        let solved = molla_geometry::parallel::map_parts(
            parts.iter().cloned().zip(masses.drain(..)).collect(),
            |(part, mut mass)| {
                let mut inertias = vec![1.0; model.joint_dof_total];
                let solved = drive_inertias_of(
                    model,
                    control,
                    stable_motor_feedback,
                    &mut mass,
                    active_articulations,
                    part,
                    &mut inertias,
                );
                (mass, solved.map(|()| inertias))
            },
        );
        let mut motor_inertias = vec![1.0; model.joint_dof_total];
        for (part, (mass, solved)) in parts.iter().zip(solved) {
            let (dofs, _) = part_spans(model, part)?;
            motor_inertias[dofs.clone()].copy_from_slice(&solved?[dofs]);
            masses.push(mass);
        }
        motor_inertias
    };

    let joint_type = model.joint_type.host()?;
    let joint_parent = model.joint_parent.host()?;
    let joint_child = model.joint_child.host()?;
    let joint_axis = model.joint_axis.host()?;
    let joint_coord_offset = model.joint_coord_offset.host()?;
    let joint_dof_offset = model.joint_dof_offset.host()?;
    let joint_enabled = model.joint_enabled.host()?;
    let art_start = model.articulation_start.host()?;
    let art_count = model.articulation_count.max(1);

    let body_q = state_out.body_q.host()?.to_vec();
    let mut body_f_in = state_in.body_f.host()?.to_vec();
    crate::body_wrenches::add_control(control, &mut body_f_in)?;
    crate::body_wrenches::add_global_damping(model, state_out, dt, &mut body_f_in)?;
    crate::joint_compliance::apply(model, state_out, &motor_inertias, dt, &mut body_f_in)?;
    *contact_forces = crate::penalty_contact::eval_normal_contacts(model, state_out, contacts)?;
    if let Some(active) = activation {
        active.filter_readings(model, contact_forces)?;
        if !active.joints.iter().any(|&selected| selected) {
            active.restore(model, state_in, state_out)?;
            drift_kinematic(model, state_in, dt, state_out)?;
            state_out
                .body_f
                .host_mut()?
                .copy_from_slice(state_in.body_f.host()?);
            return Ok(());
        }
    }
    let body_mass = model.body_mass.host()?;
    let body_flags = model.body_flags.host()?;
    let body_inertia = model.body_inertia.host()?;
    let body_com = model.body_com.host()?;
    let body_world = model.body_world.host()?;
    let gravity = model.gravity.host()?;
    let control_force = control.joint_force.host()?;
    let limit_lower = model.joint_limit_lower.host()?;
    let limit_upper = model.joint_limit_upper.host()?;
    let joint_friction = model.joint_friction.host()?;
    let joint_armature = model.joint_armature.host()?;
    let effort_limit = model.joint_effort_limit.host()?;
    let cable_k_lin = model.joint_cable_stiffness_linear.host()?;
    let cable_k_bend = model.joint_cable_stiffness_bend.host()?;
    let cable_c_lin = model.joint_cable_damping_linear.host()?;
    let cable_c_bend = model.joint_cable_damping_bend.host()?;
    // Stage 42 v2 — Hill-type muscle actuators. CSR maps each joint
    // to the list of muscles attached to it (co-contraction summed at
    // the solver level). `joint_muscle_offsets[j+1] − [j]` is the
    // number of muscles on joint `j`.
    let muscle_f_max = model.muscle_f_max.host()?;
    let muscle_l_opt = model.muscle_l_opt.host()?;
    let muscle_v_max = model.muscle_v_max.host()?;
    let muscle_activation = model.muscle_activation.host()?;
    let muscle_l_tendon_slack = model.muscle_l_tendon_slack.host()?;
    let muscle_tendon_stiffness_ratio = model.muscle_tendon_stiffness_ratio.host()?;
    let muscle_pennation_angle = model.muscle_pennation_angle.host()?;
    let muscle_polarity = model.muscle_polarity.host()?;
    let joint_muscle_offsets = model.joint_muscle_offsets.host()?;
    let joint_muscle_indices = model.joint_muscle_indices.host()?;
    let target_mode = control.joint_target_mode.host()?;
    let target_pos = control.joint_target_pos.host()?;
    let target_vel = control.joint_target_vel.host()?;
    let target_kp = control.joint_target_kp.host()?;
    let target_kd = control.joint_target_kd.host()?;
    let motor_max_force = control.joint_motor_max_force.host()?;
    let motor_models = control.joint_motor_model.host()?;
    let brake_damping = control.joint_damping.host()?;

    let scratch_len = if LOCAL {
        (0..art_count)
            .filter(|&art| activation.is_none_or(|active| active.articulations[art]))
            .map(|art| (art_start[art + 1] - art_start[art]) as usize)
            .max()
            .unwrap_or(0)
    } else {
        model.joint_count
    };
    let implicit_on = implicit.is_some();
    let refine_rate = refine.as_ref().map(|(rate, _)| *rate);
    // Per-DOF rates before and after the implicit solve, when recorded.
    let mut bias_rates: Vec<(Real, Real)> = if matches!(implicit, Some((_, Some(_)))) {
        qd_in.iter().map(|&rate| (rate, rate)).collect()
    } else {
        Vec::new()
    };
    // ── Per-articulation outer loop ─────────────────────────────────
    let step_articulations = |articulations: std::ops::Range<usize>,
                              q_dd: &mut [Real],
                              q_new: &mut [Real],
                              qd_new: &mut [Real],
                              efforts: &mut [JointEffort],
                              joint_mass: &mut crate::joint_mass::JointMass<'_>,
                              bias_rates: &mut [(Real, Real)]|
     -> Result<(
        crate::RowSolveStats,
        ImplicitStats,
        Option<refine::Refiner>,
    )> {
        let mut refiner = refine_rate.map(refine::Refiner::new);
        let mut stats = crate::RowSolveStats::default();
        let mut implicit_stats = ImplicitStats::default();
        let mut implicit_inertia = Vec::new();
        let mut implicit_translation: Vec<Option<(usize, [Vec3; 3])>> = Vec::new();
        let mut v_body = JointScratch::<_, LOCAL>::new(scratch_len, SpatialVector::ZERO);
        let mut c_term = JointScratch::<_, LOCAL>::new(scratch_len, SpatialVector::ZERO);
        let mut i_a = JointScratch::<_, LOCAL>::new(scratch_len, SpatialMatrix6::ZERO);
        let mut p_a = JointScratch::<_, LOCAL>::new(scratch_len, SpatialVector::ZERO);
        let mut s_cols =
            JointScratch::<_, LOCAL>::new(scratch_len, [SpatialVector::ZERO; MAX_JOINT_DOFS]);
        let mut dof_active = JointScratch::<_, LOCAL>::new(scratch_len, [false; MAX_JOINT_DOFS]);
        let mut dof_count = JointScratch::<_, LOCAL>::new(scratch_len, 0usize);
        let mut u_per_dof =
            JointScratch::<_, LOCAL>::new(scratch_len, [SpatialVector::ZERO; MAX_JOINT_DOFS]);
        let mut d_inv_per_dof =
            JointScratch::<_, LOCAL>::new(scratch_len, [0.0_f64; MAX_JOINT_DOFS]);
        let mut u_tau_per_dof =
            JointScratch::<_, LOCAL>::new(scratch_len, [0.0_f64; MAX_JOINT_DOFS]);
        let mut l_chol_per_joint =
            JointScratch::<_, LOCAL>::new(scratch_len, [0.0_f64; MAX_JOINT_DOFS * MAX_JOINT_DOFS]);
        let mut a_body = JointScratch::<_, LOCAL>::new(scratch_len, SpatialVector::ZERO);
        let mut drive_rows = Vec::new();
        for art in articulations {
            if activation.is_some_and(|active| !active.articulations[art]) {
                continue;
            }
            let j_begin = art_start[art] as usize;
            let j_end = art_start[art + 1] as usize;
            if j_begin == j_end {
                continue;
            }
            let spatial_origin = body_q[joint_child[j_begin] as usize].position;
            implicit_inertia.clear();
            implicit_inertia.resize(
                if implicit_on { j_end - j_begin } else { 0 },
                SpatialMatrix6::ZERO,
            );
            implicit_translation.clear();
            implicit_translation.resize(implicit_inertia.len(), None);

            v_body.reset(j_begin, j_end);
            c_term.reset(j_begin, j_end);
            i_a.reset(j_begin, j_end);
            p_a.reset(j_begin, j_end);
            s_cols.reset(j_begin, j_end);
            dof_active.reset(j_begin, j_end);
            dof_count.reset(j_begin, j_end);
            u_per_dof.reset(j_begin, j_end);
            d_inv_per_dof.reset(j_begin, j_end);
            u_tau_per_dof.reset(j_begin, j_end);
            l_chol_per_joint.reset(j_begin, j_end);
            a_body.reset(j_begin, j_end);
            drive_rows.clear();
            let mut root_applied_tau = [0.0; MAX_JOINT_DOFS];

            // ── Pass 1: forward kinematics + body kinematics ─────────────────
            let kinematics_span = tracing::debug_span!("aba_kinematics").entered();
            for j in j_begin..j_end {
                let jt = joint_type_from_u32(joint_type[j]);
                let parent = joint_parent[j];
                let child = joint_child[j] as usize;

                let (mut motion_frame, direction) = model.joint_motion_frame(&body_q, &q_in, j)?;
                motion_frame.position -= spatial_origin;

                // Build motion subspace (per-DOF).
                let dof_idx = joint_dof_offset[j] as usize;
                let mut n_dof = build_motion_subspace(
                    jt,
                    motion_frame,
                    joint_axis[j],
                    dof_idx,
                    limit_lower,
                    limit_upper,
                    &mut s_cols[j],
                    &mut dof_active[j],
                );
                for column in &mut s_cols[j] {
                    *column = column.scale(direction);
                }
                if body_flags[child] & BodyFlags::IMMOVABLE != 0 || joint_enabled[j] == 0 {
                    n_dof = 0;
                    s_cols[j].fill(SpatialVector::ZERO);
                    dof_active[j].fill(false);
                }
                dof_count[j] = n_dof;

                // Joint velocity = sum of S_k · qd_k.
                let mut v_j = SpatialVector::ZERO;
                for k in 0..n_dof {
                    if !dof_active[j][k] {
                        continue;
                    }
                    let qd_k = qd_in.get(dof_idx + k).copied().unwrap_or(0.0);
                    v_j = v_j + s_cols[j][k].scale(qd_k);
                }

                // Parent body's spatial velocity.
                let v_p = if parent < 0 {
                    SpatialVector::ZERO
                } else {
                    let mut v = SpatialVector::ZERO;
                    for k in j_begin..j {
                        if joint_child[k] as usize == parent as usize {
                            v = v_body[k];
                            break;
                        }
                    }
                    v
                };

                let v_i = if body_flags[child] & BodyFlags::FIXED != 0 {
                    SpatialVector::ZERO
                } else if body_flags[child] & BodyFlags::KINEMATIC != 0 {
                    let velocity = state_in.body_qd.host()?[child];
                    let com = body_q[child].position - spatial_origin
                        + body_q[child].rotation * body_com[child];
                    SpatialVector::new(
                        velocity.linear - velocity.angular.cross(com),
                        velocity.angular,
                    )
                } else {
                    v_p + v_j
                };
                v_body[j] = v_i;
                c_term[j] = spatial_cross(v_i, v_j);
                if matches!(jt, JointType::Free | JointType::Distance | JointType::D6) {
                    let translation = motion_frame.rotation
                        * Vec3::new(qd_in[dof_idx], qd_in[dof_idx + 1], qd_in[dof_idx + 2]);
                    c_term[j].linear -= v_j.angular.cross(translation);
                    if implicit_on {
                        implicit_translation[j - j_begin] = Some((
                            dof_idx,
                            [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| motion_frame.rotation * axis),
                        ));
                    }
                }
                if implicit_on && body_flags[child] & (BodyFlags::FIXED | BodyFlags::KINEMATIC) == 0
                {
                    c_term[j] = SpatialVector::ZERO;
                }

                // World-axis spatial inertia about the articulation origin.
                let cw = body_q[child];
                let com_world = cw.position - spatial_origin + cw.rotation * body_com[child];
                let i_local_world = rotate_inertia(cw.rotation, body_inertia[child]);
                let i_s = SpatialMatrix6::from_body(body_mass[child], com_world, i_local_world);

                // Initial articulated inertia and bias.
                // Bias = v ×* (I·v) − f_grav − f_ext, where f_ext is the
                // user-applied wrench at COM (state.body_f, world frame),
                // re-expressed at the articulation origin.
                let world_idx = body_world[child].max(0) as usize;
                let g = gravity[world_idx];
                let f_g_lin = g * body_mass[child];
                let f_g_ang = com_world.cross(f_g_lin);
                let f_grav = SpatialVector::new(f_g_lin, f_g_ang);
                // External wrench at COM: caller fills `body_f[child]` with
                // (force, torque_at_COM) in world frame. Re-express at world
                // articulation origin: linear unchanged, angular gets +r_com × F.
                let ext_com = body_f_in.get(child).copied().unwrap_or(SpatialVector::ZERO);
                let f_ext_lin = ext_com.linear;
                let f_ext_ang = ext_com.angular + com_world.cross(ext_com.linear);
                let f_ext = SpatialVector::new(f_ext_lin, f_ext_ang);
                let bias = if implicit_on
                    && body_flags[child] & (BodyFlags::FIXED | BodyFlags::KINEMATIC) == 0
                {
                    SpatialVector::ZERO
                } else {
                    spatial_cross_dual(v_i, i_s.mul_sv(v_i))
                };
                if implicit_on {
                    implicit_inertia[j - j_begin] = i_s;
                }
                let p_init = bias - f_grav - f_ext;
                i_a[j] = match model.body_medium.get(child) {
                    Some(medium) => {
                        i_s.add(&medium.about_origin(dt, Mat3::from_quat(cw.rotation), com_world))
                    }
                    None => i_s,
                };
                p_a[j] = p_init;
            }
            drop(kinematics_span);

            // ── Pass 2: backward — articulated inertia accumulation ──────────
            let backward_span = tracing::debug_span!("aba_backward").entered();
            for j in (j_begin..j_end).rev() {
                let parent = joint_parent[j];
                let jt = joint_type_from_u32(joint_type[j]);
                let enabled = joint_enabled.get(j).copied().unwrap_or(1) != 0;
                let n_dof = dof_count[j];
                let supported = enabled && !matches!(jt, JointType::Fixed);

                let dof_idx = joint_dof_offset[j] as usize;
                let coord_idx = joint_coord_offset[j] as usize;

                if supported && n_dof > 0 {
                    let angular_bounds = if jt == JointType::D6 {
                        let records = model.joint_compliance.host()?;
                        let bound = |axis: usize, upper: bool| {
                            let dof = dof_idx + 3 + axis;
                            if let Some(c) = records.get(dof).filter(|c| c.enabled != 0) {
                                if upper { c.upper } else { c.lower }
                            } else if upper {
                                limit_upper[dof]
                            } else {
                                limit_lower[dof]
                            }
                        };
                        Some((
                            Vec3::from_array(std::array::from_fn(|k| bound(k, false))),
                            Vec3::from_array(std::array::from_fn(|k| bound(k, true))),
                        ))
                    } else {
                        None
                    };
                    // Compute per-DOF generalised force `u_tau_k = tau_k − S_k^T · p_a[j]`
                    // from drives + friction + effort first; this is
                    // independent of the deflation strategy below.
                    for k in 0..n_dof {
                        if !dof_active[j][k] {
                            u_tau_per_dof[j][k] = 0.0;
                            continue;
                        }
                        let s_k = s_cols[j][k];
                        let dof_g = dof_idx + k;
                        let qd_now = qd_in.get(dof_g).copied().unwrap_or(0.0);
                        let q_now = motor_coordinate(jt, &q_in[coord_idx..], k, angular_bounds);
                        let mode =
                            JointTargetMode::from_u32(target_mode.get(dof_g).copied().unwrap_or(0));
                        let kp = target_kp.get(dof_g).copied().unwrap_or(0.0);
                        let kd = target_kd.get(dof_g).copied().unwrap_or(0.0);
                        let pos_t = target_pos.get(dof_g).copied().unwrap_or(0.0);
                        let vel_t = target_vel.get(dof_g).copied().unwrap_or(0.0);
                        let drive = match mode {
                            JointTargetMode::None => 0.0,
                            JointTargetMode::Position => kp * (pos_t - q_now) - kd * qd_now,
                            JointTargetMode::Velocity => kd * (vel_t - qd_now),
                            JointTargetMode::PositionVelocity => {
                                kp * (pos_t - q_now) + kd * (vel_t - qd_now)
                            }
                            JointTargetMode::Effort => pos_t,
                        };
                        let acceleration_model = motor_models.get(dof_g) == Some(&1);
                        let feedback = (1..=3).contains(&(mode as u32));
                        // Stable feedback drives and brakes act in the joint solve;
                        // the rest is explicit and part of the load it sees.
                        let implicit = stable_motor_feedback && feedback;
                        let scale = if feedback && acceleration_model {
                            motor_inertias[dof_g]
                        } else {
                            1.0
                        };
                        let cap = motor_max_force
                            .get(dof_g)
                            .copied()
                            .unwrap_or(Real::INFINITY);
                        let damping = brake_damping.get(dof_g).copied().unwrap_or(0.0);
                        let drive_torque = if implicit {
                            0.0
                        } else {
                            clamp_or_passthrough(drive * scale, cap)
                        };
                        efforts[dof_g] = JointEffort {
                            drive: drive_torque,
                            ..JointEffort::default()
                        };
                        let mu = joint_friction.get(dof_g).copied().unwrap_or(0.0);
                        let friction_torque = -mu * qd_now;
                        // Stage 39E — CABLE per-DoF spring + damper. Only applied
                        // when joint type is CABLE (the buffers are zero for
                        // every other type).
                        let cable_torque = if matches!(jt, JointType::Cable) {
                            let (k_stiff, c_damp) = if k == 0 {
                                (
                                    cable_k_lin.get(j).copied().unwrap_or(0.0),
                                    cable_c_lin.get(j).copied().unwrap_or(0.0),
                                )
                            } else {
                                (
                                    cable_k_bend.get(j).copied().unwrap_or(0.0),
                                    cable_c_bend.get(j).copied().unwrap_or(0.0),
                                )
                            };
                            -k_stiff * q_now - c_damp * qd_now
                        } else {
                            0.0
                        };
                        // Stage 42 v2 — Hill-type muscle actuators. Sum over
                        // every muscle attached to this joint via the CSR
                        // (`joint_muscle_offsets[j] .. [j+1]`). Only the
                        // linear stretch DoF (k == 0) is driven; muscles on
                        // CABLE bend would need oblique-fibre pennation we
                        // don't model yet.
                        let muscle_torque =
                            if matches!(jt, JointType::Cable)
                                && k == 0
                                && j + 1 < joint_muscle_offsets.len()
                            {
                                let lo = joint_muscle_offsets[j] as usize;
                                let hi = joint_muscle_offsets[j + 1] as usize;
                                let mut sum: Real = 0.0;
                                for slot in lo..hi {
                                    let m_id =
                                        joint_muscle_indices.get(slot).copied().unwrap_or(u32::MAX)
                                            as usize;
                                    if m_id == usize::MAX {
                                        continue;
                                    }
                                    let m = crate::actuators::Muscle {
                                joint: crate::core::JointId::from_index(j),
                                config: crate::actuators::MuscleConfig {
                                    f_max: muscle_f_max.get(m_id).copied().unwrap_or(0.0),
                                    l_opt: muscle_l_opt.get(m_id).copied().unwrap_or(1.0),
                                    v_max: muscle_v_max.get(m_id).copied().unwrap_or(1.0),
                                    activation: muscle_activation.get(m_id).copied().unwrap_or(0.0),
                                    excitation: 0.0,
                                    tau_activation: crate::actuators::DEFAULT_TAU_ACTIVATION,
                                    l_tendon_slack: muscle_l_tendon_slack
                                        .get(m_id)
                                        .copied()
                                        .unwrap_or(0.0),
                                    tendon_stiffness_ratio: muscle_tendon_stiffness_ratio
                                        .get(m_id)
                                        .copied()
                                        .unwrap_or(
                                            crate::actuators::DEFAULT_TENDON_STIFFNESS_RATIO,
                                        ),
                                    pennation_angle: muscle_pennation_angle
                                        .get(m_id)
                                        .copied()
                                        .unwrap_or(0.0),
                                    polarity: muscle_polarity.get(m_id).copied().unwrap_or(1.0),
                                },
                            };
                                    // Sign convention: each muscle's `Muscle::torque`
                                    // already applies its own `polarity`. Agonists
                                    // pull q_l negative, antagonists pull it
                                    // positive; balanced pairs cancel.
                                    sum += m.torque(q_now, qd_now);
                                }
                                sum
                            } else {
                                0.0
                            };
                        let tau_raw = control_force.get(dof_g).copied().unwrap_or(0.0)
                            + drive_torque
                            + friction_torque
                            + cable_torque
                            + muscle_torque;
                        let effort = effort_limit.get(dof_g).copied().unwrap_or(Real::NAN);
                        let tau_app = clamp_or_passthrough(tau_raw, effort);
                        // Joint solve rows keep the total inside the effort limit.
                        let room = if effort.is_finite() {
                            [-effort - tau_app, effort - tau_app]
                        } else {
                            [Real::NEG_INFINITY, Real::INFINITY]
                        };
                        let locked = limit_lower
                            .get(dof_g)
                            .zip(limit_upper.get(dof_g))
                            .is_some_and(|(lo, hi)| (hi - lo).abs() < 1e-12);
                        if implicit
                            && !locked
                            && let Some(row) = crate::joint_drives::DriveRow::drive(
                                dof_g,
                                mode,
                                q_now,
                                [kp, kd],
                                [pos_t, vel_t],
                                acceleration_model,
                                [room[0].max(-cap.abs()), room[1].min(cap.abs())],
                                dt,
                            )
                        {
                            drive_rows.push(row);
                        }
                        if damping > 0.0 && !locked {
                            drive_rows.push(crate::joint_drives::DriveRow {
                                dof: dof_g,
                                gain: damping,
                                target: 0.0,
                                acceleration: false,
                                brake: true,
                                bounds: room,
                            });
                        }
                        u_tau_per_dof[j][k] = tau_app - sv_dot(s_k, p_a[j]);
                        if j == j_begin {
                            root_applied_tau[k] = tau_app;
                        }
                    }

                    if n_dof > 1 {
                        // Multi-DOF joint: dense Cholesky on D.
                        //   U_block = I^A · S        (6 × n_dof)
                        //   D       = S^T · U_block  (n_dof × n_dof)
                        //   I^a     = I^A − U · D^{-1} · U^T (6×6, full block-deflate)
                        //   p^a     = p^A + I^a · c + U · (D^{-1} · u_tau)
                        let i_a_j = i_a[j];
                        // Build U = I^A · S and the lower-right active mask.
                        let mut active_idx: [usize; MAX_JOINT_DOFS] = [0; MAX_JOINT_DOFS];
                        let mut n_act: usize = 0;
                        for k in 0..n_dof {
                            if dof_active[j][k] {
                                u_per_dof[j][k] = i_a_j.mul_sv(s_cols[j][k]);
                                active_idx[n_act] = k;
                                n_act += 1;
                            } else {
                                u_per_dof[j][k] = SpatialVector::ZERO;
                            }
                        }

                        if n_act == 0 {
                            if parent >= 0 {
                                let mut parent_joint: Option<usize> = None;
                                for k in j_begin..j {
                                    if joint_child[k] as usize == parent as usize {
                                        parent_joint = Some(k);
                                        break;
                                    }
                                }
                                if let Some(pj) = parent_joint {
                                    i_a[pj] = i_a[pj].add(&i_a_j);
                                    p_a[pj] = p_a[pj] + p_a[j];
                                }
                            }
                            continue;
                        }

                        // Pack n_act × n_act D and n_act-vector u_tau.
                        let mut d_mat = [0.0; MAX_JOINT_DOFS * MAX_JOINT_DOFS];
                        let mut u_tau_packed = [0.0; MAX_JOINT_DOFS];
                        for ai in 0..n_act {
                            let ki = active_idx[ai];
                            let s_ki = s_cols[j][ki];
                            u_tau_packed[ai] = u_tau_per_dof[j][ki];
                            for aj in 0..n_act {
                                let kj = active_idx[aj];
                                let mut d_ij = sv_dot(s_ki, u_per_dof[j][kj]);
                                if ai == aj {
                                    d_ij +=
                                        joint_armature.get(dof_idx + ki).copied().unwrap_or(0.0);
                                }
                                d_mat[ai * n_act + aj] = d_ij;
                            }
                        }

                        // Cholesky factor — fall back to per-DOF rank-1 if D
                        // is not SPD (singular column / locked DOFs).
                        let mut d_chol = d_mat;
                        let chol_ok = dense_chol(&mut d_chol[..n_act * n_act], n_act).is_ok();
                        if !chol_ok {
                            // Degenerate D — fall back to sequential rank-1.
                            apply_rank1_backward(
                                j,
                                n_dof,
                                dof_idx,
                                joint_armature,
                                &mut i_a,
                                &mut p_a,
                                &dof_active,
                                &s_cols,
                                &mut u_per_dof,
                                &mut d_inv_per_dof,
                                &u_tau_per_dof,
                                &c_term,
                                joint_parent,
                                joint_child,
                                j_begin,
                            );
                            continue;
                        }
                        // Stash the Cholesky factor for the forward pass.
                        for r in 0..n_act {
                            for c in 0..n_act {
                                l_chol_per_joint[j][r * MAX_JOINT_DOFS + c] = d_chol[r * n_act + c];
                            }
                        }
                        // Solve D · y = u_tau via the cached Cholesky factor.
                        let d_inv_u_tau = solve_joint_block(&d_chol, &u_tau_packed, n_act);

                        // I^a = I^A − Σ_{i,j} U_i · (D^{-1})_{ij} · U_j^T
                        // Build via the Cholesky factor too: for each column k
                        // of U, solve `D · w_k = U^T_k` and accumulate
                        // `i_a − = Σ_k U_k · w_k^T`. Cheaper expression: form
                        // `W = U · D^{-1}` (6 × n_act); then `i_a = i_a − W · U^T`.
                        // Build I^a directly: I^a = I^A − U_block · D^{-1} · U_block^T
                        // via I^a = I^A − Σ_k U_k · (D^{-1} U^T)_k where the
                        // intermediate is column k of D^{-1} U^T.
                        // Compute cols of D^{-1} U^T: for each spatial component
                        // c in 0..6, pack u_c = (U_0[c], U_1[c], …) and solve.
                        let mut dinv_ut = [[0.0; MAX_JOINT_DOFS]; 6];
                        for cc in 0..6 {
                            let mut rhs = [0.0; MAX_JOINT_DOFS];
                            for ai in 0..n_act {
                                let ki = active_idx[ai];
                                let u_ki = u_per_dof[j][ki];
                                rhs[ai] = sv_component(u_ki, cc);
                            }
                            dinv_ut[cc] = solve_joint_block(&d_chol, &rhs, n_act);
                        }
                        // Now i_a = i_a − Σ_k U_k · row_k(D^{-1} U^T)
                        // row_k(D^{-1} U^T) is a 6-vector: (dinv_ut[0][k], …, dinv_ut[5][k]).
                        let mut i_curr = i_a_j;
                        for ai in 0..n_act {
                            let ki = active_idx[ai];
                            let u_ki = u_per_dof[j][ki];
                            let row = SpatialVector::new(
                                Vec3::new(dinv_ut[0][ai], dinv_ut[1][ai], dinv_ut[2][ai]),
                                Vec3::new(dinv_ut[3][ai], dinv_ut[4][ai], dinv_ut[5][ai]),
                            );
                            let outer = SpatialMatrix6::outer(u_ki, row);
                            i_curr = i_curr.sub(&outer);
                        }

                        // p^a = p^A + I^a · c + Σ_k U_k · (D^{-1} u_tau)_k
                        let mut p_articulated = p_a[j] + i_curr.mul_sv(c_term[j]);
                        for ai in 0..n_act {
                            let ki = active_idx[ai];
                            p_articulated = p_articulated + u_per_dof[j][ki].scale(d_inv_u_tau[ai]);
                        }

                        if parent >= 0 {
                            let mut parent_joint: Option<usize> = None;
                            for k in j_begin..j {
                                if joint_child[k] as usize == parent as usize {
                                    parent_joint = Some(k);
                                    break;
                                }
                            }
                            if let Some(pj) = parent_joint {
                                i_a[pj] = i_a[pj].add(&i_curr);
                                p_a[pj] = p_a[pj] + p_articulated;
                            }
                        }
                    } else {
                        // Single-DOF joint: scalar rank-1 deflation.
                        apply_rank1_backward(
                            j,
                            n_dof,
                            dof_idx,
                            joint_armature,
                            &mut i_a,
                            &mut p_a,
                            &dof_active,
                            &s_cols,
                            &mut u_per_dof,
                            &mut d_inv_per_dof,
                            &u_tau_per_dof,
                            &c_term,
                            joint_parent,
                            joint_child,
                            j_begin,
                        );
                    }
                } else if parent >= 0
                    && body_flags[joint_child[j] as usize] & BodyFlags::IMMOVABLE == 0
                    && let Some(pj) = (j_begin..j).find(|&k| joint_child[k] == parent)
                {
                    i_a[pj] = i_a[pj].add(&i_a[j]);
                    p_a[pj] = p_a[pj] + p_a[j] + i_a[j].mul_sv(c_term[j]);
                }
            }

            drop(backward_span);
            // ── Pass 3: forward — solve for joint accelerations ──────────────
            let acceleration_span = tracing::debug_span!("aba_accelerations").entered();
            for j in j_begin..j_end {
                let parent = joint_parent[j];
                let jt = joint_type_from_u32(joint_type[j]);
                let enabled = joint_enabled.get(j).copied().unwrap_or(1) != 0;
                let n_dof = dof_count[j];
                let supported = enabled && !matches!(jt, JointType::Fixed);

                if body_flags[joint_child[j] as usize] & BodyFlags::IMMOVABLE != 0 {
                    let child = joint_child[j] as usize;
                    if body_flags[child] & BodyFlags::FIXED == 0 {
                        let velocity = state_in.body_qd.host()?[child];
                        let prescribed = model.body_kinematic_acceleration.host()?[child];
                        let center = body_q[child].position - spatial_origin
                            + body_q[child].rotation * body_com[child];
                        a_body[j] = SpatialVector::new(
                            prescribed.linear
                                - prescribed.angular.cross(center)
                                - velocity.angular.cross(velocity.linear),
                            prescribed.angular,
                        );
                    }
                    continue;
                }

                let a_p = if parent < 0 {
                    SpatialVector::ZERO
                } else {
                    let mut a = SpatialVector::ZERO;
                    for k in j_begin..j {
                        if joint_child[k] as usize == parent as usize {
                            a = a_body[k];
                            break;
                        }
                    }
                    a
                };

                let a_bias = a_p + c_term[j];
                if supported && n_dof > 0 {
                    let dof_idx = joint_dof_offset[j] as usize;
                    let mut s_qdd = SpatialVector::ZERO;

                    if n_dof > 1 {
                        // Build active list + RHS vector `r_k = u_tau_k − U_k^T · a_p`.
                        let mut active_idx: [usize; MAX_JOINT_DOFS] = [0; MAX_JOINT_DOFS];
                        let mut n_act: usize = 0;
                        for k in 0..n_dof {
                            if dof_active[j][k] {
                                active_idx[n_act] = k;
                                n_act += 1;
                            }
                        }
                        if n_act > 0 {
                            let mut rhs = [0.0; MAX_JOINT_DOFS];
                            for ai in 0..n_act {
                                let ki = active_idx[ai];
                                rhs[ai] = u_tau_per_dof[j][ki] - sv_dot(u_per_dof[j][ki], a_bias);
                            }
                            // Re-pack the cached Cholesky factor into a flat n_act×n_act.
                            let mut l_packed = [0.0; MAX_JOINT_DOFS * MAX_JOINT_DOFS];
                            for r in 0..n_act {
                                for c in 0..n_act {
                                    l_packed[r * n_act + c] =
                                        l_chol_per_joint[j][r * MAX_JOINT_DOFS + c];
                                }
                            }
                            // Solve D · q̈ = rhs via the stored Cholesky.
                            // If Cholesky was zeroed (degenerate fallback path),
                            // l_packed.diag is zero → forward_sub guards via 1/L_ii.
                            let degenerate =
                                (0..n_act).any(|i| l_packed[i * n_act + i].abs() < 1e-30);
                            if degenerate {
                                // Fall back to the sequential rank-1 result.
                                for k in 0..n_dof {
                                    if !dof_active[j][k] {
                                        continue;
                                    }
                                    let q_dd_k = (u_tau_per_dof[j][k]
                                        - sv_dot(u_per_dof[j][k], a_bias))
                                        * d_inv_per_dof[j][k];
                                    q_dd[dof_idx + k] = q_dd_k;
                                    s_qdd = s_qdd + s_cols[j][k].scale(q_dd_k);
                                }
                            } else {
                                let q_dd_active = solve_joint_block(&l_packed, &rhs, n_act);
                                for ai in 0..n_act {
                                    let ki = active_idx[ai];
                                    let q_dd_k = q_dd_active[ai];
                                    q_dd[dof_idx + ki] = q_dd_k;
                                    s_qdd = s_qdd + s_cols[j][ki].scale(q_dd_k);
                                }
                            }
                        }
                    } else {
                        for k in 0..n_dof {
                            if !dof_active[j][k] {
                                continue;
                            }
                            let q_dd_k = (u_tau_per_dof[j][k] - sv_dot(u_per_dof[j][k], a_bias))
                                * d_inv_per_dof[j][k];
                            q_dd[dof_idx + k] = q_dd_k;
                            s_qdd = s_qdd + s_cols[j][k].scale(q_dd_k);
                        }
                    }
                    a_body[j] = a_bias + s_qdd;
                } else {
                    a_body[j] = a_bias;
                }
            }

            if implicit_on {
                let first = joint_dof_offset[j_begin] as usize;
                let last = joint_dof_offset[j_end] as usize;
                let joints: Vec<gyroscopic::Joint> = (j_begin..j_end)
                    .map(|j| {
                        let child = joint_child[j] as usize;
                        let parent = joint_parent[j];
                        let prescribed = if body_flags[child] & BodyFlags::FIXED != 0 {
                            Some(SpatialVector::ZERO)
                        } else if body_flags[child] & BodyFlags::KINEMATIC != 0 {
                            Some(v_body[j])
                        } else {
                            None
                        };
                        let dof_idx = joint_dof_offset[j] as usize;
                        gyroscopic::Joint {
                            parent: (j_begin..j)
                                .rev()
                                .find(|&k| {
                                    parent >= 0 && joint_child[k] as usize == parent as usize
                                })
                                .map(|k| k - j_begin),
                            axes: (0..dof_count[j])
                                .filter(|&k| prescribed.is_none() && dof_active[j][k])
                                .map(|k| (dof_idx + k - first, s_cols[j][k]))
                                .collect(),
                            translation: implicit_translation[j - j_begin]
                                .map(|(dof, axes)| (dof - first, axes)),
                            inertia: implicit_inertia[j - j_begin],
                            prescribed,
                        }
                    })
                    .collect();
                let start: Vec<Real> = (first..last).map(|i| qd_in[i] + dt * q_dd[i]).collect();
                let mut end = None;
                if !gyroscopic::negligible(&joints, &start, &mut implicit_stats) {
                    let mass = joint_mass.matrix(art)?;
                    if mass.len() == start.len() * start.len() {
                        let rates = gyroscopic::implicit_rates(
                            &joints,
                            mass,
                            &start,
                            dt,
                            &mut implicit_stats,
                        );
                        for (i, &rate) in rates.iter().enumerate() {
                            q_dd[first + i] = (rate - qd_in[first + i]) / dt;
                        }
                        end = Some(rates);
                    }
                }
                if !bias_rates.is_empty() {
                    for (i, &rate) in start.iter().enumerate() {
                        bias_rates[first + i] = (rate, end.as_ref().map_or(rate, |end| end[i]));
                    }
                }
            }

            drop(acceleration_span);
            let limits_span = tracing::debug_span!("aba_constraints").entered();
            let mut singular = false;
            if j_end == j_begin + 1
                && let Some(acceleration) = singular_root::acceleration(
                    model,
                    state_out,
                    art,
                    j_begin,
                    &root_applied_tau,
                    &body_f_in,
                    joint_mass,
                )?
            {
                let first = joint_dof_offset[j_begin] as usize;
                q_dd[first..first + acceleration.len()].copy_from_slice(&acceleration);
                singular = true;
            }

            crate::joint_drives::solve(
                model,
                state_out,
                art,
                &drive_rows,
                q_dd,
                efforts,
                dt,
                joint_mass,
            )?;
            if let Some(refiner) = refiner.as_mut().filter(|_| !singular) {
                let pass = refine::Pass {
                    model,
                    joints: j_begin..j_end,
                    poses: &body_q,
                    origin: spatial_origin,
                    axes: &s_cols,
                    active: &dof_active,
                    counts: &dof_count,
                    velocities: &v_body,
                    products: &c_term,
                };
                if refiner.trips(&pass, &qd_in, q_dd, dt)?
                    && refiner.refine(
                        model,
                        state_out,
                        art,
                        j_begin..j_end,
                        &body_f_in,
                        contact_forces,
                        &q_in,
                        &qd_in,
                        q_dd,
                        dt,
                        q_new,
                        qd_new,
                    )?
                {
                    stats.absorb(refiner.stop(
                        model,
                        j_begin..j_end,
                        dt,
                        !defer_constraints,
                        rigorous_distance,
                        q_new,
                        qd_new,
                    )?);
                    continue;
                }
            }
            if !defer_constraints {
                stats.absorb(crate::joint_limits::react_scalar_stops(
                    model,
                    state_out,
                    art,
                    q_dd,
                    dt,
                    rigorous_distance,
                    joint_mass,
                )?);
            }

            // ── Integrate q, q̇ for joints in this articulation ──────────────
            drop(limits_span);
            let integration_span = tracing::debug_span!("aba_integration").entered();
            integration::integrate(
                model,
                j_begin..j_end,
                &q_in,
                &qd_in,
                q_dd,
                dt,
                rigorous_distance,
                defer_constraints
                    || crate::joint_limits::has_mixed_stops(
                        model,
                        j_begin..j_end,
                        rigorous_distance,
                    )?,
                true,
                q_new,
                qd_new,
            )?;
            drop(integration_span);
        } // end per-articulation outer loop
        Ok((stats, implicit_stats, refiner))
    };
    let mut q_new: Vec<Real> = q_in.clone();
    let mut qd_new: Vec<Real> = qd_in.clone();
    let mut q_dd = vec![0.0_f64; model.joint_dof_total];
    drop(setup_span);
    let mut implicit_total = ImplicitStats::default();
    let mut refinement = refine.map(|(_, refinement)| refinement);
    let mut keep_refined = |part: Option<refine::Refiner>| {
        if let (Some(total), Some(part)) = (&mut refinement, part) {
            total.stats.absorb(part.stats);
            total.records.extend(part.records);
        }
    };
    if parts.is_empty() {
        let (rows, implicit_part, refined_part) = step_articulations(
            0..art_count,
            &mut q_dd,
            &mut q_new,
            &mut qd_new,
            efforts,
            &mut joint_mass,
            &mut bias_rates,
        )?;
        row_stats.absorb(rows);
        implicit_total.absorb(implicit_part);
        keep_refined(refined_part);
    } else {
        let stepped = molla_geometry::parallel::map_parts(
            parts.iter().cloned().zip(masses.drain(..)).collect(),
            |(part, mut mass)| {
                let mut q_dd = q_dd.clone();
                let mut q_new = q_new.clone();
                let mut qd_new = qd_new.clone();
                let mut efforts = efforts.to_vec();
                let mut bias_rates = bias_rates.clone();
                let stepped = step_articulations(
                    part,
                    &mut q_dd,
                    &mut q_new,
                    &mut qd_new,
                    &mut efforts,
                    &mut mass,
                    &mut bias_rates,
                );
                (
                    mass,
                    stepped.map(|stats| (q_dd, q_new, qd_new, efforts, bias_rates, stats)),
                )
            },
        );
        for (part, (mass, stepped)) in parts.iter().zip(stepped) {
            let (
                part_q_dd,
                part_q_new,
                part_qd_new,
                part_efforts,
                part_bias_rates,
                (rows, implicit_part, refined_part),
            ) = stepped?;
            row_stats.absorb(rows);
            implicit_total.absorb(implicit_part);
            keep_refined(refined_part);
            let (dofs, coords) = part_spans(model, part)?;
            if !bias_rates.is_empty() {
                bias_rates[dofs.clone()].copy_from_slice(&part_bias_rates[dofs.clone()]);
            }
            q_dd[dofs.clone()].copy_from_slice(&part_q_dd[dofs.clone()]);
            qd_new[dofs.clone()].copy_from_slice(&part_qd_new[dofs.clone()]);
            efforts[dofs.clone()].copy_from_slice(&part_efforts[dofs]);
            q_new[coords.clone()].copy_from_slice(&part_q_new[coords]);
            joint_mass.absorb(mass);
        }
    }
    if let Some((stats, recorded)) = implicit {
        stats.absorb(implicit_total);
        // The bias-free stage at zero rates and the rates the solve ends at.
        if let Some(trace) = recorded {
            trace.stages.push(rk4::Stage {
                q: q_in.clone(),
                qd: vec![0.0; qd_in.len()],
                acceleration: bias_rates
                    .iter()
                    .zip(&qd_in)
                    .map(|(&(start, _), &rate)| (start - rate) / dt)
                    .collect(),
                weight: 1.0,
                drift: 1.0,
            });
            trace.rates = bias_rates.iter().map(|&(_, end)| end).collect();
        }
    }
    joint_mass.export(mass_seed)?;

    if !defer_constraints
        && let Some(stats) = crate::contact_friction::apply(
            model,
            state_out,
            &mut qd_new,
            dt,
            contact_forces,
            efforts,
        )?
    {
        row_stats.absorb(stats);
        let corrected = qd_new.clone();
        let mut post_acceleration = vec![0.0; corrected.len()];
        if crate::joint_limits::has_mixed_stops(model, 0..model.joint_count, rigorous_distance)? {
            state_out.joint_qd.host_mut()?.copy_from_slice(&corrected);
            let mut mass = crate::joint_mass::JointMass::new(model, state_out);
            for art in 0..model.articulation_count.max(1) {
                row_stats.absorb(crate::joint_limits::react_scalar_stops(
                    model,
                    state_out,
                    art,
                    &mut post_acceleration,
                    dt,
                    rigorous_distance,
                    &mut mass,
                )?);
            }
        }
        for art in 0..model.articulation_count.max(1) {
            let range = if model.articulation_count == 0 {
                0..model.joint_count
            } else {
                art_start[art] as usize..art_start[art + 1] as usize
            };
            if let Some(record) = refinement.as_ref().and_then(|refined| refined.of(art)) {
                refine::carry(
                    model,
                    state_out,
                    record,
                    range,
                    dt,
                    rigorous_distance,
                    &corrected,
                    &mut q_new,
                    &mut qd_new,
                )?;
                continue;
            }
            let mixed =
                crate::joint_limits::has_mixed_stops(model, range.clone(), rigorous_distance)?;
            integration::integrate(
                model,
                range,
                &q_in,
                &corrected,
                &post_acceleration,
                dt,
                rigorous_distance,
                mixed,
                true,
                &mut q_new,
                &mut qd_new,
            )?;
        }
    }

    let _finalize_span = tracing::debug_span!("aba_finalize").entered();
    apply_joint_equalities(model, &mut q_new, &mut qd_new, active_joints)?;
    state_out.joint_q.host_mut()?.copy_from_slice(&q_new);
    state_out.joint_qd.host_mut()?.copy_from_slice(&qd_new);
    drift_kinematic(model, state_in, dt, state_out)?;
    // A deferred correction integrates the corrected rates and evaluates the poses itself.
    if !defer_constraints {
        eval_fk(model, state_out)?;
        eval_body_velocities(model, state_out)?;
    }

    if let Some(active) = activation {
        active.restore(model, state_in, state_out)?;
    }

    // Propagate input body_f to output so substepping (which swaps
    // state_a / state_b each iteration) sees the same external wrench
    // each substep until the caller overwrites it.
    state_out
        .body_f
        .host_mut()?
        .copy_from_slice(state_in.body_f.host()?);
    Ok(())
}

/// `state` with its joint coordinates advanced `dt` at its own rates and its
/// body poses evaluated there.
pub(crate) fn coast(model: &Model, state: &State, dt: Real) -> Result<State> {
    let mut out = state.clone_host()?;
    let mut q = state.joint_q.host()?.to_vec();
    let mut rates = state.joint_qd.host()?.to_vec();
    integration::integrate(
        model,
        0..model.joint_count,
        state.joint_q.host()?,
        state.joint_qd.host()?,
        &vec![0.; model.joint_dof_total],
        dt,
        false,
        true,
        false,
        &mut q,
        &mut rates,
    )?;
    out.joint_q.host_mut()?.copy_from_slice(&q);
    eval_fk(model, &mut out)?;
    Ok(out)
}

/// Driver-authoritative joint coupling (the driver gets no reaction force):
/// for each enabled `EqualityType::Joint` row in order, `q[driven] = poly(q[driver])`
/// and `qd[driven] = poly'(q[driver]) * qd[driver]`. Rows whose driven joint is
/// inactive in `active_joints` are skipped.
pub(crate) fn apply_joint_equalities(
    model: &Model,
    q: &mut [Real],
    qd: &mut [Real],
    active_joints: Option<&[bool]>,
) -> Result<()> {
    if model.equality_count == 0 {
        return Ok(());
    }
    let count = model.equality_count;
    let kinds = model.equality_type.host()?;
    let enabled = model.equality_enabled.host()?;
    let drivers = model.equality_joint_driver.host()?;
    let driven = model.equality_joint_driven.host()?;
    let coefficients = model.equality_polycoef.host()?;
    if [kinds.len(), enabled.len(), drivers.len(), driven.len()]
        .into_iter()
        .any(|len| len < count)
        || coefficients.len() < count * 5
    {
        return Err(Error::Solver("joint equality arrays are incomplete".into()));
    }
    let coord_offset = model.joint_coord_offset.host()?;
    let dof_offset = model.joint_dof_offset.host()?;
    for row in 0..count {
        if enabled[row] == 0 || kinds[row] != EqualityType::Joint as u32 {
            continue;
        }
        let (Ok(target), Ok(source)) =
            (usize::try_from(driven[row]), usize::try_from(drivers[row]))
        else {
            continue;
        };
        if target >= model.joint_count || source >= model.joint_count {
            continue;
        }
        if active_joints.is_some_and(|active| !active[target]) {
            continue;
        }
        let c = &coefficients[row * 5..row * 5 + 5];
        let x = q[coord_offset[source] as usize];
        let value = (((c[4] * x + c[3]) * x + c[2]) * x + c[1]) * x + c[0];
        let slope = ((4.0 * c[4] * x + 3.0 * c[3]) * x + 2.0 * c[2]) * x + c[1];
        q[coord_offset[target] as usize] = value;
        qd[dof_offset[target] as usize] = slope * qd[dof_offset[source] as usize];
    }
    Ok(())
}

fn drift_kinematic(model: &Model, input: &State, dt: Real, output: &mut State) -> Result<()> {
    for (body, &flags) in model.body_flags.host()?.iter().enumerate() {
        if flags & BodyFlags::KINEMATIC_DRIVEN == 0 {
            continue;
        }
        let acceleration = model.body_kinematic_acceleration.host()?[body];
        let velocity = input.body_qd.host()?[body];
        let pose = input.body_q.host()?[body];
        let local_com = model.body_com.host()?[body];
        let center = pose.transform_point(local_com)
            + velocity.linear * dt
            + acceleration.linear * (0.5 * dt * dt);
        let rotation =
            (Quat::from_scaled_axis((velocity.angular + acceleration.angular * (0.5 * dt)) * dt)
                * pose.rotation)
                .normalize();
        output.body_q.host_mut()?[body] = Transform {
            position: center - rotation * local_com,
            rotation,
        };
        output.body_qd.host_mut()?[body] = SpatialVector::new(
            velocity.linear + acceleration.linear * dt,
            velocity.angular + acceleration.angular * dt,
        );
    }
    Ok(())
}

fn sv_dot(a: SpatialVector, b: SpatialVector) -> Real {
    a.linear.dot(b.linear) + a.angular.dot(b.angular)
}

/// Index a spatial vector by its 6-dim component index `[lin.x, lin.y,
/// lin.z, ang.x, ang.y, ang.z]`.
#[inline]
fn motor_coordinate(
    kind: JointType,
    q: &[Real],
    axis: usize,
    bounds: Option<(Vec3, Vec3)>,
) -> Real {
    let angular = |offset: usize, axis: usize| {
        let r = Quat::from_xyzw(q[offset], q[offset + 1], q[offset + 2], q[offset + 3]);
        if let Some((lower, upper)) = bounds {
            return crate::joint_angles::geometry(r, lower, upper).angles[axis];
        }
        let (x, y, z) = r.to_euler(glam::EulerRot::XYZ);
        [x, y, z][axis]
    };
    match kind {
        JointType::Revolute | JointType::Prismatic | JointType::Cable => q[axis],
        JointType::Ball => angular(0, axis),
        JointType::Free | JointType::D6 | JointType::Distance if axis < 3 => q[axis],
        JointType::Free | JointType::D6 | JointType::Distance => angular(3, axis - 3),
        JointType::Fixed => 0.0,
    }
}

fn project_angular_limits(
    rotation: Quat,
    mut velocity: Vec3,
    offset: usize,
    lower: &[Real],
    upper: &[Real],
    chart: Option<(Vec3, Vec3)>,
) -> (Quat, Vec3) {
    if (0..3).all(|axis| {
        let lo = lower[offset + axis];
        let hi = upper[offset + axis];
        lo.is_finite() && hi.is_finite() && (hi - lo).abs() < 1e-12
    }) {
        return (
            Quat::from_euler(
                glam::EulerRot::XYZ,
                lower[offset],
                lower[offset + 1],
                lower[offset + 2],
            )
            .normalize(),
            Vec3::ZERO,
        );
    }
    let (chart_lower, chart_upper) = chart.unwrap_or_else(|| {
        (
            Vec3::from_slice(&lower[offset..offset + 3]),
            Vec3::from_slice(&upper[offset..offset + 3]),
        )
    });
    let geometry = crate::joint_angles::geometry(rotation, chart_lower, chart_upper);
    let mut angles = geometry.angles.to_array();
    let mut changed = false;
    for k in 0..3 {
        let (angle, rate) =
            clamp_joint_pos(angles[k], velocity[k], lower[offset + k], upper[offset + k]);
        changed |= angle != angles[k];
        angles[k] = angle;
        velocity[k] = rate;
    }
    let rotation = if changed {
        Quat::from_euler(glam::EulerRot::XYZ, angles[0], angles[1], angles[2]).normalize()
    } else {
        rotation
    };
    (rotation, velocity)
}

/// What one substep's impact correction did.
enum Impact {
    /// No new contact asked for an impact.
    Absent,
    /// The impact applied; holds the poses its position correction reached.
    Applied(Box<State>),
    /// The velocity response did not converge.
    Stalled,
}

/// The poses and rates an integrator other than Euler reached for the
/// articulations in `mask`, and the rates deferred corrections start from.
struct Integrated {
    mask: Vec<bool>,
    q: Vec<Real>,
    qd: Vec<Real>,
    scaled: Vec<Real>,
}

impl Integrated {
    /// Puts back the reached poses and rates of the articulations whose
    /// corrected rates in `output` still equal the scaled ones and whose
    /// reached poses keep their joint limits.
    fn restore(&self, model: &Model, output: &mut State) -> Result<()> {
        let starts = model.articulation_start.host()?;
        let dofs = model.joint_dof_offset.host()?;
        let coords = model.joint_coord_offset.host()?;
        let mut limited = self.q.clone();
        let mut restored = false;
        {
            let rates = output.joint_qd.host()?.to_vec();
            let (mut poses, mut speeds) = (output.joint_q.host()?.to_vec(), rates.clone());
            for art in (0..self.mask.len()).filter(|&art| self.mask[art]) {
                let (first, last) = (starts[art] as usize, starts[art + 1] as usize);
                let span = dofs[first] as usize..dofs[last] as usize;
                let place = coords[first] as usize..coords[last] as usize;
                if rates[span.clone()] != self.scaled[span.clone()] {
                    continue;
                }
                project_into_limits(model, first..last, &mut limited)?;
                if limited[place.clone()] == self.q[place.clone()] {
                    poses[place.clone()].copy_from_slice(&self.q[place]);
                    speeds[span.clone()].copy_from_slice(&self.qd[span]);
                    restored = true;
                }
            }
            if restored {
                output.joint_q.host_mut()?.copy_from_slice(&poses);
                output.joint_qd.host_mut()?.copy_from_slice(&speeds);
            }
        }
        if restored {
            eval_fk(model, output)?;
            eval_body_velocities(model, output)?;
        }
        Ok(())
    }
}

/// Moves the limited coordinates of `joints` in `q` into their limits.
fn project_into_limits(
    model: &Model,
    joints: std::ops::Range<usize>,
    q: &mut [Real],
) -> Result<()> {
    let kinds = model.joint_type.host()?;
    let enabled = model.joint_enabled.host()?;
    let coords = model.joint_coord_offset.host()?;
    let dofs = model.joint_dof_offset.host()?;
    let lower = model.joint_limit_lower.host()?;
    let upper = model.joint_limit_upper.host()?;
    let clamp = |value: Real, dof: usize| value.max(lower[dof]).min(upper[dof]);
    let rotate = |q: &mut [Real], dof: usize| {
        if (dof..dof + 3).any(|k| lower[k].is_finite() || upper[k].is_finite()) {
            let rotation = Quat::from_xyzw(q[0], q[1], q[2], q[3]);
            let (rotation, _) =
                project_angular_limits(rotation, Vec3::ZERO, dof, lower, upper, None);
            q.copy_from_slice(&rotation.to_array());
        }
    };
    for joint in joints.filter(|&joint| enabled[joint] != 0) {
        let (c, d) = (coords[joint] as usize, dofs[joint] as usize);
        match joint_type_from_u32(kinds[joint]) {
            JointType::Revolute | JointType::Prismatic => q[c] = clamp(q[c], d),
            JointType::Ball => rotate(&mut q[c..c + 4], d),
            JointType::D6 => {
                for k in 0..3 {
                    q[c + k] = clamp(q[c + k], d + k);
                }
                rotate(&mut q[c + 3..c + 7], d + 3);
            }
            JointType::Distance => {
                let position = Vec3::from_slice(&q[c..c + 3]);
                let length = position.length();
                let bounded = if upper[d] == 0. { 0. } else { clamp(length, d) };
                if bounded != length && length > 1e-12 {
                    q[c..c + 3].copy_from_slice(&(position * (bounded / length)).to_array());
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Fewest squared articulation DOFs worth splitting a step across the pool.
const MIN_PARALLEL_WEIGHT: usize = 1024;

/// Runs of consecutive articulations, one per pool worker and about equal in
/// squared DOFs of the stepped ones; none when the step is too small to split.
fn articulation_parts(
    model: &Model,
    active: Option<&[bool]>,
) -> Result<Vec<std::ops::Range<usize>>> {
    let forced = forced_parts();
    let threads = forced.unwrap_or_else(molla_geometry::parallel::threads);
    let count = model.articulation_count;
    if threads < 2 || count < 2 {
        return Ok(Vec::new());
    }
    let starts = model.articulation_start.host()?;
    let offsets = model.joint_dof_offset.host()?;
    let weights: Vec<usize> = (0..count)
        .map(|art| {
            let dofs = (offsets[starts[art + 1] as usize] - offsets[starts[art] as usize]) as usize;
            if active.is_some_and(|active| !active[art]) {
                0
            } else {
                dofs * dofs
            }
        })
        .collect();
    let total: usize = weights.iter().sum();
    if forced.is_none()
        && (total < MIN_PARALLEL_WEIGHT || weights.iter().filter(|&&weight| weight > 0).count() < 2)
    {
        return Ok(Vec::new());
    }
    Ok(split_runs(&weights, threads))
}

/// At most `parts` nonempty runs covering `weights` in order, each closing
/// once the runs so far hold their share of the total.
fn split_runs(weights: &[usize], parts: usize) -> Vec<std::ops::Range<usize>> {
    let total: usize = weights.iter().sum();
    let mut runs = Vec::with_capacity(parts);
    let (mut start, mut sum) = (0, 0);
    for (index, weight) in weights.iter().enumerate() {
        sum += weight;
        if runs.len() + 1 < parts && sum * parts >= total * (runs.len() + 1) {
            runs.push(start..index + 1);
            start = index + 1;
        }
    }
    runs.push(start..weights.len());
    runs.retain(|run| !run.is_empty());
    runs
}

#[cfg(test)]
thread_local! {
    /// Parts every step on this thread splits into, whatever its size.
    pub(crate) static FORCED_PARTS: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn forced_parts() -> Option<usize> {
    FORCED_PARTS.get()
}

#[cfg(not(test))]
fn forced_parts() -> Option<usize> {
    None
}

/// The DOFs and the coordinates of a run of articulations.
fn part_spans(
    model: &Model,
    part: &std::ops::Range<usize>,
) -> Result<(std::ops::Range<usize>, std::ops::Range<usize>)> {
    let starts = model.articulation_start.host()?;
    let (begin, end) = (starts[part.start] as usize, starts[part.end] as usize);
    let dofs = model.joint_dof_offset.host()?;
    let coords = model.joint_coord_offset.host()?;
    Ok((
        dofs[begin] as usize..dofs[end] as usize,
        coords[begin] as usize..coords[end] as usize,
    ))
}

/// Compute 1 / (M^-1)[i,i] for explicit acceleration-model motors and joint springs.
fn effective_drive_inertias(
    model: &Model,
    control: &Control,
    stable_feedback: bool,
    joint_mass: &mut crate::joint_mass::JointMass<'_>,
    active: Option<&[bool]>,
) -> Result<Vec<Real>> {
    let mut result = vec![1.0; model.joint_dof_total];
    drive_inertias_of(
        model,
        control,
        stable_feedback,
        joint_mass,
        active,
        0..model.articulation_count.max(1),
        &mut result,
    )?;
    Ok(result)
}

/// [`effective_drive_inertias`] of `articulations`, written over their DOFs in `result`.
fn drive_inertias_of(
    model: &Model,
    control: &Control,
    stable_feedback: bool,
    joint_mass: &mut crate::joint_mass::JointMass<'_>,
    active: Option<&[bool]>,
    articulations: std::ops::Range<usize>,
    result: &mut [Real],
) -> Result<()> {
    let _span = tracing::debug_span!("drive_inertias").entered();
    let models = control.joint_motor_model.host()?;
    let modes = control.joint_target_mode.host()?;
    let compliance = model.joint_compliance.host()?;
    let requested = |dof: usize| {
        (!stable_feedback
            && models.get(dof) == Some(&1)
            && modes.get(dof).is_some_and(|m| (1..=3).contains(m)))
            || compliance
                .get(dof)
                .is_some_and(|c| c.enabled != 0 && c.natural_frequency > 0.0)
    };
    if !(0..model.joint_dof_total).any(requested) {
        return Ok(());
    }
    let starts = model.articulation_start.host()?;
    let offsets = model.joint_dof_offset.host()?;
    for articulation in articulations {
        let (begin, end) = if model.articulation_count == 0 {
            (0, model.joint_count)
        } else {
            (
                starts[articulation] as usize,
                starts[articulation + 1] as usize,
            )
        };
        let first = offsets[begin] as usize;
        let count = (offsets[end] - offsets[begin]) as usize;
        if active.is_some_and(|active| !active[articulation]) {
            result[first..first + count].fill(0.0);
            continue;
        }
        if !(first..first + count).any(requested) {
            continue;
        }
        if joint_mass.has_drive_locks(articulation, count)? {
            let dofs: Vec<_> = (0..count).filter(|&dof| requested(first + dof)).collect();
            let units: Vec<_> = dofs
                .iter()
                .map(|&dof| {
                    let mut unit = vec![0.; count];
                    unit[dof] = 1.;
                    unit
                })
                .collect();
            for (&dof, response) in
                dofs.iter()
                    .zip(joint_mass.drive_responses(articulation, count, &units)?)
            {
                let inverse = response[dof];
                result[first + dof] = if inverse > 0. { 1. / inverse } else { 0. };
            }
            continue;
        }
        if let Some((scale, factor)) = joint_mass.cached_cholesky(articulation, count) {
            let mut workspace = vec![0.0; count];
            for dof in 0..count {
                if requested(first + dof) {
                    let inverse = unit_inverse_diagonal(factor, count, dof, &mut workspace);
                    result[first + dof] = if inverse > 0.0 { scale / inverse } else { 0.0 };
                }
            }
            continue;
        }
        let mass = joint_mass.matrix(articulation)?;
        if mass.iter().any(|v| !v.is_finite()) {
            return Err(crate::core::Error::Solver(
                "non-finite drive inertia".into(),
            ));
        }
        let scale = mass.iter().copied().map(Real::abs).fold(0.0, Real::max);
        let active: Vec<usize> = (0..count)
            .filter(|&i| mass[i * count + i] > scale * 1e-14)
            .collect();
        let n = active.len();
        let mut matrix = vec![0.0; n * n];
        for (i, &a) in active.iter().enumerate() {
            for (j, &b) in active.iter().enumerate() {
                matrix[i * n + j] = mass[a * count + b] / scale;
            }
        }
        let mut factor = matrix.clone();
        let factored = dense_chol(&mut factor, n).is_ok();
        let finite_factor = factored && factor.iter().all(|v| v.is_finite());
        let mut workspace = vec![0.0; n];
        let mut singular = None;
        for dof in 0..count {
            if !requested(first + dof) {
                continue;
            }
            result[first + dof] = 0.0;
            let Some(index) = active.iter().position(|&i| i == dof) else {
                continue;
            };
            let inverse_diagonal = if finite_factor {
                unit_inverse_diagonal(&factor, n, index, &mut workspace)
            } else {
                workspace.fill(0.0);
                workspace[index] = 1.0;
                if factored {
                    forward_sub_packed(&factor, &workspace, n)
                        .iter()
                        .map(|v| v * v)
                        .sum()
                } else {
                    if singular.is_none() {
                        singular = Some(crate::rigid_impulse::MassFactor::new(&matrix, n)?);
                    }
                    singular.as_ref().unwrap().solve(&workspace)?[index]
                }
            };
            if inverse_diagonal > 0.0 {
                result[first + dof] = scale / inverse_diagonal;
            }
        }
        if factored && n == count {
            joint_mass.retain_cholesky(articulation, factor, count, scale)?;
        }
    }
    Ok(())
}

/// Diagonal of `(L Lᵀ)⁻¹` from the nonzero suffix of `L⁻¹ e_index`, for finite L.
/// Uses the packed forward solve's `1e-30` pivot cutoff.
fn unit_inverse_diagonal(l: &[Real], n: usize, index: usize, work: &mut [Real]) -> Real {
    for i in index..n {
        let mut value = if i == index { 1.0 } else { 0.0 };
        for (&coefficient, &previous) in l[i * n + index..i * n + i].iter().zip(&work[index..i]) {
            value -= coefficient * previous;
        }
        let diagonal = l[i * n + i];
        work[i] = if diagonal.abs() < 1e-30 {
            0.0
        } else {
            value / diagonal
        };
    }
    work[index..n].iter().map(|v| v * v).sum()
}

fn sv_component(s: SpatialVector, c: usize) -> Real {
    match c {
        0 => s.linear.x,
        1 => s.linear.y,
        2 => s.linear.z,
        3 => s.angular.x,
        4 => s.angular.y,
        5 => s.angular.z,
        _ => 0.0,
    }
}

/// In-place Cholesky for an n×n SPD matrix in row-major flat storage.
/// Returns Err if the matrix has a non-positive pivot (D singular /
/// indefinite — falls back to sequential rank-1 in the caller). This is
/// a thin wrapper around [`crate::math::dense_solve::dense_chol`] kept
/// local so the featherstone solver can also call it on packed sub-
/// blocks of MAX_JOINT_DOFS² scratch.
fn dense_chol(a: &mut [Real], n: usize) -> Result<()> {
    crate::math::dense_solve::dense_chol(a, n)
}

/// Forward substitution `L · y = b` returning `y`. `l` is row-major
/// `n × n` lower triangular; only the lower triangle (including the
/// diagonal) is read.
fn forward_sub_packed(l: &[Real], b: &[Real], n: usize) -> Vec<Real> {
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        let l_ii = l[i * n + i];
        if l_ii.abs() < 1e-30 {
            y[i] = 0.0;
        } else {
            y[i] = s / l_ii;
        }
    }
    y
}

/// Solve a packed joint Cholesky block using stack-backed substitutions.
fn solve_joint_block(l: &[Real], rhs: &[Real; MAX_JOINT_DOFS], n: usize) -> [Real; MAX_JOINT_DOFS] {
    let mut y = [0.0; MAX_JOINT_DOFS];
    for i in 0..n {
        let mut value = rhs[i];
        for k in 0..i {
            value -= l[i * n + k] * y[k];
        }
        let pivot = l[i * n + i];
        y[i] = if pivot.abs() < 1e-30 {
            0.0
        } else {
            value / pivot
        };
    }
    let mut x = [0.0; MAX_JOINT_DOFS];
    for i in (0..n).rev() {
        let mut value = y[i];
        for k in i + 1..n {
            value -= l[k * n + i] * x[k];
        }
        let pivot = l[i * n + i];
        x[i] = if pivot.abs() < 1e-30 {
            0.0
        } else {
            value / pivot
        };
    }
    x
}

/// Back substitution `Lᵀ · x = y` returning `x`.
#[cfg(test)]
fn back_sub_packed(l: &[Real], y: &[Real], n: usize) -> Vec<Real> {
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * x[k];
        }
        let l_ii = l[i * n + i];
        if l_ii.abs() < 1e-30 {
            x[i] = 0.0;
        } else {
            x[i] = s / l_ii;
        }
    }
    x
}

/// Stage 17's sequential rank-1 deflation, factored out so the rigorous
/// path can fall back to it cleanly when the dense `D` block turns out
/// to be singular (e.g. all DOFs locked through limits).
#[allow(clippy::too_many_arguments)]
fn apply_rank1_backward<const LOCAL: bool>(
    j: usize,
    n_dof: usize,
    dof_offset: usize,
    joint_armature: &[Real],
    i_a: &mut JointScratch<SpatialMatrix6, LOCAL>,
    p_a: &mut JointScratch<SpatialVector, LOCAL>,
    dof_active: &JointScratch<[bool; MAX_JOINT_DOFS], LOCAL>,
    s_cols: &JointScratch<[SpatialVector; MAX_JOINT_DOFS], LOCAL>,
    u_per_dof: &mut JointScratch<[SpatialVector; MAX_JOINT_DOFS], LOCAL>,
    d_inv_per_dof: &mut JointScratch<[Real; MAX_JOINT_DOFS], LOCAL>,
    u_tau_per_dof: &JointScratch<[Real; MAX_JOINT_DOFS], LOCAL>,
    c_term: &JointScratch<SpatialVector, LOCAL>,
    joint_parent: &[i32],
    joint_child: &[i32],
    j_begin: usize,
) {
    let mut i_curr = i_a[j];
    for k in 0..n_dof {
        if !dof_active[j][k] {
            continue;
        }
        let s_k = s_cols[j][k];
        let u_k = i_curr.mul_sv(s_k);
        let d_k = sv_dot(s_k, u_k) + joint_armature.get(dof_offset + k).copied().unwrap_or(0.0);
        let d_inv_k = if d_k.abs() > 1e-12 { 1.0 / d_k } else { 0.0 };
        u_per_dof[j][k] = u_k;
        d_inv_per_dof[j][k] = d_inv_k;
        let outer = SpatialMatrix6::outer(u_k, u_k).scale(d_inv_k);
        i_curr = i_curr.sub(&outer);
    }

    let mut p_articulated = p_a[j] + i_curr.mul_sv(c_term[j]);
    for k in 0..n_dof {
        if !dof_active[j][k] {
            continue;
        }
        p_articulated =
            p_articulated + u_per_dof[j][k].scale(u_tau_per_dof[j][k] * d_inv_per_dof[j][k]);
    }

    let parent = joint_parent[j];
    if parent >= 0 {
        let mut parent_joint: Option<usize> = None;
        for k in j_begin..j {
            if joint_child[k] as usize == parent as usize {
                parent_joint = Some(k);
                break;
            }
        }
        if let Some(pj) = parent_joint {
            i_a[pj] = i_a[pj].add(&i_curr);
            p_a[pj] = p_a[pj] + p_articulated;
        }
    }
}

/// Clamp `x` to `[-limit, +limit]`. `limit` must be finite (NaN
/// indicates an upstream bug — the builder substitutes NaN sentinels
/// with `Real::INFINITY` at finalize). `Real::INFINITY` makes the
/// clamp a no-op, expressing "no limit" without a runtime branch.
#[inline]
fn clamp_or_passthrough(x: Real, limit: Real) -> Real {
    debug_assert!(
        !limit.is_nan(),
        "clamp_or_passthrough: limit must not be NaN"
    );
    x.clamp(-limit, limit)
}

/// Project a joint coordinate to its limits and zero its velocity at
/// the boundary. `lo` / `hi` must not be NaN (the builder substitutes
/// `±Real::INFINITY` for the "unset" sentinel at finalize); infinite
/// bounds make the corresponding branch unreachable, matching the
/// "unbounded" semantics without a runtime NaN check.
#[inline]
fn clamp_joint_pos(q: Real, qd: Real, lo: Real, hi: Real) -> (Real, Real) {
    if lo.is_finite() && hi.is_finite() && (hi - lo).abs() < 1e-12 {
        return (lo, 0.0);
    }
    debug_assert!(!lo.is_nan(), "clamp_joint_pos: lower bound must not be NaN");
    debug_assert!(!hi.is_nan(), "clamp_joint_pos: upper bound must not be NaN");
    let mut q_out = q;
    let mut qd_out = qd;
    if q_out < lo {
        q_out = lo;
        if qd_out < 0.0 {
            qd_out = 0.0;
        }
    }
    if q_out > hi {
        q_out = hi;
        if qd_out > 0.0 {
            qd_out = 0.0;
        }
    }
    (q_out, qd_out)
}

/// Rotate a body-frame inertia tensor `I_local` into world frame
/// using the body's rotation: `I_world = R · I_local · R^T`.
fn rotate_inertia(r: Quat, i_local: Mat3) -> Mat3 {
    let rm = Mat3::from_quat(r);
    rm * i_local * rm.transpose()
}

fn joint_type_from_u32(v: u32) -> JointType {
    match v {
        0 => JointType::Prismatic,
        1 => JointType::Revolute,
        2 => JointType::Ball,
        4 => JointType::Free,
        5 => JointType::Distance,
        6 => JointType::D6,
        7 => JointType::Cable,
        _ => JointType::Fixed,
    }
}

#[cfg(test)]
#[path = "featherstone_mass_seed.rs"]
mod mass_seed_tests;

#[cfg(test)]
#[path = "featherstone_factor_seed.rs"]
mod factor_seed_tests;

#[cfg(test)]
#[path = "featherstone_parallel_tests.rs"]
mod parallel_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::BodyId;
    use crate::math::{SpatialInertia, Transform, Vec3 as V3};
    use crate::sim::{BodyParams, ModelBuilder};

    #[test]
    fn joint_blocks_match_allocated_substitutions_exactly() {
        for n in 0..=MAX_JOINT_DOFS {
            for pivot in [
                0.0,
                1e-31,
                1e-30,
                1e-25,
                -0.7,
                0.7,
                Real::INFINITY,
                Real::NAN,
            ] {
                let mut factor = [Real::NAN; MAX_JOINT_DOFS * MAX_JOINT_DOFS];
                let mut rhs = [Real::NAN; MAX_JOINT_DOFS];
                for i in 0..n {
                    rhs[i] = ((i * 5 + 1) as Real).cos();
                    factor[i * n + i] = if i == n / 2 {
                        pivot
                    } else {
                        0.5 + i as Real * 0.2
                    };
                    for k in 0..i {
                        factor[i * n + k] = ((i * 7 + k * 3) as Real).sin() * 0.03;
                    }
                }
                let expected = back_sub_packed(&factor, &forward_sub_packed(&factor, &rhs, n), n);
                let actual = solve_joint_block(&factor, &rhs, n);
                for (&a, &b) in actual[..n].iter().zip(&expected) {
                    assert!(
                        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                        "n={n}, pivot={pivot}: {a} != {b}"
                    );
                }
                assert!(actual[n..].iter().all(|&x| x == 0.0));
            }
        }
    }

    #[test]
    fn unit_inverse_diagonals_match_full_forward_substitution() {
        for n in [1, 2, 6, 39, 78] {
            for pivot in [0.0, 1e-31, 1e-25, 0.7] {
                let mut factor = vec![0.0; n * n];
                for i in 0..n {
                    factor[i * n + i] = if i == n / 2 {
                        pivot
                    } else {
                        0.5 + i as Real * 0.02
                    };
                    for k in 0..i {
                        factor[i * n + k] = ((i * 7 + k * 3) as Real).sin() * 0.03;
                    }
                }
                let mut work = vec![Real::NAN; n];
                for index in (0..n).rev() {
                    let mut unit = vec![0.0; n];
                    unit[index] = 1.0;
                    let expected: Real = forward_sub_packed(&factor, &unit, n)
                        .iter()
                        .map(|v| v * v)
                        .sum();
                    let actual = unit_inverse_diagonal(&factor, n, index, &mut work);
                    assert_eq!(actual, expected, "n={n}, index={index}, pivot={pivot}");
                }
            }
        }
    }

    #[test]
    fn drive_inertias_match_full_inverse_diagonals() {
        for scale in [1e-60, 1.0, 1e60] {
            for massless_tip in [false, true] {
                let mut builder = ModelBuilder::new();
                let mut parent = BodyId::NONE;
                for i in 0..5 {
                    let weight = if massless_tip && i == 4 { 0.0 } else { scale };
                    let body =
                        builder.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                            mass: weight * (1.0 + i as Real),
                            com: V3::new(0.1, 0.2, -0.1),
                            inertia: Mat3::IDENTITY * weight,
                        }));
                    builder
                        .add_joint_revolute(
                            parent,
                            body,
                            Transform::from_translation(V3::new(0.3, 0.5, 0.2)),
                            Transform::IDENTITY,
                            if i % 2 == 0 { V3::Z } else { V3::X },
                        )
                        .unwrap();
                    parent = body;
                }
                let model = builder.build().unwrap();
                let mut state = model.state().unwrap();
                for (i, q) in state.joint_q.host_mut().unwrap().iter_mut().enumerate() {
                    *q = i as Real * 0.2;
                }
                eval_fk(&model, &mut state).unwrap();
                let mut control = model.control();
                control
                    .joint_target_mode
                    .host_mut()
                    .unwrap()
                    .fill(JointTargetMode::Velocity as u32);
                control.joint_motor_model.host_mut().unwrap().fill(1);
                let mut cache = crate::joint_mass::JointMass::new(&model, &state);
                let result =
                    effective_drive_inertias(&model, &control, false, &mut cache, None).unwrap();
                let mass = crate::mass_matrix(&model, &state, 0).unwrap();
                let shared = cache.factor(0, 5).unwrap();
                for (i, actual) in result.iter().enumerate() {
                    let mut unit = vec![0.0; 5];
                    unit[i] = 1.0;
                    let fresh = crate::rigid_impulse::solve_mass(&mass, &unit, 5).unwrap();
                    assert_eq!(shared.solve(&unit).unwrap(), fresh);
                    let inverse = fresh[i];
                    let expected = if inverse > 0.0 { inverse.recip() } else { 0.0 };
                    assert!(
                        (actual - expected).abs() <= 1e-10 * scale,
                        "scale={scale} massless={massless_tip} dof={i}: {actual} != {expected}"
                    );
                }
                assert_eq!(
                    effective_drive_inertias(&model, &control, true, &mut cache, None).unwrap(),
                    vec![1.0; 5]
                );
            }
        }
    }

    #[test]
    fn drive_inertias_preserve_singular_response_fallback() {
        let mut builder = ModelBuilder::new();
        let body = builder.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::from_cols(V3::new(1.0, 1.0, 0.0), V3::new(1.0, 1.0, 0.0), V3::ZERO),
        }));
        builder
            .add_joint_free(BodyId::NONE, body, Transform::IDENTITY, Transform::IDENTITY)
            .unwrap();
        let model = builder.build().unwrap();
        let mut state = model.state().unwrap();
        eval_fk(&model, &mut state).unwrap();
        let mut control = model.control();
        control
            .joint_target_mode
            .host_mut()
            .unwrap()
            .fill(JointTargetMode::Velocity as u32);
        control.joint_motor_model.host_mut().unwrap().fill(1);
        let mut cache = crate::joint_mass::JointMass::new(&model, &state);
        let actual = effective_drive_inertias(&model, &control, false, &mut cache, None).unwrap();
        let mass = crate::mass_matrix(&model, &state, 0).unwrap();
        let mut compact = vec![0.0; 25];
        for i in 0..5 {
            for j in 0..5 {
                compact[i * 5 + j] = mass[i * 6 + j];
            }
        }
        assert!(dense_chol(&mut compact, 5).is_err());
        for index in 0..6 {
            let mut unit = vec![0.0; 6];
            unit[index] = 1.0;
            let inverse = crate::rigid_impulse::solve_mass(&mass, &unit, 6).unwrap()[index];
            let expected = if inverse > 0.0 { inverse.recip() } else { 0.0 };
            assert!((actual[index] - expected).abs() < 1e-12);
        }
    }

    /// Pendulum at small initial angle should oscillate with the
    /// linearised period `T = 2π·√(I_eff / (m·g·L))`. Check the
    /// joint angle returns close to the initial value after one
    /// period (within 5 % — any energy gain or large drift fails).
    #[test]
    fn pendulum_oscillates_with_correct_period() {
        let mut b = ModelBuilder::new();
        let link = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY,
        }));
        b.add_joint_revolute(
            BodyId::NONE,
            link,
            Transform::IDENTITY,
            Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
            V3::Z,
        )
        .unwrap();

        let model = b.build().unwrap();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        s_a.joint_q.host_mut().unwrap()[0] = 0.1;

        let control = model.control();
        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();

        let dt = 0.001_f64;
        let period =
            2.0 * std::f64::consts::PI * (1.25_f64 / (1.0 * crate::math::GRAVITY * 0.5)).sqrt();
        let n_steps = (period / dt).round() as usize;

        for _ in 0..n_steps {
            solver
                .step(&model, &s_a, &control, &contacts, dt, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }

        let q_final = s_a.joint_q.host().unwrap()[0];
        let drift = (q_final - 0.1).abs();
        assert!(
            drift < 0.01,
            "after one period, q drifted from 0.1 to {q_final} (Δ={drift:.4})"
        );
    }

    /// Two-link pendulum: tests that the ABA bias-force propagation
    /// is actually wired.
    #[test]
    fn double_pendulum_energy_bounded() {
        let mut b = ModelBuilder::new();
        let l0 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY * 0.083,
        }));
        let l1 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY * 0.083,
        }));
        b.add_joint_revolute(
            BodyId::NONE,
            l0,
            Transform::IDENTITY,
            Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
            V3::Z,
        )
        .unwrap();
        b.add_joint_revolute(
            l0,
            l1,
            Transform::from_translation(V3::new(0.0, -0.5, 0.0)),
            Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
            V3::Z,
        )
        .unwrap();
        let model = b.build().unwrap();

        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        s_a.joint_q.host_mut().unwrap()[0] = 0.3;
        s_a.joint_q.host_mut().unwrap()[1] = -0.2;
        let control = model.control();
        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();

        let body_q0: Vec<_> = {
            let mut tmp = model.state().unwrap();
            tmp.joint_q.host_mut().unwrap()[0] = 0.3;
            tmp.joint_q.host_mut().unwrap()[1] = -0.2;
            crate::sim::eval_fk(&model, &mut tmp).unwrap();
            tmp.body_q.host().unwrap().to_vec()
        };
        let g_mag = crate::math::GRAVITY;
        let v_init = body_q0
            .iter()
            .map(|t| t.position.y * 1.0 * g_mag)
            .sum::<Real>();

        let dt = 0.001_f64;
        let n_steps = 5000usize;
        let mut max_energy_excess = 0.0_f64;
        for _ in 0..n_steps {
            solver
                .step(&model, &s_a, &control, &contacts, dt, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);

            let body_q = s_a.body_q.host().unwrap();
            let body_qd = s_a.body_qd.host().unwrap();
            let mut t_energy = 0.0_f64;
            let mut v_energy = 0.0_f64;
            for (i, q) in body_q.iter().enumerate() {
                let v_com = body_qd[i].linear;
                t_energy += 0.5 * 1.0 * v_com.length_squared();
                t_energy += 0.5 * 0.083 * body_qd[i].angular.length_squared();
                v_energy += q.position.y * 1.0 * g_mag;
            }
            let e = t_energy + v_energy;
            let excess = (e - v_init).abs();
            if excess > max_energy_excess {
                max_energy_excess = excess;
            }
        }
        assert!(
            max_energy_excess < 0.5 * v_init.abs().max(1.0),
            "double pendulum energy drift too high: {max_energy_excess} > 50% of |E_0|={}",
            v_init.abs()
        );
    }

    /// Pendulum with hard joint limits stays inside its allowed cone.
    #[test]
    fn pendulum_with_limits_stays_inside_cone() {
        let mut b = ModelBuilder::new();
        let link = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY,
        }));
        let joint = b
            .add_joint_revolute(
                BodyId::NONE,
                link,
                Transform::IDENTITY,
                Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
                V3::Z,
            )
            .unwrap();
        let lo = -0.26_f64;
        let hi = 0.26_f64;
        b.set_joint_limits(joint, &[lo], &[hi]).unwrap();

        let model = b.build().unwrap();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        s_a.joint_q.host_mut().unwrap()[0] = hi;
        s_a.joint_qd.host_mut().unwrap()[0] = 5.0;
        let control = model.control();
        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();

        let mut max_q = -Real::INFINITY;
        let mut min_q = Real::INFINITY;
        for _ in 0..2000 {
            solver
                .step(&model, &s_a, &control, &contacts, 0.001, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
            let q = s_a.joint_q.host().unwrap()[0];
            if q > max_q {
                max_q = q;
            }
            if q < min_q {
                min_q = q;
            }
        }
        assert!(
            max_q <= hi + 1e-6,
            "joint exceeded upper limit: max_q={max_q} (hi={hi})"
        );
        assert!(
            min_q >= lo - 1e-6,
            "joint exceeded lower limit: min_q={min_q} (lo={lo})"
        );
    }

    /// PD drive holds the pendulum at a non-zero target angle against gravity.
    #[test]
    fn pd_drive_holds_pendulum_at_target() {
        let mut b = ModelBuilder::new();
        let link = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY,
        }));
        b.add_joint_revolute(
            BodyId::NONE,
            link,
            Transform::IDENTITY,
            Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
            V3::Z,
        )
        .unwrap();
        let model = b.build().unwrap();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();

        let target = 1.0_f64;
        let mut control = model.control();
        control.joint_target_mode.host_mut().unwrap()[0] =
            crate::sim::JointTargetMode::Position as u32;
        control.joint_target_pos.host_mut().unwrap()[0] = target;
        control.joint_target_kp.host_mut().unwrap()[0] = 200.0;
        control.joint_target_kd.host_mut().unwrap()[0] = 20.0;

        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();
        for _ in 0..3000 {
            solver
                .step(&model, &s_a, &control, &contacts, 0.001, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        let q = s_a.joint_q.host().unwrap()[0];
        let err = (q - target).abs();
        assert!(
            err < 0.10,
            "PD didn't hold target: q={q}, target={target}, err={err}"
        );
    }

    /// Joint friction damps a freely-swinging pendulum to rest.
    #[test]
    fn joint_friction_damps_swing_to_rest() {
        let mut b = ModelBuilder::new();
        let link = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY,
        }));
        let joint = b
            .add_joint_revolute(
                BodyId::NONE,
                link,
                Transform::IDENTITY,
                Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
                V3::Z,
            )
            .unwrap();
        b.set_joint_friction(joint, &[2.0]).unwrap();

        let model = b.build().unwrap();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        s_a.joint_q.host_mut().unwrap()[0] = 0.5;
        let control = model.control();
        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();
        for _ in 0..5000 {
            solver
                .step(&model, &s_a, &control, &contacts, 0.001, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        let qd = s_a.joint_qd.host().unwrap()[0];
        assert!(qd.abs() < 0.05, "friction failed to damp pendulum: qd={qd}");
    }

    /// Two independent pendulums in one scene step in parallel —
    /// neither articulation's parent-search reaches into the other.
    #[test]
    fn two_independent_pendulums() {
        fn single_model() -> Model {
            let mut b = ModelBuilder::new();
            let link = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 1.0,
                com: V3::ZERO,
                inertia: Mat3::IDENTITY,
            }));
            b.add_joint_revolute(
                BodyId::NONE,
                link,
                Transform::IDENTITY,
                Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
                V3::Z,
            )
            .unwrap();
            b.build().unwrap()
        }

        let single = single_model();
        let mut sa = single.state().unwrap();
        let mut sb = single.state().unwrap();
        sa.joint_q.host_mut().unwrap()[0] = 0.3;
        let ctl = single.control();
        let contacts = Contacts::with_capacity(0);
        let mut solver_single = FeatherstoneSolver::new_cpu();
        for _ in 0..500 {
            solver_single
                .step(&single, &sa, &ctl, &contacts, 0.001, &mut sb)
                .unwrap();
            std::mem::swap(&mut sa, &mut sb);
        }
        let single_q = sa.joint_q.host().unwrap()[0];

        let mut b = ModelBuilder::new();
        let l1 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY,
        }));
        b.add_joint_revolute(
            BodyId::NONE,
            l1,
            Transform::IDENTITY,
            Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
            V3::Z,
        )
        .unwrap();
        b.begin_articulation();
        let l2 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY,
        }));
        b.add_joint_revolute(
            BodyId::NONE,
            l2,
            Transform::IDENTITY,
            Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
            V3::Z,
        )
        .unwrap();

        let model = b.build().unwrap();
        assert_eq!(model.articulation_count, 2);
        let arts = model.articulation_start.host().unwrap();
        assert_eq!(arts, &[0u32, 1, 2]);

        let mut sa = model.state().unwrap();
        let mut sb = model.state().unwrap();
        sa.joint_q.host_mut().unwrap()[0] = 0.3;
        sa.joint_q.host_mut().unwrap()[1] = -0.2;
        let ctl = model.control();
        let mut solver = FeatherstoneSolver::new_cpu();
        for _ in 0..500 {
            solver
                .step(&model, &sa, &ctl, &contacts, 0.001, &mut sb)
                .unwrap();
            std::mem::swap(&mut sa, &mut sb);
        }
        let q = sa.joint_q.host().unwrap();
        let drift = (q[0] - single_q).abs();
        assert!(
            drift < 1e-6,
            "articulation 1 drifted from baseline: combined={} single={} Δ={drift}",
            q[0],
            single_q
        );
        assert!(q[1].abs() < 0.5, "pendulum 2 amplitude grew: q={}", q[1]);
    }

    /// Substepping the Featherstone solver should converge toward the
    /// same trajectory as a single big step.
    #[test]
    fn substeps_reduce_integration_error() {
        fn run(substeps: usize) -> Real {
            let mut b = ModelBuilder::new();
            let link = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
                mass: 1.0,
                com: V3::ZERO,
                inertia: Mat3::IDENTITY,
            }));
            b.add_joint_revolute(
                BodyId::NONE,
                link,
                Transform::IDENTITY,
                Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
                V3::Z,
            )
            .unwrap();
            let model = b.build().unwrap();
            let mut s_a = model.state().unwrap();
            let mut s_b = model.state().unwrap();
            s_a.joint_q.host_mut().unwrap()[0] = 0.5;
            let control = model.control();
            let contacts = Contacts::with_capacity(0);
            let mut solver = FeatherstoneSolver::new_cpu().with_substeps(substeps);
            for _ in 0..1000 {
                solver
                    .step(&model, &s_a, &control, &contacts, 0.005, &mut s_b)
                    .unwrap();
                std::mem::swap(&mut s_a, &mut s_b);
            }
            s_a.joint_q.host().unwrap()[0]
        }
        let q1 = run(1);
        let q4 = run(4);
        let drift = (q1 - q4).abs();
        eprintln!("substeps=1: q={q1:.6}, substeps=4: q={q4:.6}, |Δ|={drift:.6}");
        assert!(drift < 0.05, "substep result diverged: {drift}");
    }

    /// Joint equality row (`q_driven = -q_driver`).
    #[test]
    fn joint_equality_couples_two_joints() {
        let mut b = ModelBuilder::new();
        let l0 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY,
        }));
        let driver = b
            .add_joint_revolute(
                BodyId::NONE,
                l0,
                Transform::IDENTITY,
                Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
                V3::Z,
            )
            .unwrap();
        b.begin_articulation();
        let l1 = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY,
        }));
        let driven = b
            .add_joint_revolute(
                BodyId::NONE,
                l1,
                Transform::IDENTITY,
                Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
                V3::Z,
            )
            .unwrap();
        b.add_equality_joint(driven, driver, [0.0, -1.0, 0.0, 0.0, 0.0])
            .unwrap();

        let model = b.build().unwrap();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        s_a.joint_q.host_mut().unwrap()[0] = 0.5;
        let control = model.control();
        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();
        for _ in 0..200 {
            solver
                .step(&model, &s_a, &control, &contacts, 0.001, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        let q = s_a.joint_q.host().unwrap();
        let drift = (q[0] + q[1]).abs();
        assert!(
            drift < 1e-12,
            "joint equality broke: driver={} driven={} sum={drift}",
            q[0],
            q[1]
        );
    }

    /// Disabling a joint freezes its DOF.
    #[test]
    fn disabled_joint_stays_frozen() {
        let mut b = ModelBuilder::new();
        let link = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY,
        }));
        let joint = b
            .add_joint_revolute(
                BodyId::NONE,
                link,
                Transform::IDENTITY,
                Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
                V3::Z,
            )
            .unwrap();
        b.set_joint_enabled(joint, false).unwrap();
        let model = b.build().unwrap();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        s_a.joint_q.host_mut().unwrap()[0] = 0.5;
        let control = model.control();
        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();
        for _ in 0..1000 {
            solver
                .step(&model, &s_a, &control, &contacts, 0.001, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        let q = s_a.joint_q.host().unwrap()[0];
        assert!(
            (q - 0.5).abs() < 1e-6,
            "disabled joint moved: q={q}, expected 0.5"
        );
    }

    /// Pendulum with no initial energy + no torque stays at q=0.
    #[test]
    fn pendulum_at_rest_stays_at_rest() {
        let mut b = ModelBuilder::new();
        let link = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY,
        }));
        b.add_joint_revolute(
            BodyId::NONE,
            link,
            Transform::IDENTITY,
            Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
            V3::Z,
        )
        .unwrap();
        let model = b.build().unwrap();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        let control = model.control();
        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();
        for _ in 0..200 {
            solver
                .step(&model, &s_a, &control, &contacts, 0.005, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        let q = s_a.joint_q.host().unwrap()[0];
        assert!(q.abs() < 1e-6, "rest state drifted: q={q}");
    }

    // ── Stage 17 multi-DOF tests ─────────────────────────────────────

    /// Free-floating body falls under gravity at g (CPU baseline).
    #[test]
    fn free_joint_body_falls_at_g() {
        let mut b = ModelBuilder::new();
        let body = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY * 0.1,
        }));
        b.add_joint_free(BodyId::NONE, body, Transform::IDENTITY, Transform::IDENTITY)
            .unwrap();

        let model = b.build().unwrap();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        let control = model.control();
        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();

        let dt = 0.001_f64;
        let n_steps = 100;
        for _ in 0..n_steps {
            solver
                .step(&model, &s_a, &control, &contacts, dt, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        let t = dt * n_steps as f64;
        let expected_y = -0.5 * crate::math::GRAVITY * t * t;
        let actual_y = s_a.joint_q.host().unwrap()[1];
        let err = (actual_y - expected_y).abs();
        assert!(
            err < 0.01,
            "free body fall: expected y={expected_y:.4}, got {actual_y:.4} (Δ={err:.4})"
        );
    }

    /// Spherical pendulum (BALL joint) — body hangs from a ball joint
    /// and swings under gravity. Energy must stay bounded.
    #[test]
    fn ball_joint_spherical_pendulum_energy_bounded() {
        let mut b = ModelBuilder::new();
        let body = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY * 0.05,
        }));
        // Joint at world origin, child anchor +0.5 above so the body
        // hangs at -0.5 in -Y at q=identity.
        b.add_joint_ball(
            BodyId::NONE,
            body,
            Transform::IDENTITY,
            Transform::from_translation(V3::new(0.0, 0.5, 0.0)),
        )
        .unwrap();
        let model = b.build().unwrap();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        // Tilt the pendulum 30° about world +Z so it starts at an
        // off-vertical angle.
        let angle = 0.3_f64;
        let tilt = Quat::from_axis_angle(V3::Z, angle);
        let q = s_a.joint_q.host_mut().unwrap();
        q[0] = tilt.x;
        q[1] = tilt.y;
        q[2] = tilt.z;
        q[3] = tilt.w;
        let control = model.control();
        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();

        let dt = 0.001_f64;
        let mut max_y = -Real::INFINITY;
        for _ in 0..2000 {
            solver
                .step(&model, &s_a, &control, &contacts, dt, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
            let y = s_a.body_q.host().unwrap()[0].position.y;
            if y > max_y {
                max_y = y;
            }
        }
        // Started at y = -0.5·cos(0.3) ≈ -0.477. Without energy
        // injection, swing should stay below ~+0.0 (bouncing past the
        // horizontal would require energy gain).
        assert!(
            max_y < 0.05,
            "ball pendulum gained energy: max_y={max_y:.4}"
        );
    }

    /// External wrench at COM (`state.body_f`) cancels gravity for a
    /// free body when `f_ext = m·g·ŷ`.
    #[test]
    fn body_f_external_wrench_cancels_gravity() {
        let mut b = ModelBuilder::new();
        let body = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 2.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY * 0.1,
        }));
        b.add_joint_free(BodyId::NONE, body, Transform::IDENTITY, Transform::IDENTITY)
            .unwrap();
        let model = b.build().unwrap();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        // Apply +m·g upward to cancel gravity exactly.
        let f = V3::new(0.0, 2.0 * crate::math::GRAVITY, 0.0);
        s_a.body_f.host_mut().unwrap()[0] = SpatialVector::new(f, V3::ZERO);
        let control = model.control();
        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();
        for _ in 0..200 {
            // body_f is zeroed at end of each step; re-apply.
            s_a.body_f.host_mut().unwrap()[0] = SpatialVector::new(f, V3::ZERO);
            solver
                .step(&model, &s_a, &control, &contacts, 0.001, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        let y = s_a.joint_q.host().unwrap()[1];
        assert!(y.abs() < 1e-3, "body_f cancel failed: y drifted to {y}");
    }

    /// D6 with all DOFs locked behaves like a fixed joint.
    #[test]
    fn d6_all_locked_behaves_like_fixed() {
        let mut b = ModelBuilder::new();
        let body = b.add_body(BodyParams::new().with_spatial_inertia(SpatialInertia {
            mass: 1.0,
            com: V3::ZERO,
            inertia: Mat3::IDENTITY * 0.1,
        }));
        let j = b
            .add_joint_d6(BodyId::NONE, body, Transform::IDENTITY, Transform::IDENTITY)
            .unwrap();
        // Lock all 6 DOFs by setting lower==upper==0.
        b.set_joint_limits(j, &[0.0; 6], &[0.0; 6]).unwrap();
        let model = b.build().unwrap();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        let control = model.control();
        let contacts = Contacts::with_capacity(0);
        let mut solver = FeatherstoneSolver::new_cpu();

        for _ in 0..200 {
            solver
                .step(&model, &s_a, &control, &contacts, 0.001, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        // With all linear DOFs locked, the body shouldn't fall.
        let pos = s_a.body_q.host().unwrap()[0].position;
        assert!(pos.length() < 1e-3, "locked D6 drifted: pos={pos:?}");
    }
}
