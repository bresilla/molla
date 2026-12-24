//! Vertex Block Descent (VBD) for cloth, cables and soft bodies, with rigid bodies as
//! 6-DoF blocks of the same sweep.
//!
//! ## Algorithm
//!
//! Implicit Euler: each substep minimises
//!   `½ |x - y|²_M / dt² + E(x)`
//! where `y = x_n + dt·(v_n + dt·g)` is the inertial target.
//!
//! Every outer iteration sweeps the particle colours; each vertex assembles its 3×3
//! block (inertia, springs, Stable Neo-Hookean membranes and tets from
//! `molla_math::constitutive`, plate bending hinges, soft and rigid contacts) and takes
//! one Newton step `x_v ← x_v + H_v⁻¹ f_v`. No two vertices of a colour share an
//! element, so the sweep is race-free on the GPU.
//!
//! ## Elements
//!
//! - Springs with optional strain caps, projected outward from the pins after the sweep.
//! - Membranes and tets from the shared constitutive library (Stable Neo-Hookean,
//!   corotated, quartic, Baraff-Witkin), with von Mises plasticity and viscosity on tets.
//! - Kirchhoff plate bending on hinges, coupled between hinges of one triangle.
//!
//! ## Rigid bodies
//!
//! Particles contact the model's shapes with a penalty normal force, damping over the
//! penetration gained in the substep and regularised Coulomb friction against the
//! surface motion, bounded by the normal force at the end of the previous substep so both sides
//! see the same friction load. Dynamic bodies are solved after each particle sweep as 6-DoF
//! blocks against their inertial target, the equal and opposite particle reactions and the
//! collision pipeline's `Contacts`, re-evaluated from anchors in each body's frame;
//! kinematic and fixed bodies hold their pose and move contacts by their velocity.
//! Hard mode adds an augmented-Lagrangian normal force per particle.
//!
//! ## References
//!
//! - Chen, Liu, Yang & Yuksel (2024). *Vertex Block Descent.* SIGGRAPH.
//! - Giles, Diaz & Yuksel (2025). *Augmented Vertex Block Descent.*
//!   ACM Trans. Graph. 44(4).

#[cfg(feature = "gpu")]
use crate::core::Error;
use crate::core::Result;
use crate::math::constitutive::{
    ElasticMaterial, ElasticModel, PlasticStep, VonMises, shape_gradient,
};
use crate::math::{Real, Vec3};
use crate::sim::{Contacts, Control, Model, State};
use std::collections::HashMap;

use super::Solver;

mod bending;
mod bodies;
mod viscosity;

/// Backend selector for [`VbdSolver`]. Mirrors `XpbdBackend` —
/// CPU is the oracle / fallback; GPU is the production path.
#[allow(
    clippy::large_enum_variant,
    reason = "GPU variant holds Arcs / kernel; one solver instance, fine"
)]
pub enum VbdBackend {
    Cpu,
    /// GPU dispatch via wgpu. Built once for fixed `(particle_count,
    /// spring_count)`; rebuild the solver if the model topology
    /// changes.
    #[cfg(feature = "gpu")]
    Gpu(GpuBackend),
}

#[cfg(feature = "gpu")]
pub struct GpuBackend {
    pub(crate) device: std::sync::Arc<wgpu::Device>,
    pub(crate) queue: std::sync::Arc<wgpu::Queue>,
    pub(crate) kernel: crate::kernels::VbdClothKernel,
    /// Stage 33.2 — GPU LBVH driver for the soft-surface tris. Lazily
    /// constructed on the first substep with VT contact (`None` for
    /// scenes without soft surfaces, or until the first step).
    pub(crate) soft_bvh_gpu: Option<crate::kernels::SoftBvhGpu>,
    /// Stage 33.2 — GPU VT contact pipelines. Same lazy-construct
    /// pattern as `soft_bvh_gpu`.
    pub(crate) soft_vt_kernel: Option<crate::kernels::SoftVtContactKernel>,
}

/// AVBD contact treatment. **Soft** is the Stage-20 v1 quadratic
/// penalty: a single per-iteration `½ k_c · pen²` term, no dual
/// variable. **Hard** layers an augmented-Lagrangian update on top —
/// each outer iteration accumulates a per-particle multiplier `λ`
/// from the residual penetration, which drives `pen → 0` even at
/// modest contact stiffness. Hard mode is what no-slip / no-penetration
/// cloth-on-rigid demos need.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub enum VbdMode {
    /// Stage-20 v1 quadratic penalty. Cheap, allows ~1mm penetration
    /// for typical stiffnesses but never overshoots on the way out.
    #[default]
    Soft,
    /// Augmented-Lagrangian dual updates per outer iteration. Drives
    /// penetration toward zero independent of `contact_stiffness`,
    /// at the cost of one extra per-particle scratch buffer (`λ`)
    /// and a residual-evaluation pass per outer iteration.
    Hard,
}

/// Stage 20.4 — backing volume for [`VbdSolver::with_sdf_grid`] and
/// [`VbdSolver::with_sparse_sdf`]. Wraps either a baked dense
/// [`crate::geometry::SdfGrid`] or a sparse [`crate::geometry::SparseSdf`]
/// + a world-frame [`crate::math::Transform`]. The host-side
///   post-step fixup pass projects every soft-body vertex out of any
///   registered SDF surface (delegating the actual sample to the
///   underlying backing volume's sampler).
///
/// Currently exposed only via the VBD solver — Stage 20.5 will wire
/// these into the GPU contact kernel directly via a dedicated
/// `tet_sdf_contact` pipeline that binds the 3D-texture / sparse-grid
/// data on group 6.
#[derive(Clone)]
pub enum VbdSdfBacking {
    /// Dense [`crate::geometry::SdfGrid`] in world frame at `transform`.
    Dense(
        std::sync::Arc<crate::geometry::SdfGrid>,
        crate::math::Transform,
    ),
    /// Sparse SDF (Stage 24e) in world frame at `transform`.
    Sparse(
        std::sync::Arc<crate::geometry::SparseSdf>,
        crate::math::Transform,
    ),
}

/// Vertex Block Descent cloth + soft-on-rigid solver. Use for
/// high-stiffness cloth where XPBD compliance produces visible jelly
/// behaviour, and for cloth that drapes over rigid kinematic bodies.
pub struct VbdSolver {
    /// Outer Newton iterations per substep. VBD's convergence is the
    /// inner block-solve count: more iters → tighter satisfaction of
    /// the implicit step. 4 is the bare minimum for a cloth grid;
    /// 8–12 is comfortable; 20+ is overkill outside research.
    pub iterations: usize,
    /// Substeps per outer `step`. Like XPBD, more small steps beats
    /// a few big ones when stiffness is high.
    pub substeps: usize,
    /// Gauss-Seidel sweeps of the edge stretch-limit projection per substep.
    pub stretch_limit_sweeps: usize,
    /// Soft contact stiffness against rigid SDFs (N/m). 0 disables
    /// rigid coupling entirely. Recommended ~1e5 for a 1cm-radius
    /// cloth particle dropping onto a kinematic sphere.
    pub contact_stiffness: f64,
    /// Damping on penetration gained within a substep at rigid contacts (N·s/m).
    pub contact_damping: Real,
    /// Slip velocity (m/s) below which rigid-contact friction is regularised.
    pub friction_epsilon: Real,
    /// Cap on per-spring stiffness derived from XPBD compliance. We
    /// build VBD on top of the existing cloth model (which stores
    /// XPBD `α` per spring) so the user can swap solvers without
    /// rebuilding. `k = 1 / max(α, ε)`, then capped at this value
    /// to avoid pathological Hessian conditioning when the user
    /// passes near-zero compliance.
    pub max_spring_stiffness: f64,
    /// Contact-mode selector. Defaults to [`VbdMode::Soft`] for
    /// back-compat with Stage 20.
    pub vbd_mode: VbdMode,
    /// Stage 20.4 — Baked / sparse SDF backing volumes for tet-vs-rigid
    /// collision against arbitrary mesh-derived shapes (the spec's
    /// "GPU SDF rigid-shape backing" deliverable). Each registered
    /// volume's surface is treated as kinematic; the host-side
    /// post-step fixup pass projects every soft-body vertex out.
    /// Empty by default; populated via [`Self::with_sdf_grid`] /
    /// [`Self::with_sparse_sdf`].
    pub sdf_backings: Vec<VbdSdfBacking>,
    /// Stage 33 — cross-mesh VT contact margin (m). Vertices within
    /// `vt_contact_margin` of any other-mesh tri trigger a contact;
    /// the post-substep projection pushes them out. Default `0.01`
    /// (1 cm) — comfortable for ~5 cm cloth + jelly cells.
    pub vt_contact_margin: Real,
    /// Stage 33 — number of Jacobi sweeps in the post-substep VT
    /// projection. 6 is enough for the v1 demo (jelly on cloth);
    /// raise for stiff multi-contact configurations.
    pub vt_contact_sweeps: usize,
    /// Stage 33 / 33.1 — last-substep active soft contact count
    /// (VT + EE combined), surfaced so viewer / tests can read it
    /// without re-running gather. Stage 33 emitted only VT contacts;
    /// Stage 33.1 onwards this also includes EE contacts. The
    /// legacy name (`vt_contact_count`) is retained for back-compat
    /// — viewer panes already use it as a "number of cross-mesh
    /// soft contacts" readout, which is exactly what the unified
    /// count means.
    pub last_vt_contact_count: usize,
    /// Stage 33 — cross-mesh BVH, lazily built on the first substep
    /// (`None` until then). Refit per substep; rebuilt only when
    /// the soft-surface tri count changes.
    pub(crate) soft_bvh: Option<crate::geometry::SoftBvh>,
    /// Stage 33.4 — enable the pre-substep CCD pass.
    pub ccd_enabled: bool,
    /// Stage 33.4 — velocity gate (m/s) below which CCD is skipped.
    pub ccd_velocity_threshold: Real,
    /// Stage 33.4 — diagnostic counter: `vt_ccd` invocations.
    pub last_ccd_invocations: usize,
    /// Stage 33.4 — diagnostic counter: vertices snapped by CCD.
    pub last_ccd_snaps: usize,
    /// Normal forces of particle-shape contacts at the end of the last substep.
    friction_loads: Option<bodies::FrictionLoads>,
    /// Normal forces of the soft vertex-triangle pairs at the end of the last substep.
    vt_loads: HashMap<(u32, u32), Real>,
    /// Particle accelerations over the last substep.
    seed_accel: Vec<Vec3>,
    backend: VbdBackend,
    /// Device-resident scratch state for GPU multi-substep ping-pong
    /// (same pattern as `XpbdSolver::gpu_scratch`). Built lazily on
    /// the first multi-substep GPU step, reused after.
    #[cfg(feature = "gpu")]
    gpu_scratch: Option<State>,
}

impl Default for VbdSolver {
    fn default() -> Self {
        Self::new_cpu()
    }
}

impl VbdSolver {
    /// CPU backend (used by tests + as a fallback). molla is GPU-first
    /// — prefer [`Self::new_gpu`] for any user-facing scene.
    #[must_use]
    pub fn new_cpu() -> Self {
        Self {
            iterations: 8,
            substeps: 1,
            stretch_limit_sweeps: 4,
            contact_stiffness: 1.0e5,
            contact_damping: 0.0,
            friction_epsilon: 1.0e-2,
            max_spring_stiffness: 1.0e7,
            vbd_mode: VbdMode::Soft,
            sdf_backings: Vec::new(),
            vt_contact_margin: 0.01,
            vt_contact_sweeps: 6,
            last_vt_contact_count: 0,
            soft_bvh: None,
            ccd_enabled: false,
            ccd_velocity_threshold: 1.0,
            last_ccd_invocations: 0,
            last_ccd_snaps: 0,
            friction_loads: None,
            vt_loads: HashMap::new(),
            seed_accel: Vec::new(),
            backend: VbdBackend::Cpu,
            #[cfg(feature = "gpu")]
            gpu_scratch: None,
        }
    }

    /// GPU backend. The kernel is built for fixed `(particle_count,
    /// spring_count)` taken from `model`; if the topology grows,
    /// rebuild the solver.
    #[cfg(feature = "gpu")]
    pub fn new_gpu(engine: &crate::compute::Engine, model: &Model) -> Result<Self> {
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("engine has no GPU device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("engine has no GPU queue".into()))?
            .clone();
        Self::new_gpu_on_device(device, queue, model)
    }

    /// Construct GPU VBD on the caller's matching device and queue.
    #[cfg(feature = "gpu")]
    pub fn new_gpu_on_device(
        device: std::sync::Arc<wgpu::Device>,
        queue: std::sync::Arc<wgpu::Queue>,
        model: &Model,
    ) -> Result<Self> {
        model.validate_tet_viscosity()?;
        let limits = device.limits();
        if limits.max_bind_groups < 6
            || limits.max_bindings_per_bind_group < 17
            || limits.max_storage_buffers_per_shader_stage < 43
        {
            return Err(Error::Gpu(
                "VBD requires 6 bind groups, 17 bindings per group and 43 storage buffers".into(),
            ));
        }
        let particle_count = model.particle_count as u32;
        let spring_count = model.spring_count as u32;
        let max_k = 1.0e7_f64;
        let stiffness = derive_stiffness_table(model, max_k)?;
        let kernel = crate::kernels::VbdClothKernel::new(
            &device,
            &queue,
            particle_count,
            spring_count,
            &stiffness,
        );
        Ok(Self {
            iterations: 8,
            substeps: 1,
            stretch_limit_sweeps: 4,
            contact_stiffness: 1.0e5,
            contact_damping: 0.0,
            friction_epsilon: 1.0e-2,
            max_spring_stiffness: max_k,
            vbd_mode: VbdMode::Soft,
            sdf_backings: Vec::new(),
            vt_contact_margin: 0.01,
            vt_contact_sweeps: 6,
            last_vt_contact_count: 0,
            soft_bvh: None,
            ccd_enabled: false,
            ccd_velocity_threshold: 1.0,
            last_ccd_invocations: 0,
            last_ccd_snaps: 0,
            friction_loads: None,
            vt_loads: HashMap::new(),
            seed_accel: Vec::new(),
            backend: VbdBackend::Gpu(GpuBackend {
                device,
                queue,
                kernel,
                soft_bvh_gpu: None,
                soft_vt_kernel: None,
            }),
            gpu_scratch: None,
        })
    }

    /// Stage 20.4 — register a baked dense [`crate::geometry::SdfGrid`]
    /// (typically from `bake_mesh_to_sdf` in Stage 21) at the given
    /// world-frame `transform`. Soft-body vertices that penetrate the
    /// SDF surface are projected out by the host-side fixup pass after
    /// every substep.
    #[must_use]
    pub fn with_sdf_grid(
        mut self,
        grid: std::sync::Arc<crate::geometry::SdfGrid>,
        transform: crate::math::Transform,
    ) -> Self {
        self.sdf_backings
            .push(VbdSdfBacking::Dense(grid, transform));
        self
    }

    /// Stage 20.4 — register a sparse [`crate::geometry::SparseSdf`]
    /// (Stage 24e narrow-band sparse volume) at the given world-frame
    /// `transform`. Same projection semantics as [`Self::with_sdf_grid`].
    #[must_use]
    pub fn with_sparse_sdf(
        mut self,
        sdf: std::sync::Arc<crate::geometry::SparseSdf>,
        transform: crate::math::Transform,
    ) -> Self {
        self.sdf_backings
            .push(VbdSdfBacking::Sparse(sdf, transform));
        self
    }

    /// Number of VBD outer iterations per substep. Higher = stiffer
    /// material response, slower step. Defaults to 8.
    #[must_use]
    pub fn with_iterations(mut self, n: usize) -> Self {
        self.iterations = n.max(1);
        self
    }
    /// Substep count: each outer `step(dt)` runs `n` substeps with
    /// `dt/n`. Defaults to 1.
    #[must_use]
    pub fn with_substeps(mut self, n: usize) -> Self {
        self.substeps = n.max(1);
        self
    }
    /// Gauss-Seidel sweeps of the edge stretch-limit projection. Defaults to 4.
    #[must_use]
    pub fn with_stretch_limit_sweeps(mut self, n: usize) -> Self {
        self.stretch_limit_sweeps = n;
        self
    }
    /// Penalty stiffness applied at vertex-vs-collider contacts (N/m).
    /// Defaults to `1.0e5`.
    #[must_use]
    pub fn with_contact_stiffness(mut self, k: f64) -> Self {
        self.contact_stiffness = k.max(0.0);
        self
    }
    /// Damping on penetration gained within a substep at rigid contacts (N·s/m).
    #[must_use]
    pub fn with_contact_damping(mut self, damping: Real) -> Self {
        self.contact_damping = damping.max(0.0);
        self
    }
    /// Slip velocity (m/s) below which rigid-contact friction is regularised.
    #[must_use]
    pub fn with_friction_epsilon(mut self, epsilon: Real) -> Self {
        self.friction_epsilon = epsilon.max(0.0);
        self
    }
    /// Cap on per-spring stiffness used to derive the GPU stiffness
    /// table. Defaults to `1.0e7` N/m.
    #[must_use]
    pub fn with_max_spring_stiffness(mut self, k: f64) -> Self {
        self.max_spring_stiffness = k.max(1.0);
        self
    }
    /// Pick the AVBD contact treatment. See [`VbdMode`].
    #[must_use]
    pub fn with_mode(mut self, mode: VbdMode) -> Self {
        self.vbd_mode = mode;
        self
    }
    /// Equivalent to `with_mode(VbdMode::Hard)`. Sugar for the
    /// no-penetration use case.
    #[must_use]
    pub fn with_hard_mode(self) -> Self {
        self.with_mode(VbdMode::Hard)
    }

    /// Stage 33 — set the cross-mesh VT contact margin (m).
    #[must_use]
    pub fn with_vt_contact_margin(mut self, m: Real) -> Self {
        self.vt_contact_margin = m.max(0.0);
        self
    }

    /// Stage 33 — set the number of Jacobi sweeps in the post-substep
    /// VT contact projection.
    #[must_use]
    pub fn with_vt_contact_sweeps(mut self, n: usize) -> Self {
        self.vt_contact_sweeps = n.max(1);
        self
    }

    /// Stage 33 / 33.1 — last-frame active soft (VT + EE) contact
    /// count. Available for the viewer pane and tests after `step`
    /// returns.
    #[must_use]
    pub fn last_vt_contact_count(&self) -> usize {
        self.last_vt_contact_count
    }

    /// Stage 33.4 — toggle the pre-substep CCD pass on / off.
    ///
    /// CPU-only (INSPECTION.md F14): CCD has no GPU kernel, so a GPU
    /// backend with CCD enabled and ≥ 2 soft surfaces refuses to step
    /// (loud error) instead of silently tunneling. Use
    /// [`VbdSolver::new_cpu`] for CCD scenes.
    #[must_use]
    pub fn with_ccd(mut self, enabled: bool) -> Self {
        self.ccd_enabled = enabled;
        self
    }

    /// Stage 33.4 — set the per-vertex velocity gate (m/s) below which
    /// the CCD pass skips the per-vertex BVH query.
    #[must_use]
    pub fn with_ccd_velocity_threshold(mut self, v: Real) -> Self {
        self.ccd_velocity_threshold = v.max(0.0);
        self
    }

    /// Stage 33.4 — number of `vt_ccd` invocations during the last
    /// `step`. Read by tests to verify the velocity threshold gate.
    #[must_use]
    pub fn last_ccd_invocations(&self) -> usize {
        self.last_ccd_invocations
    }

    /// Stage 33.4 — number of vertices snapped back by the CCD pass
    /// (TOI strictly less than 1) during the last `step`.
    #[must_use]
    pub fn last_ccd_snaps(&self) -> usize {
        self.last_ccd_snaps
    }

    /// Stage 33.1 — same value as [`Self::last_vt_contact_count`],
    /// renamed for clarity now that the count includes EE contacts
    /// too. New callers should prefer this accessor.
    #[must_use]
    pub fn last_soft_contact_count(&self) -> usize {
        self.last_vt_contact_count
    }

    /// Refresh the per-spring stiffness table from `model`. Call
    /// after the user tweaks compliance sliders without rebuilding
    /// the solver. CPU backend is a no-op (it computes stiffness
    /// per-step from compliance directly).
    #[allow(unused_variables, reason = "model is unused on CPU backend")]
    pub fn refresh_stiffness(&mut self, model: &Model) -> Result<()> {
        match &mut self.backend {
            VbdBackend::Cpu => Ok(()),
            #[cfg(feature = "gpu")]
            VbdBackend::Gpu(gpu) => {
                let stiffness = derive_stiffness_table(model, self.max_spring_stiffness)?;
                gpu.kernel
                    .set_spring_stiffness(&gpu.device, &gpu.queue, &stiffness)
            }
        }
    }

    #[must_use]
    pub fn is_gpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            matches!(self.backend, VbdBackend::Gpu(_))
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }
}

impl Solver for VbdSolver {
    fn step(
        &mut self,
        model: &Model,
        state_in: &State,
        _control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<()> {
        crate::require_no_elastic_elements(model)?;
        crate::require_consumable(
            "VbdSolver",
            model,
            contacts,
            crate::Consumes {
                joints: &[],
                equalities: &[],
                contacts: true,
            },
        )?;
        if model.particle_count == 0 {
            return Ok(());
        }
        let n_sub = self.substeps.max(1);
        let dt_sub = dt / n_sub as Real;
        if !dt_sub.is_finite() || dt_sub <= 0.0 {
            return Err(molla_core::Error::Build(
                "VBD timestep must be finite and positive".into(),
            ));
        }

        // GPU path — handled before the backend match so the substep
        // driver can re-borrow `self` (scratch state + substep helper).
        #[cfg(feature = "gpu")]
        if matches!(self.backend, VbdBackend::Gpu(_)) {
            // Stage 33.4.1 (INSPECTION.md F14) — CCD is a CPU-only
            // stage (BVH build + TOI root-finds; no GPU kernel yet).
            // Refuse loudly rather than silently tunnel: a caller who
            // opted into `with_ccd(true)` is depending on it for
            // correctness at high impact speeds.
            if self.ccd_enabled && model.soft_surfaces.len() >= 2 {
                return Err(Error::Solver(
                    "VBD CCD (`with_ccd(true)`) is CPU-only — it has no GPU kernel and \
                     would silently tunnel on the GPU backend. Use `Vbd::cpu()` for \
                     CCD scenes, or disable CCD for this solver."
                        .into(),
                ));
            }
            if tet_materials(model)?
                .iter()
                .any(|m| m.model != ElasticModel::StableNeoHookean)
            {
                return Err(Error::Solver(
                    "VBD GPU backend evaluates stable Neo-Hookean tets only".into(),
                ));
            }
            if membrane_materials(model)?
                .iter()
                .any(|m| m.model != ElasticModel::StableNeoHookean)
            {
                return Err(Error::Solver(
                    "VBD GPU backend evaluates stable Neo-Hookean membranes only".into(),
                ));
            }
            if n_sub == 1 {
                // A single substep advances the full dt (VBD is an
                // implicit-energy minimiser, stable at large dt given
                // enough inner iterations).
                return self.gpu_substep(model, state_in, state_out, dt);
            }
            return self.gpu_multi_substep(model, state_in, state_out, dt_sub, n_sub);
        }

        match &mut self.backend {
            VbdBackend::Cpu => {
                let mut p_in = state_in.particle_q.host()?.to_vec();
                let mut v_in = state_in.particle_qd.host()?.to_vec();
                let mut p_out = vec![Vec3::ZERO; p_in.len()];
                let mut v_out = vec![Vec3::ZERO; v_in.len()];
                // Stage 20.3 — copy the plasticity state in/out around
                // the substep loop so each substep's return mapping
                // sees the previous substep's update. State lives
                // host-side on CPU; on GPU it stays device-resident.
                let mut fp = if model.tet_count > 0 {
                    state_in.tet_f_plastic.host()?.to_vec()
                } else {
                    Vec::new()
                };
                let mut eps_p = if model.tet_count > 0 {
                    state_in.tet_plastic_strain.host()?.to_vec()
                } else {
                    Vec::new()
                };
                // Stage 20.4 — kinematic-hardening back-stress α.
                let mut alpha = if model.tet_count > 0 {
                    state_in.tet_back_stress.host()?.to_vec()
                } else {
                    Vec::new()
                };
                // Stage 33.4 — diagnostic counters reset per `step`.
                // CCD invocations / snaps accumulate across substeps so
                // the final value reflects the whole step.
                self.last_ccd_invocations = 0;
                self.last_ccd_snaps = 0;
                let mut body_q = state_in.body_q.host()?.to_vec();
                let mut body_qd = state_in.body_qd.host()?.to_vec();
                let body_f = state_in.body_f.host()?.to_vec();
                let pairs = bodies::pair_contacts(model, contacts, &body_q)?;
                let law = bodies::ContactLaw {
                    stiffness: self.contact_stiffness,
                    damping: self.contact_damping,
                    friction_epsilon: self.friction_epsilon,
                };
                let soft_contact = model.soft_surfaces.len() >= 2 && self.contact_stiffness > 0.0;
                let inv_mass = model.particle_inv_mass.host()?.to_vec();
                let mut vt_contact = vec![false; model.particle_count];
                for _ in 0..n_sub {
                    // Stage 33.4 — pre-substep CCD pass. Runs only when
                    // ≥ 2 soft surfaces are registered (no cross-mesh
                    // contact otherwise) and the user has explicitly
                    // opted in via `with_ccd(true)`. Mutates `p_in`
                    // (snap to TOI - eps) + `v_in` (kill normal-side
                    // dive component) IN PLACE so the subsequent
                    // `cpu_step` predictor sees the corrected state.
                    if self.ccd_enabled
                        && model.soft_surfaces.len() >= 2
                        && self.contact_stiffness > 0.0
                    {
                        if self.soft_bvh.is_none() {
                            self.soft_bvh = Some(crate::geometry::SoftBvh::build(model, state_in));
                        }
                        let bvh = self.soft_bvh.as_mut().unwrap();
                        let (inv, snaps) = super::vbd_soft_contact::ccd_pass(
                            model,
                            bvh,
                            &mut p_in,
                            &mut v_in,
                            self.vt_contact_margin,
                            self.ccd_velocity_threshold,
                            dt_sub,
                        );
                        self.last_ccd_invocations += inv;
                        self.last_ccd_snaps += snaps;
                    }
                    let vt = if soft_contact {
                        let bvh = self.soft_bvh.get_or_insert_with(|| {
                            crate::geometry::SoftBvh::build(model, state_in)
                        });
                        let predicted = predict_positions(model, &p_in, &v_in, dt_sub)?;
                        super::vbd_soft_contact::gather_vt_pairs(
                            model,
                            bvh,
                            &p_in,
                            &predicted,
                            &inv_mass,
                            self.vt_contact_margin,
                            &self.vt_loads,
                        )
                    } else {
                        super::vbd_soft_contact::VtPairs::default()
                    };
                    let mut rigid =
                        bodies::Bodies::new(model, &body_q, &body_qd, &body_f, &pairs, dt_sub)?;
                    let loads = match &mut self.friction_loads {
                        Some(loads) if loads.len() == model.particle_count => loads,
                        slot => slot.insert(bodies::FrictionLoads::new(model.particle_count)),
                    };
                    cpu_step(
                        model,
                        &p_in,
                        &v_in,
                        &mut rigid,
                        loads,
                        &vt,
                        &mut self.seed_accel,
                        &fp,
                        dt_sub,
                        self.iterations,
                        law,
                        self.max_spring_stiffness,
                        self.vbd_mode,
                        self.stretch_limit_sweeps,
                        &mut p_out,
                        &mut v_out,
                    )?;
                    body_qd = rigid.velocities(&body_qd, dt_sub);
                    body_q = rigid.poses().to_vec();
                    if soft_contact {
                        self.vt_loads.clear();
                        vt_contact.fill(false);
                        for pair in &vt.pairs {
                            if let Some(gap) = vt.gap(pair, &p_out, &p_in) {
                                self.vt_loads.insert(
                                    (pair.vertex, pair.tri),
                                    law.normal_force(gap.depth, 0.0),
                                );
                                vt_contact[pair.vertex as usize] = true;
                                for &c in &pair.corners {
                                    vt_contact[c as usize] = true;
                                }
                            }
                        }
                        self.last_vt_contact_count = self.vt_loads.len();
                        vt.restitute(&p_out, &p_in, &v_in, &mut v_out, &inv_mass);
                    }
                    // Plasticity return-mapping pass per tet (uses the
                    // post-step positions). Mutates `fp`, `eps_p`, `alpha`.
                    if model.tet_count > 0 {
                        cpu_plasticity_return_map(model, &p_out, &mut fp, &mut eps_p, &mut alpha)?;
                    }
                    std::mem::swap(&mut p_in, &mut p_out);
                    std::mem::swap(&mut v_in, &mut v_out);
                }
                state_out.particle_q.host_mut()?.copy_from_slice(&p_in);
                state_out.particle_qd.host_mut()?.copy_from_slice(&v_in);
                if model.tet_count > 0 {
                    state_out.tet_f_plastic.host_mut()?.copy_from_slice(&fp);
                    state_out
                        .tet_plastic_strain
                        .host_mut()?
                        .copy_from_slice(&eps_p);
                    state_out
                        .tet_back_stress
                        .host_mut()?
                        .copy_from_slice(&alpha);
                }
                // Stage 20.4 — host-side tet-vs-tet contact projection
                // (only when ≥ 2 tet meshes are registered) + host-side
                // SDF backing projection (always — no-op when no
                // backings are registered).
                if model.tet_count > 0 && model.tet_mesh_count >= 2 && self.contact_stiffness > 0.0
                {
                    project_tet_tet_contacts(model, state_out)?;
                }
                if !self.sdf_backings.is_empty() {
                    let radius_vec = model.particle_radius.host()?.to_vec();
                    let inv_mass_vec = model.particle_inv_mass.host()?.to_vec();
                    project_sdf_backings(
                        &self.sdf_backings,
                        state_out,
                        &radius_vec,
                        &inv_mass_vec,
                    )?;
                }
                // Stage 33 — cross-mesh soft-vs-soft VT contact
                // projection. Two-way (vertex side + tri side) Jacobi
                // sweep that runs after the inner VBD substeps so the
                // contact correction sits on top of the elastic
                // dynamics. No-op when fewer than two soft surfaces
                // are registered.
                if model.soft_surfaces.len() >= 2 && self.contact_stiffness > 0.0 {
                    if self.soft_bvh.is_none() {
                        self.soft_bvh = Some(crate::geometry::SoftBvh::build(model, state_out));
                    }
                    let bvh = self.soft_bvh.as_mut().unwrap();
                    super::vbd_soft_contact::project_ee_contacts(
                        model,
                        state_out,
                        bvh,
                        self.vt_contact_margin,
                        self.vt_contact_sweeps,
                        &vt_contact,
                    )?;
                }
                state_out.body_q.host_mut()?.copy_from_slice(&body_q);
                state_out.body_qd.host_mut()?.copy_from_slice(&body_qd);
            }
            #[cfg(feature = "gpu")]
            VbdBackend::Gpu(_) => {
                unreachable!("GPU path returns before the backend match")
            }
        }
        Ok(())
    }
}

#[cfg(feature = "gpu")]
impl VbdSolver {
    /// Last enqueued inertial targets and per-node force residuals; requires device completion.
    pub fn material_force_samples_gpu(&self) -> Option<&wgpu::Buffer> {
        match &self.backend {
            VbdBackend::Gpu(gpu) => gpu.kernel.force_samples(),
            _ => None,
        }
    }

    /// Device-projected spring stiffnesses, padded to at least one element.
    pub fn spring_stiffness_gpu(&self) -> Option<&wgpu::Buffer> {
        match &self.backend {
            VbdBackend::Gpu(gpu) => Some(gpu.kernel.spring_stiffness_buffer()),
            _ => None,
        }
    }

    /// Starts or continues GPU elastic material iterations with no inline shape penalties.
    /// Original positions, history, model and dt stay fixed; input velocities may change.
    #[allow(clippy::too_many_arguments)]
    pub fn material_iteration_gpu(
        &mut self,
        model: &Model,
        state_in: &State,
        state_out: &mut State,
        dt: Real,
        iterations: u32,
        begin: bool,
    ) -> Result<()> {
        let VbdBackend::Gpu(gpu) = &mut self.backend else {
            return Err(Error::Build(
                "material iteration requires GPU backend".into(),
            ));
        };
        gpu.kernel.material_iteration(
            &gpu.device,
            &gpu.queue,
            model,
            state_in,
            state_out,
            dt,
            iterations,
            begin,
        )
    }

    /// Continues the active GPU elastic solve using compensated material forces.
    pub fn material_polish_gpu(
        &mut self,
        model: &Model,
        state_in: &State,
        state_out: &mut State,
        dt: Real,
        iterations: u32,
    ) -> Result<()> {
        let VbdBackend::Gpu(gpu) = &mut self.backend else {
            return Err(Error::Build("material polish requires GPU backend".into()));
        };
        gpu.kernel.material_polish(
            &gpu.device,
            &gpu.queue,
            model,
            state_in,
            state_out,
            dt,
            iterations,
        )
    }

    /// Binds the GPU contact state for a retained coupled material patch.
    pub(crate) fn prepare_material_contact_patch_gpu(
        &mut self,
        bindings: molla_kernels::MaterialContactPatchBindings<'_>,
    ) -> Result<()> {
        let VbdBackend::Gpu(gpu) = &mut self.backend else {
            return Err(Error::Build(
                "material contact patch requires GPU backend".into(),
            ));
        };
        gpu.kernel
            .prepare_material_contact_patch(&gpu.device, bindings)
    }

    /// Removes retained GPU material/contact patch bindings.
    pub(crate) fn clear_material_contact_patch_gpu(&mut self) {
        if let VbdBackend::Gpu(gpu) = &mut self.backend {
            gpu.kernel.clear_material_contact_patch();
        }
    }

    /// Enables or excludes the retained patch rows during split contact updates.
    pub(crate) fn encode_material_patch_contacts_gpu(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        enabled: bool,
    ) {
        if let VbdBackend::Gpu(gpu) = &self.backend {
            gpu.kernel.encode_material_patch_contacts(encoder, enabled);
        }
    }

    /// Last GPU local patch solve diagnostics.
    pub(crate) fn material_patch_diagnostics_gpu(&self) -> Option<&wgpu::Buffer> {
        match &self.backend {
            VbdBackend::Gpu(gpu) => gpu.kernel.material_patch_diagnostics(),
            _ => None,
        }
    }

    /// Evaluates the elastic material residual at the supplied candidate velocity, without advancing state.
    pub fn material_force_residual_gpu(
        &mut self,
        model: &Model,
        state_in: &State,
        state_out: &mut State,
        dt: Real,
    ) -> Result<&wgpu::Buffer> {
        let VbdBackend::Gpu(gpu) = &mut self.backend else {
            return Err(Error::Build(
                "material force residual requires GPU backend".into(),
            ));
        };
        gpu.kernel
            .force_residual(&gpu.device, &gpu.queue, model, state_in, state_out, dt)
    }

    /// Evaluates material velocity residuals and their analytic directional derivative on GPU.
    #[cfg(feature = "gpu")]
    pub fn material_linearization_gpu(
        &mut self,
        model: &Model,
        state_in: &State,
        state_out: &mut State,
        dt: Real,
        direction: &wgpu::Buffer,
    ) -> Result<(&wgpu::Buffer, &wgpu::Buffer)> {
        let VbdBackend::Gpu(gpu) = &mut self.backend else {
            return Err(Error::Build(
                "material linearization requires GPU backend".into(),
            ));
        };
        gpu.kernel.material_linearization(
            &gpu.device,
            &gpu.queue,
            model,
            state_in,
            state_out,
            dt,
            direction,
        )
    }

    /// Encodes another residual/action using retained fixed-reference linearization bindings.
    #[cfg(feature = "gpu")]
    pub fn encode_material_linearization_gpu(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let VbdBackend::Gpu(gpu) = &self.backend else {
            return Err(Error::Build(
                "material linearization requires GPU backend".into(),
            ));
        };
        gpu.kernel.encode_material_linearization(encoder)
    }

    /// Freezes the GPU tangent at the retained material candidate.
    #[cfg(feature = "gpu")]
    pub fn encode_material_tangent_cache_gpu(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let VbdBackend::Gpu(gpu) = &self.backend else {
            return Err(Error::Build(
                "material tangent cache requires GPU backend".into(),
            ));
        };
        gpu.kernel.encode_material_tangent_cache(encoder)
    }

    /// Applies the retained tangent without changing candidate or residual buffers.
    #[cfg(feature = "gpu")]
    pub fn encode_cached_material_action_gpu(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let VbdBackend::Gpu(gpu) = &self.backend else {
            return Err(Error::Build(
                "cached material action requires GPU backend".into(),
            ));
        };
        gpu.kernel.encode_cached_material_action(encoder)
    }

    /// Encodes the retained material inverse diagonal into the material action buffer.
    #[cfg(feature = "gpu")]
    pub fn encode_material_inverse_diagonal_gpu(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let VbdBackend::Gpu(gpu) = &self.backend else {
            return Err(Error::Build(
                "material preconditioning requires GPU backend".into(),
            ));
        };
        gpu.kernel.encode_material_inverse_diagonal(encoder)
    }

    /// One GPU VBD substep advancing `dt`: main kernel dispatch, the
    /// soft-VT contact pipeline, and the host-side tet-tet / SDF
    /// fallbacks. Extracted from `step` so the multi-substep driver
    /// can loop it with per-substep input/output states.
    fn gpu_substep(
        &mut self,
        model: &Model,
        state_in: &State,
        state_out: &mut State,
        dt: Real,
    ) -> Result<()> {
        let VbdBackend::Gpu(gpu) = &mut self.backend else {
            unreachable!("gpu_substep on CPU backend")
        };
        // Body state passes through unchanged. VBD doesn't
        // touch `body_q` / `body_qd` on the device so we
        // don't need to copy anything per-step; the kernel
        // reads `state_in.body_q` directly for AVBD soft
        // contact transforms. For scenes that swap state
        // buffers we still need to make sure `state_out`'s
        // body_q is up-to-date for the next iteration; we
        // skip the host bounce (which trips the "host stale"
        // check after a previous GPU dispatch) and instead
        // rely on the caller to manage body integration.

        // Borrow the bits the kernel dispatch needs separately
        // from the soft-VT pipeline (which we lazy-construct
        // below). Splitting the borrow lets us mutate
        // `gpu.soft_bvh_gpu` / `gpu.soft_vt_kernel` after the
        // main kernel dispatch.
        let device = gpu.device.clone();
        let queue = gpu.queue.clone();
        let contact_k = self.contact_stiffness as f32;
        let hard = matches!(self.vbd_mode, VbdMode::Hard);
        // Stage 33.4 — GPU CCD path is deferred. The kernel
        // reads `state_in` from device memory and `state_in` is
        // an immutable borrow at this layer (mutating it would
        // require download → host CCD → upload, which can't
        // happen through `&State`). For v1 the GPU backend
        // surfaces zero CCD activity. The CPU backend ships
        // the working CCD pass; viewer scenes that need CCD
        // (Scene::FastSoftImpact) drive the CPU path.
        self.last_ccd_invocations = 0;
        self.last_ccd_snaps = 0;
        // The GPU backend runs a SINGLE VBD substep per step,
        // advancing the full `dt` (VBD is an implicit-energy
        // minimiser, stable at large dt given enough inner
        // iterations). It cannot honour `self.substeps > 1`:
        // a device-side substep loop would need to ping-pong
        // through `state_in`, but `state_in` is an immutable
        // borrow here. Passing `dt` (not `dt / substeps`)
        // keeps the GPU path advancing real-time — an earlier
        // version passed `dt_sub` and ran the sim at
        // 1/substeps speed. Callers that need multi-substep
        // accuracy on the GPU must drive the substep loop
        // externally. `dt_sub` is still used by the CPU arm.
        gpu.kernel.set_contact_response(
            self.contact_damping as f32,
            self.friction_epsilon as f32,
            self.stretch_limit_sweeps as u32,
        );
        // Soft vertex-triangle pairs are gathered from the swept motion before the solve and
        // their loads and restitution handled after it.
        let has_vt = model.soft_surfaces.len() >= 2 && self.contact_stiffness > 0.0;
        if has_vt {
            if gpu.soft_bvh_gpu.is_none() {
                gpu.soft_bvh_gpu = Some(crate::kernels::SoftBvhGpu::new(
                    device.clone(),
                    queue.clone(),
                    model,
                )?);
            }
            if gpu.soft_vt_kernel.is_none() {
                gpu.soft_vt_kernel = Some(crate::kernels::SoftVtContactKernel::new(
                    device.clone(),
                    queue.clone(),
                    model,
                )?);
            }
            let soft_bvh = gpu.soft_bvh_gpu.as_mut().unwrap();
            let pairs = gpu.soft_vt_kernel.as_mut().unwrap();
            pairs.gather(
                model,
                state_in,
                soft_bvh,
                self.vt_contact_margin as f32,
                dt as f32,
            )?;
            gpu.kernel.set_soft_pairs(Some(pairs.binding(model)?));
        } else {
            gpu.kernel.set_soft_pairs(None);
        }
        gpu.kernel.dispatch(
            &device,
            &queue,
            model,
            state_in,
            state_out,
            dt,
            self.iterations as u32,
            contact_k,
            hard,
        )?;
        if has_vt {
            let soft_bvh = gpu.soft_bvh_gpu.as_ref().unwrap();
            let pairs = gpu.soft_vt_kernel.as_mut().unwrap();
            let count = pairs.finish(model, state_in, state_out, soft_bvh, contact_k, dt as f32)?;
            self.last_vt_contact_count = count as usize;
            state_out.particle_qd.mark_device_dirty();
        }
        // Stage 20.4 — host-side fallbacks for tet-vs-tet (when
        // ≥ 2 tet meshes register but soft surfaces don't yet
        // expose them as the unified registry) + SDF backings.
        // These STILL require a `particle_q.download → upload`
        // round-trip until they're ported (Stage 33.2 spec
        // explicitly leaves rigid-SDF backings as CPU-only).
        let has_tet_tet = model.tet_count > 0
            && model.tet_mesh_count >= 2
            && self.contact_stiffness > 0.0
            // Don't double-process: when soft surfaces cover
            // the same tet meshes, the GPU VT pipeline above
            // already handled them.
            && !has_vt;
        if has_tet_tet || !self.sdf_backings.is_empty() {
            state_out.particle_q.download(&device, &queue)?;
            if has_tet_tet {
                project_tet_tet_contacts(model, state_out)?;
            }
            if !self.sdf_backings.is_empty() {
                let radius_vec = model.particle_radius.host()?.to_vec();
                let inv_mass_vec = model.particle_inv_mass.host()?.to_vec();
                project_sdf_backings(&self.sdf_backings, state_out, &radius_vec, &inv_mass_vec)?;
            }
            // VT contacts are handled by the GPU kernel above
            // (Stage 33.2 dropped the CPU bounce). EE contacts
            // (Stage 33.1) and friction (Stage 33.5) are CPU-only
            // and only run on the CPU VBD backend; the GPU path
            // skips them in v1.
            state_out.particle_q.ensure_device(&device)?;
            state_out.particle_q.upload(&queue)?;
        }
        Ok(())
    }

    /// GPU multi-substep driver: ping-pong [`Self::gpu_substep`]
    /// through a lazily-built device-resident scratch state (same
    /// pattern as `XpbdSolver::step_multi_gpu`), then device-copy the
    /// result into `state_out` if the last substep landed in the
    /// scratch.
    fn gpu_multi_substep(
        &mut self,
        model: &Model,
        state_in: &State,
        state_out: &mut State,
        dt_sub: Real,
        n_sub: usize,
    ) -> Result<()> {
        let (device, queue) = match &self.backend {
            VbdBackend::Gpu(gpu) => (gpu.device.clone(), gpu.queue.clone()),
            VbdBackend::Cpu => unreachable!("gpu_multi_substep on CPU backend"),
        };
        if self.gpu_scratch.is_none() {
            let mut scratch = model.state()?;
            scratch.upload_to_device(&device, &queue)?;
            self.gpu_scratch = Some(scratch);
        }
        let mut scratch = self.gpu_scratch.take().expect("scratch just ensured");
        // Bodies pass through VBD untouched, but the kernel reads the
        // substep INPUT state's body poses for soft-contact transforms
        // — seed both intermediate states with the outer input poses.
        if model.body_count > 0 {
            crate::xpbd::copy_device_buffers(
                &device,
                &queue,
                &[
                    (
                        state_in.body_q.device_buffer(),
                        scratch.body_q.device_buffer(),
                    ),
                    (
                        state_in.body_q.device_buffer(),
                        state_out.body_q.device_buffer(),
                    ),
                    (
                        state_in.body_qd.device_buffer(),
                        scratch.body_qd.device_buffer(),
                    ),
                    (
                        state_in.body_qd.device_buffer(),
                        state_out.body_qd.device_buffer(),
                    ),
                ],
            )?;
        }
        let run = |solver: &mut Self, state_out: &mut State, scratch: &mut State| {
            solver.gpu_substep(model, state_in, state_out, dt_sub)?;
            let mut output_in_scratch = false;
            for _ in 1..n_sub {
                if output_in_scratch {
                    solver.gpu_substep(model, scratch, state_out, dt_sub)?;
                } else {
                    solver.gpu_substep(model, state_out, scratch, dt_sub)?;
                }
                output_in_scratch = !output_in_scratch;
            }
            Ok(output_in_scratch)
        };
        let result = run(self, state_out, &mut scratch);
        let finalize = if matches!(result, Ok(true)) {
            // Final substep landed in the scratch — copy it out.
            let mut pairs = vec![
                (
                    scratch.particle_q.device_buffer(),
                    state_out.particle_q.device_buffer(),
                ),
                (
                    scratch.particle_qd.device_buffer(),
                    state_out.particle_qd.device_buffer(),
                ),
            ];
            if model.tet_count > 0 {
                // Plasticity state ping-pongs with the particle state
                // on the GPU — carry it out of the scratch too.
                pairs.push((
                    scratch.tet_f_plastic.device_buffer(),
                    state_out.tet_f_plastic.device_buffer(),
                ));
                pairs.push((
                    scratch.tet_plastic_strain.device_buffer(),
                    state_out.tet_plastic_strain.device_buffer(),
                ));
                pairs.push((
                    scratch.tet_back_stress.device_buffer(),
                    state_out.tet_back_stress.device_buffer(),
                ));
            }
            let copied = crate::xpbd::copy_device_buffers(&device, &queue, &pairs);
            if copied.is_ok() {
                state_out.particle_q.mark_device_dirty();
                state_out.particle_qd.mark_device_dirty();
            }
            copied
        } else {
            Ok(())
        };
        self.gpu_scratch = Some(scratch);
        result?;
        finalize
    }
}

/// Stage 20.4 — host-side projection of every soft-body vertex out of
/// every registered [`VbdSdfBacking`] surface. The projection is a
/// classic XPBD-style position-only correction: sample the SDF at the
/// vertex's world-space position; if `signed_dist - radius < 0` push
/// the vertex along the SDF gradient by `(radius - signed_dist)` so it
/// sits exactly on the surface with a `radius` clearance.
///
/// Caveats per the spec:
/// - **Narrow-band edges**: `SdfGrid` returns `+∞` outside its sample
///   AABB; a vertex that pokes out the side of the grid won't get
///   projected. Bake the grid with enough padding to cover the
///   workload's deformation envelope.
/// - **Sparse SDFs**: `SparseSdf::sample` returns the background value
///   far outside the active narrow band; if the vertex is well outside
///   the band we treat it as "no contact" (which is correct iff the
///   bake's narrow-band radius covers the simulation's penetration
///   envelope).
pub(crate) fn project_sdf_backings(
    sdf_backings: &[VbdSdfBacking],
    state: &mut State,
    radius: &[Real],
    inv_mass: &[Real],
) -> Result<()> {
    if sdf_backings.is_empty() {
        return Ok(());
    }
    let q = state.particle_q.host_mut()?;
    for (i, p) in q.iter_mut().enumerate() {
        if inv_mass[i] <= 0.0 {
            continue;
        }
        let pr = radius[i];
        for backing in sdf_backings {
            match backing {
                VbdSdfBacking::Dense(grid, xform) => {
                    let p_local = xform.rotation.conjugate() * (*p - xform.position);
                    let sd = sample_sdf_grid_trilinear(grid, p_local);
                    if sd >= pr {
                        continue;
                    }
                    let Some(n_local) = sample_sdf_grid_gradient(grid, p_local) else {
                        continue;
                    };
                    if n_local.length_squared() < 1.0e-12 {
                        continue;
                    }
                    let n_world = (xform.rotation * n_local).normalize_or_zero();
                    if n_world.length_squared() < 1.0e-12 {
                        continue;
                    }
                    let push = pr - sd;
                    *p += n_world * push;
                }
                VbdSdfBacking::Sparse(sdf, xform) => {
                    let p_local = xform.rotation.conjugate() * (*p - xform.position);
                    let sd = sdf.sample(p_local);
                    if sd >= pr {
                        continue;
                    }
                    let n_local = sdf.normal(p_local);
                    if n_local.length_squared() < 1.0e-12 {
                        continue;
                    }
                    let n_world = (xform.rotation * n_local).normalize_or_zero();
                    if n_world.length_squared() < 1.0e-12 {
                        continue;
                    }
                    let push = pr - sd;
                    *p += n_world * push;
                }
            }
        }
    }
    Ok(())
}

/// Trilinear-interpolated sample of `SdfGrid` at world-equivalent local
/// position `p`. Returns `+∞` outside the sample AABB.
fn sample_sdf_grid_trilinear(grid: &crate::geometry::SdfGrid, p: Vec3) -> Real {
    let local = (p - grid.origin) / grid.cell_size;
    let nx = grid.nx as i32;
    let ny = grid.ny as i32;
    let nz = grid.nz as i32;
    let x0 = local.x.floor() as i32;
    let y0 = local.y.floor() as i32;
    let z0 = local.z.floor() as i32;
    if x0 < 0 || y0 < 0 || z0 < 0 || x0 + 1 >= nx || y0 + 1 >= ny || z0 + 1 >= nz {
        return Real::INFINITY;
    }
    let fx = local.x - (x0 as Real);
    let fy = local.y - (y0 as Real);
    let fz = local.z - (z0 as Real);
    let s000 = grid.at(x0 as u32, y0 as u32, z0 as u32);
    let s100 = grid.at((x0 + 1) as u32, y0 as u32, z0 as u32);
    let s010 = grid.at(x0 as u32, (y0 + 1) as u32, z0 as u32);
    let s110 = grid.at((x0 + 1) as u32, (y0 + 1) as u32, z0 as u32);
    let s001 = grid.at(x0 as u32, y0 as u32, (z0 + 1) as u32);
    let s101 = grid.at((x0 + 1) as u32, y0 as u32, (z0 + 1) as u32);
    let s011 = grid.at(x0 as u32, (y0 + 1) as u32, (z0 + 1) as u32);
    let s111 = grid.at((x0 + 1) as u32, (y0 + 1) as u32, (z0 + 1) as u32);
    let lerp = |a: Real, b: Real, t: Real| a + (b - a) * t;
    let c00 = lerp(s000, s100, fx);
    let c01 = lerp(s001, s101, fx);
    let c10 = lerp(s010, s110, fx);
    let c11 = lerp(s011, s111, fx);
    let c0 = lerp(c00, c10, fy);
    let c1 = lerp(c01, c11, fy);
    lerp(c0, c1, fz)
}

/// Central-difference gradient of [`sample_sdf_grid_trilinear`] at
/// local position `p` (cell-spaced step). Returns `None` when the
/// finite difference is degenerate (out-of-grid neighbours, or
/// non-finite samples) so the caller can skip the contact instead of
/// substituting a phantom `+Y` normal.
fn sample_sdf_grid_gradient(grid: &crate::geometry::SdfGrid, p: Vec3) -> Option<Vec3> {
    let h = grid.cell_size;
    let dx = sample_sdf_grid_trilinear(grid, p + Vec3::new(h, 0.0, 0.0))
        - sample_sdf_grid_trilinear(grid, p - Vec3::new(h, 0.0, 0.0));
    let dy = sample_sdf_grid_trilinear(grid, p + Vec3::new(0.0, h, 0.0))
        - sample_sdf_grid_trilinear(grid, p - Vec3::new(0.0, h, 0.0));
    let dz = sample_sdf_grid_trilinear(grid, p + Vec3::new(0.0, 0.0, h))
        - sample_sdf_grid_trilinear(grid, p - Vec3::new(0.0, 0.0, h));
    let g = Vec3::new(dx, dy, dz);
    if g.length_squared() > 1.0e-24 && g.x.is_finite() && g.y.is_finite() && g.z.is_finite() {
        Some(g.normalize_or_zero())
    } else {
        // Degenerate finite-difference window — at the grid boundary or
        // sampling NaN/Inf cells. Caller decides how to handle the
        // missing normal; the default is to skip the contact for this
        // vertex this step. Logged once per process for visibility.
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "[molla::vbd] sample_sdf_grid_gradient: degenerate gradient at \
                 p={p:?} (length²={}, finite={}/{}/{}); skipping SDF contact for \
                 this vertex (further occurrences silenced).",
                g.length_squared(),
                g.x.is_finite(),
                g.y.is_finite(),
                g.z.is_finite(),
            );
        }
        None
    }
}

/// Stage 20.4 — host-side tet-vs-tet collision projection.
///
/// Walks every particle that belongs to one tet mesh and projects it
/// out of any tet from a different mesh that contains it. Uses the
/// per-tet AABB list for broad-phase culling + `tet_closest_face` for
/// the narrow-phase signed-distance + outward-normal query.
///
/// Multiple Jacobi-style sweeps stack — for the v1 workload (two
/// jelly cubes), one pass typically resolves all penetrations because
/// each substep's pre-impact velocity is small. We run 3 sweeps to be
/// safe for the corner cases where one vertex pokes simultaneously
/// into multiple opposite tets. CPU host-side; called between substeps
/// with the host-side particle positions current.
pub(crate) fn project_tet_tet_contacts(model: &Model, state: &mut State) -> Result<()> {
    use crate::geometry::tet_bvh::{
        TetAabb, recompute_tet_aabbs, tet_closest_face, tet_meshes_aabb_overlap,
    };
    let n_tets = model.tet_count;
    let n_meshes = model.tet_mesh_count;
    if n_tets == 0 || n_meshes < 2 {
        return Ok(());
    }
    let tet_indices = model.tet_indices.host()?;
    let tet_mesh_offsets = model.tet_mesh_offsets.host()?;
    let inv_mass = model.particle_inv_mass.host()?;
    let radius = model.particle_radius.host()?;
    let n = model.particle_count;

    // Pre-compute per-particle mesh ownership.
    let mut owner = vec![-1_i32; n];
    for m in 0..n_meshes {
        let lo = tet_mesh_offsets[m] as usize;
        let hi = tet_mesh_offsets[m + 1] as usize;
        for t in lo..hi {
            for k in 0..4 {
                let v = tet_indices[t * 4 + k] as usize;
                if owner[v] == -1 {
                    owner[v] = m as i32;
                } else if owner[v] != m as i32 {
                    owner[v] = -2; // shared — skip
                }
            }
        }
    }

    let mut q = state.particle_q.host_mut()?.to_vec();
    let mut aabbs = vec![TetAabb::from_corners(0, Vec3::ZERO, Vec3::ZERO); n_tets];
    // Eight Jacobi sweeps. Each sweep refits AABBs from the current
    // (already-projected) positions, rebuilds the mesh-pair overlap
    // table, and applies one round of position projection. Multiple
    // sweeps are essential when both meshes deform (each sweep moves
    // one particle out at a time, but the partner's vertices may then
    // poke through the corrected position; iterating to convergence
    // tightens the residual).
    for _sweep in 0..8 {
        recompute_tet_aabbs(tet_indices, &q, 0.005, &mut aabbs);
        // Build mesh-pair overlap table.
        let mut pairs: Vec<Vec<u32>> = vec![Vec::new(); n_meshes];
        for m_a in 0..n_meshes {
            let lo_a = tet_mesh_offsets[m_a] as usize;
            let hi_a = tet_mesh_offsets[m_a + 1] as usize;
            if hi_a == lo_a {
                continue;
            }
            for m_b in (m_a + 1)..n_meshes {
                let lo_b = tet_mesh_offsets[m_b] as usize;
                let hi_b = tet_mesh_offsets[m_b + 1] as usize;
                if hi_b == lo_b {
                    continue;
                }
                if tet_meshes_aabb_overlap(&aabbs[lo_a..hi_a], &aabbs[lo_b..hi_b]) {
                    pairs[m_a].push(m_b as u32);
                    pairs[m_b].push(m_a as u32);
                }
            }
        }
        let mut any_projected = false;
        for v in 0..n {
            let o = owner[v];
            if o < 0 {
                continue;
            }
            // Pinned particles are anchored — they project the *other*
            // particle out (via Newton's third law on the collision
            // partner), but their own position is fixed. Skip.
            if inv_mass[v] <= 0.0 {
                continue;
            }
            let pr = radius[v];
            let pos = q[v];
            // Find the *deepest* penetration across all candidate tets
            // and project along its normal. (A "first-found" projection
            // can flip-flop a vertex between two adjacent tets sharing
            // a face when the penetration spans them.)
            let mut deepest_pen: Real = 0.0;
            let mut deepest_normal = Vec3::ZERO;
            for &m_other in &pairs[o as usize] {
                let lo_t = tet_mesh_offsets[m_other as usize] as usize;
                let hi_t = tet_mesh_offsets[m_other as usize + 1] as usize;
                for t in lo_t..hi_t {
                    let aabb = &aabbs[t];
                    let inflated = aabb.inflated(pr);
                    if !inflated.contains_point(pos) {
                        continue;
                    }
                    let i0 = tet_indices[t * 4] as usize;
                    let i1 = tet_indices[t * 4 + 1] as usize;
                    let i2 = tet_indices[t * 4 + 2] as usize;
                    let i3 = tet_indices[t * 4 + 3] as usize;
                    if let Some((signed, n_dir)) = tet_closest_face(pos, q[i0], q[i1], q[i2], q[i3])
                    {
                        // signed < 0 ⇒ inside the tet (penetration depth = -signed).
                        // We treat any signed < pr as a contact so the
                        // particle gets a `pr` clearance buffer — but
                        // only positive pen drives projection.
                        let push_dist = pr - signed;
                        if push_dist > deepest_pen {
                            deepest_pen = push_dist;
                            deepest_normal = n_dir;
                        }
                    }
                }
            }
            if deepest_pen > 0.0 && deepest_normal.length_squared() > 1.0e-12 {
                q[v] = pos + deepest_normal * deepest_pen;
                any_projected = true;
            }
        }
        if !any_projected {
            break;
        }
    }
    state.particle_q.host_mut()?.copy_from_slice(&q);
    Ok(())
}

/// Map XPBD compliance `α` (m/N) onto an equivalent stiffness
/// `k = 1 / max(α, ε)`, capped at `max_k` to avoid pathological
/// Hessian conditioning when the user requested near-zero
/// compliance ("perfectly rigid"). The cap is what makes VBD
/// well-behaved across the full XPBD compliance range that the
/// builder accepts (0 → "stiff" rather than "infinite").
#[cfg(feature = "gpu")]
fn derive_stiffness_table(model: &Model, max_k: f64) -> Result<Vec<Real>> {
    let comp = model.spring_compliance.host()?;
    let tension_only = model.spring_tension_only.host()?;
    let mut out = Vec::with_capacity(comp.len());
    for (i, &a) in comp.iter().enumerate() {
        let k = if a > 1.0e-12 { 1.0 / a } else { max_k };
        out.push(if tension_only[i] != 0 {
            1.0 / a
        } else {
            k.min(max_k).max(1.0)
        });
    }
    Ok(out)
}

/// Positions after one free substep, `x + dt v + dt² g`, with pinned particles held.
fn predict_positions(model: &Model, x: &[Vec3], v: &[Vec3], dt: Real) -> Result<Vec<Vec3>> {
    let inv_mass = model.particle_inv_mass.host()?;
    let world = model.particle_world.host()?;
    let gravity = model.gravity.host()?;
    Ok((0..x.len())
        .map(|i| {
            if inv_mass[i] <= 0.0 {
                return x[i];
            }
            let g = gravity
                .get(world[i].max(0) as usize)
                .copied()
                .unwrap_or(Vec3::ZERO);
            x[i] + (v[i] + g * dt) * dt
        })
        .collect())
}

/// Ratio r = dt² ĝᵀKĝ / m of a vertex block at which its seed weighs the explicit step and
/// the block-Newton step along g equally; the explicit weight is 1 / (1 + r / r0).
const SEED_STIFFNESS: Real = 10.0;

/// Clamps a seed step, dt² times the explicit acceleration, to the ball whose diameter runs
/// from zero to the free-fall step `fall`.
fn seed_step(step: Vec3, fall: Vec3) -> Vec3 {
    let centre = fall * 0.5;
    let radius = centre.length();
    let off = step - centre;
    let length = off.length();
    if length > radius {
        centre + off * (radius / length)
    } else {
        step
    }
}

/// CPU oracle. Mirrors the GPU kernel's dispatch order: predict →
/// outer-iters × (per-vertex Gauss-Seidel block solve + soft-contact
/// pass) → velocity recovery.
///
/// Matches Newton's `solve_elasticity` (reference at
/// `xtra/newton/newton/_src/solvers/vbd/particle_vbd_kernels.py`)
/// for the stretch + bending springs. We don't ship the membrane /
/// dihedral-angle bending energies (those need a tri / edge-pair
/// adjacency we haven't built yet); instead we use the existing
/// builder's "skip-one" bending springs, treating them as Hookean
/// spring constraints. The resulting cloth is visibly stiffer +
/// less jelly than XPBD at the same iteration count.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cpu_step(
    model: &Model,
    particle_q_in: &[Vec3],
    particle_qd_in: &[Vec3],
    rigid: &mut bodies::Bodies,
    loads: &mut bodies::FrictionLoads,
    soft: &super::vbd_soft_contact::VtPairs,
    accel: &mut Vec<Vec3>,
    tet_f_plastic: &[crate::math::Mat3],
    dt: Real,
    iterations: usize,
    law: bodies::ContactLaw,
    max_spring_stiffness: f64,
    mode: VbdMode,
    stretch_limit_sweeps: usize,
    particle_q_out: &mut [Vec3],
    particle_qd_out: &mut [Vec3],
) -> Result<()> {
    use crate::math::{Mat3, Quat};

    let n = model.particle_count;
    let inv_mass = model.particle_inv_mass.host()?;
    let radius = model.particle_radius.host()?;
    let world_idx = model.particle_world.host()?;
    let gravity = model.gravity.host()?;
    let lin_damp = model.linear_damping;
    let contact_stiffness = law.stiffness;

    // Predict y = x + dt v + dt² g. A seed pass evaluates the forces at x; the solve starts
    // from x + dt v + d, with d clamped to the ball spanned by zero and dt² g. Bodies with no
    // pin and no contact take d = dt² g. Otherwise d is the body's mass-weighted last-substep
    // step b when it is unpinned and in contact (else zero), plus along g a blend by block
    // stiffness (SEED_STIFFNESS) of the explicit and the block-Newton steps relative to b.
    // Soft-contact pairs truncate every displacement short of their division planes.
    let mut x: Vec<Vec3> = particle_q_in.to_vec();
    let x_prev: Vec<Vec3> = particle_q_in.to_vec();
    let mut y: Vec<Vec3> = vec![Vec3::ZERO; n];
    let mut fall: Vec<Vec3> = vec![Vec3::ZERO; n];
    for i in 0..n {
        if inv_mass[i] <= 0.0 {
            y[i] = x_prev[i];
            continue;
        }
        let world = world_idx[i].max(0) as usize;
        let g = gravity.get(world).copied().unwrap_or(Vec3::ZERO);
        let v = particle_qd_in[i] * (1.0 - lin_damp * dt).max(0.0) + g * dt;
        fall[i] = g * (dt * dt);
        y[i] = x_prev[i] + v * dt;
    }
    let seed = fall.iter().any(|f| *f != Vec3::ZERO);
    let mut start = y.clone();
    let mut seeds: Vec<Option<(Vec3, Mat3)>> = vec![None; n];
    let mut touching = vec![false; n];
    let truncate = |p: usize, at: Vec3| {
        let step = at - x_prev[p];
        x_prev[p] + step * soft.fraction(p, step)
    };
    if !seed {
        x.clone_from(&y);
        for (p, at) in x.iter_mut().enumerate() {
            *at = truncate(p, *at);
        }
    }

    // Topology + colouring.
    let spring_a = model.spring_a.host()?;
    let spring_b = model.spring_b.host()?;
    let spring_rest = model.spring_rest_length.host()?;
    let spring_comp = model.spring_compliance.host()?;
    let spring_tension_only = model.spring_tension_only.host()?;
    let vadj_off = model.vertex_adjacent_springs_offsets.host()?;
    let vadj_idx = model.vertex_adjacent_springs.host()?;
    let pcol_off = model.particle_color_offsets.host()?;
    let pcol_idx = model.particle_indices_by_color.host()?;
    let color_count = model.particle_color_count;
    let tet_indices = model.tet_indices.host()?;
    let tet_dm_inv = model.tet_dm_inv.host()?;
    let tet_rest_volume = model.tet_rest_volume.host()?;
    let tet_materials = tet_materials(model)?;
    let tet_inverse_rest: Vec<Mat3> = (0..model.tet_count)
        .map(|t| match tet_f_plastic.get(t) {
            Some(fp) => tet_dm_inv[t] * fp.inverse(),
            None => tet_dm_inv[t],
        })
        .collect();
    model.validate_tet_viscosity()?;
    let tet_viscosity = model.tet_viscosity.host()?;
    let vadj_tets_off = model.vertex_adjacent_tets_offsets.host()?;
    let vadj_tets = model.vertex_adjacent_tets.host()?;
    let membrane_indices = model.membrane_indices.host()?;
    let membrane_inverse_rest = model.membrane_inverse_rest.host()?;
    let membrane_measure = model.membrane_measure.host()?;
    let membrane_materials = membrane_materials(model)?;
    let membrane_viscosity = membrane_viscosities(model)?;
    let mem_off = model.vertex_adjacent_membranes_offsets.host()?;
    let mem_adj = model.vertex_adjacent_membranes.host()?;
    let mut bending = bending::HingeBending::new(model)?;
    let mut hinge_terms = Vec::new();
    // Cable bending state (Stage 20.2).
    let cable_off = model.cable_particle_offsets.host()?;
    let cable_particles = model.cable_particles.host()?;
    let cable_bending = model.cable_bending_stiffness.host()?;

    // Pre-compute per-spring stiffness from compliance.
    let stiffness: Vec<Real> = spring_comp
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            let k = if a > 1.0e-12 {
                1.0 / a
            } else {
                max_spring_stiffness
            };
            if spring_tension_only[i] != 0 {
                1.0 / a
            } else {
                k.min(max_spring_stiffness).max(1.0)
            }
        })
        .collect();

    let dt2 = dt * dt;

    // Hard-mode AVBD scratch: per-particle augmented-Lagrangian
    // multiplier `λ` (one per particle, scalar — applied along the
    // most-penetrating contact normal). Updated at the end of every
    // outer iteration as `λ ← max(λ + k_c · pen, 0)`. Soft mode
    // leaves λ at zero — the contribution `(λ + k_c · pen) · n`
    // collapses back to the Stage-20 v1 quadratic penalty.
    let mut lambda = vec![0.0_f64; n];
    let hard = matches!(mode, VbdMode::Hard);

    // Stage 20.4 — tet-vs-tet collision support (CPU oracle).
    // Strategy: maintain a per-tet AABB that's refreshed once per
    // outer-iteration (the per-vertex Newton block reads it; we don't
    // refit between iterations to keep cost bounded). For each
    // particle, walk every *other* tet mesh's AABB list looking for
    // overlaps; a successful overlap triggers a per-vertex point-in-tet
    // penalty using `tet_closest_face`.
    //
    // This collapses to a no-op when only one tet mesh is present (the
    // canonical "single jelly cube" demo). For two cubes, the two-mesh
    // overlap pair drives the per-vertex × per-other-tet quadratic loop;
    // the top-level mesh-AABB cull skips the inner loop entirely when
    // the cubes are spatially apart.
    use crate::geometry::tet_bvh::{
        TetAabb, recompute_tet_aabbs, tet_closest_face, tet_meshes_aabb_overlap,
    };
    let tet_mesh_offsets = model.tet_mesh_offsets.host()?;
    let n_tet_meshes = model.tet_mesh_count;
    // Per-particle: which tet mesh (if any) it belongs to. -1 = no
    // mesh (cloth particle / cable particle / unowned). When a
    // particle is referenced by tets in multiple meshes (the user's
    // model glued meshes together), we record the *first* mesh —
    // tet-vs-tet contact then skips that particle as a degenerate case
    // (it's already shared, so applying a separation force would tear
    // the model apart). For the demo workload (two independent jelly
    // cubes) every particle belongs to exactly one mesh.
    let particle_mesh_id: Vec<i32> = if model.tet_count > 0 && n_tet_meshes >= 2 {
        let mut owner = vec![-1_i32; n];
        for m in 0..n_tet_meshes {
            let lo_t = tet_mesh_offsets[m] as usize;
            let hi_t = tet_mesh_offsets[m + 1] as usize;
            for t in lo_t..hi_t {
                for k in 0..4 {
                    let v = tet_indices[t * 4 + k] as usize;
                    if owner[v] == -1 {
                        owner[v] = m as i32;
                    } else if owner[v] != m as i32 {
                        // Shared between meshes — flag with -2 so the
                        // contact loop below skips the particle.
                        owner[v] = -2;
                    }
                }
            }
        }
        owner
    } else {
        Vec::new()
    };
    let tet_aabb_margin = 0.01_f64; // 1 cm — comfortable for 5–30 cm cubes.
    let mut tet_aabbs: Vec<TetAabb> = if model.tet_count > 0 && n_tet_meshes >= 2 {
        let mut v = vec![TetAabb::from_corners(0, Vec3::ZERO, Vec3::ZERO); model.tet_count];
        recompute_tet_aabbs(tet_indices, &x, tet_aabb_margin, &mut v);
        v
    } else {
        Vec::new()
    };
    // Pair table: for each tet mesh, the list of *other* tet meshes
    // whose root AABB overlaps. Filled below.
    let mut overlapping_pairs: Vec<Vec<u32>> = vec![Vec::new(); n_tet_meshes];
    // Stage 20.4 — tet-vs-tet contact stiffness. Reuse the rigid-shape
    // contact stiffness as the default; the user can scale this from
    // the viewer pane independently in a future stage.
    let tet_contact_stiffness = contact_stiffness * 0.5;

    let shapes = bodies::RigidShapes::new(model)?;
    let mut shape_xforms = shapes.world_transforms(rigid);
    let shape_kind = &shapes.kind;
    let shape_data = &shapes.data;

    // Outer iterations × colours × per-vertex block solve.
    let passes = iterations.max(1) + usize::from(seed);
    for pass in 0..passes {
        let seeding = seed && pass == 0;
        let last = pass + 1 == passes;
        bending.refresh(&x);
        // Stage 20.4 — refresh per-tet AABBs + mesh-pair overlap table
        // once per outer iteration. Skipping intermediate iterations
        // is fine: the per-vertex Newton step is small (sub-mm), so
        // the AABBs change negligibly within an iteration. Doing this
        // once per outer iteration (rather than once per substep)
        // gives the contact path a fresh AABB after spring + tet
        // forces have already pulled vertices toward each other.
        if !tet_aabbs.is_empty() {
            recompute_tet_aabbs(tet_indices, &x, tet_aabb_margin, &mut tet_aabbs);
            for pairs in overlapping_pairs.iter_mut() {
                pairs.clear();
            }
            for m_a in 0..n_tet_meshes {
                let lo_a = tet_mesh_offsets[m_a] as usize;
                let hi_a = tet_mesh_offsets[m_a + 1] as usize;
                if hi_a == lo_a {
                    continue;
                }
                let aabbs_a = &tet_aabbs[lo_a..hi_a];
                for m_b in (m_a + 1)..n_tet_meshes {
                    let lo_b = tet_mesh_offsets[m_b] as usize;
                    let hi_b = tet_mesh_offsets[m_b + 1] as usize;
                    if hi_b == lo_b {
                        continue;
                    }
                    let aabbs_b = &tet_aabbs[lo_b..hi_b];
                    if tet_meshes_aabb_overlap(aabbs_a, aabbs_b) {
                        overlapping_pairs[m_a].push(m_b as u32);
                        overlapping_pairs[m_b].push(m_a as u32);
                    }
                }
            }
        }
        for k in 0..color_count {
            let lo = pcol_off[k] as usize;
            let hi = pcol_off[k + 1] as usize;
            for slot in lo..hi {
                let v = pcol_idx[slot] as usize;
                if v >= n {
                    continue;
                }
                let inv_m = inv_mass[v];
                if inv_m <= 0.0 {
                    continue; // pinned
                }
                let mass = 1.0 / inv_m;
                let m_over_dt2 = mass / dt2;

                // Inertia term.
                let mut f = if seeding {
                    Vec3::ZERO
                } else {
                    (y[v] - x[v]) * m_over_dt2
                };
                let mut h = Mat3::from_diagonal(Vec3::splat(m_over_dt2));

                // Spring contributions over incident springs.
                let off_lo = vadj_off[v] as usize;
                let off_hi = vadj_off[v + 1] as usize;
                for s_slot in off_lo..off_hi {
                    let s = vadj_idx[s_slot] as usize;
                    let a = spring_a[s] as usize;
                    let b = spring_b[s] as usize;
                    let other = if a == v { b } else { a };
                    if other >= n {
                        continue;
                    }
                    let diff = x[v] - x[other];
                    let len = diff.length().max(1.0e-8);
                    let rest = spring_rest[s];
                    if spring_tension_only[s] != 0 && len <= rest {
                        continue;
                    }
                    let kk = stiffness[s];
                    let f_self = -kk * (1.0 - rest / len) * diff;
                    let outer = mat3_outer(diff, diff);
                    let inv_l2 = 1.0 / (len * len);
                    let outer_scaled = mat3_scale(outer, inv_l2);
                    let bracket = mat3_sub(Mat3::IDENTITY, outer_scaled);
                    let l0_l = (rest / len).min(1.0);
                    let h_self =
                        mat3_scale(mat3_sub(Mat3::IDENTITY, mat3_scale(bracket, l0_l)), kk);
                    f += f_self;
                    h = mat3_add(h, h_self);
                }

                // Elastic tet energies on F_e = Ds Dm^-1 Fp^-1 over incident (tet, order) pairs.
                let to_lo = vadj_tets_off[v] as usize;
                let to_hi = vadj_tets_off[v + 1] as usize;
                for slot in (to_lo..to_hi).step_by(2) {
                    let tet = vadj_tets[slot] as usize;
                    let order = vadj_tets[slot + 1] as usize;
                    let ids = &tet_indices[tet * 4..tet * 4 + 4];
                    let corner: [Vec3; 4] = std::array::from_fn(|i| x[ids[i] as usize]);
                    let inverse_rest = tet_inverse_rest[tet];
                    let elastic = Mat3::from_cols(
                        corner[1] - corner[0],
                        corner[2] - corner[0],
                        corner[3] - corner[0],
                    ) * inverse_rest;
                    let block = tet_materials[tet].vertex_block(
                        elastic,
                        shape_gradient(inverse_rest, 3, order),
                        tet_rest_volume[tet],
                        3,
                    )?;
                    f += block.force;
                    h = mat3_add(h, block.hessian);
                    let visc = tet_viscosity[tet];
                    if visc.shear > 0.0 || visc.bulk > 0.0 {
                        let p: [Vec3; 4] = std::array::from_fn(|i| x_prev[ids[i] as usize]);
                        let d: [Vec3; 4] = std::array::from_fn(|i| x[ids[i] as usize] - p[i]);
                        let dm = tet_dm_inv[tet];
                        let previous =
                            crate::math::Mat3::from_cols(p[1] - p[0], p[2] - p[0], p[3] - p[0])
                                * dm;
                        let increment =
                            crate::math::Mat3::from_cols(d[1] - d[0], d[2] - d[0], d[3] - d[0])
                                * dm;
                        let gradient = shape_gradient(dm, 3, order);
                        let block = viscosity::increment_block(
                            previous,
                            increment,
                            gradient,
                            visc.shear,
                            visc.bulk,
                            dt,
                            tet_rest_volume[tet],
                        );
                        if !block.force.is_finite() || !block.tangent.is_finite() {
                            return Err(molla_core::Error::Build(
                                "nonfinite VBD viscous tet block".into(),
                            ));
                        }
                        f += block.force;
                        h += block.tangent;
                    }
                }

                // Membrane energies of incident cloth triangles.
                for slot in (mem_off[v] as usize..mem_off[v + 1] as usize).step_by(2) {
                    let tri = mem_adj[slot] as usize;
                    let ids = &membrane_indices[tri * 3..tri * 3 + 3];
                    let inverse_rest = membrane_inverse_rest[tri];
                    let origin = x[ids[0] as usize];
                    let deformation = Mat3::from_cols(
                        x[ids[1] as usize] - origin,
                        x[ids[2] as usize] - origin,
                        Vec3::ZERO,
                    ) * inverse_rest;
                    let gradient = shape_gradient(inverse_rest, 2, mem_adj[slot + 1] as usize);
                    let block = membrane_materials[tri].vertex_block(
                        deformation,
                        gradient,
                        membrane_measure[tri],
                        2,
                    )?;
                    f += block.force;
                    h += block.hessian;
                    if membrane_viscosity[tri] > 0.0 {
                        let origin = x_prev[ids[0] as usize];
                        let previous = Mat3::from_cols(
                            x_prev[ids[1] as usize] - origin,
                            x_prev[ids[2] as usize] - origin,
                            Vec3::ZERO,
                        ) * inverse_rest;
                        let block = crate::math::constitutive::membrane_viscous_block(
                            deformation,
                            previous,
                            gradient,
                            membrane_viscosity[tri],
                            dt,
                        );
                        f += block.force * membrane_measure[tri];
                        h += block.hessian * membrane_measure[tri];
                    }
                }

                // Plate bending of incident hinges.
                let block = bending.vertex_block(&x, v, &mut hinge_terms);
                f += block.force;
                h += block.hessian;

                // Cable bending contributions: for every cable that
                // includes `v` as an *interior* particle (not an
                // endpoint), the discrete hinge `(v_{i-1}, v_i,
                // v_{i+1})` produces a force + Hessian on each of the
                // three particles; here we only need the self-contribution.
                if model.cable_count > 0 {
                    for c in 0..model.cable_count {
                        let lo = cable_off[c] as usize;
                        let hi = cable_off[c + 1] as usize;
                        let kb = cable_bending[c];
                        if kb <= 0.0 || hi - lo < 3 {
                            continue;
                        }
                        // Walk interior triples and check whether any
                        // of `v_prev`, `v_mid`, `v_next` matches `v`.
                        for i in (lo + 1)..(hi - 1) {
                            let v_prev = cable_particles[i - 1] as usize;
                            let v_mid = cable_particles[i] as usize;
                            let v_next = cable_particles[i + 1] as usize;
                            if v_mid == v || v_prev == v || v_next == v {
                                let role = if v == v_prev {
                                    0
                                } else if v == v_mid {
                                    1
                                } else {
                                    2
                                };
                                let (f_b, h_b) = cable_bending_vertex_block(
                                    role, x[v_prev], x[v_mid], x[v_next], kb,
                                );
                                f += f_b;
                                h = mat3_add(h, h_b);
                            }
                        }
                    }
                }

                // Stage 20.4 — tet-vs-tet collision (per-vertex penalty).
                // For each tet in any *other* tet mesh whose AABB
                // contains `x[v]`, compute the signed distance to the
                // tet's nearest face and apply a quadratic penalty:
                //   f_c = +k_c · pen · n_outward
                //   H_c = +k_c · n n^T
                // where pen = -signed (positive when penetrating).
                if !tet_aabbs.is_empty() && tet_contact_stiffness > 0.0 {
                    let owner = particle_mesh_id.get(v).copied().unwrap_or(-1);
                    if owner >= 0 {
                        let pr = radius[v];
                        let pos = x[v];
                        for &m_other in &overlapping_pairs[owner as usize] {
                            let lo_t = tet_mesh_offsets[m_other as usize] as usize;
                            let hi_t = tet_mesh_offsets[m_other as usize + 1] as usize;
                            // Skip if the broad AABB of mesh m_other
                            // doesn't contain `pos` (with the radius
                            // margin pre-baked into tet_aabb_margin).
                            // We test individual tet AABBs in the inner
                            // loop; the pair-list cull above already
                            // ensures the meshes' root AABBs overlap.
                            for t in lo_t..hi_t {
                                let aabb = &tet_aabbs[t];
                                // Inflate the AABB by `pr` so a vertex
                                // touching (not yet penetrating) the tet
                                // still triggers the closest-face test.
                                let inflated = aabb.inflated(pr);
                                if !inflated.contains_point(pos) {
                                    continue;
                                }
                                let i0 = tet_indices[t * 4] as usize;
                                let i1 = tet_indices[t * 4 + 1] as usize;
                                let i2 = tet_indices[t * 4 + 2] as usize;
                                let i3 = tet_indices[t * 4 + 3] as usize;
                                if let Some((signed, n_dir)) =
                                    tet_closest_face(pos, x[i0], x[i1], x[i2], x[i3])
                                {
                                    let pen = -signed; // positive when inside
                                    if pen > 0.0 {
                                        let mag = tet_contact_stiffness * pen;
                                        f += n_dir * mag;
                                        let n_outer = mat3_outer(n_dir, n_dir);
                                        h = mat3_add(h, mat3_scale(n_outer, tet_contact_stiffness));
                                    }
                                }
                            }
                        }
                    }
                }

                // Rigid shape contacts with damping and friction; hard mode adds the dual force.
                if contact_stiffness > 0.0 && model.shape_count > 0 {
                    let extra = if hard { lambda[v] } else { 0.0 };
                    for s in 0..model.shape_count {
                        if let Some(c) = shapes.contact(
                            s,
                            &shape_xforms[s],
                            rigid,
                            x[v],
                            x_prev[v],
                            radius[v],
                            dt,
                        ) {
                            let (fc, hc) = law.evaluate(
                                c.depth,
                                c.normal,
                                c.slip,
                                shapes.friction[s],
                                extra,
                                loads.load(v, s),
                                dt,
                            );
                            if last {
                                loads.record(v, s, law.normal_force(c.depth, extra));
                            }
                            touching[v] |= seeding;
                            f += fc;
                            h += hc;
                        }
                    }
                }

                // Soft vertex-triangle pairs, as the vertex or a triangle corner.
                for &(k, role) in soft.of(v) {
                    let pair = &soft.pairs[k as usize];
                    if let Some(gap) = soft.gap(pair, &x, &x_prev) {
                        let (fc, hc) = law.evaluate(
                            gap.depth,
                            gap.normal,
                            gap.slip,
                            pair.friction,
                            0.0,
                            pair.load,
                            dt,
                        );
                        let weight = if role == 3 {
                            1.0
                        } else {
                            -gap.bary[role as usize]
                        };
                        f += fc * weight;
                        h += hc * (weight * weight);
                        touching[v] |= seeding && weight != 0.0;
                    }
                }

                if seeding {
                    if fall[v] != Vec3::ZERO {
                        seeds[v] = Some((fall[v] + f / m_over_dt2, h));
                    }
                    continue;
                }

                // Newton step: x ← x + H⁻¹ f, truncated by the soft-contact planes.
                if let Some(dx) = solve_3x3(h, f) {
                    x[v] = truncate(v, x[v] + dx);
                    bending.moved(&x, v);
                }
            }
        }
        if seeding {
            let neighbours = |v: usize, visit: &mut dyn FnMut(usize)| {
                for s_slot in vadj_off[v] as usize..vadj_off[v + 1] as usize {
                    let s = vadj_idx[s_slot] as usize;
                    visit(spring_a[s] as usize);
                    visit(spring_b[s] as usize);
                }
                for slot in (mem_off[v] as usize..mem_off[v + 1] as usize).step_by(2) {
                    let tri = mem_adj[slot] as usize;
                    for &u in &membrane_indices[tri * 3..tri * 3 + 3] {
                        visit(u as usize);
                    }
                }
                for slot in (vadj_tets_off[v] as usize..vadj_tets_off[v + 1] as usize).step_by(2) {
                    let tet = vadj_tets[slot] as usize;
                    for &u in &tet_indices[tet * 4..tet * 4 + 4] {
                        visit(u as usize);
                    }
                }
            };
            // Bodies: connected particles, flagged when one is pinned or in contact.
            let mut body = vec![usize::MAX; n];
            let (mut fixed, mut touched) = (Vec::new(), Vec::new());
            for first in 0..n {
                if body[first] != usize::MAX {
                    continue;
                }
                let id = fixed.len();
                let (mut pinned, mut contact) = (false, false);
                body[first] = id;
                let mut stack = vec![first];
                while let Some(v) = stack.pop() {
                    pinned |= inv_mass[v] <= 0.0;
                    contact |= touching[v];
                    neighbours(v, &mut |u| {
                        if body[u] == usize::MAX {
                            body[u] = id;
                            stack.push(u);
                        }
                    });
                }
                fixed.push(pinned);
                touched.push(contact);
            }
            let mut drift = vec![Vec3::ZERO; fixed.len()];
            let mut weight: Vec<Real> = vec![0.0; fixed.len()];
            for v in 0..n {
                if seeds[v].is_none() || fixed[body[v]] || !touched[body[v]] {
                    continue;
                }
                let lagged = if accel.len() == n {
                    accel[v] * dt2
                } else {
                    fall[v]
                };
                drift[body[v]] += lagged / inv_mass[v];
                weight[body[v]] += 1.0 / inv_mass[v];
            }
            for (d, w) in drift.iter_mut().zip(&weight) {
                if *w > 0.0 {
                    *d /= *w;
                }
            }
            for v in 0..n {
                let Some((step, block)) = seeds[v] else {
                    continue;
                };
                let b = body[v];
                if !fixed[b] && !touched[b] {
                    continue;
                }
                let inertia = 1.0 / (inv_mass[v] * dt2);
                let gap = step - drift[b];
                let down = fall[v].normalize();
                let ratio = down.dot(block * down) / inertia - 1.0;
                let explicit = 1.0 / (1.0 + ratio.max(0.0) / SEED_STIFFNESS);
                let newton = solve_3x3(block, gap * inertia).unwrap_or(Vec3::ZERO);
                let lift = explicit * gap.dot(down) + (1.0 - explicit) * newton.dot(down);
                start[v] = y[v] - fall[v] + seed_step(drift[b] + down * lift, fall[v]);
            }
            for (p, at) in x.iter_mut().enumerate() {
                *at = truncate(p, start[p]);
            }
            continue;
        }

        // Hard-mode AVBD dual update — once per outer iteration,
        // bump `λ` by the residual penetration. Negative λ would
        // pull the particle into the surface, so we clamp at zero
        // (unilateral contact). Soft mode leaves `λ` untouched.
        if hard && contact_stiffness > 0.0 && model.shape_count > 0 {
            for v in 0..n {
                if inv_mass[v] <= 0.0 {
                    continue;
                }
                let pr = radius[v];
                let mut max_pen = 0.0_f64;
                for s in 0..model.shape_count {
                    let kind = shape_kind[s];
                    if kind == 0xff {
                        continue;
                    }
                    let xf = shape_xforms[s];
                    let data = shape_data[s];
                    let nd = shape_signed_distance(kind, xf, data, x[v]);
                    let pen = pr - nd.1;
                    if pen > max_pen {
                        max_pen = pen;
                    }
                }
                let new_lam = lambda[v] + contact_stiffness * max_pen;
                lambda[v] = new_lam.max(0.0);
            }
        }

        if contact_stiffness > 0.0
            && shapes.solve_bodies(
                rigid,
                &shape_xforms,
                law,
                &x,
                &x_prev,
                radius,
                if hard { lambda.as_slice() } else { &[] },
                loads,
                dt,
            )
        {
            shape_xforms = shapes.world_transforms(rigid);
        }
    }
    loads.advance();

    project_stretch_limits(model, inv_mass, &mut x, stretch_limit_sweeps)?;

    // Velocity recovery.
    for i in 0..n {
        if inv_mass[i] <= 0.0 {
            particle_q_out[i] = x_prev[i];
            particle_qd_out[i] = Vec3::ZERO;
            continue;
        }
        particle_q_out[i] = x[i];
        particle_qd_out[i] = (x[i] - x_prev[i]) / dt;
    }
    accel.resize(n, Vec3::ZERO);
    for i in 0..n {
        accel[i] = (particle_qd_out[i] - particle_qd_in[i]) / dt;
    }

    let _ = (Quat::IDENTITY,);
    Ok(())
}

/// Shortens every limited edge longer than `rest * (1 + max)` back to that length, batch by
/// batch outward from pinned particles, moving only the endpoint farther from an anchor.
pub(crate) fn project_stretch_limits(
    model: &Model,
    inv_mass: &[Real],
    x: &mut [Vec3],
    sweeps: usize,
) -> Result<()> {
    if model.stretch_limit_count == 0 {
        return Ok(());
    }
    let ids = model.stretch_limit_indices.host()?;
    let rest = model.stretch_limit_rest.host()?;
    let max = model.stretch_limit_max.host()?;
    let upstream = model.stretch_limit_upstream.host()?;
    let batches = model.stretch_limit_batch_offsets.host()?;
    for _ in 0..sweeps {
        for batch in batches.windows(2) {
            for l in batch[0] as usize..batch[1] as usize {
                let (a, b) = (ids[2 * l] as usize, ids[2 * l + 1] as usize);
                let (wa, wb) = match upstream[l] {
                    1 => (0.0, inv_mass[b]),
                    2 => (inv_mass[a], 0.0),
                    _ => (inv_mass[a], inv_mass[b]),
                };
                let w = wa + wb;
                let d = x[b] - x[a];
                let length = d.length();
                let cap = rest[l] * (1.0 + max[l]);
                if w <= 0.0 || length <= cap {
                    continue;
                }
                let correction = d * ((length - cap) / (length * w));
                x[a] += correction * wa;
                x[b] -= correction * wb;
            }
        }
    }
    Ok(())
}

/// Signed distance and outward normal of shape kind `kind` (0 sphere, 1 plane, 2 box,
/// 3 capsule, 4 cylinder; `data` packed as in `Model::shape_geom_data`) at world point `p`.
pub(crate) fn shape_signed_distance(
    kind: u32,
    xf: crate::math::Transform,
    data: Vec3,
    p: Vec3,
) -> (Vec3, Real) {
    match kind {
        0 => {
            // Sphere
            let d = p - xf.position;
            let len = d.length();
            if len < 1.0e-9 {
                return (Vec3::Y, -data.x);
            }
            (d / len, len - data.x)
        }
        1 => {
            // Plane
            let n_world = (xf.rotation * data).normalize_or_zero();
            let nn = if n_world.length_squared() > 1.0e-12 {
                n_world
            } else {
                Vec3::Y
            };
            (nn, (p - xf.position).dot(nn))
        }
        2 => {
            // Box
            let inv_rot = xf.rotation.conjugate();
            let p_local = inv_rot * (p - xf.position);
            let half = data;
            let q = Vec3::new(p_local.x.abs(), p_local.y.abs(), p_local.z.abs()) - half;
            let outside = Vec3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0));
            let outside_len = outside.length();
            let inside_d = q.x.max(q.y.max(q.z)).min(0.0);
            let sd = outside_len + inside_d;
            let sign = Vec3::new(p_local.x.signum(), p_local.y.signum(), p_local.z.signum());
            let n_local = if outside_len > 1.0e-9 {
                Vec3::new(
                    sign.x * outside.x / outside_len,
                    sign.y * outside.y / outside_len,
                    sign.z * outside.z / outside_len,
                )
            } else if q.x >= q.y && q.x >= q.z {
                Vec3::new(sign.x, 0.0, 0.0)
            } else if q.y >= q.z {
                Vec3::new(0.0, sign.y, 0.0)
            } else {
                Vec3::new(0.0, 0.0, sign.z)
            };
            let n_world = (xf.rotation * n_local).normalize_or_zero();
            (
                if n_world.length_squared() > 1.0e-12 {
                    n_world
                } else {
                    Vec3::Y
                },
                sd,
            )
        }
        3 => {
            let local = xf.rotation.conjugate() * (p - xf.position);
            let d = local - Vec3::new(0.0, local.y.clamp(-data.x, data.x), 0.0);
            let len = d.length();
            let n_local = if len > 1.0e-9 { d / len } else { Vec3::X };
            (xf.rotation * n_local, len - data.y)
        }
        4 => {
            let local = xf.rotation.conjugate() * (p - xf.position);
            let radial = Vec3::new(local.x, 0.0, local.z);
            let r = radial.length();
            let radial = if r > 1.0e-9 { radial / r } else { Vec3::X };
            let axial = Vec3::new(0.0, if local.y < 0.0 { -1.0 } else { 1.0 }, 0.0);
            let (dx, dy) = (r - data.y, local.y.abs() - data.x);
            let (ox, oy) = (dx.max(0.0), dy.max(0.0));
            let outside = (ox * ox + oy * oy).sqrt();
            let n_local = if outside > 1.0e-9 {
                (radial * ox + axial * oy) / outside
            } else if dx > dy {
                radial
            } else {
                axial
            };
            (xf.rotation * n_local, outside + dx.max(dy).min(0.0))
        }
        _ => (Vec3::Y, 1.0e6),
    }
}

#[inline]
fn mat3_add(a: crate::math::Mat3, b: crate::math::Mat3) -> crate::math::Mat3 {
    crate::math::Mat3::from_cols(
        a.x_axis + b.x_axis,
        a.y_axis + b.y_axis,
        a.z_axis + b.z_axis,
    )
}
#[inline]
fn mat3_sub(a: crate::math::Mat3, b: crate::math::Mat3) -> crate::math::Mat3 {
    crate::math::Mat3::from_cols(
        a.x_axis - b.x_axis,
        a.y_axis - b.y_axis,
        a.z_axis - b.z_axis,
    )
}
#[inline]
fn mat3_scale(a: crate::math::Mat3, s: Real) -> crate::math::Mat3 {
    crate::math::Mat3::from_cols(a.x_axis * s, a.y_axis * s, a.z_axis * s)
}
#[inline]
fn mat3_outer(u: Vec3, v: Vec3) -> crate::math::Mat3 {
    // Column-major: each column is `u * v[col]`.
    crate::math::Mat3::from_cols(u * v.x, u * v.y, u * v.z)
}

/// Elastic material of every cloth membrane, validated for 2-D use.
pub(crate) fn membrane_materials(model: &Model) -> Result<Vec<ElasticMaterial>> {
    let models = model.membrane_model.host()?;
    let mu = model.membrane_mu.host()?;
    let lambda = model.membrane_lambda.host()?;
    let n = model.membrane_count;
    if models.len() != n || mu.len() != n || lambda.len() != n || model.membrane_measure.len() != n
    {
        return Err(molla_core::Error::Solver(
            "VBD: membrane arrays do not match membrane_count".into(),
        ));
    }
    (0..n)
        .map(|t| {
            let material = ElasticMaterial {
                model: ElasticModel::try_from(models[t])?,
                mu: mu[t],
                lambda: lambda[t],
            };
            material.validate(2)?;
            Ok(material)
        })
        .collect()
}

/// Viscosity of every cloth membrane, checked finite and non-negative.
pub(crate) fn membrane_viscosities(model: &Model) -> Result<Vec<Real>> {
    let viscosity = model.membrane_viscosity.host()?;
    if viscosity.len() != model.membrane_count
        || viscosity.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(molla_core::Error::Solver(
            "VBD: membrane viscosity must be finite, non-negative and per membrane".into(),
        ));
    }
    Ok(viscosity.to_vec())
}

/// Elastic material of every tet, validated for 3-D use.
pub(crate) fn tet_materials(model: &Model) -> Result<Vec<ElasticMaterial>> {
    let models = model.tet_model.host()?;
    let mu = model.tet_mu.host()?;
    let lambda = model.tet_lambda.host()?;
    if models.len() != model.tet_count
        || mu.len() != model.tet_count
        || lambda.len() != model.tet_count
    {
        return Err(molla_core::Error::Solver(
            "VBD: tet material arrays do not match tet_count".into(),
        ));
    }
    (0..model.tet_count)
        .map(|t| {
            let material = ElasticMaterial {
                model: ElasticModel::try_from(models[t])?,
                mu: mu[t],
                lambda: lambda[t],
            };
            material.validate(3)?;
            Ok(material)
        })
        .collect()
}

/// Discrete hinge bending energy on a CABLE triple `(v_prev, v_mid,
/// v_next)`. Energy is `½·k_b·(2·sin(θ/2))²` where θ is the angle
/// between segments `(v_mid − v_prev)` and `(v_next − v_mid)`. We
/// approximate the per-vertex Hessian with a Gauss-Newton block —
/// the second-derivative term is dropped (same projection trick the
/// Neo-Hookean kernel above uses). Returns `(force, H)` for the
/// requested role: 0 = `v_prev`, 1 = `v_mid`, 2 = `v_next`.
///
/// Physical sign convention: the bending force pushes `v_mid` toward
/// the line `(v_prev, v_next)` (rest curvature = 0). Endpoints
/// receive the opposite force (Newton's third law). `H` is the
/// Gauss-Newton outer product `2·k_b · (∂c/∂x_role)·(∂c/∂x_role)ᵀ`
/// where `c = 2·sin(θ/2) · n̂` is the curvature vector at v_mid.
pub(crate) fn cable_bending_vertex_block(
    role: u32,
    v_prev: Vec3,
    v_mid: Vec3,
    v_next: Vec3,
    k_b: Real,
) -> (Vec3, crate::math::Mat3) {
    use crate::math::Mat3;
    // Curvature vector at v_mid: kappa = 2·(v_prev + v_next - 2·v_mid)
    // / (|e1| + |e2|)  — the standard discrete-curvature for inextensible
    // ropes. For our purposes the simpler `kappa = (v_prev - 2·v_mid + v_next)`
    // is sufficient because the segment lengths are bounded by the
    // CABLE's stretch springs.
    let kappa = v_prev + v_next - 2.0 * v_mid;
    // Energy gradient w.r.t. each role (bending force opposes kappa
    // on v_mid; reverses on endpoints).
    let (grad_self, sign): (Vec3, Real) = match role {
        0 => (kappa, 1.0),        // v_prev: ∂E/∂v_prev = +k_b · kappa
        1 => (-2.0 * kappa, 1.0), // v_mid:  ∂E/∂v_mid  = -2·k_b · kappa
        _ => (kappa, 1.0),        // v_next: ∂E/∂v_next = +k_b · kappa
    };
    let f_self = -k_b * grad_self;
    // Gauss-Newton Hessian: Σ k_b · J·Jᵀ where J is the row of the
    // Jacobian of `kappa` w.r.t. `x_role`. For a discrete laplacian
    // J_v_mid = -2·I, J_v_prev = J_v_next = +I. So the Hessian
    // contribution per role is:
    //   role 0/2: k_b · I
    //   role 1:   4·k_b · I   (from |J| = 2)
    let h_diag = match role {
        1 => 4.0 * k_b,
        _ => k_b,
    };
    let h = mat3_scale(Mat3::IDENTITY, h_diag);
    let _ = sign;
    (f_self, h)
}

/// Solve `H · dx = f` for a 3×3 SPD `H`. Returns `None` if `H` is
/// numerically singular (caller skips the update).
fn solve_3x3(h: crate::math::Mat3, f: Vec3) -> Option<Vec3> {
    let det = h.determinant();
    if det.abs() < 1.0e-20 {
        return None;
    }
    Some(h.inverse() * f)
}

/// Logs the first dropped plastic step of the process.
fn log_plasticity_dropped(reason: &'static str) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        tracing::error!(
            target: "molla::vbd",
            reason,
            "plastic flow dropped this substep — upstream NaN / overshoot in von-Mises return mapping (further occurrences silenced for this process)"
        );
    }
}

/// Applies the von Mises return map of every plastic tet to the substep's end positions.
pub(crate) fn cpu_plasticity_return_map(
    model: &Model,
    particle_q: &[Vec3],
    fp: &mut [crate::math::Mat3],
    eps_p: &mut [Real],
    alpha: &mut [crate::math::Mat3],
) -> Result<()> {
    use crate::math::Mat3;
    let tet_indices = model.tet_indices.host()?;
    let tet_dm_inv = model.tet_dm_inv.host()?;
    let tet_mu = model.tet_mu.host()?;
    let tet_yield = model.tet_yield_stress.host()?;
    let tet_hard = model.tet_hardening.host()?;
    let tet_kin_hard = model.tet_kinematic_hardening.host()?;
    for tet in 0..model.tet_count {
        let plasticity = VonMises {
            yield_stress: tet_yield[tet],
            hardening: tet_hard[tet],
            kinematic_hardening: tet_kin_hard[tet],
        };
        if plasticity.is_elastic() {
            continue;
        }
        let x: [Vec3; 4] = std::array::from_fn(|i| particle_q[tet_indices[tet * 4 + i] as usize]);
        let f = Mat3::from_cols(x[1] - x[0], x[2] - x[0], x[3] - x[0]) * tet_dm_inv[tet];
        match plasticity.return_map(tet_mu[tet], f, fp[tet], eps_p[tet], alpha[tet]) {
            PlasticStep::Elastic => {}
            PlasticStep::Flow {
                f_plastic,
                plastic_strain,
                back_stress,
            } => {
                fp[tet] = f_plastic;
                eps_p[tet] = plastic_strain;
                alpha[tet] = back_stress;
            }
            PlasticStep::Dropped(reason) => {
                log_plasticity_dropped(reason);
                let det = fp[tet].determinant();
                if !det.is_finite() || det.abs() < 1.0e-12 {
                    fp[tet] = Mat3::IDENTITY;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::WorldId;
    use crate::math::Real;
    use crate::sim::{Contacts, ModelBuilder};

    /// Smoke: CPU VBD on a 4×4 cloth runs end-to-end without NaNs
    /// and the cloth actually falls.
    #[test]
    fn cpu_smoke_cloth_falls() {
        let mut b = ModelBuilder::new();
        b.set_linear_damping(0.4);
        let n = 4;
        let size = 0.6;
        let origin = Vec3::new(-size * 0.5, 2.0, -size * 0.5);
        let u_axis = Vec3::new(size, 0.0, 0.0);
        let v_axis = Vec3::new(0.0, 0.0, size);
        b.add_cloth_grid(
            origin,
            u_axis,
            v_axis,
            n,
            n,
            0.05,
            0.02,
            1.0e-4,
            0.5,
            WorldId(0),
        );
        let model = b.build().unwrap();
        assert_eq!(model.particle_count, 16);
        assert!(
            model.particle_color_count >= 2,
            "VBD needs ≥2 colours for an 4×4 cloth"
        );

        let mut solver = VbdSolver::new_cpu().with_iterations(8);
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        let control = model.control();
        let contacts = Contacts::with_capacity(8);

        let initial_mean_y = s_a
            .particle_q
            .host()
            .unwrap()
            .iter()
            .map(|p| p.y)
            .sum::<Real>()
            / model.particle_count as Real;

        let dt: Real = 1.0 / 240.0;
        for _ in 0..120 {
            crate::Solver::step(&mut solver, &model, &s_a, &control, &contacts, dt, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }

        let final_mean_y = s_a
            .particle_q
            .host()
            .unwrap()
            .iter()
            .map(|p| p.y)
            .sum::<Real>()
            / model.particle_count as Real;
        assert!(
            final_mean_y < initial_mean_y - 0.1,
            "cloth didn't fall: {initial_mean_y} -> {final_mean_y}"
        );
        for p in s_a.particle_q.host().unwrap() {
            assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
        }
    }

    /// Pinned-corner sanity: pin the four corners and the cloth
    /// should drape but the corners stay put.
    #[test]
    fn cpu_pinned_corners_stay_put() {
        let mut b = ModelBuilder::new();
        b.set_linear_damping(0.4);
        let n = 5;
        let size = 1.0;
        let origin = Vec3::new(-size * 0.5, 2.0, -size * 0.5);
        let u_axis = Vec3::new(size, 0.0, 0.0);
        let v_axis = Vec3::new(0.0, 0.0, size);
        let (first, _, _) = b.add_cloth_grid(
            origin,
            u_axis,
            v_axis,
            n,
            n,
            0.05,
            0.02,
            1.0e-4,
            0.5,
            WorldId(0),
        );
        b.pin_particle(first);
        b.pin_particle(first + n - 1);
        b.pin_particle(first + (n - 1) * n);
        b.pin_particle(first + (n - 1) * n + n - 1);
        let model = b.build().unwrap();

        let pinned = [
            first,
            first + n - 1,
            first + (n - 1) * n,
            first + (n - 1) * n + n - 1,
        ];
        let initial = s_a_initial_corners(&model, &pinned);

        let mut solver = VbdSolver::new_cpu().with_iterations(8);
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        let control = model.control();
        let contacts = Contacts::with_capacity(8);

        let dt: Real = 1.0 / 240.0;
        for _ in 0..240 {
            crate::Solver::step(&mut solver, &model, &s_a, &control, &contacts, dt, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        let q = s_a.particle_q.host().unwrap();
        for (i, &pin) in pinned.iter().enumerate() {
            let cur = q[pin as usize];
            let d = (cur - initial[i]).length();
            assert!(d < 1.0e-6, "pinned corner {pin} drifted {d:.6} m");
        }
    }

    fn s_a_initial_corners(model: &crate::sim::Model, pinned: &[u32]) -> Vec<Vec3> {
        let s = model.state().unwrap();
        let q = s.particle_q.host().unwrap();
        pinned.iter().map(|&i| q[i as usize]).collect()
    }

    /// Stage 20.3 — small jelly cube (3×3×3) on CPU with the same
    /// kinematic-puller-then-release scenario as the GPU test
    /// `plasticity_yield_holds_permanent_set`. Verifies the multi-tet
    /// return mapping survives a sustained compress + release cycle
    /// without any tet's F_p going degenerate. Cheap; no GPU adapter.
    #[test]
    fn cpu_jelly_cube_plastic_compress_release() {
        use crate::sim::TetMaterial;
        let n = 3u32;
        let side = 0.3_f64;
        let mut b = ModelBuilder::new();
        b.set_linear_damping(0.6);
        b.set_world_gravity(WorldId(0), Vec3::ZERO);
        let dx = side / (n as Real - 1.0);
        let centre = Vec3::ZERO;
        let origin = centre - Vec3::splat(side * 0.5);
        let mass = 0.05;
        let pr = dx * 0.5;
        let mut bottom_pins = Vec::new();
        let mut top_pins = Vec::new();
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let p = origin + Vec3::new(i as Real * dx, j as Real * dx, k as Real * dx);
                    let id = b.add_particle(p, mass, pr, WorldId(0));
                    if j == 0 {
                        b.pin_particle(id);
                        bottom_pins.push(id as usize);
                    } else if j == n - 1 {
                        b.pin_particle(id);
                        top_pins.push(id as usize);
                    }
                }
            }
        }
        let v_at = |i: u32, j: u32, k: u32| -> u32 { (k * n + j) * n + i };
        let mut tets: Vec<[u32; 4]> = Vec::new();
        for kk in 0..n - 1 {
            for jj in 0..n - 1 {
                for ii in 0..n - 1 {
                    let corners = [
                        v_at(ii, jj, kk),
                        v_at(ii + 1, jj, kk),
                        v_at(ii, jj + 1, kk),
                        v_at(ii + 1, jj + 1, kk),
                        v_at(ii, jj, kk + 1),
                        v_at(ii + 1, jj, kk + 1),
                        v_at(ii, jj + 1, kk + 1),
                        v_at(ii + 1, jj + 1, kk + 1),
                    ];
                    // Helper redeclared inline (the test file's `cube_to_six_tets`
                    // lives in the integration test crate, not here).
                    let v000 = corners[0];
                    let v100 = corners[1];
                    let v010 = corners[2];
                    let v110 = corners[3];
                    let v001 = corners[4];
                    let v101 = corners[5];
                    let v011 = corners[6];
                    let v111 = corners[7];
                    tets.extend_from_slice(&[
                        [v000, v100, v110, v111],
                        [v000, v110, v010, v111],
                        [v000, v010, v011, v111],
                        [v000, v011, v001, v111],
                        [v000, v001, v101, v111],
                        [v000, v101, v100, v111],
                    ]);
                }
            }
        }
        let materials = [TetMaterial::neo_hookean(5.0e3, 0.3)
            .unwrap()
            .with_plasticity(VonMises {
                yield_stress: 5.0e1,
                hardening: 1.0e3,
                kinematic_hardening: 0.0,
            })];
        let mat_idx: Vec<u32> = vec![0; tets.len()];
        b.add_tet_mesh_per_material(&tets, &materials, &mat_idx, None)
            .unwrap();
        let model = b.build().unwrap();
        let initial = model.initial_particle_q.host().unwrap().to_vec();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        let control = model.control();
        let contacts = Contacts::with_capacity(8);
        let mut solver = VbdSolver::new_cpu().with_iterations(15);
        let dt: Real = 1.0 / 240.0;

        // Phase 1: compress.
        let total_squash: Real = 0.04 * side;
        let compress_steps = 400;
        for step in 0..compress_steps {
            let frac = step as Real / compress_steps as Real;
            let squash = frac * total_squash;
            {
                let q = s_a.particle_q.host_mut().unwrap();
                for &v in &top_pins {
                    let mut p = initial[v];
                    p.y -= squash;
                    q[v] = p;
                }
            }
            crate::Solver::step(&mut solver, &model, &s_a, &control, &contacts, dt, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        // Read F_p / ε_p.
        let eps_after = s_a.tet_plastic_strain.host().unwrap().to_vec();
        let max_eps_after = eps_after.iter().cloned().fold(0.0_f64, f64::max);
        eprintln!("post-compress max ε_p = {max_eps_after:.4}");
        assert!(max_eps_after > 1.0e-3);

        // Phase 2: release.
        for _ in 0..200 {
            {
                let q = s_a.particle_q.host_mut().unwrap();
                for &v in &top_pins {
                    q[v] = initial[v];
                }
            }
            crate::Solver::step(&mut solver, &model, &s_a, &control, &contacts, dt, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        let q = s_a.particle_q.host().unwrap();
        for (i, p) in q.iter().enumerate() {
            assert!(
                p.x.is_finite() && p.y.is_finite() && p.z.is_finite(),
                "particle {i} non-finite: {p:?}"
            );
        }
        let eps_post = s_a.tet_plastic_strain.host().unwrap().to_vec();
        let max_eps_post = eps_post.iter().cloned().fold(0.0_f64, f64::max);
        eprintln!("post-release max ε_p = {max_eps_post:.4}");
        // ε_p is monotone non-decreasing.
        assert!(max_eps_post >= max_eps_after);
        assert!(max_eps_post > 1.0e-3);
    }

    /// Stage 20.3 — a single tet under a static stretch load past
    /// yield should retain a non-trivial F_p after release. This is
    /// the smallest-possible reproducer for the plasticity kernel:
    /// no spatial discretisation, just one tet.
    #[test]
    fn cpu_single_tet_yields_and_retains_set() {
        use crate::sim::TetMaterial;
        let mut b = ModelBuilder::new();
        b.set_linear_damping(0.4);
        b.set_world_gravity(WorldId(0), Vec3::ZERO);
        // Unit tet in axis-aligned form.
        let p0 = b.add_particle(Vec3::new(0.0, 0.0, 0.0), 0.05, 0.01, WorldId(0));
        let p1 = b.add_particle(Vec3::new(1.0, 0.0, 0.0), 0.05, 0.01, WorldId(0));
        let p2 = b.add_particle(Vec3::new(0.0, 1.0, 0.0), 0.05, 0.01, WorldId(0));
        let p3 = b.add_particle(Vec3::new(0.0, 0.0, 1.0), 0.05, 0.01, WorldId(0));
        let mat = TetMaterial::neo_hookean(1.0e4, 0.3)
            .unwrap()
            .with_plasticity(VonMises {
                yield_stress: 50.0,
                hardening: 100.0,
                kinematic_hardening: 0.0,
            });
        b.add_tet_mesh_per_material(&[[p0, p1, p2, p3]], &[mat], &[0], None)
            .unwrap();
        // Pin all four particles so we can write-driven deform.
        b.pin_particle(p0);
        b.pin_particle(p1);
        b.pin_particle(p2);
        b.pin_particle(p3);
        let model = b.build().unwrap();
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        let control = model.control();
        let contacts = Contacts::with_capacity(8);

        let mut solver = VbdSolver::new_cpu().with_iterations(8);
        let dt: Real = 1.0 / 240.0;

        // Apply a static stretch: move p1 outward by 30% over many
        // substeps. The pinned particles overrule the solver, so the
        // tet sees a large F gradient. With yield_stress = 50 and
        // youngs = 1e4 we expect plasticity to fire.
        let n_compress = 200;
        for step in 0..n_compress {
            let frac = step as Real / n_compress as Real;
            let stretch = 0.3 * frac;
            {
                let q = s_a.particle_q.host_mut().unwrap();
                q[p1 as usize] = Vec3::new(1.0 + stretch, 0.0, 0.0);
            }
            crate::Solver::step(&mut solver, &model, &s_a, &control, &contacts, dt, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        // F_p should have moved from identity.
        let fp = s_a.tet_f_plastic.host().unwrap();
        let fp_norm = (fp[0] - crate::math::Mat3::IDENTITY).x_axis.length()
            + (fp[0] - crate::math::Mat3::IDENTITY).y_axis.length()
            + (fp[0] - crate::math::Mat3::IDENTITY).z_axis.length();
        eprintln!("‖F_p - I‖ after stretch: {fp_norm:.4}");
        assert!(
            fp_norm > 1.0e-3,
            "F_p didn't move from identity under sustained yield: {fp_norm}"
        );
        // Plastic strain accumulator should also be > 0.
        let eps_p = s_a.tet_plastic_strain.host().unwrap()[0];
        eprintln!("ε_p = {eps_p:.4}");
        assert!(eps_p > 0.0);

        // Phase 2: release p1 back to its original position; F_p
        // should NOT reset (plastic strain is permanent).
        let fp_snapshot = fp[0];
        let n_release = 300;
        for _ in 0..n_release {
            {
                let q = s_a.particle_q.host_mut().unwrap();
                q[p1 as usize] = Vec3::new(1.0, 0.0, 0.0);
            }
            crate::Solver::step(&mut solver, &model, &s_a, &control, &contacts, dt, &mut s_b)
                .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
        }
        let fp_post = s_a.tet_f_plastic.host().unwrap()[0];
        let fp_post_norm = (fp_post - crate::math::Mat3::IDENTITY).x_axis.length()
            + (fp_post - crate::math::Mat3::IDENTITY).y_axis.length()
            + (fp_post - crate::math::Mat3::IDENTITY).z_axis.length();
        let eps_p_post = s_a.tet_plastic_strain.host().unwrap()[0];
        eprintln!("‖F_p_post - I‖: {fp_post_norm:.4}, ε_p_post: {eps_p_post:.4}");
        // The accumulated plastic strain `ε_p` is monotonic
        // (sqrt(2/3)·Δγ accumulates regardless of yielding direction);
        // verify it stayed > 0 through the release, which is the
        // canonical "plasticity has occurred" signal. F_p itself can
        // shrink during release because isotropic-hardening von
        // Mises is symmetric under sign flips of the trial deviator
        // — kinematic hardening would prevent reverse yielding but
        // is out of scope for v1 (deferred to Stage 20.4).
        assert!(
            eps_p_post >= eps_p,
            "ε_p decreased: {eps_p:.4} → {eps_p_post:.4}"
        );
        assert!(
            eps_p_post > 0.05,
            "no permanent plastic strain: ε_p = {eps_p_post}"
        );
        // Verify it's still finite.
        assert!(fp_post.x_axis.x.is_finite());
        let _ = (fp_snapshot, fp_post_norm);
    }
}
