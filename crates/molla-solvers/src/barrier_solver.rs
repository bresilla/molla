//! Barrier-Newton contact through the engine [`Solver`] interface.
//!
//! Consumes Model particles, compliance-based springs and soft-surface
//! collision triangles. The CPU backend couples analytic plane/sphere
//! obstacles to bodies through reaction wrenches and dynamic boxes through
//! affine-body degrees of freedom. The GPU backend retains its trajectory
//! and supports world-attached planes/spheres. Legacy elastic Neo-Hookean
//! tets, cloth membranes and authored material elements share the CPU/GPU
//! constitutive path; dihedral bending hinges run on the CPU.
//! Unsupported collider, viscosity and plasticity requests fail.
//!
//! Motion outputs and diagnostics publish after validation. CPU failures
//! restore the cached shell; GPU candidate readbacks precede its commit.

use crate::Solver;
use crate::barrier_contact::{BarrierObstacle, BarrierParams, BarrierShell, BarrierSpring};
use crate::core::{Error, Result};
use crate::math::{Real, Vec3};
use crate::vbd_air::Air;
use molla_sim::{Contacts, Control, Model, ShapeGeometry, State};

mod friction;
mod lifecycle;
mod model_elements;
mod validation;

/// One obstacle's provenance: which body owns it (−1 = world/static)
/// and the shape's body-local geometry, so poses can be refreshed and
/// reactions attributed each step.
#[derive(Copy, Clone, Debug)]
struct ObstacleBinding {
    body: i32,
    local: molla_math::Transform,
    geom: ObstacleGeom,
}

#[derive(Copy, Clone, Debug)]
enum ObstacleGeom {
    Plane { normal: Vec3 },
    Sphere { radius: Real },
}

/// GPU backend state (feature-gated): device handles + the lazily
/// built kernel sim. The GPU path owns its trajectory (uploaded once,
/// read back each step for consumers) and supports STATIC obstacles
/// only — rigid two-way coupling stays on the CPU path.
#[cfg(feature = "gpu")]
struct GpuBackend {
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    sim: Option<molla_kernels::BarrierNewtonGpu>,
    continuation: Option<[molla_storage::BufferRevision; 2]>,
}

/// Barrier-Newton deformable solver (see module docs).
pub struct BarrierSolver {
    built_key: Option<lifecycle::ModelKey>,
    tet_states: lifecycle::TetStates,
    /// Topology-carrying shell, built lazily from the `Model` on the
    /// first step (positions/velocities are streamed per step).
    shell: Option<BarrierShell>,
    #[cfg(feature = "gpu")]
    gpu: Option<GpuBackend>,
    /// Solver parameters applied when the shell is (re)built, and
    /// pushed into the live shell every step so viewer panes can
    /// mutate them.
    pub params: BarrierParams,
    /// Air whose drag acts on cloth membranes, on the CPU backend. Defaults to none.
    pub air: Air,
    /// Stats from the most recent step (viewer/diagnostics surface).
    pub last_newton_iters: usize,
    /// Conjugate-gradient iterations of the most recent step.
    pub last_cg_iters: usize,
    /// Smallest gap (m) of the most recent step; infinite without an obstacle and with no other
    /// part of the surface nearer than 3·d̂.
    pub last_min_gap: Real,
    /// Final Newton residual of the most recent step, ‖∇E‖∞ over the Newton scale; at or
    /// below `params.newton_tol` when the step converged.
    pub last_residual: Real,
    /// Steps since construction or [`Self::reset`] that ended with their residual above the
    /// tolerance, at the iteration cap or in a stalled line search; on the CPU such a solve is
    /// split instead, so only GPU steps count here.
    pub unconverged_steps: usize,
    /// Of [`Self::unconverged_steps`], those whose line search stalled: no trial lowered the
    /// energy, or on the GPU an accepted step changed it by less than
    /// [`GpuNewton::settle_energy`] of itself.
    pub stalled_steps: usize,
    /// Newton settings of the GPU backend.
    pub gpu_newton: GpuNewton,
    /// Self-contact search of the GPU backend; a change rebuilds its buffers at the next step.
    pub gpu_pairs: GpuPairs,
    /// CPU steps since construction or [`Self::reset`] covered by halved steps because a
    /// Newton solve stopped unconverged.
    pub split_steps: usize,
    /// CPU steps since construction or [`Self::reset`] with a Newton solve that stopped above
    /// the tolerance but within ten times the gradient's rounding floor, accepted as converged.
    pub floor_steps: usize,
    /// Bound in metres on the projected Newton step left where the most recent CPU step's
    /// solves stopped; 0 when none stopped.
    pub last_floor_reach: Real,
    /// Obstacle provenance parallel to the shell's obstacle list.
    bindings: Vec<ObstacleBinding>,
    /// Treat every Model spring as a COLLISION edge (rod/chain scenes
    /// — noodles, yarn, knots — where there are no triangles to derive
    /// edges from). Set before the first step.
    pub springs_as_collision_edges: bool,
    /// (model body index, shell affine-body index, body in the shape's frame) for dynamic
    /// BOX-shape bodies promoted to STRONG (ABD) coupling — their
    /// corner/face proxies + 12 surface triangles join the barrier
    /// solve, and poses write back after each step.
    abd_bodies: Vec<(usize, usize, molla_math::Transform)>,
    /// Model particle count at shell build time (the shell may hold
    /// MORE vertices — ABD proxies — so topology-change detection
    /// must compare against this, not `positions.len()`).
    built_particles: usize,
    built_bodies: usize,
}

impl Default for BarrierSolver {
    fn default() -> Self {
        Self::new()
    }
}

/// Newton settings of the f32 GPU backend.
#[derive(Copy, Clone, Debug)]
pub struct GpuNewton {
    /// Residual tolerance, ‖∇E‖∞ over the Newton scale.
    pub tol: Real,
    /// Newton iterations a step may take.
    pub max_iters: usize,
    /// Change of the energy, relative to the energy, below which an accepted step ends the
    /// solve; 0 turns this off.
    pub settle_energy: Real,
}

impl Default for GpuNewton {
    fn default() -> Self {
        Self {
            tol: 1.0e-2,
            max_iters: 12,
            settle_energy: 1.0e-5,
        }
    }
}

/// Self-contact search of the GPU backend.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GpuPairs {
    /// Search with a bounding volume tree once a step instead of a hash grid at every Newton
    /// iterate. Its boxes widen by `dhat` for each iteration of [`GpuNewton::max_iters`].
    pub use_lbvh: bool,
    /// Pairs the buffers hold for each vertex and each mesh edge; a step that finds more is
    /// refused. At 32 a cloth grid takes 21 MB per 1,000 vertices, 23 MB with the tree, in
    /// proportion to this number.
    pub pairs_per_primitive: usize,
}

impl Default for GpuPairs {
    fn default() -> Self {
        Self {
            use_lbvh: false,
            pairs_per_primitive: 32,
        }
    }
}

impl BarrierSolver {
    pub fn new() -> Self {
        Self {
            built_key: None,
            tet_states: lifecycle::TetStates::default(),
            shell: None,
            #[cfg(feature = "gpu")]
            gpu: None,
            params: BarrierParams::default(),
            air: Air::NONE,
            last_newton_iters: 0,
            last_cg_iters: 0,
            last_min_gap: Real::INFINITY,
            last_residual: 0.0,
            unconverged_steps: 0,
            stalled_steps: 0,
            gpu_newton: GpuNewton::default(),
            gpu_pairs: GpuPairs::default(),
            split_steps: 0,
            floor_steps: 0,
            last_floor_reach: 0.0,
            bindings: Vec::new(),
            springs_as_collision_edges: false,
            abd_bodies: Vec::new(),
            built_particles: usize::MAX,
            built_bodies: usize::MAX,
        }
    }

    pub fn with_params(mut self, params: BarrierParams) -> Self {
        self.params = params;
        self
    }

    /// Air whose drag acts on cloth membranes. Defaults to none.
    #[must_use]
    pub fn with_air(mut self, air: Air) -> Self {
        self.air = air;
        self
    }

    /// Discard cached topology and trajectory. Required after edits to raw
    /// shape-geometry or soft-surface vectors that retain their lengths, and
    /// before stepping box bodies from a pose or velocity set from outside.
    pub fn reset(&mut self) {
        self.shell = None;
        self.built_key = None;
        self.tet_states = lifecycle::TetStates::default();
        self.bindings.clear();
        self.abd_bodies.clear();
        self.built_particles = usize::MAX;
        self.built_bodies = usize::MAX;
        self.last_newton_iters = 0;
        self.last_cg_iters = 0;
        self.last_min_gap = Real::INFINITY;
        self.last_residual = 0.0;
        self.unconverged_steps = 0;
        self.stalled_steps = 0;
        self.split_steps = 0;
        self.floor_steps = 0;
        self.last_floor_reach = 0.0;
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut self.gpu {
            gpu.sim = None;
            gpu.continuation = None;
        }
    }

    /// GPU-backed variant: the f32 `BarrierNewtonGpu` kernel owns the
    /// trajectory (state read back each step). Static obstacles only —
    /// scenes with dynamic obstacle-owning bodies should use the CPU
    /// solver until the coupling moves on-device.
    #[cfg(feature = "gpu")]
    pub fn new_gpu(engine: &molla_compute::Engine) -> Result<Self> {
        use molla_core::Error;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("engine has no GPU device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| Error::Gpu("engine has no GPU queue".into()))?
            .clone();
        let mut s = Self::new();
        s.gpu = Some(GpuBackend {
            device,
            queue,
            sim: None,
            continuation: None,
        });
        Ok(s)
    }

    /// Map the f64 solver params and [`Self::gpu_newton`] onto the f32 kernel params.
    #[cfg(feature = "gpu")]
    fn gpu_params(&self, gravity: Vec3) -> molla_kernels::BarrierGpuParams {
        molla_kernels::BarrierGpuParams {
            dhat: self.params.dhat as f32,
            kappa_scale: self.params.kappa_scale as f32,
            gravity: [gravity.x as f32, gravity.y as f32, gravity.z as f32],
            friction_mu_s_scale: self.params.friction_mu_s_scale as f32,
            friction_epsv: self.params.friction_epsv as f32,
            strain_limit: self.params.strain_limit.unwrap_or(0.0) as f32,
            strain_barrier_scale: self.params.strain_barrier_scale as f32,
            elasticity_inclusive_kappa: self.params.elasticity_inclusive_kappa,
            reject_intersecting_start: self.params.reject_intersecting_start,
            newton_tol: self.gpu_newton.tol as f32,
            max_newton_iters: self.gpu_newton.max_iters,
            settle_energy: self.gpu_newton.settle_energy as f32,
            use_lbvh: self.gpu_pairs.use_lbvh,
            pairs_per_primitive: self.gpu_pairs.pairs_per_primitive,
            ..Default::default()
        }
    }

    /// Build the GPU sim from the same Model extraction the CPU shell
    /// uses.
    #[cfg(feature = "gpu")]
    fn build_gpu(&self, model: &Model, state: &State) -> Result<molla_kernels::BarrierNewtonGpu> {
        validation::model(model, true, self.springs_as_collision_edges)?;
        let (elements, triangles) = model_elements::extract(model)?;
        if model.spring_tension_only.host()?.iter().any(|&v| v != 0) {
            return Err(molla_core::Error::Solver(
                "barrier solver does not support tension-only elements".into(),
            ));
        }
        use molla_kernels::{BarrierGpuObstacle, BarrierGpuSpring, BarrierNewtonGpu};
        let positions: Vec<[f32; 3]> = state
            .particle_q
            .host()?
            .iter()
            .map(|p| [p.x as f32, p.y as f32, p.z as f32])
            .collect();
        let inv_mass = model.particle_inv_mass.host()?;
        let masses: Vec<f32> = model
            .particle_mass
            .host()?
            .iter()
            .zip(inv_mass.iter())
            .map(|(&m, &w)| {
                if m > 0.0 {
                    Ok(m as f32)
                } else if w == 0.0 {
                    Ok(1.0) // pinned: mass only scales preconditioning
                } else {
                    Err(molla_core::Error::Solver(
                        "barrier gpu: non-positive mass on a free particle".into(),
                    ))
                }
            })
            .collect::<Result<_>>()?;
        let pinned: Vec<u32> = inv_mass
            .iter()
            .enumerate()
            .filter(|&(_, &w)| w == 0.0)
            .map(|(i, _)| i as u32)
            .collect();
        let spring_a = model.spring_a.host()?;
        let spring_b = model.spring_b.host()?;
        let spring_rest = model.spring_rest_length.host()?;
        let spring_comp = model.spring_compliance.host()?;
        let mut springs = Vec::with_capacity(model.spring_count);
        for i in 0..model.spring_count {
            let k = 1.0 / spring_comp[i];
            springs.push(BarrierGpuSpring {
                a: spring_a[i],
                b: spring_b[i],
                rest: spring_rest[i] as f32,
                k: k as f32,
            });
        }
        let shape_body = model.shape_body.host()?;
        let shape_xf = model.shape_transform.host()?;
        let body_inv_mass_g = model.body_inv_mass.host()?;
        let mut obstacles = Vec::new();
        let mut friction = friction::table(model)?;
        for s in 0..model.shape_count {
            if shape_body[s] >= 0 {
                if matches!(model.shape_geometry[s], ShapeGeometry::Box { .. })
                    && body_inv_mass_g[shape_body[s] as usize] > 0.0
                {
                    return Err(molla_core::Error::Solver(
                        "barrier gpu: dynamic box (ABD) bodies are CPU-path only (v1) — use BarrierSolver::new()".into(),
                    ));
                }
                continue; // GPU path: static obstacles only (documented)
            }
            let xf = shape_xf[s];
            match model.shape_geometry[s] {
                ShapeGeometry::Plane { normal } => {
                    let n = (xf.rotation * normal).normalize();
                    obstacles.push(BarrierGpuObstacle::HalfSpace {
                        n: [n.x as f32, n.y as f32, n.z as f32],
                        offset: n.dot(xf.position) as f32,
                    });
                    friction
                        .obstacle_groups
                        .push(friction::shape_group(model, s));
                }
                ShapeGeometry::Sphere { radius } => {
                    obstacles.push(BarrierGpuObstacle::Sphere {
                        center: [
                            xf.position.x as f32,
                            xf.position.y as f32,
                            xf.position.z as f32,
                        ],
                        radius: radius as f32,
                    });
                    friction
                        .obstacle_groups
                        .push(friction::shape_group(model, s));
                }
                _ => {}
            }
        }
        let gpu = self.gpu.as_ref().expect("gpu backend present");
        let sim = BarrierNewtonGpu::new_with_friction(
            &gpu.device,
            &gpu.queue,
            &positions,
            &masses,
            &springs,
            &obstacles,
            &triangles,
            &[],
            &pinned,
            elements.as_slice(),
            &friction::to_gpu(&friction),
            self.gpu_params(validation::gravity(model)?),
        )?;
        let velocities: Vec<[f32; 3]> = state
            .particle_qd
            .host()?
            .iter()
            .map(|v| [v.x as f32, v.y as f32, v.z as f32])
            .collect();
        sim.set_velocities(&velocities)?;
        Ok(sim)
    }

    /// Build the shell topology from the model + initial state.
    fn build_shell(&mut self, model: &Model, state: &State) -> Result<BarrierShell> {
        validation::model(model, false, self.springs_as_collision_edges)?;
        let (elements, triangles) = model_elements::extract(model)?;
        if model.spring_tension_only.host()?.iter().any(|&v| v != 0) {
            return Err(molla_core::Error::Solver(
                "barrier solver does not support tension-only elements".into(),
            ));
        }
        let positions = state.particle_q.host()?.to_vec();
        let velocities = state.particle_qd.host()?.to_vec();
        let masses = model.particle_mass.host()?.to_vec();
        let inv_mass = model.particle_inv_mass.host()?;

        // XPBD compliance → stiffness.
        let spring_a = model.spring_a.host()?;
        let spring_b = model.spring_b.host()?;
        let spring_rest = model.spring_rest_length.host()?;
        let spring_comp = model.spring_compliance.host()?;
        let mut springs = Vec::with_capacity(model.spring_count);
        for i in 0..model.spring_count {
            let k = 1.0 / spring_comp[i];
            springs.push(BarrierSpring {
                a: spring_a[i],
                b: spring_b[i],
                rest: spring_rest[i],
                k,
            });
        }

        // Analytic obstacles: world-attached shapes are static;
        // body-attached Plane/Sphere shapes follow their body's live
        // pose (weak two-way coupling — see module docs).
        let mut obstacles = Vec::new();
        let mut friction = friction::table(model)?;
        self.bindings.clear();
        let shape_body = model.shape_body.host()?;
        let shape_xf = model.shape_transform.host()?;
        let body_q = state.body_q.host()?;
        for s in 0..model.shape_count {
            let body = shape_body[s];
            let local = shape_xf[s];
            let world = if body >= 0 {
                body_q[body as usize].compose(&local)
            } else {
                local
            };
            match model.shape_geometry[s] {
                ShapeGeometry::Plane { normal } => {
                    let n = (world.rotation * normal).normalize();
                    obstacles.push(BarrierObstacle::HalfSpace {
                        n,
                        offset: n.dot(world.position),
                    });
                    friction
                        .obstacle_groups
                        .push(friction::shape_group(model, s));
                    self.bindings.push(ObstacleBinding {
                        body,
                        local,
                        geom: ObstacleGeom::Plane { normal },
                    });
                }
                ShapeGeometry::Sphere { radius } => {
                    obstacles.push(BarrierObstacle::Sphere {
                        center: world.position,
                        radius,
                    });
                    friction
                        .obstacle_groups
                        .push(friction::shape_group(model, s));
                    self.bindings.push(ObstacleBinding {
                        body,
                        local,
                        geom: ObstacleGeom::Sphere { radius },
                    });
                }
                _ => {} // other shapes: not representable analytically (v1)
            }
        }

        let mut masses_pos = masses.clone();
        // BarrierShell requires strictly positive masses; pinned
        // particles (inv_mass = 0) become true DoF removals below and
        // their mass value is only used for preconditioning scale.
        let pinned: Vec<usize> = inv_mass
            .iter()
            .enumerate()
            .filter(|&(_, &w)| w == 0.0)
            .map(|(i, _)| i)
            .collect();
        for &i in &pinned {
            if masses_pos[i] <= 0.0 {
                masses_pos[i] = 1.0;
            }
        }

        let mut shell = BarrierShell::new(positions, masses_pos, springs, obstacles, self.params)?
            .with_elastic_elements(elements.as_slice().to_vec())?
            .with_hinges(model_elements::hinges(model)?)?
            .with_air_triangles(
                model
                    .membrane_indices
                    .host()?
                    .chunks_exact(3)
                    .map(|t| [t[0], t[1], t[2]])
                    .collect(),
            );
        shell.velocities = velocities;
        if !triangles.is_empty() {
            shell = shell.with_triangles(triangles);
        }
        if self.springs_as_collision_edges {
            // Only CHAIN springs become collision edges: cloth-owned
            // springs are excluded — a cloth quad's two DIAGONAL
            // springs cross at distance zero, which would violate the
            // invariant at t = 0 (cloth already collides through its
            // soft-surface triangles).
            let in_cloth = |v: u32| {
                model
                    .soft_surfaces
                    .iter()
                    .any(|s| v >= s.vertex_offset && v < s.vertex_offset + s.vertex_count)
            };
            let edges: Vec<[u32; 2]> = (0..model.spring_count)
                .filter(|&i| !in_cloth(spring_a[i]) || !in_cloth(spring_b[i]))
                .map(|i| [spring_a[i], spring_b[i]])
                .collect();
            shell = shell.with_collision_edges(edges);
        }
        // STRONG coupling: dynamic bodies with a BOX shape become
        // affine bodies — 8 corner + 6 face-centre proxies and the 12
        // box surface triangles join the barrier solve (this is what
        // makes dominoes/cards work: boxes are not analytic obstacles,
        // they are ABD bodies).
        self.abd_bodies.clear();
        let body_inv_mass = model.body_inv_mass.host()?;
        let body_mass = model.body_mass.host()?;
        let body_inertia = model.body_inertia.host()?;
        let body_q0 = state.body_q.host()?;
        for s in 0..model.shape_count {
            let b = shape_body[s];
            if b < 0 || body_inv_mass[b as usize] <= 0.0 {
                continue;
            }
            let ShapeGeometry::Box { half_extents } = model.shape_geometry[s] else {
                continue;
            };
            if self.abd_bodies.iter().any(|&(body, ..)| body == b as usize) {
                return Err(Error::Solver(format!(
                    "BarrierSolver: body {b} has more than one box; it takes one box per body"
                )));
            }
            let world = body_q0[b as usize].compose(&shape_xf[s]);
            let h = half_extents;
            let mut samples = Vec::with_capacity(14);
            for &sx in &[-1.0, 1.0] {
                for &sy in &[-1.0, 1.0] {
                    for &sz in &[-1.0, 1.0] {
                        samples.push(world.transform_point(Vec3::new(
                            sx * h.x,
                            sy * h.y,
                            sz * h.z,
                        )));
                    }
                }
            }
            for c in 0..3 {
                for &sgn in &[-1.0, 1.0] {
                    let mut v = Vec3::ZERO;
                    v[c] = sgn * h[c];
                    samples.push(world.transform_point(v));
                }
            }
            let m_each = body_mass[b as usize] / samples.len() as Real;
            let start = shell.positions.len() as u32;
            let abd_idx =
                shell.add_affine_body(samples, vec![m_each; 14], 1.0e5 * body_mass[b as usize]);
            shell.affine_bodies[abd_idx].set_frame(
                molla_math::Mat3::from_quat(world.rotation),
                second_moment(shape_xf[s].rotation, body_inertia[b as usize]),
            );
            friction.vertex_groups.resize(
                friction.vertex_groups.len() + 14,
                friction::shape_group(model, s),
            );
            // Inherit the body's initial motion: v_p from linear, and
            // v_A = [ω]× · A from angular velocity.
            let qd0 = state.body_qd.host()?[b as usize];
            let w = qd0.angular;
            let a0 = shell.affine_bodies[abd_idx].a_mat;
            let wx = molla_math::Mat3::from_cols(
                Vec3::new(0.0, w.z, -w.y),
                Vec3::new(-w.z, 0.0, w.x),
                Vec3::new(w.y, -w.x, 0.0),
            );
            shell.affine_bodies[abd_idx].v_p = qd0.linear;
            shell.affine_bodies[abd_idx].v_a = wx * a0;
            // Corner indexing: (sx,sy,sz) → 4*ix + 2*iy + iz.
            let c = |ix: u32, iy: u32, iz: u32| start + 4 * ix + 2 * iy + iz;
            let box_tris = vec![
                [c(0, 0, 0), c(0, 1, 0), c(0, 1, 1)],
                [c(0, 0, 0), c(0, 1, 1), c(0, 0, 1)],
                [c(1, 0, 0), c(1, 1, 1), c(1, 1, 0)],
                [c(1, 0, 0), c(1, 0, 1), c(1, 1, 1)],
                [c(0, 0, 0), c(1, 0, 1), c(1, 0, 0)],
                [c(0, 0, 0), c(0, 0, 1), c(1, 0, 1)],
                [c(0, 1, 0), c(1, 1, 0), c(1, 1, 1)],
                [c(0, 1, 0), c(1, 1, 1), c(0, 1, 1)],
                [c(0, 0, 0), c(1, 0, 0), c(1, 1, 0)],
                [c(0, 0, 0), c(1, 1, 0), c(0, 1, 0)],
                [c(0, 0, 1), c(1, 1, 1), c(1, 0, 1)],
                [c(0, 0, 1), c(0, 1, 1), c(1, 1, 1)],
            ];
            shell = shell.with_triangles_appended(box_tris);
            self.abd_bodies
                .push((b as usize, abd_idx, shape_xf[s].inverse()));
        }
        shell.pin_vertices(&pinned);
        shell.with_friction(friction)
    }
}

/// Second mass moment `∫ρ x xᵀ` in the frame of a shape turned by `local` in its body, from
/// the body's inertia tensor.
fn second_moment(local: molla_math::Quat, inertia: molla_math::Mat3) -> molla_math::Mat3 {
    let trace = inertia.x_axis.x + inertia.y_axis.y + inertia.z_axis.z;
    let moment = molla_math::Mat3::IDENTITY * (0.5 * trace) - inertia;
    let turn = molla_math::Mat3::from_quat(local);
    let m = turn.transpose() * moment * turn;
    (m + m.transpose()) * 0.5
}

/// Pose and velocity of the model body that `body` stands for.
fn affine_motion(
    body: &super::barrier_contact::AffineBody,
    body_in_shape: &molla_math::Transform,
) -> (molla_math::Transform, molla_math::SpatialVector) {
    let a = body.a_mat;
    let c0 = a.col(0).normalize();
    let c1 = (a.col(1) - c0 * c0.dot(a.col(1))).normalize();
    let c2 = c0.cross(c1);
    let turn = molla_math::Quat::from_mat3(&molla_math::Mat3::from_cols(c0, c1, c2)).normalize();
    // ω from the skew part of Ȧ·Aᵀ.
    let w = body.v_a * a.transpose();
    let angular = Vec3::new(
        0.5 * (w.col(1).z - w.col(2).y),
        0.5 * (w.col(2).x - w.col(0).z),
        0.5 * (w.col(0).y - w.col(1).x),
    );
    (
        molla_math::Transform::new(body.p, turn).compose(body_in_shape),
        molla_math::SpatialVector {
            linear: body.v_p,
            angular,
        },
    )
}

impl BarrierSolver {
    fn step_inner(
        &mut self,
        model: &Model,
        state_in: &State,
        dt: Real,
        state_out: &mut State,
        key: &lifecycle::ModelKey,
    ) -> Result<()> {
        let n_particles = state_in.particle_q.host()?.len();
        let gravity = validation::gravity(model)?;
        let changed = self.built_key.as_ref().is_none_or(|old| !old.matches(key));
        let mut previous = None;
        if self.shell.is_some()
            && (changed
                || self.built_particles != n_particles
                || self.built_bodies != model.body_count)
        {
            let shell = self.shell.take();
            if self
                .built_key
                .as_ref()
                .is_some_and(|old| old.same_affine_definition(key))
            {
                previous = shell.map(|s| (s, self.abd_bodies.clone()));
            }
        }
        if let Some(shell) = self.shell.as_ref().or(previous.as_ref().map(|(s, _)| s)) {
            let (q, qd) = (state_in.body_q.host()?, state_in.body_qd.host()?);
            for &(body, index, body_in_shape) in &self.abd_bodies {
                let kept = affine_motion(&shell.affine_bodies[index], &body_in_shape);
                if (q[body], qd[body]) != kept {
                    return Err(Error::Solver(format!(
                        "BarrierSolver: the pose or velocity of box body {body} was changed from \
                         outside; call `reset` before stepping from a new motion"
                    )));
                }
            }
        }
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            let input_key = lifecycle::motion_key(state_in);
            let pairs = self.gpu_pairs;
            let stale = changed
                || self.gpu.as_ref().is_some_and(|g| {
                    g.continuation != Some(input_key)
                        || g.sim.as_ref().is_none_or(|sim| {
                            sim.params.use_lbvh != pairs.use_lbvh
                                || sim.params.pairs_per_primitive != pairs.pairs_per_primitive
                        })
                });
            let mut replacement = if stale {
                Some(self.build_gpu(model, state_in)?)
            } else {
                None
            };
            let gp = self.gpu_params(gravity);
            let Some(sim) = replacement
                .as_mut()
                .or_else(|| self.gpu.as_mut().and_then(|g| g.sim.as_mut()))
            else {
                unreachable!("built above");
            };
            sim.params = gp;
            let q_in = state_in.body_q.host()?;
            let qd_in = state_in.body_qd.host()?;
            let (stats, p, v) = sim.step_with_readback(dt as f32)?;
            {
                let q_out = state_out.particle_q.host_mut()?;
                let qd_out = state_out.particle_qd.host_mut()?;
                let bq_out = state_out.body_q.host_mut()?;
                let bqd_out = state_out.body_qd.host_mut()?;
                for (dst, src) in q_out.iter_mut().zip(p.iter()) {
                    *dst = crate::math::Vec3::new(
                        Real::from(src[0]),
                        Real::from(src[1]),
                        Real::from(src[2]),
                    );
                }
                for (dst, src) in qd_out.iter_mut().zip(v.iter()) {
                    *dst = crate::math::Vec3::new(
                        Real::from(src[0]),
                        Real::from(src[1]),
                        Real::from(src[2]),
                    );
                }
                bq_out.copy_from_slice(q_in);
                bqd_out.copy_from_slice(qd_in);
                state_out
                    .particle_f
                    .host_mut()?
                    .copy_from_slice(state_in.particle_f.host()?);
            }
            #[allow(clippy::unnecessary_unwrap)]
            let gpu = self.gpu.as_mut().expect("gpu backend present");
            if let Some(sim) = replacement {
                gpu.sim = Some(sim);
            }
            gpu.continuation = Some(lifecycle::motion_key(state_out));
            self.built_key = Some(key.clone());
            self.last_newton_iters = stats.newton_iters;
            self.last_cg_iters = stats.cg_iters;
            self.last_min_gap = Real::from(stats.min_gap);
            self.last_residual = Real::from(stats.residual);
            self.unconverged_steps += usize::from(stats.hit_iter_cap || stats.stalled);
            self.stalled_steps += usize::from(stats.stalled);
            return Ok(());
        }
        if self.shell.is_none() {
            let mut shell = self.build_shell(model, state_in)?;
            if let Some((old, bodies)) = previous {
                for ((body, index, _), (old_body, old_index, _)) in
                    self.abd_bodies.iter().zip(bodies)
                {
                    let before = &old.affine_bodies[old_index];
                    let after = &mut shell.affine_bodies[*index];
                    if *body == old_body
                        && before.proxy_start == after.proxy_start
                        && before.proxy_count == after.proxy_count
                    {
                        let range = before.proxy_start..before.proxy_start + before.proxy_count;
                        shell.positions[range.clone()]
                            .copy_from_slice(&old.positions[range.clone()]);
                        shell.velocities[range.clone()].copy_from_slice(&old.velocities[range]);
                        *after = before.clone();
                    }
                }
            }
            self.shell = Some(shell);
            self.built_particles = n_particles;
            self.built_bodies = model.body_count;
            self.built_key = Some(key.clone());
        }
        let shell = self.shell.as_mut().expect("shell built above");
        shell.params = self.params;
        shell.gravity = gravity;
        shell.air = self.air.clone();

        // Stream state in (positions may have been edited externally,
        // e.g. viewer reset — the topology is what the shell owns).
        // ABD proxy vertices live BEYOND the Model's particle range
        // and are owned by the shell — stream only the Model slice.
        {
            let q = state_in.particle_q.host()?;
            let qd = state_in.particle_qd.host()?;
            shell.positions[..q.len()].copy_from_slice(q);
            shell.velocities[..qd.len()].copy_from_slice(qd);
            let forces = state_in.particle_f.host()?;
            shell.forces[..forces.len()].copy_from_slice(forces);
        }

        // Weak-coupling sequencing with a RIGID-SIDE TOI: tentatively
        // integrate each coupled body under gravity, cap its
        // displacement so no owned obstacle can cross into the barrier
        // band unseen (the cloth-side CCD only guards a FROZEN
        // obstacle — without this cap a fast ball tunnels straight
        // through the cloth between steps), then run the deformable
        // solve against the capped poses. The reaction then builds
        // over the following steps; resting contact converges to
        // force balance with α → the honest fraction.
        let inv_mass = model.body_inv_mass.host()?;
        let mut q = state_in.body_q.host()?.to_vec();
        let mut qd = state_in.body_qd.host()?.to_vec();
        let mut coupled = vec![false; q.len()];
        for b in &self.bindings {
            if b.body >= 0 && inv_mass[b.body as usize] > 0.0 {
                coupled[b.body as usize] = true;
            }
        }
        let mut v_tent: Vec<Vec3> = qd.iter().map(|v| v.linear).collect();
        let mut alpha_body = vec![1.0 as Real; q.len()];
        for (i, coupled_i) in coupled.iter().enumerate() {
            if !coupled_i {
                continue;
            }
            v_tent[i] += gravity * dt;
            let disp = v_tent[i] * dt;
            let dlen = disp.length();
            if dlen <= 1.0e-12 {
                continue;
            }
            // Conservative TOI: an obstacle can close a vertex gap by
            // at most |disp|; keep 10% of the band in reserve.
            let mut min_gap = Real::INFINITY;
            for (o, b) in self.bindings.iter().enumerate() {
                if b.body as usize != i || b.body < 0 {
                    continue;
                }
                for (v_idx, xv) in shell.positions.iter().enumerate() {
                    if shell.pinned[v_idx] {
                        continue;
                    }
                    let (gap, n_dir) = match shell.obstacles[o] {
                        BarrierObstacle::Sphere { center, radius } => {
                            let d = *xv - center;
                            let len = d.length().max(1.0e-12);
                            (len - radius, d / len)
                        }
                        BarrierObstacle::HalfSpace { n, offset } => (n.dot(*xv) - offset, n),
                    };
                    // Only gaps the motion actually closes matter.
                    if disp.dot(n_dir) > 0.0 {
                        min_gap = min_gap.min(gap);
                    }
                }
            }
            if min_gap.is_finite() {
                let usable = (min_gap - 0.1 * self.params.dhat).max(0.0);
                alpha_body[i] = (usable / dlen).min(1.0);
            }
        }
        // Advance body poses by the capped displacement and refresh
        // obstacle world poses for the deformable solve.
        for (i, coupled_i) in coupled.iter().enumerate() {
            if *coupled_i {
                q[i].position += v_tent[i] * (dt * alpha_body[i]);
            }
        }
        {
            for (o, b) in self.bindings.iter().enumerate() {
                if b.body < 0 {
                    continue;
                }
                let world = q[b.body as usize].compose(&b.local);
                shell.obstacles[o] = match b.geom {
                    ObstacleGeom::Plane { normal } => {
                        let n = (world.rotation * normal).normalize();
                        BarrierObstacle::HalfSpace {
                            n,
                            offset: n.dot(world.position),
                        }
                    }
                    ObstacleGeom::Sphere { radius } => BarrierObstacle::Sphere {
                        center: world.position,
                        radius,
                    },
                };
            }
        }

        let stats = shell.step(dt)?;

        // Reaction wrench (third-law-exact — see `obstacle_impulses`)
        // → velocity update; position already advanced by the capped
        // displacement above. Torque about the body origin (v1 treats
        // it as the COM — documented).
        let inv_inertia = model.body_inv_inertia.host()?;
        let impulses = shell.obstacle_impulses();
        let mut wrench: Vec<(Vec3, Vec3)> = vec![(Vec3::ZERO, Vec3::ZERO); q.len()];
        for (o, b) in self.bindings.iter().enumerate() {
            if b.body >= 0 && inv_mass[b.body as usize] > 0.0 {
                let bi = b.body as usize;
                let (f, tau_origin) = (impulses[o].0 / dt, impulses[o].1 / dt);
                wrench[bi].0 += f;
                wrench[bi].1 += tau_origin - q[bi].position.cross(f);
            }
        }
        // STRONG-coupled (ABD) bodies: write poses back from the
        // shell's affine state — position from p, rotation from the
        // Gram-Schmidt orthonormalization of the near-orthogonal A
        // (κ_o keeps ‖AᵀA−I‖ ~1e-6; the projection is for rendering
        // and downstream consumers, the solve itself uses A).
        for &(bi, ai, body_in_shape) in &self.abd_bodies {
            (q[bi], qd[bi]) = affine_motion(&shell.affine_bodies[ai], &body_in_shape);
        }
        for i in 0..q.len() {
            if !coupled[i] {
                continue;
            }
            let r = q[i].rotation;
            let i_inv_world = molla_math::Mat3::from_quat(r)
                * inv_inertia[i]
                * molla_math::Mat3::from_quat(r).transpose();
            qd[i].linear = v_tent[i] + wrench[i].0 * (inv_mass[i] * dt);
            qd[i].angular += i_inv_world * wrench[i].1 * dt;
            let w = qd[i].angular;
            let wlen = w.length();
            if wlen > 1.0e-12 {
                let dq = molla_math::Quat::from_axis_angle(w / wlen, wlen * dt);
                q[i].rotation = (dq * q[i].rotation).normalize();
            }
        }
        validation::motion(&q, &qd)?;
        let q_out = state_out.particle_q.host_mut()?;
        let qd_out = state_out.particle_qd.host_mut()?;
        let bq_out = state_out.body_q.host_mut()?;
        let bqd_out = state_out.body_qd.host_mut()?;
        q_out.copy_from_slice(&shell.positions[..n_particles]);
        qd_out.copy_from_slice(&shell.velocities[..n_particles]);
        state_out
            .particle_f
            .host_mut()?
            .copy_from_slice(state_in.particle_f.host()?);
        bq_out.copy_from_slice(&q);
        bqd_out.copy_from_slice(&qd);
        self.last_newton_iters = stats.newton_iters;
        self.last_cg_iters = stats.cg_iters;
        self.last_min_gap = stats.min_gap;
        self.last_residual = stats.residual;
        self.unconverged_steps += usize::from(stats.hit_iter_cap || stats.stalled);
        self.stalled_steps += usize::from(stats.stalled);
        self.split_steps += usize::from(stats.splits > 0);
        self.floor_steps += usize::from(stats.at_floor > 0);
        self.last_floor_reach = stats.floor_reach;
        Ok(())
    }
}

impl Solver for BarrierSolver {
    fn step(
        &mut self,
        model: &Model,
        state_in: &State,
        _control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<()> {
        crate::require_consumable(
            "BarrierSolver",
            model,
            contacts,
            crate::Consumes {
                joints: &[],
                equalities: &[],
                contacts: false,
            },
        )?;
        self.params.validate()?;
        super::barrier_contact::validate_timestep(dt)?;
        validation::preflight(model, state_in, state_out)?;
        #[cfg(feature = "gpu")]
        let gpu = self.gpu.is_some();
        #[cfg(not(feature = "gpu"))]
        let gpu = false;
        validation::loads(model, state_in, state_out, &self.air, gpu)?;
        self.tet_states.validate(model.tet_count, state_in)?;
        self.tet_states.validate(model.tet_count, state_out)?;
        let key = lifecycle::ModelKey::new(model, self.springs_as_collision_edges);
        let backup = (
            self.shell.clone(),
            self.bindings.clone(),
            self.abd_bodies.clone(),
            self.built_particles,
            self.built_bodies,
            self.built_key.clone(),
        );
        let result = self.step_inner(model, state_in, dt, state_out, &key);
        if result.is_ok() {
            self.air.time += dt;
        }
        if result.is_err() {
            (
                self.shell,
                self.bindings,
                self.abd_bodies,
                self.built_particles,
                self.built_bodies,
                self.built_key,
            ) = backup;
        }
        result
    }
}
