//! High-throughput batched Hybrid Jacobian Coordinate Descent + Projected
//! Levenberg-Marquardt (HJCD-LM) inverse kinematics solver for parallel RL
//! manipulation (100 to 10,000+ arms in real time).
//!
//! - **CPU path**: pre-compiled flat kinematic chain with stack-allocated
//!   `[f64; 16]` FK, Jacobian, and lower-triangular Cholesky (zero per-iteration
//!   heap allocations), automatically parallelized across CPU cores for batches.
//! - **GPU path (`gpu` feature)**: wraps `molla_kernels::BatchIkKernel`,
//!   running all seeds, HJCD warm-start sweeps, projected LM polish, and
//!   best-seed reduction inside a single GPU command submission with zero
//!   CPU-GPU round-trips per iteration.

use crate::core::{Error, Result};
use crate::ik::IkResult;
use crate::math::{Quat, Real, Transform, Vec3};
use crate::sim::{JointType, Model};

#[cfg(feature = "gpu")]
use crate::compute::Engine;
#[cfg(feature = "gpu")]
use crate::kernels::{
    BatchIkKernel, GpuIkJoint, GpuIkQuery, GpuIkResult, GpuIkSphere, MAX_IK_DOFS as GPU_MAX_DOFS,
    MAX_IK_SPHERES as GPU_MAX_SPHERES,
};

pub const MAX_BATCH_IK_DOFS: usize = 16;
pub const MAX_BATCH_IK_SPHERES: usize = 8;
const MAX_TRI: usize = (MAX_BATCH_IK_DOFS * (MAX_BATCH_IK_DOFS + 1)) / 2;

const HALTON_PRIMES: [u32; MAX_BATCH_IK_DOFS] =
    [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];

/// Van der Corput / Halton radical inverse in `[0, 1)`.
#[inline]
pub fn halton(mut index: u32, base: u32) -> Real {
    let mut f = 1.0;
    let mut r = 0.0;
    let bf = base as Real;
    while index > 0 {
        f /= bf;
        r += f * (index % base) as Real;
        index /= base;
    }
    r
}

/// Generate `count` low-discrepancy Halton joint seeds within `[lo, hi]`.
/// Unbounded joints (`±inf`) default to `[-π, π]`.
pub fn halton_seeds(lo: &[Real], hi: &[Real], count: usize, offset: u32) -> Vec<Vec<Real>> {
    let n = lo.len().min(hi.len());
    let mut out = Vec::with_capacity(count);
    for s in 0..count {
        let mut q = Vec::with_capacity(n);
        for d in 0..n {
            let prime = HALTON_PRIMES[d % HALTON_PRIMES.len()];
            let h = halton(s as u32 + 1 + offset, prime);
            let a = if lo[d].is_finite() {
                lo[d].max(-std::f64::consts::PI)
            } else {
                -std::f64::consts::PI
            };
            let b = if hi[d].is_finite() {
                hi[d].min(std::f64::consts::PI)
            } else {
                std::f64::consts::PI
            };
            q.push(a + h * (b - a));
        }
        out.push(q);
    }
    out
}

/// Sphere obstacle to avoid along a chain link.
#[derive(Copy, Clone, Debug)]
pub struct IkSphereObstacle {
    /// Index in the compiled movable chain (`0..n_dofs`, e.g. `n_dofs - 1` for EE).
    pub link_index: usize,
    pub point_local: Vec3,
    pub center: Vec3,
    pub radius: Real,
    pub margin: Real,
}

/// One arm query in a batched IK solve.
#[derive(Clone, Debug)]
pub struct IkTarget {
    /// World pose of this arm's root (`Transform::IDENTITY` for world-fixed base).
    pub base_pose: Transform,
    /// Target end-effector world position.
    pub target_pos: Vec3,
    /// Optional target end-effector world rotation (`None` = 3-DOF position-only).
    pub target_rot: Option<Quat>,
    /// Local point on the end-effector link.
    pub point_local: Vec3,
    pub pos_weight: Real,
    pub rot_weight: Real,
    pub spheres: Vec<IkSphereObstacle>,
}

impl IkTarget {
    pub fn position(target_pos: Vec3) -> Self {
        Self {
            base_pose: Transform::IDENTITY,
            target_pos,
            target_rot: None,
            point_local: Vec3::ZERO,
            pos_weight: 1.0,
            rot_weight: 0.0,
            spheres: Vec::new(),
        }
    }

    pub fn pose(target_pos: Vec3, target_rot: Quat) -> Self {
        Self {
            base_pose: Transform::IDENTITY,
            target_pos,
            target_rot: Some(target_rot.normalize()),
            point_local: Vec3::ZERO,
            pos_weight: 1.0,
            rot_weight: 0.5,
            spheres: Vec::new(),
        }
    }

    pub fn with_base_pose(mut self, base_pose: Transform) -> Self {
        self.base_pose = base_pose;
        self
    }

    pub fn with_point_local(mut self, point_local: Vec3) -> Self {
        self.point_local = point_local;
        self
    }

    pub fn with_weights(mut self, pos_weight: Real, rot_weight: Real) -> Self {
        self.pos_weight = pos_weight;
        self.rot_weight = rot_weight;
        self
    }

    pub fn with_spheres(mut self, spheres: Vec<IkSphereObstacle>) -> Self {
        self.spheres = spheres;
        self
    }
}

/// Configuration for [`BatchIkSolver`].
#[derive(Copy, Clone, Debug)]
pub struct BatchIkConfig {
    /// Maximum projected Levenberg-Marquardt iterations per seed.
    pub max_iter: usize,
    /// Orientation-aware Greedy Coordinate Descent (HJCD) warm-start sweeps before LM.
    /// Use `0` for warm-started RL tracking, `2..4` for cold-start global solving.
    pub hjcd_sweeps: usize,
    /// Number of parallel seeds per query. Seed 0 is the caller's `q0`; seeds `1..S`
    /// are generated via low-discrepancy Halton sampling when `use_halton` is true.
    pub seeds_per_query: usize,
    /// Generate seeds `1..seeds_per_query` with Halton sampling inside joint limits.
    pub use_halton: bool,
    /// Offset into the Halton sequence.
    pub halton_offset: u32,
    /// Convergence tolerance on position error (m).
    pub pos_tol: Real,
    /// Convergence tolerance on orientation error (rad).
    pub rot_tol: Real,
    /// Early-exit step norm tolerance.
    pub step_tol: Real,
    pub damping_init: Real,
    pub damping_grow: Real,
    pub damping_shrink: Real,
    /// Clamp every update to joint limits `[lo, hi]`.
    pub enforce_joint_limits: bool,
    /// Optional null-space regularization pulling redundant DOFs toward `q0`.
    pub posture_weight: Real,
    /// Weight on active sphere-avoidance residuals.
    pub sphere_weight: Real,
}

impl Default for BatchIkConfig {
    fn default() -> Self {
        Self {
            max_iter: 24,
            hjcd_sweeps: 2,
            seeds_per_query: 1,
            use_halton: true,
            halton_offset: 0,
            pos_tol: 1.0e-4,
            rot_tol: 1.0e-3,
            step_tol: 1.0e-7,
            damping_init: 1.0e-3,
            damping_grow: 4.0,
            damping_shrink: 4.0,
            enforce_joint_limits: true,
            posture_weight: 0.0,
            sphere_weight: 20.0,
        }
    }
}

impl BatchIkConfig {
    /// Preset tuned for high-frequency warm-started RL control (100 to 10,000+ arms).
    pub fn realtime_rl() -> Self {
        Self {
            max_iter: 12,
            hjcd_sweeps: 0,
            seeds_per_query: 1,
            use_halton: false,
            pos_tol: 5.0e-4,
            rot_tol: 5.0e-3,
            posture_weight: 1.0e-3,
            ..Self::default()
        }
    }

    /// Preset tuned for cold-start global pose IK with Halton multi-seeding + HJCD warm-start.
    pub fn global_multi_seed(seeds: usize) -> Self {
        Self {
            max_iter: 24,
            hjcd_sweeps: 3,
            seeds_per_query: seeds.max(1),
            use_halton: true,
            ..Self::default()
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct ChainJoint {
    x_p: Transform,
    x_c_inv: Transform,
    axis: Vec3,
    is_revolute: bool,
    lo: Real,
    hi: Real,
}

/// Pre-compiled flat serial chain for zero-allocation FK, HJCD, and LM.
#[derive(Clone, Debug)]
pub struct CompiledChain {
    pub articulation: usize,
    pub ee_body: usize,
    pub root_body: i32,
    joints: Vec<ChainJoint>,
    pub dof_indices: Vec<usize>,
    pub link_bodies: Vec<usize>,
    pub articulation_dofs: usize,
}

impl CompiledChain {
    pub fn from_model(model: &Model, articulation: usize, ee_body: usize) -> Result<Self> {
        let (j_begin, j_end) = if model.articulation_count == 0 {
            (0, model.joint_count)
        } else {
            let starts = model.articulation_start.host()?;
            if articulation + 1 >= starts.len() {
                return Err(Error::Build(format!(
                    "ik_batch: articulation {articulation} out of range"
                )));
            }
            (
                starts[articulation] as usize,
                starts[articulation + 1] as usize,
            )
        };

        let joint_type = model.joint_type.host()?;
        let joint_parent = model.joint_parent.host()?;
        let joint_child = model.joint_child.host()?;
        let joint_x_p = model.joint_x_p.host()?;
        let joint_x_c = model.joint_x_c.host()?;
        let joint_axis = model.joint_axis.host()?;
        let joint_reversed = model.joint_reversed.host()?;
        let dof_offsets = model.joint_dof_offset.host()?;
        let limit_lo = model.joint_limit_lower.host()?;
        let limit_hi = model.joint_limit_upper.host()?;

        let qd_base = dof_offsets[j_begin] as usize;
        let articulation_dofs = dof_offsets[j_end] as usize - qd_base;

        let mut rev_joints = Vec::new();
        let mut walker = ee_body as i32;
        while walker >= 0 {
            let mut found = None;
            for j in j_begin..j_end {
                if joint_child[j] == walker {
                    found = Some(j);
                    break;
                }
            }
            let Some(j) = found else {
                break;
            };
            if joint_type[j] == JointType::Free as u32 {
                break;
            }
            rev_joints.push(j);
            walker = joint_parent[j];
            if rev_joints.len() > (j_end - j_begin) {
                return Err(Error::Build("ik_batch: cycle in kinematic chain".into()));
            }
        }
        if rev_joints.is_empty() {
            return Err(Error::Build(format!(
                "ik_batch: body {ee_body} has no ancestor joints in articulation {articulation}"
            )));
        }
        let root_body = walker;
        rev_joints.reverse();

        let mut joints = Vec::new();
        let mut dof_indices = Vec::new();
        let mut link_bodies = Vec::new();
        let mut pending_fixed = Transform::IDENTITY;

        for j in rev_joints {
            let jt = joint_type[j];
            let xp = joint_x_p[j];
            let xc_inv = joint_x_c[j].inverse();
            if jt == JointType::Fixed as u32 {
                pending_fixed = pending_fixed.compose(&xp).compose(&xc_inv);
                continue;
            }
            if jt != JointType::Revolute as u32 && jt != JointType::Prismatic as u32 {
                return Err(Error::Build(format!(
                    "ik_batch: unsupported joint type {jt} (only revolute/prismatic/fixed)"
                )));
            }
            if joints.len() >= MAX_BATCH_IK_DOFS {
                return Err(Error::Build(format!(
                    "ik_batch: chain exceeds MAX_BATCH_IK_DOFS ({MAX_BATCH_IK_DOFS})"
                )));
            }

            let xp_folded = pending_fixed.compose(&xp);
            pending_fixed = Transform::IDENTITY;

            let dof_global = dof_offsets[j] as usize;
            let dof_local = dof_global - qd_base;
            let lo = limit_lo
                .get(dof_global)
                .copied()
                .unwrap_or(Real::NEG_INFINITY);
            let hi = limit_hi.get(dof_global).copied().unwrap_or(Real::INFINITY);
            let mut axis = joint_axis[j];
            if joint_reversed[j] != 0 {
                axis = -axis;
            }

            joints.push(ChainJoint {
                x_p: xp_folded,
                x_c_inv: xc_inv,
                axis,
                is_revolute: jt == JointType::Revolute as u32,
                lo: if lo.is_finite() { lo } else { -1.0e6 },
                hi: if hi.is_finite() { hi } else { 1.0e6 },
            });
            dof_indices.push(dof_local);
            link_bodies.push(joint_child[j] as usize);
        }

        if joints.is_empty() {
            return Err(Error::Build(format!(
                "ik_batch: no movable joints for body {ee_body}"
            )));
        }

        if pending_fixed != Transform::IDENTITY {
            let last = joints.last_mut().unwrap();
            last.x_c_inv = last.x_c_inv.compose(&pending_fixed);
        }

        Ok(Self {
            articulation,
            ee_body,
            root_body,
            joints,
            dof_indices,
            link_bodies,
            articulation_dofs,
        })
    }

    pub fn n_dofs(&self) -> usize {
        self.joints.len()
    }

    pub fn link_index_for_body(&self, body: usize) -> Option<usize> {
        self.link_bodies.iter().position(|&b| b == body)
    }

    /// Override joint limits for a chain-local joint index.
    pub fn set_limit(&mut self, chain_dof: usize, lo: Real, hi: Real) {
        if let Some(j) = self.joints.get_mut(chain_dof) {
            j.lo = lo;
            j.hi = hi;
        }
    }

    /// Lower and upper joint limits for a chain-local joint index.
    pub fn limits(&self, chain_dof: usize) -> Option<(Real, Real)> {
        self.joints.get(chain_dof).map(|j| (j.lo, j.hi))
    }

    /// Forward kinematics of the end-effector point `ee_local` for joint angles `q`.
    pub fn fk(&self, base_pose: Transform, ee_local: Vec3, q: &[Real]) -> Transform {
        let mut q_arr = [0.0; MAX_BATCH_IK_DOFS];
        let n = self.joints.len().min(q.len());
        q_arr[..n].copy_from_slice(&q[..n]);
        let st = eval_stack_fk(self, base_pose, ee_local, &q_arr);
        Transform::new(st.ee_pos, st.ee_rot)
    }

    #[cfg(feature = "gpu")]
    fn to_gpu_joints(&self) -> Vec<GpuIkJoint> {
        self.joints
            .iter()
            .map(|j| GpuIkJoint {
                x_p_pos: [
                    j.x_p.position.x as f32,
                    j.x_p.position.y as f32,
                    j.x_p.position.z as f32,
                    j.lo as f32,
                ],
                x_p_rot: [
                    j.x_p.rotation.x as f32,
                    j.x_p.rotation.y as f32,
                    j.x_p.rotation.z as f32,
                    j.x_p.rotation.w as f32,
                ],
                x_c_inv_pos: [
                    j.x_c_inv.position.x as f32,
                    j.x_c_inv.position.y as f32,
                    j.x_c_inv.position.z as f32,
                    j.hi as f32,
                ],
                x_c_inv_rot: [
                    j.x_c_inv.rotation.x as f32,
                    j.x_c_inv.rotation.y as f32,
                    j.x_c_inv.rotation.z as f32,
                    j.x_c_inv.rotation.w as f32,
                ],
                axis_type: [
                    j.axis.x as f32,
                    j.axis.y as f32,
                    j.axis.z as f32,
                    if j.is_revolute { 1.0 } else { 0.0 },
                ],
            })
            .collect()
    }
}

/// Shortest-arc SO(3) log map of `q_ee * conj(q_target)` in radians.
#[inline]
pub(crate) fn rot_error_vec(q_ee: Quat, q_target: Quat) -> Vec3 {
    let mut q_err = q_ee * q_target.conjugate();
    if q_err.w < 0.0 {
        q_err = -q_err;
    }
    let v = Vec3::new(q_err.x, q_err.y, q_err.z);
    let v_len = v.length();
    if v_len < 1.0e-10 {
        return 2.0 * v;
    }
    let angle = 2.0 * v_len.atan2(q_err.w.max(0.0));
    v * (angle / v_len)
}

#[inline]
fn tri_idx(r: usize, c: usize) -> usize {
    (r * (r + 1)) / 2 + c
}

#[derive(Clone, Copy)]
struct StackFk {
    ee_pos: Vec3,
    ee_rot: Quat,
    joint_pos: [Vec3; MAX_BATCH_IK_DOFS],
    joint_ax: [Vec3; MAX_BATCH_IK_DOFS],
    link_pos: [Vec3; MAX_BATCH_IK_DOFS],
    link_rot: [Quat; MAX_BATCH_IK_DOFS],
}

impl Default for StackFk {
    fn default() -> Self {
        Self {
            ee_pos: Vec3::ZERO,
            ee_rot: Quat::IDENTITY,
            joint_pos: [Vec3::ZERO; MAX_BATCH_IK_DOFS],
            joint_ax: [Vec3::Z; MAX_BATCH_IK_DOFS],
            link_pos: [Vec3::ZERO; MAX_BATCH_IK_DOFS],
            link_rot: [Quat::IDENTITY; MAX_BATCH_IK_DOFS],
        }
    }
}

#[inline]
fn eval_stack_fk(
    chain: &CompiledChain,
    base_pose: Transform,
    ee_local: Vec3,
    q: &[Real; MAX_BATCH_IK_DOFS],
) -> StackFk {
    let mut st = StackFk::default();
    let mut cur = base_pose;
    for (k, j) in chain.joints.iter().enumerate() {
        let jframe = cur.compose(&j.x_p);
        st.joint_pos[k] = jframe.position;
        st.joint_ax[k] = jframe.rotation * j.axis;
        let loc = if j.is_revolute {
            Transform::from_rotation(Quat::from_axis_angle(j.axis, q[k]))
        } else {
            Transform::from_translation(j.axis * q[k])
        };
        cur = jframe.compose(&loc).compose(&j.x_c_inv);
        st.link_pos[k] = cur.position;
        st.link_rot[k] = cur.rotation;
    }
    st.ee_pos = cur.position + cur.rotation * ee_local;
    st.ee_rot = cur.rotation;
    st
}

#[inline]
fn eval_stack_cost(
    target: &IkTarget,
    cfg: &BatchIkConfig,
    n_dofs: usize,
    fk: &StackFk,
    q: &[Real; MAX_BATCH_IK_DOFS],
    q_nom: &[Real; MAX_BATCH_IK_DOFS],
) -> (Real, Real, Real, Real) {
    let dp = fk.ee_pos - target.target_pos;
    let pos_err = dp.length();
    let mut cost = 0.5 * target.pos_weight * target.pos_weight * dp.length_squared();

    let mut rot_err = 0.0;
    if let Some(t_rot) = target.target_rot
        && target.rot_weight > 0.0
    {
        let er = rot_error_vec(fk.ee_rot, t_rot);
        rot_err = er.length();
        cost += 0.5 * target.rot_weight * target.rot_weight * er.length_squared();
    }

    if cfg.posture_weight > 0.0 {
        let wp2 = 0.5 * cfg.posture_weight * cfg.posture_weight;
        for i in 0..n_dofs {
            let d = q[i] - q_nom[i];
            cost += wp2 * d * d;
        }
    }

    let mut max_viol = 0.0_f64;
    if cfg.sphere_weight > 0.0 && !target.spheres.is_empty() {
        let ws2 = 0.5 * cfg.sphere_weight * cfg.sphere_weight;
        for sp in target.spheres.iter().take(MAX_BATCH_IK_SPHERES) {
            let lidx = sp.link_index.min(n_dofs - 1);
            let p_world = fk.link_pos[lidx] + fk.link_rot[lidx] * sp.point_local;
            let dist = (p_world - sp.center).length();
            let viol = (sp.radius + sp.margin - dist).max(0.0);
            max_viol = max_viol.max(viol);
            cost += ws2 * viol * viol;
        }
    }

    (pos_err, rot_err, cost, max_viol)
}

#[inline]
fn cholesky_solve_stack(
    n: usize,
    h_in: &[Real; MAX_TRI],
    b: &[Real; MAX_BATCH_IK_DOFS],
    x_out: &mut [Real; MAX_BATCH_IK_DOFS],
) -> bool {
    let mut l = [0.0; MAX_TRI];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = h_in[tri_idx(i, j)];
            for k in 0..j {
                sum -= l[tri_idx(i, k)] * l[tri_idx(j, k)];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1.0e-14 {
                    return false;
                }
                l[tri_idx(i, j)] = sum.sqrt();
            } else {
                l[tri_idx(i, j)] = sum / l[tri_idx(j, j)];
            }
        }
    }
    let mut y = [0.0; MAX_BATCH_IK_DOFS];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[tri_idx(i, k)] * y[k];
        }
        y[i] = sum / l[tri_idx(i, i)];
    }
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[tri_idx(k, i)] * x_out[k];
        }
        x_out[i] = sum / l[tri_idx(i, i)];
    }
    true
}

fn solve_single_candidate_cpu(
    chain: &CompiledChain,
    target: &IkTarget,
    cfg: &BatchIkConfig,
    q_init: &[Real; MAX_BATCH_IK_DOFS],
    q_nom: &[Real; MAX_BATCH_IK_DOFS],
) -> (Vec<Real>, Real, Real, Real, bool, usize) {
    let n = chain.n_dofs();
    let mut q = *q_init;
    if cfg.enforce_joint_limits {
        for i in 0..n {
            q[i] = q[i].clamp(chain.joints[i].lo, chain.joints[i].hi);
        }
    }

    let mut fk = eval_stack_fk(chain, target.base_pose, target.point_local, &q);
    let w_p = target.pos_weight;
    let w_r = if target.target_rot.is_some() {
        target.rot_weight
    } else {
        0.0
    };

    // Stage 1: Orientation-aware Greedy Coordinate Descent (HJCD) warm-start.
    for _ in 0..cfg.hjcd_sweeps {
        for k in (0..n).rev() {
            let j = &chain.joints[k];
            let a = fk.joint_ax[k];
            if j.is_revolute {
                let mut c_acc = 0.0;
                let mut s_acc = 0.0;
                if w_p > 0.0 {
                    let wp2 = w_p * w_p;
                    let r = fk.ee_pos - fk.joint_pos[k];
                    let t = target.target_pos - fk.joint_pos[k];
                    let rp = r - a * r.dot(a);
                    let tp = t - a * t.dot(a);
                    c_acc += wp2 * rp.dot(tp);
                    s_acc += wp2 * a.dot(rp.cross(tp));
                }
                if let Some(t_rot) = target.target_rot
                    && w_r > 0.0
                {
                    let wr2 = w_r * w_r;
                    let q_delta = t_rot * fk.ee_rot.conjugate();
                    let wd = q_delta.w;
                    let sd = a.dot(Vec3::new(q_delta.x, q_delta.y, q_delta.z));
                    c_acc += 2.0 * wr2 * (wd * wd - sd * sd);
                    s_acc += 4.0 * wr2 * (wd * sd);
                }
                if c_acc.abs() + s_acc.abs() > 1.0e-12 {
                    let dtheta = s_acc.atan2(c_acc);
                    let mut q_new = q[k] + dtheta;
                    if cfg.enforce_joint_limits {
                        q_new = q_new.clamp(j.lo, j.hi);
                    }
                    q[k] = q_new;
                    fk = eval_stack_fk(chain, target.base_pose, target.point_local, &q);
                }
            } else if w_p > 0.0 {
                let dd = (target.target_pos - fk.ee_pos).dot(a);
                let mut q_new = q[k] + dd;
                if cfg.enforce_joint_limits {
                    q_new = q_new.clamp(j.lo, j.hi);
                }
                q[k] = q_new;
                fk = eval_stack_fk(chain, target.base_pose, target.point_local, &q);
            }
        }
    }

    // Stage 2: Projected Levenberg-Marquardt polish.
    let (mut pos_err, mut rot_err, mut cost, mut max_viol) =
        eval_stack_cost(target, cfg, n, &fk, &q, q_nom);
    let mut damping = cfg.damping_init;
    let mut converged =
        pos_err <= cfg.pos_tol && (w_r <= 0.0 || rot_err <= cfg.rot_tol) && max_viol <= 1.0e-4;
    let mut iters_used = 0usize;
    let tri_count = (n * (n + 1)) / 2;

    for it in 0..cfg.max_iter {
        if converged {
            break;
        }
        iters_used = it + 1;

        let mut j_lin = [Vec3::ZERO; MAX_BATCH_IK_DOFS];
        let mut j_ang = [Vec3::ZERO; MAX_BATCH_IK_DOFS];
        for k in 0..n {
            let a = fk.joint_ax[k];
            if chain.joints[k].is_revolute {
                j_lin[k] = a.cross(fk.ee_pos - fk.joint_pos[k]);
                j_ang[k] = a;
            } else {
                j_lin[k] = a;
            }
        }

        let mut h_mat = [0.0; MAX_TRI];
        let mut g_vec = [0.0; MAX_BATCH_IK_DOFS];
        for x in &mut h_mat[..tri_count] {
            *x = 0.0;
        }

        if w_p > 0.0 {
            let e_pos = fk.ee_pos - target.target_pos;
            let wp2 = w_p * w_p;
            for i in 0..n {
                let ji = j_lin[i];
                g_vec[i] -= wp2 * ji.dot(e_pos);
                for k in 0..=i {
                    h_mat[tri_idx(i, k)] += wp2 * ji.dot(j_lin[k]);
                }
            }
        }

        if let Some(t_rot) = target.target_rot
            && w_r > 0.0
        {
            let e_rot = rot_error_vec(fk.ee_rot, t_rot);
            let wr2 = w_r * w_r;
            for i in 0..n {
                let ji = j_ang[i];
                g_vec[i] -= wr2 * ji.dot(e_rot);
                for k in 0..=i {
                    h_mat[tri_idx(i, k)] += wr2 * ji.dot(j_ang[k]);
                }
            }
        }

        if cfg.sphere_weight > 0.0 && !target.spheres.is_empty() {
            let ws2 = cfg.sphere_weight * cfg.sphere_weight;
            for sp in target.spheres.iter().take(MAX_BATCH_IK_SPHERES) {
                let lidx = sp.link_index.min(n - 1);
                let p_world = fk.link_pos[lidx] + fk.link_rot[lidx] * sp.point_local;
                let d_vec = p_world - sp.center;
                let dist = d_vec.length();
                let viol = sp.radius + sp.margin - dist;
                if dist > 1.0e-9 && viol > 0.0 {
                    let dir = d_vec / dist;
                    let mut row_j = [0.0; MAX_BATCH_IK_DOFS];
                    for k in 0..=lidx {
                        let a = fk.joint_ax[k];
                        let jp = if chain.joints[k].is_revolute {
                            a.cross(p_world - fk.joint_pos[k])
                        } else {
                            a
                        };
                        row_j[k] = -dir.dot(jp);
                    }
                    for i in 0..=lidx {
                        g_vec[i] -= ws2 * row_j[i] * viol;
                        for k in 0..=i {
                            h_mat[tri_idx(i, k)] += ws2 * row_j[i] * row_j[k];
                        }
                    }
                }
            }
        }

        let wpost2 = cfg.posture_weight * cfg.posture_weight;
        for i in 0..n {
            h_mat[tri_idx(i, i)] += damping + wpost2;
            if cfg.posture_weight > 0.0 {
                g_vec[i] -= wpost2 * (q[i] - q_nom[i]);
            }
        }

        let mut dq = [0.0; MAX_BATCH_IK_DOFS];
        if !cholesky_solve_stack(n, &h_mat, &g_vec, &mut dq) {
            damping *= cfg.damping_grow;
            if damping > 1.0e12 {
                break;
            }
            continue;
        }

        let mut q_trial = q;
        let mut dq_sq = 0.0;
        for i in 0..n {
            let mut qt = q[i] + dq[i];
            if cfg.enforce_joint_limits {
                qt = qt.clamp(chain.joints[i].lo, chain.joints[i].hi);
            }
            let diff = qt - q[i];
            dq_sq += diff * diff;
            q_trial[i] = qt;
        }
        if dq_sq.sqrt() < cfg.step_tol {
            break;
        }

        let fk_trial = eval_stack_fk(chain, target.base_pose, target.point_local, &q_trial);
        let (pe_t, re_t, cost_t, viol_t) =
            eval_stack_cost(target, cfg, n, &fk_trial, &q_trial, q_nom);
        if cost_t < cost {
            q = q_trial;
            fk = fk_trial;
            pos_err = pe_t;
            rot_err = re_t;
            cost = cost_t;
            max_viol = viol_t;
            damping = (damping / cfg.damping_shrink).max(1.0e-12);
            converged = pos_err <= cfg.pos_tol
                && (w_r <= 0.0 || rot_err <= cfg.rot_tol)
                && max_viol <= 1.0e-4;
        } else {
            damping *= cfg.damping_grow;
            if damping > 1.0e12 {
                break;
            }
        }
    }

    (
        q[..n].to_vec(),
        pos_err,
        rot_err,
        cost,
        converged,
        iters_used,
    )
}

fn solve_one_query_cpu(
    chain: &CompiledChain,
    target: &IkTarget,
    cfg: &BatchIkConfig,
    q0: &[Real],
) -> IkResult {
    let n = chain.n_dofs();
    let mut q_nom = [0.0; MAX_BATCH_IK_DOFS];
    for i in 0..n {
        q_nom[i] = q0.get(i).copied().unwrap_or(0.0);
    }

    let n_seeds = cfg.seeds_per_query.max(1);
    let mut best_q = Vec::new();
    let mut best_cost = Real::INFINITY;
    let mut best_res = Real::INFINITY;
    let mut best_conv = false;
    let mut best_iters = 0usize;

    for s in 0..n_seeds {
        let mut q_init = q_nom;
        if s > 0 && cfg.use_halton {
            for i in 0..n {
                let h = halton(s as u32 + cfg.halton_offset, HALTON_PRIMES[i]);
                let a = chain.joints[i].lo.max(-std::f64::consts::PI);
                let b = chain.joints[i].hi.min(std::f64::consts::PI);
                q_init[i] = a + h * (b - a);
            }
        }
        let (q_sol, pos_err, rot_err, cost, conv, iters) =
            solve_single_candidate_cpu(chain, target, cfg, &q_init, &q_nom);
        let residual = if target.target_rot.is_some() && target.rot_weight > 0.0 {
            ((target.pos_weight * pos_err).powi(2) + (target.rot_weight * rot_err).powi(2)).sqrt()
        } else {
            target.pos_weight * pos_err
        };
        if cost < best_cost {
            best_cost = cost;
            best_q = q_sol;
            best_res = residual;
            best_conv = conv;
            best_iters = iters;
            if conv && s == 0 {
                break;
            }
        }
    }

    IkResult {
        q: best_q,
        residual: best_res,
        converged: best_conv,
        iters: best_iters,
    }
}

/// High-throughput batched HJCD-LM IK solver for parallel RL arms (CPU + GPU).
///
/// Build once per robot arm model, then call [`solve_batch`](Self::solve_batch)
/// every simulation/RL step with `100..10_000+` arm targets in a single shot.
pub struct BatchIkSolver {
    pub chain: CompiledChain,
    pub config: BatchIkConfig,
    #[cfg(feature = "gpu")]
    gpu: Option<BatchIkKernel>,
}

impl BatchIkSolver {
    /// Construct a CPU batched HJCD-LM solver for `(articulation, ee_body)`.
    pub fn new(model: &Model, articulation: usize, ee_body: usize) -> Result<Self> {
        let chain = CompiledChain::from_model(model, articulation, ee_body)?;
        Ok(Self {
            chain,
            config: BatchIkConfig::default(),
            #[cfg(feature = "gpu")]
            gpu: None,
        })
    }

    /// Construct a GPU-accelerated batched HJCD-LM solver on `engine`.
    #[cfg(feature = "gpu")]
    pub fn new_gpu(
        engine: &Engine,
        model: &Model,
        articulation: usize,
        ee_body: usize,
    ) -> Result<Self> {
        let chain = CompiledChain::from_model(model, articulation, ee_body)?;
        let gpu_joints = chain.to_gpu_joints();
        let gpu = BatchIkKernel::new(engine, &gpu_joints)?;
        Ok(Self {
            chain,
            config: BatchIkConfig::default(),
            gpu: Some(gpu),
        })
    }

    /// Construct a GPU-accelerated batched HJCD-LM solver directly on a `wgpu` device/queue.
    #[cfg(feature = "gpu")]
    pub fn new_on_device(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        model: &Model,
        articulation: usize,
        ee_body: usize,
    ) -> Result<Self> {
        let chain = CompiledChain::from_model(model, articulation, ee_body)?;
        let gpu_joints = chain.to_gpu_joints();
        let gpu = BatchIkKernel::new_on_device(device, queue, &gpu_joints)?;
        Ok(Self {
            chain,
            config: BatchIkConfig::default(),
            gpu: Some(gpu),
        })
    }

    pub fn with_config(mut self, config: BatchIkConfig) -> Self {
        self.config = config;
        self
    }

    /// Update joint limits on the compiled chain (and re-upload if GPU-backed).
    pub fn set_limit(&mut self, chain_dof: usize, lo: Real, hi: Real) {
        self.chain.set_limit(chain_dof, lo, hi);
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut self.gpu {
            let gpu_joints = self.chain.to_gpu_joints();
            gpu.upload_joints(&gpu_joints);
        }
    }

    /// Solve a batch of targets using GPU when attached, else multi-core CPU.
    pub fn solve_batch<Q: AsRef<[Real]> + Sync>(
        &mut self,
        targets: &[IkTarget],
        q0_batch: &[Q],
    ) -> Result<Vec<IkResult>> {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return self.solve_batch_gpu(targets, q0_batch);
        }
        self.solve_batch_cpu(targets, q0_batch)
    }

    /// Zero-allocation stack-based CPU batched HJCD-LM solve. Uses multi-core
    /// `std::thread::scope` automatically for batches of 32+ targets.
    pub fn solve_batch_cpu<Q: AsRef<[Real]> + Sync>(
        &self,
        targets: &[IkTarget],
        q0_batch: &[Q],
    ) -> Result<Vec<IkResult>> {
        if targets.len() != q0_batch.len() {
            return Err(Error::Build(format!(
                "BatchIkSolver: targets len {} != q0_batch len {}",
                targets.len(),
                q0_batch.len()
            )));
        }
        if targets.is_empty() {
            return Ok(Vec::new());
        }

        let n_threads = if targets.len() >= 32 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(targets.len() / 8)
                .max(1)
        } else {
            1
        };

        if n_threads <= 1 {
            return Ok(targets
                .iter()
                .zip(q0_batch.iter())
                .map(|(t, q0)| solve_one_query_cpu(&self.chain, t, &self.config, q0.as_ref()))
                .collect());
        }

        let chunk = targets.len().div_ceil(n_threads);
        let chain = &self.chain;
        let cfg = &self.config;
        let mut results: Vec<Vec<IkResult>> = Vec::with_capacity(n_threads);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for (t_chunk, q_chunk) in targets.chunks(chunk).zip(q0_batch.chunks(chunk)) {
                handles.push(s.spawn(move || {
                    t_chunk
                        .iter()
                        .zip(q_chunk.iter())
                        .map(|(t, q0)| solve_one_query_cpu(chain, t, cfg, q0.as_ref()))
                        .collect::<Vec<_>>()
                }));
            }
            for h in handles {
                results.push(h.join().unwrap());
            }
        });

        let mut flat = Vec::with_capacity(targets.len());
        for part in results {
            flat.extend(part);
        }
        Ok(flat)
    }

    /// Single-submission GPU-resident batched HJCD-LM solve.
    #[cfg(feature = "gpu")]
    pub fn solve_batch_gpu<Q: AsRef<[Real]>>(
        &mut self,
        targets: &[IkTarget],
        q0_batch: &[Q],
    ) -> Result<Vec<IkResult>> {
        if targets.len() != q0_batch.len() {
            return Err(Error::Build(format!(
                "BatchIkSolver: targets len {} != q0_batch len {}",
                targets.len(),
                q0_batch.len()
            )));
        }
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| Error::Gpu("BatchIkSolver: no GPU kernel attached".into()))?;

        let n_dofs = self.chain.n_dofs();
        let cfg = &self.config;
        let seeds_per_query = cfg.seeds_per_query.max(1) as u32;
        let use_halton = cfg.use_halton || seeds_per_query == 1;

        let mut gpu_queries = Vec::with_capacity(targets.len());
        let mut gpu_spheres: Vec<GpuIkSphere> = Vec::new();
        for t in targets {
            let sphere_offset = gpu_spheres.len() as u32;
            let sphere_count = t.spheres.len().min(GPU_MAX_SPHERES) as u32;
            for sp in t.spheres.iter().take(GPU_MAX_SPHERES) {
                gpu_spheres.push(GpuIkSphere {
                    center_rad: [
                        sp.center.x as f32,
                        sp.center.y as f32,
                        sp.center.z as f32,
                        (sp.radius + sp.margin) as f32,
                    ],
                    point_link: [
                        sp.point_local.x as f32,
                        sp.point_local.y as f32,
                        sp.point_local.z as f32,
                        sp.link_index.min(n_dofs - 1) as f32,
                    ],
                });
            }
            let (t_rot, r_w) = match t.target_rot {
                Some(q) => (q.normalize(), t.rot_weight as f32),
                None => (Quat::IDENTITY, 0.0_f32),
            };
            gpu_queries.push(GpuIkQuery {
                base_pos: [
                    t.base_pose.position.x as f32,
                    t.base_pose.position.y as f32,
                    t.base_pose.position.z as f32,
                    t.pos_weight as f32,
                ],
                base_rot: [
                    t.base_pose.rotation.x as f32,
                    t.base_pose.rotation.y as f32,
                    t.base_pose.rotation.z as f32,
                    t.base_pose.rotation.w as f32,
                ],
                target_pos: [
                    t.target_pos.x as f32,
                    t.target_pos.y as f32,
                    t.target_pos.z as f32,
                    r_w,
                ],
                target_rot: [
                    t_rot.x as f32,
                    t_rot.y as f32,
                    t_rot.z as f32,
                    t_rot.w as f32,
                ],
                ee_local: [
                    t.point_local.x as f32,
                    t.point_local.y as f32,
                    t.point_local.z as f32,
                    cfg.posture_weight as f32,
                ],
                params0: [
                    cfg.damping_init as f32,
                    cfg.damping_grow as f32,
                    cfg.damping_shrink as f32,
                    cfg.pos_tol as f32,
                ],
                params1: [
                    cfg.rot_tol as f32,
                    cfg.step_tol as f32,
                    if cfg.enforce_joint_limits { 1.0 } else { 0.0 },
                    cfg.sphere_weight as f32,
                ],
                meta: [0, n_dofs as u32, sphere_offset, sphere_count],
            });
        }

        let mut seed_padded = vec![0.0_f32; targets.len() * GPU_MAX_DOFS];
        for (qi, q0) in q0_batch.iter().enumerate() {
            let s = q0.as_ref();
            for i in 0..n_dofs.min(s.len()) {
                seed_padded[qi * GPU_MAX_DOFS + i] = s[i] as f32;
            }
        }

        let raw: Vec<GpuIkResult> = gpu.solve_batch(
            &gpu_queries,
            &seed_padded,
            &gpu_spheres,
            seeds_per_query,
            cfg.hjcd_sweeps as u32,
            cfg.max_iter as u32,
            use_halton,
            cfg.halton_offset,
        )?;

        Ok(raw
            .into_iter()
            .zip(targets.iter())
            .map(|(r, t)| {
                let q = r.q[..n_dofs].iter().map(|&v| v as Real).collect();
                let pos_err = r.pos_err() as Real;
                let rot_err = r.rot_err() as Real;
                let residual = if t.target_rot.is_some() && t.rot_weight > 0.0 {
                    ((t.pos_weight * pos_err).powi(2) + (t.rot_weight * rot_err).powi(2)).sqrt()
                } else {
                    t.pos_weight * pos_err
                };
                IkResult {
                    q,
                    residual,
                    converged: r.converged(),
                    iters: r.iters(),
                }
            })
            .collect())
    }

    /// Solve a single query with explicit caller-provided seeds on the GPU in one dispatch.
    #[cfg(feature = "gpu")]
    pub fn solve_gpu_explicit_seeds<Q: AsRef<[Real]>>(
        &mut self,
        target: &IkTarget,
        seeds: &[Q],
    ) -> Result<IkResult> {
        if seeds.is_empty() {
            return Err(Error::Build("BatchIkSolver: empty seeds".into()));
        }
        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| Error::Gpu("BatchIkSolver: no GPU kernel attached".into()))?;

        let n_dofs = self.chain.n_dofs();
        let cfg = &self.config;
        let mut gpu_spheres = Vec::new();
        for sp in target.spheres.iter().take(GPU_MAX_SPHERES) {
            gpu_spheres.push(GpuIkSphere {
                center_rad: [
                    sp.center.x as f32,
                    sp.center.y as f32,
                    sp.center.z as f32,
                    (sp.radius + sp.margin) as f32,
                ],
                point_link: [
                    sp.point_local.x as f32,
                    sp.point_local.y as f32,
                    sp.point_local.z as f32,
                    sp.link_index.min(n_dofs - 1) as f32,
                ],
            });
        }
        let (t_rot, r_w) = match target.target_rot {
            Some(q) => (q.normalize(), target.rot_weight as f32),
            None => (Quat::IDENTITY, 0.0_f32),
        };
        let query = GpuIkQuery {
            base_pos: [
                target.base_pose.position.x as f32,
                target.base_pose.position.y as f32,
                target.base_pose.position.z as f32,
                target.pos_weight as f32,
            ],
            base_rot: [
                target.base_pose.rotation.x as f32,
                target.base_pose.rotation.y as f32,
                target.base_pose.rotation.z as f32,
                target.base_pose.rotation.w as f32,
            ],
            target_pos: [
                target.target_pos.x as f32,
                target.target_pos.y as f32,
                target.target_pos.z as f32,
                r_w,
            ],
            target_rot: [
                t_rot.x as f32,
                t_rot.y as f32,
                t_rot.z as f32,
                t_rot.w as f32,
            ],
            ee_local: [
                target.point_local.x as f32,
                target.point_local.y as f32,
                target.point_local.z as f32,
                cfg.posture_weight as f32,
            ],
            params0: [
                cfg.damping_init as f32,
                cfg.damping_grow as f32,
                cfg.damping_shrink as f32,
                cfg.pos_tol as f32,
            ],
            params1: [
                cfg.rot_tol as f32,
                cfg.step_tol as f32,
                if cfg.enforce_joint_limits { 1.0 } else { 0.0 },
                cfg.sphere_weight as f32,
            ],
            meta: [0, n_dofs as u32, 0, gpu_spheres.len() as u32],
        };

        let mut seed_padded = vec![0.0_f32; seeds.len() * GPU_MAX_DOFS];
        for (si, s) in seeds.iter().enumerate() {
            let sl = s.as_ref();
            for i in 0..n_dofs.min(sl.len()) {
                seed_padded[si * GPU_MAX_DOFS + i] = sl[i] as f32;
            }
        }

        let raw = gpu.solve_batch(
            &[query],
            &seed_padded,
            &gpu_spheres,
            seeds.len() as u32,
            cfg.hjcd_sweeps as u32,
            cfg.max_iter as u32,
            false,
            0,
        )?;
        let r = raw[0];
        let q = r.q[..n_dofs].iter().map(|&v| v as Real).collect();
        let pos_err = r.pos_err() as Real;
        let rot_err = r.rot_err() as Real;
        let residual = if target.target_rot.is_some() && target.rot_weight > 0.0 {
            ((target.pos_weight * pos_err).powi(2) + (target.rot_weight * rot_err).powi(2)).sqrt()
        } else {
            target.pos_weight * pos_err
        };
        Ok(IkResult {
            q,
            residual,
            converged: r.converged(),
            iters: r.iters(),
        })
    }

    /// Reference to the underlying GPU kernel (for zero-readback GPU RL pipelines).
    #[cfg(feature = "gpu")]
    pub fn gpu_kernel(&self) -> Option<&BatchIkKernel> {
        self.gpu.as_ref()
    }

    /// Mutable reference to the underlying GPU kernel.
    #[cfg(feature = "gpu")]
    pub fn gpu_kernel_mut(&mut self) -> Option<&mut BatchIkKernel> {
        self.gpu.as_mut()
    }
}
