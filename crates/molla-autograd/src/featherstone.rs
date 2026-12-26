//! Adjoint of `FeatherstoneSolver`'s CPU step.
//!
//! The forward is `FeatherstoneSolver::step` itself, one recorded call per
//! substep. The backward differentiates the forward dynamics
//! `q̈ = M⁻¹ (τ − ID(q, q̇, 0))` with world-frame RNEA tangents, then the
//! semi-implicit Euler update, and maps output pose and twist seeds back
//! through forward kinematics.
//!
//! Supported: revolute, prismatic and fixed joints; explicit PD and effort
//! drives with motor caps, viscous joint friction, armature, effort and
//! velocity caps, and world-frame body wrenches from `State` and `Control`.
//! Every other feature returns an error instead of a wrong gradient.

use crate::differentiable::{ControlGrad, Differentiable, ModelGrad, StateGrad, StepGrads};
use molla_core::{Error, Result};
use molla_math::dense_solve::dense_chol_solve;
use molla_math::{
    Mat3, Quat, Real, SpatialMatrix6, SpatialVector, Transform, Vec3, spatial_cross,
    spatial_cross_dual,
};
use molla_sim::{BodyFlags, Contacts, Control, JointTargetMode, Model, State, eval_fk};
use molla_solvers::{FeatherstoneSolver, Integrator, Solver};

const PRISMATIC: u32 = 0;
const REVOLUTE: u32 = 1;
const FIXED: u32 = 3;

#[derive(Clone, Copy, Debug)]
struct Drive {
    mode: JointTargetMode,
    kp: Real,
    kd: Real,
    target_pos: Real,
    target_vel: Real,
    force: Real,
    motor_cap: Real,
    effort_cap: Real,
    velocity_cap: Real,
    friction: Real,
    armature: Real,
}

#[derive(Clone, Debug)]
struct Substep {
    q: Vec<Real>,
    qd: Vec<Real>,
    poses: Vec<Transform>,
}

/// Everything one `FeatherstoneSolver::step` needs for its VJP.
#[derive(Clone, Debug)]
pub struct FeatherstoneRecord {
    substeps: Vec<Substep>,
    out_poses: Vec<Transform>,
    q_out: Vec<Real>,
    qd_out: Vec<Real>,
    wrench: Vec<SpatialVector>,
    external: bool,
    drives: Vec<Drive>,
    dt: Real,
}

#[derive(Clone, Copy, Debug)]
struct Link {
    dof: Option<usize>,
    parent: Option<usize>,
    body: usize,
    s: SpatialVector,
    inertia: SpatialMatrix6,
    mass: Real,
    com: Vec3,
    gravity: Vec3,
}

/// Joint tree at one configuration, every quantity about the world origin.
struct Tree {
    links: Vec<Link>,
    chains: Vec<Vec<usize>>,
    dofs: usize,
}

struct Pass {
    v: Vec<SpatialVector>,
    w: Vec<SpatialVector>,
    a: Vec<SpatialVector>,
    total: Vec<SpatialVector>,
    tau: Vec<Real>,
}

#[derive(Clone, Copy)]
enum Seed {
    Q(usize),
    Qd(usize),
}

fn unsupported(what: &str) -> Error {
    Error::Solver(format!(
        "featherstone adjoint: {what} is not differentiable"
    ))
}

fn sv_dot(a: SpatialVector, b: SpatialVector) -> Real {
    a.linear.dot(b.linear) + a.angular.dot(b.angular)
}

fn clamp_mask(x: Real, cap: Real) -> (Real, Real) {
    let y = x.clamp(-cap, cap);
    (y, if x.abs() <= cap { 1.0 } else { 0.0 })
}

fn validate(
    solver: &FeatherstoneSolver,
    model: &Model,
    control: &Control,
    contacts: &Contacts,
) -> Result<()> {
    if solver.is_gpu() {
        return Err(unsupported("the GPU backend"));
    }
    if solver.stable_motor_feedback {
        return Err(unsupported("stable motor feedback"));
    }
    match solver.integrator {
        Integrator::Euler => {}
        Integrator::Rk4 => return Err(unsupported("RK4 integration")),
        Integrator::SymplecticEuler => return Err(unsupported("symplectic Euler integration")),
        Integrator::ImplicitGyroscopic => {
            return Err(unsupported("implicit gyroscopic integration"));
        }
    }
    if solver.refine_above.is_some() {
        return Err(unsupported("refined substeps"));
    }
    if contacts.count > 0 {
        return Err(unsupported("contact"));
    }
    if model.equality_count > 0 {
        return Err(unsupported("an equality constraint"));
    }
    if model.linear_damping != 0.0 || model.angular_damping != 0.0 {
        return Err(unsupported("global body damping"));
    }
    if model.muscle_count > 0 {
        return Err(unsupported("a muscle"));
    }
    if model
        .joint_compliance
        .host()?
        .iter()
        .any(|c| c.enabled != 0)
    {
        return Err(unsupported("joint compliance"));
    }
    let kinds = model.joint_type.host()?;
    let reversed = model.joint_reversed.host()?;
    let enabled = model.joint_enabled.host()?;
    for j in 0..model.joint_count {
        if !matches!(kinds[j], PRISMATIC | REVOLUTE | FIXED) {
            return Err(unsupported("a multi-DoF or cable joint"));
        }
        if reversed[j] != 0 || enabled[j] == 0 {
            return Err(unsupported("a reversed or disabled joint"));
        }
    }
    let lower = model.joint_limit_lower.host()?;
    let upper = model.joint_limit_upper.host()?;
    if lower.iter().chain(upper).any(|l| l.is_finite()) {
        return Err(unsupported("a joint limit"));
    }
    let children = model.joint_child.host()?;
    for (body, &flags) in model.body_flags.host()?.iter().enumerate() {
        if flags != BodyFlags::DYNAMIC {
            return Err(unsupported("a kinematic or fixed body"));
        }
        if !children.iter().any(|&c| c as usize == body) {
            return Err(unsupported("a body without a joint"));
        }
    }
    if control.joint_motor_model.host()?.iter().any(|&m| m != 0) {
        return Err(unsupported("an acceleration motor"));
    }
    if control.joint_damping.host()?.iter().any(|&c| c > 0.0) {
        return Err(unsupported("a brake"));
    }
    Ok(())
}

fn read_drives(model: &Model, control: &Control) -> Result<Vec<Drive>> {
    let get = |v: &[Real], i: usize, d: Real| v.get(i).copied().unwrap_or(d);
    let mode = control.joint_target_mode.host()?;
    let kp = control.joint_target_kp.host()?;
    let kd = control.joint_target_kd.host()?;
    let pos = control.joint_target_pos.host()?;
    let vel = control.joint_target_vel.host()?;
    let force = control.joint_force.host()?;
    let motor = control.joint_motor_max_force.host()?;
    let effort = model.joint_effort_limit.host()?;
    let velocity = model.joint_velocity_limit.host()?;
    let friction = model.joint_friction.host()?;
    let armature = model.joint_armature.host()?;
    Ok((0..model.joint_dof_total)
        .map(|i| Drive {
            mode: JointTargetMode::from_u32(mode.get(i).copied().unwrap_or(0)),
            kp: get(kp, i, 0.0),
            kd: get(kd, i, 0.0),
            target_pos: get(pos, i, 0.0),
            target_vel: get(vel, i, 0.0),
            force: get(force, i, 0.0),
            motor_cap: get(motor, i, Real::INFINITY),
            effort_cap: get(effort, i, Real::INFINITY),
            velocity_cap: get(velocity, i, Real::INFINITY),
            friction: get(friction, i, 0.0),
            armature: get(armature, i, 0.0),
        })
        .collect())
}

/// Applied joint effort and its partial derivatives.
#[derive(Default)]
struct Effort {
    tau: Real,
    dq: Real,
    dqd: Real,
    dforce: Real,
    dpos: Real,
    dvel: Real,
    dfriction: Real,
}

fn effort(d: &Drive, q: Real, qd: Real) -> Effort {
    use JointTargetMode as M;
    let (drive, dq, dqd, dpos, dvel) = match d.mode {
        M::None => (0.0, 0.0, 0.0, 0.0, 0.0),
        M::Position => (
            d.kp * (d.target_pos - q) - d.kd * qd,
            -d.kp,
            -d.kd,
            d.kp,
            0.0,
        ),
        M::Velocity => (d.kd * (d.target_vel - qd), 0.0, -d.kd, 0.0, d.kd),
        M::PositionVelocity => (
            d.kp * (d.target_pos - q) + d.kd * (d.target_vel - qd),
            -d.kp,
            -d.kd,
            d.kp,
            d.kd,
        ),
        M::Effort => (d.target_pos, 0.0, 0.0, 1.0, 0.0),
    };
    let (drive, motor) = clamp_mask(drive, d.motor_cap);
    let (tau, cap) = clamp_mask(d.force + drive - d.friction * qd, d.effort_cap);
    Effort {
        tau,
        dq: cap * motor * dq,
        dqd: cap * (motor * dqd - d.friction),
        dforce: cap,
        dpos: cap * motor * dpos,
        dvel: cap * motor * dvel,
        dfriction: -cap * qd,
    }
}

impl Tree {
    fn build(model: &Model, poses: &[Transform], q: &[Real]) -> Result<Self> {
        let kinds = model.joint_type.host()?;
        let parents = model.joint_parent.host()?;
        let children = model.joint_child.host()?;
        let axes = model.joint_axis.host()?;
        let dof_offset = model.joint_dof_offset.host()?;
        let mass = model.body_mass.host()?;
        let com = model.body_com.host()?;
        let inertia = model.body_inertia.host()?;
        let world = model.body_world.host()?;
        let gravity = model.gravity.host()?;
        let mut links: Vec<Link> = Vec::with_capacity(model.joint_count);
        let mut chains: Vec<Vec<usize>> = Vec::with_capacity(model.joint_count);
        for j in 0..model.joint_count {
            let body = children[j] as usize;
            let parent = (parents[j] >= 0)
                .then(|| (0..j).find(|&k| children[k] == parents[j]))
                .flatten();
            if parents[j] >= 0 && parent.is_none() {
                return Err(unsupported("a joint listed before its parent"));
            }
            let (frame, _) = model.joint_motion_frame(poses, q, j)?;
            let axis = (frame.rotation * axes[j]).normalize_or_zero();
            let (dof, s) = match kinds[j] {
                REVOLUTE => (
                    Some(dof_offset[j] as usize),
                    SpatialVector::new(axis.cross(-frame.position), axis),
                ),
                PRISMATIC => (
                    Some(dof_offset[j] as usize),
                    SpatialVector::new(axis, Vec3::ZERO),
                ),
                _ => (None, SpatialVector::ZERO),
            };
            let pose = poses[body];
            let c = pose.position + pose.rotation * com[body];
            let r = Mat3::from_quat(pose.rotation);
            let i_world = r * inertia[body] * r.transpose();
            let mut chain = parent.map(|p| chains[p].clone()).unwrap_or_default();
            chain.push(j);
            chains.push(chain);
            links.push(Link {
                dof,
                parent,
                body,
                s,
                inertia: SpatialMatrix6::from_body(mass[body], c, i_world),
                mass: mass[body],
                com: c,
                gravity: gravity[world[body].max(0) as usize],
            });
        }
        Ok(Self {
            links,
            chains,
            dofs: model.joint_dof_total,
        })
    }

    fn moves(&self, k: usize, j: usize) -> bool {
        self.chains[j].contains(&k)
    }

    fn rate(&self, values: &[Real], j: usize) -> Real {
        self.links[j].dof.map_or(0.0, |d| values[d])
    }

    fn rnea(
        &self,
        qd: &[Real],
        qdd: &[Real],
        wrench: Option<&[SpatialVector]>,
        gravity: bool,
    ) -> Pass {
        let n = self.links.len();
        let mut pass = Pass {
            v: vec![SpatialVector::ZERO; n],
            w: vec![SpatialVector::ZERO; n],
            a: vec![SpatialVector::ZERO; n],
            total: vec![SpatialVector::ZERO; n],
            tau: vec![0.0; self.dofs],
        };
        for (j, l) in self.links.iter().enumerate() {
            let (vp, ap) = l
                .parent
                .map_or((SpatialVector::ZERO, SpatialVector::ZERO), |p| {
                    (pass.v[p], pass.a[p])
                });
            let w = l.s.scale(self.rate(qd, j));
            let v = vp + w;
            let a = ap + l.s.scale(self.rate(qdd, j)) + spatial_cross(v, w);
            let mut f = l.inertia.mul_sv(a) + spatial_cross_dual(v, l.inertia.mul_sv(v));
            if gravity {
                let g = l.gravity * l.mass;
                f = f - SpatialVector::new(g, l.com.cross(g));
            }
            if let Some(wrench) = wrench {
                let e = wrench[l.body];
                f = f - SpatialVector::new(e.linear, e.angular + l.com.cross(e.linear));
            }
            pass.v[j] = v;
            pass.w[j] = w;
            pass.a[j] = a;
            pass.total[j] = f;
        }
        for j in (0..n).rev() {
            let l = &self.links[j];
            if let Some(p) = l.parent {
                pass.total[p] = pass.total[p] + pass.total[j];
            }
            if let Some(d) = l.dof {
                pass.tau[d] = sv_dot(l.s, pass.total[j]);
            }
        }
        pass
    }

    /// Directional derivative of `rnea(qd, qdd, wrench, gravity)` along `seed`.
    fn tangent(
        &self,
        pass: &Pass,
        qd: &[Real],
        qdd: &[Real],
        wrench: &[SpatialVector],
        seed: Seed,
    ) -> Vec<Real> {
        let n = self.links.len();
        let mut dv = vec![SpatialVector::ZERO; n];
        let mut da = vec![SpatialVector::ZERO; n];
        let mut df = vec![SpatialVector::ZERO; n];
        let mut ds = vec![SpatialVector::ZERO; n];
        for (j, l) in self.links.iter().enumerate() {
            let (dvp, dap) = l
                .parent
                .map_or((SpatialVector::ZERO, SpatialVector::ZERO), |p| {
                    (dv[p], da[p])
                });
            let (twist, moved) = match seed {
                Seed::Q(k) => (self.links[k].s, self.moves(k, j)),
                Seed::Qd(_) => (SpatialVector::ZERO, false),
            };
            if moved && !matches!(seed, Seed::Q(k) if k == j) {
                ds[j] = spatial_cross(twist, l.s);
            }
            let mut dw = ds[j].scale(self.rate(qd, j));
            if let Seed::Qd(k) = seed
                && k == j
            {
                dw = dw + l.s;
            }
            let v = pass.v[j];
            let w = pass.w[j];
            let dvj = dvp + dw;
            let daj =
                dap + ds[j].scale(self.rate(qdd, j)) + spatial_cross(dvj, w) + spatial_cross(v, dw);
            let iv = l.inertia.mul_sv(v);
            let mut dfj = l.inertia.mul_sv(daj)
                + spatial_cross_dual(dvj, iv)
                + spatial_cross_dual(v, l.inertia.mul_sv(dvj));
            if moved {
                let di = |x: SpatialVector| {
                    spatial_cross_dual(twist, l.inertia.mul_sv(x))
                        - l.inertia.mul_sv(spatial_cross(twist, x))
                };
                dfj = dfj + di(pass.a[j]) + spatial_cross_dual(v, di(v));
                let dc = twist.linear + twist.angular.cross(l.com);
                let load = l.gravity * l.mass + wrench[l.body].linear;
                dfj = dfj - SpatialVector::new(Vec3::ZERO, dc.cross(load));
            }
            dv[j] = dvj;
            da[j] = daj;
            df[j] = dfj;
        }
        let mut dtau = vec![0.0; self.dofs];
        for j in (0..n).rev() {
            let l = &self.links[j];
            if let Some(p) = l.parent {
                df[p] = df[p] + df[j];
            }
            if let Some(d) = l.dof {
                dtau[d] = sv_dot(ds[j], pass.total[j]) + sv_dot(l.s, df[j]);
            }
        }
        dtau
    }

    fn mass_matrix(&self, drives: &[Drive]) -> Vec<Real> {
        let n = self.dofs;
        let zeros = vec![0.0; n];
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            let mut e = vec![0.0; n];
            e[i] = 1.0;
            let col = self.rnea(&zeros, &e, None, false).tau;
            for r in 0..n {
                m[r * n + i] = col[r];
            }
            m[i * n + i] += drives[i].armature;
        }
        m
    }
}

fn read_seed(values: &[Real], len: usize) -> Vec<Real> {
    if values.is_empty() {
        vec![0.0; len]
    } else {
        values.to_vec()
    }
}

fn sv_at(values: &[Real], i: usize) -> SpatialVector {
    SpatialVector::new(
        Vec3::from_slice(&values[i * 6..i * 6 + 3]),
        Vec3::from_slice(&values[i * 6 + 3..i * 6 + 6]),
    )
}

fn add_sv(values: &mut [Real], i: usize, v: SpatialVector) {
    for k in 0..3 {
        values[i * 6 + k] += v.linear[k];
        values[i * 6 + 3 + k] += v.angular[k];
    }
}

/// Adds the joint seeds implied by pose and COM-twist seeds on the output bodies.
fn kinematics_vjp(
    tree: &Tree,
    poses: &[Transform],
    qd: &[Real],
    body_q: &[Real],
    body_qd: &[Real],
    adj_q: &mut [Real],
    adj_qd: &mut [Real],
) {
    let n = tree.links.len();
    let mut twist = vec![SpatialVector::ZERO; n];
    for (j, l) in tree.links.iter().enumerate() {
        let parent = l.parent.map_or(SpatialVector::ZERO, |p| twist[p]);
        twist[j] = parent + l.s.scale(tree.rate(qd, j));
    }
    for (j, l) in tree.links.iter().enumerate() {
        let b = l.body;
        let pose = poses[b];
        let (gp, gr) = if body_q.is_empty() {
            (Vec3::ZERO, Quat::from_xyzw(0.0, 0.0, 0.0, 0.0))
        } else {
            let g = &body_q[b * 7..b * 7 + 7];
            (
                Vec3::new(g[0], g[1], g[2]),
                Quat::from_xyzw(g[3], g[4], g[5], g[6]),
            )
        };
        let (hl, ha) = if body_qd.is_empty() {
            (Vec3::ZERO, Vec3::ZERO)
        } else {
            let h = sv_at(body_qd, b);
            (h.linear, h.angular)
        };
        let c = l.com;
        let v = twist[j];
        for &k in &tree.chains[j] {
            let link = &tree.links[k];
            let Some(d) = link.dof else { continue };
            let s = link.s;
            let dp = s.linear + s.angular.cross(pose.position);
            let dr =
                Quat::from_xyzw(s.angular.x, s.angular.y, s.angular.z, 0.0) * pose.rotation * 0.5;
            let dv = spatial_cross(s, v - twist[k]);
            let dc = s.linear + s.angular.cross(c);
            adj_q[d] += gp.dot(dp)
                + gr.dot(dr)
                + hl.dot(dv.linear + dv.angular.cross(c) + v.angular.cross(dc))
                + ha.dot(dv.angular);
            adj_qd[d] += hl.dot(s.linear + s.angular.cross(c)) + ha.dot(s.angular);
        }
    }
}

impl Differentiable for FeatherstoneSolver {
    type Record = FeatherstoneRecord;

    fn forward(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<FeatherstoneRecord> {
        validate(self, model, control, contacts)?;
        let count = self.substeps.max(1);
        let h = dt / count as Real;
        let mut wrench = state_in.body_f.host()?.to_vec();
        let external = !control.body_external_f.is_empty();
        if external {
            for (w, e) in wrench.iter_mut().zip(control.body_external_f.host()?) {
                *w = *w + *e;
            }
        }
        let saved = self.substeps;
        self.substeps = 1;
        let mut substeps = Vec::with_capacity(count);
        let mut current = state_in.clone_host()?;
        let mut stepped = Ok(());
        for s in 0..count {
            let mut posed = current.clone_host()?;
            eval_fk(model, &mut posed)?;
            substeps.push(Substep {
                q: current.joint_q.host()?.to_vec(),
                qd: current.joint_qd.host()?.to_vec(),
                poses: posed.body_q.host()?.to_vec(),
            });
            stepped = self.step(model, &current, control, contacts, h, state_out);
            if stepped.is_err() {
                break;
            }
            if s + 1 < count {
                current = state_out.clone_host()?;
            }
        }
        self.substeps = saved;
        stepped?;
        Ok(FeatherstoneRecord {
            substeps,
            out_poses: state_out.body_q.host()?.to_vec(),
            q_out: state_out.joint_q.host()?.to_vec(),
            qd_out: state_out.joint_qd.host()?.to_vec(),
            wrench,
            external,
            drives: read_drives(model, control)?,
            dt: h,
        })
    }

    fn vjp(
        &mut self,
        model: &Model,
        record: &FeatherstoneRecord,
        adjoint: &StateGrad,
    ) -> Result<StepGrads> {
        let n = model.joint_dof_total;
        let bodies = model.body_count;
        for seed in [
            &adjoint.particle_q,
            &adjoint.particle_qd,
            &adjoint.particle_f,
        ] {
            if seed.iter().any(|&g| g != 0.0) {
                return Err(unsupported("a particle seed"));
            }
        }
        let mut adj_q = read_seed(&adjoint.joint_q, n);
        let mut adj_qd = read_seed(&adjoint.joint_qd, n);
        if !adjoint.body_q.is_empty() || !adjoint.body_qd.is_empty() {
            let tree = Tree::build(model, &record.out_poses, &record.q_out)?;
            kinematics_vjp(
                &tree,
                &record.out_poses,
                &record.qd_out,
                &adjoint.body_q,
                &adjoint.body_qd,
                &mut adj_q,
                &mut adj_qd,
            );
        }
        let mut wrench_grad = vec![0.0; bodies * 6];
        let worlds = model.gravity.host()?.len();
        let mut model_grad = ModelGrad {
            gravity: vec![0.0; worlds * 3],
            joint_armature: vec![0.0; n],
            joint_friction: vec![0.0; n],
            ..ModelGrad::default()
        };
        let mut control = ControlGrad {
            joint_force: vec![0.0; n],
            joint_target_pos: vec![0.0; n],
            joint_target_vel: vec![0.0; n],
            ..ControlGrad::default()
        };
        let world = model.body_world.host()?;
        for step in record.substeps.iter().rev() {
            let tree = Tree::build(model, &step.poses, &step.q)?;
            let efforts: Vec<Effort> = (0..n)
                .map(|d| effort(&record.drives[d], step.q[d], step.qd[d]))
                .collect();
            let bias = tree
                .rnea(&step.qd, &vec![0.0; n], Some(&record.wrench), true)
                .tau;
            let rhs: Vec<Real> = (0..n).map(|d| efforts[d].tau - bias[d]).collect();
            let mut m = tree.mass_matrix(&record.drives);
            let qdd = dense_chol_solve(&mut m.clone(), &rhs, n)?;
            let mut adj_qdd = vec![0.0; n];
            for d in 0..n {
                let velocity = step.qd[d] + qdd[d] * record.dt;
                let (_, cap) = clamp_mask(velocity, record.drives[d].velocity_cap);
                let g = (adj_qd[d] + record.dt * adj_q[d]) * cap;
                adj_qd[d] = g;
                adj_qdd[d] = g * record.dt;
            }
            let lambda = dense_chol_solve(&mut m, &adj_qdd, n)?;
            let pass = tree.rnea(&step.qd, &qdd, Some(&record.wrench), true);
            for (j, link) in tree.links.iter().enumerate() {
                let Some(d) = link.dof else { continue };
                let dq = tree.tangent(&pass, &step.qd, &qdd, &record.wrench, Seed::Q(j));
                let dqd = tree.tangent(&pass, &step.qd, &qdd, &record.wrench, Seed::Qd(j));
                let e = &efforts[d];
                let l = lambda[d];
                adj_q[d] += e.dq * l - dq.iter().zip(&lambda).map(|(a, b)| a * b).sum::<Real>();
                adj_qd[d] += e.dqd * l - dqd.iter().zip(&lambda).map(|(a, b)| a * b).sum::<Real>();
                control.joint_force[d] += e.dforce * l;
                control.joint_target_pos[d] += e.dpos * l;
                control.joint_target_vel[d] += e.dvel * l;
                model_grad.joint_friction[d] += e.dfriction * l;
                model_grad.joint_armature[d] -= qdd[d] * l;
            }
            for (j, link) in tree.links.iter().enumerate() {
                let mut pull = SpatialVector::ZERO;
                for &k in &tree.chains[j] {
                    let k_link = &tree.links[k];
                    if let Some(d) = k_link.dof {
                        let s = k_link.s;
                        pull = pull
                            + SpatialVector::new(s.linear + s.angular.cross(link.com), s.angular)
                                .scale(lambda[d]);
                    }
                }
                add_sv(&mut wrench_grad, link.body, pull);
                let w = world[link.body].max(0) as usize;
                for k in 0..3 {
                    model_grad.gravity[w * 3 + k] += link.mass * pull.linear[k];
                }
            }
        }
        let mut body_f = read_seed(&adjoint.body_f, bodies * 6);
        for (f, w) in body_f.iter_mut().zip(&wrench_grad) {
            *f += w;
        }
        if record.external {
            control.body_external_f = wrench_grad;
        }
        Ok(StepGrads {
            state: StateGrad {
                joint_q: adj_q,
                joint_qd: adj_qd,
                body_q: vec![0.0; bodies * 7],
                body_qd: vec![0.0; bodies * 6],
                body_f,
                ..StateGrad::default()
            },
            control,
            model: model_grad,
        })
    }
}
