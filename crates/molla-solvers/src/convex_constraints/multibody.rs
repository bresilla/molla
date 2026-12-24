//! Generalized-coordinate view of a `Model`: dof tree, motion subspaces,
//! composite-rigid-body mass matrix and recursive Newton-Euler bias forces.
//!
//! Spatial vectors of one dof tree are expressed in world axes about a fixed
//! tree origin (the root body's centre of mass at the start of the step).

use molla_core::{Error, Result};
use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::{BodyFlags, Control, JointType, Model, State};

use super::tree::TreeMass;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Motion {
    pub ang: Vec3,
    pub lin: Vec3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Force {
    pub ang: Vec3,
    pub lin: Vec3,
}

impl Motion {
    pub fn new(ang: Vec3, lin: Vec3) -> Self {
        Self { ang, lin }
    }

    fn add(self, o: Self) -> Self {
        Self::new(self.ang + o.ang, self.lin + o.lin)
    }

    fn scale(self, s: Real) -> Self {
        Self::new(self.ang * s, self.lin * s)
    }

    fn cross_motion(self, o: Self) -> Self {
        Self::new(
            self.ang.cross(o.ang),
            self.ang.cross(o.lin) + self.lin.cross(o.ang),
        )
    }

    fn cross_force(self, f: Force) -> Force {
        Force {
            ang: self.ang.cross(f.ang) + self.lin.cross(f.lin),
            lin: self.ang.cross(f.lin),
        }
    }

    fn dot(self, f: Force) -> Real {
        self.ang.dot(f.ang) + self.lin.dot(f.lin)
    }

    /// Re-express about `to` a motion given about `from`.
    fn shift(self, from: Vec3, to: Vec3) -> Self {
        Self::new(self.ang, self.lin + self.ang.cross(to - from))
    }

    /// Velocity of `point` for a motion about `origin`.
    pub fn point_velocity(self, origin: Vec3, point: Vec3) -> Vec3 {
        self.lin + self.ang.cross(point - origin)
    }
}

impl Force {
    fn add(self, o: Self) -> Self {
        Self {
            ang: self.ang + o.ang,
            lin: self.lin + o.lin,
        }
    }

    fn sub(self, o: Self) -> Self {
        Self {
            ang: self.ang - o.ang,
            lin: self.lin - o.lin,
        }
    }
}

/// Rigid-body inertia about a tree origin: mass, first moment, rotational inertia.
#[derive(Clone, Copy, Debug, Default)]
struct Inertia {
    m: Real,
    h: Vec3,
    i: Mat3,
}

impl Inertia {
    fn body(mass: Real, com: Vec3, inertia_com: Mat3, origin: Vec3) -> Self {
        let r = com - origin;
        let parallel = Mat3::from_diagonal(Vec3::splat(r.length_squared()))
            - Mat3::from_cols(r * r.x, r * r.y, r * r.z);
        Self {
            m: mass,
            h: r * mass,
            i: inertia_com + parallel * mass,
        }
    }

    fn add(self, o: Self) -> Self {
        Self {
            m: self.m + o.m,
            h: self.h + o.h,
            i: self.i + o.i,
        }
    }

    fn apply(self, v: Motion) -> Force {
        Force {
            ang: self.i * v.ang + self.h.cross(v.lin),
            lin: v.lin * self.m - self.h.cross(v.ang),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BodyMode {
    Static,
    Kinematic,
    Moving,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DofSource {
    /// Model dof `dof` of joint `joint`.
    Joint { joint: u32, dof: u32 },
    /// Axis `axis` (0..3 COM translation, 3..6 rotation, world axes) of a jointless body.
    Loose { body: u32, axis: u8 },
}

/// Generalized coordinates of every moving body in a model, at one state.
#[derive(Debug, Default)]
pub(crate) struct Multibody {
    pub nv: usize,
    pub dof_parent: Vec<i32>,
    pub dof_body: Vec<u32>,
    pub dof_source: Vec<DofSource>,
    pub dof_origin: Vec<Vec3>,
    pub cdof: Vec<Motion>,
    pub cdof_dot: Vec<Motion>,
    pub qvel: Vec<Real>,
    pub body_mode: Vec<BodyMode>,
    pub body_joint: Vec<i32>,
    pub body_parent: Vec<i32>,
    pub body_order: Vec<u32>,
    pub body_last_dof: Vec<i32>,
    pub body_first_dof: Vec<i32>,
    pub body_ndof: Vec<u32>,
    pub body_pose: Vec<Transform>,
    pub body_com: Vec<Vec3>,
    pub body_origin: Vec<Vec3>,
    pub body_world: Vec<usize>,
    pub cvel: Vec<Motion>,
    pub cacc_bias: Vec<Motion>,
    pub joint_kind: Vec<JointType>,
    pub joint_active: Vec<bool>,
}

pub(crate) fn joint_kind(raw: u32) -> JointType {
    match raw {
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

fn unit(axis: usize) -> Vec3 {
    match axis {
        0 => Vec3::X,
        1 => Vec3::Y,
        _ => Vec3::Z,
    }
}

impl Multibody {
    /// Topology, kinematics and velocities of `model` at `state`, whose
    /// `body_q` must already hold forward kinematics of `joint_q`.
    pub fn build(model: &Model, state: &State) -> Result<Self> {
        let nb = model.body_count;
        let nj = model.joint_count;
        let flags = model.body_flags.host()?;
        let inv_mass = model.body_inv_mass.host()?;
        let jparent = model.joint_parent.host()?;
        let jchild = model.joint_child.host()?;
        let jtype = model.joint_type.host()?;
        let enabled = model.joint_enabled.host()?;
        let reversed = model.joint_reversed.host()?;
        let dof_off = model.joint_dof_offset.host()?;
        let world = model.body_world.host()?;
        let com_local = model.body_com.host()?;
        let qd = state.joint_qd.host()?;
        let pose = state.body_q.host()?;
        let body_qd = state.body_qd.host()?;

        let mut mb = Self {
            body_mode: vec![BodyMode::Moving; nb],
            body_joint: vec![-1; nb],
            body_parent: vec![-1; nb],
            body_last_dof: vec![-1; nb],
            body_first_dof: vec![-1; nb],
            body_ndof: vec![0; nb],
            body_pose: pose.to_vec(),
            body_com: (0..nb)
                .map(|b| pose[b].transform_point(com_local[b]))
                .collect(),
            body_origin: vec![Vec3::ZERO; nb],
            body_world: (0..nb).map(|b| world[b].max(0) as usize).collect(),
            cvel: vec![Motion::default(); nb],
            cacc_bias: vec![Motion::default(); nb],
            joint_kind: (0..nj).map(|j| joint_kind(jtype[j])).collect(),
            joint_active: vec![false; nj],
            ..Self::default()
        };
        for j in 0..nj {
            let c = jchild[j] as usize;
            if mb.body_joint[c] >= 0 {
                return Err(Error::Solver(format!(
                    "body {c} is the child of two joints"
                )));
            }
            mb.body_joint[c] = j as i32;
            mb.body_parent[c] = jparent[j];
        }
        for b in 0..nb {
            mb.body_mode[b] = if flags[b] & BodyFlags::FIXED != 0 {
                BodyMode::Static
            } else if flags[b] & BodyFlags::KINEMATIC != 0 {
                BodyMode::Kinematic
            } else if mb.body_joint[b] < 0 && inv_mass[b] <= 0.0 {
                BodyMode::Static
            } else {
                BodyMode::Moving
            };
        }
        for j in 0..nj {
            let kind = mb.joint_kind[j];
            let active = enabled[j] != 0
                && mb.body_mode[jchild[j] as usize] == BodyMode::Moving
                && kind.dof_count() > 0;
            if active && matches!(kind, JointType::D6 | JointType::Distance | JointType::Cable) {
                return Err(Error::Solver(format!(
                    "ConvexConstraintSolver does not support {kind:?} joints (joint {j})"
                )));
            }
            if active && reversed[j] != 0 {
                return Err(Error::Solver(format!(
                    "ConvexConstraintSolver does not support reversed joints (joint {j})"
                )));
            }
            mb.joint_active[j] = active;
        }

        let mut children: Vec<Vec<u32>> = vec![Vec::new(); nb];
        let mut roots = Vec::new();
        for b in 0..nb {
            let p = mb.body_parent[b];
            if p >= 0 {
                children[p as usize].push(b as u32);
            } else {
                roots.push(b as u32);
            }
        }
        let mut stack: Vec<u32> = roots.into_iter().rev().collect();
        while let Some(b) = stack.pop() {
            mb.body_order.push(b);
            stack.extend(children[b as usize].iter().rev());
        }
        if mb.body_order.len() != nb {
            return Err(Error::Solver("joint graph contains a cycle".into()));
        }

        for oi in 0..nb {
            let b = mb.body_order[oi] as usize;
            let p = mb.body_parent[b];
            let parent_last = if p >= 0 {
                mb.body_last_dof[p as usize]
            } else {
                -1
            };
            if mb.body_mode[b] != BodyMode::Moving {
                continue;
            }
            let first = mb.dof_parent.len() as i32;
            let j = mb.body_joint[b];
            if j >= 0 {
                let j = j as usize;
                if !mb.joint_active[j] {
                    mb.body_last_dof[b] = parent_last;
                    continue;
                }
                for (n, d) in (dof_off[j]..dof_off[j + 1]).enumerate() {
                    mb.dof_parent.push(if n == 0 {
                        parent_last
                    } else {
                        first + n as i32 - 1
                    });
                    mb.dof_body.push(b as u32);
                    mb.dof_source.push(DofSource::Joint {
                        joint: j as u32,
                        dof: d,
                    });
                    mb.qvel.push(qd[d as usize]);
                }
            } else {
                let v = body_qd[b];
                for axis in 0..6u8 {
                    mb.dof_parent.push(if axis == 0 {
                        -1
                    } else {
                        first + i32::from(axis) - 1
                    });
                    mb.dof_body.push(b as u32);
                    mb.dof_source.push(DofSource::Loose {
                        body: b as u32,
                        axis,
                    });
                    mb.qvel.push(if axis < 3 {
                        v.linear[usize::from(axis)]
                    } else {
                        v.angular[usize::from(axis) - 3]
                    });
                }
            }
            mb.body_first_dof[b] = first;
            mb.body_ndof[b] = (mb.dof_parent.len() as i32 - first) as u32;
            mb.body_last_dof[b] = mb.dof_parent.len() as i32 - 1;
        }
        mb.nv = mb.dof_parent.len();

        mb.dof_origin = vec![Vec3::ZERO; mb.nv];
        for k in 0..mb.nv {
            let p = mb.dof_parent[k];
            mb.dof_origin[k] = if p < 0 {
                mb.body_com[mb.dof_body[k] as usize]
            } else {
                mb.dof_origin[p as usize]
            };
        }
        for b in 0..nb {
            let last = mb.body_last_dof[b];
            mb.body_origin[b] = if last >= 0 {
                mb.dof_origin[last as usize]
            } else {
                mb.body_com[b]
            };
        }
        mb.motion_subspaces(model, state)?;
        Ok(mb)
    }

    fn motion_subspaces(&mut self, model: &Model, state: &State) -> Result<()> {
        let x_p = model.joint_x_p.host()?;
        let axis = model.joint_axis.host()?;
        let coord_off = model.joint_coord_offset.host()?;
        let q = state.joint_q.host()?;
        let body_qd = state.body_qd.host()?;
        self.cdof = vec![Motion::default(); self.nv];
        self.cdof_dot = vec![Motion::default(); self.nv];
        for oi in 0..self.body_order.len() {
            let b = self.body_order[oi] as usize;
            let p = self.body_parent[b];
            match self.body_mode[b] {
                BodyMode::Static => continue,
                BodyMode::Kinematic => {
                    self.cvel[b] = Motion::new(body_qd[b].angular, body_qd[b].linear);
                    continue;
                }
                BodyMode::Moving => {}
            }
            let origin = self.body_origin[b];
            let (base, base_acc) = if p >= 0 {
                let p = p as usize;
                let (from, to) = (self.body_origin[p], origin);
                (
                    self.cvel[p].shift(from, to),
                    self.cacc_bias[p].shift(from, to),
                )
            } else {
                (Motion::default(), Motion::default())
            };
            if self.body_first_dof[b] < 0 {
                self.cvel[b] = base;
                self.cacc_bias[b] = base_acc;
                continue;
            }
            let first = self.body_first_dof[b] as usize;
            let n = self.body_ndof[b] as usize;
            let (frame, pivot, translational) = match self.dof_source[first] {
                DofSource::Loose { .. } => {
                    let c = self.body_com[b];
                    (Transform::from_translation(c), c, 3)
                }
                DofSource::Joint { joint, .. } => {
                    let j = joint as usize;
                    let parent_pose = if p >= 0 {
                        self.body_pose[p as usize]
                    } else {
                        Transform::IDENTITY
                    };
                    let f = parent_pose.compose(&x_p[j]);
                    match self.joint_kind[j] {
                        JointType::Free => {
                            let c = coord_off[j] as usize;
                            let t = Vec3::new(q[c], q[c + 1], q[c + 2]);
                            (f, f.position + f.rotation * t, 3)
                        }
                        JointType::Prismatic => (f, f.position, 1),
                        _ => (f, f.position, 0),
                    }
                }
            };
            let rotation = |a: Vec3, at: Vec3| Motion::new(a, (at - origin).cross(a));
            for k in 0..n {
                let dof = first + k;
                self.cdof[dof] = match self.dof_source[dof] {
                    DofSource::Loose { axis, .. } => {
                        let e = unit(usize::from(axis) % 3);
                        if axis < 3 {
                            Motion::new(Vec3::ZERO, e)
                        } else {
                            rotation(e, pivot)
                        }
                    }
                    DofSource::Joint { joint, .. } => {
                        let j = joint as usize;
                        match self.joint_kind[j] {
                            JointType::Revolute => {
                                rotation(frame.rotation * axis[j].normalize(), frame.position)
                            }
                            JointType::Prismatic => {
                                Motion::new(Vec3::ZERO, frame.rotation * axis[j].normalize())
                            }
                            JointType::Ball => rotation(frame.rotation * unit(k), frame.position),
                            _ if k < 3 => Motion::new(Vec3::ZERO, frame.rotation * unit(k)),
                            _ => rotation(frame.rotation * unit(k - 3), pivot),
                        }
                    }
                };
            }
            let lead = translational.min(n);
            let mut moved = base;
            for k in 0..lead {
                let dof = first + k;
                self.cdof_dot[dof] = base.cross_motion(self.cdof[dof]);
                moved = moved.add(self.cdof[dof].scale(self.qvel[dof]));
            }
            if lead < n {
                for k in lead..n {
                    let dof = first + k;
                    self.cdof_dot[dof] = moved.cross_motion(self.cdof[dof]);
                }
            }
            let mut v = base;
            let mut acc = base_acc;
            for k in 0..n {
                v = v.add(self.cdof[first + k].scale(self.qvel[first + k]));
                acc = acc.add(self.cdof_dot[first + k].scale(self.qvel[first + k]));
            }
            self.cvel[b] = v;
            self.cacc_bias[b] = acc;
        }
        Ok(())
    }

    fn body_inertias(&self, model: &Model) -> Result<Vec<Inertia>> {
        let masses = model.body_mass.host()?;
        let inertia = model.body_inertia.host()?;
        Ok((0..self.body_pose.len())
            .map(|b| {
                if self.body_mode[b] != BodyMode::Moving {
                    return Inertia::default();
                }
                let rot = Mat3::from_quat(self.body_pose[b].rotation);
                let world = rot * inertia[b] * rot.transpose();
                Inertia::body(masses[b], self.body_com[b], world, self.body_origin[b])
            })
            .collect())
    }

    fn joins_parent(&self, b: usize) -> Option<usize> {
        let p = self.body_parent[b];
        (p >= 0 && self.body_last_dof[p as usize] >= 0 && self.body_mode[b] == BodyMode::Moving)
            .then_some(p as usize)
    }

    /// Joint-space inertia including armature, written into `mass`.
    pub fn mass_matrix(&self, model: &Model, mass: &mut TreeMass) -> Result<()> {
        let mut composite = self.body_inertias(model)?;
        for oi in (0..self.body_order.len()).rev() {
            let b = self.body_order[oi] as usize;
            if let Some(p) = self.joins_parent(b) {
                composite[p] = composite[p].add(composite[b]);
            }
        }
        mass.clear();
        let armature = model.joint_armature.host()?;
        for k in 0..self.nv {
            let f = composite[self.dof_body[k] as usize].apply(self.cdof[k]);
            mass.add(k, k, self.cdof[k].dot(f));
            if let DofSource::Joint { dof, .. } = self.dof_source[k] {
                mass.add(k, k, armature.get(dof as usize).copied().unwrap_or(0.0));
            }
            let mut j = self.dof_parent[k];
            while j >= 0 {
                mass.add(k, j as usize, self.cdof[j as usize].dot(f));
                j = self.dof_parent[j as usize];
            }
        }
        Ok(())
    }

    /// Bias forces `C(q, v) + g(q)` minus external body wrenches, per dof.
    pub fn bias(
        &self,
        model: &Model,
        state: &State,
        control: &Control,
        out: &mut Vec<Real>,
    ) -> Result<()> {
        let inertia = self.body_inertias(model)?;
        let gravity = model.gravity.host()?;
        let body_f = state.body_f.host()?;
        let ext = control.body_external_f.host()?;
        let nb = self.body_pose.len();
        let mut cacc = vec![Motion::default(); nb];
        let mut force = vec![Force::default(); nb];
        for &b in &self.body_order {
            let b = b as usize;
            let g = gravity
                .get(self.body_world[b])
                .copied()
                .unwrap_or(Vec3::ZERO);
            let ground = Motion::new(Vec3::ZERO, -g);
            if self.body_mode[b] != BodyMode::Moving {
                cacc[b] = ground;
                continue;
            }
            let p = self.body_parent[b];
            let origin = self.body_origin[b];
            let mut a = if p >= 0 {
                let p = p as usize;
                cacc[p].shift(self.body_origin[p], origin)
            } else {
                ground
            };
            if self.body_first_dof[b] >= 0 {
                let first = self.body_first_dof[b] as usize;
                for k in first..first + self.body_ndof[b] as usize {
                    a = a.add(self.cdof_dot[k].scale(self.qvel[k]));
                }
            }
            cacc[b] = a;
            let v = self.cvel[b];
            let iv = inertia[b].apply(v);
            let mut wrench = body_f.get(b).copied().unwrap_or(SpatialVector::ZERO);
            if let Some(e) = ext.get(b) {
                wrench = wrench + *e;
            }
            let lever = self.body_com[b] - origin;
            force[b] = inertia[b].apply(a).add(v.cross_force(iv)).sub(Force {
                ang: wrench.angular + lever.cross(wrench.linear),
                lin: wrench.linear,
            });
        }
        for oi in (0..self.body_order.len()).rev() {
            let b = self.body_order[oi] as usize;
            if let Some(p) = self.joins_parent(b) {
                force[p] = force[p].add(force[b]);
            }
        }
        out.clear();
        out.extend((0..self.nv).map(|k| self.cdof[k].dot(force[self.dof_body[k] as usize])));
        Ok(())
    }

    /// Append `(dof, sign * d(dir . v_point)/d qdot)` for a world `point` on `body`.
    pub fn point_jacobian(
        &self,
        body: usize,
        point: Vec3,
        dir: Vec3,
        sign: Real,
        out: &mut Vec<(usize, Real)>,
    ) {
        let mut k = self.body_last_dof[body];
        while k >= 0 {
            let ku = k as usize;
            let s = self.cdof[ku];
            let r = point - self.dof_origin[ku];
            let v = s.lin.dot(dir) + s.ang.dot(r.cross(dir));
            if v != 0.0 {
                out.push((ku, sign * v));
            }
            k = self.dof_parent[ku];
        }
    }

    /// Append `(dof, sign * d(axis . omega)/d qdot)` for `body`.
    pub fn angular_jacobian(
        &self,
        body: usize,
        axis: Vec3,
        sign: Real,
        out: &mut Vec<(usize, Real)>,
    ) {
        let mut k = self.body_last_dof[body];
        while k >= 0 {
            let ku = k as usize;
            let v = self.cdof[ku].ang.dot(axis);
            if v != 0.0 {
                out.push((ku, sign * v));
            }
            k = self.dof_parent[ku];
        }
    }

    /// World velocity of `point` on `body` (zero for the world).
    pub fn point_velocity(&self, body: Option<usize>, point: Vec3) -> Vec3 {
        body.map_or(Vec3::ZERO, |b| {
            self.cvel[b].point_velocity(self.body_origin[b], point)
        })
    }

    /// World angular velocity of `body` (zero for the world).
    pub fn angular_velocity(&self, body: Option<usize>) -> Vec3 {
        body.map_or(Vec3::ZERO, |b| self.cvel[b].ang)
    }

    /// Acceleration of `point` on `body` at zero joint acceleration and no gravity.
    pub fn point_bias(&self, body: Option<usize>, point: Vec3) -> Vec3 {
        body.map_or(Vec3::ZERO, |b| {
            let a = self.cacc_bias[b];
            let r = point - self.body_origin[b];
            a.lin + a.ang.cross(r) + self.cvel[b].ang.cross(self.point_velocity(Some(b), point))
        })
    }

    /// Angular acceleration of `body` at zero joint acceleration.
    pub fn angular_bias(&self, body: Option<usize>) -> Vec3 {
        body.map_or(Vec3::ZERO, |b| self.cacc_bias[b].ang)
    }
}
