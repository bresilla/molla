//! Point kinematics over a model's generalized coordinates.
//!
//! A [`PointKinematics`] walks from a body up its joint chain and yields the
//! motion columns that move a world point on that body. The same walk gives
//! point velocities (`J q̇`) and maps world wrenches to generalized forces
//! (`Jᵀ f`), so both directions agree by construction, and the column rates
//! (`J̇`) follow from the same joint axes. Joint columns follow
//! [`crate::eval_body_velocities`]; a body that is not the child of any joint
//! moves with its own six world dofs (COM velocity, angular velocity).

use molla_core::{BodyId, Error, Result};
use molla_math::{Quat, Real, SpatialVector, Transform, Vec3};

use crate::{BodyFlags, Control, JointType, Model, State};

/// Motion of a world point produced by one unit dof velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DofColumn {
    /// Model dof index (into `joint_qd` / `joint_force`).
    pub dof: usize,
    /// Velocity of the queried point per unit dof velocity.
    pub linear: Vec3,
    /// Angular velocity per unit dof velocity.
    pub angular: Vec3,
}

/// Contribution of the chain to a point: joint dof columns, then at most one jointless base body.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PointChain {
    /// Joint dof columns along the chain, leaf first.
    pub dofs: Vec<DofColumn>,
    /// Jointless dynamic body carrying the chain (moves with its own world dofs).
    pub loose: Option<usize>,
}

/// Generalized force: joint efforts plus world wrenches (at the COM) on jointless bodies.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneralizedForce {
    /// Effort per model dof, length `joint_dof_total`.
    pub joint: Vec<Real>,
    /// World wrench at the COM per body; only jointless dynamic bodies are written.
    pub body: Vec<SpatialVector>,
}

impl GeneralizedForce {
    /// Zero generalized force sized for `model`.
    #[must_use]
    pub fn zeros(model: &Model) -> Self {
        Self {
            joint: vec![0.0; model.joint_dof_total],
            body: vec![SpatialVector::ZERO; model.body_count],
        }
    }

    /// `self += other * scale`.
    pub fn add_scaled(&mut self, other: &Self, scale: Real) {
        for (a, b) in self.joint.iter_mut().zip(&other.joint) {
            *a += b * scale;
        }
        for (a, b) in self.body.iter_mut().zip(&other.body) {
            *a = *a + *b * scale;
        }
    }

    /// Scale every entry by `s`.
    pub fn scale(&mut self, s: Real) {
        self.joint.iter_mut().for_each(|v| *v *= s);
        self.body.iter_mut().for_each(|v| *v = *v * s);
    }

    /// True when every entry is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.joint.iter().all(|v| *v == 0.0) && self.body.iter().all(|v| *v == SpatialVector::ZERO)
    }

    /// Power `fᵀ q̇` against the state's generalized velocity.
    pub fn power(&self, state: &State) -> Result<Real> {
        let qd = state.joint_qd.host()?;
        let velocities = state.body_qd.host()?;
        let mut p: Real = self.joint.iter().zip(qd).map(|(f, v)| f * v).sum();
        for (w, v) in self.body.iter().zip(velocities) {
            p += w.linear.dot(v.linear) + w.angular.dot(v.angular);
        }
        Ok(p)
    }

    /// Add into `control.joint_force` and `control.body_external_f`.
    pub fn add_to_control(&self, control: &mut Control) -> Result<()> {
        if !self.joint.is_empty() {
            let forces = control.joint_force.host_mut()?;
            if forces.len() != self.joint.len() {
                return Err(Error::Solver(
                    "generalized force: control dof count does not match the model".into(),
                ));
            }
            for (a, b) in forces.iter_mut().zip(&self.joint) {
                *a += b;
            }
        }
        if self.body.iter().any(|w| *w != SpatialVector::ZERO) {
            let wrenches = control.body_external_f.host_mut()?;
            if wrenches.len() != self.body.len() {
                return Err(Error::Solver(
                    "generalized force: control body count does not match the model".into(),
                ));
            }
            for (a, b) in wrenches.iter_mut().zip(&self.body) {
                *a = *a + *b;
            }
        }
        Ok(())
    }
}

/// Unit motion of one joint dof about `origin`; `slide` is the origin's rate
/// relative to the body carrying the joint frame.
struct JointAxis {
    dof: usize,
    linear: Vec3,
    angular: Vec3,
    origin: Vec3,
    slide: Vec3,
}

/// Host view of a model and state for point Jacobian queries.
pub struct PointKinematics<'a> {
    model: &'a Model,
    poses: &'a [Transform],
    velocities: &'a [SpatialVector],
    q: &'a [Real],
    qd: &'a [Real],
    com: &'a [Vec3],
    flags: &'a [u32],
    mass: &'a [Real],
    parent_joint: Vec<i32>,
    joint_parent: &'a [i32],
    joint_reversed: &'a [u32],
    joint_type: &'a [u32],
    joint_axis: &'a [Vec3],
    joint_enabled: &'a [u32],
    coord_offset: &'a [u32],
    dof_offset: &'a [u32],
    lower: &'a [Real],
    upper: &'a [Real],
}

impl<'a> PointKinematics<'a> {
    /// Borrow the host arrays of `model` and `state`.
    pub fn new(model: &'a Model, state: &'a State) -> Result<Self> {
        let children = model.joint_child.host()?;
        let mut parent_joint = vec![-1i32; model.body_count];
        for (j, &c) in children.iter().enumerate().take(model.joint_count) {
            if c >= 0 && (c as usize) < model.body_count {
                parent_joint[c as usize] = j as i32;
            }
        }
        Ok(Self {
            model,
            poses: state.body_q.host()?,
            velocities: state.body_qd.host()?,
            q: state.joint_q.host()?,
            qd: state.joint_qd.host()?,
            com: model.body_com.host()?,
            flags: model.body_flags.host()?,
            mass: model.body_mass.host()?,
            parent_joint,
            joint_parent: model.joint_parent.host()?,
            joint_reversed: model.joint_reversed.host()?,
            joint_type: model.joint_type.host()?,
            joint_axis: model.joint_axis.host()?,
            joint_enabled: model.joint_enabled.host()?,
            coord_offset: model.joint_coord_offset.host()?,
            dof_offset: model.joint_dof_offset.host()?,
            lower: model.joint_limit_lower.host()?,
            upper: model.joint_limit_upper.host()?,
        })
    }

    /// The model these queries read.
    #[must_use]
    pub fn model(&self) -> &'a Model {
        self.model
    }

    /// Joint coordinates of the state.
    #[must_use]
    pub fn joint_q(&self) -> &'a [Real] {
        self.q
    }

    /// Joint velocities of the state.
    #[must_use]
    pub fn joint_qd(&self) -> &'a [Real] {
        self.qd
    }

    /// World twist (COM linear, angular) of `body` from the state.
    #[must_use]
    pub fn body_twist(&self, body: BodyId) -> SpatialVector {
        if body == BodyId::NONE {
            SpatialVector::ZERO
        } else {
            SpatialVector::new(
                self.point_velocity(body, self.body_com(body)),
                self.angular_velocity(body),
            )
        }
    }

    /// World pose of `body`; the world frame for [`BodyId::NONE`].
    #[must_use]
    pub fn body_pose(&self, body: BodyId) -> Transform {
        if body == BodyId::NONE {
            Transform::IDENTITY
        } else {
            self.poses[body.index()]
        }
    }

    /// World COM of `body` (origin for the world).
    #[must_use]
    pub fn body_com(&self, body: BodyId) -> Vec3 {
        if body == BodyId::NONE {
            Vec3::ZERO
        } else {
            self.poses[body.index()].transform_point(self.com[body.index()])
        }
    }

    /// Joint that has `body` as its child, if any.
    #[must_use]
    pub fn parent_joint(&self, body: BodyId) -> Option<usize> {
        if body == BodyId::NONE {
            return None;
        }
        let j = self.parent_joint[body.index()];
        (j >= 0).then_some(j as usize)
    }

    /// Check that `body` is the world or a valid body index.
    pub fn check_body(&self, body: BodyId) -> Result<()> {
        if body != BodyId::NONE && body.index() >= self.model.body_count {
            return Err(Error::Solver(format!(
                "kinematics: body {} out of range",
                body.0
            )));
        }
        Ok(())
    }

    /// Dof columns moving world `point` rigidly attached to `body`.
    #[must_use]
    pub fn chain(&self, body: BodyId, point: Vec3) -> PointChain {
        let mut out = PointChain::default();
        if body == BodyId::NONE {
            return out;
        }
        let mut b = body.index();
        loop {
            if self.flags[b] & BodyFlags::IMMOVABLE != 0 {
                return out;
            }
            let j = self.parent_joint[b];
            if j < 0 {
                if self.mass[b] > 0.0 {
                    out.loose = Some(b);
                }
                return out;
            }
            let mut axes = Vec::new();
            self.joint_axes(j as usize, &mut axes);
            out.dofs.extend(axes.iter().map(|a| DofColumn {
                dof: a.dof,
                linear: a.linear + a.angular.cross(point - a.origin),
                angular: a.angular,
            }));
            let parent = self.joint_parent[j as usize];
            if parent < 0 {
                return out;
            }
            b = parent as usize;
        }
    }

    /// Time derivatives of the [`Self::chain`] joint columns at the state's velocities.
    #[must_use]
    pub fn chain_rate(&self, body: BodyId, point: Vec3) -> Vec<DofColumn> {
        let mut out = Vec::new();
        if body == BodyId::NONE {
            return out;
        }
        let point_rate = self.point_velocity(body, point);
        let mut b = body.index();
        let mut axes = Vec::new();
        while self.flags[b] & BodyFlags::IMMOVABLE == 0 && self.parent_joint[b] >= 0 {
            let j = self.parent_joint[b] as usize;
            let base = if self.joint_reversed[j] != 0 {
                b as i32
            } else {
                self.joint_parent[j]
            };
            let base = if base < 0 {
                BodyId::NONE
            } else {
                BodyId::from_index(base as usize)
            };
            let spin = self.angular_velocity(base);
            axes.clear();
            self.joint_axes(j, &mut axes);
            for a in &axes {
                let origin_rate = self.point_velocity(base, a.origin) + a.slide;
                let arm = point - a.origin;
                out.push(DofColumn {
                    dof: a.dof,
                    linear: spin.cross(a.linear)
                        + spin.cross(a.angular).cross(arm)
                        + a.angular.cross(point_rate - origin_rate),
                    angular: spin.cross(a.angular),
                });
            }
            if self.joint_parent[j] < 0 {
                break;
            }
            b = self.joint_parent[j] as usize;
        }
        out
    }

    fn joint_axes(&self, j: usize, out: &mut Vec<JointAxis>) {
        if self.joint_enabled[j] == 0 {
            return;
        }
        let Ok((frame, direction)) = self.model.joint_motion_frame(self.poses, self.q, j) else {
            return;
        };
        let v = self.dof_offset[j] as usize;
        let c = self.coord_offset[j] as usize;
        let r = frame.rotation;
        let mut origin = frame.position;
        let mut slide = Vec3::ZERO;
        let locked = |k: usize| {
            self.lower[v + k].is_finite()
                && self.upper[v + k].is_finite()
                && (self.upper[v + k] - self.lower[v + k]).abs() < 1e-12
        };
        let axes = [r * Vec3::X, r * Vec3::Y, r * Vec3::Z];
        let kind = joint_type_from_u32(self.joint_type[j]);
        if matches!(kind, JointType::Free | JointType::Distance | JointType::D6) {
            slide = r * Vec3::new(self.qd[v], self.qd[v + 1], self.qd[v + 2]);
        }
        let mut push = |dof: usize, lin: Vec3, ang: Vec3, origin: Vec3, slide: Vec3| {
            out.push(JointAxis {
                dof,
                linear: lin * direction,
                angular: ang * direction,
                origin,
                slide,
            });
        };
        match kind {
            JointType::Revolute if !locked(0) => {
                push(v, Vec3::ZERO, r * self.joint_axis[j], origin, slide);
            }
            JointType::Prismatic if !locked(0) => {
                push(v, r * self.joint_axis[j], Vec3::ZERO, origin, slide);
            }
            JointType::Ball if !(0..3).all(locked) => {
                for (k, a) in axes.into_iter().enumerate() {
                    push(v + k, Vec3::ZERO, a, origin, slide);
                }
            }
            JointType::Free | JointType::Distance => {
                for (k, a) in axes.into_iter().enumerate() {
                    push(v + k, a, Vec3::ZERO, origin, slide);
                    push(v + 3 + k, Vec3::ZERO, a, origin, slide);
                }
            }
            JointType::D6 => {
                let fully_locked = (3..6).all(locked);
                for (k, a) in axes.into_iter().enumerate() {
                    if !locked(k) {
                        push(v + k, a, Vec3::ZERO, origin, slide);
                    }
                    if !fully_locked {
                        push(v + 3 + k, Vec3::ZERO, a, origin, slide);
                    }
                }
            }
            JointType::Cable => {
                origin += r * Vec3::Z * self.q[c];
                slide = r * Vec3::Z * self.qd[v];
                push(v, r * Vec3::Z, Vec3::ZERO, origin, slide);
                push(v + 1, Vec3::ZERO, r * Vec3::X, origin, slide);
            }
            _ => {}
        }
    }

    /// World velocity of `point` rigidly attached to `body`.
    #[must_use]
    pub fn point_velocity(&self, body: BodyId, point: Vec3) -> Vec3 {
        let chain = self.chain(body, point);
        let mut v = Vec3::ZERO;
        for col in &chain.dofs {
            v += col.linear * self.qd[col.dof];
        }
        if let Some(b) = chain.loose {
            let com = self.poses[b].transform_point(self.com[b]);
            v += self.velocities[b].linear + self.velocities[b].angular.cross(point - com);
        }
        v
    }

    /// World angular velocity of `body`.
    #[must_use]
    pub fn angular_velocity(&self, body: BodyId) -> Vec3 {
        let chain = self.chain(body, self.body_com(body));
        let mut w = Vec3::ZERO;
        for col in &chain.dofs {
            w += col.angular * self.qd[col.dof];
        }
        if let Some(b) = chain.loose {
            w += self.velocities[b].angular;
        }
        w
    }

    /// Add the generalized force of world `force` at `point` plus pure `torque` on `body`.
    pub fn add_wrench(
        &self,
        body: BodyId,
        point: Vec3,
        force: Vec3,
        torque: Vec3,
        out: &mut GeneralizedForce,
    ) {
        let chain = self.chain(body, point);
        for col in &chain.dofs {
            out.joint[col.dof] += col.linear.dot(force) + col.angular.dot(torque);
        }
        if let Some(b) = chain.loose {
            let com = self.poses[b].transform_point(self.com[b]);
            out.body[b] =
                out.body[b] + SpatialVector::new(force, (point - com).cross(force) + torque);
        }
    }

    /// Dofs and loose bodies that move `body`, used to cancel shared ancestors.
    #[must_use]
    pub fn ancestors(&self, body: BodyId) -> (Vec<usize>, Option<usize>) {
        let chain = self.chain(body, self.body_com(body));
        (chain.dofs.iter().map(|c| c.dof).collect(), chain.loose)
    }
}

pub(crate) fn joint_type_from_u32(v: u32) -> JointType {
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

/// Type of joint `joint` in `model`.
pub fn joint_type(model: &Model, joint: usize) -> Result<JointType> {
    let types = model.joint_type.host()?;
    types
        .get(joint)
        .map(|v| joint_type_from_u32(*v))
        .ok_or_else(|| Error::Solver(format!("joint {joint} out of range")))
}

/// Rotation vector (axis times angle in `[0, π]`) of a unit quaternion.
#[must_use]
pub fn rotvec(q: Quat) -> Vec3 {
    let q = if q.w < 0.0 { -q } else { q };
    let s = q.xyz().length();
    if s < 1e-12 {
        return q.xyz() * 2.0;
    }
    q.xyz() * (2.0 * s.atan2(q.w) / s)
}
