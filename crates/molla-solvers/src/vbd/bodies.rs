//! Rigid bodies as 6-DoF blocks of the VBD sweep, coupled to particles through contact.

use molla_core::{Error, Result};
use molla_sim::{BodyFlags, Model};

use crate::math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};

fn skew(v: Vec3) -> Mat3 {
    Mat3::from_cols(Vec3::new(0.0, v.z, -v.y), Vec3::new(-v.z, 0.0, v.x), Vec3::new(v.y, -v.x, 0.0))
}

fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// Rotation vector of `q` on the shortest arc.
fn rotation_vector(q: Quat) -> Vec3 {
    let q = if q.w < 0.0 { -q } else { q };
    q.to_scaled_axis()
}

/// Contact force law between a particle and a shape: penalty normal force, damping over
/// the penetration gained this substep and IPC-regularised Coulomb friction on the
/// relative slip `slip` (particle minus surface displacement over the substep).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ContactLaw {
    pub stiffness: Real,
    pub damping: Real,
    pub friction_epsilon: Real,
}

impl ContactLaw {
    /// Force on the particle and its tangent for penetration `depth` along `normal`;
    /// `extra_normal` is an augmented-Lagrangian normal force added before friction.
    pub(crate) fn evaluate(
        &self,
        depth: Real,
        normal: Vec3,
        slip: Vec3,
        friction: Real,
        extra_normal: Real,
        dt: Real,
    ) -> (Vec3, Mat3) {
        let normal_force = self.stiffness * depth + extra_normal;
        let mut force = normal * normal_force;
        let nn = outer(normal, normal);
        let mut hessian = nn * self.stiffness;
        let stroke = (-normal.dot(slip)).min(depth).max(0.0);
        if stroke > 0.0 && self.damping > 0.0 {
            force += normal * (self.damping / dt * stroke);
            hessian += nn * (self.damping / dt);
        }
        let tangential = slip - normal * normal.dot(slip);
        let length = tangential.length();
        if friction > 0.0 && normal_force > 0.0 && length > 0.0 {
            let eps = self.friction_epsilon * dt;
            let reciprocal = if length > eps { 1.0 / length } else { (2.0 - length / eps) / eps };
            let scale = friction * normal_force * reciprocal;
            force -= tangential * scale;
            hessian += (Mat3::IDENTITY - nn) * scale;
        }
        (force, hessian)
    }
}

/// Pose iterates of the model's bodies over one substep. Dynamic bodies are solved as
/// 6-DoF blocks against their inertial target; kinematic and fixed bodies hold their pose
/// and move contacts by their velocity.
pub(crate) struct Bodies {
    previous: Vec<Transform>,
    velocity: Vec<SpatialVector>,
    current: Vec<Transform>,
    target: Vec<Transform>,
    dynamic: Vec<bool>,
    mass: Vec<Real>,
    inertia: Vec<Mat3>,
    com: Vec<Vec3>,
}

fn advance(q: Transform, com: Vec3, velocity: SpatialVector, dt: Real) -> Transform {
    let centre = q.position + q.rotation * com + velocity.linear * dt;
    let rotation = (Quat::from_scaled_axis(velocity.angular * dt) * q.rotation).normalize();
    Transform::new(centre - rotation * com, rotation)
}

impl Bodies {
    pub(crate) fn new(
        model: &Model,
        q: &[Transform],
        qd: &[SpatialVector],
        wrench: &[SpatialVector],
        dt: Real,
    ) -> Result<Self> {
        let n = model.body_count;
        if q.len() < n || qd.len() < n {
            return Err(Error::Solver("VBD: body state does not match body_count".into()));
        }
        let inv_mass = model.body_inv_mass.host()?;
        let flags = model.body_flags.host()?;
        let world = model.body_world.host()?;
        let gravity = model.gravity.host()?;
        let mass = model.body_mass.host()?.to_vec();
        let inertia = model.body_inertia.host()?.to_vec();
        let inv_inertia = model.body_inv_inertia.host()?;
        let com = model.body_com.host()?.to_vec();
        let dynamic: Vec<bool> = (0..n)
            .map(|b| inv_mass[b] > 0.0 && flags[b] & BodyFlags::IMMOVABLE == 0)
            .collect();
        let velocity: Vec<SpatialVector> = (0..n)
            .map(|b| if flags[b] & BodyFlags::FIXED != 0 { SpatialVector::ZERO } else { qd[b] })
            .collect();
        let target: Vec<Transform> = (0..n)
            .map(|b| {
                if !dynamic[b] {
                    return q[b];
                }
                let g = world
                    .get(b)
                    .and_then(|&w| gravity.get(w.max(0) as usize))
                    .copied()
                    .unwrap_or(Vec3::ZERO);
                let mut v = qd[b];
                v.linear += g * dt;
                if let Some(w) = wrench.get(b) {
                    let rotation = Mat3::from_quat(q[b].rotation);
                    v.linear += w.linear * (inv_mass[b] * dt);
                    v.angular += rotation * inv_inertia[b] * rotation.transpose() * w.angular * dt;
                }
                advance(q[b], com[b], v, dt)
            })
            .collect();
        Ok(Self {
            previous: q[..n].to_vec(),
            velocity,
            current: target.clone(),
            target,
            dynamic,
            mass,
            inertia,
            com,
        })
    }

    pub(crate) fn any_dynamic(&self) -> bool {
        self.dynamic.iter().any(|&d| d)
    }

    pub(crate) fn poses(&self) -> &[Transform] {
        &self.current
    }

    /// Displacement over the substep of the body point currently at `world`.
    pub(crate) fn point_motion(&self, body: usize, world: Vec3, dt: Real) -> Vec3 {
        if !self.dynamic[body] {
            let v = self.velocity[body];
            return (v.linear + v.angular.cross(world - self.com_world(body))) * dt;
        }
        let now = self.current[body];
        let local = now.rotation.conjugate() * (world - now.position);
        let before = self.previous[body];
        world - (before.position + before.rotation * local)
    }

    pub(crate) fn com_world(&self, body: usize) -> Vec3 {
        let q = self.current[body];
        q.position + q.rotation * self.com[body]
    }

    /// Newton step of one dynamic body given contact force, torque and tangent blocks
    /// accumulated at its centre of mass; contact points move at most one particle radius.
    pub(crate) fn solve(&mut self, body: usize, contact: &BodyBlock, dt: Real) {
        let q = self.current[body];
        let target = self.target[body];
        let com = self.com[body];
        let inv_dt2 = 1.0 / (dt * dt);
        let centre = q.position + q.rotation * com;
        let target_centre = target.position + target.rotation * com;
        let force = (target_centre - centre) * (self.mass[body] * inv_dt2) + contact.force;
        let theta = rotation_vector(q.rotation.conjugate() * target.rotation);
        let torque = q.rotation * (self.inertia[body] * theta * inv_dt2) + contact.torque;
        let rotation = Mat3::from_quat(q.rotation);
        let h_ll = Mat3::IDENTITY * (self.mass[body] * inv_dt2) + contact.h_ll;
        let mut h_aa = rotation * self.inertia[body] * rotation.transpose() * inv_dt2 + contact.h_aa;
        let regular = 1.0e-9 * (h_aa.x_axis.x + h_aa.y_axis.y + h_aa.z_axis.z) / 3.0 + 1.0e-12;
        h_aa += Mat3::IDENTITY * regular;
        let h_al = contact.h_al;
        let ll_inv = h_ll.inverse();
        let schur = h_aa - h_al * ll_inv * h_al.transpose();
        if schur.determinant().abs() < 1.0e-30 {
            return;
        }
        let mut dtheta = schur.inverse() * (torque - h_al * (ll_inv * force));
        let mut dx = ll_inv * (force - h_al.transpose() * dtheta);
        let motion = dx.length() + dtheta.length() * contact.reach;
        if contact.limit > 0.0 && motion > contact.limit {
            dx *= contact.limit / motion;
            dtheta *= contact.limit / motion;
        }
        let rotation = (Quat::from_scaled_axis(dtheta) * q.rotation).normalize();
        let centre = centre + dx;
        self.current[body] = Transform::new(centre - rotation * com, rotation);
    }

    /// Body velocities recovered from the substep displacement.
    pub(crate) fn velocities(&self, qd_in: &[SpatialVector], dt: Real) -> Vec<SpatialVector> {
        (0..self.current.len())
            .map(|b| {
                if !self.dynamic[b] {
                    return qd_in[b];
                }
                let (now, before) = (self.current[b], self.previous[b]);
                let com = self.com[b];
                SpatialVector {
                    linear: ((now.position + now.rotation * com) - (before.position + before.rotation * com)) / dt,
                    angular: rotation_vector(now.rotation * before.rotation.conjugate()) / dt,
                }
            })
            .collect()
    }
}

/// Contact force, torque and tangent blocks on one body about its centre of mass.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BodyBlock {
    pub force: Vec3,
    pub torque: Vec3,
    pub h_ll: Mat3,
    pub h_al: Mat3,
    pub h_aa: Mat3,
    /// Largest contact arm about the centre of mass.
    pub reach: Real,
    /// Smallest contact particle radius, 0 when there is no contact.
    pub limit: Real,
}

impl BodyBlock {
    /// Adds force `force` with tangent `hessian` applied at offset `r` from the centre of mass.
    pub(crate) fn add_point(&mut self, r: Vec3, force: Vec3, hessian: Mat3, radius: Real) {
        let rx = skew(r);
        self.reach = self.reach.max(r.length());
        self.limit = if self.limit > 0.0 { self.limit.min(radius) } else { radius };
        self.force += force;
        self.torque += r.cross(force);
        self.h_ll += hessian;
        self.h_al += rx * hessian;
        self.h_aa += rx.transpose() * hessian * rx;
    }
}

/// Penetrating contact between a particle and a shape.
pub(crate) struct ShapeContact {
    pub depth: Real,
    pub normal: Vec3,
    pub point: Vec3,
    pub slip: Vec3,
}

/// Host copy of the model's collision shapes for particle contacts.
pub(crate) struct RigidShapes {
    pub kind: Vec<u32>,
    pub data: Vec<Vec3>,
    pub friction: Vec<Real>,
    body: Vec<i32>,
    local: Vec<Transform>,
    surface_velocity: Vec<Vec3>,
}

impl RigidShapes {
    pub(crate) fn new(model: &Model) -> Result<Self> {
        let n = model.shape_count;
        let mut surface_velocity = model.shape_surface_velocity.clone();
        surface_velocity.resize(n, Vec3::ZERO);
        Ok(Self {
            kind: model.shape_geom_kind.host()?.to_vec(),
            data: model.shape_geom_data.host()?.to_vec(),
            friction: model.shape_friction.host()?.to_vec(),
            body: model.shape_body.host()?.to_vec(),
            local: model.shape_transform.host()?.to_vec(),
            surface_velocity,
        })
    }

    pub(crate) fn world_transforms(&self, rigid: &Bodies) -> Vec<Transform> {
        self.local
            .iter()
            .zip(&self.body)
            .map(|(&local, &body)| match rigid.current.get(body.max(0) as usize) {
                Some(q) if body >= 0 => Transform::new(q.position + q.rotation * local.position, q.rotation * local.rotation),
                _ => local,
            })
            .collect()
    }

    /// Contact of a particle of `radius` moving from `x_prev` to `x` with shape `s` at pose `xf`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn contact(
        &self,
        s: usize,
        xf: &Transform,
        rigid: &Bodies,
        x: Vec3,
        x_prev: Vec3,
        radius: Real,
        dt: Real,
    ) -> Option<ShapeContact> {
        if self.kind[s] == 0xff {
            return None;
        }
        let (normal, distance) = super::shape_signed_distance(self.kind[s], *xf, self.data[s], x);
        let depth = radius - distance;
        if depth <= 0.0 {
            return None;
        }
        let point = x - normal * distance;
        let mut surface = xf.rotation * self.surface_velocity[s] * dt;
        if self.body[s] >= 0 {
            surface += rigid.point_motion(self.body[s] as usize, point, dt);
        }
        Some(ShapeContact {
            depth,
            normal,
            point,
            slip: x - x_prev - surface,
        })
    }

    /// One block solve of every dynamic body against the reactions of its particle
    /// contacts; returns whether any body moved.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_bodies(
        &self,
        rigid: &mut Bodies,
        xforms: &[Transform],
        law: ContactLaw,
        x: &[Vec3],
        x_prev: &[Vec3],
        radius: &[Real],
        dual: &[Real],
        dt: Real,
    ) -> bool {
        if !rigid.any_dynamic() {
            return false;
        }
        let mut blocks = vec![BodyBlock::default(); rigid.current.len()];
        for (s, &body) in self.body.iter().enumerate() {
            if body < 0 || !rigid.dynamic[body as usize] {
                continue;
            }
            let body = body as usize;
            let com = rigid.com_world(body);
            for v in 0..x.len() {
                if let Some(c) = self.contact(s, &xforms[s], rigid, x[v], x_prev[v], radius[v], dt) {
                    let extra = dual.get(v).copied().unwrap_or(0.0);
                    let (force, hessian) = law.evaluate(c.depth, c.normal, c.slip, self.friction[s], extra, dt);
                    blocks[body].add_point(c.point - com, -force, hessian, radius[v]);
                }
            }
        }
        for (body, block) in blocks.iter().enumerate() {
            if rigid.dynamic[body] {
                rigid.solve(body, block, dt);
            }
        }
        true
    }
}
