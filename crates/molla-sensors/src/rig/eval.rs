//! CPU evaluation of every sensor kind from one frame's kinematics, forces and geometry.

use molla_core::{BodyId, Error, Result};
use molla_math::{Real, Transform, Vec3};
use molla_sim::JointType;

use super::bodies::{BodyKin, Kinematics, Topology};
use super::{
    Actuator, Camera, FrameRef, Mount, PhysicsFrame, SensorKind, Zone, contact, geom, joint_type,
};
use crate::ray_query::{RayFilter, RayQuery};

/// Range used for rangefinder rays.
const RAY_RANGE: Real = 1.0e6;

/// A wrench as force plus torque about the world origin.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Wrench {
    pub force: Vec3,
    pub torque: Vec3,
}

impl Wrench {
    fn add(&mut self, other: Wrench) {
        self.force += other.force;
        self.torque += other.torque;
    }

    /// Torque about `point`.
    pub fn torque_at(&self, point: Vec3) -> Vec3 {
        self.torque - point.cross(self.force)
    }
}

pub(super) struct Context<'f, 'a> {
    pub frame: &'f PhysicsFrame<'a>,
    pub kin: &'f Kinematics,
    pub topo: &'f Topology,
    field: Vec3,
    margin: Real,
    joint_q: &'f [Real],
    joint_qd: &'f [Real],
    coord: &'f [u32],
    dof: &'f [u32],
    kinds: &'f [u32],
    interaction: Option<Vec<Wrench>>,
}

impl<'f, 'a> Context<'f, 'a> {
    pub fn new(
        frame: &'f PhysicsFrame<'a>,
        kin: &'f Kinematics,
        topo: &'f Topology,
        field: Vec3,
        margin: Real,
    ) -> Result<Self> {
        let model = frame.model;
        let state = frame.state;
        if frame
            .actuator_force
            .is_some_and(|f| f.len() != model.joint_dof_total)
        {
            return Err(Error::Solver(
                "sensor rig: actuator forces must have one entry per DOF".into(),
            ));
        }
        Ok(Self {
            frame,
            kin,
            topo,
            field,
            margin,
            joint_q: state.joint_q.host()?,
            joint_qd: state.joint_qd.host()?,
            coord: model.joint_coord_offset.host()?,
            dof: model.joint_dof_offset.host()?,
            kinds: model.joint_type.host()?,
            interaction: None,
        })
    }

    fn body(&self, b: BodyId) -> &BodyKin {
        &self.kin.bodies[b.index()]
    }

    fn mount_pose(&self, m: Mount) -> Transform {
        self.body(m.body).pose.compose(&m.local)
    }

    pub fn evaluate(
        &mut self,
        kind: &SensorKind,
        out: &mut [Real],
        rays: Option<&mut (dyn RayQuery + '_)>,
    ) -> Result<()> {
        use SensorKind as K;
        match *kind {
            K::Touch { body, zone } => out[0] = self.touch(body, zone),
            K::Contact {
                first,
                second,
                num,
                data,
                reduce,
            } => contact::slots(self, first, second, num, data, reduce, out),
            K::ContactForce {
                sensing,
                counterpart,
            } => contact::force_entry(self, sensing, counterpart, out),
            K::Accelerometer(m) => {
                let pose = self.mount_pose(m);
                let f = self.body(m.body).point_specific_force(pose.position);
                put3(out, pose.rotation.inverse() * f);
            }
            K::Velocimeter(m) => {
                let pose = self.mount_pose(m);
                let v = self.body(m.body).point_velocity(pose.position);
                put3(out, pose.rotation.inverse() * v);
            }
            K::Gyro(m) => {
                let pose = self.mount_pose(m);
                put3(out, pose.rotation.inverse() * self.body(m.body).omega);
            }
            K::Force(m) | K::Torque(m) => {
                let pose = self.mount_pose(m);
                let w = self.interaction()?[m.body.index()];
                let v = if matches!(kind, K::Force(_)) {
                    w.force
                } else {
                    w.torque_at(pose.position)
                };
                put3(out, pose.rotation.inverse() * v);
            }
            K::Magnetometer(m) => {
                let pose = self.mount_pose(m);
                put3(out, pose.rotation.inverse() * self.field);
            }
            K::Rangefinder(m) => {
                let rays = rays.ok_or_else(|| {
                    Error::Solver("rangefinder needs a ray query in the physics frame".into())
                })?;
                let pose = self.mount_pose(m);
                let hit = rays.cast_filtered(
                    &[pose.position],
                    &[pose.rotation * Vec3::Z],
                    RAY_RANGE,
                    RayFilter::mounted(self.frame.model, m.body),
                )?[0];
                out[0] = if hit.t.is_finite() { hit.t } else { -1.0 };
            }
            K::CamProjection { target, camera } => {
                let p = self.frame_pose(target).position;
                let [u, v] = project(self.mount_pose(camera.mount), camera, p);
                out[0] = u;
                out[1] = v;
            }
            K::JointPos(j) => {
                let c = self.coord[j.index()] as usize;
                out.copy_from_slice(&self.joint_q[c..c + out.len()]);
            }
            K::JointVel(j) | K::BallAngVel(j) => {
                let d = self.dof[j.index()] as usize;
                out.copy_from_slice(&self.joint_qd[d..d + out.len()]);
            }
            K::BallQuat(j) => {
                let c = self.coord[j.index()] as usize;
                out.copy_from_slice(&self.joint_q[c..c + 4]);
            }
            K::JointLimitPos(j) | K::JointLimitVel(j) | K::JointLimitFrc(j) => {
                out[0] = self.joint_limit(kind, j.index())?;
            }
            K::ActuatorPos(a) => out[0] = self.axis_value(a, self.joint_q, true),
            K::ActuatorVel(a) => out[0] = self.axis_value(a, self.joint_qd, false),
            K::ActuatorFrc(a) => {
                let forces = self.actuator_forces()?;
                out[0] = forces[self.dof[a.joint.index()] as usize + a.axis];
            }
            K::JointActuatorFrc(j) => {
                let forces = self.actuator_forces()?;
                let d = self.dof[j.index()] as usize;
                out.copy_from_slice(&forces[d..d + out.len()]);
            }
            K::FramePos { obj, reference } => {
                let p = self.frame_pose(obj).position;
                put3(out, self.relative_point(reference, p));
            }
            K::FrameQuat { obj, reference } => {
                let mut r = self.frame_pose(obj).rotation;
                if let Some(reference) = reference {
                    r = self.frame_pose(reference).rotation.inverse() * r;
                }
                out.copy_from_slice(&r.to_array());
            }
            K::FrameXAxis { obj, reference }
            | K::FrameYAxis { obj, reference }
            | K::FrameZAxis { obj, reference } => {
                let axis = match kind {
                    K::FrameXAxis { .. } => Vec3::X,
                    K::FrameYAxis { .. } => Vec3::Y,
                    _ => Vec3::Z,
                };
                let v = self.frame_pose(obj).rotation * axis;
                put3(out, self.relative_vector(reference, v));
            }
            K::FrameLinVel { obj, reference } => {
                let (pose, body) = self.frame_with_body(obj);
                let v = body.map_or(Vec3::ZERO, |b| b.point_velocity(pose.position));
                let rel = match reference {
                    None => v,
                    Some(r) => {
                        let (rpose, rbody) = self.frame_with_body(r);
                        let (vr, wr) = rbody.map_or((Vec3::ZERO, Vec3::ZERO), |b| {
                            (b.point_velocity(rpose.position), b.omega)
                        });
                        rpose.rotation.inverse()
                            * (v - vr - wr.cross(pose.position - rpose.position))
                    }
                };
                put3(out, rel);
            }
            K::FrameAngVel { obj, reference } => {
                let (_, body) = self.frame_with_body(obj);
                let w = body.map_or(Vec3::ZERO, |b| b.omega);
                let rel = match reference {
                    None => w,
                    Some(r) => {
                        let (rpose, rbody) = self.frame_with_body(r);
                        rpose.rotation.inverse() * (w - rbody.map_or(Vec3::ZERO, |b| b.omega))
                    }
                };
                put3(out, rel);
            }
            K::FrameLinAcc(obj) => {
                let (pose, body) = self.frame_with_body(obj);
                let a = match body {
                    Some(b) => b.point_specific_force(pose.position),
                    None => -self.static_gravity(),
                };
                put3(out, a);
            }
            K::FrameAngAcc(obj) => {
                let (_, body) = self.frame_with_body(obj);
                put3(out, body.map_or(Vec3::ZERO, |b| b.alpha));
            }
            K::SubtreeCom(b) => put3(out, self.subtree_sums(b.index()).0),
            K::SubtreeLinVel(b) => put3(out, self.subtree_sums(b.index()).1),
            K::SubtreeAngMom(b) => put3(out, self.subtree_sums(b.index()).2),
            K::Distance { a, b, cutoff } => {
                let d = geom::closest(self, a, b, cutoff)?;
                out[0] = d.map_or(cutoff, |d| d.distance);
            }
            K::Normal { a, b, cutoff } => {
                let d = geom::closest(self, a, b, cutoff)?;
                put3(out, d.map_or(Vec3::ZERO, |d| d.normal));
            }
            K::FromTo { a, b, cutoff } => {
                let d = geom::closest(self, a, b, cutoff)?;
                let (pa, pb) = d.map_or((Vec3::ZERO, Vec3::ZERO), |d| (d.point_a, d.point_b));
                put3(&mut out[..3], pa);
                put3(&mut out[3..], pb);
            }
            K::EPotential => out[0] = self.potential()?,
            K::EKinetic => out[0] = self.kinetic()?,
            K::Clock => out[0] = self.frame.time,
        }
        Ok(())
    }

    fn static_gravity(&self) -> Vec3 {
        self.frame
            .model
            .gravity
            .host()
            .ok()
            .and_then(|g| g.first().copied())
            .unwrap_or(Vec3::ZERO)
    }

    pub fn frame_pose(&self, f: FrameRef) -> Transform {
        self.frame_with_body(f).0
    }

    /// World pose of a frame and the body that carries it.
    pub fn frame_with_body(&self, f: FrameRef) -> (Transform, Option<&BodyKin>) {
        match f {
            FrameRef::Body(b) => {
                let k = self.body(b);
                (Transform::new(k.com, k.pose.rotation), Some(k))
            }
            FrameRef::XBody(b) => (self.body(b).pose, Some(self.body(b))),
            FrameRef::Mount(m) => (self.mount_pose(m), Some(self.body(m.body))),
            FrameRef::Shape(s) => {
                let model = self.frame.model;
                let local = model.shape_transform.host().expect("checked model")[s.index()];
                let body = model.shape_body.host().expect("checked model")[s.index()];
                if body < 0 {
                    (local, None)
                } else {
                    let k = &self.kin.bodies[body as usize];
                    (k.pose.compose(&local), Some(k))
                }
            }
        }
    }

    fn relative_point(&self, reference: Option<FrameRef>, p: Vec3) -> Vec3 {
        match reference {
            None => p,
            Some(r) => self.frame_pose(r).inverse_transform_point(p),
        }
    }

    fn relative_vector(&self, reference: Option<FrameRef>, v: Vec3) -> Vec3 {
        match reference {
            None => v,
            Some(r) => self.frame_pose(r).rotation.inverse() * v,
        }
    }

    fn axis_value(&self, a: Actuator, values: &[Real], coordinates: bool) -> Real {
        let j = a.joint.index();
        let offset = if coordinates {
            self.coord[j]
        } else {
            self.dof[j]
        } as usize;
        values[offset + a.axis]
    }

    fn actuator_forces(&self) -> Result<&'f [Real]> {
        self.frame.actuator_force.ok_or_else(|| {
            Error::Solver("actuator sensors need actuator forces in the physics frame".into())
        })
    }

    /// Normal force on `body` from contacts inside `zone`.
    fn touch(&self, body: BodyId, zone: Option<Zone>) -> Real {
        let pose = self.body(body).pose;
        let mut sum = 0.0;
        for c in self.frame.contacts {
            for side in 0..2 {
                if c.bodies[side] != Some(body) {
                    continue;
                }
                let inside = zone.is_none_or(|zone| {
                    let outward = if side == 0 { c.normal } else { -c.normal };
                    zone_hit(
                        zone,
                        pose.inverse_transform_point(c.point),
                        pose.rotation.inverse() * outward,
                    )
                });
                if inside {
                    sum += c.normal_force().max(0.0);
                }
            }
        }
        sum
    }

    /// Wrench each body's parent exerts on the body's subtree (MuJoCo `cfrc_int`).
    pub fn interaction(&mut self) -> Result<&[Wrench]> {
        if self.interaction.is_none() {
            let n = self.kin.bodies.len();
            let mut w: Vec<Wrench> = self
                .kin
                .bodies
                .iter()
                .map(|k| {
                    let f = (k.acc - k.gravity) * k.mass;
                    let tau = k.inertia * k.alpha + k.omega.cross(k.inertia * k.omega);
                    Wrench {
                        force: f,
                        torque: tau + k.com.cross(f),
                    }
                })
                .collect();
            let external = |b: usize, force: Vec3, torque: Vec3, w: &mut Vec<Wrench>| {
                w[b].force -= force;
                w[b].torque -= torque;
            };
            for c in self.frame.contacts {
                for side in 0..2 {
                    if let Some(b) = c.bodies[side] {
                        let f = c.force_on(side);
                        external(b.index(), f, c.point.cross(f), &mut w);
                    }
                }
            }
            let applied = [
                Some(self.frame.state.body_f.host()?),
                self.frame
                    .control
                    .map(|c| c.body_external_f.host())
                    .transpose()?,
            ];
            for wrenches in applied.into_iter().flatten() {
                for (b, f) in wrenches.iter().enumerate().take(n) {
                    let com = self.kin.bodies[b].com;
                    external(b, f.linear, f.angular + com.cross(f.linear), &mut w);
                }
            }
            for &b in self.topo.order.iter().rev() {
                if let Some(p) = self.topo.parent[b] {
                    let child = w[b];
                    w[p].add(child);
                }
            }
            self.interaction = Some(w);
        }
        Ok(self.interaction.as_deref().expect("filled above"))
    }

    fn joint_limit(&mut self, kind: &SensorKind, j: usize) -> Result<Real> {
        let model = self.frame.model;
        let d = self.dof[j] as usize;
        let q = self.joint_q[self.coord[j] as usize];
        let qd = self.joint_qd[d];
        let lower = model.joint_limit_lower.host()?[d];
        let upper = model.joint_limit_upper.host()?[d];
        let side = if lower.is_finite() && q - lower < self.margin {
            Some((q - lower, 1.0))
        } else if upper.is_finite() && upper - q < self.margin {
            Some((upper - q, -1.0))
        } else {
            None
        };
        let Some((dist, sign)) = side else {
            return Ok(0.0);
        };
        Ok(match kind {
            SensorKind::JointLimitPos(_) => dist - self.margin,
            SensorKind::JointLimitVel(_) => sign * qd,
            _ => sign * self.limit_generalized_force(j)?,
        })
    }

    /// Generalized force the stop adds along joint `j`'s axis: transmitted
    /// load, plus armature inertia, minus the actuator.
    fn limit_generalized_force(&mut self, j: usize) -> Result<Real> {
        let model = self.frame.model;
        let child = model.joint_child.host()?[j] as usize;
        let d = self.dof[j] as usize;
        let joint = self.kin.bodies[child]
            .pose
            .compose(&model.joint_x_c.host()?[j]);
        let axis = joint.rotation * model.joint_axis.host()?[j];
        let armature = model.joint_armature.host()?[d];
        let qdd = self.kin.joint_acc.get(d).copied().unwrap_or(0.0);
        let actuator = self.frame.actuator_force.map_or(0.0, |f| f[d]);
        let kind = joint_type(self.kinds[j])?;
        let w = self.interaction()?[child];
        let transmitted = if kind == JointType::Prismatic {
            axis.dot(w.force)
        } else {
            axis.dot(w.torque_at(joint.position))
        };
        Ok(transmitted + armature * qdd - actuator)
    }

    /// Centre of mass, its velocity and the angular momentum about it.
    fn subtree_sums(&self, root: usize) -> (Vec3, Vec3, Vec3) {
        let bodies = self.topo.subtree(root);
        let mut mass = 0.0;
        let (mut c, mut v) = (Vec3::ZERO, Vec3::ZERO);
        for &b in &bodies {
            let k = &self.kin.bodies[b];
            mass += k.mass;
            c += k.com * k.mass;
            v += k.vel * k.mass;
        }
        if mass <= 0.0 {
            let k = &self.kin.bodies[root];
            return (k.com, k.vel, Vec3::ZERO);
        }
        let (c, v) = (c / mass, v / mass);
        let mut l = Vec3::ZERO;
        for &b in &bodies {
            let k = &self.kin.bodies[b];
            l += k.inertia * k.omega + (k.com - c).cross(k.vel - v) * k.mass;
        }
        (c, v, l)
    }

    fn kinetic(&self) -> Result<Real> {
        let mut e = 0.0;
        for k in self.kin.bodies.iter().filter(|k| k.dynamic) {
            e += 0.5 * k.mass * k.vel.length_squared() + 0.5 * k.omega.dot(k.inertia * k.omega);
        }
        let model = self.frame.model;
        let pm = model.particle_mass.host()?;
        for (m, v) in pm.iter().zip(self.frame.state.particle_qd.host()?) {
            e += 0.5 * m * v.length_squared();
        }
        Ok(e)
    }

    fn potential(&self) -> Result<Real> {
        let model = self.frame.model;
        let mut e = 0.0;
        for k in self.kin.bodies.iter().filter(|k| k.dynamic) {
            e -= k.mass * k.gravity.dot(k.com);
        }
        let gravity = model.gravity.host()?;
        let worlds = model.particle_world.host()?;
        let pm = model.particle_mass.host()?;
        for (i, (m, x)) in pm
            .iter()
            .zip(self.frame.state.particle_q.host()?)
            .enumerate()
        {
            let w = worlds.get(i).copied().unwrap_or(0).max(0) as usize;
            e -= m * gravity.get(w).copied().unwrap_or(Vec3::ZERO).dot(*x);
        }
        let linear = model.joint_cable_stiffness_linear.host()?;
        let bend = model.joint_cable_stiffness_bend.host()?;
        for j in 0..model.joint_count {
            if joint_type(self.kinds[j])? == JointType::Cable {
                let c = self.coord[j] as usize;
                let (ql, qb) = (self.joint_q[c], self.joint_q[c + 1]);
                e += 0.5 * linear.get(j).copied().unwrap_or(0.0) * ql * ql
                    + 0.5 * bend.get(j).copied().unwrap_or(0.0) * qb * qb;
            }
        }
        Ok(e)
    }
}

fn put3(out: &mut [Real], v: Vec3) {
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
}

/// Pixel coordinates (origin top-left) of world point `p` in a camera looking down -Z.
fn project(camera_pose: Transform, camera: Camera, p: Vec3) -> [Real; 2] {
    let c = camera_pose.inverse_transform_point(p);
    let f = 0.5 * camera.height as Real / (0.5 * camera.fovy).tan();
    let depth = -c.z;
    [
        0.5 * camera.width as Real + f * c.x / depth,
        0.5 * camera.height as Real - f * c.y / depth,
    ]
}

/// Whether a contact at local point `p` counts for `zone`: inside it, or its ray along `dir` enters it.
fn zone_hit(zone: Zone, p: Vec3, dir: Vec3) -> bool {
    match zone {
        Zone::Sphere { center, radius } => {
            let m = p - center;
            let c = m.length_squared() - radius * radius;
            if c <= 0.0 {
                return true;
            }
            let b = m.dot(dir);
            b < 0.0 && b * b >= c * dir.length_squared()
        }
        Zone::Box { pose, half_extents } => {
            let o = pose.inverse_transform_point(p);
            let d = pose.rotation.inverse() * dir;
            let (mut t0, mut t1) = (0.0, Real::INFINITY);
            for i in 0..3 {
                let (oi, di, h) = (o[i], d[i], half_extents[i]);
                if di.abs() < 1e-12 {
                    if oi.abs() > h {
                        return false;
                    }
                } else {
                    let (a, b) = ((-h - oi) / di, (h - oi) / di);
                    t0 = Real::max(t0, a.min(b));
                    t1 = Real::min(t1, a.max(b));
                }
            }
            t0 <= t1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zones_take_points_inside_and_rays_that_enter() {
        let sphere = Zone::Sphere {
            center: Vec3::ZERO,
            radius: 1.0,
        };
        assert!(zone_hit(sphere, Vec3::new(0.5, 0.0, 0.0), Vec3::X));
        assert!(zone_hit(sphere, Vec3::new(-3.0, 0.5, 0.0), Vec3::X));
        assert!(!zone_hit(sphere, Vec3::new(-3.0, 0.5, 0.0), -Vec3::X));
        assert!(!zone_hit(sphere, Vec3::new(-3.0, 2.0, 0.0), Vec3::X));
        let cube = Zone::Box {
            pose: Transform::from_translation(Vec3::new(0.0, 0.0, 1.0)),
            half_extents: Vec3::splat(0.5),
        };
        assert!(zone_hit(cube, Vec3::new(0.2, 0.2, 1.2), Vec3::Z));
        assert!(zone_hit(cube, Vec3::new(0.2, 0.2, -1.0), Vec3::Z));
        assert!(!zone_hit(cube, Vec3::new(0.2, 0.2, -1.0), -Vec3::Z));
        assert!(!zone_hit(cube, Vec3::new(0.9, 0.2, -1.0), Vec3::Z));
    }

    #[test]
    fn projection_puts_the_axis_at_the_image_centre() {
        let camera = Camera {
            mount: Mount::at(BodyId::from_index(0), Vec3::ZERO),
            fovy: std::f64::consts::FRAC_PI_2,
            width: 640,
            height: 480,
        };
        let pose = Transform::IDENTITY;
        assert_eq!(
            project(pose, camera, Vec3::new(0.0, 0.0, -2.0)),
            [320.0, 240.0]
        );
        let [u, v] = project(pose, camera, Vec3::new(1.0, 1.0, -2.0));
        assert!((u - (320.0 + 120.0)).abs() < 1e-9 && (v - (240.0 - 120.0)).abs() < 1e-9);
    }
}
