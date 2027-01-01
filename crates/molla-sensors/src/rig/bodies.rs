//! Body tree and per-body kinematics (pose, velocity, acceleration, inertia) for one evaluation.

use molla_core::{Error, Result, ShapeId};
use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::{BodyFlags, Model, State};

/// Kinematic tree of the model's enabled joints.
pub(super) struct Topology {
    pub parent: Vec<Option<usize>>,
    /// Bodies ordered parents first.
    pub order: Vec<usize>,
    children: Vec<Vec<usize>>,
    shapes: Vec<Vec<ShapeId>>,
}

impl Topology {
    pub fn new(model: &Model) -> Result<Self> {
        let n = model.body_count;
        let mut parent = vec![None; n];
        let mut joint = vec![None; n];
        let parents = model.joint_parent.host()?;
        let childs = model.joint_child.host()?;
        let enabled = model.joint_enabled.host()?;
        for j in 0..model.joint_count {
            if enabled.get(j).is_some_and(|&e| e == 0) {
                continue;
            }
            let child = childs[j];
            if child < 0 || child as usize >= n {
                continue;
            }
            let child = child as usize;
            if joint[child].is_some() {
                return Err(Error::Build(
                    "sensor rig: body with two inbound joints".into(),
                ));
            }
            joint[child] = Some(j);
            parent[child] = (parents[j] >= 0).then_some(parents[j] as usize);
        }
        let mut children = vec![Vec::new(); n];
        for (b, p) in parent.iter().enumerate() {
            if let Some(p) = *p {
                children[p].push(b);
            }
        }
        let mut order = Vec::with_capacity(n);
        let mut stack: Vec<usize> = (0..n).filter(|&b| parent[b].is_none()).rev().collect();
        while let Some(b) = stack.pop() {
            order.push(b);
            stack.extend(children[b].iter().rev());
        }
        if order.len() != n {
            return Err(Error::Build("sensor rig: joint cycle".into()));
        }
        let mut shapes = vec![Vec::new(); n];
        for (s, &b) in model.shape_body.host()?.iter().enumerate() {
            if b >= 0 && (b as usize) < n {
                shapes[b as usize].push(ShapeId::from_index(s));
            }
        }
        Ok(Self {
            parent,
            order,
            children,
            shapes,
        })
    }

    pub fn shapes_of(&self, body: molla_core::BodyId) -> &[ShapeId] {
        self.shapes.get(body.index()).map_or(&[], Vec::as_slice)
    }

    /// `body` is `root` or one of its descendants.
    pub fn in_subtree(&self, root: usize, body: usize) -> bool {
        let mut at = Some(body);
        while let Some(b) = at {
            if b == root {
                return true;
            }
            at = self.parent[b];
        }
        false
    }

    pub fn subtree(&self, root: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut stack = vec![root];
        while let Some(b) = stack.pop() {
            out.push(b);
            stack.extend(&self.children[b]);
        }
        out
    }
}

/// Motion of one body at the evaluation instant, world axes.
#[derive(Clone, Copy, Debug)]
pub(super) struct BodyKin {
    pub pose: Transform,
    pub com: Vec3,
    /// COM velocity.
    pub vel: Vec3,
    pub omega: Vec3,
    /// COM acceleration.
    pub acc: Vec3,
    pub alpha: Vec3,
    pub mass: Real,
    /// Inertia about the COM.
    pub inertia: Mat3,
    pub gravity: Vec3,
    /// Moves under forces (not kinematic or fixed).
    pub dynamic: bool,
}

impl BodyKin {
    pub fn point_velocity(&self, p: Vec3) -> Vec3 {
        self.vel + self.omega.cross(p - self.com)
    }

    /// Acceleration of a body-fixed point minus gravity.
    pub fn point_specific_force(&self, p: Vec3) -> Vec3 {
        specific_force(self.acc, self.alpha, self.omega, p - self.com, self.gravity)
    }
}

/// What an accelerometer at lever arm `r` from the COM feels: `a + alpha x r + w x (w x r) - g`.
pub fn specific_force(acc: Vec3, alpha: Vec3, omega: Vec3, r: Vec3, gravity: Vec3) -> Vec3 {
    acc + alpha.cross(r) + omega.cross(omega.cross(r)) - gravity
}

/// Velocities kept from the previous evaluation for finite-difference accelerations.
pub(crate) struct History {
    time: Real,
    body_qd: Vec<SpatialVector>,
    joint_qd: Vec<Real>,
    body_acc: Vec<SpatialVector>,
    joint_acc: Vec<Real>,
}

pub(super) struct Kinematics {
    pub bodies: Vec<BodyKin>,
    /// Generalized accelerations, indexed like `joint_qd`.
    pub joint_acc: Vec<Real>,
}

impl Kinematics {
    pub fn new(
        model: &Model,
        state: &State,
        time: Real,
        given: Option<&[SpatialVector]>,
        history: &mut Option<History>,
    ) -> Result<Self> {
        let n = model.body_count;
        let q = state.body_q.host()?;
        let qd = state.body_qd.host()?;
        let jqd = state.joint_qd.host()?;
        if q.len() != n || qd.len() != n {
            return Err(Error::Solver(
                "sensor rig: state does not match the model".into(),
            ));
        }
        if given.is_some_and(|a| a.len() != n) {
            return Err(Error::Solver("sensor rig: body acceleration length".into()));
        }
        let mass = model.body_mass.host()?;
        let inertia = model.body_inertia.host()?;
        let com = model.body_com.host()?;
        let flags = model.body_flags.host()?;
        let world = model.body_world.host()?;
        let gravity = model.gravity.host()?;

        let (body_acc, joint_acc) = match history.as_ref() {
            Some(h) if h.body_qd.len() == n && h.joint_qd.len() == jqd.len() && time == h.time => {
                (h.body_acc.clone(), h.joint_acc.clone())
            }
            Some(h) if h.body_qd.len() == n && h.joint_qd.len() == jqd.len() && time > h.time => {
                let inv = 1.0 / (time - h.time);
                (
                    qd.iter()
                        .zip(&h.body_qd)
                        .map(|(v, v0)| {
                            SpatialVector::new(
                                (v.linear - v0.linear) * inv,
                                (v.angular - v0.angular) * inv,
                            )
                        })
                        .collect(),
                    jqd.iter()
                        .zip(&h.joint_qd)
                        .map(|(v, v0)| (v - v0) * inv)
                        .collect(),
                )
            }
            _ => (vec![SpatialVector::ZERO; n], vec![0.0; jqd.len()]),
        };
        *history = Some(History {
            time,
            body_qd: qd.to_vec(),
            joint_qd: jqd.to_vec(),
            body_acc: body_acc.clone(),
            joint_acc: joint_acc.clone(),
        });
        let acc = given.unwrap_or(&body_acc);

        let bodies = (0..n)
            .map(|b| {
                let pose = q[b];
                let rot = Mat3::from_quat(pose.rotation);
                let w = world[b].max(0) as usize;
                BodyKin {
                    pose,
                    com: pose.transform_point(com[b]),
                    vel: qd[b].linear,
                    omega: qd[b].angular,
                    acc: acc[b].linear,
                    alpha: acc[b].angular,
                    mass: mass[b],
                    inertia: rot * inertia[b] * rot.transpose(),
                    gravity: gravity.get(w).copied().unwrap_or(Vec3::ZERO),
                    dynamic: flags[b] & BodyFlags::IMMOVABLE == 0,
                }
            })
            .collect();
        Ok(Self { bodies, joint_acc })
    }
}
