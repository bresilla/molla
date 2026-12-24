//! Keyframes: named snapshots of the generalized state (MuJoCo `key`).
//!
//! A keyframe stores joint coordinates, joint velocities and the poses and
//! twists of jointless bodies. Applying one resets every jointless body that
//! the keyframe does not list to its model pose at rest, as MuJoCo resets
//! unlisted entries to the model defaults.

use molla_core::{BodyId, Error, Result};
use molla_math::{Real, SpatialVector, Transform};

use crate::{BodyFlags, Model, ModelBuilder, State, eval_body_velocities, eval_fk};

/// Named state snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe {
    /// Unique keyframe name.
    pub name: String,
    /// Joint coordinates, length `joint_coord_total`.
    pub joint_q: Vec<Real>,
    /// Joint velocities, empty (zero) or length `joint_dof_total`.
    pub joint_qd: Vec<Real>,
    /// Poses of jointless bodies.
    pub body_q: Vec<(BodyId, Transform)>,
    /// Twists (COM linear, angular; world) of jointless bodies.
    pub body_qd: Vec<(BodyId, SpatialVector)>,
}

impl Keyframe {
    /// Keyframe holding joint coordinates at rest.
    #[must_use]
    pub fn from_joint_q(name: &str, joint_q: Vec<Real>) -> Self {
        Self {
            name: name.to_owned(),
            joint_q,
            joint_qd: Vec::new(),
            body_q: Vec::new(),
            body_qd: Vec::new(),
        }
    }

    /// Capture `state` as a keyframe called `name`.
    pub fn from_state(name: &str, model: &Model, state: &State) -> Result<Self> {
        let parents = jointless_bodies(model)?;
        let poses = state.body_q.host()?;
        let twists = state.body_qd.host()?;
        Ok(Self {
            name: name.to_owned(),
            joint_q: state.joint_q.host()?.to_vec(),
            joint_qd: state.joint_qd.host()?.to_vec(),
            body_q: parents
                .iter()
                .map(|&b| (BodyId::from_index(b), poses[b]))
                .collect(),
            body_qd: parents
                .iter()
                .map(|&b| (BodyId::from_index(b), twists[b]))
                .collect(),
        })
    }

    /// Set joint velocities.
    #[must_use]
    pub fn with_joint_qd(mut self, joint_qd: Vec<Real>) -> Self {
        self.joint_qd = joint_qd;
        self
    }

    /// Set the pose of a jointless body.
    #[must_use]
    pub fn with_body_pose(mut self, body: BodyId, pose: Transform) -> Self {
        self.body_q.push((body, pose));
        self
    }

    /// Set the twist of a jointless body.
    #[must_use]
    pub fn with_body_velocity(mut self, body: BodyId, twist: SpatialVector) -> Self {
        self.body_qd.push((body, twist));
        self
    }

    pub(crate) fn validate(&self, model: &Model) -> Result<()> {
        let fail = |m: String| Err(Error::Build(format!("keyframe '{}': {m}", self.name)));
        if self.joint_q.len() != model.joint_coord_total {
            return fail(format!(
                "joint_q has {} entries, the model has {} joint coordinates",
                self.joint_q.len(),
                model.joint_coord_total
            ));
        }
        if !self.joint_qd.is_empty() && self.joint_qd.len() != model.joint_dof_total {
            return fail(format!(
                "joint_qd has {} entries, the model has {} dofs",
                self.joint_qd.len(),
                model.joint_dof_total
            ));
        }
        if self
            .joint_q
            .iter()
            .chain(&self.joint_qd)
            .any(|v| !v.is_finite())
        {
            return fail("values must be finite".into());
        }
        let loose = jointless_bodies(model)?;
        let check = |b: BodyId| {
            if loose.contains(&b.index()) {
                Ok(())
            } else {
                fail(format!("body {} is not a jointless body", b.0))
            }
        };
        for (b, pose) in &self.body_q {
            check(*b)?;
            if !pose.position.is_finite() || !pose.rotation.is_finite() {
                return fail("body pose must be finite".into());
            }
        }
        for (b, twist) in &self.body_qd {
            check(*b)?;
            if !twist.linear.is_finite() || !twist.angular.is_finite() {
                return fail("body twist must be finite".into());
            }
        }
        Ok(())
    }
}

fn jointless_bodies(model: &Model) -> Result<Vec<usize>> {
    let mut has_joint = vec![false; model.body_count];
    for &c in model.joint_child.host()?.iter().take(model.joint_count) {
        if c >= 0 {
            has_joint[c as usize] = true;
        }
    }
    let flags = model.body_flags.host()?;
    Ok((0..model.body_count)
        .filter(|&b| !has_joint[b] && flags[b] & BodyFlags::IMMOVABLE == 0)
        .collect())
}

impl ModelBuilder {
    /// Register a named keyframe; it is checked against the model at build.
    pub fn add_keyframe(&mut self, keyframe: Keyframe) -> Result<()> {
        if self.layer.keyframes.iter().any(|k| k.name == keyframe.name) {
            return Err(Error::Build(format!(
                "add_keyframe: duplicate keyframe '{}'",
                keyframe.name
            )));
        }
        self.layer.keyframes.push(keyframe);
        Ok(())
    }
}

impl Model {
    /// Keyframes in insertion order.
    #[must_use]
    pub fn keyframes(&self) -> &[Keyframe] {
        &self.layer.keyframes
    }

    /// Keyframe called `name`.
    #[must_use]
    pub fn keyframe(&self, name: &str) -> Option<&Keyframe> {
        self.layer.keyframes.iter().find(|k| k.name == name)
    }

    /// Reset `state` to keyframe `name`, then refresh body poses and velocities.
    pub fn apply_keyframe(&self, name: &str, state: &mut State) -> Result<()> {
        let key = self
            .keyframe(name)
            .ok_or_else(|| Error::Solver(format!("unknown keyframe '{name}'")))?;
        state.joint_q.host_mut()?.copy_from_slice(&key.joint_q);
        let qd = state.joint_qd.host_mut()?;
        if key.joint_qd.is_empty() {
            qd.fill(0.0);
        } else {
            qd.copy_from_slice(&key.joint_qd);
        }
        let loose = jointless_bodies(self)?;
        let initial = self.initial_body_q.host()?;
        {
            let poses = state.body_q.host_mut()?;
            for &b in &loose {
                poses[b] = initial[b];
            }
            for (b, pose) in &key.body_q {
                poses[b.index()] = *pose;
            }
        }
        {
            let twists = state.body_qd.host_mut()?;
            for &b in &loose {
                twists[b] = SpatialVector::ZERO;
            }
            for (b, twist) in &key.body_qd {
                twists[b.index()] = *twist;
            }
        }
        eval_fk(self, state)?;
        eval_body_velocities(self, state)
    }
}
