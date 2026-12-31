//! State of a rigid world as bytes, and the way back into a world built the same way.

use std::collections::{BTreeMap, BTreeSet};

use molla_core::{BodyId, Error, Pack, Result, ShapeId, Unpack};
use molla_math::{Quat, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyHandle, BodyKind, ColliderHandle};

use super::RigidWorld;
use super::settling::Loads;
use crate::penalty_contact::{ContactForce, FrictionRegime};

fn invalid(what: &str) -> Error {
    Error::Solver(format!("saved rigid world: {what}"))
}

pub(crate) fn put_vec(pack: &mut Pack, v: Vec3) {
    pack.reals(&v.to_array());
}

pub(crate) fn vec(unpack: &mut Unpack<'_>) -> Result<Vec3> {
    Ok(Vec3::from_array(unpack.reals()?))
}

fn put_spatial(pack: &mut Pack, v: SpatialVector) {
    put_vec(pack, v.linear);
    put_vec(pack, v.angular);
}

fn spatial(unpack: &mut Unpack<'_>) -> Result<SpatialVector> {
    Ok(SpatialVector::new(vec(unpack)?, vec(unpack)?))
}

pub(crate) fn put_index(pack: &mut Pack, index: Option<usize>) {
    pack.whole(index.map_or(u64::MAX, |i| i as u64));
}

pub(crate) fn index(unpack: &mut Unpack<'_>) -> Result<Option<usize>> {
    match unpack.whole()? {
        u64::MAX => Ok(None),
        i if i < u64::from(u32::MAX) => Ok(Some(i as usize)),
        _ => Err(invalid("bad index")),
    }
}

fn kind_number(kind: BodyKind) -> u64 {
    match kind {
        BodyKind::Dynamic => 0,
        BodyKind::Kinematic => 1,
        BodyKind::Fixed => 2,
    }
}

fn kind(number: u64) -> Result<BodyKind> {
    match number {
        0 => Ok(BodyKind::Dynamic),
        1 => Ok(BodyKind::Kinematic),
        2 => Ok(BodyKind::Fixed),
        _ => Err(invalid("bad kind of body")),
    }
}

/// Bodies and colliders by their place in the scene, which is the same in a world built the same.
pub(crate) struct Order {
    bodies: Vec<BodyHandle>,
    colliders: Vec<ColliderHandle>,
}

impl Order {
    fn of(world: &RigidWorld) -> Self {
        Self {
            bodies: world.scene.bodies().map(|(id, _)| id).collect(),
            colliders: world.scene.colliders().map(|(id, _)| id).collect(),
        }
    }

    fn put_body(&self, pack: &mut Pack, body: BodyHandle) {
        put_index(pack, self.bodies.binary_search(&body).ok());
    }

    fn body(&self, unpack: &mut Unpack<'_>) -> Result<BodyHandle> {
        index(unpack)?
            .and_then(|i| self.bodies.get(i).copied())
            .ok_or_else(|| invalid("unknown body"))
    }

    pub(crate) fn put_collider(&self, pack: &mut Pack, collider: ColliderHandle) {
        put_index(pack, self.colliders.binary_search(&collider).ok());
    }

    pub(crate) fn collider(&self, unpack: &mut Unpack<'_>) -> Result<ColliderHandle> {
        index(unpack)?
            .and_then(|i| self.colliders.get(i).copied())
            .ok_or_else(|| invalid("unknown collider"))
    }

    pub(super) fn put_bodies<'a>(
        &self,
        pack: &mut Pack,
        bodies: impl ExactSizeIterator<Item = &'a BodyHandle>,
    ) {
        pack.whole(bodies.len() as u64);
        for &body in bodies {
            self.put_body(pack, body);
        }
    }

    pub(super) fn bodies(&self, unpack: &mut Unpack<'_>) -> Result<Vec<BodyHandle>> {
        (0..unpack.whole()?).map(|_| self.body(unpack)).collect()
    }

    pub(super) fn put_loads(&self, pack: &mut Pack, loads: &Loads) {
        pack.whole(loads.len() as u64);
        for (&body, &load) in loads {
            self.put_body(pack, body);
            put_spatial(pack, load);
        }
    }

    pub(super) fn loads(&self, unpack: &mut Unpack<'_>) -> Result<Loads> {
        (0..unpack.whole()?)
            .map(|_| Ok((self.body(unpack)?, spatial(unpack)?)))
            .collect()
    }

    pub(super) fn put_pairs(&self, pack: &mut Pack, pairs: &BTreeSet<[ColliderHandle; 2]>) {
        pack.whole(pairs.len() as u64);
        for pair in pairs {
            pair.iter().for_each(|&c| self.put_collider(pack, c));
        }
    }

    pub(super) fn pairs(&self, unpack: &mut Unpack<'_>) -> Result<BTreeSet<[ColliderHandle; 2]>> {
        (0..unpack.whole()?)
            .map(|_| Ok([self.collider(unpack)?, self.collider(unpack)?]))
            .collect()
    }
}

fn put_contact(pack: &mut Pack, c: &ContactForce) {
    c.bodies
        .iter()
        .for_each(|b| put_index(pack, b.map(BodyId::index)));
    c.colliders
        .iter()
        .for_each(|s| put_index(pack, s.map(ShapeId::index)));
    [c.point, c.normal, c.tangent_impulse, c.force_on_b]
        .iter()
        .for_each(|&v| put_vec(pack, v));
    pack.reals(&[
        c.penetration,
        c.friction,
        c.static_friction,
        c.applied_friction,
        c.normal_force,
        c.sample_dt,
        c.normal_impulse,
    ]);
    pack.whole(match c.friction_regime {
        FrictionRegime::Inactive => 0,
        FrictionRegime::Regularized => 1,
        FrictionRegime::Sticking => 2,
        FrictionRegime::Sliding => 3,
    });
    pack.flag(c.acted);
    pack.flag(c.law_owned);
}

fn contact(unpack: &mut Unpack<'_>, sizes: [usize; 2]) -> Result<ContactForce> {
    let mut within = |size: usize| match index(unpack)? {
        Some(i) if i >= size => Err(invalid("contact of an unknown part")),
        i => Ok(i),
    };
    let bodies = [within(sizes[0])?, within(sizes[0])?].map(|i| i.map(BodyId::from_index));
    let colliders = [within(sizes[1])?, within(sizes[1])?].map(|i| i.map(ShapeId::from_index));
    let [point, normal, tangent_impulse, force_on_b] =
        [vec(unpack)?, vec(unpack)?, vec(unpack)?, vec(unpack)?];
    let [
        penetration,
        friction,
        static_friction,
        applied_friction,
        normal_force,
        sample_dt,
        normal_impulse,
    ] = unpack.reals()?;
    let friction_regime = match unpack.whole()? {
        0 => FrictionRegime::Inactive,
        1 => FrictionRegime::Regularized,
        2 => FrictionRegime::Sticking,
        3 => FrictionRegime::Sliding,
        _ => return Err(invalid("bad friction regime")),
    };
    Ok(ContactForce {
        bodies,
        colliders,
        point,
        normal,
        penetration,
        friction,
        static_friction,
        friction_regime,
        applied_friction,
        tangent_impulse,
        normal_force,
        sample_dt,
        normal_impulse,
        force_on_b,
        acted: unpack.flag()?,
        law_owned: unpack.flag()?,
    })
}

impl RigidWorld {
    /// Fails for parts whose state is not saved yet.
    fn check_savable(&self) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return Err(invalid("a world on the GPU is not supported"));
        }
        if !self.wheels.is_empty() || !self.tracks.is_empty() || !self.devices.only_springs() {
            return Err(invalid(
                "wheels, tracks and devices other than springs are not supported",
            ));
        }
        if self.scene.breakable_joints().next().is_some() {
            return Err(invalid("joints that can break are not supported"));
        }
        Ok(())
    }

    /// Give the bodies the kinds they had and break the joints that were broken.
    fn restore_edits(&mut self, order: &Order, unpack: &mut Unpack<'_>) -> Result<()> {
        if unpack.whole()? != order.bodies.len() as u64 {
            return Err(invalid("belongs to another scene"));
        }
        let kinds = (0..order.bodies.len())
            .map(|_| kind(unpack.whole()?))
            .collect::<Result<Vec<_>>>()?;
        let joints: Vec<_> = self.scene.joints().map(|(id, _)| id).collect();
        if unpack.whole()? != joints.len() as u64 {
            return Err(invalid("belongs to another scene"));
        }
        let mut broken = Vec::new();
        for joint in joints {
            if unpack.flag()? {
                broken.push(joint);
            } else if self.scene.joint_broken(joint)? {
                return Err(invalid("a joint is broken that was whole"));
            }
        }
        for (&body, kind) in order.bodies.iter().zip(kinds) {
            self.scene.set_body_kind(body, kind)?;
        }
        self.scene.break_joints(&broken)?;
        Ok(())
    }

    /// Everything the steps have changed, for [`Self::restore`]: motion, contacts, sleep and springs. Kinds of
    /// bodies and joints broken by then are kept too; the rest of the scene, its motors and the
    /// settings are not.
    pub fn save(&self) -> Result<Vec<u8>> {
        self.check_savable()?;
        let order = Order::of(self);
        let state = self.scene.state();
        let mut pack = Pack::new();
        pack.whole(order.bodies.len() as u64);
        for (_, desc) in self.scene.bodies() {
            pack.whole(kind_number(desc.kind));
        }
        let joints = self.scene.joints().map(|(id, _)| id);
        let broken = joints
            .map(|id| self.scene.joint_broken(id))
            .collect::<Result<Vec<_>>>()?;
        pack.whole(broken.len() as u64);
        broken.iter().for_each(|&b| pack.flag(b));
        for count in [
            state.body_q.host()?.len(),
            state.joint_q.host()?.len(),
            state.joint_qd.host()?.len(),
            order.colliders.len(),
        ] {
            pack.whole(count as u64);
        }
        for pose in state.body_q.host()? {
            put_vec(&mut pack, pose.position);
            pack.reals(&pose.rotation.to_array());
        }
        for &twist in state.body_qd.host()?.iter().chain(state.body_f.host()?) {
            put_spatial(&mut pack, twist);
        }
        pack.reals(state.joint_q.host()?);
        pack.reals(state.joint_qd.host()?);
        pack.whole(self.completed_steps);
        put_index(&mut pack, self.pipeline.sweep_axis());
        pack.flag(self.contact_revision == Some(self.scene.stamp()));
        let contacts = self.solver.contact_forces();
        pack.whole(contacts.len() as u64);
        contacts.iter().for_each(|c| put_contact(&mut pack, c));
        self.impacts.save(&order, &mut pack);
        self.settling.save(&order, &mut pack);
        self.sleeping
            .save(&self.scene, &self.wheels, &order, &mut pack);
        self.devices.springs.save(&mut pack);
        Ok(pack.finish())
    }

    /// Go on from a state that [`Self::save`] took of a world built the same way. The next steps
    /// are those of the saved world, bit for bit.
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        self.check_savable()?;
        let order = Order::of(self);
        let mut unpack = Unpack::new(saved);
        self.restore_edits(&order, &mut unpack)?;
        let mut state = self.scene.state().clone_host()?;
        for count in [
            state.body_q.host()?.len(),
            state.joint_q.host()?.len(),
            state.joint_qd.host()?.len(),
            order.colliders.len(),
        ] {
            if unpack.whole()? != count as u64 {
                return Err(invalid("belongs to another scene"));
            }
        }
        for pose in state.body_q.host_mut()? {
            let position = vec(&mut unpack)?;
            *pose = Transform::new(position, Quat::from_array(unpack.reals()?));
        }
        for twist in state.body_qd.host_mut()? {
            *twist = spatial(&mut unpack)?;
        }
        for force in state.body_f.host_mut()? {
            *force = spatial(&mut unpack)?;
        }
        for q in state.joint_q.host_mut()? {
            [*q] = unpack.reals()?;
        }
        for qd in state.joint_qd.host_mut()? {
            [*qd] = unpack.reals()?;
        }
        let steps = unpack.whole()?;
        let axis = index(&mut unpack)?;
        let current = unpack.flag()?;
        let model = self.scene.model();
        let sizes = [model.body_count, model.shape_count];
        let contacts = (0..unpack.whole()?)
            .map(|_| contact(&mut unpack, sizes))
            .collect::<Result<Vec<_>>>()?;
        self.scene.commit_step(state)?;
        self.completed_steps = steps;
        self.pipeline.resume_sweep_axis(axis);
        self.solver.set_contact_forces(contacts);
        self.impacts.restore(&self.scene, &order, &mut unpack)?;
        self.settling
            .restore(&self.scene, &self.wheels, &order, &mut unpack)?;
        self.sleeping
            .restore(&self.scene, &self.wheels, &order, &mut unpack)?;
        self.devices.springs.restore(&mut unpack)?;
        unpack.end()?;
        self.contact_revision = None;
        self.contact_epoch += 1;
        if current {
            self.contacts_current();
        }
        self.distance_readings = BTreeMap::new();
        self.cone_readings = BTreeMap::new();
        self.distance_stamp = None;
        self.reaction_stamp = None;
        Ok(())
    }
}
