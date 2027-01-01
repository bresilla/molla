//! Two-way coupling of rigid-world bodies with a `molla-granular` medium.
//!
//! Every linked body has a proxy in the granular world that starts each
//! exchange at the body's pose and twist and is integrated on the GPU against
//! the grains, so contact is resolved at the medium substep. The mean load the
//! medium put on each proxy then acts on its rigid body as an added wrench
//! while the rigid world advances over the same interval.
//!
//! During an exchange a proxy also carries what the rest of the rigid world
//! (joints, motors, contacts) put on its body over the exchange before, found
//! from the change of the body's twist. Under a steady medium load the proxy
//! then moves as its body does, however much weight rests on it.

use crate::rigid_world::RigidWorld;
use crate::rigid_world::saved::{put_vec, vec};
use molla_core::{Error, Pack, Result, Unpack};
use molla_granular::{Body, BodyId, Collider, ColliderShape, GranularWorld};
use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_sim::runtime::BodyHandle;

/// A rigid body felt by the medium through one collider shape.
#[derive(Clone, Copy, Debug)]
pub struct GranularLink {
    pub body: BodyHandle,
    pub shape: ColliderShape,
    /// Collider pose in the body frame.
    pub local: Transform,
    pub friction: f32,
    /// Holds the grains at its edges, see [`Collider::with_tight`]; for thin tools.
    pub tight: bool,
}

impl GranularLink {
    pub fn new(body: BodyHandle, shape: ColliderShape) -> Self {
        Self {
            body,
            shape,
            local: Transform::IDENTITY,
            friction: 0.5,
            tight: false,
        }
    }

    pub fn with_local(mut self, local: Transform) -> Self {
        self.local = local;
        self
    }

    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction;
        self
    }

    pub fn with_tight(mut self, tight: bool) -> Self {
        self.tight = tight;
        self
    }
}

/// Force and torque about the body's centre of mass, in world axes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GranularLoad {
    pub force: Vec3,
    pub torque: Vec3,
}

/// Rigid bodies coupled with one granular world.
pub struct GranularCoupling {
    links: Vec<GranularLink>,
    proxies: Vec<BodyId>,
    loads: Vec<GranularLoad>,
    /// Load of the rigid world on each proxy over the last exchange, about its collider centre.
    carried: Vec<GranularLoad>,
    exchanges: u32,
}

fn f32x3(v: Vec3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

fn vec3(v: [f32; 3]) -> Vec3 {
    Vec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))
}

/// World collider pose and twist of a link.
fn link_motion(rigid: &RigidWorld, link: &GranularLink) -> Result<(Transform, Vec3, Vec3)> {
    let pose = rigid.scene.body_pose(link.body)?.compose(&link.local);
    let twist = rigid.scene.body_velocity(link.body)?;
    let com = rigid.scene.body_world_com(link.body)?;
    let linear = twist.linear + twist.angular.cross(pose.position - com);
    Ok((pose, linear, twist.angular))
}

fn collider(link: &GranularLink, pose: Transform, linear: Vec3, angular: Vec3) -> Collider {
    let q = pose.rotation;
    Collider::new(link.shape, f32x3(pose.position))
        .with_rotation([q.x as f32, q.y as f32, q.z as f32, q.w as f32])
        .with_velocity(f32x3(linear), f32x3(angular))
        .with_friction(link.friction)
        .with_tight(link.tight)
}

impl GranularCoupling {
    /// Register a proxy for each link; `exchanges` is the number of pose and
    /// impulse exchanges per [`GranularCoupling::step`].
    pub fn new(
        rigid: &RigidWorld,
        sand: &mut GranularWorld,
        links: Vec<GranularLink>,
        exchanges: u32,
    ) -> Result<Self> {
        if exchanges == 0 {
            return Err(Error::Build(
                "granular coupling needs at least one exchange".into(),
            ));
        }
        let mut proxies = Vec::with_capacity(links.len());
        for link in &links {
            let mass = rigid.scene.body_mass_properties(link.body)?;
            let r = principal_in(link.local.rotation, mass.inertia);
            let (pose, linear, angular) = link_motion(rigid, link)?;
            let body =
                Body::new(collider(link, pose, linear, angular), mass.mass as f32, r).unconfined();
            proxies.push(sand.add_body(body)?);
        }
        let loads = vec![GranularLoad::default(); links.len()];
        let carried = loads.clone();
        Ok(Self {
            links,
            proxies,
            loads,
            carried,
            exchanges,
        })
    }

    pub fn links(&self) -> &[GranularLink] {
        &self.links
    }

    /// Medium load on a link averaged over the last step.
    pub fn load(&self, link: usize) -> Option<GranularLoad> {
        self.loads.get(link).copied()
    }

    /// The loads the next step starts from, for [`Self::restore`]; both worlds save their own state.
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        pack.whole(self.links.len() as u64);
        for load in self.carried.iter().chain(&self.loads) {
            put_vec(&mut pack, load.force);
            put_vec(&mut pack, load.torque);
        }
        pack.finish()
    }

    /// Go on from the loads of [`Self::save`].
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut unpack = Unpack::new(saved);
        if unpack.whole()? != self.links.len() as u64 {
            return Err(Error::Solver(
                "saved granular coupling belongs to another scene".into(),
            ));
        }
        let mut read = Vec::with_capacity(2 * self.links.len());
        for _ in 0..2 * self.links.len() {
            read.push(GranularLoad {
                force: vec(&mut unpack)?,
                torque: vec(&mut unpack)?,
            });
        }
        unpack.end()?;
        self.loads = read.split_off(self.links.len());
        self.carried = read;
        Ok(())
    }

    /// Advance the medium and the rigid world together by `dt`.
    pub fn step(
        &mut self,
        rigid: &mut RigidWorld,
        sand: &mut GranularWorld,
        dt: f64,
    ) -> Result<()> {
        self.step_with(rigid, sand, dt, |rigid, h| rigid.step(h))
    }

    /// [`Self::step`] where `advance` takes the rigid world's own step, for a second medium that
    /// is solved together with it.
    pub fn step_with(
        &mut self,
        rigid: &mut RigidWorld,
        sand: &mut GranularWorld,
        dt: f64,
        mut advance: impl FnMut(&mut RigidWorld, f64) -> Result<()>,
    ) -> Result<()> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(Error::Solver(format!(
                "invalid granular coupling step {dt}"
            )));
        }
        let h = dt / f64::from(self.exchanges);
        let mut sums = vec![GranularLoad::default(); self.links.len()];
        let gravity = vec3(sand.config().gravity);
        for _ in 0..self.exchanges {
            let mut before = Vec::with_capacity(self.links.len());
            for ((link, &id), carried) in self.links.iter().zip(&self.proxies).zip(&self.carried) {
                let (pose, linear, angular) = link_motion(rigid, link)?;
                let proxy = sand
                    .body_mut(id)
                    .ok_or_else(|| Error::Solver("missing granular proxy".into()))?;
                proxy.collider = collider(link, pose, linear, angular);
                proxy.applied_force = f32x3(carried.force);
                proxy.applied_torque = f32x3(carried.torque);
                before.push((linear, angular));
            }
            sand.step(h as f32)?;
            let mut applied = Vec::with_capacity(self.links.len());
            for ((link, &id), sum) in self.links.iter().zip(&self.proxies).zip(&mut sums) {
                let wrench = sand
                    .body_load(id)
                    .ok_or_else(|| Error::Solver("missing granular proxy load".into()))?;
                let centre = link_motion(rigid, link)?.0.position;
                let arm = centre - rigid.scene.body_world_com(link.body)?;
                let force = vec3(wrench.force);
                let torque = vec3(wrench.torque) + arm.cross(force);
                rigid
                    .scene
                    .add_body_wrench(link.body, SpatialVector::new(force, torque))?;
                applied.push((link.body, SpatialVector::new(-force, -torque)));
                sum.force += force / f64::from(self.exchanges);
                sum.torque += torque / f64::from(self.exchanges);
            }
            let stepped = advance(rigid, h);
            for (body, undo) in applied {
                rigid.scene.add_body_wrench_with_wake(body, undo, false)?;
            }
            stepped?;
            for (i, (link, &id)) in self.links.iter().zip(&self.proxies).enumerate() {
                self.carried[i] = carried_load(rigid, sand, link, id, before[i], gravity, h)?;
            }
        }
        self.loads = sums;
        Ok(())
    }
}

/// Load besides gravity and the medium that takes a proxy from the twist `before` to the one its
/// body has after an exchange of `h`.
fn carried_load(
    rigid: &RigidWorld,
    sand: &GranularWorld,
    link: &GranularLink,
    id: BodyId,
    before: (Vec3, Vec3),
    gravity: Vec3,
    h: f64,
) -> Result<GranularLoad> {
    let missing = || Error::Solver("missing granular proxy".into());
    let proxy = sand.body(id).ok_or_else(missing)?;
    let medium = sand.body_load(id).ok_or_else(missing)?;
    let (pose, linear, angular) = link_motion(rigid, link)?;
    let turn = Mat3::from_quat(pose.rotation);
    let inertia = turn * Mat3::from_diagonal(vec3(proxy.inertia)) * turn.transpose();
    let mass = f64::from(proxy.mass);
    Ok(GranularLoad {
        force: (linear - before.0) * (mass / h) - vec3(medium.force) - gravity * mass,
        torque: inertia * (angular - before.1) / h - vec3(medium.torque),
    })
}

/// Principal inertia of a body seen in a collider frame rotated by `local`.
fn principal_in(local: Quat, inertia: Mat3) -> [f32; 3] {
    let r = Mat3::from_quat(local);
    let i = r.transpose() * inertia * r;
    [i.x_axis.x as f32, i.y_axis.y as f32, i.z_axis.z as f32]
}
