//! Two-way coupling of rigid-world bodies with a cloth.
//!
//! The cloth's own model holds a stand-in for every linked body. A step puts it at the body's
//! pose and twist and lets the cloth solver carry both, so contact is resolved inside the cloth's
//! solve. The change of the stand-in's momentum besides gravity is what the cloth gave it, and the
//! body gets just that as a load while the rigid world advances over the same time.

use crate::rigid_world::RigidWorld;
use crate::rigid_world::saved::{index, put_index, put_vec, vec};
use crate::{Solver, VbdSolver};
use molla_core::{Error, Pack, Result, Unpack};
use molla_geometry::CollisionPipeline;
use molla_math::{Real, SpatialVector, Vec3};
use molla_sim::runtime::BodyHandle;
use molla_sim::{Contacts, Control, Model, State};

fn invalid(what: &str) -> Error {
    Error::Solver(format!("cloth coupling: {what}"))
}

/// A rigid body and the index of its stand-in among the bodies of the cloth's model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClothLink {
    pub body: BodyHandle,
    pub stand_in: usize,
}

/// A cloth and the rigid-world bodies that touch it.
pub struct ClothCoupling {
    pub model: Model,
    pub solver: VbdSolver,
    links: Vec<ClothLink>,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    collision: CollisionPipeline,
    loads: Vec<SpatialVector>,
}

impl ClothCoupling {
    /// `model` holds the cloth and one free body with the linked body's mass, inertia about its
    /// centre and shape for every link.
    pub fn new(model: Model, solver: VbdSolver, links: Vec<ClothLink>) -> Result<Self> {
        if solver.is_gpu() {
            return Err(invalid("only the CPU cloth solver is supported"));
        }
        let mut seen: Vec<_> = links.iter().map(|l| l.stand_in).collect();
        seen.sort_unstable();
        seen.dedup();
        if seen.len() != links.len() || seen.iter().any(|&i| i >= model.body_count) {
            return Err(invalid("every link needs its own stand-in"));
        }
        Ok(Self {
            state: model.state()?,
            next: model.state()?,
            control: model.control(),
            contacts: Contacts::with_capacity(1024),
            collision: CollisionPipeline::new(),
            loads: vec![SpatialVector::ZERO; links.len()],
            model,
            solver,
            links,
        })
    }

    pub fn points(&self) -> &[Vec3] {
        self.state.particle_q.host().unwrap_or_default()
    }

    pub fn points_mut(&mut self) -> Result<&mut [Vec3]> {
        self.state.particle_q.host_mut()
    }

    pub fn velocities(&self) -> &[Vec3] {
        self.state.particle_qd.host().unwrap_or_default()
    }

    /// Mean force and torque about the centre of mass (world axes) the cloth put on a linked body
    /// over the last step.
    pub fn load_on(&self, link: usize) -> Option<SpatialVector> {
        self.loads.get(link).copied()
    }

    /// Advance the cloth and the rigid world together by `dt`.
    pub fn step(&mut self, world: &mut RigidWorld, dt: Real) -> Result<()> {
        self.before_step(world, dt)?;
        let stepped = world.step(dt);
        self.after_step(world)?;
        stepped
    }

    /// Advance the cloth by `dt` and put its loads on the bodies, for a step of `world` over the
    /// same time that the caller takes; [`Self::after_step`] follows it.
    pub fn before_step(&mut self, world: &mut RigidWorld, dt: Real) -> Result<()> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(invalid("the step must be positive and finite"));
        }
        for link in &self.links {
            let twist = world.scene.body_velocity(link.body)?;
            let pose = world.scene.body_pose(link.body)?;
            self.state.body_q.host_mut()?[link.stand_in] = pose;
            self.state.body_qd.host_mut()?[link.stand_in] = twist;
        }
        self.collision
            .collide(&self.model, &self.state, &mut self.contacts)?;
        Solver::step(
            &mut self.solver,
            &self.model,
            &self.state,
            &self.control,
            &self.contacts,
            dt,
            &mut self.next,
        )?;
        std::mem::swap(&mut self.state, &mut self.next);
        let gravity = self.model.gravity.host()?[0];
        for (link, load) in self.links.iter().zip(&mut self.loads) {
            let before = self.next.body_qd.host()?[link.stand_in];
            let after = self.state.body_qd.host()?[link.stand_in];
            let mass = world.scene.body_mass_properties(link.body)?;
            let own = self.model.body_mass.host()?[link.stand_in];
            if (own - mass.mass).abs() > 1e-6 * mass.mass {
                return Err(invalid("a stand-in must have the mass of its body"));
            }
            let turn = self.next.body_q.host()?[link.stand_in].rotation;
            let spin = turn.inverse() * (after.angular - before.angular);
            *load = SpatialVector::new(
                ((after.linear - before.linear) / dt - gravity) * mass.mass,
                turn * (mass.inertia * spin) / dt,
            );
            world.scene.add_body_wrench(link.body, *load)?;
        }
        Ok(())
    }

    /// Take the loads of [`Self::before_step`] off the bodies.
    pub fn after_step(&self, world: &mut RigidWorld) -> Result<()> {
        for (link, &load) in self.links.iter().zip(&self.loads) {
            let undo = SpatialVector::new(-load.linear, -load.angular);
            world
                .scene
                .add_body_wrench_with_wake(link.body, undo, false)?;
        }
        Ok(())
    }

    /// The cloth and the loads of the last step, for [`Self::restore`]; the rigid world saves its
    /// own state.
    pub fn save(&self) -> Result<Vec<u8>> {
        let mut pack = Pack::new();
        pack.bytes(&self.solver.save(&self.model, &self.state)?);
        put_index(&mut pack, self.collision.sweep_axis());
        for load in &self.loads {
            put_vec(&mut pack, load.linear);
            put_vec(&mut pack, load.angular);
        }
        Ok(pack.finish())
    }

    /// Go on from a state that [`Self::save`] took of a cloth built the same way.
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut unpack = Unpack::new(saved);
        let state = self.solver.restore(&self.model, unpack.bytes()?)?;
        let axis = index(&mut unpack)?;
        let mut loads = Vec::with_capacity(self.loads.len());
        for _ in &self.loads {
            loads.push(SpatialVector::new(vec(&mut unpack)?, vec(&mut unpack)?));
        }
        unpack.end()?;
        self.state = state;
        self.collision.resume_sweep_axis(axis);
        self.loads = loads;
        Ok(())
    }
}
