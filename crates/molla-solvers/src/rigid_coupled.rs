//! A world step solved again under each set of impulses on chosen bodies.

use molla_core::{Error, Result};
use molla_math::{Real, SpatialVector};
use molla_sim::runtime::{BodyHandle, BodyKind};

use super::{ContactPair, RigidWorld, StepRun};

/// One step of a [`RigidWorld`] whose chosen bodies take outside impulses,
/// from [`RigidWorld::begin_coupled_step`].
///
/// [`Self::solve`] runs the world's step (its collisions, Featherstone
/// substeps, contact and joint corrections) with each impulse spread over the
/// step as a constant force on its body, and returns the bodies' twists at
/// the end, leaving the world's bodies as they were. [`Self::commit`]
/// publishes the last solve, which is the step
/// [`RigidWorld::step_with_forces`] takes under those forces. Dropping it
/// without committing keeps the bodies and joints, and clears the world's
/// contact readout until its next step.
pub struct CoupledStep<'w> {
    world: &'w mut RigidWorld,
    dt: Real,
    bodies: Vec<usize>,
    run: Option<StepRun>,
    twists: Vec<SpatialVector>,
}

impl RigidWorld {
    /// Begin a step of `dt` under impulses on `bodies`, each an enabled
    /// dynamic body, listed once. Refuses worlds with a GPU runtime,
    /// breakable joints, wheels, tracks or devices, whose state a solve
    /// would move on.
    pub fn begin_coupled_step(
        &mut self,
        dt: Real,
        bodies: &[BodyHandle],
    ) -> Result<CoupledStep<'_>> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(Error::Solver("step dt must be positive and finite".into()));
        }
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return Err(unsupported("a GPU rigid runtime"));
        }
        if self.scene.breakable_joints().next().is_some() {
            return Err(unsupported("breakable joints"));
        }
        if !self.wheels.is_empty() {
            return Err(unsupported("wheels"));
        }
        if !self.tracks.is_empty() {
            return Err(unsupported("tracks"));
        }
        if !self.devices.is_empty() {
            return Err(unsupported("devices"));
        }
        self.completed_steps
            .checked_add(1)
            .ok_or_else(|| Error::Solver("runtime step counter overflow".into()))?;
        Self::validate_cone_geometry(&self.scene)?;
        let mut indices = Vec::with_capacity(bodies.len());
        for &body in bodies {
            let desc = self
                .scene
                .body(body)
                .ok_or_else(|| Error::Solver("coupled step: unknown body".into()))?;
            if !desc.enabled || desc.kind != BodyKind::Dynamic {
                return Err(Error::Solver(
                    "coupled step: bodies must be enabled and dynamic".into(),
                ));
            }
            let index = self
                .scene
                .body_index(body)
                .ok_or_else(|| Error::Solver("coupled step: unindexed body".into()))?
                .index();
            if indices.contains(&index) {
                return Err(Error::Solver("coupled step: body listed twice".into()));
            }
            indices.push(index);
        }
        Ok(CoupledStep {
            world: self,
            dt,
            bodies: indices,
            run: None,
            twists: Vec::new(),
        })
    }
}

fn unsupported(feature: &str) -> Error {
    Error::Solver(format!("coupled steps do not support {feature} yet"))
}

impl CoupledStep<'_> {
    /// The step's length (s).
    pub fn dt(&self) -> Real {
        self.dt
    }

    /// End-of-step twists (world axes, linear at the centre of mass) of the
    /// bodies, in their order, with `impulses[i]` (N s and N m s, world axes
    /// at the centre of mass) acting on body `i` over the step.
    pub fn solve(&mut self, impulses: &[SpatialVector]) -> Result<&[SpatialVector]> {
        if impulses.len() != self.bodies.len() {
            return Err(Error::Solver(
                "coupled step: one impulse per body expected".into(),
            ));
        }
        if impulses
            .iter()
            .any(|p| !p.linear.is_finite() || !p.angular.is_finite())
        {
            return Err(Error::Solver("coupled step: non-finite impulse".into()));
        }
        self.run = None;
        let forces: Vec<_> = self
            .bodies
            .iter()
            .zip(impulses)
            .map(|(&i, &p)| (i, p * (1.0 / self.dt)))
            .collect();
        let run = self.world.run_step(
            self.dt,
            |_, _| false,
            |_, _, _, wrenches| {
                for &(i, force) in &forces {
                    wrenches[i] = wrenches[i] + force;
                }
                Ok(())
            },
            None,
        )?;
        let twists = run.next.body_qd.host()?;
        self.twists = self.bodies.iter().map(|&i| twists[i]).collect();
        self.run = Some(run);
        Ok(&self.twists)
    }

    /// Contacts of the last solve, grouped as [`RigidWorld::contact_pairs`].
    pub fn contact_pairs(&self) -> Vec<ContactPair> {
        if self.run.is_none() {
            return Vec::new();
        }
        self.world.solver_contact_pairs()
    }

    /// Publish the last solve as the world's step; without one, solve with
    /// no impulses first.
    pub fn commit(mut self) -> Result<()> {
        if self.run.is_none() {
            self.solve(&vec![SpatialVector::ZERO; self.bodies.len()])?;
        }
        let run = self.run.take().unwrap();
        let world = self.world;
        let next = world
            .completed_steps
            .checked_add(1)
            .ok_or_else(|| Error::Solver("runtime step counter overflow".into()))?;
        world.distance_stamp = None;
        world.reaction_stamp = None;
        world.publish_step(run, true)?;
        world.finish_step(next, self.dt);
        Ok(())
    }
}
