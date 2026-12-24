//! What a sensor rig reads from the physics: model, state and the solver's readouts.

use molla_core::{BodyId, ShapeId};
use molla_math::{Real, SpatialVector, Vec3};
use molla_sim::{Control, Model, State};

use crate::ray_query::RayQuery;

/// One contact with the force the solver applied through it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactSample {
    /// Bodies on each side; `None` is static geometry.
    pub bodies: [Option<BodyId>; 2],
    /// Shapes on each side, when the solver knows them.
    pub shapes: [Option<ShapeId>; 2],
    /// World contact point.
    pub point: Vec3,
    /// Unit normal from side 0 towards side 1.
    pub normal: Vec3,
    /// Penetration depth, positive when the surfaces overlap.
    pub depth: Real,
    /// Force on side 1 in world axes (N), averaged over the frame; side 0 receives the opposite.
    pub force: Vec3,
}

impl ContactSample {
    /// Signed force on `side` (0 or 1), world axes.
    pub fn force_on(&self, side: usize) -> Vec3 {
        if side == 1 { self.force } else { -self.force }
    }

    /// Normal (pressing) component of the contact force.
    pub fn normal_force(&self) -> Real {
        self.force.dot(self.normal)
    }
}

/// One evaluation's inputs. `model` and `state` must have host data.
pub struct PhysicsFrame<'a> {
    pub model: &'a Model,
    pub state: &'a State,
    /// Controls whose external body wrenches act this frame.
    pub control: Option<&'a Control>,
    /// Simulation time in seconds.
    pub time: Real,
    /// Contacts of the frame with their forces.
    pub contacts: &'a [ContactSample],
    /// Body COM linear and angular accelerations (world); `None` differentiates velocities.
    pub body_acceleration: Option<&'a [SpatialVector]>,
    /// Per-DOF generalized actuator force (drives and brakes), indexed like `joint_qd`.
    pub actuator_force: Option<&'a [Real]>,
    /// Ray caster for rangefinders.
    pub rays: Option<&'a mut dyn RayQuery>,
}

impl<'a> PhysicsFrame<'a> {
    pub fn new(model: &'a Model, state: &'a State, time: Real) -> Self {
        Self {
            model,
            state,
            control: None,
            time,
            contacts: &[],
            body_acceleration: None,
            actuator_force: None,
            rays: None,
        }
    }

    pub fn with_contacts(mut self, contacts: &'a [ContactSample]) -> Self {
        self.contacts = contacts;
        self
    }

    pub fn with_control(mut self, control: &'a Control) -> Self {
        self.control = Some(control);
        self
    }

    pub fn with_body_acceleration(mut self, acceleration: &'a [SpatialVector]) -> Self {
        self.body_acceleration = Some(acceleration);
        self
    }

    pub fn with_actuator_force(mut self, force: &'a [Real]) -> Self {
        self.actuator_force = Some(force);
        self
    }

    pub fn with_rays(mut self, rays: &'a mut dyn RayQuery) -> Self {
        self.rays = Some(rays);
        self
    }
}
