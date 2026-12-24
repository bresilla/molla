//! Rigid-world glue for molla-sensors: steps the space sensor suite and turns a
//! world's last step into a [`PhysicsFrame`] for a [`molla_sensors::SensorRig`].

use molla_core::{Result, ShapeId};
use molla_math::{Real, Vec3};
use molla_sensors::space::SpaceInputs;
use molla_sensors::{ContactSample, PhysicsFrame};
use molla_sim::runtime::RigidScene;

pub use molla_sensors::space::{
    ImuId, ImuReading, ImuSpec, LidarId, LidarReading, LidarSpec, NavigationFilter, SpaceSensors,
    StarTrackerId, StarTrackerReading, StarTrackerSpec,
};

use super::{Orbital, RocketStructure, SpaceEnvironment};
use crate::rigid_world::RigidWorld;

pub(super) fn step_space_sensors(
    sensors: &mut SpaceSensors,
    scene: &RigidScene,
    orbital: &Orbital,
    space_env: &SpaceEnvironment,
    rocket_structure: &RocketStructure,
    dt: Real,
) -> Result<()> {
    let field = |b| orbital.reading(b).map_or(Vec3::ZERO, |r| r.acceleration);
    let flex = |b| {
        rocket_structure
            .reading_for_body(b)
            .map(|r| (r.imu_bending_rate_body, r.imu_bending_accel_body))
    };
    sensors.sample(
        scene,
        &SpaceInputs {
            gravity: scene.gravity(),
            field_acceleration: &field,
            sun_direction: space_env.sun_direction(),
            flex: &flex,
        },
        dt,
    )
}

/// Substep samples of one collider pair closer than this merge into one contact.
const MERGE_RADIUS: Real = 5.0e-3;

/// Contacts with forces and actuator efforts of a rigid world's latest step.
#[derive(Clone, Debug, Default)]
pub struct WorldReadout {
    time: Real,
    contacts: Vec<ContactSample>,
    actuator: Vec<Real>,
}

impl WorldReadout {
    pub fn new() -> Self {
        Self::default()
    }

    /// Simulated time of the captured step.
    pub fn time(&self) -> Real {
        self.time
    }

    /// Contacts of the captured step, solver substeps merged and forces averaged over it.
    pub fn contacts(&self) -> &[ContactSample] {
        &self.contacts
    }

    /// Per-DOF actuator force: drive, brake and feed-forward joint force.
    pub fn actuator_force(&self) -> &[Real] {
        &self.actuator
    }

    /// Record `world`'s step of `dt` seconds; call once after every step.
    pub fn capture(&mut self, world: &RigidWorld, dt: Real) -> Result<()> {
        self.time += dt;
        self.contacts.clear();
        let mut weights: Vec<Real> = Vec::new();
        for sample in world.solver.contact_forces() {
            let weight = if sample.sample_dt > 0.0 && dt > 0.0 {
                sample.sample_dt / dt
            } else {
                1.0
            };
            let key: [Option<ShapeId>; 2] = sample.colliders;
            let same = self.contacts.iter().position(|c| {
                c.shapes == key && (c.point - sample.point).length() < MERGE_RADIUS
            });
            let force = sample.force_on_b * weight;
            match same {
                Some(i) => {
                    let c = &mut self.contacts[i];
                    c.point = sample.point;
                    c.normal = sample.normal;
                    c.depth = sample.penetration;
                    c.force += force;
                    weights[i] += weight;
                }
                None => {
                    self.contacts.push(ContactSample {
                        bodies: sample.bodies,
                        shapes: sample.colliders,
                        point: sample.point,
                        normal: sample.normal,
                        depth: sample.penetration,
                        force,
                    });
                    weights.push(weight);
                }
            }
        }
        let feed_forward = world.scene.control().joint_force.host()?;
        let efforts = world.solver.joint_efforts();
        let dofs = world.scene.model().joint_dof_total;
        self.actuator.clear();
        self.actuator.extend((0..dofs).map(|d| {
            let e = efforts.get(d).copied().unwrap_or_default();
            e.drive + e.brake + feed_forward.get(d).copied().unwrap_or(0.0)
        }));
        Ok(())
    }

    /// Frame over `world` with the captured contacts, actuator forces and controls.
    pub fn frame<'a>(&'a self, world: &'a RigidWorld) -> PhysicsFrame<'a> {
        let scene = &world.scene;
        let frame = PhysicsFrame::new(scene.model(), scene.state(), self.time)
            .with_contacts(&self.contacts)
            .with_control(scene.control());
        if self.actuator.len() == scene.model().joint_dof_total {
            frame.with_actuator_force(&self.actuator)
        } else {
            frame
        }
    }
}
