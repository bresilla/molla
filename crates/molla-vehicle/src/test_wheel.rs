//! Quarter-car test rig: one driven wheel carrying a mass over a terrain.

use crate::terrain::Terrain;
use crate::tire::{BrushTire, TireOutput, TireTransient, WheelContact, wheel_ground_wrench};
use molla_math::Vec3;

/// A wheel and the mass it carries, free in x and y, rolling along +x.
pub(crate) struct QuarterCar {
    pub(crate) hub: Vec3,
    pub(crate) velocity: Vec3,
    pub(crate) spin: f64,
    pub(crate) mass: f64,
    pub(crate) inertia: f64,
    pub(crate) radius: f64,
    pub(crate) normal_stiffness: f64,
    pub(crate) tire: BrushTire,
    pub(crate) transient: TireTransient,
}

impl QuarterCar {
    /// A 350 kg corner on a 0.3 m tyre, resting at its static deflection above `ground`.
    pub(crate) fn car(x: f64, ground: f64) -> Self {
        let (mass, radius, normal_stiffness) = (350.0, 0.3, 2.0e5);
        let load = mass * 9.81;
        Self {
            hub: Vec3::new(x, ground + radius - load / normal_stiffness, 0.0),
            velocity: Vec3::ZERO,
            spin: 0.0,
            mass,
            inertia: 1.2,
            radius,
            normal_stiffness,
            tire: BrushTire::from_slip_stiffness(radius, load, 0.07, 15.0, 12.0, 1.0),
            transient: TireTransient::default(),
        }
    }

    pub(crate) fn contact(&self) -> WheelContact {
        WheelContact {
            hub: self.hub,
            hub_velocity: self.velocity,
            heading: Vec3::X,
            axle: -Vec3::Z,
            spin: self.spin,
            radius: self.radius,
            normal_stiffness: self.normal_stiffness,
            normal_damping: 2.0 * (self.normal_stiffness * self.mass).sqrt() * 0.3,
            contact_mass: 1.0 / (1.0 / self.mass + self.radius * self.radius / self.inertia),
        }
    }

    /// Advance by `dt` with `drive` torque on the axle; returns the tyre output.
    pub(crate) fn step(&mut self, terrain: &dyn Terrain, drive: f64, dt: f64) -> TireOutput {
        let contact = self.contact();
        let out = wheel_ground_wrench(
            &contact,
            terrain,
            &self.tire,
            Some((&mut self.transient, dt)),
        );
        self.velocity += (out.force / self.mass - Vec3::Y * 9.81) * dt;
        self.velocity.z = 0.0;
        self.hub += self.velocity * dt;
        let torque = out.torque_about(self.hub).dot(-Vec3::Z) + drive;
        self.spin += torque / self.inertia * dt;
        out
    }
}
