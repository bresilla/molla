//! Sideways creep of a rolling tread.

use super::*;

/// Largest sideways slope of the creep.
const STEEPEST: Real = 1.0;

/// Lets the tread of a [`Corner`] give way sideways while it rolls, as rubber does.
///
/// A rigid tread that rolls without sliding holds any side force up to its friction for ever, and
/// with it a wishbone wheel that would have to move sideways to spring back. A tyre drifts by
/// `side force / stiffness` per way rolled instead, against the force of the ground. A wheel at rest
/// does not drift.
///
/// This is the slope at small slip. Near its friction limit a tyre drifts faster than that.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Creep {
    /// Cornering stiffness (N/rad).
    pub stiffness: Real,
    /// Way rolled over which the drift follows a change of the side force (m).
    pub relaxation: Real,
    /// Sideways way per way rolled now, along the wheel's own Z axis. The only number that steps
    /// change, to be kept with a saved state.
    pub slope: Real,
}

impl Creep {
    pub fn new(stiffness: Real, relaxation: Real) -> Result<Self> {
        if !(stiffness > 0.0 && relaxation > 0.0 && stiffness.is_finite() && relaxation.is_finite())
        {
            return Err(Error::Build(
                "creep needs a stiffness and a relaxation length above zero".into(),
            ));
        }
        Ok(Self {
            stiffness,
            relaxation,
            slope: 0.0,
        })
    }

    /// Sets the drift of the tread for the coming step from the ground's force in the last one,
    /// which took `dt`. Call it before every step.
    pub fn apply(&mut self, world: &mut RigidWorld, corner: &Corner, dt: Real) -> Result<()> {
        let missing = || Error::Build("creep needs a wheel with a tread".into());
        let tread = corner.tread.ok_or_else(missing)?;
        let turn = world.scene.body_pose(corner.wheel)?.rotation;
        let axle = turn * Vec3::Z;
        let mut impulse = 0.0;
        for pair in world.contact_pairs() {
            let sign = match pair.colliders.iter().position(|&c| c == tread) {
                Some(0) => -1.0,
                Some(_) => 1.0,
                None => continue,
            };
            for point in &pair.points {
                impulse += sign * point.force_on_b.dot(axle) * point.sample_dt;
            }
        }
        let spin = world.scene.body_velocity(corner.wheel)?.angular.dot(axle);
        let speed = spin.abs() * corner.rest.wheel.radius;
        let wanted = (-impulse / dt / self.stiffness).clamp(-STEEPEST, STEEPEST);
        self.slope += (wanted - self.slope) * (1.0 - (-speed * dt / self.relaxation).exp());
        // The surface runs against the drift of the wheel.
        let pose = world.scene.collider(tread).ok_or_else(missing)?.pose;
        let surface = pose.rotation.inverse() * (-Vec3::Z * (speed * self.slope));
        world.scene.set_collider_surface_velocity(tread, surface)
    }
}
