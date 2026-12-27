//! Energy balance of the drive: what the motors put in, and where it went.

use crate::harness::prelude::*;
use crate::vehicles::rover::machine::Rover;
use std::collections::BTreeMap;

#[derive(Default)]
pub struct Ledger {
    /// Velocities of the moving bodies before the step.
    before: BTreeMap<BodyHandle, SpatialVector>,
    start: f64,
    /// Energy lost by sliding and pressing at the contacts, and in the hinge of the see-saw (J).
    pub contact: f64,
    pub hinge: f64,
    /// Sliding speed of each tread over what it touched in the last step, mean by load (m/s).
    pub slip: [f64; 4],
}

/// Energy in the motion, the height and the springs of `bodies` and `rover`.
fn stored(world: &RigidWorld, bodies: &[BodyHandle], rover: &Rover) -> Result<f64> {
    let springs: f64 = rover.readings.iter().map(|r| r.stored).sum();
    Ok(rigid::energy(world, bodies)? + springs)
}

impl Ledger {
    pub fn begin(world: &RigidWorld, bodies: &[BodyHandle], rover: &Rover) -> Result<Self> {
        Ok(Self {
            start: stored(world, bodies, rover)?,
            ..Default::default()
        })
    }

    pub fn before(&mut self, world: &RigidWorld, bodies: &[BodyHandle]) -> Result<()> {
        for &b in bodies {
            self.before.insert(b, world.scene.body_velocity(b)?);
        }
        Ok(())
    }

    /// Adds the work of the contact forces of the last step at the mean velocities over it.
    pub fn after(&mut self, world: &RigidWorld, rover: &Rover) -> Result<()> {
        let mut sums = [[0.0; 2]; 4];
        for pair in world.contact_pairs() {
            let wheel = (0..4).find(|k| pair.bodies.contains(&Some(rover.wheel(*k))));
            for contact in &pair.points {
                let mut slip = Vec3::ZERO;
                for (body, sign) in pair.bodies.iter().zip([-1.0, 1.0]) {
                    let Some(body) = body else { continue };
                    let Some(old) = self.before.get(body) else {
                        continue;
                    };
                    let new = world.scene.body_velocity(*body)?;
                    let arm = contact.point - world.scene.body_world_com(*body)?;
                    let mean = (old.linear + new.linear) * 0.5;
                    let turn = (old.angular + new.angular) * 0.5;
                    slip += (mean + turn.cross(arm)) * sign;
                }
                self.contact -= contact.force_on_b.dot(slip) * contact.sample_dt;
                if let Some(k) = wheel {
                    let across = slip - contact.normal * slip.dot(contact.normal);
                    sums[k][0] += contact.normal_impulse * across.length();
                    sums[k][1] += contact.normal_impulse;
                }
            }
        }
        self.slip = sums.map(|[sum, load]| if load > 0.0 { sum / load } else { 0.0 });
        Ok(())
    }

    /// Energy that is missing (positive) or came from nowhere (negative), as a share of the
    /// work of the motors.
    pub fn stray(&self, world: &RigidWorld, bodies: &[BodyHandle], rover: &Rover) -> Result<f64> {
        let work: f64 = rover.work.iter().sum();
        let lost: f64 = rover.readings.iter().map(|r| r.lost).sum();
        let gained = stored(world, bodies, rover)? - self.start;
        Ok((work - gained - lost - self.contact - self.hinge) / work.max(1.0))
    }
}
