//! Stages of the great chain reaction, each with its own tests.

pub mod engine;
pub mod fan;
pub mod flag;
pub mod hoist;
pub mod lamp;
pub mod links;
pub mod ribbon;
pub mod sail_car;
#[cfg(test)]
mod ramp;
#[cfg(test)]
mod spark_run;

use crate::harness::prelude::*;
use molla_solvers::coupling::add_wrench;

/// Loads that a stage puts on bodies for one step.
#[derive(Default)]
pub struct Loads(Vec<(BodyHandle, Vec3, Vec3)>);

impl Loads {
    pub fn put(
        &mut self,
        world: &mut RigidWorld,
        body: BodyHandle,
        force: Vec3,
        torque: Vec3,
    ) -> Result<()> {
        add_wrench(world, body, force, torque)?;
        self.0.push((body, force, torque));
        Ok(())
    }

    pub fn take_off(&mut self, world: &mut RigidWorld) -> Result<()> {
        for (body, force, torque) in self.0.drain(..) {
            add_wrench(world, body, -force, -torque)?;
        }
        Ok(())
    }
}

/// A free value of a stage. Tests make one of them at a time larger or smaller.
#[cfg(not(test))]
pub fn tried(_name: &'static str, value: f64) -> f64 {
    value
}

#[cfg(test)]
pub use varied::{tried, vary};

#[cfg(test)]
mod varied;

/// Triangles of a strip whose points alternate between its two edges, all turned the same way.
pub fn strip(points: usize) -> Vec<[usize; 3]> {
    (0..points - 2)
        .map(|i| {
            if i % 2 == 0 {
                [i, i + 1, i + 2]
            } else {
                [i + 1, i, i + 2]
            }
        })
        .collect()
}
