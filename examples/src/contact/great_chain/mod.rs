//! Stages of the great chain reaction. Each has its own file and is set off only by the one before.

pub mod bench;
pub mod clockwork;
pub mod fan;
pub mod lamp;
pub mod look;
pub mod ribbon;
pub mod sail_car;
pub mod switch;
#[cfg(test)]
mod switch_run;
pub mod table_chain;
pub mod worm_cam;

use crate::harness::prelude::*;
use crate::harness::rigid::{Part, Solid};
use molla_solvers::coupling::add_wrench;

/// Densities of the parts (kg/m^3).
const ALUMINIUM: f64 = 2700.0;
const STEEL: f64 = 7850.0;

/// Part of a body with the mass of its material.
fn made(pose: Transform, solid: Solid, density: f64) -> Part {
    Part {
        pose,
        solid,
        mass: density * solid.volume(),
    }
}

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

/// Deepest overlap of two colliders at the start, m, and their bodies, from a step of a
/// microsecond. Pairs of fixed bodies and pairs that the solver leaves out are not seen.
#[cfg(test)]
pub fn overlap(world: &mut RigidWorld) -> Result<(f64, [Option<BodyHandle>; 2])> {
    world.step(1e-6)?;
    let mut worst = (0.0, [None; 2]);
    for pair in world.contact_pairs() {
        for point in &pair.points {
            if point.penetration > worst.0 {
                worst = (point.penetration, pair.bodies);
            }
        }
    }
    Ok(worst)
}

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
