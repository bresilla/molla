//! Stages of the great chain reaction. Each has its own file and is set off only by the one before.

pub mod bench;
pub mod clockwork;
pub mod table_chain;
pub mod watch;
pub mod worm_cam;

use crate::harness::prelude::*;
use crate::harness::rigid::{Part, Solid};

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
