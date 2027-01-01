//! Oriented elastic fiber volumes, progressive bonds, transactional cuts, and rigid-body
//! coupling: fibers pin to and collide with bodies owned by another solver ([`step_coupled`]).
//!
//! Strands are the rod model: each fiber is a rigid convex cell with mass, inertia and
//! orientation, and each bond carries stretch, shear, bend and twist with force limits,
//! damage and cuts. Rope bridges, plank chains, branches, tethers and cables that must
//! twist, break or carry bodies belong here.
//!
//! The VBD cable (`ModelBuilder::add_cable` with the `vbd` solver) is a particle rope:
//! point masses with stretch and bending only, solved together with VBD cloth and soft
//! bodies. Use it for ropes that drape on or tie into cloth and soft bodies, and for
//! large counts of thin ropes where twist and fracture do not matter.

mod bundle;
mod contact;
mod coupled;
mod cpu;
mod explicit;
#[cfg(feature = "gpu")]
mod gpu;
mod model;
mod patch;
mod rigid;
mod saved;
mod splinter;
mod topology;
mod weave;

pub use bundle::{BundleDesc, FiberBundle};
pub use coupled::CoupledConfig;
pub use cpu::{ConstraintRow, Losses, PointGrab, StepConfig, StepReport, bond_rows, step_cpu};
pub use explicit::{CellLoad, ExplicitConfig, ExplicitStrands, Relaxation, Strength, Yielding};
#[cfg(feature = "gpu")]
pub use gpu::{
    CoupledDiagnostics, ExplicitState, GpuExplicitStrands, GpuStrandLimits, GpuStrands,
};
pub use model::{Bond, BondMaterial, Fiber, Pin, StrandModel};
pub use patch::BondPatch;
pub use rigid::{
    BodyFeedback, BodyPin, CoupledReport, PinLoad, ProxyCollider, ProxyShape, RigidCoupling,
    RigidProxy, step_coupled, step_coupled_exact,
};
pub use splinter::{SplinterReport, SplinterTransaction};
pub use topology::{CutReport, CutTransaction};
pub use weave::{Grain, StrandPoint, Weave, WeaveDesc};

use molla_core::Error;

fn invalid(message: &str) -> Error {
    Error::Solver(format!("strands: {message}"))
}
