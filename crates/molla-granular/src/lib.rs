//! Granular media for molla: sand, soil, gravel and grain on the GPU.
//!
//! The medium is a set of material points advanced with the moving least
//! squares material point method (MLS-MPM) and affine (APIC) transfers on a
//! block-sparse background grid that stores only the 4x4x4 node blocks under
//! the particles. Each point carries an elastic deformation gradient; stress
//! follows Hencky elasticity and plastic flow is an isochoric return mapping
//! on the principal log-strains onto a Drucker-Prager cone or, as an option,
//! the Mohr-Coulomb pyramid, with a stored volume correction so separated grains
//! do not resist until they touch again.
//!
//! Boundaries are the six faces of the domain box, each a frictional wall or
//! a mirror plane, and any number of analytic [`Collider`]s, each applying
//! Coulomb friction to grid velocity and reporting the [`Wrench`] the medium
//! exerts on it.
//!
//! ```rust,ignore
//! use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, Emitter};
//!
//! let engine = molla_granular::engine()?;
//! let cfg = GranularConfig::new([-0.5, 0.0, -0.5], [0.5, 0.6, 0.5]);
//! let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand())?;
//! world.add_emitter(Emitter::new([0.0, 0.5, 0.0], [0.0, -1.0, 0.0], 0.03, 1.0));
//! for _ in 0..600 {
//!     world.step(1.0 / 60.0)?;
//! }
//! let grains = world.read_particles()?;
//! ```

pub mod body;
pub mod collider;
pub mod config;
pub mod cpu;
pub mod emitter;
pub mod erosion;
#[cfg(feature = "gpu")]
mod grid;
pub mod ground;
pub mod jet;
pub mod material;
pub mod measure;
pub mod plasticity;
pub mod sdf;
pub mod thin;
pub mod variation;
pub mod wheel;
#[cfg(feature = "gpu")]
mod world;

pub use body::{Body, BodyId};
pub use collider::{Collider, ColliderShape, HOLDING_CELLS, ThinCollider, Wrench};
pub use config::{GRID_MARGIN, GranularConfig, MAX_BLOCKS};
pub use emitter::Emitter;
pub use erosion::ErodibleSoil;
#[cfg(feature = "gpu")]
pub use grid::GridUsage;
pub use jet::{Dust, Exhaust, Gas, GasLayer, Jet, LightGrain};
pub use material::{
    GranularMaterial, Hardening, YieldSurface, drucker_prager_alpha, drucker_prager_intercept,
};
pub use sdf::{SdfGrid, SdfId};
pub use variation::Variation;
pub use wheel::{DrivenWheel, WheelReport};
#[cfg(feature = "gpu")]
pub use world::{EmitterId, GranularWorld, StepProfile, engine};

/// Index into a world's material table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MaterialId(pub u32);

/// One material point as read back from the solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub material: MaterialId,
    /// User tag given at spawn time (24 bits).
    pub tag: u32,
    /// Spawn order, stable across reordering; assigned by the world and
    /// ignored by [`GranularWorld::spawn_particles`](crate::GranularWorld::spawn_particles).
    pub id: u32,
    /// What it carries of its material's [`Variation`]. Zero lets the world draw it from the
    /// position when the grain is added.
    pub variation: u16,
}

/// What a material point has been strained by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainStrain {
    pub plastic: f32,
    /// Volume gained while the grains were apart, as a natural logarithm.
    pub gain: f32,
    /// Volume over that at rest, elastic only.
    pub volume: f32,
}

/// Largest tag; tags are stored as exact `f32` integers.
pub const MAX_TAG: u32 = (1 << 24) - 1;
