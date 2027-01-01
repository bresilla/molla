//! Ground that is grains only where something disturbs it.
//!
//! Ground is cut into square tiles over its full depth. A tile near a tool is
//! material points in the solver; a tile at rest is packed away and acts as a
//! solid whose grid nodes stand still.

pub mod given;
pub mod grain;
pub mod held;
pub mod living;
#[cfg(feature = "gpu")]
pub mod living_world;
pub mod load;
pub mod store;
pub mod surface;
pub mod worked;

pub use given::weight_stress;
pub use grain::{Grain, KeptGrain, KeptScale, stress_of_stretch, stretch_of_stress};
pub use held::HeldGround;
pub use living::{
    Activity, BLOCK, Disturber, GrainHost, GroundCounts, Living, LivingConfig, Look, Owners, Unrest,
};
#[cfg(feature = "gpu")]
pub use living_world::LivingGround;
pub use load::{line_load_radius, load_radius};
pub use store::{KeptTile, TileKey, TileStore};
pub use surface::{GivenGround, GivenSurface, GroundLayer};
pub use worked::{FAST_SHARE, Freeze, Worked, WorkedConfig, WorkedCounts};
