//! molla-terrain: the ground under wheels, tracks and tools.
//!
//! - [`query`]: the [`Terrain`] interface a wheel asks for height, normal and
//!   friction, with flat, height field, triangle mesh and distance field ground.
//! - [`soil`]: Bekker-Wong soil and the loading state of one soil column.
//! - [`soil_state`]: which tiles of a large soil area are kept in memory.

pub mod query;
pub mod soil;
pub mod soil_state;

pub use query::{
    FlatTerrain, HeightfieldTerrain, SdfTerrain, SdfTerrainPrimitive, Terrain,
    TriangleMeshContactPatch, TriangleMeshTerrain, TriangleMeshTriangleBounds,
};
pub use soil_state::{
    SoilMaterialId, SoilParticleId, SoilRegionId, SoilRegionRequest, SoilResidencyLimits,
    SoilResidencyPlan, SoilStateError, SoilTileClaims, SoilTileCoord, SoilTileLayout,
    SoilTileResidency,
};
