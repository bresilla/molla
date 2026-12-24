//! molla-vehicle: tyres, drivelines, tracks and terrain queries for wheeled
//! and tracked machines.
//!
//! - [`tire`]: the [`TireModel`] interface with the Magic Formula 6.1 and the
//!   analytic brush model, relaxation-length transient slip, rolling
//!   resistance, and the wheel-ground force element [`wheel_ground_wrench`].
//! - [`driveline`]: engine torque curve, automatic clutch, gearbox, open,
//!   locked and limited-slip differentials, ABS and Ackermann geometry.
//! - [`real_tire`]: the patch brush, whose contact patch follows from
//!   inflation pressure and carcass stiffness.
//! - [`terrain`]: ground queries; [`deformable`] and [`granular`] are soft
//!   grounds that implement them.

pub mod deformable;
pub mod driveline;
pub mod granular;
pub mod real_tire;
pub mod soil_state;
pub mod terrain;
pub mod tire;
pub mod track;

#[cfg(test)]
mod test_wheel;

pub use deformable::{DeformableTerrain, TireSoilFeedback};
pub use driveline::{
    Abs, Clutch, DiffNode, Differential, Driveline, DrivelineState, Engine, Gear, Gearbox, Output,
    TorqueCurve, WheelShaft, ackermann,
};
pub use granular::{GrainObstacle, GranularBed, TireDemFeedback};
pub use soil_state::{
    SoilMaterialId, SoilParticleId, SoilRegionId, SoilRegionRequest, SoilResidencyLimits,
    SoilResidencyPlan, SoilStateError, SoilTileClaims, SoilTileCoord, SoilTileLayout,
    SoilTileResidency,
};
pub use terrain::{
    FlatTerrain, HeightfieldTerrain, SdfTerrain, SdfTerrainPrimitive, Terrain,
    TriangleMeshContactPatch, TriangleMeshTerrain, TriangleMeshTriangleBounds,
};
pub use tire::{
    BrushTire, MagicFormula, MfCoefficients, TireCompliance, TireForces, TireModel, TireOutput,
    TireParams, TireSlip, TireTransient, WheelContact, wheel_ground_wrench,
};
