//! molla-vehicle: tyres, drivelines, tracks and terrain queries for wheeled
//! and tracked machines.
//!
//! - [`tire`]: the [`TireModel`] interface with the Magic Formula 6.1 and the
//!   analytic brush model, relaxation-length transient slip, rolling
//!   resistance, and the wheel-ground force element [`wheel_ground_wrench`].
//! - [`engine_model`]: the engine of a driveline, a torque curve, cylinders
//!   simulated from their combustion (feature `combustion`) or an electric
//!   motor with its battery (feature `electric`).
//! - [`driveline`]: engine torque curve, automatic clutch, gearbox, open,
//!   locked and limited-slip differentials, ABS and Ackermann geometry.
//! - [`real_tire`]: the patch brush, whose contact patch follows from
//!   inflation pressure and carcass stiffness.
//! - [`terrain`]: ground queries.
//! - [`soil`]: Bekker-Wong soil and the loading state of one soil column.

pub mod driveline;
pub mod engine_model;
pub mod real_tire;
pub mod shaft_line;
pub mod soil;
pub mod soil_state;
pub mod terrain;
pub mod tire;
pub mod track;

pub use driveline::{
    Abs, Clutch, Coupling, DiffNode, Differential, Driveline, DrivelineState, Engine, Gear,
    Gearbox, Hydrostatic, Output, Powershift, Pto, PtoDrive, TorqueConverter, TorqueCurve,
    WheelShaft, ackermann,
};
#[cfg(feature = "electric")]
pub use engine_model::Supplied;
pub use engine_model::{CrankDrive, EngineModel, EngineRun};
pub use shaft_line::{ShaftLine, ShaftStage, StageKind, StageState};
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
