//! Patch brush tyre: inflation pressure and carcass stiffness set the contact
//! patch, and each tread cell is a bristle with static and sliding friction.

mod internal;

mod surface_material;
pub use surface_material::SurfaceMaterial;
mod params;
pub use params::RealTireParams;
mod envelope;
pub use envelope::LoadedTireEnvelope;
mod wheel;
pub use wheel::{RealWheelOrientation, RealWheelState};
mod bristle;
pub use bristle::{TireBrushState, TreadBristle, TreadBristleOutput, TreadBristleParams};
mod brush;
pub(crate) use brush::{
    brush_bristle_profile, brush_load_sensitivity, brush_pressure_patch_gain,
    brush_pressure_stiffness_factor, sanitize_brush_params, smooth_combined_brush_force,
};
mod contact;
pub use contact::{RealTireContact, TireContactCell};
mod patch;
#[cfg(test)]
pub(crate) use patch::contact_at_load;
pub use patch::{
    evaluate_brush_tire, evaluate_brush_tire_oriented, evaluate_planar_brush_tire_persistent,
    solve_loaded_tire_hub_height,
};

#[cfg(test)]
mod width_tests;

#[cfg(test)]
mod dispatch_tests;
