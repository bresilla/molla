//! One wind field that every solver samples at a position and a time.
//!
//! A [`Wind`] is either uniform or built from a [`WindSpec`]: a mean wind that grows with the
//! logarithm of the height, turbulence, and single [`Gust`]s. Turbulence and gusts travel with
//! the wind, so a gust reaches what stands upwind first.
//!
//! Turbulence is a sum of plane waves drawn from Mann's spectral tensor (1994). Every wave has
//! no divergence, and a flow without rotation, which fades with the height, takes away its part
//! through the ground (Hunt and Graham 1978). Far above the ground the sum has the strength,
//! the spectrum and the correlation in space of the tensor on average over seeds. A single seed
//! does not: with 128 waves the variance over a long time of one seed differs from the average
//! by 8 % along the wind and 17 % across it (one standard deviation), with 256 waves by 3 % and
//! 7 %.
//!
//! [`Wind::gpu`] packs the field for the function `wind_at` of [`WGSL`], which uses the same
//! formulas in `f32`.

mod field;
mod gpu;
mod gust;
mod mann;
pub mod propeller;
pub mod rotor;
mod wave;

pub use field::{Wind, WindSpec};
pub use gpu::{GpuWind, WGSL};
pub use gust::{Gust, GustShape};
pub use mann::covariance;

/// Most waves of a field.
pub const MAX_WAVES: usize = 256;
/// Most single gusts of a field.
pub const MAX_GUSTS: usize = 4;
