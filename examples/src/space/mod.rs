//! Space: free-floating craft, landers in weak gravity, zero-g docking and a two-stage launch vehicle.

pub mod asteroid_bounce;
mod craft;
pub mod debris_net;
pub mod moon_landing;
pub mod planetary_lander;
pub mod satellite_catch;
pub mod solar_array;
pub mod space_docking;
pub mod starship;
pub mod wave_spiral;
pub mod wing_flower;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&planetary_lander::SPEC),
    Entry::Scene(&solar_array::SPEC),
    Entry::Scene(&satellite_catch::SPEC),
    Entry::Scene(&debris_net::SPEC),
    Entry::Scene(&asteroid_bounce::SPEC),
    Entry::Scene(&wave_spiral::SPEC),
    Entry::Scene(&wing_flower::SPEC),
    Entry::Scene(&moon_landing::SPEC),
    Entry::App(&space_docking::APP),
    Entry::App(&starship::APP),
];
