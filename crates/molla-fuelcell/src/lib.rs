//! molla-fuelcell: electric power from hydrogen and air.
//!
//! - [`membrane`]: water content, conductivity, drag and diffusion of water in a proton-conducting
//!   membrane, resolved through its thickness.
//! - [`cell`]: one cell, resolved along its gas channels: voltage and losses, gas used up, water
//!   and heat.
//! - [`stack`]: many equal cells with compressor, hydrogen loop, cooling and voltage converter.
//! - [`split`]: share of a load between a stack and a battery.
//! - [`tank`]: hydrogen as a real gas at up to 700 bar in a vessel with a warm wall.
//! - [`presets`]: complete cells, stacks and tanks of ordinary proportions.
//!
//! Units are SI: A, V, mol, Pa, K. Current densities are in A/m² of cell area. Enthalpies include
//! those of formation; hydrogen, oxygen, nitrogen and steam follow the polynomials of
//! [`molla_combustion::molecule`].

pub mod cell;
pub mod membrane;
pub mod presets;
pub mod split;
pub mod stack;
pub mod tank;

pub use cell::{
    Cell, CellState, CellStep, CellTally, Electrode, Feed, Load, Losses, Porous, reversible,
};
pub use membrane::Membrane;
pub use split::{Shares, Split, SplitState};
pub use stack::{Air, Compressor, Converter, Cooling, FuelLoop, Stack, StackState, StackTally};
pub use tank::{Tank, TankState};

use molla_combustion::molecule::{H2, H2O, O2};
use molla_math::Real;

/// Charge of a mole of electrons, C/mol.
pub const FARADAY: Real = 96_485.332_12;

/// Lower heating value of hydrogen, J/mol: its reaction with oxygen to steam at 298.15 K.
pub fn heating_value() -> Real {
    let t = molla_combustion::gas::REFERENCE;
    H2.enthalpy(t) + 0.5 * O2.enthalpy(t) - H2O.enthalpy(t)
}

/// Pressure of water vapour in contact with liquid water, Pa.
pub fn saturation(t: Real) -> Real {
    (23.1963 - 3816.44 / (t - 46.13)).exp()
}

/// Molar enthalpy of liquid water with that of formation, J/mol.
pub fn liquid_enthalpy(t: Real) -> Real {
    -285_830.0 + 75.3 * (t - molla_combustion::gas::REFERENCE)
}
