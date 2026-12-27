//! molla-electric: batteries.
//!
//! - [`table`]: curves over one variable with their exact integral.
//! - [`cell`]: one battery cell as an equivalent circuit with heat.
//! - [`battery`]: a pack of cells in series and parallel that each differ a little.
//!
//! Units are SI: charge in C, temperature in K. Currents and powers are positive when the
//! battery gives energy and negative when it takes energy.

pub mod battery;
pub mod cell;
pub mod table;

pub use battery::{Battery, BatteryState, BatteryStep, BatteryTally, Cooling, Demand, Limits, Mark};
pub use cell::{Cell, CellState, Lag};
pub use table::Table;
