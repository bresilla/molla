//! molla-electric: batteries, inverters and electric motors.
//!
//! - [`table`]: curves over one variable with their exact integral.
//! - [`cell`]: one battery cell as an equivalent circuit with heat.
//! - [`battery`]: a pack of cells in series and parallel that each differ a little.
//! - [`flux`]: currents of a motor as the gradient of its field energy.
//! - [`motor`]: a synchronous motor with magnets, its losses, and the flux for a torque.
//! - [`inverter`]: losses and pulse patterns of the switches between battery and motor.
//! - [`bridge`]: the motor behind real pulses of voltage.
//! - [`gap`]: the magnetic field between rotor and stator, slot by slot.
//! - [`machine`]: inverter and motor without a battery, as motor or generator.
//! - [`line`]: one battery that sources and machines share.
//! - [`drive`]: [`ElectricDrive`], which joins them and keeps the balance of energy.
//! - [`saved`]: saving and restoring the states of all of them.
//!
//! Units are SI: charge in C, temperature in K. Currents and powers are positive when the
//! battery gives energy and negative when it takes energy.

pub mod battery;
pub mod bridge;
pub mod cell;
pub mod drive;
pub mod flux;
pub mod gap;
pub mod inverter;
pub mod line;
pub mod machine;
pub mod motor;
pub mod saved;
pub mod table;

pub use battery::{
    Battery, BatteryState, BatteryStep, BatteryTally, Cooling, Demand, Limits, Mark,
};
pub use cell::{Cell, CellState, Lag};
pub use drive::{BrakeSplit, DriveState, DriveStep, DriveTally, ElectricDrive};
pub use flux::FluxMap;
pub use inverter::Inverter;
pub use line::{Line, LineState, LineStep, LineTally};
pub use machine::{Machine, MachineState, MachineStep, Supply};
pub use motor::{Aim, Iron, Motor, MotorHeat};
pub use table::Table;
