//! molla-combustion: combustion engines resolved over the shaft angle.
//!
//! - [`gas`]: air, fuel vapour and burnt gas with temperature-dependent heat
//!   capacities and dissociation, and the contents of one gas volume.
//! - [`molecule`]: enthalpy and Gibbs energy of single molecules.
//! - [`flow`]: compressible flow through an orifice, poppet valves and ports.
//! - [`duct`]: waves of gas in a pipe.
//! - [`burn`]: Wiebe burning from a spark, and injection, ignition delay and
//!   two-phase burning of a diesel spray.
//! - [`wall`]: heat transfer to the chamber walls and engine friction.
//! - [`mechanism`]: pistons in any arrangement on one crankshaft, and the
//!   rotary piston: chamber volumes, inertia and unbalanced loads.
//! - [`engine`]: [`CombustionEngine`], which joins them for any number of
//!   chambers and keeps the balance of mass and energy.
//! - [`layouts`]: common cylinder layouts as data.
//! - [`presets`]: complete petrol, diesel and rotary engines from a mechanism.
//!
//! Units are SI. Chamber angles are shaft angles in radians, centred on the
//! firing top dead centre at zero. A four-stroke piston runs from -2π to 2π:
//! intake, compression, expansion and exhaust follow each other in quarters.
//! A rotary chamber does the same from -3π to 3π.

pub mod burn;
pub mod dissociation;
pub mod duct;
pub mod engine;
pub mod flow;
pub mod gas;
pub mod layouts;
pub mod mechanism;
pub mod molecule;
pub mod presets;
pub mod wall;

pub use burn::{Diesel, DieselBurn, Spark, SparkTiming, Wiebe};
pub use duct::{Duct, Waves};
pub use engine::{
    Ambient, Chamber, Charge, CombustionEngine, Controls, EngineState, Manifolds, Operating,
    ShaftStep, Tally, Throttle, Volume,
};
pub use flow::{Opening, Passage, orifice};
pub use gas::{Contents, Gas, Species};
pub use mechanism::{
    BigEnd, CrankCylinder, Crankshaft, Linkage, Mechanism, MovingMasses, Rotary, Shake, Slider,
};
pub use molecule::Molecule;
pub use wall::{Friction, HeatTransfer, Wall};
