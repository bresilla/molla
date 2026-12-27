//! A box of finely resolved air on a staggered grid.
//!
//! [`GasBox`] advances the incompressible flow equations for speeds well below that of sound.
//! Velocity is carried along with MacCormack's scheme and a limiter (Selle et al. 2008) and
//! made free of divergence by a pressure that conjugate gradients with a multigrid
//! preconditioner find (McAdams et al. 2010).
//!
//! The pressure of the last step acts on the air before it is carried along, that of the new
//! step afterwards, which keeps the scheme close to second order in time (Zehnder et al. 2018,
//! Narain et al. 2019).

mod flow;
mod grid;
mod particles;
mod poisson;
mod transport;

pub use flow::{Diagnostics, GasBox, GasConfig};
pub use grid::{Faces, Grid, Side};
pub use particles::{
    ConstantDrag, Drag, Gas, Heat, Oxidation, Particle, Particles, Slip, SphereDrag, Surface,
    Uniform, burst_time,
};
pub use poisson::{Poisson, Solve};

fn invalid(what: &str) -> molla_core::Error {
    molla_core::Error::Build(format!("gas: {what}"))
}
