//! Echo core shared by radar and sonar.
//!
//! A sensor samples its beam with ray tubes ([`beam`]), casts them through a
//! [`SurfaceQuery`] (the GPU sensor scene or a CPU rigid scene), and turns
//! every hit into a complex echo ([`scatter`]) from the surface's
//! [`EchoMaterial`], the beam gain, spreading and the absorption of the
//! [`Medium`]. Radar and sonar then form detections and images from those
//! echoes.

pub mod beam;
pub mod material;
pub mod medium;
pub mod patch;
pub mod query;
pub mod scatter;

pub use beam::{Beam, BeamGrid, BeamRay, BeamShape, PISTON_FIRST_NULL, ray_grid, ray_grid_about};
pub use material::{EchoMaterial, EchoSurfaces, MaterialClass, db_to_linear, linear_to_db};
pub use medium::{LIGHT_SPEED, Medium};
#[cfg(feature = "gpu")]
pub use query::SceneSurfaces;
pub use query::{BodyMotion, SurfaceHit, SurfaceQuery};
pub use rustfft::num_complex::Complex64;
pub use scatter::{Echo, EchoSetup, trace, trace_many};

/// Kind of wave a sensor sends, which picks the material properties that apply.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Wave {
    Radio,
    /// Sound in a medium of characteristic impedance `impedance` (Pa s / m).
    Sound {
        impedance: Real,
    },
}

use molla_math::Real;
