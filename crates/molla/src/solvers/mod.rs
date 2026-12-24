//! Time-integration solvers.
//!
//! Every solver implements the [`Solver`] trait so callers can swap
//! integrators without rewiring the host loop. Available backends:
//!
//! - [`SemiImplicitSolver`] — explicit symplectic Euler for free
//!   rigid bodies (CPU + GPU).
//! - [`XpbdSolver`] — extended-PBD rigid + cloth + particles
//!   (CPU + GPU; substepping + iterations are configurable).
//! - [`FeatherstoneSolver`] — articulated-body algorithm for
//!   reduced-coordinate articulations (CPU + GPU; multi-DOF joints
//!   via Stage 17.1).
//! - [`VbdSolver`] — vertex block descent for soft bodies +
//!   tetrahedral solids (CPU + GPU; AVBD hard mode).
//!
//! Standalone primitives (not full integrators) include the
//! [`crba::mass_matrix`] CRBA, the recursive Newton-Euler
//! [`rnea::inverse_dynamics`], the geometric [`jacobian::jacobian`],
//! and the differentiable [`ik::IkSolver`].

mod barrier;
pub mod crba;
mod featherstone;
pub mod ik;
pub mod jacobian;
pub mod rnea;
mod semi_implicit;
mod vbd;
pub mod vbd_soft_contact;
mod xpbd;

pub use crate::math::robust_loss::RobustLoss;
pub use crba::mass_matrix;
pub use featherstone::{FeatherstoneSolver, Integrator};
pub use ik::{
    BatchIkConfig, BatchIkSolver, CompiledChain, IkConfig, IkObjective, IkResult, IkSolver,
    IkSphereObstacle, IkTarget, halton, halton_seeds, ik_solver_health,
};
pub use jacobian::jacobian;
#[cfg(feature = "gpu")]
pub use molla_solvers::GpuGravityComp;
pub use molla_solvers::{
    ArmActionMode, ArmController, ArmEnvConfig, ArmPdConfig, ArmStepOutput, VectorizedArmEnv,
    WorldResetter, apply_gravity_compensation, apply_gravity_compensation_articulation,
    arm_control, bias_torques, coriolis_gravity_torques, gravity_compensation_torques,
    gravity_torques, reset_worlds_cpu, rl_arm_env,
};
pub use molla_solvers::Solver;
pub use molla_solvers::airflow;
pub use molla_solvers::attachments;
pub use molla_solvers::devices;
pub use molla_solvers::strands;
pub use molla_solvers::{rigid_world, track_forces};
#[cfg(feature = "gpu")]
pub use molla_solvers::{
    soil_candidates_gpu, soil_contact_geometry_gpu, soil_contact_projection_gpu,
    soil_floor_projection_gpu, soil_normal_projection_gpu, soil_tractor,
};
// Stage F1-F5 — the GPU WCSPH solver lives in `molla-solvers`; re-export
// it through the umbrella crate so the viewer (which only depends on
// `molla`) can drive a real SPH scene.
pub use barrier::{
    AffineBody, BarrierObstacle, BarrierParams, BarrierShell, BarrierSolver, BarrierSpring,
    BarrierStepStats, BarrierTet,
};
#[cfg(feature = "gpu")]
pub use molla_solvers::{SphConfig, SphSimulation, box_tank_walls};
pub use rnea::inverse_dynamics;
pub use semi_implicit::SemiImplicitSolver;
pub use vbd::{VbdMode, VbdSolver};
pub use vbd_soft_contact::{
    EeContact, SoftContact, VtContact, gather_ee_contacts, gather_soft_contacts,
    gather_vt_contacts, project_soft_contacts,
};
pub use xpbd::XpbdSolver;
