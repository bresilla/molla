//! Solver and dynamics utilities for molla.
//!
//! This crate owns solver functionality that is independent of the public
//! facade. The first extracted slice contains rigid-body dynamics helpers that
//! depend only on the core/math/sim data crates.

pub use molla_actuators as actuators;
#[cfg(feature = "gpu")]
pub use molla_compute as compute;
pub use molla_core as core;
pub use molla_geometry as geometry;
#[cfg(feature = "gpu")]
pub use molla_kernels as kernels;
pub use molla_math as math;
pub use molla_sim as sim;
pub use molla_storage as storage;

mod articulated_response;
pub mod airflow;
pub mod analysis;
pub mod arm_control;
pub mod attachments;
pub mod barrier_contact;
pub mod barrier_solver;
mod body_wrenches;
mod cone_constraints;
mod constraint_allocation;
#[cfg(feature = "gpu")]
pub mod constraint_rows_gpu;
mod contact_friction;
pub mod coupling;
#[cfg(feature = "gpu")]
pub mod contact_islands_gpu;
pub mod convex_constraints;
#[cfg(feature = "gpu")]
pub mod convex_island_gpu;
#[cfg(feature = "gpu")]
pub mod contact_publication_gpu;
#[cfg(feature = "gpu")]
mod contact_reaction_gpu;
#[cfg(feature = "gpu")]
pub mod contact_response_gpu;
#[cfg(feature = "gpu")]
pub mod coulomb_disk_gpu;
pub mod coupled_constraints;
pub mod crba;
pub mod devices;
mod distance_constraints;
#[cfg(feature = "gpu")]
mod distance_gpu;
mod drive_response;
mod featherstone;
pub mod fem_rigid;
#[cfg(feature = "gpu")]
pub mod fem_rigid_gpu;
#[cfg(feature = "gpu")]
pub mod generalized_prediction_gpu;
#[cfg(feature = "gpu")]
pub mod granular_coupling;
pub mod ik;
pub mod ik_batch;
pub mod impact_constraints;
#[cfg(feature = "gpu")]
pub mod impact_constraints_gpu;
#[cfg(feature = "gpu")]
pub mod impact_episodes_gpu;
#[cfg(feature = "gpu")]
pub mod impact_merge_gpu;
pub mod jacobian;
mod joint_angles;
mod joint_compliance;
mod joint_drives;
mod joint_limits;
mod joint_mass;
mod joint_reactions;
mod kinematic_motion;
mod loop_forces;
#[cfg(feature = "gpu")]
mod loop_forces_gpu;
mod mixed_constraints;
#[cfg(feature = "gpu")]
pub mod native_prediction_gpu;
#[cfg(feature = "gpu")]
pub mod normal_contact_gpu;
pub mod penalty_contact;
pub mod pressure_tire;
#[cfg(feature = "gpu")]
mod reaction_gpu;
#[cfg(feature = "gpu")]
mod rigid_contact_activation_gpu;
mod rigid_impact;
pub mod rigid_impulse;
pub mod rigid_islands;
mod rigid_loop_constraints;
mod rigid_momentum;
pub mod rigid_world;
pub mod rl_arm_env;
pub mod rnea;
pub mod semi_implicit;
pub mod soft_rigid_contact;
pub mod soil;
pub mod strands;
#[cfg(feature = "gpu")]
pub mod sph;
pub mod sph_diff;
pub mod sph_oracle;
pub mod sph_scene;
#[cfg(feature = "gpu")]
pub mod tire_gpu;
pub mod track_forces;
pub mod tracked;
#[cfg(all(test, feature = "gpu"))]
mod tractor_fixture;
mod vbd;
pub mod vbd_soft_contact;
pub mod vehicle;
pub mod wheel_forces;
pub mod world_reset;
mod xpbd;

#[cfg(feature = "gpu")]
pub use arm_control::GpuGravityComp;
pub use arm_control::{
    ArmController, ArmPdConfig, apply_gravity_compensation,
    apply_gravity_compensation_articulation, coriolis_gravity_torques,
    gravity_compensation_torques,
};
pub use barrier_solver::BarrierSolver;
pub use convex_constraints::{ConvexConstraintSolver, ConvexSolverConfig};
pub use crba::{mass_matrix, response_mass_matrix};
pub use featherstone::{FeatherstoneSolver, JointEffort};
pub use ik::{
    BatchIkConfig, BatchIkSolver, CompiledChain, IkConfig, IkObjective, IkResult, IkSolver,
    IkSphereObstacle, IkTarget, halton, halton_seeds, ik_solver_health,
};
pub use jacobian::jacobian;
pub use world_reset::{WorldResetter, reset_worlds_cpu};
pub use loop_forces::LoopReaction;
pub use math::robust_loss::RobustLoss;
pub use rl_arm_env::{ArmActionMode, ArmEnvConfig, ArmStepOutput, VectorizedArmEnv};
pub use rnea::{bias_torques, gravity_torques, inverse_dynamics};
pub use semi_implicit::SemiImplicitSolver;
#[cfg(feature = "gpu")]
pub use sph::{SphConfig, SphRigidBody, SphSimulation, box_tank_walls};
pub use sph_oracle::{SphFsiOracle, SphOracle, SphOracleBody};
pub use vbd::{VbdMode, VbdSolver};
pub use vbd_soft_contact::{
    EeContact, SoftContact, VtContact, gather_ee_contacts, gather_soft_contacts,
    gather_vt_contacts, project_soft_contacts,
};
pub use xpbd::XpbdSolver;

pub mod actuator_constants;
pub mod passive;
pub mod tendon_forces;
pub use actuator_constants::{
    LengthRangeMode, LengthRangeOptions, actuator_acc0, actuator_length_range,
    compile_actuator_constants, set_actuator_constants,
};
pub use passive::{apply_passive_forces_cpu, ellipsoid_fluid, inertia_box_fluid, passive_forces};
pub use tendon_forces::{apply_tendon_forces_cpu, tendon_forces, tendon_passive_force};

use molla_core::Result;
use molla_math::Real;
use molla_sim::{Contacts, Control, Model, State};

fn require_no_elastic_elements(model: &Model) -> Result<()> {
    if model.elastic_elements().is_empty() {
        Ok(())
    } else {
        Err(molla_core::Error::Solver(
            "this solver does not implement Model elastic elements; use BarrierSolver".into(),
        ))
    }
}

/// Common interface for every time-integration scheme.
///
/// A solver advances a [`State`] by one timestep `dt`, possibly using the
/// current [`Control`] inputs and [`Contacts`] from the collision pipeline.
pub trait Solver: Send + Sync {
    /// Advance `state_in` by `dt` and write the result into `state_out`.
    ///
    /// `state_in` and `state_out` must be distinct buffers — solvers may
    /// hold borrows of both for the duration of the call.
    fn step(
        &mut self,
        model: &Model,
        state_in: &State,
        control: &Control,
        contacts: &Contacts,
        dt: Real,
        state_out: &mut State,
    ) -> Result<()>;
}
