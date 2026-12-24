//! Differentiable simulation for molla.
//!
//! [`Differentiable`] is the one contract every adjoint implements: the
//! solver's own forward step plus a vector-Jacobian product over
//! `Model` / `State` / `Control`. [`gradcheck`] checks any of them against
//! finite differences of the same solver object, and [`trajopt`] runs iLQR on
//! the adjoint's step Jacobians.

pub use molla_math as math;

pub mod diff_arm;
pub mod differentiable;
pub mod featherstone_adjoint;
pub mod gradcheck;
pub mod mpm_adjoint;
pub mod mpm_cpu_diff;
pub mod semi_implicit;
pub mod stam_diff;
pub mod tape;
pub mod trajopt;
pub mod xpbd_adjoint;

pub use diff_arm::DiffArm;
pub use differentiable::{
    ControlField, ControlGrad, Differentiable, Linearization, ModelField, ModelGrad, Rollout,
    StateField, StateGrad, StepGrads, TrajectoryGrads, backward, clone_control, final_seeds,
    pack_control, pack_state, rollout, unpack_control, unpack_state,
};
pub use featherstone_adjoint::{
    AutogradError, FeatherstoneRevoluteChain, FeatherstoneStepTrace, FeatherstoneTrace,
    JacobianScratch, JacobianStrategy, JointKind, JointProjection, RevoluteLink,
    SmoothGroundContact, TrajectoryGradients, record_featherstone_step,
};
pub use gradcheck::{GradCheckConfig, GradCheckReport, Input, check_rollout};
pub use mpm_adjoint::{StateAdjoint, centroid_loss_and_grad, forward_backward_e_centroid_loss};
pub use semi_implicit::SemiImplicitRecord;
pub use tape::{Tape, TapeCheckpoint, TapeId, TapeOp};
pub use xpbd_adjoint::{
    DistanceConstraintAdjoint, distance_chain_grad_initial_pos, distance_chain_grad_stiffness,
    smooth_plane_contact_step_with_grad, xpbd_distance_step_with_grad,
};
