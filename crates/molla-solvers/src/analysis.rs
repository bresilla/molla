//! Analysis queries for controllers: point, body and site Jacobians and their
//! time derivatives (MuJoCo `mj_jac*`, `mj_jacDot`), the joint-space mass matrix
//! (`mj_fullM`), bias forces (`mj_rne`), inverse dynamics (`mj_inverse`),
//! coordinate integration (`mj_integratePos`, `mj_differentiatePos`) and batched
//! access to matching articulations (Newton `ArticulationView`).
//!
//! Joint-space results use model dof order over every articulation. A body without
//! a joint moves with its own world dofs, which lie outside joint space. Queries read
//! host buffers, and `state.body_q` must match `state.joint_q` (run `eval_fk`).

mod coords;
mod dynamics;
mod jacobians;
mod view;

pub use coords::{differentiate_coords, integrate_coords};
pub(crate) use dynamics::articulations;
pub use dynamics::{InverseDynamics, bias_forces, full_mass_matrix, inverse};
pub use jacobians::{
    Jacobian, body_com_jacobian, body_jacobian, point_jacobian, point_jacobian_dot, site_jacobian,
    site_jacobian_dot,
};
pub use view::{ArticulationView, ViewRow};
