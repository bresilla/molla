//! Convex soft-constraint dynamics in the style of MuJoCo: every contact,
//! limit and equality is a row of one convex problem over joint accelerations,
//! solved by Newton, conjugate gradient or projected Gauss-Seidel.

mod dual;
mod hessian;
mod multibody;
mod primal;
mod proximal;
mod rows;
mod stepper;
mod tree;

pub use primal::{ConstraintSolution, ConvexSolveStats, solve_constraints};
pub(crate) use primal::{Scratch, solve_with_scratch};
pub use proximal::ExactSolveStats;
pub(crate) use proximal::solve_exact;
pub use rows::{ConstraintKind, ConstraintRows};
pub use stepper::ConvexConstraintSolver;
pub use tree::{TreeMass, TreeWork};

use molla_math::Real;
use molla_sim::{SolImp, SolRef};

/// Algorithm of the constraint solve.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ConstraintSolverKind {
    /// Projected Gauss-Seidel on the dual.
    Pgs,
    /// Preconditioned nonlinear conjugate gradient on the primal.
    Cg,
    /// Newton on the primal with exact line search.
    #[default]
    Newton,
}

/// Friction cone model of contacts with friction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FrictionCone {
    /// `2 (condim - 1)` edge rows per contact.
    #[default]
    Pyramidal,
    /// One normal row and `condim - 1` friction rows in a second-order cone.
    Elliptic,
}

/// How joint damping and PD drives enter the step.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Integrator {
    /// Damping and drive forces from the start-of-step velocity only.
    Explicit,
    /// Joint damping implicit in velocity; drives explicit.
    Euler,
    /// Joint damping and drive damping/stiffness implicit in velocity.
    #[default]
    ImplicitFast,
}

/// Settings of [`ConvexConstraintSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvexSolverConfig {
    pub solver: ConstraintSolverKind,
    pub cone: FrictionCone,
    pub integrator: Integrator,
    /// Maximum solver iterations.
    pub iterations: usize,
    /// Primal solves stop once half the Newton decrement is at most
    /// `tolerance * max(1, |cost|)`; PGS stops on its scaled cost decrease.
    pub tolerance: Real,
    /// Maximum line-search evaluations per iteration.
    pub ls_iterations: usize,
    /// Line-search derivative tolerance relative to the initial slope.
    pub ls_tolerance: Real,
    /// Noslip post-solve iterations (0 disables it).
    pub noslip_iterations: usize,
    pub noslip_tolerance: Real,
    /// Ratio of frictional to normal constraint impedance.
    pub impratio: Real,
    /// Start from the previous step's accelerations when they cost less.
    pub warm_start: bool,
    /// Softness of joint limits and locked joints.
    pub joint_solref: SolRef,
    pub joint_solimp: SolImp,
    /// Softness of connect, weld and joint equality rows.
    pub equality_solref: SolRef,
    pub equality_solimp: SolImp,
    /// Contacts of negative depth let their gap close to a light touch within the step. Those
    /// that carry load then grip with up to their friction times that load. Without the option
    /// they are soft contacts like those that touch.
    pub closing_gaps: bool,
}

impl Default for ConvexSolverConfig {
    fn default() -> Self {
        Self {
            solver: ConstraintSolverKind::Newton,
            cone: FrictionCone::Pyramidal,
            integrator: Integrator::ImplicitFast,
            iterations: 100,
            tolerance: 1.0e-8,
            ls_iterations: 50,
            ls_tolerance: 0.01,
            noslip_iterations: 0,
            noslip_tolerance: 1.0e-6,
            impratio: 1.0,
            warm_start: true,
            joint_solref: SolRef::default(),
            joint_solimp: SolImp::default(),
            equality_solref: SolRef::default(),
            equality_solimp: SolImp::default(),
            closing_gaps: false,
        }
    }
}
