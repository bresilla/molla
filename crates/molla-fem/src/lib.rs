//! Finite-element method (FEM) on unstructured triangle and tetrahedron meshes.
//!
//! # Modules
//!
//! - [`mesh`], [`function_space`], [`quadrature`], [`element`],
//!   [`p2_element`], [`dg_element`], [`nedelec_element`]: meshes, P1/P2
//!   nodal spaces, Gauss rules, DG and Nedelec edge elements, and local
//!   element matrices.
//! - [`assembly`], [`bc`], [`solver`]: global CSR assembly, boundary
//!   conditions, steady and backward-Euler transient solves.
//! - [`amg`], [`multigrid`]: algebraic and geometric multigrid.
//! - [`amr_mesh`], [`nonconforming`]: adaptive mesh refinement and L²
//!   projection between non-matching tetrahedral meshes.
//! - [`stokes`], [`stam_fluid`], [`multiphase`], [`phase_field`],
//!   [`dg_time_integrator`]: Taylor-Hood Stokes and Navier-Stokes, 2-D
//!   stable fluids, multiphase flow, phase-field fracture and SSP time
//!   integrators.
//! - [`signorini`]: Signorini contact via Lagrange multipliers.
//! - [`surface`]: surface extraction.
//! - [`magneto`], [`eddy_current`]: magnetostatics and time-harmonic eddy
//!   currents.
//! - [`adjoint`]: adjoint gradients for load and Young's modulus.
//! - [`apic_coupling`]: APIC FEM-MPM coupling.
//! - `*_gpu` modules (feature `gpu`): wgpu versions of the solvers above.
//! - `russell` (feature `russell`): direct sparse solver bridge.

#[cfg(feature = "gpu")]
pub use molla_compute as compute;
pub use molla_core as core;
pub use molla_geometry as geometry;
#[cfg(feature = "gpu")]
pub use molla_kernels as kernels;
pub use molla_math as math;
pub use molla_storage as storage;

/// Re-exports the crate root as `crate::fem`.
pub mod fem {
    pub use crate::*;
}

pub mod adjoint;
#[cfg(feature = "gpu")]
pub mod adjoint_gpu;
pub mod amg;
#[cfg(feature = "gpu")]
pub mod amr_gpu;
pub mod amr_mesh;
pub mod apic_coupling;
#[cfg(feature = "gpu")]
pub mod apic_coupling_gpu;
pub mod assembly;
pub mod bc;
pub mod dg_element;
pub mod dg_time_integrator;
pub mod eddy_current;
#[cfg(feature = "gpu")]
pub mod eddy_current_gpu;
#[cfg(feature = "gpu")]
pub mod elasticity_gpu;
pub mod element;
#[cfg(feature = "gpu")]
pub mod fft_ns;
pub mod function_space;
#[cfg(feature = "gpu")]
pub mod gpu_data;
#[cfg(feature = "gpu")]
pub mod gpu_kernels;
pub mod magneto;
#[cfg(feature = "gpu")]
pub mod magneto_gpu;
pub mod mesh;
pub mod multigrid;
pub mod multiphase;
#[cfg(feature = "gpu")]
pub mod multiphase_gpu;
pub mod nedelec_element;
pub mod nonconforming;
pub mod p2_element;
pub mod phase_field;
#[cfg(feature = "gpu")]
pub mod phase_field_gpu;
pub mod quadrature;
#[cfg(feature = "russell")]
pub mod russell;
pub mod signorini;
#[cfg(feature = "gpu")]
pub mod signorini_gpu;
pub mod solver;
pub mod stam_fluid;
pub mod stokes;
#[cfg(feature = "gpu")]
pub mod stokes_gpu;
pub mod surface;

pub use adjoint::{compute_grad_load, compute_grad_youngs, solve_adjoint, solve_adjoint_with};
pub use amg::{AmgHierarchy, AmgLevel};
pub use amr_mesh::{
    AmrMesh, DgAmrFaceMatch, HangingNode, RefinedCell, RefinedChildren, RefinementCriterion,
    assemble_global_amr, compute_ttkt, near_point, project_dg_p1_tri_children_to_parent_l2,
    tt_times_vector,
};
pub use apic_coupling::{
    ApicHybrid, ApicParticle, TetLookupGrid, fluid_divergence_norm, fluid_weak_divergence_norm,
    locate_particle_tet, validate_hybrid,
};
#[cfg(feature = "gpu")]
pub use apic_coupling_gpu::ApicGpuState;
pub use assembly::assemble_global;
pub use bc::{BoundaryCondition, apply_bcs, apply_dg_bcs, apply_dirichlet, default_nitsche_sigma};
pub use dg_element::{
    InteriorFace, NumericalFlux, assemble_dg_global, build_cell_neighbours,
    compute_dg_flux_jump_block, compute_dg_numerical_flux_block,
    compute_dg_numerical_flux_block_vector, compute_element_dg_mass, compute_element_dg_stiffness,
    compute_euler_numerical_flux_hll_2d, compute_euler_numerical_flux_rusanov_2d,
    compute_interior_faces, compute_nitsche_boundary_block, compute_swe_numerical_flux_hll,
    compute_swe_numerical_flux_hllc, compute_swe_numerical_flux_roe, dg_nodal_positions,
    euler_flux_dot_n_2d, euler_pressure_2d, limit_solution, limit_solution_characteristic,
    periodic_face_pairs,
};
pub use dg_time_integrator::{ssp_rk2_step, ssp_rk3_step};
pub use eddy_current::{
    AmsPreconditioner, EddyBlockOp, EddyCurrentConfig, EddyCurrentResult, EddyCurrentSolveMode,
    EddyFrequencySweepSample, apply_block_coupled_ams_preconditioner, assemble_eddy_system,
    build_discrete_gradient, build_p1_vector_interpolation, build_p1_vector_laplacian,
    coulomb_gauge_residual, gmres_with_precond, project_nedelec_coulomb_gauge,
    solve_eddy_current_frequency_sweep, solve_eddy_current_steady, solve_eddy_current_steady_ams,
    solve_eddy_current_steady_ams_amg, solve_eddy_current_steady_ams_block,
    solve_eddy_current_steady_ams_mg,
};
#[cfg(feature = "gpu")]
pub use elasticity_gpu::{
    ElasticityGpuResult, assemble_elasticity_gpu_only, build_elasticity_gpu_pattern,
    solve_elasticity_gpu,
};
pub use element::{
    compute_element_convection, compute_element_distortion_energy,
    compute_element_elasticity_stiffness, compute_element_mass,
    compute_element_mooney_rivlin_energy, compute_element_mooney_rivlin_force,
    compute_element_mooney_rivlin_tangent, compute_element_neo_hookean_energy,
    compute_element_neo_hookean_force, compute_element_neo_hookean_tangent,
    compute_element_st_venant_kirchhoff_stress, compute_element_stiffness,
    compute_element_supg_convection, compute_element_wave_stiffness,
};
#[cfg(feature = "gpu")]
pub use fft_ns::{
    FractionalStepConfig, PoissonStencil, advance_navier_stokes_fractional_step,
    solve_navier_stokes_fractional_step, solve_pressure_poisson_fft,
    solve_pressure_poisson_fft_with_stencil,
};
pub use function_space::{FunctionSpace, compute_edges, dg_ndof_per_cell};
#[cfg(feature = "gpu")]
pub use gpu_data::FemGpuData;
#[cfg(feature = "gpu")]
pub use gpu_kernels::{
    CgGpuResult, DG_SWE_COMPONENTS, DG_SWE_FACE_STRIDE, DG_SWE_NODES_PER_CELL, DgSweFace,
    DgSweFluxKernel, DgSweFluxVariant, DgSweLimiterCell, DgSweLimiterKernel, FemCgGpuKernel,
    FemElasticityGpuKernel, FemGpuKernel, FemNsAdvectKernel, FemNsRhsAssembleKernel,
    FemStokesGpuKernel, NsRhsMode, StokesEntry, TransientStepOpsKernel, WaveStepOpsKernel,
    pack_dg_swe_limiter_cells,
};
pub use magneto::{
    MagnetostaticsResult, compute_curl_per_cell, integrate_field_along_edges,
    project_field_on_edges, solve_magnetostatics_steady,
};
pub use mesh::{FemCell, FemMesh};
pub use multigrid::MeshHierarchy;
pub use multiphase::{
    csf_surface_tension_force_2d, level_set_curvature_2d, level_set_smooth_delta,
};
pub use nedelec_element::{
    NedelecDofMap, assemble_global_nedelec, compute_element_curl_curl, compute_element_nedelec_mass,
};
pub use nonconforming::{
    NonconformingField, NonconformingPenaltyContact, solve_coupled_elasticity,
};
pub use p2_element::{
    P2DofMap, TET_EDGES, TRI_EDGES, assemble_global_p2, compute_element_p2_mass,
    compute_element_p2_stiffness, p2_tet_shape_functions, p2_tet_shape_gradients,
    p2_tri_shape_functions, p2_tri_shape_gradients,
};
pub use phase_field::{
    PhaseFieldCoupledConfig, PhaseFieldCoupledResult, PhaseFieldFractureParams,
    PhaseFieldFractureSolveResult, assemble_phase_field_fracture_system, phase_field_degradation,
    phase_field_fracture_energy_density, solve_phase_field_coupled_step,
    solve_phase_field_fracture_jacobi, update_phase_field_history,
};
#[cfg(feature = "russell")]
pub use russell::{DirectSolver, MAX_DIRECT_DIM};
pub use signorini::{
    ActiveSetFrictionResult, ActiveSetIteration, ActiveSetResult, ActiveSetTrace, ContactPair,
    DEFAULT_ACTIVE_SET_GAP_TOL, DEFAULT_ACTIVE_SET_INNER_MAX, DEFAULT_ACTIVE_SET_INNER_TOL,
    DEFAULT_ACTIVE_SET_MAX_OUTER, DEFAULT_INNER_CG_MAX_ITERS, DEFAULT_INNER_CG_TOL, FrictionState,
    FrictionUzawaResult, RateStateFrictionParams, RateStateFrictionState, SignoriniContact,
    SignoriniContactCandidates, UzawaResult, advance_rate_state_friction,
    assemble_constraint_matrix, assemble_full_constraint_matrix, estimate_dual_step,
    rate_state_friction_coeff, signorini_candidates_from_self_contacts, solve_active_set_signorini,
    solve_active_set_signorini_with_friction, solve_augmented_system, solve_augmented_system_with,
    solve_augmented_system_with_friction, solve_augmented_system_with_friction_full,
    target_gap_vector,
};
#[cfg(feature = "russell")]
pub use solver::solve_steady_state_direct;
pub use solver::{
    KrylovRestartCache, NEWMARK_BETA_DEFAULT, NEWMARK_GAMMA_DEFAULT, WaveStepResult,
    solve_distortion_minimization, solve_nonlinear_static, solve_steady_state,
    solve_steady_state_pcg, solve_steady_state_vector, solve_transient, solve_transient_pcg,
    solve_transient_pcg_restarted, solve_wave_transient,
};
#[cfg(feature = "gpu")]
pub use solver::{TransientStepStats, TransientStepperGpu, WaveStepStats, WaveStepperGpu};
pub use stam_fluid::{StamFluidConfig, StamFluidState};
pub use stokes::{
    MixedTaylorHood, NavierStokesConfig, StokesBc, StokesResult, StokesSimpleConfig,
    apply_stokes_velocity_bcs, assemble_convection_block, assemble_convection_block_with_supg,
    assemble_div_block, assemble_mixed_elastic_block, assemble_pressure_mass,
    assemble_velocity_block, assemble_velocity_mass, build_cavity_bcs_2d,
    collect_velocity_pins_pub, compute_element_mass_p2_vector, compute_element_mixed_elastic_block,
    compute_element_stokes_div_block, compute_element_stokes_velocity_block,
    solve_mixed_elasticity_steady, solve_navier_stokes_step, solve_navier_stokes_transient,
    solve_stokes_steady, solve_stokes_with_matrices,
};
#[cfg(feature = "gpu")]
pub use stokes_gpu::{
    NavierStokesGpuConfig, NavierStokesGpuResult, NavierStokesGpuTimeIntegrator, StokesGpuConfig,
    StokesGpuResult, assemble_stokes_gpu_only, solve_mixed_elasticity_gpu, solve_navier_stokes_gpu,
    solve_stokes_gpu,
};
pub use surface::boundary_facets;
