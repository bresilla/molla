//! Core simulation types: [`Model`], [`State`], [`Control`], [`Contacts`].
//!
//! These four types form the contract every solver consumes:
//! [`Model`] is an immutable solver snapshot built via [`ModelBuilder`];
//! [`State`] holds the time-varying body / joint / particle data
//! that solvers ping-pong between substeps; [`Control`] carries
//! user-supplied joint targets and external wrenches; [`Contacts`]
//! is the collision pipeline's output buffer.
//!
//! Forward kinematics on a [`Model`] + [`State`] is exposed as
//! [`eval_fk`]. Joint topology and per-DOF flags live in [`flags`]
//! and [`JointType`] / [`JointTargetMode`].
//! [`runtime::RigidScene`] rebuilds rigid snapshots while preserving runtime handles and state.

mod articulation;
mod builder;
mod contact_material;
mod contacts;
mod control;
pub mod flags;
mod joint;
pub mod joint_control;
mod joint_frame_reference;
mod joint_limit_reference;
mod mass;
mod model;
mod muscle;
pub mod runtime;
pub mod soft_belt;
mod soft_material;
mod soft_surface;
pub mod spherical_cone;
mod state;
mod tet_viscosity;

pub use articulation::{eval_body_velocities, eval_fk, eval_fk_joints};
pub use builder::{BodyParams, ClothGrid, ContactCore, ModelBuilder, ShapeGeometry, TetMeshId};
mod elastic_element;
mod elastic_element_set;
mod elastic_neighborhood;
pub use contact_material::{CoefficientCombineRule, ContactMaterial, FrictionCoefficients};
pub use contact_material::{ContactConeDim, SolImp, SolRef};
pub use contacts::Contacts;
pub use control::Control;
pub use elastic_element::ElasticElement;
pub use elastic_element_set::ElasticElementSet;
pub use elastic_neighborhood::elastic_stencil_neighborhoods;
pub use flags::{BodyFlags, ParticleFlags, ShapeFlags};
pub use joint::{EqualityType, JointTargetMode, JointType};
pub use joint_frame_reference::JointFrameReference;
pub use joint_limit_reference::JointLimitReference;
pub use mass::{ColliderMass, MassProperties};
pub use model::{Heightfield, Model, SdfShape, TriMesh};
pub use muscle::{DEFAULT_TAU_ACTIVATION, DEFAULT_TENDON_STIFFNESS_RATIO, MuscleConfig};
pub use soft_material::{ClothMaterial, TetMaterial};
pub use soft_surface::{
    ClothMeshId, INVALID_VERT, SoftSurface, SoftSurfaceKind, compute_surface_edges,
    compute_tet_surface_triangles, first_soft_crossing, soft_crossings, soft_vertex_rings,
};
pub use state::State;
pub use tet_viscosity::TetViscosity;

pub mod actuator;
pub mod fluid;
mod keyframe;
pub mod kinematics;
mod layer;
mod names;
mod site;
pub mod tendon;
pub mod tendon_wrap;

pub use actuator::{
    ActuatorBias, ActuatorDynamics, ActuatorGain, ActuatorLimit, ActuatorState,
    ActuatorTransmission, AdhesionActuator, GeneralActuator, GeneralActuatorBank, MuscleCurve,
    Transmission,
};
pub use fluid::{MediumInertia, ShapeFluid};
pub use keyframe::Keyframe;
pub use kinematics::{DofColumn, GeneralizedForce, PointChain, PointKinematics, rotvec};
pub use layer::{EllipsoidFluid, FluidMedium, ModelLayer, PassiveParams};
pub use names::glob_match;
pub use site::Site;
pub use tendon::{
    FixedTendon, SpatialTendon, Tendon, TendonArc, TendonKinematics, TendonProperties, TendonState,
    TendonTerm, TendonWaypoint, tendon_kinematics,
};
pub use tendon_wrap::{Wrap, WrapKind, wrap_span};
