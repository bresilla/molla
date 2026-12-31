//! `molla`: a Rust physics library with GPU compute through `wgpu`/WGSL and
//! CPU paths.
//!
//! This crate gathers the `molla-*` member crates under short module names
//! ([`sim`], [`solvers`], [`geometry`], [`sensors`], ...) and offers a
//! [`prelude`] with the types needed to build, step and read a scene.
//!
//! # Rigid scenes
//!
//! The rigid engine is [`solvers::rigid_world::RigidWorld`]:
//!
//! 1. author bodies, colliders and joints with
//!    [`sim::runtime::RigidSceneBuilder`] (stable handles, validated on build);
//! 2. `build()` it into a [`sim::runtime::RigidScene`];
//! 3. wrap the scene with [`RigidWorld::from_scene`](solvers::rigid_world::RigidWorld::from_scene)
//!    and call [`RigidWorld::step`](solvers::rigid_world::RigidWorld::step).
//!
//! A step runs collision detection, the CPU Featherstone articulated solver
//! (8 substeps, penalty contacts with Coulomb friction, joint limits and
//! motors), wheels, tracks and the devices in
//! [`solvers::devices`] (motors, propellers, a CPU IMU, ...). Read results
//! from `world.scene` (body poses and velocities, joint coordinates in
//! `scene.state()`), [`RigidWorld::contact_pairs`](solvers::rigid_world::RigidWorld::contact_pairs)
//! and [`RigidWorld::joint_reaction`](solvers::rigid_world::RigidWorld::joint_reaction).
//!
//! ```
//! use molla::prelude::*;
//!
//! let mut builder = RigidSceneBuilder::new();
//! builder.set_gravity(Vec3::new(0.0, 0.0, -9.81))?;
//! let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
//!     half_extents: Vec3::new(5.0, 5.0, 0.5),
//! });
//! ground.pose = Transform::from_translation(Vec3::new(0.0, 0.0, -0.5));
//! builder.insert_collider(ground)?;
//! let block = builder.insert_body(BodyDesc {
//!     params: BodyParams::new().with_position(Vec3::new(0.0, 0.0, 0.3)),
//!     ..BodyDesc::default()
//! })?;
//! builder.insert_collider(ColliderDesc {
//!     parent: Some(block),
//!     ..ColliderDesc::new(ColliderGeometry::Cuboid {
//!         half_extents: Vec3::splat(0.1),
//!     })
//! })?;
//! let mut world = RigidWorld::from_scene(builder.build()?)?;
//! for _ in 0..240 {
//!     world.step(1.0 / 240.0)?;
//! }
//! let height = world.scene.body_pose(block)?.position.z;
//! assert!((height - 0.1).abs() < 0.01);
//! # Ok::<(), molla::core::Error>(())
//! ```
//!
//! `examples/step_scene.rs` builds a pendulum and a resting box this way and
//! prints joint, pose, IMU, joint-reaction and contact-force readings.
//!
//! # Model and solvers
//!
//! The lower-level path builds a [`sim::Model`] with [`sim::ModelBuilder`],
//! allocates [`sim::State`]s and a [`sim::Control`], and advances the state
//! with a type that implements [`solvers::Solver`]:
//! [`FeatherstoneSolver`](solvers::FeatherstoneSolver),
//! [`SemiImplicitSolver`](solvers::SemiImplicitSolver),
//! [`XpbdSolver`](solvers::XpbdSolver), [`VbdSolver`](solvers::VbdSolver) or
//! [`BarrierSolver`](solvers::BarrierSolver). Each one reads a different part
//! of the model and returns an error for joints, equality rows or
//! [`sim::Contacts`] it cannot integrate: the semi-implicit, VBD and barrier
//! solvers take no contacts, and only Featherstone steps articulated joints.
//!
//! # Precision
//!
//! Host math is `f64` ([`math::Real`]). GPU kernels run in `f32` because WGSL
//! has no `f64`; [`storage::Buffer`] converts at upload and readback.

pub use molla_actuators as actuators;
pub use molla_autograd as autograd;
pub use molla_combustion as combustion;
pub use molla_electric as electric;
pub use molla_compute as compute;
pub use molla_compute_primitives as compute_primitives;
pub use molla_core as core;
pub use molla_fem as fem;
pub use molla_geometry as geometry;
pub use molla_granular as granular;
pub use molla_kernels as kernels;
pub use molla_math as math;
pub use molla_optim as optim;
pub use molla_sensors as sensors;
pub use molla_sim as sim;
pub use molla_solvers as solvers;
pub use molla_storage as storage;
pub use molla_terrain as terrain;
pub use molla_vehicle as vehicle;
pub use molla_wind as wind;

/// Types for building, stepping and reading a scene.
///
/// ```
/// use molla::prelude::*;
/// ```
pub mod prelude {
    pub use molla_core::{BodyId, Error, JointId, ParticleId, Result, ShapeId, WorldId};
    pub use molla_math::{Mat3, Quat, Real, SpatialInertia, SpatialVector, Transform, Vec3};

    pub use molla_sim::joint_control::{JointAxis, JointMotor};
    pub use molla_sim::runtime::{
        BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry, ColliderHandle, JointDesc,
        JointHandle, RigidScene, RigidSceneBuilder,
    };
    pub use molla_sim::{
        BodyFlags, BodyParams, ClothMaterial, ColliderMass, Contacts, Control, Heightfield,
        JointTargetMode, JointType, MassProperties, Model, ModelBuilder, SdfShape, ShapeFlags,
        ShapeGeometry, State, TetMaterial, TriMesh, eval_fk,
    };
    pub use molla_solvers::rigid_world::{ContactPair, JointReaction, RigidWorld};

    pub use molla_geometry::{CollisionPipeline, collide};
    pub use molla_solvers::barrier_contact::BarrierParams;
    pub use molla_solvers::{
        BarrierSolver, FeatherstoneSolver, SemiImplicitSolver, Solver, VbdMode, VbdSolver,
        XpbdSolver,
    };

    pub use molla_sensors::{
        CompassReading, ContactData, ContactMatch, ContactReduce, GeoReference, Geodetic, Gps,
        GpsReading, InertialReading, Mount, Sensor, SensorId, SensorKind, SensorRig, WorldFrame,
        Zone, compass, inertial_unit,
    };
    pub use molla_solvers::devices::{ImuId, ImuReading, ImuSpec, WorldReadout};

    pub use molla_solvers::pressure_tire::PressureTireConfig;
    pub use molla_solvers::wheel_forces::{WheelDesc, WheelForces, WheelSample};
    pub use molla_vehicle::{
        BrushTire, MagicFormula, MfCoefficients, TireModel, TireOutput, TireSlip, WheelContact,
    };

    #[cfg(feature = "gpu")]
    pub use molla_compute::{Backend, Engine};
}
