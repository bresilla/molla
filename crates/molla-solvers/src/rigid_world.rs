//! Rigid-world stepping and stable-handle contact readout.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use molla_core::{Error, Result};
use molla_geometry::raycast_cpu::CpuRaycaster;
use molla_geometry::{
    Aabb, CollisionPipeline,
    collider_query::{self, ColliderShapeView},
};
use molla_math::{Real, SpatialVector, Transform, Vec3};
use molla_sim::Contacts;
use molla_sim::runtime::{BodyHandle, ColliderHandle, RigidScene, SceneStamp};

use crate::FeatherstoneSolver;
pub use crate::cone_constraints::{BallAnchorReading, ConeReading};
use crate::distance_constraints::ConstraintReadings;
pub use crate::distance_constraints::{DistanceBound, DistanceReading};
use crate::joint_reactions::ReactionFrame;
pub use crate::joint_reactions::{JointReaction, JointReactionSample};
use crate::penalty_contact::ContactForce;

#[path = "rigid_sleep.rs"]
mod sleep;

#[path = "rigid_settling.rs"]
mod settling;
pub use settling::SleepSettings;

#[path = "rigid_breakage.rs"]
mod breakage;
use breakage::BreakableForceStep;

mod model_solver;
pub use breakage::JointBreakEvent;

#[path = "rigid_saved.rs"]
pub(crate) mod saved;

#[path = "rigid_coupled.rs"]
mod coupled;
pub use coupled::CoupledStep;

#[cfg(feature = "gpu")]
#[path = "rigid_world_gpu.rs"]
mod gpu;
#[cfg(feature = "gpu")]
pub use gpu::{
    GpuBodyRenderView, GpuContactCapacity, GpuJointSolves, GpuRuntimeDiagnostics, JointSolveCounts,
};

#[cfg(test)]
#[path = "rigid_bounds_tests.rs"]
mod bounds_tests;

#[cfg(test)]
#[path = "rigid_step_cache_tests.rs"]
mod step_cache_tests;

#[derive(Clone, Debug)]
pub struct ContactPair {
    pub colliders: [ColliderHandle; 2],
    pub bodies: [Option<BodyHandle>; 2],
    /// First point's normal from collider 0 to collider 1; each point retains its own normal.
    pub normal: Vec3,
    pub points: Vec<ContactForce>,
}

pub struct RigidWorld {
    pub scene: RigidScene,
    pub solver: FeatherstoneSolver,
    pub wheels: crate::wheel_forces::WheelForces,
    pub tracks: crate::track_forces::TrackForces,
    /// Motors, brakes, propellers, belts and connectors.
    pub devices: crate::devices::Devices,
    pipeline: CollisionPipeline,
    bounds: molla_geometry::shape_world::SceneShapeBounds,
    contacts: Contacts,
    impacts: crate::rigid_impact::ImpactCache,
    contact_revision: Option<SceneStamp>,
    queries: Mutex<CpuRaycaster>,
    quarantined: Vec<BodyHandle>,
    sleeping: sleep::SleepingGroups,
    settling: settling::Settling,
    distance_readings: BTreeMap<molla_sim::runtime::JointHandle, DistanceReading>,
    cone_readings: BTreeMap<molla_sim::runtime::JointHandle, ConeReading>,
    distance_stamp: Option<molla_sim::runtime::DynamicsStamp>,
    reaction_readout: bool,
    reaction_frame: ReactionFrame,
    reaction_stamp: Option<molla_sim::runtime::DynamicsStamp>,
    row_stats: crate::rigid_rows::RowSolveStats,
    row_totals: crate::rigid_rows::RowTotals,
    break_events: Vec<JointBreakEvent>,
    completed_steps: u64,
    /// Counts the steps whose contacts became current.
    contact_epoch: u64,
    islands: Mutex<Option<CachedIslands>>,
    joint_islands: Option<(SceneStamp, Arc<crate::rigid_islands::RigidIslands>)>,
    model_import: Option<molla_sim::runtime::ModelImport>,
    #[cfg(feature = "gpu")]
    gpu: Option<gpu::RuntimeGpu>,
}

/// What a step computed, held until the world publishes it.
struct StepRun {
    next: molla_sim::State,
    impacts: crate::rigid_impact::ImpactCache,
    readings: ConstraintReadings,
    reaction_frame: Option<ReactionFrame>,
    local: Option<BreakableForceStep>,
}

/// Islands built from one step's contacts, for the scene and wheels they saw.
struct CachedIslands {
    scene: SceneStamp,
    wheels: (Arc<()>, u64),
    epoch: u64,
    islands: Arc<crate::rigid_islands::RigidIslands>,
}

impl RigidWorld {
    #[cfg(test)]
    pub(crate) fn impact_cache(&self) -> &crate::rigid_impact::ImpactCache {
        &self.impacts
    }

    pub fn new() -> Result<Self> {
        Self::from_scene(RigidScene::new()?)
    }

    pub fn from_scene(scene: RigidScene) -> Result<Self> {
        Self::validate_cone_geometry(&scene)?;
        Ok(Self {
            scene,
            solver: FeatherstoneSolver::new_cpu()
                .with_stable_motor_feedback(true)
                .with_substeps(8)
                .with_refine_above(Some(20.0)),
            wheels: crate::wheel_forces::WheelForces::default(),
            tracks: crate::track_forces::TrackForces::default(),
            devices: crate::devices::Devices::default(),
            pipeline: CollisionPipeline::new().with_sensor_overlaps(true),
            bounds: molla_geometry::shape_world::SceneShapeBounds::default(),
            contacts: Contacts::with_capacity(64),
            impacts: crate::rigid_impact::ImpactCache::default(),
            contact_revision: None,
            queries: Mutex::new(CpuRaycaster::default()),
            quarantined: Vec::new(),
            sleeping: sleep::SleepingGroups::default(),
            settling: settling::Settling::default(),
            distance_readings: BTreeMap::new(),
            cone_readings: BTreeMap::new(),
            distance_stamp: None,
            reaction_readout: false,
            reaction_frame: ReactionFrame::default(),
            reaction_stamp: None,
            row_stats: crate::rigid_rows::RowSolveStats::default(),
            row_totals: crate::rigid_rows::RowTotals::default(),
            break_events: Vec::new(),
            completed_steps: 0,
            contact_epoch: 0,
            islands: Mutex::new(None),
            joint_islands: None,
            model_import: None,
            #[cfg(feature = "gpu")]
            gpu: None,
        })
    }

    /// The step's contacts are the scene's current ones.
    fn contacts_current(&mut self) {
        self.contact_revision = Some(self.scene.stamp());
        self.contact_epoch += 1;
    }

    /// Islands of the scene's joints alone, built once per scene.
    fn joint_islands(&mut self) -> Result<Arc<crate::rigid_islands::RigidIslands>> {
        let stamp = self.scene.stamp();
        if let Some((built, islands)) = &self.joint_islands
            && *built == stamp
        {
            return Ok(islands.clone());
        }
        let islands = Arc::new(crate::rigid_islands::RigidIslands::build(&self.scene, [])?);
        self.joint_islands = Some((stamp, islands.clone()));
        Ok(islands)
    }

    /// Advances the world by `dt`. A solve that misses its tolerance does not fail the step:
    /// after a CPU step, `row_stats().converged()` tells whether every solve met its exact rows and
    /// finished its Newton iterations and every impact settled; `row_stats` holds each of them.
    pub fn step(&mut self, dt: Real) -> Result<()> {
        self.step_entry(dt, |_, _| false)
    }

    /// Enable substep reaction reconstruction and frame means/peaks.
    pub fn set_reaction_readout(&mut self, enabled: bool) -> Result<()> {
        self.reaction_readout = enabled;
        self.reaction_frame = ReactionFrame::default();
        self.reaction_stamp = None;
        Ok(())
    }

    pub fn reaction_readout_enabled(&self) -> bool {
        self.reaction_readout
    }

    /// Joint, stop and friction row solves of the last CPU step.
    pub fn row_stats(&self) -> crate::RowSolveStats {
        self.row_stats
    }

    /// Row solves of all CPU steps since the world was made or [`Self::reset_row_totals`].
    pub fn row_totals(&self) -> crate::RowTotals {
        self.row_totals
    }

    pub fn reset_row_totals(&mut self) {
        self.row_totals = crate::RowTotals::default();
    }

    /// Solved frame's mean and peak loads; sleeping joints have no sample.
    pub fn joint_reaction(&self, joint: molla_sim::runtime::JointHandle) -> Option<&JointReaction> {
        (self.reaction_readout && self.reaction_stamp == Some(self.scene.dynamics_stamp()))
            .then(|| self.reaction_frame.means.get(&joint))
            .flatten()
    }

    pub fn joint_reaction_samples(&self) -> Option<&[JointReactionSample]> {
        (self.reaction_readout && self.reaction_stamp == Some(self.scene.dynamics_stamp()))
            .then_some(self.reaction_frame.samples.as_slice())
    }

    /// Valid solved frame's radial reaction on the child, in world coordinates and N.
    /// Wholly sleeping links have no sample for an unsolved frame.
    pub fn distance_reading(
        &self,
        joint: molla_sim::runtime::JointHandle,
    ) -> Option<&DistanceReading> {
        if self.scene.joint(joint)?.kind != molla_sim::JointType::Distance {
            return None;
        }
        (self.distance_stamp == Some(self.scene.dynamics_stamp()))
            .then(|| self.distance_readings.get(&joint))
            .flatten()
    }

    /// Valid solved frame's rigid external ball anchor state; cone torque is separate.
    pub fn ball_anchor_reading(
        &self,
        joint: molla_sim::runtime::JointHandle,
    ) -> Option<BallAnchorReading> {
        if self.distance_stamp != Some(self.scene.dynamics_stamp())
            || !self.scene.rigid_ball_joints().any(|(id, _)| id == joint)
        {
            return None;
        }
        self.distance_readings
            .get(&joint)
            .map(|reading| BallAnchorReading {
                separation: reading.separation,
                force: reading.force,
                sample_dt: reading.sample_dt,
            })
    }

    /// Valid solved frame's cone state and world-space child torque in Nm.
    pub fn cone_reading(&self, joint: molla_sim::runtime::JointHandle) -> Option<&ConeReading> {
        (self.distance_stamp == Some(self.scene.dynamics_stamp()))
            .then(|| self.cone_readings.get(&joint))
            .flatten()
    }

    /// Bodies isolated before the latest step attempt with a valid time increment.
    pub fn quarantined_bodies(&self) -> &[BodyHandle] {
        &self.quarantined
    }

    pub fn cast_ray(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: Real,
    ) -> Result<Option<molla_geometry::raycast_cpu::RayHit>> {
        self.cast_ray_filtered(origin, direction, max_distance, |_| true)
    }

    pub fn cast_ray_filtered(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: Real,
        include: impl FnMut(ColliderHandle) -> bool,
    ) -> Result<Option<molla_geometry::raycast_cpu::RayHit>> {
        let mut queries = self.queries.lock().unwrap_or_else(|poison| {
            let mut queries = poison.into_inner();
            *queries = CpuRaycaster::default();
            self.queries.clear_poison();
            queries
        });
        queries.cast_ray_filtered(&self.scene, origin, direction, max_distance, include)
    }

    pub fn collider_local_aabb(&self, id: ColliderHandle) -> Result<Aabb> {
        collider_query::collider_local_aabb(&self.scene, id)
    }

    pub fn collider_world_aabb(&self, id: ColliderHandle) -> Result<Aabb> {
        collider_query::collider_world_aabb(&self.scene, id)
    }

    pub fn collider_aabb_at_pose(&self, id: ColliderHandle, pose: Transform) -> Result<Aabb> {
        collider_query::collider_aabb_at_pose(&self.scene, id, pose)
    }

    pub fn collider_shape_view(&self, id: ColliderHandle) -> Result<ColliderShapeView> {
        collider_query::collider_shape_view(&self.scene, id)
    }

    pub fn collider_mass_properties(
        &self,
        id: ColliderHandle,
    ) -> Result<molla_sim::MassProperties> {
        let collider = self
            .scene
            .collider(id)
            .ok_or_else(|| Error::Build("unknown runtime collider handle".into()))?;
        molla_geometry::mass_properties::collider_mass_properties(collider)
    }

    pub fn set_body_additional_mass(
        &mut self,
        id: BodyHandle,
        additional: molla_sim::MassProperties,
    ) -> Result<()> {
        self.set_body_additional_mass_with_wake(id, additional, true)
    }

    /// Replace additional mass with optional dependency-group activation.
    pub fn set_body_additional_mass_with_wake(
        &mut self,
        id: BodyHandle,
        additional: molla_sim::MassProperties,
        wake: bool,
    ) -> Result<()> {
        molla_geometry::mass_properties::set_body_additional_mass_with_wake(
            &mut self.scene,
            id,
            additional,
            wake,
        )
    }

    /// Sets the mass of a body to its additional mass plus the masses of its colliders. The mass of a
    /// collider counts only once this or `set_body_additional_mass` has been called.
    pub fn recompute_body_mass(&mut self, id: BodyHandle) -> Result<()> {
        molla_geometry::mass_properties::recompute_body_mass(&mut self.scene, id)
    }

    pub fn apply_body_impulse(&mut self, id: BodyHandle, impulse: SpatialVector) -> Result<()> {
        self.apply_body_impulse_with_wake(id, impulse, true)
    }

    /// Apply an articulated impulse, optionally activating only its dependency group.
    pub fn apply_body_impulse_with_wake(
        &mut self,
        id: BodyHandle,
        impulse: SpatialVector,
        wake: bool,
    ) -> Result<()> {
        let desc = self
            .scene
            .body(id)
            .ok_or_else(|| Error::Build("unknown runtime body handle".into()))?;
        if !impulse.linear.is_finite() || !impulse.angular.is_finite() {
            return Err(Error::Build("non-finite body impulse".into()));
        }
        if !desc.enabled
            || desc.kind != molla_sim::runtime::BodyKind::Dynamic
            || impulse == SpatialVector::ZERO
        {
            return Ok(());
        }
        let i = self
            .scene
            .body_index(id)
            .ok_or_else(|| Error::Build("unknown runtime body handle".into()))?
            .index();
        let mut next = self.scene.state().clone_host()?;
        crate::rigid_impulse::apply_impulse(self.scene.model(), &mut next, i, impulse)?;
        let velocities = next.joint_qd.host()?;
        if wake && velocities == self.scene.state().joint_qd.host()? {
            return self.wake_body(id);
        }
        self.scene
            .set_generalized_velocities_with_wake(velocities, wake)
    }

    pub fn apply_body_impulse_at_point(
        &mut self,
        id: BodyHandle,
        impulse: Vec3,
        point: Vec3,
    ) -> Result<()> {
        self.apply_body_impulse_at_point_with_wake(id, impulse, point, true)
    }

    /// Apply a world-point impulse with optional dependency-group activation.
    pub fn apply_body_impulse_at_point_with_wake(
        &mut self,
        id: BodyHandle,
        impulse: Vec3,
        point: Vec3,
        wake: bool,
    ) -> Result<()> {
        let torque = (point - self.scene.body_world_com(id)?).cross(impulse);
        self.apply_body_impulse_with_wake(id, SpatialVector::new(impulse, torque), wake)
    }

    /// Quarantine invalid input, then advance atomically; `true` excludes that body pair.
    pub fn step_filtered(
        &mut self,
        dt: Real,
        excluded: impl FnMut(Option<BodyHandle>, Option<BodyHandle>) -> bool,
    ) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() && self.scene.model().shape_count != 0 {
            return Err(Error::Solver("GPU rigid runtime does not yet support host contact filter callbacks; use scene collision permissions".into()));
        }
        self.step_entry(dt, excluded)
    }

    fn step_entry(
        &mut self,
        dt: Real,
        excluded: impl FnMut(Option<BodyHandle>, Option<BodyHandle>) -> bool,
    ) -> Result<()> {
        let next = self
            .completed_steps
            .checked_add(1)
            .ok_or_else(|| Error::Solver("runtime step counter overflow".into()))?;
        self.step_filtered_inner(dt, excluded)?;
        self.finish_step(next);
        Ok(())
    }

    /// Count a step that has reached `next`; the row totals take CPU steps only.
    pub(crate) fn finish_step(&mut self, next: u64) {
        self.completed_steps = next;
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return;
        }
        self.row_totals.add(self.row_stats);
    }

    pub fn completed_steps(&self) -> u64 {
        self.completed_steps
    }

    fn step_filtered_inner(
        &mut self,
        dt: Real,
        excluded: impl FnMut(Option<BodyHandle>, Option<BodyHandle>) -> bool,
    ) -> Result<()> {
        self.distance_stamp = None;
        self.reaction_stamp = None;
        Self::validate_cone_geometry(&self.scene)?;
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            let none = settling::Loads::new();
            self.sleeping
                .wake_disturbed(&self.scene, &self.settling, &none)?;
            self.settling.set_applied(none);
            return self.step_gpu(dt);
        }
        if self.scene.breakable_joints().next().is_some() {
            return self.step_breakable_cpu(dt, excluded, |_, _, _, _| Ok(()), false);
        }
        if dt.is_finite() && dt > 0.0 {
            self.devices.before_step(&mut self.scene, dt)?;
        }
        let changed = self.settling.changed_inputs(&self.scene, &self.wheels);
        self.tracks.prepare(&self.scene);
        if !self.tracks.is_empty() || self.devices.needs_forces() {
            return self.step_with_forces_inner(dt, excluded, |_, _, _, _| Ok(()), true);
        }
        if self.sleeping.any_valid(&self.scene, &self.wheels) {
            self.step_beside_sleepers(dt, excluded, |_, _, _, _| Ok(()))?;
        } else {
            self.step_with_forces_inner(dt, excluded, |_, _, _, _| Ok(()), false)?;
        }
        self.finish_settling(dt, &changed);
        Ok(())
    }

    /// A step that leaves the sleeping groups out, with the readings it publishes.
    fn step_beside_sleepers(
        &mut self,
        dt: Real,
        excluded: impl FnMut(Option<BodyHandle>, Option<BodyHandle>) -> bool,
        forces: impl FnMut(&RigidScene, &molla_sim::State, Real, &mut [SpatialVector]) -> Result<()>,
    ) -> Result<()> {
        self.step_sleeping(dt, excluded, forces)?;
        self.devices
            .after_step(&self.scene, self.solver.joint_efforts())?;
        if self.reaction_readout {
            self.reaction_stamp = Some(self.scene.dynamics_stamp());
        }
        Ok(())
    }

    /// Evaluate additional transient force elements before each Featherstone substep.
    /// The scene supplies handles/descriptors; the state argument supplies substep kinematics.
    /// With [`SleepSettings`] set, bodies may sleep under steady loads and the callback gets
    /// a clean wrench buffer; without them the step wakes every sleeping body.
    pub fn step_with_forces(
        &mut self,
        dt: Real,
        excluded: impl FnMut(Option<BodyHandle>, Option<BodyHandle>) -> bool,
        forces: impl FnMut(&RigidScene, &molla_sim::State, Real, &mut [SpatialVector]) -> Result<()>,
    ) -> Result<()> {
        let next = self
            .completed_steps
            .checked_add(1)
            .ok_or_else(|| Error::Solver("runtime step counter overflow".into()))?;
        self.step_with_forces_entry(dt, excluded, forces)?;
        self.finish_step(next);
        Ok(())
    }

    fn step_with_forces_entry(
        &mut self,
        dt: Real,
        excluded: impl FnMut(Option<BodyHandle>, Option<BodyHandle>) -> bool,
        mut forces: impl FnMut(&RigidScene, &molla_sim::State, Real, &mut [SpatialVector]) -> Result<()>,
    ) -> Result<()> {
        self.distance_stamp = None;
        self.reaction_stamp = None;
        Self::validate_cone_geometry(&self.scene)?;
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            return Err(Error::Solver(
                "GPU rigid runtime does not yet support host force callbacks".into(),
            ));
        }
        if self.scene.breakable_joints().next().is_some() {
            return self.step_breakable_cpu(dt, excluded, forces, true);
        }
        if dt.is_finite() && dt > 0.0 {
            self.devices.before_step(&mut self.scene, dt)?;
        }
        if !self.settling.enabled() || self.devices.needs_forces() {
            return self.step_with_forces_inner(dt, excluded, forces, true);
        }
        let changed = self.settling.changed_inputs(&self.scene, &self.wheels);
        self.tracks.prepare(&self.scene);
        if !self.tracks.is_empty() {
            return self.step_with_forces_inner(dt, excluded, forces, true);
        }
        if self.sleeping.any_valid(&self.scene, &self.wheels) {
            self.step_beside_sleepers(dt, excluded, forces)?;
        } else {
            let mut loads = Vec::new();
            self.step_with_forces_inner(
                dt,
                excluded,
                |scene, state, sub_dt, wrenches| {
                    settling::gather(scene, state, sub_dt, &mut loads, &mut forces)?;
                    for (wrench, &load) in wrenches.iter_mut().zip(&loads) {
                        if load != SpatialVector::ZERO {
                            *wrench = *wrench + load;
                        }
                    }
                    Ok(())
                },
                false,
            )?;
            self.settling
                .set_applied(settling::by_body(&self.scene, &loads));
        }
        self.finish_settling(dt, &changed);
        Ok(())
    }

    fn validate_cone_geometry(scene: &RigidScene) -> Result<()> {
        for (id, joint, limits) in scene.cone_joints() {
            if crate::distance_constraints::enabled(scene, id, joint) {
                crate::cone_constraints::geometry(scene, scene.state(), joint, limits)?;
            }
        }
        Ok(())
    }

    fn step_with_forces_inner(
        &mut self,
        dt: Real,
        excluded: impl FnMut(Option<BodyHandle>, Option<BodyHandle>) -> bool,
        forces: impl FnMut(&RigidScene, &molla_sim::State, Real, &mut [SpatialVector]) -> Result<()>,
        custom_forces: bool,
    ) -> Result<()> {
        self.step_with_forces_core(dt, excluded, forces, custom_forces, None)
    }

    fn step_with_forces_core(
        &mut self,
        dt: Real,
        excluded: impl FnMut(Option<BodyHandle>, Option<BodyHandle>) -> bool,
        forces: impl FnMut(&RigidScene, &molla_sim::State, Real, &mut [SpatialVector]) -> Result<()>,
        custom_forces: bool,
        shared: Option<&mut BreakableForceStep>,
    ) -> Result<()> {
        let _span = tracing::debug_span!("rigid_step").entered();
        let run = self.run_step(dt, excluded, forces, shared)?;
        self.publish_step(run, custom_forces)
    }

    /// The state and readings a step reaches, before the world takes them.
    fn run_step(
        &mut self,
        dt: Real,
        mut excluded: impl FnMut(Option<BodyHandle>, Option<BodyHandle>) -> bool,
        mut forces: impl FnMut(&RigidScene, &molla_sim::State, Real, &mut [SpatialVector]) -> Result<()>,
        shared: Option<&mut BreakableForceStep>,
    ) -> Result<StepRun> {
        if self.devices.immersed.active() && self.solver.integrator != crate::Integrator::Euler {
            return Err(Error::Solver(
                "wings and hulls in a medium need the Euler integrator".into(),
            ));
        }
        let is_shared = shared.is_some();
        self.contact_revision = None;
        if !is_shared {
            self.wheels.invalidate();
            self.solver.take_row_stats();
            self.row_stats = crate::rigid_rows::RowSolveStats::default();
            if !dt.is_finite() || dt <= 0.0 {
                return Err(Error::Solver("step dt must be positive and finite".into()));
            }
            self.quarantined = self.scene.quarantine_non_finite()?;
        }
        let joint_islands = self.joint_islands()?;
        let scene = &self.scene;
        let mut local = if is_shared {
            None
        } else {
            self.pipeline
                .set_extra_shape_exclusions(self.wheels.prepare(scene)?);
            let wheel_step = self.wheels.begin_step();
            self.tracks.prepare(scene);
            let track_step = self.tracks.clone();
            Some(BreakableForceStep {
                wheel_step,
                track_step,
                weight: 1.0 / self.solver.substeps.max(1) as Real,
                substep: 0,
            })
        };
        let acc = shared.or(local.as_mut()).unwrap();
        let excluded = std::cell::RefCell::new(&mut excluded);
        let wheels = &mut self.wheels;
        let devices = std::cell::RefCell::new(&mut self.devices);
        let local_weight = 1.0 / self.solver.substeps.max(1) as Real;
        let mut local_substep = 0usize;
        let mut next = scene.model().state()?;
        let mut readings = ConstraintReadings::default();
        let capture = self.reaction_readout;
        let mut reaction_frame = ReactionFrame::default();
        let mut reaction_substep = 0usize;
        let compliant = std::cell::RefCell::new(Vec::new());
        let loop_rows = std::cell::RefCell::new(Vec::new());
        let bounds = self.bounds.prepare(scene);
        let common = crate::mixed_constraints::needed(scene)?;
        let contact_impacts = self.solver.contact_impacts;
        let impacts = std::cell::RefCell::new(self.impacts.clone());
        self.solver.step_with_collision_constraints(
            scene.model(),
            scene.state(),
            scene.control(),
            &mut self.pipeline,
            &mut self.contacts,
            dt,
            &mut next,
            |a, b| {
                excluded.borrow_mut()(
                    a.and_then(|i| scene.body_handle(i)),
                    b.and_then(|i| scene.body_handle(i)),
                )
            },
            |model, state, sub_dt, wrenches, mass_seed, contacts| {
                let poses = state.body_q.host()?;
                let velocities = state.body_qd.host()?;
                let masses = model.body_mass.host()?;
                let inertias = model.body_inertia.host()?;
                for (id, desc) in scene.bodies() {
                    if !desc.enabled || desc.kind != molla_sim::runtime::BodyKind::Dynamic {
                        continue;
                    }
                    let i = scene
                        .body_index(id)
                        .ok_or_else(|| Error::Solver("missing damping body".into()))?
                        .index();
                    wrenches[i] = wrenches[i]
                        + crate::body_wrenches::damping(
                            masses[i],
                            inertias[i],
                            poses[i].rotation,
                            velocities[i],
                            desc.linear_damping,
                            desc.angular_damping,
                            sub_dt,
                        );
                }
                let mut response =
                    crate::articulated_response::ArticulatedResponse::new(scene.model(), state);
                wheels.apply(
                    scene,
                    &mut response,
                    sub_dt,
                    wrenches,
                    &mut acc.wheel_step,
                    |a, b| excluded.borrow_mut()(a, b),
                )?;
                let mut rows = loop_rows.borrow_mut();
                rows.clear();
                let reactions = crate::loop_forces::apply(
                    scene,
                    &joint_islands,
                    &mut response,
                    sub_dt,
                    wrenches,
                    &mut rows,
                )?;
                drop(rows);
                devices.borrow_mut().record_reactions(
                    &reactions,
                    if is_shared { 1.0 } else { local_weight },
                    local_substep == 0,
                );
                if capture {
                    *compliant.borrow_mut() = reactions;
                }
                devices
                    .borrow_mut()
                    .apply(scene, state, wrenches, sub_dt, acc.weight)?;
                devices.borrow_mut().apply_springs(
                    scene,
                    &mut response,
                    wrenches,
                    sub_dt,
                    acc.weight,
                )?;
                acc.substep += 1;
                local_substep += 1;
                acc.track_step
                    .apply(scene, &mut response, contacts, sub_dt, wrenches)?;
                forces(scene, state, sub_dt, wrenches)?;
                if contact_impacts {
                    impacts.borrow_mut().prepare(scene, state, contacts)?;
                }
                response.export_mass(mass_seed)
            },
            Some(&bounds),
            common,
            |solver, input, output, sub_dt, seed| {
                let anchor = solver
                    .anchors_momentum()
                    .then(|| crate::rigid_momentum::anchor(scene.model(), output, None))
                    .transpose()?;
                let (mut next_readings, position_reference) = solver.correct_substep_cpu(
                    &mut impacts.borrow_mut(),
                    scene,
                    input,
                    output,
                    sub_dt,
                    seed,
                    common,
                    None,
                    &loop_rows.borrow(),
                )?;
                // Devices record the continued loop rows' reactions.
                if !next_readings.loops.is_empty() {
                    devices.borrow_mut().record_reactions(
                        &next_readings.loops,
                        if is_shared { 1.0 } else { local_weight },
                        false,
                    );
                }
                if capture {
                    for sample in crate::joint_reactions::sample_cpu(
                        scene,
                        input,
                        output,
                        sub_dt,
                        reaction_substep,
                        &next_readings,
                        &compliant.borrow(),
                        solver.contact_forces(),
                        None,
                    )? {
                        reaction_frame.add(sample, dt)?;
                    }
                    reaction_substep += 1;
                }
                if solver.transports_momentum() {
                    crate::rigid_momentum::transport(
                        scene.model(),
                        input,
                        output,
                        sub_dt,
                        position_reference.as_ref(),
                        None,
                        solver.staged_trace(),
                        solver.refinement(),
                    )?;
                } else if let Some(anchor) = &anchor {
                    anchor.restore(scene.model(), input, output)?;
                }
                crate::distance_constraints::refresh_readings(scene, output, &mut next_readings)?;
                readings.accumulate(next_readings, local_weight, dt);
                Ok(())
            },
        )?;
        Ok(StepRun {
            next,
            impacts: impacts.into_inner(),
            readings,
            reaction_frame: capture.then_some(reaction_frame),
            local,
        })
    }

    /// Take a run's state and readings as the world's.
    fn publish_step(&mut self, run: StepRun, custom_forces: bool) -> Result<()> {
        let StepRun {
            next,
            impacts,
            readings,
            reaction_frame,
            local,
        } = run;
        self.scene.commit_step(next)?;
        self.impacts = impacts;
        self.impacts.record_published(&self.scene);
        self.row_stats.absorb(self.solver.take_row_stats());
        self.row_stats.absorb(readings.rows);
        self.distance_readings = readings.distance;
        self.cone_readings = readings.cones;
        self.distance_stamp = Some(self.scene.dynamics_stamp());
        if let Some(reaction_frame) = reaction_frame {
            self.reaction_frame = reaction_frame;
            self.reaction_stamp = Some(self.scene.dynamics_stamp());
        }
        self.sleeping.clear();
        self.settling.set_applied(settling::Loads::new());
        if custom_forces {
            self.settling.clear_windows();
        }
        if let Some(local) = local {
            self.devices
                .after_step(&self.scene, self.solver.joint_efforts())?;
            self.tracks = local.track_step;
            self.wheels.publish(&self.scene, local.wheel_step);
        }
        self.contacts_current();
        Ok(())
    }

    /// Built-in dependencies from active joints and the latest valid contact/tyre samples.
    /// Between steps they are built once and shared until the scene or its wheels change.
    pub fn islands(&self) -> Result<Arc<crate::rigid_islands::RigidIslands>> {
        let current = self.contact_revision == Some(self.scene.stamp());
        let mut cache = self.islands.lock().unwrap_or_else(PoisonError::into_inner);
        if current
            && let Some(cached) = cache.as_ref()
            && cached.epoch == self.contact_epoch
            && cached.scene == self.scene.stamp()
            && self.wheels.matches_activation(&cached.wheels)
        {
            return Ok(cached.islands.clone());
        }
        let islands = Arc::new(self.build_islands()?);
        *cache = current.then(|| CachedIslands {
            scene: self.scene.stamp(),
            wheels: self.wheels.activation_stamp(),
            epoch: self.contact_epoch,
            islands: islands.clone(),
        });
        Ok(islands)
    }

    fn build_islands(&self) -> Result<crate::rigid_islands::RigidIslands> {
        let scene = &self.scene;
        let mut connections = Vec::new();
        let mut handles = vec![None; scene.model().body_count];
        for (body, desc) in scene.bodies() {
            let index = scene
                .body_index(body)
                .ok_or_else(|| Error::Solver("missing island body index".into()))?;
            handles[index.index()] = Some(body);
            if desc.enabled
                && desc.kind == molla_sim::runtime::BodyKind::Dynamic
                && let Some(wheel) = self.wheels.descriptor(body)
                && scene
                    .body(wheel.heading_body)
                    .is_some_and(|body| body.enabled)
                && scene.joint_index(wheel.spin_joint).is_some()
            {
                connections.push([Some(body), Some(wheel.heading_body)]);
            }
        }
        if self.contact_revision == Some(scene.stamp()) {
            for reading in self.solver.contact_forces() {
                if reading.penetration < 0.0
                    || reading.colliders.iter().flatten().any(|&shape| {
                        scene
                            .collider_handle(shape)
                            .and_then(|id| scene.collider(id))
                            .is_none_or(|desc| !desc.enabled || desc.sensor)
                    })
                {
                    continue;
                }
                connections.push(
                    reading
                        .bodies
                        .map(|body| body.and_then(|id| handles.get(id.index()).copied().flatten())),
                );
            }
        }
        for sample in self.wheels.samples(scene) {
            if let Some(ground) = scene.collider(sample.ground) {
                connections.push([Some(sample.wheel), ground.parent]);
            }
        }
        crate::rigid_islands::RigidIslands::build(scene, connections)
    }

    /// Whether [`Self::contact_pairs`] still tells of the last step: a pose or a velocity set after it
    /// makes the list empty.
    pub fn contacts_are_current(&self) -> bool {
        self.contact_revision == Some(self.scene.stamp())
    }

    /// All substep samples grouped by stable collider pair; sum impulses, not instantaneous forces.
    pub fn contact_pairs(&self) -> Vec<ContactPair> {
        if !self.contacts_are_current() {
            return Vec::new();
        }
        self.solver_contact_pairs()
    }

    /// The solver's latest substep samples grouped by stable collider pair.
    fn solver_contact_pairs(&self) -> Vec<ContactPair> {
        let mut pairs = BTreeMap::new();
        for reading in self.solver.contact_forces() {
            let [Some(a), Some(b)] = reading
                .colliders
                .map(|i| i.and_then(|i| self.scene.collider_handle(i)))
            else {
                continue;
            };
            let pair = pairs.entry((a, b)).or_insert_with(|| ContactPair {
                colliders: [a, b],
                bodies: reading
                    .bodies
                    .map(|b| b.and_then(|i| self.scene.body_handle(i))),
                normal: reading.normal,
                points: Vec::new(),
            });
            pair.points.push(reading.clone());
        }
        pairs.into_values().collect()
    }
}
