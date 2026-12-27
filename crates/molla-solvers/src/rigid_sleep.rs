use std::collections::{BTreeMap, BTreeSet};

use molla_core::{Error, Pack, Result, Unpack};
use molla_math::{Mat3, Real, SpatialVector};
use molla_sim::runtime::{
    BodyActivationStamp, BodyHandle, BodyKind, ColliderHandle, RigidScene, SceneStamp,
};
use molla_sim::{Contacts, ShapeFlags, State};

use super::RigidWorld;
use super::saved::Order;
use super::settling::{Loads, Settling, by_body, gather, watched};
use crate::rigid_islands::RigidIslands;
use crate::wheel_forces::{WheelForces, WheelSample};

#[derive(Clone)]
struct SleepingGroup {
    bodies: Vec<BodyHandle>,
    watched: BTreeMap<BodyHandle, BodyActivationStamp>,
    wheels: (std::sync::Arc<()>, u64),
    wheel_samples: Vec<WheelSample>,
    wheel_geometry: std::sync::Arc<crate::wheel_forces::SleepWheelGeometry>,
    geometry_stamp: SceneStamp,
    contacts: BTreeSet<[ColliderHandle; 2]>,
    rest: Loads,
}

impl SleepingGroup {
    fn valid(&self, scene: &RigidScene, wheels: &WheelForces) -> bool {
        wheels.matches_activation(&self.wheels)
            && self
                .watched
                .iter()
                .all(|(&body, stamp)| scene.activation_stamp(body).as_ref() == Some(stamp))
            && !self.bodies.iter().any(|&body| wheels.transitioning(body))
    }
}

#[derive(Clone, Default)]
pub(super) struct SleepingGroups {
    groups: BTreeMap<BodyHandle, SleepingGroup>,
    owners: BTreeMap<BodyHandle, BodyHandle>,
}

impl SleepingGroups {
    pub(super) fn clear(&mut self) {
        self.groups.clear();
        self.owners.clear();
    }

    pub(super) fn any_valid(&self, scene: &RigidScene, wheels: &WheelForces) -> bool {
        self.groups.values().any(|group| group.valid(scene, wheels))
    }

    fn contains(&self, body: BodyHandle) -> bool {
        self.owners.contains_key(&body)
    }

    pub(super) fn refresh(&mut self, scene: &RigidScene, wheels: &WheelForces) {
        self.groups.retain(|_, group| group.valid(scene, wheels));
        self.owners
            .retain(|_, group| self.groups.contains_key(group));
    }

    pub(super) fn acknowledge(&mut self, scene: &RigidScene) {
        for group in self.groups.values_mut() {
            for (body, stamp) in &mut group.watched {
                *stamp = scene
                    .activation_stamp(*body)
                    .expect("retained sleeping body");
            }
        }
    }

    #[cfg(feature = "gpu")]
    pub(super) fn held_wheel_samples(&self) -> Vec<WheelSample> {
        self.groups
            .values()
            .flat_map(|group| group.wheel_samples.iter().cloned())
            .collect()
    }

    #[cfg(feature = "gpu")]
    pub(super) fn gpu_groups(
        &self,
    ) -> impl Iterator<Item = (&[BodyHandle], &BTreeSet<[ColliderHandle; 2]>)> {
        self.groups
            .values()
            .map(|g| (g.bodies.as_slice(), &g.contacts))
    }

    pub(super) fn wake(&mut self, body: BodyHandle) {
        if let Some(owner) = self.owners.get(&body).copied()
            && let Some(group) = self.groups.remove(&owner)
        {
            for body in group.bodies {
                self.owners.remove(&body);
            }
        }
    }

    /// Set the callback loads a group rests on.
    pub(super) fn rest_on(&mut self, owner: BodyHandle, rest: Loads) {
        if let Some(group) = self.groups.get_mut(&owner) {
            group.rest = rest;
        }
    }

    fn rest_of(&self, bodies: &[BodyHandle]) -> Loads {
        bodies
            .iter()
            .filter_map(|body| {
                let group = self.groups.get(self.owners.get(body)?)?;
                group.rest.get(body).map(|&load| (*body, load))
            })
            .collect()
    }

    /// Wake the groups whose callback loads have left the ones they rest on.
    pub(super) fn wake_disturbed(
        &mut self,
        scene: &RigidScene,
        settling: &Settling,
        now: &Loads,
    ) -> Result<()> {
        let mut woken = Vec::new();
        for (&owner, group) in &self.groups {
            if settling.disturbed(scene, &group.bodies, &group.rest, now)? {
                woken.push(owner);
            }
        }
        for owner in woken {
            self.wake(owner);
        }
        Ok(())
    }

    pub(super) fn selection(
        &mut self,
        scene: &RigidScene,
        state: &State,
        graph: &RigidIslands,
    ) -> Result<(Vec<bool>, Vec<bool>)> {
        let velocities = state.body_qd.host()?;
        loop {
            let before = self.owners.len();
            for group in graph.groups() {
                if group.bodies.iter().any(|body| !self.contains(*body))
                    || group.boundaries.iter().any(|body| {
                        velocities[scene.body_index(*body).unwrap().index()] != SpatialVector::ZERO
                            || (scene.body(*body).is_some_and(|b| b.enabled)
                                && scene
                                    .kinematic_acceleration(*body)
                                    .ok()
                                    .flatten()
                                    .is_some_and(|a| a != SpatialVector::ZERO))
                    })
                {
                    for &body in &group.bodies {
                        self.wake(body);
                    }
                }
            }
            if self.owners.len() == before {
                break;
            }
        }
        let mut selected = vec![true; scene.model().body_count];
        let mut articulations = vec![true; scene.model().articulation_count];
        for group in graph.groups() {
            let awake = group.bodies.iter().any(|body| !self.contains(*body));
            for &body in &group.bodies {
                selected[scene.body_index(body).unwrap().index()] = awake;
            }
            for &art in &group.articulations {
                articulations[art] = awake;
            }
        }
        Ok((selected, articulations))
    }
}

impl RigidWorld {
    /// Explicit whole-island sleep status, invalidated immediately by watched input edits.
    pub fn is_sleeping(&self, body: BodyHandle) -> bool {
        self.sleeping
            .owners
            .get(&body)
            .and_then(|owner| self.sleeping.groups.get(owner))
            .is_some_and(|group| group.valid(&self.scene, &self.wheels))
    }

    /// Zero generalized velocities and sleep the body's complete dynamic dependency group.
    /// Moving kinematic boundaries and transitioning tyre pressures keep the group awake.
    pub fn sleep_body(&mut self, body: BodyHandle) -> Result<()> {
        self.sleep_bodies(&[body])
    }

    /// Atomically sleep the complete groups containing the requested dynamic bodies.
    pub fn sleep_bodies(&mut self, bodies: &[BodyHandle]) -> Result<()> {
        if bodies.iter().any(|body| self.scene.body(*body).is_none()) {
            return Err(invalid("unknown sleep body"));
        }
        let islands = self.islands()?;
        let mut sleeping = self.sleeping.clone();
        sleeping.refresh(&self.scene, &self.wheels);
        let mut groups = BTreeMap::new();
        for &body in bodies {
            let desc = self.scene.body(body).unwrap();
            if !desc.enabled || desc.kind != BodyKind::Dynamic {
                continue;
            }
            let group = islands
                .body_island(body)
                .ok_or_else(|| invalid("missing sleep island"))?;
            for &body in &group.bodies {
                sleeping.wake(body);
            }
            if group
                .bodies
                .iter()
                .any(|&body| self.wheels.transitioning(body))
                || group.boundaries.iter().any(|&body| {
                    self.scene
                        .body_velocity(body)
                        .is_ok_and(|velocity| velocity != SpatialVector::ZERO)
                })
            {
                continue;
            }
            groups.insert(group.bodies[0], group);
        }
        if groups.is_empty() {
            self.sleeping = sleeping;
            return Ok(());
        }
        let geometries = groups
            .iter()
            .map(|(&owner, group)| {
                Ok((
                    owner,
                    std::sync::Arc::new(self.wheels.sleep_geometry(&self.scene, &group.bodies)?),
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let mut next = self.scene.state().clone_host()?;
        let model = self.scene.model();
        let starts = model.articulation_start.host()?;
        let dofs = model.joint_dof_offset.host()?;
        for group in groups.values() {
            for &art in &group.articulations {
                let begin = dofs[starts[art] as usize] as usize;
                let end = dofs[starts[art + 1] as usize] as usize;
                next.joint_qd.host_mut()?[begin..end].fill(0.0);
            }
            for &body in &group.bodies {
                next.body_qd.host_mut()?[self.scene.body_index(body).unwrap().index()] =
                    SpatialVector::ZERO;
            }
        }
        molla_sim::eval_body_velocities(model, &mut next)?;
        self.scene.commit_step(next)?;
        sleeping.acknowledge(&self.scene);
        let pairs = self.contact_pairs();
        for group in groups.values() {
            let owner = group.bodies[0];
            let watched = group
                .bodies
                .iter()
                .chain(&group.boundaries)
                .map(|&body| (body, self.scene.activation_stamp(body).unwrap()))
                .collect();
            let wheel_samples = self
                .wheels
                .samples(&self.scene)
                .iter()
                .filter(|sample| group.bodies.contains(&sample.wheel))
                .cloned()
                .collect();
            let contacts = pairs
                .iter()
                .filter(|pair| {
                    pair.bodies
                        .iter()
                        .flatten()
                        .any(|body| group.bodies.contains(body))
                        && pair.colliders.iter().all(|&collider| {
                            self.scene
                                .collider(collider)
                                .is_some_and(|c| c.enabled && !c.sensor)
                        })
                        && pair.points.iter().any(|point| point.penetration >= 0.0)
                })
                .map(|pair| canonical_pair(pair.colliders))
                .collect();
            sleeping.groups.insert(
                owner,
                SleepingGroup {
                    bodies: group.bodies.clone(),
                    watched,
                    wheels: self.wheels.activation_stamp(),
                    wheel_samples,
                    wheel_geometry: geometries[&owner].clone(),
                    geometry_stamp: self.scene.stamp(),
                    contacts,
                    rest: self.settling.applied_to(&group.bodies),
                },
            );
            for &body in &group.bodies {
                sleeping.owners.insert(body, owner);
            }
        }
        self.sleeping = sleeping;
        Ok(())
    }

    /// Wake dynamic dependents of a dynamic body or an immovable boundary.
    pub fn wake_body(&mut self, body: BodyHandle) -> Result<()> {
        self.wake_body_with_strength(body, true)
    }

    /// Wake dependents; strong wakes restart quiet time, weak wakes retain sleep eligibility.
    pub fn wake_body_with_strength(&mut self, body: BodyHandle, strong: bool) -> Result<()> {
        let graph = self.islands()?;
        let mut affected = graph.affected_bodies(&[body])?;
        affected.extend(
            self.sleeping
                .groups
                .values()
                .filter(|group| group.watched.contains_key(&body))
                .flat_map(|group| group.bodies.iter().copied()),
        );
        if strong {
            self.settling.reset_bodies(&affected);
            self.settling.reset_bodies(&[body]);
        } else {
            for island in graph.groups() {
                if island.bodies.iter().any(|body| affected.contains(body))
                    && island.bodies.iter().all(|&body| self.is_sleeping(body))
                {
                    self.settling.retain_sleep_eligibility(
                        &self.scene,
                        &self.wheels,
                        island,
                        self.sleeping.rest_of(&island.bodies),
                    );
                }
            }
        }
        for body in affected {
            self.sleeping.wake(body);
        }
        Ok(())
    }

    pub(super) fn step_sleeping(
        &mut self,
        dt: Real,
        mut excluded: impl FnMut(Option<BodyHandle>, Option<BodyHandle>) -> bool,
        mut forces: impl FnMut(&RigidScene, &State, Real, &mut [SpatialVector]) -> Result<()>,
    ) -> Result<()> {
        self.contact_revision = None;
        self.wheels.invalidate();
        if !dt.is_finite() || dt <= 0.0 {
            return Err(invalid("step dt must be positive and finite"));
        }
        self.quarantined = self.scene.quarantine_non_finite()?;
        let joint_islands = self.joint_islands()?;
        let scene = &self.scene;
        let mut sleeping = self.sleeping.clone();
        sleeping.refresh(scene, &self.wheels);
        self.pipeline
            .set_extra_shape_exclusions(self.wheels.prepare(scene)?);
        let mut wake = Vec::new();
        for (&owner, group) in &mut sleeping.groups {
            if group.geometry_stamp != scene.stamp() {
                let geometry = self.wheels.sleep_geometry(scene, &group.bodies)?;
                if geometry != *group.wheel_geometry {
                    if group.wheel_samples.iter().any(|sample| {
                        excluded(
                            Some(sample.wheel),
                            scene.collider(sample.ground).and_then(|c| c.parent),
                        )
                    }) {
                        wake.push(owner);
                        continue;
                    }
                    group.wheel_samples =
                        self.wheels
                            .observe_sleeping(scene, &group.bodies, &mut excluded)?;
                    for sample in &group.wheel_samples {
                        if let Some(parent) = scene.collider(sample.ground).and_then(|c| c.parent) {
                            group.watched.insert(
                                parent,
                                scene.activation_stamp(parent).expect("terrain parent"),
                            );
                        }
                    }
                    group.wheel_geometry = std::sync::Arc::new(geometry);
                }
                group.geometry_stamp = scene.stamp();
            }
        }
        for owner in wake {
            sleeping.wake(owner);
        }
        let held: Vec<_> = sleeping
            .groups
            .values()
            .flat_map(|group| group.wheel_samples.iter().cloned())
            .collect();
        let mut wheel_step = self.wheels.begin_sleeping_step(&held);
        let handles = dense_handles(scene)?;
        let mut connections = Vec::new();
        for (body, desc) in scene.bodies() {
            if desc.enabled
                && desc.kind == BodyKind::Dynamic
                && let Some(wheel) = self.wheels.descriptor(body)
                && scene
                    .body(wheel.heading_body)
                    .is_some_and(|body| body.enabled)
                && scene.joint_index(wheel.spin_joint).is_some()
            {
                connections.push([Some(body), Some(wheel.heading_body)]);
            }
        }
        let excluded = std::cell::RefCell::new(&mut excluded);
        let mut graph_cache: Option<(Vec<[Option<BodyHandle>; 2]>, RigidIslands)> = None;
        let wheels = &mut self.wheels;
        let devices = std::cell::RefCell::new(&mut self.devices);
        let weight = 1.0 / self.solver.substeps.max(1) as Real;
        let mut substep = 0usize;
        let settling = &self.settling;
        let mut loads = Vec::new();
        let mut next = scene.model().state()?;
        let mut readings = super::ConstraintReadings::default();
        let capture = self.reaction_readout;
        let mut reaction_frame = crate::joint_reactions::ReactionFrame::default();
        let mut reaction_substep = 0usize;
        let compliant = std::cell::RefCell::new(Vec::new());
        let loop_rows = std::cell::RefCell::new(Vec::new());
        let bounds = self.bounds.prepare(scene);
        let common = crate::mixed_constraints::needed(scene)?;
        let contact_impacts = self.solver.contact_impacts;
        let impacts = std::cell::RefCell::new(self.impacts.clone());
        self.solver.step_with_active_constraints(
            scene.model(),
            scene.state(),
            scene.control(),
            &mut self.pipeline,
            &mut self.contacts,
            dt,
            &mut next,
            |a, b| {
                excluded.borrow_mut()(
                    a.map(|id| handles[id.index()]),
                    b.map(|id| handles[id.index()]),
                )
            },
            |state, contacts, sub_dt, wrenches, mass_seed| {
                gather(scene, state, sub_dt, &mut loads, &mut forces)?;
                sleeping.wake_disturbed(scene, settling, &by_body(scene, &loads))?;
                let mut edges = connections.clone();
                let present = contact_edges(scene, contacts, &handles, &mut edges, &mut sleeping)?;
                let changed: Vec<_> = sleeping
                    .groups
                    .values()
                    .filter(|group| {
                        !group.contacts.is_subset(&present)
                            || group.wheel_samples.iter().any(|sample| {
                                excluded.borrow_mut()(
                                    Some(sample.wheel),
                                    scene
                                        .collider(sample.ground)
                                        .and_then(|ground| ground.parent),
                                )
                            })
                    })
                    .map(|group| group.bodies[0])
                    .collect();
                for body in changed {
                    sleeping.wake(body);
                }
                edges.sort_unstable();
                edges.dedup();
                if graph_cache
                    .as_ref()
                    .is_none_or(|(previous, _)| previous != &edges)
                {
                    let graph = RigidIslands::build(scene, edges.iter().copied())?;
                    graph_cache = Some((edges, graph));
                }
                let graph = &graph_cache.as_ref().unwrap().1;
                let (selected, articulations) = sleeping.selection(scene, state, graph)?;
                let any_awake = graph
                    .groups()
                    .iter()
                    .any(|group| group.bodies.iter().any(|body| !sleeping.contains(*body)));
                damping(scene, state, sub_dt, wrenches, &selected)?;
                let mut response =
                    crate::articulated_response::ArticulatedResponse::new(scene.model(), state);
                wheels.apply_selected(
                    scene,
                    &mut response,
                    sub_dt,
                    wrenches,
                    &mut wheel_step,
                    |a, b| excluded.borrow_mut()(a, b),
                    Some(&selected),
                )?;
                let mut rows = loop_rows.borrow_mut();
                rows.clear();
                let reactions = if any_awake {
                    crate::loop_forces::apply_selected(
                        scene,
                        &joint_islands,
                        &mut response,
                        sub_dt,
                        wrenches,
                        &mut rows,
                        Some(&selected),
                    )?
                } else {
                    Vec::new()
                };
                drop(rows);
                devices
                    .borrow_mut()
                    .record_reactions(&reactions, weight, substep == 0);
                if capture {
                    *compliant.borrow_mut() = reactions;
                }
                substep += 1;
                for ((wrench, &load), &awake) in wrenches.iter_mut().zip(&loads).zip(&selected) {
                    if awake && load != SpatialVector::ZERO {
                        *wrench = *wrench + load;
                    }
                }
                if contact_impacts {
                    impacts.borrow_mut().prepare(scene, state, contacts)?;
                }
                response.export_mass(mass_seed)?;
                Ok(articulations)
            },
            Some(&bounds),
            common,
            |solver, input, output, sub_dt, selected, mass_seed| {
                let anchor = solver
                    .anchors_momentum()
                    .then(|| crate::rigid_momentum::anchor(scene.model(), output, Some(selected)))
                    .transpose()?;
                let (mut next_readings, position_reference) = solver.correct_substep_cpu(
                    &mut impacts.borrow_mut(),
                    scene,
                    input,
                    output,
                    sub_dt,
                    mass_seed,
                    common,
                    Some(selected),
                    &loop_rows.borrow(),
                )?;
                // Devices record the continued loop rows' reactions.
                if !next_readings.loops.is_empty() {
                    devices
                        .borrow_mut()
                        .record_reactions(&next_readings.loops, weight, false);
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
                        Some(selected),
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
                        Some(selected),
                        solver.staged_trace(),
                        solver.refinement(),
                    )?;
                } else if let Some(anchor) = &anchor {
                    anchor.restore(scene.model(), input, output)?;
                }
                crate::distance_constraints::refresh_readings(scene, output, &mut next_readings)?;
                readings.accumulate(next_readings, weight, dt);
                Ok(())
            },
        )?;
        self.scene.commit_step(next)?;
        self.impacts = impacts.into_inner();
        self.impacts.record_published(&self.scene);
        self.row_stats = self.solver.take_row_stats();
        self.row_stats.absorb(readings.rows);
        self.distance_readings = readings.distance;
        self.cone_readings = readings.cones;
        self.distance_stamp = Some(self.scene.dynamics_stamp());
        if capture {
            self.reaction_frame = reaction_frame;
        }
        sleeping.acknowledge(&self.scene);
        self.sleeping = sleeping;
        self.settling.set_applied(by_body(&self.scene, &loads));
        self.wheels.publish(&self.scene, wheel_step);
        self.contacts_current();
        Ok(())
    }
}

fn dense_handles(scene: &RigidScene) -> Result<Vec<BodyHandle>> {
    let mut indexed: Vec<_> = scene
        .bodies()
        .map(|(body, _)| {
            scene
                .body_index(body)
                .map(|index| (index.index(), body))
                .ok_or_else(|| invalid("missing activation body"))
        })
        .collect::<Result<_>>()?;
    indexed.sort_unstable_by_key(|entry| entry.0);
    Ok(indexed.into_iter().map(|(_, body)| body).collect())
}

fn contact_edges(
    scene: &RigidScene,
    contacts: &Contacts,
    handles: &[BodyHandle],
    edges: &mut Vec<[Option<BodyHandle>; 2]>,
    sleeping: &mut SleepingGroups,
) -> Result<BTreeSet<[ColliderHandle; 2]>> {
    let a = contacts.a_index.host()?;
    let b = contacts.b_index.host()?;
    let sa = contacts.a_shape.host()?;
    let sb = contacts.b_shape.host()?;
    let depth = contacts.depth.host()?;
    let flags = scene.model().shape_flags.host()?;
    let mut present = BTreeSet::new();
    for i in 0..contacts.count as usize {
        if depth[i] < 0.0
            || [sa[i], sb[i]].into_iter().any(|shape| {
                shape != u32::MAX
                    && (flags[shape as usize] & ShapeFlags::SENSOR != 0
                        || flags[shape as usize] & ShapeFlags::COLLIDES == 0)
            })
        {
            continue;
        }
        let bodies = [a[i], b[i]].map(|body| (body != u32::MAX).then(|| handles[body as usize]));
        if let [Some(a), Some(b)] =
            [sa[i], sb[i]].map(|shape| scene.collider_handle(molla_core::ShapeId(shape)))
        {
            let pair = canonical_pair([a, b]);
            present.insert(pair);
            for body in bodies.into_iter().flatten() {
                if sleeping
                    .owners
                    .get(&body)
                    .and_then(|owner| sleeping.groups.get(owner))
                    .is_some_and(|group| !group.contacts.contains(&pair))
                {
                    sleeping.wake(body);
                }
            }
        }
        edges.push(bodies);
    }
    Ok(present)
}

fn canonical_pair(mut pair: [ColliderHandle; 2]) -> [ColliderHandle; 2] {
    pair.sort_unstable();
    pair
}

fn damping(
    scene: &RigidScene,
    state: &State,
    dt: Real,
    forces: &mut [SpatialVector],
    selected: &[bool],
) -> Result<()> {
    let poses = state.body_q.host()?;
    let velocities = state.body_qd.host()?;
    let masses = scene.model().body_mass.host()?;
    let inertias = scene.model().body_inertia.host()?;
    for (body, desc) in scene.bodies() {
        let i = scene.body_index(body).unwrap().index();
        if !selected[i] || !desc.enabled || desc.kind != BodyKind::Dynamic {
            continue;
        }
        let coefficient = |d: Real| if d > 0.0 { 1.0 / (1.0 / d + dt) } else { 0.0 };
        let rotation = Mat3::from_quat(poses[i].rotation);
        forces[i].linear -= velocities[i].linear * (masses[i] * coefficient(desc.linear_damping));
        forces[i].angular -= (rotation * inertias[i] * rotation.transpose())
            * velocities[i].angular
            * coefficient(desc.angular_damping);
    }
    Ok(())
}

fn invalid(message: &str) -> Error {
    Error::Solver(message.into())
}

impl SleepingGroups {
    /// The groups that sleep now, and what they rest on.
    pub(super) fn save(
        &self,
        scene: &RigidScene,
        wheels: &WheelForces,
        order: &Order,
        pack: &mut Pack,
    ) {
        let groups: Vec<_> = self
            .groups
            .values()
            .filter(|group| group.valid(scene, wheels))
            .collect();
        pack.whole(groups.len() as u64);
        for group in groups {
            order.put_bodies(pack, group.bodies.iter());
            order.put_bodies(pack, group.watched.keys());
            order.put_pairs(pack, &group.contacts);
            order.put_loads(pack, &group.rest);
        }
    }

    /// Let the groups of [`Self::save`] sleep in `scene`.
    pub(super) fn restore(
        &mut self,
        scene: &RigidScene,
        wheels: &WheelForces,
        order: &Order,
        unpack: &mut Unpack<'_>,
    ) -> Result<()> {
        self.clear();
        for _ in 0..unpack.whole()? {
            let bodies = order.bodies(unpack)?;
            let owner = *bodies
                .first()
                .ok_or_else(|| invalid("saved sleeping group without bodies"))?;
            for &body in &bodies {
                self.owners.insert(body, owner);
            }
            self.groups.insert(
                owner,
                SleepingGroup {
                    watched: watched(scene, order.bodies(unpack)?),
                    wheels: wheels.activation_stamp(),
                    wheel_samples: Vec::new(),
                    wheel_geometry: std::sync::Arc::new(wheels.sleep_geometry(scene, &bodies)?),
                    geometry_stamp: scene.stamp(),
                    contacts: order.pairs(unpack)?,
                    rest: order.loads(unpack)?,
                    bodies,
                },
            );
        }
        Ok(())
    }
}
