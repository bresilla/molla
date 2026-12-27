use std::collections::{BTreeMap, BTreeSet};

use molla_core::{Error, Pack, Result, Unpack};
use molla_math::{Real, SpatialVector};
use molla_sim::State;
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{BodyActivationStamp, BodyHandle, RigidScene};

use super::RigidWorld;
use super::saved::Order;
use crate::rigid_islands::RigidIsland;
use crate::wheel_forces::WheelForces;

/// What a force callback asked for in one step, by body; bodies it left alone are absent.
pub(super) type Loads = BTreeMap<BodyHandle, SpatialVector>;

/// Automatic sleep thresholds in metres/second, radians/second and seconds.
///
/// A [`RigidWorld::step_with_forces`] callback runs every step for all bodies, sleeping
/// ones at zero speed. A group rests on the loads the callback gave when its quiet time
/// began. It wakes, or its quiet time starts again, once a load differs from those by
/// enough to bring the body to a sleep speed within the quiet time.
///
/// Limits: a body that only static friction holds can be set sliding by a smaller change
/// than that, and then stays asleep. Worlds with tracks or devices that need forces, and
/// callback steps with breakable joints, keep every body awake.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SleepSettings {
    pub linear_speed: Real,
    pub angular_speed: Real,
    pub quiet_time: Real,
}

impl Default for SleepSettings {
    fn default() -> Self {
        Self {
            linear_speed: 1.0e-4,
            angular_speed: 1.0e-4,
            quiet_time: 1.0,
        }
    }
}

#[derive(Clone)]
struct QuietWindow {
    island: RigidIsland,
    elapsed: Real,
    rest: Loads,
    watched: BTreeMap<BodyHandle, BodyActivationStamp>,
    wheels: (std::sync::Arc<()>, u64),
}

#[derive(Clone, Default)]
pub(super) struct Settling {
    settings: Option<SleepSettings>,
    windows: BTreeMap<BodyHandle, QuietWindow>,
    applied: Loads,
}

impl Settling {
    pub(super) fn clear_windows(&mut self) {
        self.windows.clear();
    }

    pub(super) fn enabled(&self) -> bool {
        self.settings.is_some()
    }

    pub(super) fn set_applied(&mut self, loads: Loads) {
        self.applied = loads;
    }

    /// The last step's callback loads on these bodies.
    pub(super) fn applied_to(&self, bodies: &[BodyHandle]) -> Loads {
        bodies
            .iter()
            .filter_map(|body| self.applied.get(body).map(|&load| (*body, load)))
            .collect()
    }

    /// Whether the change of load would bring one of the bodies to a sleep speed in the quiet time.
    pub(super) fn disturbed(
        &self,
        scene: &RigidScene,
        bodies: &[BodyHandle],
        rest: &Loads,
        now: &Loads,
    ) -> Result<bool> {
        let Some(settings) = self.settings else {
            return Ok(false);
        };
        let inverse_masses = scene.model().body_inv_mass.host()?;
        let inverse_inertias = scene.model().body_inv_inertia.host()?;
        let poses = scene.state().body_q.host()?;
        Ok(bodies.iter().any(|body| {
            let [from, to] =
                [rest, now].map(|loads| loads.get(body).copied().unwrap_or(SpatialVector::ZERO));
            if from == to {
                return false;
            }
            let i = scene.body_index(*body).expect("resting body").index();
            let linear = (to.linear - from.linear) * inverse_masses[i];
            let torque = poses[i].rotation.inverse() * (to.angular - from.angular);
            let angular = inverse_inertias[i] * torque;
            let held = linear.length() * settings.quiet_time <= settings.linear_speed
                && angular.length() * settings.quiet_time <= settings.angular_speed;
            !held
        }))
    }

    pub(super) fn reset_bodies(&mut self, bodies: &[BodyHandle]) {
        self.windows
            .retain(|_, window| !bodies.iter().any(|body| window.watched.contains_key(body)));
    }

    pub(super) fn retain_sleep_eligibility(
        &mut self,
        scene: &RigidScene,
        wheels: &WheelForces,
        island: &RigidIsland,
        rest: Loads,
    ) {
        let Some(settings) = self.settings else {
            return;
        };
        let watched = island
            .bodies
            .iter()
            .chain(&island.boundaries)
            .map(|&body| {
                (
                    body,
                    scene.activation_stamp(body).expect("wake island body"),
                )
            })
            .collect();
        self.windows.insert(
            island.bodies[0],
            QuietWindow {
                island: island.clone(),
                elapsed: settings.quiet_time,
                rest,
                watched,
                wheels: wheels.activation_stamp(),
            },
        );
    }

    pub(super) fn changed_inputs(
        &self,
        scene: &RigidScene,
        wheels: &WheelForces,
    ) -> BTreeSet<BodyHandle> {
        self.windows
            .iter()
            .filter_map(|(&root, window)| {
                (!wheels.matches_activation(&window.wheels)
                    || window
                        .watched
                        .iter()
                        .any(|(&body, stamp)| scene.activation_stamp(body).as_ref() != Some(stamp)))
                .then_some(root)
            })
            .collect()
    }
}

impl RigidWorld {
    /// Automatic sleep is disabled by default. Disabling it retains explicit sleepers.
    pub fn set_sleep_settings(&mut self, settings: Option<SleepSettings>) -> Result<()> {
        if settings.is_some_and(|s| {
            !s.linear_speed.is_finite()
                || s.linear_speed < 0.0
                || !s.angular_speed.is_finite()
                || s.angular_speed < 0.0
                || !s.quiet_time.is_finite()
                || s.quiet_time <= 0.0
        }) {
            return Err(Error::Solver("invalid automatic sleep settings".into()));
        }
        self.settling.settings = settings;
        self.settling.clear_windows();
        self.settling.applied.clear();
        Ok(())
    }

    pub fn sleep_settings(&self) -> Option<SleepSettings> {
        self.settling.settings
    }

    pub(super) fn finish_settling(&mut self, dt: Real, changed: &BTreeSet<BodyHandle>) {
        if let Some(settings) = self.settling.settings
            && let Err(error) = self.settle(dt, changed, settings)
        {
            self.settling.clear_windows();
            tracing::warn!(%error, "automatic sleep skipped");
        }
    }

    fn settle(
        &mut self,
        dt: Real,
        changed: &BTreeSet<BodyHandle>,
        settings: SleepSettings,
    ) -> Result<()> {
        let islands = self.islands()?;
        let driven = driven_bodies(&self.scene)?;
        let velocities = self.scene.state().body_qd.host()?;
        let forces = self.scene.state().body_f.host()?;
        let external = self.scene.control().body_external_f.host()?;
        let mut windows = BTreeMap::new();
        let mut ready = Vec::new();
        for island in islands.groups() {
            let root = island.bodies[0];
            if self.is_sleeping(root) {
                continue;
            }
            let quiet = island.bodies.iter().all(|&body| {
                let index = self.scene.body_index(body).unwrap().index();
                let v = velocities[index];
                v.linear.length() <= settings.linear_speed
                    && v.angular.length() <= settings.angular_speed
                    && forces[index] == SpatialVector::ZERO
                    && external[index] == SpatialVector::ZERO
                    && !driven.contains(&body)
                    && !self.wheels.transitioning(body)
            }) && island.boundaries.iter().all(|&body| {
                self.scene
                    .body_velocity(body)
                    .is_ok_and(|v| v == SpatialVector::ZERO)
                    && (!self.scene.body(body).is_some_and(|b| b.enabled)
                        || self
                            .scene
                            .kinematic_acceleration(body)
                            .ok()
                            .flatten()
                            .is_none_or(|a| a == SpatialVector::ZERO))
            });
            if !quiet {
                continue;
            }
            let mut previous = self
                .settling
                .windows
                .get(&root)
                .filter(|window| window.island == *island && !changed.contains(&root));
            if let Some(window) = previous
                && self.settling.disturbed(
                    &self.scene,
                    &island.bodies,
                    &window.rest,
                    &self.settling.applied,
                )?
            {
                previous = None;
            }
            let (before, rest) = match previous {
                Some(window) => (window.elapsed, window.rest.clone()),
                None => (0.0, self.settling.applied_to(&island.bodies)),
            };
            let elapsed = before + dt;
            if elapsed >= settings.quiet_time {
                ready.push(root);
            }
            windows.insert(
                root,
                QuietWindow {
                    island: island.clone(),
                    elapsed,
                    rest,
                    watched: BTreeMap::new(),
                    wheels: self.wheels.activation_stamp(),
                },
            );
        }
        if !ready.is_empty() {
            self.sleep_bodies(&ready)?;
            for root in ready {
                self.sleeping.rest_on(root, windows[&root].rest.clone());
            }
        }
        windows.retain(|&root, window| {
            if self.is_sleeping(root) {
                return false;
            }
            window.watched = window
                .island
                .bodies
                .iter()
                .chain(&window.island.boundaries)
                .map(|&body| (body, self.scene.activation_stamp(body).unwrap()))
                .collect();
            true
        });
        self.settling.windows = windows;
        Ok(())
    }
}

/// Runs a force callback on a clean buffer, so that its loads are known apart from the others.
pub(super) fn gather(
    scene: &RigidScene,
    state: &State,
    dt: Real,
    loads: &mut Vec<SpatialVector>,
    forces: &mut impl FnMut(&RigidScene, &State, Real, &mut [SpatialVector]) -> Result<()>,
) -> Result<()> {
    loads.clear();
    loads.resize(scene.model().body_count, SpatialVector::ZERO);
    forces(scene, state, dt, loads)
}

pub(super) fn by_body(scene: &RigidScene, loads: &[SpatialVector]) -> Loads {
    if loads.iter().all(|load| *load == SpatialVector::ZERO) {
        return Loads::new();
    }
    scene
        .bodies()
        .filter_map(|(body, _)| {
            let load = *loads.get(scene.body_index(body)?.index())?;
            (load != SpatialVector::ZERO).then_some((body, load))
        })
        .collect()
}

fn commanded(mode: u32, velocity: Real, position: Real, damping: Real, cap: Real) -> bool {
    cap > 0.0
        && ((matches!(mode, 2 | 3) && velocity != 0.0 && damping > 0.0)
            || (mode == 4 && position != 0.0))
}

fn driven_bodies(scene: &RigidScene) -> Result<BTreeSet<BodyHandle>> {
    let model = scene.model();
    let control = scene.control();
    let offsets = model.joint_dof_offset.host()?;
    let children = model.joint_child.host()?;
    let modes = control.joint_target_mode.host()?;
    let velocities = control.joint_target_vel.host()?;
    let positions = control.joint_target_pos.host()?;
    let damping = control.joint_target_kd.host()?;
    let caps = control.joint_motor_max_force.host()?;
    let effort = control.joint_force.host()?;
    let mut bodies = BTreeSet::new();
    for (joint, range) in offsets.windows(2).enumerate() {
        if (range[0] as usize..range[1] as usize).any(|i| {
            effort[i] != 0.0
                || commanded(modes[i], velocities[i], positions[i], damping[i], caps[i])
        }) && let Some(body) = scene.body_handle(molla_core::BodyId(children[joint] as u32))
        {
            bodies.insert(body);
        }
    }
    for (id, joint) in scene.loop_joints() {
        if !scene.joint_settings(id).is_some_and(|s| s.enabled) {
            continue;
        }
        let driven = JointAxis::ALL.iter().any(|&axis| {
            scene
                .joint_axis_settings(id, axis)
                .ok()
                .and_then(|s| s.motor)
                .is_some_and(|motor| {
                    commanded(
                        motor.mode as u32,
                        motor.target_velocity,
                        motor.target_position,
                        motor.damping,
                        motor.max_force,
                    )
                })
        });
        if driven {
            bodies.insert(joint.child);
            bodies.extend(joint.parent);
        }
    }
    Ok(bodies)
}

impl Settling {
    /// How long each group has been quiet, and the loads it rests on.
    pub(super) fn save(&self, order: &Order, pack: &mut Pack) {
        order.put_loads(pack, &self.applied);
        pack.whole(self.windows.len() as u64);
        for window in self.windows.values() {
            let island = &window.island;
            order.put_bodies(pack, island.bodies.iter());
            order.put_bodies(pack, island.boundaries.iter());
            pack.whole(island.articulations.len() as u64);
            for &articulation in &island.articulations {
                pack.whole(articulation as u64);
            }
            pack.reals(&[window.elapsed]);
            order.put_loads(pack, &window.rest);
            order.put_bodies(pack, window.watched.keys());
        }
    }

    /// Take the windows of [`Self::save`] as running in `scene`; the settings stay.
    pub(super) fn restore(
        &mut self,
        scene: &RigidScene,
        wheels: &WheelForces,
        order: &Order,
        unpack: &mut Unpack<'_>,
    ) -> Result<()> {
        self.applied = order.loads(unpack)?;
        self.windows.clear();
        for _ in 0..unpack.whole()? {
            let bodies = order.bodies(unpack)?;
            let boundaries = order.bodies(unpack)?;
            let articulations = (0..unpack.whole()?)
                .map(|_| Ok(unpack.whole()? as usize))
                .collect::<Result<Vec<_>>>()?;
            let [elapsed] = unpack.reals()?;
            let rest = order.loads(unpack)?;
            let watched = watched(scene, order.bodies(unpack)?);
            let root = *bodies
                .first()
                .ok_or_else(|| Error::Solver("saved quiet group without bodies".into()))?;
            self.windows.insert(
                root,
                QuietWindow {
                    island: RigidIsland {
                        bodies,
                        articulations,
                        boundaries,
                    },
                    elapsed,
                    rest,
                    watched,
                    wheels: wheels.activation_stamp(),
                },
            );
        }
        Ok(())
    }
}

/// The present stamps of `bodies`: a later edit of one of them shows as a difference.
pub(super) fn watched(
    scene: &RigidScene,
    bodies: Vec<BodyHandle>,
) -> BTreeMap<BodyHandle, BodyActivationStamp> {
    bodies
        .into_iter()
        .filter_map(|body| Some((body, scene.activation_stamp(body)?)))
        .collect()
}
