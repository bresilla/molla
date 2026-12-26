//! Continuous-belt force elements evaluated at collision-refreshed CPU substeps.

use std::collections::{BTreeMap, BTreeSet};

use molla_core::{Error, Result};
use molla_math::{Real, SpatialVector, Vec3};
use molla_sim::runtime::{BodyHandle, BodyKind, ColliderHandle, JointHandle, RigidScene};
use molla_sim::{Contacts, JointType};
use molla_vehicle::track::{TrackMaterial, TrackMotor};

use crate::articulated_response::ArticulatedResponse;
#[cfg(feature = "gpu")]
use crate::penalty_contact::ContactForce;

#[derive(Clone, Debug)]
pub struct TrackDesc {
    pub carrier: BodyHandle,
    pub sprocket: BodyHandle,
    pub spin_joint: JointHandle,
    pub contact_colliders: Vec<ColliderHandle>,
    pub local_axle: Vec3,
    pub local_forward: Vec3,
    pub pitch_radius: Real,
    pub material: TrackMaterial,
    pub motor: TrackMotor,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TrackSample {
    pub angular_velocity: Real,
    pub travel: Real,
    pub motor_torque: Real,
    pub longitudinal_force: Real,
    pub normal_load: Real,
    pub contacts: usize,
}

#[derive(Clone)]
struct Track {
    desc: TrackDesc,
    speed: Real,
    drive_torque: Real,
    sample: TrackSample,
}

#[derive(Clone, Default)]
pub struct TrackForces {
    tracks: BTreeMap<BodyHandle, Track>,
    /// Readings of the contacts the track law owned in the latest substep,
    /// each carrying the law force.
    #[cfg(feature = "gpu")]
    law_readings: Vec<ContactForce>,
}

impl TrackDesc {
    fn validate(&self, scene: &RigidScene) -> Result<()> {
        let joint = scene.joint(self.spin_joint);
        if !self.pitch_radius.is_finite()
            || self.pitch_radius <= 0.0
            || !self.local_axle.is_normalized()
            || !self.local_forward.is_normalized()
            || self.local_axle.dot(self.local_forward).abs() > 1.0e-6
            || !self.material.is_valid()
            || !self.motor.is_valid()
            || self.carrier == self.sprocket
            || self.contact_colliders.is_empty()
            || [self.carrier, self.sprocket].iter().any(|&id| {
                scene
                    .body(id)
                    .is_none_or(|b| !b.enabled || b.kind != BodyKind::Dynamic)
            })
            || joint.is_none_or(|j| {
                j.kind != JointType::Revolute
                    || j.parent != Some(self.carrier)
                    || j.child != self.sprocket
                    || (j.frame_parent.rotation * j.axis)
                        .dot(self.local_axle)
                        .abs()
                        < 1.0 - 1.0e-6
            })
            || scene
                .joint_settings(self.spin_joint)
                .is_none_or(|s| !s.enabled)
            || self.contact_colliders.iter().any(|&id| {
                scene
                    .collider(id)
                    .is_none_or(|c| !c.enabled || c.sensor || c.parent != Some(self.carrier))
            })
        {
            return Err(Error::Build(
                "invalid track descriptor or inactive track handles".into(),
            ));
        }
        Ok(())
    }
}

impl TrackForces {
    pub fn insert(&mut self, scene: &RigidScene, desc: TrackDesc) -> Result<()> {
        desc.validate(scene)?;
        if self.tracks.iter().any(|(&id, t)| {
            id != desc.sprocket
                && desc
                    .contact_colliders
                    .iter()
                    .any(|c| t.desc.contact_colliders.contains(c))
        }) {
            return Err(Error::Build(
                "track contact collider already registered".into(),
            ));
        }
        self.tracks.insert(
            desc.sprocket,
            Track {
                desc,
                speed: 0.0,
                drive_torque: 0.0,
                sample: TrackSample::default(),
            },
        );
        Ok(())
    }

    pub fn set_speed(&mut self, sprocket: BodyHandle, speed: Real) -> Result<()> {
        if !speed.is_finite() {
            return Err(Error::Build("non-finite track speed".into()));
        }
        self.tracks
            .get_mut(&sprocket)
            .ok_or_else(|| Error::Build("missing track sprocket".into()))?
            .speed = speed;
        Ok(())
    }

    /// Axle torque that another element, such as a driveline, applies between
    /// the sprocket and its carrier in each coming substep after the tracks;
    /// the track solve predicts the sprocket with it.
    pub fn set_drive_torque(&mut self, sprocket: BodyHandle, torque: Real) -> Result<()> {
        if !torque.is_finite() {
            return Err(Error::Build("non-finite track drive torque".into()));
        }
        self.tracks
            .get_mut(&sprocket)
            .ok_or_else(|| Error::Build("missing track sprocket".into()))?
            .drive_torque = torque;
        Ok(())
    }

    pub fn sample(&self, scene: &RigidScene, sprocket: BodyHandle) -> Option<TrackSample> {
        let track = self.tracks.get(&sprocket)?;
        track.desc.validate(scene).ok()?;
        Some(track.sample)
    }

    pub fn descriptor(&self, sprocket: BodyHandle) -> Option<&TrackDesc> {
        self.tracks.get(&sprocket).map(|t| &t.desc)
    }

    pub fn remove(&mut self, sprocket: BodyHandle) -> bool {
        self.tracks.remove(&sprocket).is_some()
    }

    pub fn clear(&mut self) {
        self.tracks.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    pub(crate) fn prepare(&mut self, scene: &RigidScene) {
        self.tracks
            .retain(|_, track| track.desc.validate(scene).is_ok());
    }

    /// Normal stiffness and damping of one contact collider of each track: the
    /// weight of the articulation that carries the track, shared evenly over
    /// the contact colliders of all its tracks, on [`TrackMaterial::support`].
    fn support(
        &self,
        scene: &RigidScene,
        home: &[Option<usize>],
        masses: &[Real],
        gravity: Real,
    ) -> BTreeMap<BodyHandle, [Real; 2]> {
        let index = |b: BodyHandle| scene.body_index(b).unwrap().index();
        self.tracks
            .iter()
            .map(|(&id, track)| {
                let carrier = index(track.desc.carrier);
                let (mass, colliders) = match home[carrier] {
                    Some(art) => (
                        (0..masses.len())
                            .filter(|&b| home[b] == Some(art))
                            .map(|b| masses[b])
                            .sum::<Real>(),
                        self.tracks
                            .values()
                            .filter(|t| home[index(t.desc.carrier)] == Some(art))
                            .map(|t| t.desc.contact_colliders.len())
                            .sum::<usize>(),
                    ),
                    None => (
                        masses[carrier] + masses[index(track.desc.sprocket)],
                        track.desc.contact_colliders.len(),
                    ),
                };
                let load = mass * gravity / colliders.max(1) as Real;
                (id, track.desc.material.support(load, gravity))
            })
            .collect()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn take_law_readings(&mut self) -> Vec<ContactForce> {
        std::mem::take(&mut self.law_readings)
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn contact_shape_owners(&self, scene: &RigidScene) -> Vec<u32> {
        if self.tracks.is_empty() || scene.model().shape_count == 0 {
            return Vec::new();
        }
        let mut owners = vec![0u32; scene.model().shape_count];
        for (index, track) in self.tracks.values().enumerate() {
            let tag = (index + 1) as u32;
            for &collider in &track.desc.contact_colliders {
                for &shape in scene.collider_indices(collider).unwrap_or_default() {
                    if let Some(slot) = owners.get_mut(shape.index()) {
                        *slot = tag;
                    }
                }
            }
        }
        owners
    }

    pub(crate) fn apply(
        &mut self,
        scene: &RigidScene,
        response: &mut ArticulatedResponse<'_>,
        contacts: &mut Contacts,
        dt: Real,
        wrenches: &mut [SpatialVector],
    ) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }
        let shapes_a = contacts.a_shape.host()?.to_vec();
        let shapes_b = contacts.b_shape.host()?.to_vec();
        let owners: Vec<_> = (0..contacts.count as usize)
            .map(|i| {
                let pair = [shapes_a[i], shapes_b[i]]
                    .map(|s| scene.collider_handle(molla_core::ShapeId::from_index(s as usize)));
                self.tracks.iter().find_map(|(&id, t)| {
                    let owned =
                        pair.map(|c| c.is_some_and(|c| t.desc.contact_colliders.contains(&c)));
                    if owned[0] == owned[1] {
                        None
                    } else {
                        Some((id, if owned[0] { 0 } else { 1 }, pair))
                    }
                })
            })
            .collect();
        // Contacts of a belt against anything but its own machine belong to
        // the track law, which solves their normal and friction below.
        let ends = [
            contacts.a_index.host()?.to_vec(),
            contacts.b_index.host()?.to_vec(),
        ];
        let owned: Vec<bool> = owners
            .iter()
            .enumerate()
            .map(|(i, owner)| {
                owner.as_ref().is_some_and(|(id, side, _)| {
                    let d = &self.tracks[id].desc;
                    [d.carrier, d.sprocket].iter().all(|&body| {
                        scene.body_index(body).map(|b| b.index() as u32) != Some(ends[1 - side][i])
                    })
                })
            })
            .collect();
        contacts.law_force.clear();
        contacts
            .law_force
            .extend(owned.iter().map(|&o| o.then_some(Vec3::ZERO)));
        let state = response.state();
        let model = scene.model();
        let poses = state.body_q.host()?;
        let velocities = state.body_qd.host()?;
        let com = model.body_com.host()?;
        let mut scratch = vec![SpatialVector::ZERO; model.body_count];
        let loads =
            crate::penalty_contact::eval_penalty_contacts(model, state, contacts, &mut scratch)?;
        let gravity = scene.gravity();
        let masses = model.body_mass.host()?;
        let home = (0..model.body_count)
            .map(|b| Ok(response.locate(b)?.map(|(art, _)| art)))
            .collect::<Result<Vec<_>>>()?;
        let support = self.support(scene, &home, masses, gravity.length());
        let mut motors = Vec::new();
        let mut rows = Vec::new();
        for (&id, track) in &mut self.tracks {
            let d = &track.desc;
            let carrier = scene.body_index(d.carrier).unwrap().index();
            let rotor = scene.body_index(d.sprocket).unwrap().index();
            let touching: Vec<usize> = (0..loads.len())
                .filter(|&i| {
                    owned[i]
                        && owners[i].as_ref().is_some_and(|(owner, _, _)| *owner == id)
                        && loads[i].acted
                        && loads[i].penetration > 0.0
                })
                .collect();
            let mut points = BTreeMap::new();
            for &i in &touching {
                let (_, side, pair) = owners[i].as_ref().unwrap();
                *points.entry(pair[*side]).or_insert(0usize) += 1;
            }
            let [stiffness, damping] = support[&id];
            let axle = poses[carrier].rotation * d.local_axle;
            let forward = poses[carrier].rotation * d.local_forward;
            let omega = (velocities[rotor].angular - velocities[carrier].angular).dot(axle);
            let pair = vec![
                (rotor, SpatialVector::new(Vec3::ZERO, axle)),
                (carrier, SpatialVector::new(Vec3::ZERO, -axle)),
            ];
            let g = response.generalized(&pair)?;
            let y = response.solve_generalized(&g)?;
            let travel = track.sample.travel + omega * d.pitch_radius * dt;
            track.sample = TrackSample {
                angular_velocity: omega,
                travel,
                ..Default::default()
            };
            let motor = motors.len();
            motors.push(Motor {
                id,
                drive: track.drive_torque,
                pair,
                g,
                y,
                error: track.speed / d.pitch_radius - omega,
                gain: d.motor.speed_gain,
                cap: d.motor.cap(omega),
            });
            for &i in &touching {
                let (_, side, pair) = owners[i].as_ref().unwrap();
                let load = &loads[i];
                let other = 1 - side;
                let ground = load.bodies[other].map(|b| b.index());
                let normal = if *side == 0 {
                    -load.normal
                } else {
                    load.normal
                };
                let [stiffness, damping] = if stiffness > 0.0 {
                    [stiffness, damping].map(|v| v / points[&pair[*side]] as Real)
                } else {
                    let material = crate::penalty_contact::pair_material(
                        model,
                        load.colliders.map(|s| s.map(|s| s.index())),
                    );
                    [material.stiffness, material.damping]
                };
                if !(stiffness > 0.0 && (stiffness * dt + damping).is_finite()) {
                    continue;
                }
                // A belt face whose normal runs along the travel has no belt
                // direction and slides without friction.
                let (long, grip) = match (forward - normal * forward.dot(normal)).try_normalize() {
                    Some(long) => (long, 1.0),
                    None => (normal.any_orthonormal_vector(), 0.0),
                };
                let lateral = normal.cross(long);
                let arm = load.point - poses[carrier].transform_point(com[carrier]);
                let ground_arm = ground.map(|g| load.point - poses[g].transform_point(com[g]));
                let mut relative =
                    velocities[carrier].linear + velocities[carrier].angular.cross(arm);
                if let Some(g) = ground {
                    relative -=
                        velocities[g].linear + velocities[g].angular.cross(ground_arm.unwrap());
                }
                let along = |direction: Vec3, sprocket: Real| {
                    let mut wrench = vec![(
                        carrier,
                        SpatialVector::new(
                            direction,
                            arm.cross(direction) + axle * (sprocket * d.pitch_radius),
                        ),
                    )];
                    if sprocket != 0.0 {
                        wrench.push((
                            rotor,
                            SpatialVector::new(Vec3::ZERO, -axle * (sprocket * d.pitch_radius)),
                        ));
                    }
                    if let (Some(g), Some(ground_arm)) = (ground, ground_arm) {
                        wrench.push((
                            g,
                            SpatialVector::new(-direction, ground_arm.cross(-direction)),
                        ));
                    }
                    wrench
                };
                let axes = [along(normal, 0.0), along(long, 1.0), along(lateral, 0.0)];
                let g = [
                    response.generalized(&axes[0])?,
                    response.generalized(&axes[1])?,
                    response.generalized(&axes[2])?,
                ];
                let y = [
                    response.solve_generalized(&g[0])?,
                    response.solve_generalized(&g[1])?,
                    response.solve_generalized(&g[2])?,
                ];
                rows.push(Row {
                    motor,
                    contact: i,
                    side: *side,
                    wrenches: axes,
                    directions: [normal, long, lateral],
                    rhs: [
                        -relative.dot(normal),
                        omega * d.pitch_radius - relative.dot(long),
                        -relative.dot(lateral),
                    ],
                    g,
                    y,
                    stiffness,
                    damping,
                    spring: stiffness * load.penetration,
                    mu: grip
                        * pair[other]
                            .and_then(|c| scene.collider(c))
                            .map_or(0.0, |c| c.friction),
                    material: d.material,
                });
            }
        }
        let arts: BTreeSet<usize> = motors
            .iter()
            .flat_map(|m| m.g.keys())
            .chain(rows.iter().flat_map(|r| r.g.iter().flat_map(|g| g.keys())))
            .copied()
            .collect();
        let mut known = Vec::new();
        for body in 0..model.body_count {
            if home[body].is_some_and(|art| arts.contains(&art)) {
                let weight = SpatialVector::new(gravity * masses[body], Vec3::ZERO);
                known.push((body, weight + scratch[body] + wrenches[body]));
            }
        }
        for motor in &motors {
            known.extend(motor.pair.iter().map(|&(body, w)| {
                (
                    body,
                    SpatialVector::new(w.linear * motor.drive, w.angular * motor.drive),
                )
            }));
        }
        let known = response.generalized(&known)?;
        let drift = response.solve_generalized(&known)?;
        for motor in &mut motors {
            motor.error -= dt * dot(&motor.g, &drift);
        }
        for row in &mut rows {
            for axis in 0..3 {
                row.rhs[axis] -= dt * dot(&row.g[axis], &drift);
            }
        }
        let solution = solve_tracks(&rows, &motors, dt);
        let mut samples = BTreeMap::new();
        for (motor, &torque) in motors.iter().zip(&solution.torques) {
            add_scaled(wrenches, &motor.pair, torque);
            samples.insert(motor.id, (torque, 0.0, 0.0, 0usize));
        }
        for (row, force) in rows.iter().zip(&solution.forces) {
            let mut on_belt = Vec3::ZERO;
            for axis in 0..3 {
                add_scaled(wrenches, &row.wrenches[axis], force[axis]);
                on_belt += row.directions[axis] * force[axis];
            }
            contacts.law_force[row.contact] = Some(if row.side == 1 { on_belt } else { -on_belt });
            let s = samples.get_mut(&motors[row.motor].id).unwrap();
            s.1 += force[1];
            s.2 += force[0];
            s.3 += usize::from(force[0] > 0.0);
        }
        for (id, (torque, force, load, count)) in samples {
            let sample = &mut self.tracks.get_mut(&id).unwrap().sample;
            sample.motor_torque = torque;
            sample.longitudinal_force = force;
            sample.normal_load = load;
            sample.contacts = count;
        }
        #[cfg(feature = "gpu")]
        {
            self.law_readings = loads
                .into_iter()
                .zip(&contacts.law_force)
                .filter_map(|(mut reading, law)| {
                    let law = law.filter(|_| reading.acted)?;
                    reading.normal_force = law.dot(reading.normal);
                    reading.force_on_b = law;
                    reading.sample_dt = dt;
                    reading.normal_impulse = reading.normal_force * dt;
                    Some(reading)
                })
                .collect();
        }
        Ok(())
    }
}

fn add_scaled(wrenches: &mut [SpatialVector], forces: &[(usize, SpatialVector)], scale: Real) {
    for &(body, force) in forces {
        wrenches[body].linear += force.linear * scale;
        wrenches[body].angular += force.angular * scale;
    }
}

type Generalized = BTreeMap<usize, Vec<Real>>;

/// Sprocket speed servo of one track.
struct Motor {
    id: BodyHandle,
    /// Axle torque another element applies after the tracks.
    drive: Real,
    pair: Vec<(usize, SpatialVector)>,
    g: Generalized,
    y: Generalized,
    /// Target minus current relative sprocket speed.
    error: Real,
    gain: Real,
    cap: Real,
}

/// One track contact: its normal, longitudinal and lateral unit wrenches
/// and directions, the right-hand side of each row, their generalized forces
/// `g` and responses `y = M⁻¹ g`.
struct Row {
    motor: usize,
    contact: usize,
    side: usize,
    wrenches: [Vec<(usize, SpatialVector)>; 3],
    directions: [Vec3; 3],
    /// Approach speed of the contact, then its longitudinal and lateral slip.
    rhs: [Real; 3],
    g: [Generalized; 3],
    y: [Generalized; 3],
    /// Normal stiffness `k` and damping `c`, the damping acting only while
    /// the contact closes.
    stiffness: Real,
    damping: Real,
    /// Spring force `k d` at the current depth.
    spring: Real,
    mu: Real,
    material: TrackMaterial,
}

struct TrackSolution {
    forces: Vec<[Real; 3]>,
    torques: Vec<Real>,
}

fn dot(a: &Generalized, b: &Generalized) -> Real {
    a.iter()
        .filter_map(|(art, x)| {
            b.get(art)
                .map(|y| x.iter().zip(y).map(|(p, q)| p * q).sum::<Real>())
        })
        .sum()
}

/// Slip speed at which a contact's tangential force reaches its whole normal
/// spring force `k d`; below the friction ellipse the force grows linearly
/// with slip, which spreads redundant sticking forces in proportion to load.
const CREEP: Real = 1e-5;

/// Relative change of the normal forces below which the friction caps agree
/// with them, and the most rounds spent revising the caps.
const RECAP: Real = 1e-9;
const ROUNDS: usize = 8;

/// Relative change of the forces below which a Newton step has settled them,
/// and the most Newton steps of one round.
const SETTLE: Real = 1e-12;
const STEPS: usize = 64;

/// Backward-Euler contact forces and servo torques of every track in one
/// substep, from the end-of-substep velocities `s = rhs - K x` of the rows:
/// each normal force is the spring `k d⁺` with the damping `c` against the
/// closing speed, or zero where that would pull; each tangential force is the
/// slip times `k d / CREEP`, scaled back along itself onto the friction
/// ellipse where it leaves it; each servo torque is `gain (target - omega⁺)`
/// within its cap. Newton steps with a backtracking line search on the squared
/// force residual of the laws solve them; the damping acts on the contacts that closed
/// in the round before and the friction caps scale with that round's normal
/// forces, in rounds until both agree.
fn solve_tracks(rows: &[Row], motors: &[Motor], dt: Real) -> TrackSolution {
    let nc = 3 * rows.len();
    let n = nc + motors.len();
    let g: Vec<&Generalized> = (0..n)
        .map(|p| {
            if p < nc {
                &rows[p / 3].g[p % 3]
            } else {
                &motors[p - nc].g
            }
        })
        .collect();
    let y: Vec<&Generalized> = (0..n)
        .map(|p| {
            if p < nc {
                &rows[p / 3].y[p % 3]
            } else {
                &motors[p - nc].y
            }
        })
        .collect();
    let mut k = vec![0.0; n * n];
    for p in 0..n {
        for q in p..n {
            let v = dt * dot(g[p], y[q]);
            k[p * n + q] = v;
            k[q * n + p] = v;
        }
    }
    let rhs: Vec<Real> = (0..n)
        .map(|p| {
            if p < nc {
                rows[p / 3].rhs[p % 3]
            } else {
                motors[p - nc].error
            }
        })
        .collect();
    let slips = |x: &[Real]| -> Vec<Real> {
        (0..n)
            .map(|p| rhs[p] - (0..n).map(|q| k[p * n + q] * x[q]).sum::<Real>())
            .collect()
    };
    // Law forces at the slips `s` and their Jacobian with respect to `s`.
    let law = |s: &[Real], previous: &[(Real, bool)]| {
        let mut f = vec![0.0; n];
        let mut j = vec![0.0; n * n];
        for (i, r) in rows.iter().enumerate() {
            let (o, t) = (3 * i, [3 * i + 1, 3 * i + 2]);
            let (normal, closing) = previous[i];
            let gain = r.stiffness * dt + if closing { r.damping } else { 0.0 };
            if r.spring + gain * s[o] > 0.0 {
                f[o] = r.spring + gain * s[o];
                j[o * n + o] = gain;
            }
            let stiff = r.spring / CREEP;
            let want = t.map(|p| stiff * s[p]);
            [f[t[0]], f[t[1]]] = r.material.limit(want, want, normal, r.mu);
            let caps = r.material.caps(normal, r.mu);
            let mask = caps.map(|c| if c > 0.0 { 1.0 } else { 0.0 });
            let v = [0, 1].map(|a| want[a] * mask[a]);
            let reach = [0, 1].map(|a| v[a] / caps[a].max(Real::MIN_POSITIVE));
            let norm = reach[0].hypot(reach[1]);
            let w = [0, 1].map(|a| reach[a] / caps[a].max(Real::MIN_POSITIVE) / norm);
            for (a, &p) in t.iter().enumerate() {
                for (b, &q) in t.iter().enumerate() {
                    let unit = if a == b { mask[a] } else { 0.0 };
                    j[p * n + q] = if norm <= 1.0 {
                        stiff * unit
                    } else {
                        stiff * (unit - v[a] * w[b] / norm) / norm
                    };
                }
            }
        }
        for (t, motor) in motors.iter().enumerate() {
            let p = nc + t;
            let torque = motor.gain * s[p];
            if !(motor.gain > 0.0 && motor.cap > 0.0) {
                continue;
            } else if torque.abs() > motor.cap {
                f[p] = torque.signum() * motor.cap;
            } else {
                f[p] = torque;
                j[p * n + p] = motor.gain;
            }
        }
        (f, j)
    };
    let residual =
        |x: &[Real], f: &[Real]| x.iter().zip(f).map(|(a, b)| (a - b).powi(2)).sum::<Real>();
    let block = |p: usize| {
        if p < nc && !p.is_multiple_of(3) {
            3 * (p / 3) + 1..3 * (p / 3) + 3
        } else {
            p..p + 1
        }
    };
    let mut previous: Vec<(Real, bool)> = rows
        .iter()
        .map(|r| (r.spring + r.damping * r.rhs[0].max(0.0), r.rhs[0] > 0.0))
        .collect();
    let mut x = vec![0.0; n];
    for _ in 0..ROUNDS {
        // Newton steps on `x = F(rhs - K x)`: each solves the laws linearised
        // at the current slips, `(I + J K) x = F + J K x₀`, its rows scaled by
        // their largest Jacobian entry.
        for _ in 0..STEPS {
            let (f, j) = law(&slips(&x), &previous);
            let mut a = vec![0.0; n * n];
            let mut b = f.clone();
            for p in 0..n {
                let scale = block(p).map(|q| j[p * n + q].abs()).fold(1.0, Real::max);
                for q in 0..n {
                    let jk: Real = block(p).map(|m| j[p * n + m] * k[m * n + q]).sum();
                    a[p * n + q] = (if p == q { 1.0 } else { 0.0 } + jk) / scale;
                    b[p] += jk * x[q];
                }
                b[p] /= scale;
            }
            let next = solve_dense(a, b, n);
            let size = next
                .iter()
                .chain(&x)
                .map(|v| v.abs())
                .fold(Real::MIN_POSITIVE, Real::max);
            let change = next
                .iter()
                .zip(&x)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, Real::max);
            if change <= SETTLE * size {
                x = next;
                break;
            }
            let start = residual(&x, &f);
            let mut step = 1.0;
            let better = loop {
                let trial: Vec<Real> = x
                    .iter()
                    .zip(&next)
                    .map(|(a, b)| a + step * (b - a))
                    .collect();
                if residual(&trial, &law(&slips(&trial), &previous).0) < start {
                    break Some(trial);
                }
                step *= 0.5;
                if step < 1e-6 {
                    break None;
                }
            };
            let Some(better) = better else {
                break;
            };
            x = better;
        }
        let s = slips(&x);
        let mut moved = false;
        for (i, (normal, closing)) in previous.iter_mut().enumerate() {
            let solved = x[3 * i].max(0.0);
            let speed = s[3 * i];
            moved |= (solved - *normal).abs() > RECAP * solved.max(*normal)
                || (speed > 0.0) != *closing && rows[i].damping * speed.abs() > RECAP * solved;
            *normal = solved;
            *closing = speed > 0.0;
        }
        if !moved {
            break;
        }
    }
    TrackSolution {
        forces: (0..rows.len())
            .map(|i| [x[3 * i], x[3 * i + 1], x[3 * i + 2]])
            .collect(),
        torques: (0..motors.len()).map(|t| x[nc + t]).collect(),
    }
}

/// Solution of the dense `m` by `m` system `a x = b` by partial-pivot elimination.
fn solve_dense(mut a: Vec<Real>, mut b: Vec<Real>, m: usize) -> Vec<Real> {
    for col in 0..m {
        let pivot = (col..m)
            .max_by(|&x, &y| a[x * m + col].abs().total_cmp(&a[y * m + col].abs()))
            .unwrap_or(col);
        if a[pivot * m + col].abs() < Real::MIN_POSITIVE {
            continue;
        }
        if pivot != col {
            for c in 0..m {
                a.swap(col * m + c, pivot * m + c);
            }
            b.swap(col, pivot);
        }
        for row in col + 1..m {
            let factor = a[row * m + col] / a[col * m + col];
            for c in col..m {
                a[row * m + c] -= factor * a[col * m + c];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; m];
    for row in (0..m).rev() {
        let tail: Real = (row + 1..m).map(|c| a[row * m + c] * x[c]).sum();
        let d = a[row * m + row];
        x[row] = if d.abs() < Real::MIN_POSITIVE {
            0.0
        } else {
            (b[row] - tail) / d
        };
    }
    x
}
