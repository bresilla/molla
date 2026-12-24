//! Continuous-belt force elements evaluated at collision-refreshed CPU substeps.

use std::collections::{BTreeMap, BTreeSet};

use molla_core::{Error, Result};
use molla_math::{Real, SpatialVector, Vec3};
use molla_sim::runtime::{BodyHandle, BodyKind, ColliderHandle, JointHandle, RigidScene};
use molla_sim::{Contacts, JointType};
use molla_vehicle::track::{TrackMaterial, TrackMotor};

use crate::articulated_response::ArticulatedResponse;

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
        for (i, owner) in owners.iter().enumerate() {
            if owner.is_some() {
                contacts.friction.host_mut()?[i] = 0.0;
                contacts.static_friction.host_mut()?[i] = 0.0;
                contacts.rolling_friction.host_mut()?[i] = 0.0;
                contacts.torsional_friction.host_mut()?[i] = 0.0;
            }
        }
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
                    owners[i].as_ref().is_some_and(|(owner, side, _)| {
                        let ground = loads[i].bodies[1 - side].map(|b| b.index());
                        *owner == id
                            && loads[i].acted
                            && loads[i].penetration > 0.0
                            && ground != Some(carrier)
                            && ground != Some(rotor)
                    })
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
                let Some(long) = (forward - normal * forward.dot(normal)).try_normalize() else {
                    continue;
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
                let normal_force = if stiffness > 0.0 {
                    (stiffness * load.penetration + damping * (-relative.dot(normal)).max(0.0))
                        / points[&pair[*side]] as Real
                } else {
                    load.normal_force
                };
                if normal_force <= 0.0 {
                    continue;
                }
                let mut push = vec![(carrier, SpatialVector::new(normal, arm.cross(normal)))];
                if let Some(g) = ground {
                    push.push((
                        g,
                        SpatialVector::new(-normal, ground_arm.unwrap().cross(-normal)),
                    ));
                }
                add_scaled(wrenches, &push, normal_force - load.normal_force);
                let mut long_wrench = vec![
                    (
                        carrier,
                        SpatialVector::new(long, arm.cross(long) + axle * d.pitch_radius),
                    ),
                    (
                        rotor,
                        SpatialVector::new(Vec3::ZERO, -axle * d.pitch_radius),
                    ),
                ];
                let mut side_wrench =
                    vec![(carrier, SpatialVector::new(lateral, arm.cross(lateral)))];
                if let Some(g) = ground {
                    long_wrench.push((
                        g,
                        SpatialVector::new(-long, ground_arm.unwrap().cross(-long)),
                    ));
                    side_wrench.push((
                        g,
                        SpatialVector::new(-lateral, ground_arm.unwrap().cross(-lateral)),
                    ));
                }
                let g = [
                    response.generalized(&long_wrench)?,
                    response.generalized(&side_wrench)?,
                ];
                let y = [
                    response.solve_generalized(&g[0])?,
                    response.solve_generalized(&g[1])?,
                ];
                rows.push(Row {
                    motor,
                    wrenches: [long_wrench, side_wrench],
                    slip: [
                        omega * d.pitch_radius - relative.dot(long),
                        -relative.dot(lateral),
                    ],
                    g,
                    y,
                    normal_force,
                    mu: pair[other]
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
            for axis in 0..2 {
                row.slip[axis] -= dt * dot(&row.g[axis], &drift);
            }
        }
        let solution = solve_tracks(&rows, &motors, dt);
        let mut samples = BTreeMap::new();
        for (motor, &torque) in motors.iter().zip(&solution.torques) {
            add_scaled(wrenches, &motor.pair, torque);
            samples.insert(motor.id, (torque, 0.0, 0.0, 0usize));
        }
        for (row, [fx, fy]) in rows.iter().zip(&solution.forces) {
            add_scaled(wrenches, &row.wrenches[0], *fx);
            add_scaled(wrenches, &row.wrenches[1], *fy);
            let s = samples.get_mut(&motors[row.motor].id).unwrap();
            s.1 += fx;
            s.2 += row.normal_force;
            s.3 += 1;
        }
        for (id, (torque, force, load, count)) in samples {
            let sample = &mut self.tracks.get_mut(&id).unwrap().sample;
            sample.motor_torque = torque;
            sample.longitudinal_force = force;
            sample.normal_load = load;
            sample.contacts = count;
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

/// One track contact: its longitudinal and lateral unit wrenches, the slip
/// they act on, their generalized forces `g` and responses `y = M⁻¹ g`.
struct Row {
    motor: usize,
    wrenches: [Vec<(usize, SpatialVector)>; 2],
    slip: [Real; 2],
    g: [Generalized; 2],
    y: [Generalized; 2],
    normal_force: Real,
    mu: Real,
    material: TrackMaterial,
}

struct TrackSolution {
    forces: Vec<[Real; 2]>,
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

/// Residual slip speed of a sticking contact that uses its whole friction
/// ellipse; it spreads redundant sticking forces in proportion to load.
const CREEP: Real = 1e-5;

/// Backward-Euler contact forces and servo torques of every track in one
/// substep: sticking contacts end the substep without slip and unsaturated
/// servos satisfy `tau = gain (target - omega⁺)`, while a contact whose
/// sticking force leaves its friction ellipse slides at its limit along its
/// end-of-substep slip and a servo past its cap holds the cap. Rows at a bound
/// are fixed, the rest are solved exactly, and the bounds are revised until
/// they agree with the solution.
fn solve_tracks(rows: &[Row], motors: &[Motor], dt: Real) -> TrackSolution {
    let nc = 2 * rows.len();
    let n = nc + motors.len();
    let g: Vec<&Generalized> = (0..n)
        .map(|p| {
            if p < nc {
                &rows[p / 2].g[p % 2]
            } else {
                &motors[p - nc].g
            }
        })
        .collect();
    let y: Vec<&Generalized> = (0..n)
        .map(|p| {
            if p < nc {
                &rows[p / 2].y[p % 2]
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
    let mut rhs = vec![0.0; n];
    for (p, value) in rhs.iter_mut().enumerate() {
        *value = if p < nc {
            rows[p / 2].slip[p % 2]
        } else {
            motors[p - nc].error
        };
    }
    let active: Vec<bool> = motors.iter().map(|m| m.gain > 0.0 && m.cap > 0.0).collect();
    for (t, motor) in motors.iter().enumerate() {
        if active[t] {
            k[(nc + t) * n + nc + t] += 1.0 / motor.gain;
        }
    }
    for (i, r) in rows.iter().enumerate() {
        for p in [2 * i, 2 * i + 1] {
            k[p * n + p] += CREEP / r.normal_force;
        }
    }
    let mut x = vec![0.0; n];
    let mut slide: Vec<Option<[Real; 2]>> = vec![None; rows.len()];
    let mut stall: Vec<Option<Real>> = (0..motors.len())
        .map(|t| if active[t] { None } else { Some(0.0) })
        .collect();
    let held = |slide: &[Option<[Real; 2]>], stall: &[Option<Real>], p: usize| {
        if p < nc {
            slide[p / 2].is_some()
        } else {
            stall[p - nc].is_some()
        }
    };
    for _ in 0..4 * (rows.len() + motors.len()) + 4 {
        for (i, r) in rows.iter().enumerate() {
            if let Some(d) = slide[i] {
                let push = d.map(|v| v * 1e30);
                [x[2 * i], x[2 * i + 1]] = r.material.limit(push, d, r.normal_force, r.mu);
            }
        }
        for (t, motor) in motors.iter().enumerate() {
            if let Some(sign) = stall[t] {
                x[nc + t] = sign * motor.cap;
            }
        }
        let free: Vec<usize> = (0..n).filter(|&p| !held(&slide, &stall, p)).collect();
        let m = free.len();
        let mut a = vec![0.0; m * m];
        let mut b = vec![0.0; m];
        for (r, &p) in free.iter().enumerate() {
            b[r] = rhs[p]
                - (0..n)
                    .filter(|&q| held(&slide, &stall, q))
                    .map(|q| k[p * n + q] * x[q])
                    .sum::<Real>();
            for (c, &q) in free.iter().enumerate() {
                a[r * m + c] = k[p * n + q];
            }
        }
        for (r, v) in solve_dense(a, b, m).into_iter().enumerate() {
            x[free[r]] = v;
        }
        let end = |x: &[Real], p: usize| rhs[p] - (0..n).map(|q| k[p * n + q] * x[q]).sum::<Real>();
        let mut changed = false;
        for (i, r) in rows.iter().enumerate() {
            let (p, q) = (2 * i, 2 * i + 1);
            match slide[i] {
                None => {
                    let force = [x[p], x[q]];
                    if r.material.limit(force, force, r.normal_force, r.mu) != force {
                        let start = [rhs[p], rhs[q]];
                        slide[i] = Some(if start[0].hypot(start[1]) > 0.0 {
                            start
                        } else {
                            force
                        });
                        changed = true;
                    }
                }
                Some(d) => {
                    let s = [end(&x, p), end(&x, q)];
                    if s[0] * d[0] + s[1] * d[1] <= 0.0 {
                        slide[i] = None;
                        changed = true;
                    } else {
                        let unit = |v: [Real; 2]| {
                            let l = v[0].hypot(v[1]);
                            v.map(|c| c / l)
                        };
                        let (old, new) = (unit(d), unit(s));
                        if (old[0] - new[0]).hypot(old[1] - new[1]) > 1e-9 {
                            slide[i] = Some(s);
                            changed = true;
                        }
                    }
                }
            }
        }
        for (t, motor) in motors.iter().enumerate() {
            let p = nc + t;
            if !active[t] {
                continue;
            }
            let wanted = x[p] + end(&x, p) / k[p * n + p];
            let next = (wanted.abs() > motor.cap).then_some(wanted.signum());
            if next != stall[t] {
                stall[t] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    TrackSolution {
        forces: (0..rows.len()).map(|i| [x[2 * i], x[2 * i + 1]]).collect(),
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
