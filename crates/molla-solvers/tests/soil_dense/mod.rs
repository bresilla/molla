#![allow(dead_code)]
//! Soft-soil contact on a heightfield in the manner of a soil contact model:
//! every grid column under a registered collider carries Bekker-Wong pressure
//! with an elastic unloading branch and Janosi-Hanamoto shear mobilised by the
//! horizontal slip of the body surface and held while the body rests, and keeps
//! its plastic sinkage as a rut.
//!
//! Call [`SoilForces::apply`] from the force callback of
//! [`crate::rigid_world::RigidWorld::step_with_forces`]; the colliders it
//! carries should not also touch a rigid ground.

use std::collections::BTreeMap;

use molla_core::{Error, Result};
use molla_math::{Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyHandle, ColliderGeometry, ColliderHandle, RigidScene};
use molla_vehicle::soil::{BekkerSoil, SoilColumn};

/// Belt of a track: the collider surface moves rearwards at the sprocket
/// pitch speed and its shear reacts on the sprocket.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoilBelt {
    pub carrier: BodyHandle,
    pub sprocket: BodyHandle,
    /// Sprocket axle in the carrier frame.
    pub local_axle: Vec3,
    /// Track forward direction in the carrier frame.
    pub local_forward: Vec3,
    pub pitch_radius: Real,
}

/// Collider that presses into the soil.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoilFootprint {
    pub collider: ColliderHandle,
    /// Bekker contact width `b`; `None` takes `2 A / P` of the contact patch.
    pub width: Option<Real>,
    pub belt: Option<SoilBelt>,
}

/// Contact state of one footprint after the last substep.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SoilSample {
    pub columns: usize,
    /// Bekker width used for the patch.
    pub width: Real,
    pub mean_sinkage: Real,
    pub max_sinkage: Real,
    /// Total soil force on the body.
    pub force: Vec3,
    /// Shear part of the force.
    pub shear: Vec3,
    /// Shear force along the belt forward direction.
    pub traction: Real,
}

#[derive(Clone, Debug)]
pub struct SoilForces {
    pub soil: BekkerSoil,
    origin: [Real; 2],
    spacing: Real,
    nx: usize,
    nz: usize,
    rest: Vec<Real>,
    columns: Vec<SoilColumn>,
    footprints: Vec<SoilFootprint>,
    samples: BTreeMap<ColliderHandle, SoilSample>,
    loaded: Vec<usize>,
}

/// Smallest vertical component of the body normal a column presses on; a
/// column spreads its pressure over its area divided by that component.
const STEEPEST: Real = 0.25;

struct Hit {
    column: usize,
    point: Vec3,
    /// Outward body normal at the hit.
    normal: Vec3,
    sinkage: Real,
}

impl SoilForces {
    /// Soil grid of `nx` by `nz` columns spaced `spacing` from `origin` in x and
    /// z, with the undisturbed surface heights `rest` in row-major order.
    pub fn new(
        soil: BekkerSoil,
        origin: [Real; 2],
        spacing: Real,
        [nx, nz]: [usize; 2],
        rest: Vec<Real>,
    ) -> Result<Self> {
        let valid = soil.is_valid()
            && spacing > 0.0
            && spacing.is_finite()
            && nx > 0
            && nz > 0
            && rest.len() == nx * nz
            && rest.iter().chain(&origin).all(|v| v.is_finite());
        if !valid {
            return Err(Error::Build("invalid soil grid".into()));
        }
        Ok(Self {
            soil,
            origin,
            spacing,
            nx,
            nz,
            columns: vec![SoilColumn::default(); rest.len()],
            rest,
            footprints: Vec::new(),
            samples: BTreeMap::new(),
            loaded: Vec::new(),
        })
    }

    /// Flat soil surface at height `level`.
    pub fn flat(
        soil: BekkerSoil,
        origin: [Real; 2],
        spacing: Real,
        size: [usize; 2],
        level: Real,
    ) -> Result<Self> {
        Self::new(soil, origin, spacing, size, vec![level; size[0] * size[1]])
    }

    pub fn insert(&mut self, scene: &RigidScene, footprint: SoilFootprint) -> Result<()> {
        let collider = scene
            .collider(footprint.collider)
            .ok_or_else(|| Error::Build("unknown soil collider".into()))?;
        if collider.parent.is_none()
            || !matches!(
                collider.geometry,
                ColliderGeometry::Ball { .. }
                    | ColliderGeometry::Cuboid { .. }
                    | ColliderGeometry::Cylinder { .. }
            )
        {
            return Err(Error::Build(
                "soil footprints are ball, cuboid or cylinder colliders on a body".into(),
            ));
        }
        if footprint.width.is_some_and(|b| !(b > 0.0 && b.is_finite()))
            || footprint.belt.is_some_and(|b| {
                !(b.pitch_radius > 0.0)
                    || !b.local_axle.is_normalized()
                    || !b.local_forward.is_normalized()
            })
        {
            return Err(Error::Build("invalid soil footprint".into()));
        }
        self.footprints.retain(|f| f.collider != footprint.collider);
        self.footprints.push(footprint);
        Ok(())
    }

    pub fn remove(&mut self, collider: ColliderHandle) -> bool {
        let before = self.footprints.len();
        self.footprints.retain(|f| f.collider != collider);
        self.samples.remove(&collider);
        before != self.footprints.len()
    }

    pub fn sample(&self, collider: ColliderHandle) -> Option<SoilSample> {
        self.samples.get(&collider).copied()
    }

    pub fn size(&self) -> [usize; 2] {
        [self.nx, self.nz]
    }

    pub fn spacing(&self) -> Real {
        self.spacing
    }

    /// World x and z of column `(i, k)`.
    pub fn column_position(&self, i: usize, k: usize) -> [Real; 2] {
        [
            self.origin[0] + i as Real * self.spacing,
            self.origin[1] + k as Real * self.spacing,
        ]
    }

    /// Current soil surface height of column `(i, k)`.
    pub fn surface(&self, i: usize, k: usize) -> Real {
        let c = &self.columns[k * self.nx + i];
        self.rest[k * self.nx + i] - c.sinkage.max(c.plastic)
    }

    /// Plastic sinkage left in column `(i, k)`.
    pub fn rut(&self, i: usize, k: usize) -> Real {
        self.columns[k * self.nx + i].plastic
    }

    /// Adds the soil wrench of every footprint over a substep of length `dt`;
    /// a column under several footprints is loaded by the deepest one.
    pub fn apply(
        &mut self,
        scene: &RigidScene,
        state: &molla_sim::State,
        dt: Real,
        wrenches: &mut [SpatialVector],
    ) -> Result<()> {
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(Error::Solver("soil step needs a positive dt".into()));
        }
        let poses = state.body_q.host()?;
        let twists = state.body_qd.host()?;
        let com = scene.model().body_com.host()?;
        let bodies = poses.len().min(twists.len()).min(wrenches.len());
        let index = |b: BodyHandle| {
            scene
                .body_index(b)
                .map(|i| i.index())
                .filter(|&i| i < bodies)
                .ok_or_else(|| Error::Solver("soil footprint body is gone".into()))
        };
        let mut touched = Vec::with_capacity(self.footprints.len());
        for footprint in &self.footprints {
            let found = scene
                .collider(footprint.collider)
                .and_then(|c| c.parent.map(|p| (c, p)));
            touched.push(match found {
                Some((collider, parent)) => {
                    let body = index(parent)?;
                    let pose = poses[body].compose(&collider.pose);
                    Some((body, self.hits(&collider.geometry, pose)))
                }
                None => None,
            });
        }
        let mut owners: Vec<(usize, Real, usize)> = touched
            .iter()
            .enumerate()
            .filter_map(|(f, t)| t.as_ref().map(|(_, hits)| (f, hits)))
            .flat_map(|(f, hits)| hits.iter().map(move |h| (h.column, h.sinkage, f)))
            .collect();
        owners.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        owners.dedup_by_key(|o| o.0);
        let owner = |column: usize| {
            owners
                .binary_search_by_key(&column, |o| o.0)
                .map(|i| owners[i].2)
                .ok()
        };
        let mut loaded = Vec::new();
        for (f, footprint) in self.footprints.clone().into_iter().enumerate() {
            let Some((body, hits)) = touched[f].take() else {
                continue;
            };
            let width = footprint.width.unwrap_or_else(|| self.patch_width(&hits));
            let centre = poses[body].transform_point(com[body]);
            let belt = match footprint.belt {
                Some(b) => {
                    let carrier = index(b.carrier)?;
                    let rotor = index(b.sprocket)?;
                    let rotation = poses[carrier].rotation;
                    let axle = rotation * b.local_axle;
                    let spin = (twists[rotor].angular - twists[carrier].angular).dot(axle);
                    Some((carrier, rotor, axle, rotation * b.local_forward, b, spin))
                }
                None => None,
            };
            let area = self.spacing * self.spacing;
            let mut sample = SoilSample {
                width,
                ..Default::default()
            };
            for hit in hits.iter().filter(|h| owner(h.column) == Some(f)) {
                let column = &mut self.columns[hit.column];
                let rate = if column.pressure > 0.0 {
                    (hit.sinkage - column.sinkage) / dt
                } else {
                    0.0
                };
                let pressure = column.load(&self.soil, hit.sinkage, rate, width);
                loaded.push(hit.column);
                let up = -hit.normal;
                let patch = area / up.y.max(STEEPEST);
                let arm = hit.point - centre;
                let mut velocity = twists[body].linear + twists[body].angular.cross(arm);
                if let Some((_, _, _, forward, b, spin)) = belt {
                    velocity -= forward * (spin * b.pitch_radius);
                }
                let slip = velocity - Vec3::Y * velocity.y;
                column.shear -= up * column.shear.dot(up);
                column.slip(&self.soil, (slip - up * slip.dot(up)) * dt);
                let strength = self.soil.shear_strength(pressure) * patch;
                let shear = -column.shear * strength;
                let force = up * (pressure * patch) + shear;
                wrenches[body].linear += force;
                wrenches[body].angular += arm.cross(force);
                if let Some((carrier, rotor, axle, forward, b, _)) = belt {
                    let along = shear.dot(forward);
                    wrenches[carrier].angular += axle * (b.pitch_radius * along);
                    wrenches[rotor].angular -= axle * (b.pitch_radius * along);
                    sample.traction += along;
                }
                sample.columns += 1;
                sample.mean_sinkage += hit.sinkage;
                sample.max_sinkage = sample.max_sinkage.max(hit.sinkage);
                sample.force += force;
                sample.shear += shear;
            }
            if sample.columns > 0 {
                sample.mean_sinkage /= sample.columns as Real;
            }
            self.samples.insert(footprint.collider, sample);
        }
        loaded.sort_unstable();
        loaded.dedup();
        for &column in &self.loaded {
            if loaded.binary_search(&column).is_err() {
                self.columns[column].release();
            }
        }
        self.loaded = loaded;
        Ok(())
    }

    /// Columns whose soil surface lies above the lower surface of a collider at `pose`.
    fn hits(&self, geometry: &ColliderGeometry, pose: Transform) -> Vec<Hit> {
        let reach = match *geometry {
            ColliderGeometry::Ball { radius } => radius,
            ColliderGeometry::Cuboid { half_extents } => half_extents.length(),
            ColliderGeometry::Cylinder {
                half_height,
                radius,
            } => half_height.hypot(radius),
            _ => return Vec::new(),
        };
        let c = pose.position;
        let cell = |v: Real, o: Real, n: usize| {
            let lo = ((v - reach - o) / self.spacing).ceil().max(0.0) as usize;
            let hi = (((v + reach - o) / self.spacing).floor().max(-1.0) + 1.0) as usize;
            lo.min(n)..hi.min(n)
        };
        let below = c.y - reach - 1.0;
        let mut hits = Vec::new();
        for k in cell(c.z, self.origin[1], self.nz) {
            for i in cell(c.x, self.origin[0], self.nx) {
                let column = k * self.nx + i;
                let [x, z] = self.column_position(i, k);
                let origin = Vec3::new(x, below, z);
                let Some((t, normal)) = entry(geometry, pose, origin) else {
                    continue;
                };
                let bottom = below + t;
                let state = &self.columns[column];
                let sinkage = self.rest[column] - bottom;
                if sinkage > state.plastic {
                    hits.push(Hit {
                        column,
                        point: Vec3::new(x, bottom, z),
                        normal,
                        sinkage,
                    });
                }
            }
        }
        hits
    }

    /// Bekker width `2 A / P` of the columns in `hits`.
    fn patch_width(&self, hits: &[Hit]) -> Real {
        let mut inside: Vec<usize> = hits.iter().map(|h| h.column).collect();
        inside.sort_unstable();
        let has = |c: Option<usize>| c.is_some_and(|c| inside.binary_search(&c).is_ok());
        let mut edges = 0usize;
        for &c in &inside {
            let (i, k) = (c % self.nx, c / self.nx);
            let neighbours = [
                (i + 1 < self.nx).then_some(c + 1),
                (i > 0).then(|| c - 1),
                (k + 1 < self.nz).then_some(c + self.nx),
                (k > 0).then(|| c - self.nx),
            ];
            edges += neighbours.iter().filter(|&&n| !has(n)).count();
        }
        if edges == 0 {
            return self.spacing;
        }
        2.0 * inside.len() as Real * self.spacing / edges as Real
    }
}

/// Entry distance and outward normal of the upward ray from `origin` into a posed primitive.
fn entry(geometry: &ColliderGeometry, pose: Transform, origin: Vec3) -> Option<(Real, Vec3)> {
    let inverse = pose.rotation.inverse();
    let o = inverse * (origin - pose.position);
    let d = inverse * Vec3::Y;
    let (t, local) = match *geometry {
        ColliderGeometry::Ball { radius } => {
            let b = o.dot(d);
            let disc = b * b - (o.length_squared() - radius * radius);
            if disc < 0.0 {
                return None;
            }
            let t = -b - disc.sqrt();
            (t, (o + d * t) / radius)
        }
        ColliderGeometry::Cuboid { half_extents } => {
            let h = half_extents.to_array();
            let (o, d) = (o.to_array(), d.to_array());
            let (mut near, mut far, mut axis) = (Real::NEG_INFINITY, Real::INFINITY, 0);
            for i in 0..3 {
                if d[i].abs() < 1e-12 {
                    if o[i].abs() > h[i] {
                        return None;
                    }
                    continue;
                }
                let (a, b) = ((-h[i] - o[i]) / d[i], (h[i] - o[i]) / d[i]);
                let (lo, hi) = (a.min(b), a.max(b));
                if lo > near {
                    near = lo;
                    axis = i;
                }
                far = far.min(hi);
            }
            if near > far {
                return None;
            }
            let mut n = [0.0; 3];
            n[axis] = -d[axis].signum();
            (near, Vec3::from_array(n))
        }
        ColliderGeometry::Cylinder {
            half_height,
            radius,
        } => {
            let a = d.x * d.x + d.z * d.z;
            let b = o.x * d.x + o.z * d.z;
            let c = o.x * o.x + o.z * o.z - radius * radius;
            let (side_in, side_out) = if a < 1e-12 {
                if c > 0.0 {
                    return None;
                }
                (Real::NEG_INFINITY, Real::INFINITY)
            } else {
                let disc = b * b - a * c;
                if disc < 0.0 {
                    return None;
                }
                ((-b - disc.sqrt()) / a, (-b + disc.sqrt()) / a)
            };
            let (cap_in, cap_out) = if d.y.abs() < 1e-12 {
                if o.y.abs() > half_height {
                    return None;
                }
                (Real::NEG_INFINITY, Real::INFINITY)
            } else {
                let (p, q) = ((-half_height - o.y) / d.y, (half_height - o.y) / d.y);
                (p.min(q), p.max(q))
            };
            let (near, far) = (side_in.max(cap_in), side_out.min(cap_out));
            if near > far {
                return None;
            }
            let p = o + d * near;
            let n = if side_in >= cap_in {
                Vec3::new(p.x, 0.0, p.z) / radius
            } else {
                Vec3::Y * -d.y.signum()
            };
            (near, n)
        }
        _ => return None,
    };
    Some((t, pose.rotation * local))
}
