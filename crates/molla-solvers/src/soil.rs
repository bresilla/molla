//! Soft-soil contact on a heightfield in the manner of a soil contact model:
//! every grid column under a registered collider carries Bekker-Wong pressure
//! with an elastic unloading branch and Janosi-Hanamoto shear mobilised by the
//! horizontal slip of the body surface and held while the body rests, and keeps
//! its plastic sinkage as a rut in a [`Field`], which takes memory only where
//! something has pressed on it.
//!
//! [`SoilForces::set_reshape`] switches on what soil does beyond that: a share of every new rut
//! is pushed aside into shoulders, steep soil slips, and repeated passes sink deeper. Without
//! it a rut is pressed soil only and the forces are those of the pressure law alone.
//!
//! Call [`SoilForces::apply`] from the force callback of
//! [`crate::rigid_world::RigidWorld::step_with_forces`]; the colliders it
//! carries should not also touch a rigid ground.

use std::collections::BTreeMap;

use molla_core::{Error, Pack, Result, Unpack};
use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyHandle, ColliderGeometry, ColliderHandle, RigidScene};
use molla_terrain::soil::{BekkerSoil, SoilColumn};
use molla_terrain::{Column, Field, Ground, Layer, Slope, Surface, UNIT_MASS};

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

/// What soil does besides carrying: all off at first.
///
/// The share that is pushed aside is an estimate for any soil. About 0.6 fits freshly tilled
/// silt loam (rut depth and density after one pass, Tolon Becerra et al. 2010, read off a
/// figure; 0.5 to 0.9 fits too), and 0.9 is assumed for dry sand.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Reshape {
    /// Share of a new rut that is pushed aside, 0 to 1.
    pub pushed: Real,
    /// Slopes that loose and firm soil stand at.
    pub slope: Option<Slope>,
    /// Exponent `a` of the sinkage `z_N = z_1 N^(1/a)` after `N` equal passes. 5.6 fits the ruts
    /// of two tractors in tilled silt loam (Tolon Becerra et al. 2010).
    pub passes: Option<Real>,
}

/// Time without load after which the pass over a column has ended, s.
const PASSED: Real = 0.2;
/// Rounds of slipping in one substep.
const ROUNDS: usize = 4;
/// Speed from which on soil is not pushed to the back, m/s.
const MOVING: Real = 0.01;

/// Column under load.
#[derive(Clone, Copy, Debug)]
struct Loaded {
    column: Column,
    state: SoilColumn,
    width: Real,
    /// Soil still to be pushed aside, units.
    owed: Real,
}

/// Column that lost its load and may get it back within the same pass.
#[derive(Clone, Copy, Debug)]
struct Left {
    column: Column,
    peak: Real,
    width: Real,
    time: Real,
}

/// Column pressed deeper in this substep.
struct Pressed {
    column: Column,
    units: u32,
    width: Real,
    /// Horizontal velocity of the body there.
    velocity: [Real; 2],
}

#[derive(Clone, Debug)]
pub struct SoilForces {
    pub soil: BekkerSoil,
    field: Field,
    footprints: Vec<SoilFootprint>,
    samples: BTreeMap<ColliderHandle, SoilSample>,
    /// Columns under load after the last substep, by number. A column without load is no more
    /// than its rut, which the field keeps.
    under: Vec<Loaded>,
    left: Vec<Left>,
    reshape: Reshape,
    /// Time between two looks at the slopes, and since the last one, s.
    slips_every: Real,
    slipped: Real,
}

/// Smallest vertical component of the body normal a column presses on; a
/// column spreads its pressure over its area divided by that component.
const STEEPEST: Real = 0.25;

/// Soil of a field that is given by its surface alone. The forces do not depend on it.
const PLAIN: Layer = Layer {
    thickness: 1.0,
    density: 1600.0,
    loose_density: 1450.0,
    kind: 0,
};

struct Hit {
    column: Column,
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
        Self::over(soil, origin, spacing, [nx, nz], Surface::Every(rest))
    }

    fn over(
        soil: BekkerSoil,
        origin: [Real; 2],
        spacing: Real,
        size: [usize; 2],
        surface: Surface,
    ) -> Result<Self> {
        let layers = vec![PLAIN];
        Self::on(
            soil,
            Field::new(origin, spacing, size, Ground { surface, layers })?,
        )
    }

    /// Soil on a field with a ground of its own.
    pub fn on(soil: BekkerSoil, field: Field) -> Result<Self> {
        if !soil.is_valid() {
            return Err(Error::Build("invalid soil".into()));
        }
        Ok(Self {
            soil,
            field,
            footprints: Vec::new(),
            samples: BTreeMap::new(),
            under: Vec::new(),
            left: Vec::new(),
            reshape: Reshape::default(),
            slips_every: 0.0,
            slipped: 0.0,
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
        Self::over(soil, origin, spacing, size, Surface::Flat(level))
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

    /// Sets what the soil does besides carrying.
    pub fn set_reshape(&mut self, reshape: Reshape) -> Result<()> {
        if !(0.0..=1.0).contains(&reshape.pushed)
            || reshape.slope.is_some_and(|s| !s.is_valid())
            || reshape.passes.is_some_and(|a| !(a >= 1.0 && a.is_finite()))
        {
            return Err(Error::Build("invalid reshaping of soil".into()));
        }
        self.reshape = reshape;
        Ok(())
    }

    /// Lets slopes slip only every `seconds` instead of in every substep. Soil runs down later by
    /// up to that time; what the field costs falls by about as much as there are fewer looks.
    pub fn set_slip_interval(&mut self, seconds: Real) -> Result<()> {
        if !(seconds >= 0.0 && seconds.is_finite()) {
            return Err(Error::Build("invalid interval of slipping soil".into()));
        }
        self.slips_every = seconds;
        Ok(())
    }

    pub fn reshape(&self) -> Reshape {
        self.reshape
    }

    /// Field that holds the soil.
    pub fn field(&self) -> &Field {
        &self.field
    }

    /// Field that holds the soil, to be worked on between substeps. Columns under load should
    /// be left alone.
    pub fn field_mut(&mut self) -> &mut Field {
        &mut self.field
    }

    pub fn size(&self) -> [usize; 2] {
        self.field.size()
    }

    pub fn spacing(&self) -> Real {
        self.field.spacing()
    }

    fn column(&self, i: usize, k: usize) -> Column {
        Column((k * self.field.size()[0] + i) as u32)
    }

    fn loaded(&self, column: Column) -> Option<&SoilColumn> {
        let at = self
            .under
            .binary_search_by_key(&column, |u| u.column)
            .ok()?;
        Some(&self.under[at].state)
    }

    /// World x and z of column `(i, k)`.
    pub fn column_position(&self, i: usize, k: usize) -> [Real; 2] {
        self.field.position(self.column(i, k))
    }

    /// Current soil surface height of column `(i, k)`.
    pub fn surface(&self, i: usize, k: usize) -> Real {
        let column = self.column(i, k);
        match self.loaded(column) {
            Some(c) => self.field.footing(column).level - c.sinkage.max(c.plastic),
            None => self.field.surface(column),
        }
    }

    /// Plastic sinkage left in column `(i, k)`.
    pub fn rut(&self, i: usize, k: usize) -> Real {
        self.field.footing(self.column(i, k)).plastic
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
        let mut near = Vec::new();
        let mut touched = Vec::with_capacity(self.footprints.len());
        for footprint in &self.footprints {
            let found = scene
                .collider(footprint.collider)
                .and_then(|c| c.parent.map(|p| (c, p)));
            touched.push(match found {
                Some((collider, parent)) => {
                    let body = index(parent)?;
                    let pose = poses[body].compose(&collider.pose);
                    Some((body, self.hits(&collider.geometry, pose, &mut near)))
                }
                None => None,
            });
        }
        let mut owners: Vec<(Column, Real, usize)> = touched
            .iter()
            .enumerate()
            .filter_map(|(f, t)| t.as_ref().map(|(_, hits)| (f, hits)))
            .flat_map(|(f, hits)| hits.iter().map(move |h| (h.column, h.sinkage, f)))
            .collect();
        owners.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        owners.dedup_by_key(|o| o.0);
        let columns: Vec<Column> = owners.iter().map(|o| o.0).collect();
        if columns.iter().any(|c| self.field.is_dug(*c)) {
            return Err(Error::Solver(
                "a wheel or belt stands on soil that was dug out as grains".into(),
            ));
        }
        self.field.touch(&columns)?;
        let rim = if self.reshape.pushed > 0.0 {
            self.rim(&columns)
        } else {
            Vec::new()
        };
        self.field.touch(&rim)?;
        let owner = |column: Column| {
            owners
                .binary_search_by_key(&column, |o| o.0)
                .map(|i| owners[i].2)
                .ok()
        };
        let mut under: Vec<Loaded> = Vec::with_capacity(owners.len());
        let mut pressed = Vec::new();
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
            let area = self.spacing() * self.spacing();
            let mut sample = SoilSample {
                width,
                ..Default::default()
            };
            for hit in hits.iter().filter(|h| owner(h.column) == Some(f)) {
                let (mut column, mut owed) = self.state(hit.column);
                let rut = column.plastic;
                let rate = if column.pressure > 0.0 {
                    (hit.sinkage - column.sinkage) / dt
                } else {
                    0.0
                };
                let pressure = column.load(&self.soil, hit.sinkage, rate, width);
                let up = -hit.normal;
                let patch = area / up.y.max(STEEPEST);
                let arm = hit.point - centre;
                let mut velocity = twists[body].linear + twists[body].angular.cross(arm);
                if column.plastic != rut {
                    if self.reshape.pushed > 0.0 {
                        owed += self.displaced(hit.column, column.plastic - rut, area);
                        pressed.push(Pressed {
                            column: hit.column,
                            units: owed as u32,
                            width,
                            velocity: [velocity.x, velocity.z],
                        });
                    }
                    self.field.press(hit.column, column.plastic)?;
                }
                sample.columns += 1;
                sample.mean_sinkage += hit.sinkage;
                sample.max_sinkage = sample.max_sinkage.max(hit.sinkage);
                let loose = rut < 0.0 && hit.sinkage <= 0.0;
                if loose {
                    under.push(Loaded {
                        column: hit.column,
                        state: column,
                        width,
                        owed,
                    });
                    continue;
                }
                if let Some((_, _, _, forward, b, spin)) = belt {
                    velocity -= forward * (spin * b.pitch_radius);
                }
                let slip = velocity - Vec3::Y * velocity.y;
                column.shear -= up * column.shear.dot(up);
                column.slip(&self.soil, (slip - up * slip.dot(up)) * dt);
                let strength = self.soil.shear_strength(pressure) * patch;
                let shear = -column.shear * strength;
                under.push(Loaded {
                    column: hit.column,
                    state: column,
                    width,
                    owed,
                });
                let force = up * (pressure * patch) + shear;
                wrenches[body].linear += force;
                wrenches[body].angular += arm.cross(force);
                if let Some((carrier, rotor, axle, forward, b, _)) = belt {
                    let along = shear.dot(forward);
                    wrenches[carrier].angular += axle * (b.pitch_radius * along);
                    wrenches[rotor].angular -= axle * (b.pitch_radius * along);
                    sample.traction += along;
                }
                sample.force += force;
                sample.shear += shear;
            }
            if sample.columns > 0 {
                sample.mean_sinkage /= sample.columns as Real;
            }
            self.samples.insert(footprint.collider, sample);
        }
        under.sort_unstable_by_key(|u| u.column);
        self.push(&pressed, &rim, &mut under)?;
        self.pass(&under, dt)?;
        self.under = under;
        self.slipped += dt;
        if let Some(slope) = self.reshape.slope
            && self.slipped >= self.slips_every
        {
            self.slipped = 0.0;
            near.sort_unstable();
            near.dedup();
            self.field.settle(&slope, &near, ROUNDS)?;
        }
        Ok(())
    }

    /// State of a column, as it was left under load or at rest at the bottom of its rut, and the
    /// soil it still owes to its sides.
    fn state(&self, column: Column) -> (SoilColumn, Real) {
        if let Ok(at) = self.under.binary_search_by_key(&column, |u| u.column) {
            return (self.under[at].state, self.under[at].owed);
        }
        let footing = self.field.footing(column);
        let left = self.left.binary_search_by_key(&column, |l| l.column);
        let state = SoilColumn {
            plastic: footing.plastic,
            sinkage: footing.plastic,
            creep: footing.creep,
            peak: left.map_or(0.0, |at| self.left[at].peak),
            ..Default::default()
        };
        (state, 0.0)
    }

    /// Units to push aside from a column pressed `depth` deeper.
    fn displaced(&self, column: Column, depth: Real, area: Real) -> Real {
        self.reshape.pushed * depth * area * self.field.density(column) / UNIT_MASS
    }

    /// Columns beside the sorted `columns` by a side or a corner that are not among them.
    fn rim(&self, columns: &[Column]) -> Vec<Column> {
        let [nx, nz] = self.size().map(|n| n as u32);
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for row in columns.chunk_by(|a, b| a.0 + 1 == b.0 && b.0 % nx != 0) {
            let (from, to) = (row[0].0, row[row.len() - 1].0);
            let k = from / nx;
            let (low, high) = ((from % nx).saturating_sub(1), (to % nx + 1).min(nx - 1));
            for k in k.saturating_sub(1)..=(k + 1).min(nz - 1) {
                runs.push((k * nx + low, k * nx + high));
            }
        }
        runs.sort_unstable();
        let mut rim = Vec::new();
        let (mut next, mut at) = (0, 0);
        for (from, to) in runs {
            for c in from.max(next)..=to {
                while at < columns.len() && columns[at].0 < c {
                    at += 1;
                }
                if columns.get(at).is_none_or(|l| l.0 != c) {
                    rim.push(Column(c));
                }
            }
            next = next.max(to + 1);
        }
        rim
    }

    /// Moves the soil that pressed columns owe onto the rim no farther than the contact width:
    /// the nearer the more, and nothing to where the body comes from.
    fn push(&mut self, pressed: &[Pressed], rim: &[Column], under: &mut [Loaded]) -> Result<()> {
        let steps = |c: Column| self.field.steps(c).map(|v| v as i64);
        let places: Vec<[i64; 2]> = rim.iter().map(|&c| steps(c)).collect();
        let mut to = Vec::new();
        for p in pressed.iter().filter(|p| p.units > 0) {
            let [i, k] = self.field.steps(p.column).map(|v| v as i64);
            let reach = ((p.width / self.spacing()).powi(2) as i64).max(2);
            let moving = p.velocity[0].hypot(p.velocity[1]) > MOVING;
            to.clear();
            for (&c, [ri, rk]) in rim.iter().zip(&places) {
                let (di, dk) = (ri - i, rk - k);
                let square = di * di + dk * dk;
                let along = di as Real * p.velocity[0] + dk as Real * p.velocity[1];
                if square <= reach && !(moving && along < 0.0) {
                    to.push((c, ((1 << 20) / square) as u32));
                }
            }
            let moved = self.field.push(p.column, p.units, &to)?;
            if let Ok(at) = under.binary_search_by_key(&p.column, |u| u.column) {
                under[at].owed -= Real::from(moved);
            }
        }
        Ok(())
    }

    /// Ends the pass over columns that have been without load for [`PASSED`].
    fn pass(&mut self, under: &[Loaded], dt: Real) -> Result<()> {
        let Some(exponent) = self.reshape.passes else {
            self.left.clear();
            return Ok(());
        };
        let loaded = |c: Column| under.binary_search_by_key(&c, |u| u.column).is_ok();
        let mut left = Vec::with_capacity(self.left.len());
        for l in self.left.iter().filter(|l| !loaded(l.column)) {
            let time = l.time + dt;
            if time < PASSED {
                left.push(Left { time, ..*l });
                continue;
            }
            let mut state = SoilColumn {
                creep: self.field.footing(l.column).creep,
                peak: l.peak,
                ..Default::default()
            };
            state.end_pass(&self.soil, l.width, exponent);
            if !self.field.is_dug(l.column) {
                self.field.set_creep(l.column, state.creep)?;
            }
        }
        for u in self.under.iter().filter(|u| !loaded(u.column)) {
            left.push(Left {
                column: u.column,
                peak: u.state.peak,
                width: u.width,
                time: 0.0,
            });
        }
        left.sort_unstable_by_key(|l| l.column);
        self.left = left;
        Ok(())
    }

    /// The field, the columns under load and those just left. Footprints, the soil's numbers and
    /// the last samples are not part of it.
    pub fn save(&self) -> Vec<u8> {
        let mut out = Pack::new();
        out.bytes(&self.field.save());
        out.whole(self.under.len() as u64);
        for u in &self.under {
            let c = &u.state;
            out.whole(u64::from(u.column.0));
            out.reals(&[c.plastic, c.sinkage, c.pressure, c.creep, c.peak]);
            out.reals(&[c.shear.x, c.shear.y, c.shear.z, u.width, u.owed]);
        }
        out.whole(self.left.len() as u64);
        for l in &self.left {
            out.whole(u64::from(l.column.0));
            out.reals(&[l.peak, l.width, l.time]);
        }
        out.finish()
    }

    /// Takes over what [`Self::save`] wrote for soil made the same way. Changes nothing if it
    /// fails.
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut from = Unpack::new(saved);
        let field = from.bytes()?;
        let size = self.size();
        let column = |from: &mut Unpack<'_>, last: &mut Option<u64>| -> Result<Column> {
            let c = from.whole()?;
            if last.is_some_and(|l| l >= c) || c >= (size[0] * size[1]) as u64 {
                return Err(Error::Storage(
                    "saved soil has a column out of place".into(),
                ));
            }
            *last = Some(c);
            Ok(Column(c as u32))
        };
        let (mut under, mut left) = (Vec::new(), Vec::new());
        let mut last = None;
        for _ in 0..from.count()? {
            let column = column(&mut from, &mut last)?;
            let [plastic, sinkage, pressure, creep, peak] = from.reals()?;
            let [x, y, z, width, owed] = from.reals()?;
            let state = SoilColumn {
                plastic,
                shear: Vec3::new(x, y, z),
                sinkage,
                pressure,
                creep,
                peak,
            };
            under.push(Loaded {
                column,
                state,
                width,
                owed,
            });
        }
        let mut last = None;
        for _ in 0..from.count()? {
            let column = column(&mut from, &mut last)?;
            let [peak, width, time] = from.reals()?;
            left.push(Left {
                column,
                peak,
                width,
                time,
            });
        }
        from.end()?;
        self.field.restore(field)?;
        self.under = under;
        self.left = left;
        Ok(())
    }

    /// Columns whose soil surface lies above the lower surface of a collider at `pose`. With
    /// slopes that slip, `near` gets these and the ones with less than a spacing of room: no
    /// soil runs in there.
    fn hits(
        &self,
        geometry: &ColliderGeometry,
        pose: Transform,
        near: &mut Vec<Column>,
    ) -> Vec<Hit> {
        let axes = Mat3::from_quat(pose.rotation);
        // How far the body reaches along x, y and z.
        let reach: [Real; 3] = match *geometry {
            ColliderGeometry::Ball { radius } => [radius; 3],
            ColliderGeometry::Cuboid { half_extents: h } => std::array::from_fn(|a| {
                (axes.x_axis[a] * h.x).abs()
                    + (axes.y_axis[a] * h.y).abs()
                    + (axes.z_axis[a] * h.z).abs()
            }),
            ColliderGeometry::Cylinder {
                half_height,
                radius,
            } => std::array::from_fn(|a| {
                let along = axes.y_axis[a];
                half_height * along.abs() + radius * (1.0 - along * along).max(0.0).sqrt()
            }),
            _ => return Vec::new(),
        };
        let c = pose.position;
        let (origin, spacing, [nx, nz]) = (self.field.origin(), self.spacing(), self.size());
        let cell = |a: usize, o: Real, n: usize| {
            let (v, reach) = (c[a], reach[a]);
            let lo = ((v - reach - o) / spacing).ceil().max(0.0) as usize;
            let hi = (((v + reach - o) / spacing).floor().max(-1.0) + 1.0) as usize;
            lo.min(n)..hi.min(n)
        };
        let below = c.y - reach[1] - 1.0;
        let mut hits = Vec::new();
        for k in cell(2, origin[1], nz) {
            for i in cell(0, origin[0], nx) {
                let column = self.column(i, k);
                let [x, z] = self.field.position(column);
                let from = Vec3::new(x, below, z);
                let Some((t, normal)) = entry(geometry, pose, from) else {
                    continue;
                };
                let bottom = below + t;
                if self.reshape.slope.is_some() && bottom - self.field.surface(column) < spacing {
                    near.push(column);
                }
                let footing = self.field.footing(column);
                // Grains of a dug column may stand where its soil stood; `apply` refuses it.
                let dug = self.field.is_dug(column);
                let sinkage = if dug {
                    footing.plastic + self.field.given(column) + spacing - bottom
                } else {
                    footing.level - bottom
                };
                if sinkage > footing.plastic {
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
        let mut inside: Vec<usize> = hits.iter().map(|h| h.column.0 as usize).collect();
        let [nx, nz] = self.size();
        inside.sort_unstable();
        let has = |c: Option<usize>| c.is_some_and(|c| inside.binary_search(&c).is_ok());
        let mut edges = 0usize;
        for &c in &inside {
            let (i, k) = (c % nx, c / nx);
            let neighbours = [
                (i + 1 < nx).then_some(c + 1),
                (i > 0).then(|| c - 1),
                (k + 1 < nz).then_some(c + nx),
                (k > 0).then(|| c - nx),
            ];
            edges += neighbours.iter().filter(|&&n| !has(n)).count();
        }
        if edges == 0 {
            return self.spacing();
        }
        2.0 * inside.len() as Real * self.spacing() / edges as Real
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
