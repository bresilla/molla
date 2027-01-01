//! Aerodynamics: the air bodies move through, the water below it, and the drag they feel.
//!
//! The wind is a [`Wind`] sampled at the centre of pressure of every drag
//! element and at every rotor, unless the host gives a body its own velocity.
//! Drag is quadratic in the airspeed along each axis of a drag frame on the
//! body and acts at the frame's origin, the centre of pressure, every substep.

use std::collections::BTreeMap;

use molla_core::{Error, Result};
use molla_math::{Real, SpatialVector, Transform, Vec3};
use molla_sim::State;
use molla_sim::runtime::{BodyHandle, BodyKind, RigidScene};
use molla_wind::Wind;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DragId(pub u64);

/// Sea-level air density (kg/m³).
pub const AIR_DENSITY: Real = 1.225;
/// Dynamic viscosity of air at 15 C (Pa s).
pub const AIR_VISCOSITY: Real = 1.81e-5;

/// Still water below a level plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Water {
    /// Height of the surface (m).
    pub level: Real,
    /// Density (kg/m³) and dynamic viscosity (Pa·s).
    pub density: Real,
    pub viscosity: Real,
}

impl Water {
    /// Fresh water at 20 C with its surface at `level`.
    #[must_use]
    pub const fn fresh(level: Real) -> Self {
        Self {
            level,
            density: 998.0,
            viscosity: 1.0e-3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragSpec {
    pub body: BodyHandle,
    /// Drag frame in the body frame; its origin is the centre of pressure.
    pub frame: Transform,
    /// Drag coefficient times area along the frame's X, Y and Z (m²).
    pub area: Vec3,
    /// Air density (kg/m³).
    pub density: Real,
}

/// A drag element's airspeed and load over the last step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DragReading {
    /// Airspeed of the centre of pressure in the drag frame (m/s).
    pub airspeed: Vec3,
    /// Drag force in world axes (N), averaged over the step.
    pub force: Vec3,
    /// The wind at the body (m/s, world).
    pub wind: Vec3,
}

/// Wind and drag of a rigid world.
#[derive(Clone, Default)]
pub struct Aero {
    wind: Wind,
    water: Option<Water>,
    /// Start of this step and of the next one (s).
    time: Real,
    next_time: Real,
    body_wind: BTreeMap<BodyHandle, Vec3>,
    next: u64,
    drags: BTreeMap<DragId, (DragSpec, DragReading)>,
}

impl Aero {
    /// The wind of every body without one of its own: a velocity (m/s, world) or a field.
    pub fn set_wind(&mut self, wind: impl Into<Wind>) -> Result<()> {
        let wind = wind.into();
        if !wind.is_finite() {
            return Err(Error::Build("wind must be finite".into()));
        }
        self.wind = wind;
        Ok(())
    }

    /// The wind one body flies in, or `None` for the world's.
    pub fn set_body_wind(&mut self, body: BodyHandle, wind: Option<Vec3>) -> Result<()> {
        match wind {
            Some(w) if !w.is_finite() => Err(Error::Build("wind must be finite".into())),
            Some(w) => {
                self.body_wind.insert(body, w);
                Ok(())
            }
            None => {
                self.body_wind.remove(&body);
                Ok(())
            }
        }
    }

    /// Water below the air, or `None` for air everywhere. Wings and hulls feel it.
    pub fn set_water(&mut self, water: Option<Water>) -> Result<()> {
        if water.is_some_and(|w| {
            !w.level.is_finite()
                || !w.density.is_finite()
                || !w.viscosity.is_finite()
                || w.density <= 0.0
                || w.viscosity <= 0.0
        }) {
            return Err(Error::Build(
                "water needs a level and a positive density and viscosity".into(),
            ));
        }
        self.water = water;
        Ok(())
    }

    pub fn water(&self) -> Option<Water> {
        self.water
    }

    /// Density and viscosity around a part whose share `wet` is in the water.
    #[must_use]
    pub fn medium(&self, wet: Real) -> [Real; 2] {
        match self.water {
            Some(water) => [
                AIR_DENSITY + (water.density - AIR_DENSITY) * wet,
                AIR_VISCOSITY + (water.viscosity - AIR_VISCOSITY) * wet,
            ],
            None => [AIR_DENSITY, AIR_VISCOSITY],
        }
    }

    pub fn wind(&self) -> &Wind {
        &self.wind
    }

    /// The air velocity at `point` of `body` now.
    pub fn wind_at(&self, body: BodyHandle, point: Vec3) -> Vec3 {
        match self.body_wind.get(&body) {
            Some(wind) => *wind,
            None => self.wind.at(point, self.time),
        }
    }

    /// Time at which the wind is sampled (s): the start of the last step.
    pub fn time(&self) -> Real {
        self.time
    }

    pub fn set_time(&mut self, time: Real) {
        self.time = time;
        self.next_time = time;
    }

    pub fn insert(&mut self, scene: &RigidScene, spec: DragSpec) -> Result<DragId> {
        if scene.body(spec.body).is_none() {
            return Err(Error::Build("drag body is missing".into()));
        }
        if !spec.area.is_finite()
            || spec.area.min_element() < 0.0
            || spec.density.is_nan()
            || spec.density < 0.0
        {
            return Err(Error::Build(
                "drag areas and air density must be nonnegative".into(),
            ));
        }
        self.next += 1;
        let id = DragId(self.next);
        self.drags.insert(id, (spec, DragReading::default()));
        Ok(id)
    }

    pub fn remove(&mut self, id: DragId) -> bool {
        self.drags.remove(&id).is_some()
    }

    pub fn reading(&self, id: DragId) -> Option<DragReading> {
        self.drags.get(&id).map(|(_, r)| *r)
    }

    /// Whether any body feels the air.
    pub fn active(&self) -> bool {
        !self.drags.is_empty()
    }

    pub(crate) fn before_step(&mut self, dt: Real) {
        self.time = self.next_time;
        self.next_time += dt;
        self.body_wind.retain(|_, w| w.is_finite());
        for (_, reading) in self.drags.values_mut() {
            reading.force = Vec3::ZERO;
        }
    }

    pub(crate) fn apply(
        &mut self,
        scene: &RigidScene,
        state: &State,
        wrenches: &mut [SpatialVector],
        weight: Real,
    ) -> Result<()> {
        if self.drags.is_empty() {
            return Ok(());
        }
        let poses = state.body_q.host()?;
        let velocities = state.body_qd.host()?;
        let centers = scene.model().body_com.host()?;
        let (wind, time, body_wind) = (&self.wind, self.time, &self.body_wind);
        for (spec, reading) in self.drags.values_mut() {
            let (Some(body), Some(desc)) = (scene.body_index(spec.body), scene.body(spec.body))
            else {
                continue;
            };
            if !desc.enabled || desc.kind != BodyKind::Dynamic {
                continue;
            }
            let i = body.index();
            let frame = poses[i].compose(&spec.frame);
            let arm = frame.position - poses[i].transform_point(centers[i]);
            let air_wind = match body_wind.get(&spec.body) {
                Some(wind) => *wind,
                None => wind.at(frame.position, time),
            };
            let air = velocities[i].linear + velocities[i].angular.cross(arm) - air_wind;
            let local = frame.rotation.conjugate() * air;
            let drag = -0.5 * spec.density * spec.area * local.abs() * local;
            let force = frame.rotation * drag;
            wrenches[i].linear += force;
            wrenches[i].angular += arm.cross(force);
            reading.airspeed = local;
            reading.force += force * weight;
            reading.wind = air_wind;
        }
        Ok(())
    }
}
