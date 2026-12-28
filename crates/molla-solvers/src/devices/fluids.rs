//! Fluid around bodies: the inertia box and the ellipsoid model of MuJoCo in the wind of the
//! rigid world.

use std::collections::BTreeMap;

use molla_core::{Error, Result};
use molla_math::{Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyHandle, BodyKind, RigidScene};
use molla_sim::{FluidMedium, ShapeFluid, State};

use crate::passive::{ellipsoid_fluid, inertia_box_fluid};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FluidId(pub u64);

/// What stands in the fluid for a body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FluidShape {
    /// The box with the mass and the inertia of the body, at its centre of mass.
    InertiaBox,
    /// An ellipsoid at a pose in the body frame.
    Ellipsoid(Transform, ShapeFluid),
}

/// Fluid on `body`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidSpec {
    pub body: BodyHandle,
    pub shape: FluidShape,
    /// Density (kg/m³) and dynamic viscosity (Pa·s).
    pub density: Real,
    pub viscosity: Real,
}

/// Loads averaged over the last step, about the centre of the shape, world axes (N, N·m).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FluidReading {
    pub force: Vec3,
    pub torque: Vec3,
}

/// Fluids of a rigid world.
#[derive(Clone, Default)]
pub struct Fluids {
    next: u64,
    fluids: BTreeMap<FluidId, (FluidSpec, FluidReading)>,
}

impl Fluids {
    pub fn insert(&mut self, scene: &RigidScene, spec: FluidSpec) -> Result<FluidId> {
        if scene.body(spec.body).is_none() {
            return Err(Error::Build("fluid body is missing".into()));
        }
        let medium = [spec.density, spec.viscosity];
        if medium.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(Error::Build(
                "fluid density and viscosity must not be negative".into(),
            ));
        }
        self.next += 1;
        let id = FluidId(self.next);
        self.fluids.insert(id, (spec, FluidReading::default()));
        Ok(id)
    }

    pub fn remove(&mut self, id: FluidId) -> bool {
        self.fluids.remove(&id).is_some()
    }

    pub fn reading(&self, id: FluidId) -> Option<FluidReading> {
        self.fluids.get(&id).map(|f| f.1)
    }

    pub fn active(&self) -> bool {
        !self.fluids.is_empty()
    }

    pub(crate) fn before_step(&mut self) {
        for (_, reading) in self.fluids.values_mut() {
            *reading = FluidReading::default();
        }
    }

    /// Adds the loads of every fluid; `wind` gives its velocity at a point of a body.
    pub(crate) fn apply(
        &mut self,
        scene: &RigidScene,
        state: &State,
        wrenches: &mut [SpatialVector],
        weight: Real,
        wind: &dyn Fn(BodyHandle, Vec3) -> Vec3,
    ) -> Result<()> {
        if self.fluids.is_empty() {
            return Ok(());
        }
        let poses = state.body_q.host()?;
        let velocities = state.body_qd.host()?;
        let model = scene.model();
        let centers = model.body_com.host()?;
        let (masses, inertias) = (model.body_mass.host()?, model.body_inertia.host()?);
        for (spec, reading) in self.fluids.values_mut() {
            let (Some(body), Some(desc)) = (scene.body_index(spec.body), scene.body(spec.body))
            else {
                continue;
            };
            if !desc.enabled || desc.kind != BodyKind::Dynamic {
                continue;
            }
            let i = body.index();
            let com = poses[i].transform_point(centers[i]);
            let (linear, angular) = (velocities[i].linear, velocities[i].angular);
            let medium = |point| FluidMedium {
                density: spec.density,
                viscosity: spec.viscosity,
                wind: wind(spec.body, point),
            };
            let (load, arm) = match &spec.shape {
                FluidShape::InertiaBox => {
                    let turned = poses[i].rotation;
                    let (mass, inertia) = (masses[i], inertias[i]);
                    let load =
                        inertia_box_fluid(mass, inertia, turned, linear, angular, &medium(com));
                    (load, Vec3::ZERO)
                }
                FluidShape::Ellipsoid(pose, shape) => {
                    let place = poses[i].compose(pose);
                    let arm = place.position - com;
                    let linear = linear + angular.cross(arm);
                    let medium = medium(place.position);
                    let load = ellipsoid_fluid(shape, place.rotation, linear, angular, &medium);
                    (load, arm)
                }
            };
            wrenches[i].linear += load.linear;
            wrenches[i].angular += load.angular + arm.cross(load.linear);
            reading.force += load.linear * weight;
            reading.torque += load.angular * weight;
        }
        Ok(())
    }
}
