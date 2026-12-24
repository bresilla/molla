//! MuJoCo modelling layer carried by a [`Model`]: names, sites, keyframes, tendons,
//! actuators and the parameters of passive forces (joint springs, body
//! gravity compensation and the fluid medium).

use molla_core::{BodyId, Error, JointId, Result, ShapeId};
use molla_math::{Real, Vec3};

use crate::actuator::GeneralActuator;
use crate::fluid::{ShapeFluid, fluid_semi_axes};
use crate::keyframe::Keyframe;
use crate::kinematics::joint_type_from_u32;
use crate::site::Site;
use crate::tendon::{Tendon, resolve_spring_lengths, validate_tendons};
use crate::{JointType, Model, ModelBuilder};

/// Fluid medium filling the scene (MuJoCo `option density/viscosity/wind`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FluidMedium {
    /// Fluid density (kg/m³); drives quadratic drag and lift.
    pub density: Real,
    /// Dynamic viscosity (Pa s); drives linear (Stokes) drag.
    pub viscosity: Real,
    /// Uniform wind velocity (m/s, world).
    pub wind: Vec3,
}

impl FluidMedium {
    /// True when the medium exerts no force.
    #[must_use]
    pub fn is_inert(&self) -> bool {
        self.density == 0.0 && self.viscosity == 0.0
    }
}

/// Coefficients of the ellipsoid fluid model for one shape (MuJoCo `fluidcoef`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipsoidFluid {
    /// Blunt drag coefficient.
    pub blunt_drag: Real,
    /// Slender drag coefficient.
    pub slender_drag: Real,
    /// Angular drag coefficient.
    pub angular_drag: Real,
    /// Kutta lift coefficient.
    pub kutta_lift: Real,
    /// Magnus lift coefficient.
    pub magnus_lift: Real,
    /// Overall scale of the fluid interaction.
    pub interaction: Real,
}

impl Default for EllipsoidFluid {
    fn default() -> Self {
        Self {
            blunt_drag: 0.5,
            slender_drag: 0.25,
            angular_drag: 1.5,
            kutta_lift: 1.0,
            magnus_lift: 1.0,
            interaction: 1.0,
        }
    }
}

/// Compiled passive force parameters.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PassiveParams {
    /// Fluid medium.
    pub medium: FluidMedium,
    /// Fraction of each body's weight cancelled at its COM; length `body_count`.
    pub body_gravcomp: Vec<Real>,
    /// Ellipsoid fluid model per shape; bodies without one use the inertia-box model.
    pub shape_fluid: Vec<Option<ShapeFluid>>,
    /// Spring stiffness per joint; length `joint_count`.
    pub joint_stiffness: Vec<Real>,
    /// Spring reference per joint coordinate; length `joint_coord_total`.
    pub joint_spring_ref: Vec<Real>,
}

/// Modelling layer of a compiled [`Model`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelLayer {
    /// Sites in id order.
    pub sites: Vec<Site>,
    /// Keyframes in insertion order.
    pub keyframes: Vec<Keyframe>,
    /// Tendons in id order.
    pub tendons: Vec<Tendon>,
    /// Actuators compiled into the model.
    pub actuators: Vec<GeneralActuator>,
    /// Passive force parameters.
    pub passive: PassiveParams,
    /// Body names in id order; empty for unnamed bodies.
    pub body_names: Vec<String>,
    /// Joint names in id order; empty for unnamed joints.
    pub joint_names: Vec<String>,
}

/// Builder side of [`ModelLayer`].
#[derive(Debug, Default)]
pub(crate) struct LayerBuilder {
    pub sites: Vec<Site>,
    pub keyframes: Vec<Keyframe>,
    pub tendons: Vec<Tendon>,
    pub actuators: Vec<GeneralActuator>,
    pub medium: FluidMedium,
    pub gravcomp: Vec<(BodyId, Real)>,
    pub shape_fluid: Vec<(ShapeId, EllipsoidFluid)>,
    pub joint_stiffness: Vec<(JointId, Real)>,
    pub joint_spring_ref: Vec<(JointId, Vec<Real>)>,
    pub body_names: Vec<(usize, String)>,
    pub joint_names: Vec<(usize, String)>,
}

impl LayerBuilder {
    /// Validate against the compiled `model` and attach the layer to it.
    pub(crate) fn compile_into(self, mut model: Model) -> Result<Model> {
        for s in &self.sites {
            if s.body != BodyId::NONE && s.body.index() >= model.body_count {
                return Err(Error::Build(format!("site '{}': unknown body", s.name)));
            }
        }
        model.layer.sites = self.sites;
        let mut tendons = self.tendons;
        validate_tendons(&model, &tendons)?;
        resolve_spring_lengths(&model, &mut tendons)?;
        model.layer.tendons = tendons;
        for a in &self.actuators {
            a.validate(&model)?;
        }
        model.layer.actuators = self.actuators;
        for k in &self.keyframes {
            k.validate(&model)?;
        }
        model.layer.keyframes = self.keyframes;

        let mut passive = PassiveParams {
            medium: self.medium,
            body_gravcomp: vec![0.0; model.body_count],
            shape_fluid: vec![None; model.shape_count],
            joint_stiffness: vec![0.0; model.joint_count],
            joint_spring_ref: model.initial_joint_q.host()?.to_vec(),
        };
        for (b, g) in self.gravcomp {
            *passive
                .body_gravcomp
                .get_mut(b.index())
                .ok_or_else(|| Error::Build(format!("gravcomp: unknown body {}", b.0)))? = g;
        }
        for (s, f) in self.shape_fluid {
            let axes = model
                .shape_geometry
                .get(s.index())
                .and_then(fluid_semi_axes)
                .ok_or_else(|| {
                    Error::Build(format!("fluid: shape {} has no ellipsoid extent", s.0))
                })?;
            passive.shape_fluid[s.index()] = Some(ShapeFluid::new(f, axes));
        }
        let types = model.joint_type.host()?;
        let coord = model.joint_coord_offset.host()?;
        for (j, k) in self.joint_stiffness {
            if j.index() >= model.joint_count {
                return Err(Error::Build(format!(
                    "joint stiffness: unknown joint {}",
                    j.0
                )));
            }
            if !matches!(
                joint_type_from_u32(types[j.index()]),
                JointType::Revolute | JointType::Prismatic | JointType::Ball | JointType::Free
            ) {
                return Err(Error::Build(format!(
                    "joint stiffness: joint {} must be revolute, prismatic, ball or free",
                    j.0
                )));
            }
            passive.joint_stiffness[j.index()] = k;
        }
        for (j, r) in self.joint_spring_ref {
            if j.index() >= model.joint_count {
                return Err(Error::Build(format!(
                    "joint spring ref: unknown joint {}",
                    j.0
                )));
            }
            let (c0, c1) = (coord[j.index()] as usize, coord[j.index() + 1] as usize);
            if r.len() != c1 - c0 || r.iter().any(|v| !v.is_finite()) {
                return Err(Error::Build(format!(
                    "joint spring ref: joint {} needs {} finite coordinates",
                    j.0,
                    c1 - c0
                )));
            }
            passive.joint_spring_ref[c0..c1].copy_from_slice(&r);
        }
        model.layer.passive = passive;
        let (bodies, joints) =
            crate::names::compile_names(&model, self.body_names, self.joint_names)?;
        model.layer.body_names = bodies;
        model.layer.joint_names = joints;
        Ok(model)
    }
}

impl ModelBuilder {
    /// Cancel `fraction` of `body`'s weight with a force at its COM (MuJoCo `gravcomp`).
    pub fn set_body_gravcomp(&mut self, body: BodyId, fraction: Real) -> Result<()> {
        if body.index() >= self.body_count() || !fraction.is_finite() {
            return Err(Error::Build(
                "set_body_gravcomp: unknown body or non-finite fraction".into(),
            ));
        }
        self.layer.gravcomp.retain(|(b, _)| *b != body);
        self.layer.gravcomp.push((body, fraction));
        Ok(())
    }

    /// Fill the scene with a fluid medium.
    pub fn set_fluid_medium(&mut self, medium: FluidMedium) -> Result<()> {
        let valid = |v: Real| v.is_finite() && v >= 0.0;
        if !(valid(medium.density) && valid(medium.viscosity) && medium.wind.is_finite()) {
            return Err(Error::Build(
                "set_fluid_medium: density and viscosity must be finite and nonnegative".into(),
            ));
        }
        self.layer.medium = medium;
        Ok(())
    }

    /// Use the ellipsoid fluid model for `shape` (its body then skips the inertia-box model).
    pub fn set_shape_fluid(&mut self, shape: ShapeId, fluid: EllipsoidFluid) -> Result<()> {
        if shape.index() >= self.shape_count() {
            return Err(Error::Build(format!(
                "set_shape_fluid: unknown shape {}",
                shape.0
            )));
        }
        self.layer.shape_fluid.retain(|(s, _)| *s != shape);
        self.layer.shape_fluid.push((shape, fluid));
        Ok(())
    }

    /// Passive joint spring stiffness (N/m, N m/rad), pulling toward the spring reference.
    pub fn set_joint_stiffness(&mut self, joint: JointId, stiffness: Real) -> Result<()> {
        if !(stiffness.is_finite() && stiffness >= 0.0) {
            return Err(Error::Build(
                "set_joint_stiffness: stiffness must be nonnegative".into(),
            ));
        }
        self.layer.joint_stiffness.retain(|(j, _)| *j != joint);
        self.layer.joint_stiffness.push((joint, stiffness));
        Ok(())
    }

    /// Spring reference coordinates of `joint` (defaults to its initial coordinates).
    pub fn set_joint_spring_ref(&mut self, joint: JointId, reference: &[Real]) -> Result<()> {
        self.layer.joint_spring_ref.retain(|(j, _)| *j != joint);
        self.layer
            .joint_spring_ref
            .push((joint, reference.to_vec()));
        Ok(())
    }
}

impl Model {
    /// Compiled passive force parameters.
    #[must_use]
    pub fn passive_params(&self) -> &PassiveParams {
        &self.layer.passive
    }
}
