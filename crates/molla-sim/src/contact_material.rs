//! Rigid-contact material parameters and coefficient combination.

use molla_core::{Error, Result};
use molla_math::Real;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrictionCoefficients {
    pub mu_static: Real,
    pub mu_dynamic: Real,
}

impl FrictionCoefficients {
    pub fn validate(self) -> Result<()> {
        if !self.mu_static.is_finite()
            || !self.mu_dynamic.is_finite()
            || self.mu_dynamic < 0.0
            || self.mu_static < self.mu_dynamic
        {
            return Err(Error::Build(
                "friction requires finite 0 <= mu_dynamic <= mu_static".into(),
            ));
        }
        Ok(())
    }

    pub fn uniform(coefficient: Real) -> Self {
        Self {
            mu_static: coefficient,
            mu_dynamic: coefficient,
        }
    }
}

/// Pair rule priority is Average < Min < Multiply < Max.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub enum CoefficientCombineRule {
    #[default]
    Average,
    Min,
    Multiply,
    Max,
}

impl CoefficientCombineRule {
    pub fn combine(self, other: Self, a: Real, b: Real) -> Real {
        match self.max(other) {
            Self::Average => 0.5 * a + 0.5 * b,
            Self::Min => a.min(b),
            Self::Multiply => a * b,
            Self::Max => a.max(b),
        }
    }
}

/// Soft-constraint reference acceleration, MuJoCo `solref`.
///
/// Positive values are `(timeconst, dampratio)`; non-positive values are the
/// direct form `(-stiffness, -damping)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolRef {
    pub timeconst: Real,
    pub dampratio: Real,
}

impl Default for SolRef {
    fn default() -> Self {
        Self {
            timeconst: 0.02,
            dampratio: 1.0,
        }
    }
}

impl SolRef {
    #[must_use]
    pub const fn new(timeconst: Real, dampratio: Real) -> Self {
        Self {
            timeconst,
            dampratio,
        }
    }

    /// Direct stiffness (1/s^2) and damping (1/s) in constraint space.
    #[must_use]
    pub fn direct(stiffness: Real, damping: Real) -> Self {
        Self {
            timeconst: -stiffness,
            dampratio: -damping,
        }
    }

    #[must_use]
    pub fn is_direct(self) -> bool {
        self.timeconst <= 0.0
    }

    pub fn validate(self) -> Result<()> {
        let standard = self.timeconst > 0.0 && self.dampratio > 0.0;
        let direct = self.timeconst <= 0.0 && self.dampratio <= 0.0;
        if !self.timeconst.is_finite() || !self.dampratio.is_finite() || !(standard || direct) {
            return Err(Error::Build(
                "solref needs positive (timeconst, dampratio) or non-positive direct values".into(),
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn mix(self, other: Self) -> Self {
        Self {
            timeconst: 0.5 * (self.timeconst + other.timeconst),
            dampratio: 0.5 * (self.dampratio + other.dampratio),
        }
    }
}

/// Soft-constraint impedance profile, MuJoCo `solimp`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolImp {
    pub dmin: Real,
    pub dmax: Real,
    pub width: Real,
    pub midpoint: Real,
    pub power: Real,
}

impl Default for SolImp {
    fn default() -> Self {
        Self {
            dmin: 0.9,
            dmax: 0.95,
            width: 0.001,
            midpoint: 0.5,
            power: 2.0,
        }
    }
}

impl SolImp {
    const MIN_IMP: Real = 1.0e-4;
    const MAX_IMP: Real = 0.9999;

    pub fn validate(self) -> Result<()> {
        let values = [self.dmin, self.dmax, self.width, self.midpoint, self.power];
        if values.iter().any(|v| !v.is_finite())
            || self.width < 0.0
            || self.power < 1.0
            || !(0.0..=1.0).contains(&self.dmin)
            || !(0.0..=1.0).contains(&self.dmax)
            || !(0.0..=1.0).contains(&self.midpoint)
        {
            return Err(Error::Build("solimp values are out of range".into()));
        }
        Ok(())
    }

    /// Clamped `dmax`, the impedance reached beyond `width`.
    #[must_use]
    pub fn dmax_clamped(self) -> Real {
        self.dmax.clamp(Self::MIN_IMP, Self::MAX_IMP)
    }

    /// Impedance at constraint violation `violation`.
    #[must_use]
    pub fn impedance(self, violation: Real) -> Real {
        let dmin = self.dmin.clamp(Self::MIN_IMP, Self::MAX_IMP);
        let dmax = self.dmax_clamped();
        let width = self.width.max(0.0);
        if dmin == dmax || width <= 1.0e-15 {
            return 0.5 * (dmin + dmax);
        }
        let x = violation.abs() / width;
        if x >= 1.0 {
            return dmax;
        }
        let mid = self.midpoint.clamp(Self::MIN_IMP, Self::MAX_IMP);
        let power = self.power.max(1.0);
        let y = if power == 1.0 {
            x
        } else if x <= mid {
            x.powf(power) / mid.powf(power - 1.0)
        } else {
            1.0 - (1.0 - x).powf(power) / (1.0 - mid).powf(power - 1.0)
        };
        dmin + y * (dmax - dmin)
    }

    #[must_use]
    pub fn mix(self, other: Self) -> Self {
        Self {
            dmin: 0.5 * (self.dmin + other.dmin),
            dmax: 0.5 * (self.dmax + other.dmax),
            width: 0.5 * (self.width + other.width),
            midpoint: 0.5 * (self.midpoint + other.midpoint),
            power: 0.5 * (self.power + other.power),
        }
    }
}

/// Contact dimensionality, MuJoCo `condim`; a pair uses the larger of its two shapes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum ContactConeDim {
    /// Normal force only (condim 1).
    Frictionless1D,
    /// Normal and two sliding directions (condim 3).
    #[default]
    Sliding3D,
    /// Sliding plus torsion about the normal (condim 4).
    Torsional4D,
    /// Sliding, torsion and two rolling directions (condim 6).
    Rolling6D,
}

impl ContactConeDim {
    #[must_use]
    pub const fn condim(self) -> usize {
        match self {
            Self::Frictionless1D => 1,
            Self::Sliding3D => 3,
            Self::Torsional4D => 4,
            Self::Rolling6D => 6,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactMaterial {
    /// Explicit pair; None uses the legacy shape coefficient for both regimes.
    pub friction: Option<FrictionCoefficients>,
    /// Normal spring stiffness of each contact point in N/m; the points of a contact add up.
    pub stiffness: Real,
    /// Compression damping of each contact point in N s/m; the points of a contact add up.
    pub damping: Real,
    /// Tangential viscous gain in N s/m, capped by Coulomb friction.
    pub friction_stiffness: Real,
    /// Tangential speed regularization in m/s.
    pub friction_smoothing: Real,
    pub friction_combine: CoefficientCombineRule,
    /// Contact dimensionality used by the convex constraint solver.
    pub cone_dim: ContactConeDim,
    /// Torsional friction (m): spin torque per unit normal force, condim 4 and 6.
    pub torsional_friction: Real,
    /// Rolling friction (m): rolling torque per unit normal force, condim 6.
    pub rolling_friction: Real,
    /// Soft-contact reference acceleration.
    pub solref: SolRef,
    /// Soft-contact impedance.
    pub solimp: SolImp,
}

impl Default for ContactMaterial {
    fn default() -> Self {
        Self {
            friction: None,
            stiffness: 1.0e5,
            damping: 1.0e3,
            friction_stiffness: 1.0e3,
            friction_smoothing: 0.01,
            friction_combine: CoefficientCombineRule::Max,
            cone_dim: ContactConeDim::Sliding3D,
            torsional_friction: 0.0,
            rolling_friction: 0.0,
            solref: SolRef::default(),
            solimp: SolImp::default(),
        }
    }
}

impl ContactMaterial {
    pub fn validate(self) -> Result<()> {
        if let Some(friction) = self.friction {
            friction.validate()?;
        }
        if [
            self.stiffness,
            self.damping,
            self.friction_stiffness,
            self.friction_smoothing,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(Error::Build(
                "contact material requires finite nonnegative coefficients".into(),
            ));
        }
        if [self.torsional_friction, self.rolling_friction]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(Error::Build(
                "torsional and rolling friction must be finite and nonnegative".into(),
            ));
        }
        self.solref.validate()?;
        self.solimp.validate()
    }

    pub fn averaged(self, other: Self) -> Self {
        Self {
            friction: self
                .friction
                .zip(other.friction)
                .map(|(a, b)| FrictionCoefficients {
                    mu_static: self.friction_combine.combine(
                        other.friction_combine,
                        a.mu_static,
                        b.mu_static,
                    ),
                    mu_dynamic: self.friction_combine.combine(
                        other.friction_combine,
                        a.mu_dynamic,
                        b.mu_dynamic,
                    ),
                }),
            stiffness: 0.5 * self.stiffness + 0.5 * other.stiffness,
            damping: 0.5 * self.damping + 0.5 * other.damping,
            friction_stiffness: 0.5 * self.friction_stiffness + 0.5 * other.friction_stiffness,
            friction_smoothing: 0.5 * self.friction_smoothing + 0.5 * other.friction_smoothing,
            friction_combine: self.friction_combine.max(other.friction_combine),
            cone_dim: self.cone_dim.max(other.cone_dim),
            torsional_friction: self.torsional_friction.max(other.torsional_friction),
            rolling_friction: self.rolling_friction.max(other.rolling_friction),
            solref: self.solref.mix(other.solref),
            solimp: self.solimp.mix(other.solimp),
        }
    }
}
