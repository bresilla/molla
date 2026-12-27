//! Materials of tetrahedral soft bodies and cloth meshes.

use molla_core::{Error, Result};
use molla_math::Real;
use molla_math::constitutive::{
    ElasticMaterial, ElasticModel, ElementLaw, PlateBending, VonMises, Woven,
};

use crate::TetViscosity;

/// Elastic, plastic and viscous response of one tetrahedral region.
#[derive(Clone, Copy, Debug)]
pub struct TetMaterial {
    pub elastic: ElasticMaterial,
    pub plasticity: VonMises,
    pub viscosity: TetViscosity,
}

impl From<ElasticMaterial> for TetMaterial {
    fn from(elastic: ElasticMaterial) -> Self {
        Self {
            elastic,
            plasticity: VonMises::NONE,
            viscosity: TetViscosity::default(),
        }
    }
}

impl TetMaterial {
    /// Stable Neo-Hookean solid from Young's modulus (Pa) and Poisson ratio.
    pub fn neo_hookean(youngs: Real, poisson: Real) -> Result<Self> {
        Ok(ElasticMaterial::from_youngs_poisson(
            ElasticModel::StableNeoHookean,
            youngs,
            poisson,
            3,
        )?
        .into())
    }

    #[must_use]
    pub fn with_plasticity(mut self, plasticity: VonMises) -> Self {
        self.plasticity = plasticity;
        self
    }

    #[must_use]
    pub fn with_viscosity(mut self, viscosity: TetViscosity) -> Self {
        self.viscosity = viscosity;
        self
    }

    pub fn validate(&self) -> Result<()> {
        self.elastic.validate(3)?;
        self.plasticity.validate()?;
        self.viscosity.validate()
    }
}

/// In-plane, bending and stretch-limit response of a cloth or shell mesh.
#[derive(Clone, Copy, Debug)]
pub struct ClothMaterial {
    /// Membrane law; energy density is integrated over `area * thickness`.
    pub membrane: ElementLaw,
    /// Sheet thickness (m).
    pub thickness: Real,
    /// Kirchhoff plate bending; zero rigidity disables bending.
    pub bending: PlateBending,
    /// Mass per unit area (kg/m^2).
    pub areal_density: Real,
    /// Largest edge strain kept by the stretch limiter (0.1 = 10%), if any.
    pub max_stretch: Option<Real>,
    /// Membrane viscosity (Pa s): viscous stress `2 eta dE/dt` on the Green strain rate.
    pub viscosity: Real,
}

impl ClothMaterial {
    /// Stable Neo-Hookean plane-stress sheet bending as a plate of rigidity
    /// `E t^3 / (12 (1 - nu^2))` with the same Poisson ratio.
    pub fn neo_hookean(
        youngs: Real,
        poisson: Real,
        thickness: Real,
        areal_density: Real,
    ) -> Result<Self> {
        let membrane = ElasticMaterial::from_youngs_poisson(
            ElasticModel::StableNeoHookean,
            youngs,
            poisson,
            2,
        )?;
        let material = Self {
            membrane: membrane.into(),
            thickness,
            bending: PlateBending {
                rigidity: youngs * thickness.powi(3) / (12.0 * (1.0 - poisson * poisson)),
                poisson,
            },
            areal_density,
            max_stretch: None,
            viscosity: 0.0,
        };
        material.validate()?;
        Ok(material)
    }

    /// Woven sheet of `thickness` with stiffness per unit width (N/m) along the warp, along
    /// the weft and in shear, the shear stiffness being the force per width over the shear
    /// angle; no bending until [`Self::with_bending`]. Its meshes need thread directions.
    pub fn woven(
        warp: Real,
        weft: Real,
        shear: Real,
        thickness: Real,
        areal_density: Real,
    ) -> Result<Self> {
        if !thickness.is_finite() || thickness <= 0.0 {
            return Err(Error::Build(
                "woven cloth needs a positive thickness".into(),
            ));
        }
        let material = Self {
            membrane: ElementLaw::Woven(Woven {
                warp: warp / thickness,
                weft: weft / thickness,
                shear: shear / thickness,
            }),
            thickness,
            bending: PlateBending {
                rigidity: 0.0,
                poisson: 0.0,
            },
            areal_density,
            max_stretch: None,
            viscosity: 0.0,
        };
        material.validate()?;
        Ok(material)
    }

    #[must_use]
    pub fn with_bending(mut self, rigidity: Real) -> Self {
        self.bending.rigidity = rigidity;
        self
    }

    #[must_use]
    pub fn with_max_stretch(mut self, max_stretch: Real) -> Self {
        self.max_stretch = Some(max_stretch);
        self
    }

    #[must_use]
    pub fn with_viscosity(mut self, viscosity: Real) -> Self {
        self.viscosity = viscosity;
        self
    }

    pub fn validate(&self) -> Result<()> {
        self.membrane.validate(2)?;
        self.bending.validate()?;
        let positive = |v: Real| v.is_finite() && v > 0.0;
        if !positive(self.thickness)
            || !positive(self.areal_density)
            || self.max_stretch.is_some_and(|s| !positive(s))
            || !self.viscosity.is_finite()
            || self.viscosity < 0.0
        {
            return Err(Error::Build(
                "cloth material needs positive thickness and areal density, \
                 a positive stretch limit and a non-negative viscosity"
                    .into(),
            ));
        }
        Ok(())
    }
}
