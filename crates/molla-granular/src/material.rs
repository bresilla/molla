//! Granular material parameters and presets.

use crate::variation::{self, Variation};
use glam::Vec3;

/// Evolution of the friction angle with accumulated plastic strain `q`:
/// `phi(q) = h0 + (h1 * q - h3) * exp(-h2 * q)` in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hardening {
    pub h0: f32,
    pub h1: f32,
    pub h2: f32,
    pub h3: f32,
}

impl Hardening {
    /// `h0 = 35, h1 = 9, h2 = 0.2, h3 = 10`: 25 degrees when loose, peaking near 42 and settling at 35.
    pub fn klar() -> Self {
        Self {
            h0: 35.0,
            h1: 9.0,
            h2: 0.2,
            h3: 10.0,
        }
    }

    /// Friction angle in degrees after plastic strain `q`.
    pub fn friction_angle(&self, q: f32) -> f32 {
        self.h0 + (self.h1 * q - self.h3) * (-self.h2 * q).exp()
    }
}

/// Yield surface of the plastic return in principal stress space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum YieldSurface {
    /// Drucker-Prager cone through the Mohr-Coulomb compression meridian,
    /// stronger than Mohr-Coulomb away from triaxial compression.
    #[default]
    DruckerPrager,
    /// Mohr-Coulomb pyramid `(t1 - t3) + (t1 + t3) sin(phi) <= 2 c cos(phi)`
    /// on the largest and smallest principal stresses. The flow keeps volume,
    /// so in plane-strain shear the medium fails at `atan(sin(phi))` (Davis
    /// 1968), and heaps stand near that lower angle.
    MohrCoulomb,
}

/// Elastoplastic description of one granular medium.
///
/// Elasticity is Hencky (logarithmic strain) with Lame parameters derived
/// from `youngs` and `poisson`; plasticity returns isochorically onto the
/// `yield_surface` set by `friction_angle`, optionally hardened by plastic
/// strain. Cohesion shifts the apex into tension, where a cap on the mean
/// stress bounds how hard the medium can be pulled apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GranularMaterial {
    /// Bulk density of the packed medium, kg/m^3.
    pub density: f32,
    /// Young's modulus of the packing, Pa.
    pub youngs: f32,
    /// Poisson ratio of the packing.
    pub poisson: f32,
    /// Internal friction angle in degrees, used when `hardening` is `None`.
    pub friction_angle: f32,
    /// Optional plastic-strain dependence of the friction angle.
    pub hardening: Option<Hardening>,
    /// Surface the friction angle and cohesion define.
    pub yield_surface: YieldSurface,
    /// Mohr-Coulomb cohesion, Pa; zero for dry grains.
    pub cohesion: f32,
    /// Largest mean tensile stress, Pa, capped at the cone apex
    /// `cohesion / tan(friction_angle)`.
    pub tensile_strength: f32,
    /// Plastic strain at which cohesion and tensile strength, falling steadily, are gone, so that
    /// torn soil crumbles; `None` keeps both.
    pub tear_strain: Option<f32>,
    /// Normal stress on the plane of shear from which soil packs instead of opening, Pa. Below it,
    /// plastic strain counts towards `tear_strain` the less the higher the stress; from it on, not
    /// at all. `None` counts all of it.
    pub tear_pressure: Option<f32>,
    /// Share of `density` from which soil without any cohesion left carries load again; looser, it
    /// falls. An input: it says how densely crumbled soil comes to lie. A rotary tiller leaves 0.73
    /// to 0.84 of a firm soil of 1400 kg/m^3 dry, which is 1700 kg/m^3 with about 20 % of water.
    /// `None` leaves it to the volume each grain has seen open and close. Without `tear_strain` it
    /// has no effect.
    pub loose_density: Option<f32>,
    /// Mean grain diameter, m; [`GranularConfig::with_grain_size`](crate::GranularConfig::with_grain_size)
    /// seeds one particle per grain of this size.
    pub grain_diameter: f32,
    /// Scatter of cohesion, friction and density from place to place.
    pub variation: Option<Variation>,
}

impl GranularMaterial {
    /// Dry quartz sand: 0.3 mm grains, 1600 kg/m^3, 33 degree friction angle.
    pub fn dry_sand() -> Self {
        Self {
            density: 1600.0,
            youngs: 3.5e5,
            poisson: 0.3,
            friction_angle: 33.0,
            hardening: None,
            yield_surface: YieldSurface::DruckerPrager,
            cohesion: 0.0,
            tensile_strength: 0.0,
            tear_strain: None,
            tear_pressure: None,
            loose_density: None,
            grain_diameter: 3.0e-4,
            variation: None,
        }
    }

    /// Damp sand held by capillary bridges: 500 Pa cohesion, so a vertical
    /// cut stands about 0.2 m by Rankine, with tensile strength equal to the
    /// cohesion.
    pub fn damp_sand() -> Self {
        Self {
            density: 1700.0,
            cohesion: 500.0,
            tensile_strength: 500.0,
            ..Self::dry_sand()
        }
    }

    /// Loose dry medium gravel: 10 mm grains, 1650 kg/m^3, 40 degree
    /// friction angle.
    pub fn gravel() -> Self {
        Self {
            density: 1650.0,
            friction_angle: 40.0,
            grain_diameter: 0.01,
            ..Self::dry_sand()
        }
    }

    /// Dry wheat: 4.6 mm equivalent grains, 750 kg/m^3, 27 degree friction
    /// angle.
    pub fn grain() -> Self {
        Self {
            density: 750.0,
            friction_angle: 27.0,
            grain_diameter: 0.0046,
            ..Self::dry_sand()
        }
    }

    /// Share of the cohesion left after plastic strain `q`.
    pub fn cohesion_left(&self, q: f32) -> f32 {
        self.tear_strain
            .map_or(1.0, |tear| (1.0 - q / tear).clamp(0.0, 1.0))
    }

    /// Share of a plastic strain step that counts towards the tearing of soil, for the principal
    /// Kirchhoff stresses `tau` after it and a friction angle of `phi` degrees.
    pub fn tearing(&self, tau: Vec3, phi: f32) -> f32 {
        let (high, low) = (tau.max_element(), tau.min_element());
        let normal = -0.5 * (high + low) - 0.5 * (high - low) * phi.to_radians().sin();
        self.tear_pressure
            .map_or(1.0, |full| (1.0 - normal / full).clamp(0.0, 1.0))
    }

    /// Whether soil after plastic strain `q` has crumbled and comes to lie at `loose_density`.
    pub fn settles(&self, q: f32) -> bool {
        self.loose_density.is_some() && self.tear_strain.is_some() && self.cohesion_left(q) <= 0.0
    }

    /// Volume, as a logarithm, that crumbled soil lying at `density`, kg/m^3, has to close before it
    /// carries load. What it remembers, `opening`, counts up to `noise`, the relative scatter of the
    /// density that grains see: a grain that opened far while it flew alone lets go of that once it
    /// lies among others. Ask the material and not a grain of it as varied: all grains around tell
    /// the density, so it counts against the mean.
    pub fn loose_opening(&self, opening: f32, density: f32, noise: f32) -> f32 {
        self.loose_density.map_or(opening, |share| {
            opening
                .min(noise)
                .max((share * self.density / density).ln())
        })
    }

    /// The material after plastic strain `q`, with what is left of its cohesion.
    pub fn torn(&self, q: f32) -> Self {
        let left = self.cohesion_left(q);
        Self {
            cohesion: self.cohesion * left,
            tensile_strength: self.tensile_strength * left,
            ..*self
        }
    }

    /// Height a vertical cut stands to by Rankine-Coulomb,
    /// `h_c = 4 c / (rho g) tan(45 + phi / 2)`, for gravity `g`.
    pub fn critical_height(&self, g: f32) -> f32 {
        let phi = self.friction_angle.to_radians();
        4.0 * self.cohesion / (self.density * g) * (std::f32::consts::FRAC_PI_4 + phi / 2.0).tan()
    }

    /// Lame parameters `(mu, lambda)`.
    pub fn lame(&self) -> (f32, f32) {
        let mu = self.youngs / (2.0 * (1.0 + self.poisson));
        let lambda =
            self.youngs * self.poisson / ((1.0 + self.poisson) * (1.0 - 2.0 * self.poisson));
        (mu, lambda)
    }

    /// Dilatational wave speed `sqrt((lambda + 2 mu) / rho)`, m/s.
    pub fn wave_speed(&self) -> f32 {
        let (mu, lambda) = self.lame();
        ((lambda + 2.0 * mu) / self.density).sqrt()
    }

    /// The material as a grain with the variation `code` has it.
    pub fn varied(&self, code: u16) -> Self {
        let (Some(v), true) = (self.variation, code != 0) else {
            return *self;
        };
        let [strength, packing] = variation::deviates(code);
        let spread = v.log_spread();
        let hold = (spread * strength - 0.5 * spread * spread).exp();
        let friction = 1.0 + v.friction * packing;
        Self {
            cohesion: self.cohesion * hold,
            tensile_strength: self.tensile_strength * hold,
            friction_angle: self.friction_angle * friction,
            hardening: self.hardening.map(|h| Hardening {
                h0: h.h0 * friction,
                h1: h.h1 * friction,
                h3: h.h3 * friction,
                ..h
            }),
            density: self.density * (1.0 + v.density * packing),
            ..*self
        }
    }

    /// Wave speed in the lightest grain, m/s.
    pub(crate) fn fastest_wave(&self) -> f32 {
        let lightest = 1.0 - self.variation.map_or(0.0, |v| v.density * variation::LIMIT);
        self.wave_speed() / lightest.sqrt()
    }

    pub(crate) fn validate(&self) -> molla_core::Result<()> {
        let ok = self.density.is_finite()
            && self.density > 0.0
            && self.youngs.is_finite()
            && self.youngs > 0.0
            && self.poisson.is_finite()
            && (0.0..0.5).contains(&self.poisson)
            && self.friction_angle.is_finite()
            && (0.0..90.0).contains(&self.friction_angle)
            && self.cohesion.is_finite()
            && self.cohesion >= 0.0
            && self.tensile_strength.is_finite()
            && self.tensile_strength >= 0.0
            && self.tear_strain.is_none_or(|q| q.is_finite() && q > 0.0)
            && self.tear_pressure.is_none_or(|p| p.is_finite() && p > 0.0)
            && self.loose_density.is_none_or(|s| s > 0.0 && s <= 1.0)
            && self.grain_diameter.is_finite()
            && self.grain_diameter > 0.0
            && self.variation.is_none_or(|v| v.valid());
        if ok {
            Ok(())
        } else {
            Err(molla_core::Error::Build(format!(
                "invalid granular material {self:?}"
            )))
        }
    }
}

/// Drucker-Prager cone coefficient for a friction angle in degrees:
/// `alpha = sqrt(2/3) * 2 sin(phi) / (3 - sin(phi))`.
pub fn drucker_prager_alpha(friction_angle_deg: f32) -> f32 {
    let s = friction_angle_deg.to_radians().sin();
    (2.0f32 / 3.0).sqrt() * 2.0 * s / (3.0 - s)
}

/// Intercept `k` of the cone `|dev tau| <= alpha (-tr tau) + k` that meets
/// the Mohr-Coulomb surface of cohesion `c` on the compression meridian:
/// `k = sqrt(2/3) * 6 c cos(phi) / (3 - sin(phi))`.
pub fn drucker_prager_intercept(friction_angle_deg: f32, cohesion: f32) -> f32 {
    let (s, c) = friction_angle_deg.to_radians().sin_cos();
    (2.0f32 / 3.0).sqrt() * 6.0 * cohesion * c / (3.0 - s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_grows_with_friction_angle() {
        assert_eq!(drucker_prager_alpha(0.0), 0.0);
        let a25 = drucker_prager_alpha(25.0);
        let a35 = drucker_prager_alpha(35.0);
        assert!(a35 > a25 && a25 > 0.0);
        let s = 30f32.to_radians().sin();
        let expected = (2.0f32 / 3.0).sqrt() * 2.0 * s / (3.0 - s);
        assert!((drucker_prager_alpha(30.0) - expected).abs() < 1e-7);
    }

    #[test]
    fn gravel_and_grain_presets_are_dry_and_ordered() {
        let (sand, gravel, grain) = (
            GranularMaterial::dry_sand(),
            GranularMaterial::gravel(),
            GranularMaterial::grain(),
        );
        for m in [sand, gravel, grain] {
            assert!(m.validate().is_ok());
            assert_eq!((m.cohesion, m.tensile_strength), (0.0, 0.0));
        }
        assert_eq!(
            (gravel.density, gravel.friction_angle, gravel.grain_diameter),
            (1650.0, 40.0, 0.01)
        );
        assert_eq!(
            (grain.density, grain.friction_angle, grain.grain_diameter),
            (750.0, 27.0, 0.0046)
        );
        let mut bad = gravel;
        bad.grain_diameter = 0.0;
        assert!(bad.validate().is_err());
        bad.grain_diameter = f32::INFINITY;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn intercept_puts_the_apex_at_c_cot_phi() {
        assert_eq!(drucker_prager_intercept(33.0, 0.0), 0.0);
        for phi in [20.0f32, 33.0, 45.0] {
            let k = drucker_prager_intercept(phi, 400.0);
            let apex = k / (3.0 * drucker_prager_alpha(phi));
            let expected = 400.0 / phi.to_radians().tan();
            assert!(
                (apex - expected).abs() < 1e-3 * expected,
                "{phi}: {apex} vs {expected}"
            );
        }
    }

    #[test]
    fn damp_sand_is_cohesive_and_stands_by_rankine() {
        let m = GranularMaterial::damp_sand();
        assert!(m.validate().is_ok());
        assert_eq!((m.cohesion, m.tensile_strength), (500.0, 500.0));
        let h = m.critical_height(9.81);
        let expected = 4.0 * 500.0 / (1700.0 * 9.81) * 61.5f32.to_radians().tan();
        assert!((h - expected).abs() < 1e-5, "{h} vs {expected}");
        assert_eq!(GranularMaterial::dry_sand().critical_height(9.81), 0.0);
        let mut bad = m;
        bad.cohesion = -1.0;
        assert!(bad.validate().is_err());
        bad = m;
        bad.tensile_strength = f32::NAN;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn klar_hardening_starts_low_and_settles_at_h0() {
        let h = Hardening::klar();
        assert!((h.friction_angle(0.0) - 25.0).abs() < 1e-5);
        assert!((h.friction_angle(200.0) - 35.0).abs() < 1e-3);
        assert!(h.friction_angle(3.0) > 35.0);
    }

    #[test]
    fn dry_sand_lame_and_wave_speed() {
        let m = GranularMaterial::dry_sand();
        let (mu, lambda) = m.lame();
        assert!((mu - 3.5e5 / 2.6).abs() / mu < 1e-6);
        assert!((lambda - 3.5e5 * 0.3 / (1.3 * 0.4)).abs() / lambda < 1e-6);
        let c = ((lambda + 2.0 * mu) / 1600.0).sqrt();
        assert!((m.wave_speed() - c).abs() < 1e-4);
        assert!(m.validate().is_ok());
        let mut bad = m;
        bad.poisson = 0.5;
        assert!(bad.validate().is_err());
    }
}
