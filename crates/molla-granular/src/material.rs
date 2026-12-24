//! Granular material parameters and presets.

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

/// Elastoplastic description of one granular medium.
///
/// Elasticity is Hencky (logarithmic strain) with Lame parameters derived
/// from `youngs` and `poisson`; plasticity is a Drucker-Prager cone whose
/// opening follows `friction_angle`, optionally hardened by plastic strain.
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
}

impl GranularMaterial {
    /// Dry quartz sand with a 33 degree internal friction angle.
    pub fn dry_sand() -> Self {
        Self {
            density: 1600.0,
            youngs: 3.5e5,
            poisson: 0.3,
            friction_angle: 33.0,
            hardening: None,
        }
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

    pub(crate) fn validate(&self) -> molla_core::Result<()> {
        let ok = self.density.is_finite()
            && self.density > 0.0
            && self.youngs.is_finite()
            && self.youngs > 0.0
            && self.poisson.is_finite()
            && (0.0..0.5).contains(&self.poisson)
            && self.friction_angle.is_finite()
            && (0.0..90.0).contains(&self.friction_angle);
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
