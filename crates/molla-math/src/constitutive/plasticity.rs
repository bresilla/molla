//! von Mises plasticity on the multiplicative split `F = F_e F_p` with Hencky strain.

use super::invalid;
use crate::{Mat3, Real, Vec3, dense3::svd3};
use molla_core::Result;

/// Yield stress, linear isotropic hardening and Prager kinematic hardening (all Pa).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VonMises {
    pub yield_stress: Real,
    pub hardening: Real,
    pub kinematic_hardening: Real,
}

/// Outcome of one return-mapping step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlasticStep {
    Elastic,
    Flow {
        f_plastic: Mat3,
        plastic_strain: Real,
        back_stress: Mat3,
    },
    Dropped(&'static str),
}

impl Default for VonMises {
    fn default() -> Self {
        Self::NONE
    }
}

impl VonMises {
    /// Purely elastic material.
    pub const NONE: Self = Self {
        yield_stress: Real::INFINITY,
        hardening: 0.0,
        kinematic_hardening: 0.0,
    };

    pub fn is_elastic(&self) -> bool {
        !self.yield_stress.is_finite() || self.yield_stress > 1.0e29
    }

    pub fn validate(&self) -> Result<()> {
        if self.yield_stress.is_nan()
            || self.yield_stress < 0.0
            || !self.hardening.is_finite()
            || self.hardening < 0.0
            || !self.kinematic_hardening.is_finite()
            || self.kinematic_hardening < 0.0
        {
            return Err(invalid("plasticity"));
        }
        Ok(())
    }

    /// Radial return of the trial elastic state `F F_p^-1` onto the shifted yield surface.
    pub fn return_map(
        &self,
        mu: Real,
        f: Mat3,
        f_plastic: Mat3,
        plastic_strain: Real,
        back_stress: Mat3,
    ) -> PlasticStep {
        if self.is_elastic() {
            return PlasticStep::Elastic;
        }
        let fp_det = f_plastic.determinant();
        if !fp_det.is_finite() || fp_det.abs() < 1.0e-12 {
            return PlasticStep::Dropped("F_p_prev degenerate");
        }
        let (u, sigma_raw, v) = svd3(f * f_plastic.inverse());
        let sigma = sigma_raw.clamp(Vec3::splat(1.0e-3), Vec3::splat(1.0e3));
        let eps = Vec3::new(sigma.x.ln(), sigma.y.ln(), sigma.z.ln());
        let mean = (eps.x + eps.y + eps.z) / 3.0;
        let dev = eps - Vec3::splat(mean);
        let alpha_local = u.transpose() * back_stress * u;
        let alpha_p = Vec3::new(
            alpha_local.x_axis.x,
            alpha_local.y_axis.y,
            alpha_local.z_axis.z,
        );
        let two_mu = 2.0 * mu;
        let xi = dev * two_mu - alpha_p;
        let xi_norm = xi.length();
        let sqrt_2_3 = (2.0_f64 / 3.0).sqrt();
        let f_yield = xi_norm - sqrt_2_3 * (self.yield_stress + self.hardening * plastic_strain);
        if f_yield <= 0.0 || xi_norm < 1.0e-12 {
            return PlasticStep::Elastic;
        }
        let denom = two_mu + (2.0 / 3.0) * (self.hardening + self.kinematic_hardening);
        let dgamma = (f_yield / denom)
            .max(0.0)
            .min(0.1 * xi_norm / two_mu.max(1.0))
            .min(0.01);
        let n_hat = xi / xi_norm;
        let new_eps = dev - n_hat * dgamma + Vec3::splat(mean);
        let new_sigma = Vec3::new(new_eps.x.exp(), new_eps.y.exp(), new_eps.z.exp())
            .clamp(Vec3::splat(0.05), Vec3::splat(20.0));
        let fe_new = u * Mat3::from_diagonal(new_sigma) * v.transpose();
        let fe_det = fe_new.determinant();
        if !fe_det.is_finite() || fe_det.abs() < 1.0e-12 {
            return PlasticStep::Dropped("F_e_new degenerate");
        }
        let fp_new = fe_new.inverse() * f;
        let fp_new_det = fp_new.determinant();
        if !fp_new_det.is_finite() || fp_new_det.abs() < 0.05 || fp_new_det.abs() > 20.0 {
            return PlasticStep::Dropped("F_p_new det out of bounds");
        }
        let (fu, fs, fv) = svd3(fp_new);
        let clamped = fs.abs().clamp(Vec3::splat(0.5), Vec3::splat(2.0));
        let mut fp = fu * Mat3::from_diagonal(clamped) * fv.transpose();
        if fp.determinant() < 0.0 {
            let mut i = 0;
            if clamped.y < clamped[i] {
                i = 1;
            }
            if clamped.z < clamped[i] {
                i = 2;
            }
            let mut cols = [fp.x_axis, fp.y_axis, fp.z_axis];
            cols[i] = -cols[i];
            fp = Mat3::from_cols(cols[0], cols[1], cols[2]);
        }
        let mut alpha = back_stress;
        if self.kinematic_hardening > 0.0 {
            let cap = (100.0 * self.yield_stress).max(1.0e6);
            let alpha_p_new = (alpha_p + n_hat * ((2.0 / 3.0) * self.kinematic_hardening * dgamma))
                .clamp(Vec3::splat(-cap), Vec3::splat(cap));
            let world = u * Mat3::from_diagonal(alpha_p_new) * u.transpose();
            let sym = (world + world.transpose()) * 0.5;
            if !(sym.x_axis.x.is_finite() && sym.y_axis.y.is_finite() && sym.z_axis.z.is_finite()) {
                return PlasticStep::Dropped("back-stress non-finite");
            }
            alpha = sym;
        }
        PlasticStep::Flow {
            f_plastic: fp,
            plastic_strain: (plastic_strain + sqrt_2_3 * dgamma).min(10.0),
            back_stress: alpha,
        }
    }
}
