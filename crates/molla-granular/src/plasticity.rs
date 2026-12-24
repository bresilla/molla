//! Hencky elasticity and Drucker-Prager return mapping on principal stretches.
//!
//! These host functions define the constitutive update; the GPU kernels in
//! `shaders/granular.wgsl` implement the same arithmetic.

use glam::{Mat3, Vec3};

/// Singular value decomposition `F = U diag(sigma) V^T` with rotations `U`, `V`.
/// `sigma` is sorted descending; only `sigma.z` can be negative (inverted `F`).
#[derive(Clone, Copy, Debug)]
pub struct Svd3 {
    pub u: Mat3,
    pub sigma: Vec3,
    pub v: Mat3,
}

/// SVD through a cyclic Jacobi eigen-solve of `F^T F` and Gram-Schmidt for `U`.
pub fn svd3(f: Mat3) -> Svd3 {
    let mut a = (f.transpose() * f).to_cols_array_2d();
    let mut v = Mat3::IDENTITY.to_cols_array_2d();
    for _ in 0..6 {
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[q][p];
            if apq.abs() < 1e-30 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let akp = a[p][k];
                let akq = a[q][k];
                a[p][k] = c * akp - s * akq;
                a[q][k] = s * akp + c * akq;
            }
            for k in 0..3 {
                let apk = a[k][p];
                let aqk = a[k][q];
                a[k][p] = c * apk - s * aqk;
                a[k][q] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let vkp = v[p][k];
                let vkq = v[q][k];
                v[p][k] = c * vkp - s * vkq;
                v[q][k] = s * vkp + c * vkq;
            }
        }
    }
    let mut cols = [
        (a[0][0], Vec3::from(v[0])),
        (a[1][1], Vec3::from(v[1])),
        (a[2][2], Vec3::from(v[2])),
    ];
    cols.sort_by(|l, r| r.0.total_cmp(&l.0));
    let v0 = cols[0].1.normalize();
    let v1 = (cols[1].1 - v0 * v0.dot(cols[1].1)).normalize();
    let v2 = v0.cross(v1);

    let f0 = f * v0;
    let f1 = f * v1;
    let f2 = f * v2;
    let n0 = f0.length();
    let u0 = if n0 > 1e-20 { f0 / n0 } else { Vec3::X };
    let g1 = f1 - u0 * u0.dot(f1);
    let n1 = g1.length();
    let u1 = if n1 > 1e-20 {
        g1 / n1
    } else {
        u0.any_orthonormal_vector()
    };
    let u2 = u0.cross(u1);
    Svd3 {
        u: Mat3::from_cols(u0, u1, u2),
        sigma: Vec3::new(n0, u1.dot(f1), u2.dot(f2)),
        v: Mat3::from_cols(v0, v1, v2),
    }
}

/// Result of projecting a trial elastic state onto the Drucker-Prager cone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projection {
    /// Projected logarithmic principal strains `ln(sigma)`.
    pub log_strain: Vec3,
    /// Volume gained by separating grains, consumed before they compress again.
    pub volume_correction: f32,
    /// Plastic strain increment.
    pub plastic: f32,
}

/// Elastic constants of the return mapping.
#[derive(Clone, Copy, Debug)]
pub struct Cone {
    pub mu: f32,
    pub lambda: f32,
    pub alpha: f32,
}

/// Return mapping of principal stretches `sigma` with stored volume correction `vc`.
pub fn project(sigma: Vec3, vc: f32, cone: Cone) -> Projection {
    let eps = Vec3::new(
        sigma.x.abs().max(1e-4).ln(),
        sigma.y.abs().max(1e-4).ln(),
        sigma.z.abs().max(1e-4).ln(),
    ) + Vec3::splat(vc / 3.0);
    let tr = eps.x + eps.y + eps.z;
    if tr >= 0.0 {
        return Projection {
            log_strain: Vec3::ZERO,
            volume_correction: tr,
            plastic: eps.length(),
        };
    }
    let dev = eps - Vec3::splat(tr / 3.0);
    let norm = dev.length();
    let kappa = (3.0 * cone.lambda + 2.0 * cone.mu) / (2.0 * cone.mu);
    let dgamma = norm + kappa * tr * cone.alpha;
    if dgamma <= 0.0 || norm <= 0.0 {
        return Projection {
            log_strain: eps,
            volume_correction: 0.0,
            plastic: 0.0,
        };
    }
    Projection {
        log_strain: eps - dev * (dgamma / norm),
        volume_correction: 0.0,
        plastic: dgamma,
    }
}

/// Principal Kirchhoff stresses of the Hencky model for log strains `eps`.
pub fn hencky_kirchhoff(eps: Vec3, mu: f32, lambda: f32) -> Vec3 {
    Vec3::splat(lambda * (eps.x + eps.y + eps.z)) + 2.0 * mu * eps
}

/// Kirchhoff stress tensor `U diag(tau) U^T`.
pub fn kirchhoff_tensor(u: Mat3, tau: Vec3) -> Mat3 {
    u * Mat3::from_diagonal(tau) * u.transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::{GranularMaterial, drucker_prager_alpha};

    fn cone() -> Cone {
        let (mu, lambda) = GranularMaterial::dry_sand().lame();
        Cone {
            mu,
            lambda,
            alpha: drucker_prager_alpha(33.0),
        }
    }

    fn yield_value(eps: Vec3, c: Cone) -> f32 {
        let tr = eps.x + eps.y + eps.z;
        let dev = eps - Vec3::splat(tr / 3.0);
        dev.length() + (3.0 * c.lambda + 2.0 * c.mu) / (2.0 * c.mu) * tr * c.alpha
    }

    #[test]
    fn svd_reconstructs_rotated_stretch() {
        let r = Mat3::from_quat(glam::Quat::from_euler(glam::EulerRot::XYZ, 0.3, -0.7, 1.1));
        let q = Mat3::from_quat(glam::Quat::from_euler(glam::EulerRot::XYZ, -0.2, 0.5, 0.4));
        let f = r * Mat3::from_diagonal(Vec3::new(1.02, 0.97, 0.991)) * q.transpose();
        let s = svd3(f);
        let rebuilt = s.u * Mat3::from_diagonal(s.sigma) * s.v.transpose();
        assert!(
            (rebuilt - f).abs_diff_eq(Mat3::ZERO, 1e-5),
            "{rebuilt} vs {f}"
        );
        assert!((s.sigma - Vec3::new(1.02, 0.991, 0.97)).abs().max_element() < 1e-5);
        assert!((s.u.determinant() - 1.0).abs() < 1e-5);
        assert!((s.v.determinant() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn svd_handles_identity_and_reflection() {
        let s = svd3(Mat3::IDENTITY);
        assert!((s.sigma - Vec3::ONE).abs().max_element() < 1e-6);
        let f = Mat3::from_diagonal(Vec3::new(1.0, 1.0, -0.5));
        let s = svd3(f);
        let rebuilt = s.u * Mat3::from_diagonal(s.sigma) * s.v.transpose();
        assert!((rebuilt - f).abs_diff_eq(Mat3::ZERO, 1e-5));
        assert!(s.sigma.z < 0.0);
    }

    #[test]
    fn state_inside_cone_is_elastic() {
        let c = cone();
        let sigma = Vec3::new(0.999, 0.998, 0.9985);
        let p = project(sigma, 0.0, c);
        assert_eq!(p.plastic, 0.0);
        let eps = Vec3::new(sigma.x.ln(), sigma.y.ln(), sigma.z.ln());
        assert!((p.log_strain - eps).abs().max_element() < 1e-7);
    }

    #[test]
    fn expansion_projects_to_tip_and_stores_volume() {
        let p = project(Vec3::new(1.01, 1.0, 1.0), 0.0, cone());
        assert_eq!(p.log_strain, Vec3::ZERO);
        assert!((p.volume_correction - 1.01f32.ln()).abs() < 1e-6);
        let q = project(Vec3::new(0.995, 1.0, 1.0), p.volume_correction, cone());
        assert_eq!(q.log_strain, Vec3::ZERO);
        assert!(q.volume_correction > 0.0 && q.volume_correction < p.volume_correction);
    }

    #[test]
    fn sheared_state_lands_on_cone_surface() {
        let c = cone();
        let p = project(Vec3::new(1.03, 0.99, 0.96), 0.0, c);
        assert!(p.plastic > 0.0);
        assert!(yield_value(p.log_strain, c).abs() < 1e-5);
        let tr_in = 1.03f32.ln() + 0.99f32.ln() + 0.96f32.ln();
        let tr_out = p.log_strain.x + p.log_strain.y + p.log_strain.z;
        assert!((tr_in - tr_out).abs() < 1e-6);
    }

    #[test]
    fn hencky_stress_is_pressure_under_uniform_compression() {
        let (mu, lambda) = GranularMaterial::dry_sand().lame();
        let e = -0.01;
        let tau = hencky_kirchhoff(Vec3::splat(e), mu, lambda);
        let bulk = lambda + 2.0 * mu / 3.0;
        assert!((tau - Vec3::splat(3.0 * bulk * e)).abs().max_element() < 1e-2);
    }
}
