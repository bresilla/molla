//! Hencky elasticity and Mohr-Coulomb or Drucker-Prager return mapping on principal stretches.
//!
//! These host functions define the constitutive update; the GPU kernels in
//! `shaders/granular.wgsl` implement the same arithmetic.

use glam::{Mat3, Vec3};

use crate::material::{
    GranularMaterial, YieldSurface, drucker_prager_alpha, drucker_prager_intercept,
};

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

/// Result of projecting a trial elastic state onto the yield surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projection {
    /// Projected logarithmic principal strains `ln(sigma)`.
    pub log_strain: Vec3,
    /// Volume gained by separating grains, consumed before they compress again.
    pub volume_correction: f32,
    /// Plastic strain increment: the shear and the opening beyond what was stored before.
    pub plastic: f32,
}

/// Constants of the return mapping with the mean stress `tr tau / 3` capped
/// at `tension`: onto the Drucker-Prager cone `|dev tau| <= alpha (-tr tau) + k`,
/// or onto the Mohr-Coulomb pyramid `(t1 - t3) + (t1 + t3) sin(phi) <= 2 c cos(phi)`
/// over the largest and smallest principal Kirchhoff stresses `t1 >= t3`.
#[derive(Clone, Copy, Debug)]
pub struct Cone {
    pub mu: f32,
    pub lambda: f32,
    pub surface: YieldSurface,
    pub alpha: f32,
    /// Cohesive intercept of the cone, Pa.
    pub k: f32,
    pub sin_phi: f32,
    /// `2 c cos(phi)`, Pa.
    pub coulomb: f32,
    /// Mean tensile stress cap, Pa, no higher than the apex `c / tan(phi)`.
    pub tension: f32,
}

impl Cone {
    /// Surface of `material` at friction angle `phi` in degrees.
    pub fn new(material: &GranularMaterial, phi: f32) -> Self {
        let (mu, lambda) = material.lame();
        let alpha = drucker_prager_alpha(phi);
        let k = drucker_prager_intercept(phi, material.cohesion);
        let (sin_phi, cos_phi) = phi.to_radians().sin_cos();
        let tension = if alpha > 0.0 {
            material.tensile_strength.min(k / (3.0 * alpha))
        } else {
            material.tensile_strength
        };
        Self {
            mu,
            lambda,
            surface: material.yield_surface,
            alpha,
            k,
            sin_phi,
            coulomb: 2.0 * material.cohesion * cos_phi,
            tension,
        }
    }
}

/// Return mapping of principal stretches `sigma` with stored volume correction `vc`.
///
/// A trace beyond the tension cap is clamped to it and the excess is stored
/// as separation; the deviatoric part then returns at that trace onto the
/// surface, radially for the cone.
pub fn project(sigma: Vec3, vc: f32, cone: Cone) -> Projection {
    let eps = Vec3::new(
        sigma.x.abs().max(1e-4).ln(),
        sigma.y.abs().max(1e-4).ln(),
        sigma.z.abs().max(1e-4).ln(),
    ) + Vec3::splat(vc / 3.0);
    let tr = eps.x + eps.y + eps.z;
    let cap = cone.tension / (cone.lambda + 2.0 * cone.mu / 3.0);
    let (tr_e, excess) = if tr >= cap {
        (cap, tr - cap)
    } else {
        (tr, 0.0)
    };
    let opened = (excess - vc).max(0.0);
    let dev = eps - Vec3::splat(tr / 3.0);
    if cone.surface == YieldSurface::MohrCoulomb {
        let trial = if excess == 0.0 {
            eps
        } else {
            dev + Vec3::splat(tr_e / 3.0)
        };
        let (log_strain, dgamma) = mohr_coulomb(trial, cone);
        return Projection {
            log_strain,
            volume_correction: excess,
            plastic: (dgamma * dgamma + opened * opened / 3.0).sqrt(),
        };
    }
    let norm = dev.length();
    let kappa = (3.0 * cone.lambda + 2.0 * cone.mu) / (2.0 * cone.mu);
    let dgamma = (norm + kappa * tr_e * cone.alpha - cone.k / (2.0 * cone.mu)).max(0.0);
    if excess == 0.0 && (dgamma == 0.0 || norm <= 0.0) {
        return Projection {
            log_strain: eps,
            volume_correction: 0.0,
            plastic: 0.0,
        };
    }
    let shrink = if norm > 0.0 {
        dgamma.min(norm) / norm
    } else {
        0.0
    };
    Projection {
        log_strain: dev * (1.0 - shrink) + Vec3::splat(tr_e / 3.0),
        volume_correction: excess,
        plastic: (dgamma * dgamma + opened * opened / 3.0).sqrt(),
    }
}

/// Isochoric return of log strains `e` onto the Mohr-Coulomb pyramid of
/// `cone` at their trace: a step along `(-1, 0, 1)` in the sorted principal
/// strains onto the main face, or along two such directions onto the edge the
/// face step would cross. Returns the strains and the length of the plastic
/// strain step.
///
/// The face and edge cases are those of the principal-stress return of de
/// Souza Neto, Peric and Owen, Computational Methods for Plasticity (Wiley
/// 2008), ch. 8, with zero dilatancy, taken in log strains: Hencky elasticity
/// maps them to Kirchhoff stresses linearly. Their apex case has no
/// counterpart: the step keeps the trace, which the cap in `project` holds at
/// or below the apex, and the case test keeps both edge multipliers positive
/// up to rounding, which is clamped.
pub fn mohr_coulomb(e: Vec3, cone: Cone) -> (Vec3, f32) {
    let (mu, s) = (cone.mu, cone.sin_phi);
    let tr = e.x + e.y + e.z;
    let tau = |x: f32| cone.lambda * tr + 2.0 * mu * x;
    let yield_of = |a: f32, b: f32| tau(a) - tau(b) + (tau(a) + tau(b)) * s - cone.coulomb;
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| e[b].total_cmp(&e[a]));
    let [i1, i2, i3] = order;
    let (e1, e2, e3) = (e[i1], e[i2], e[i3]);
    let fa = yield_of(e1, e3);
    if fa <= 0.0 {
        return (e, 0.0);
    }
    let d = fa / (4.0 * mu);
    let edge = |fb: f32, coupling: f32| {
        let m = 2.0 * mu * coupling;
        let det = 16.0 * mu * mu - m * m;
        let da = (4.0 * mu * fa - m * fb) / det;
        let db = (4.0 * mu * fb - m * fa) / det;
        (da.max(0.0), db.max(0.0))
    };
    let (da, db, extension) = if e1 - d >= e2 && e2 >= e3 + d {
        (d, 0.0, true)
    } else if e1 - d < e2 {
        let (da, db) = edge(yield_of(e2, e3), 1.0 - s);
        (da, db, true)
    } else {
        let (da, dc) = edge(yield_of(e1, e2), 1.0 + s);
        (da, dc, false)
    };
    let step = if extension {
        Vec3::new(-da, -db, da + db)
    } else {
        Vec3::new(-(da + db), db, da)
    };
    let mut out = e;
    out[i1] = e1 + step.x;
    out[i2] = e2 + step.y;
    out[i3] = e3 + step.z;
    (out, step.length())
}

/// Deformation gradient after the return mapping: `f_trial` plus the change of
/// the principal stretches of `svd` (its decomposition) to `exp(log_strain)`.
///
/// An elastic step returns `f_trial` bit for bit.
pub fn returned_gradient(f_trial: Mat3, svd: &Svd3, log_strain: Vec3) -> Mat3 {
    let change = |s: f32, e: f32| {
        let a = s.abs().max(1e-4);
        a * (e - a.ln()).exp_m1() + (a - s)
    };
    let d = Vec3::new(
        change(svd.sigma.x, log_strain.x),
        change(svd.sigma.y, log_strain.y),
        change(svd.sigma.z, log_strain.z),
    );
    f_trial + svd.u * Mat3::from_diagonal(d) * svd.v.transpose()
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

    fn cone() -> Cone {
        Cone::new(&GranularMaterial::dry_sand(), 33.0)
    }

    /// Shear a sample under constant pressure and return its shear stress over the friction part
    /// of the cone, at the start of flow and after plastic strain `far`.
    fn sheared(tear_strain: Option<f32>, far: f32) -> [f32; 2] {
        let m = GranularMaterial {
            cohesion: 12e3,
            tensile_strength: 4e3,
            youngs: 15e6,
            tear_strain,
            ..GranularMaterial::dry_sand()
        };
        let (mu, lambda) = m.lame();
        let squeeze = -20e3 / (lambda + 2.0 * mu / 3.0) / 3.0;
        let (mut eps, mut q, mut first) = (Vec3::splat(squeeze), 0.0, None);
        let ratio = |eps: Vec3| {
            let dev = 2.0 * mu * (eps - Vec3::splat((eps.x + eps.y + eps.z) / 3.0)).length();
            dev / (drucker_prager_alpha(m.friction_angle) * 60e3)
        };
        while q < far {
            eps += Vec3::new(1.0, 0.0, -1.0) * 2e-4;
            let sigma = Vec3::new(eps.x.exp(), eps.y.exp(), eps.z.exp());
            let done = project(sigma, 0.0, Cone::new(&m.torn(q), m.friction_angle));
            eps = done.log_strain;
            q += done.plastic;
            if q > 0.0 && first.is_none() {
                first = Some(ratio(eps));
            }
        }
        [first.unwrap(), ratio(eps)]
    }

    #[test]
    fn soil_sheared_to_twice_its_tear_strain_keeps_only_friction() {
        let k = drucker_prager_intercept(33.0, 12e3) / (drucker_prager_alpha(33.0) * 60e3);
        let [start, end] = sheared(Some(0.3), 0.6);
        assert!(
            (start / (1.0 + k) - 1.0).abs() < 0.01,
            "{start} of {}",
            1.0 + k
        );
        assert!((end - 1.0).abs() < 1e-3, "{end}");
        let [_, half] = sheared(Some(0.3), 0.15);
        assert!((half - 1.0 - 0.5 * k).abs() < 0.01 * k, "{half}");
        let [_, whole] = sheared(None, 0.6);
        assert!((whole / (1.0 + k) - 1.0).abs() < 1e-3, "{whole}");
    }

    #[test]
    fn soil_that_opened_once_and_lies_still_tears_no_further() {
        for surface in [YieldSurface::MohrCoulomb, YieldSurface::DruckerPrager] {
            let m = GranularMaterial {
                yield_surface: surface,
                ..GranularMaterial::damp_sand()
            };
            let cone = Cone::new(&m, 33.0);
            let first = project(Vec3::splat(1.004), 0.0, cone);
            let (mut now, mut torn) = (first, first.plastic);
            for _ in 0..1000 {
                let e = now.log_strain;
                let still = Vec3::new(e.x.exp(), e.y.exp(), e.z.exp());
                now = project(still, now.volume_correction, cone);
                torn += now.plastic;
            }
            assert!(first.plastic > 1e-3, "{first:?}");
            assert!(
                torn < 1.05 * first.plastic,
                "{torn} after {}",
                first.plastic
            );
        }
    }

    fn damp() -> Cone {
        Cone::new(&GranularMaterial::damp_sand(), 33.0)
    }

    fn pyramid(m: GranularMaterial, phi: f32) -> Cone {
        let m = GranularMaterial {
            yield_surface: YieldSurface::MohrCoulomb,
            ..m
        };
        Cone::new(&m, phi)
    }

    fn coulomb() -> Cone {
        pyramid(GranularMaterial::damp_sand(), 33.0)
    }

    /// Pyramid value `(t1 - t3) + (t1 + t3) sin(phi) - coulomb` of log strains `eps`.
    fn coulomb_yield(eps: Vec3, c: Cone) -> f32 {
        let tau = hencky_kirchhoff(eps, c.mu, c.lambda);
        let (t1, t3) = (tau.max_element(), tau.min_element());
        t1 - t3 + (t1 + t3) * c.sin_phi - c.coulomb
    }

    fn sigma_of(eps: Vec3) -> Vec3 {
        Vec3::new(eps.x.exp(), eps.y.exp(), eps.z.exp())
    }

    /// Principal stresses `-(minor, major, major)` and `-(minor, minor, major)`
    /// at `scale` times the Mohr-Coulomb strength of `c` for a minor
    /// compression `minor`, sorted descending.
    fn meridian_states(c: Cone, minor: f32, scale: f32) -> [Vec3; 2] {
        let s = c.sin_phi;
        let major = minor + scale * ((1.0 + s) / (1.0 - s) * minor + c.coulomb / (1.0 - s) - minor);
        [
            -Vec3::new(minor, major, major),
            -Vec3::new(minor, minor, major),
        ]
    }

    #[test]
    fn coulomb_pyramid_holds_on_both_meridians() {
        let c = coulomb();
        let dp = damp();
        for minor in [0.0f32, 400.0, 3000.0] {
            for tau in meridian_states(c, minor, 0.97) {
                let eps = strain_of(tau, c);
                let p = project(sigma_of(eps), 0.0, c);
                assert_eq!(p.plastic, 0.0, "{tau}");
            }
            for tau in meridian_states(c, minor, 1.05) {
                let eps = strain_of(tau, c);
                let p = project(sigma_of(eps), 0.0, c);
                assert!(p.plastic > 0.0, "{tau}");
                let f = coulomb_yield(p.log_strain, c);
                assert!(f.abs() < 2e-3 * (c.coulomb + minor), "{tau}: f {f}");
                let (tr_in, tr_out) = (eps.element_sum(), p.log_strain.element_sum());
                assert!((tr_in - tr_out).abs() < 1e-6);
            }
            let wide = meridian_states(c, minor, 1.05)[0];
            let held = project(sigma_of(strain_of(wide, dp)), 0.0, dp);
            assert_eq!(held.plastic, 0.0, "the cone is wider at {wide}");
        }
    }

    #[test]
    fn coulomb_edge_returns_keep_the_paired_stresses_equal() {
        let c = coulomb();
        for tau in meridian_states(c, 500.0, 1.6) {
            let p = project(sigma_of(strain_of(tau, c)), 0.0, c);
            let out = hencky_kirchhoff(p.log_strain, c.mu, c.lambda);
            assert!(coulomb_yield(p.log_strain, c).abs() < 2e-3 * c.coulomb);
            let pair = if tau.y == tau.z {
                (out.y, out.z)
            } else {
                (out.x, out.y)
            };
            assert!((pair.0 - pair.1).abs() < 1e-2 * c.coulomb, "{tau} to {out}");
        }
        let face = Vec3::new(-500.0, -2500.0, -6000.0);
        let p = project(sigma_of(strain_of(face, c)), 0.0, c);
        let out = hencky_kirchhoff(p.log_strain, c.mu, c.lambda);
        assert!(coulomb_yield(p.log_strain, c).abs() < 2e-3 * c.coulomb);
        let mean_in = face.element_sum() / 3.0;
        assert!((out.y - face.y).abs() < 1e-3 * mean_in.abs(), "{out}");
    }

    #[test]
    fn coulomb_returns_keep_the_trial_gradient_when_elastic() {
        let start = loaded_gradient(Vec3::new(0.9991, 0.9987, 0.9962));
        let mut f = start;
        for _ in 0..1000 {
            let s = svd3(f);
            let p = project(s.sigma, 0.0, coulomb());
            assert_eq!(p.plastic, 0.0);
            f = returned_gradient(f, &s, p.log_strain);
        }
        assert_eq!(f, start);
    }

    #[test]
    fn coulomb_returns_land_on_the_pyramid_in_stress_order() {
        let mut seed = 0x2545_f491_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        for c in [coulomb(), pyramid(GranularMaterial::dry_sand(), 33.0)] {
            let scale = 4.0 * (c.coulomb + 2000.0);
            for _ in 0..4000 {
                let tau = Vec3::new(next(), next(), next()) * scale - Vec3::splat(0.5 * scale);
                let eps = strain_of(tau, c);
                let p = project(sigma_of(eps), 0.0, c);
                let out = hencky_kirchhoff(p.log_strain, c.mu, c.lambda);
                let f = coulomb_yield(p.log_strain, c);
                assert!(f < 2e-3 * scale, "{tau} to {out}: f {f}");
                if p.volume_correction == 0.0 {
                    let drift = (eps.element_sum() - p.log_strain.element_sum()).abs();
                    assert!(drift < 1e-6, "{tau}: trace moved {drift}");
                    if p.plastic > 0.0 {
                        assert!(f.abs() < 2e-3 * scale, "{tau} to {out}: off by {f}");
                    }
                }
                for (a, b) in [(0, 1), (1, 2), (0, 2)] {
                    if tau[a] > tau[b] {
                        assert!(out[a] >= out[b] - 1e-3 * scale, "{tau} to {out}");
                    }
                }
            }
        }
    }

    #[test]
    fn coulomb_pyramid_shares_the_cone_apex() {
        let m = GranularMaterial::damp_sand();
        let c = coulomb();
        let (sin_phi, cos_phi) = 33.0f32.to_radians().sin_cos();
        assert!((c.sin_phi - sin_phi).abs() < 1e-6);
        assert!((c.coulomb - 2.0 * m.cohesion * cos_phi).abs() < 1e-3);
        let apex = m.cohesion * cos_phi / sin_phi;
        let bulk = c.lambda + 2.0 * c.mu / 3.0;
        assert!(coulomb_yield(Vec3::splat(apex / bulk / 3.0), c).abs() < 1e-3 * m.cohesion);
        assert!(c.tension <= apex && damp().tension <= apex);
    }

    /// Steady simple shear of the non-dilatant pyramid at small elastic strain
    /// mobilises `atan(sin(phi))` on the shear plane, the plane-strain strength
    /// Davis (1968) gives a Mohr-Coulomb material that flows without dilation.
    #[test]
    fn simple_shear_mobilises_the_davis_angle() {
        for phi in [22.0f32, 33.0, 40.0] {
            let m = GranularMaterial::dry_sand();
            let c = pyramid(
                GranularMaterial {
                    youngs: 10.0 * m.youngs,
                    ..m
                },
                phi,
            );
            let shear = Mat3::from_cols(Vec3::X, Vec3::new(1e-5, 1.0, 0.0), Vec3::Z);
            let mut f = Mat3::from_diagonal(Vec3::splat(0.999));
            for _ in 0..20000 {
                let trial = shear * f;
                let s = svd3(trial);
                f = returned_gradient(trial, &s, project(s.sigma, 0.0, c).log_strain);
            }
            let s = svd3(f);
            let eps = Vec3::new(s.sigma.x.ln(), s.sigma.y.ln(), s.sigma.z.ln());
            let tau = kirchhoff_tensor(s.u, hencky_kirchhoff(eps, c.mu, c.lambda));
            let angle = (tau.col(1).x / -tau.col(1).y).atan().to_degrees();
            let davis = phi.to_radians().sin().atan().to_degrees();
            assert!(
                (angle - davis).abs() < 0.25,
                "phi {phi}: mobilised {angle}, Davis {davis}"
            );
        }
    }

    #[test]
    fn dry_coulomb_face_cannot_stand_with_a_free_normal() {
        let c = pyramid(GranularMaterial::dry_sand(), 33.0);
        for tau in [
            Vec3::new(0.0, -200.0, -200.0),
            Vec3::new(0.0, -50.0, -200.0),
        ] {
            let p = project(sigma_of(strain_of(tau, c)), 0.0, c);
            assert!(p.plastic > 0.0, "{tau}");
        }
    }

    fn yield_value(eps: Vec3, c: Cone) -> f32 {
        let tr = eps.x + eps.y + eps.z;
        let dev = eps - Vec3::splat(tr / 3.0);
        dev.length() + (3.0 * c.lambda + 2.0 * c.mu) / (2.0 * c.mu) * tr * c.alpha
            - c.k / (2.0 * c.mu)
    }

    /// `|dev tau| - alpha (-tr tau) - k` and the mean stress of log strains `eps`.
    fn stress_yield(eps: Vec3, c: Cone) -> (f32, f32) {
        let tau = hencky_kirchhoff(eps, c.mu, c.lambda);
        let tr = tau.x + tau.y + tau.z;
        let dev = tau - Vec3::splat(tr / 3.0);
        (dev.length() - c.alpha * (-tr) - c.k, tr / 3.0)
    }

    fn strain_of(tau: Vec3, c: Cone) -> Vec3 {
        let tr = tau.x + tau.y + tau.z;
        let bulk = c.lambda + 2.0 * c.mu / 3.0;
        (tau - Vec3::splat(tr / 3.0)) / (2.0 * c.mu) + Vec3::splat(tr / (9.0 * bulk))
    }

    fn loaded_gradient(stretch: Vec3) -> Mat3 {
        use glam::{EulerRot, Quat};
        Mat3::from_quat(Quat::from_euler(EulerRot::XYZ, 0.3, -0.7, 1.1))
            * Mat3::from_diagonal(stretch)
            * Mat3::from_quat(Quat::from_euler(EulerRot::XYZ, -0.4, 0.2, 0.5))
    }

    fn rebuilt(s: &Svd3, eps: Vec3) -> Mat3 {
        s.u * Mat3::from_diagonal(Vec3::new(eps.x.exp(), eps.y.exp(), eps.z.exp()))
            * s.v.transpose()
    }

    #[test]
    fn elastic_returns_keep_the_trial_gradient_bit_for_bit() {
        let start = loaded_gradient(Vec3::new(0.9991, 0.9987, 0.9962));
        let mut f = start;
        for _ in 0..1000 {
            let s = svd3(f);
            let p = project(s.sigma, 0.0, cone());
            assert_eq!(p.plastic, 0.0);
            f = returned_gradient(f, &s, p.log_strain);
        }
        assert_eq!(f, start);
    }

    #[test]
    fn plastic_return_sets_the_projected_stretches() {
        let f = loaded_gradient(Vec3::new(1.03, 0.99, 0.96));
        let s = svd3(f);
        let p = project(s.sigma, 0.0, cone());
        assert!(p.plastic > 0.0);
        let g = returned_gradient(f, &s, p.log_strain);
        assert!(g.abs_diff_eq(rebuilt(&s, p.log_strain), 1e-6));
        assert!(!g.abs_diff_eq(f, 1e-3));
    }

    #[test]
    fn inverted_trial_returns_with_positive_stretches() {
        let f = loaded_gradient(Vec3::new(0.99, 0.98, -0.97));
        let s = svd3(f);
        assert!(s.sigma.min_element() < 0.0);
        let p = project(s.sigma, 0.0, cone());
        let g = returned_gradient(f, &s, p.log_strain);
        assert!(g.abs_diff_eq(rebuilt(&s, p.log_strain), 1e-6));
        assert!(g.determinant() > 0.0);
    }

    #[test]
    fn cohesive_cone_meets_mohr_coulomb_in_triaxial_compression() {
        let m = GranularMaterial::damp_sand();
        let c = Cone::new(&m, m.friction_angle);
        let phi = m.friction_angle.to_radians();
        let kp = (std::f32::consts::FRAC_PI_4 + phi / 2.0).tan().powi(2);
        for confining in [0.0f32, 200.0, 2000.0] {
            let major = confining * kp + 2.0 * m.cohesion * kp.sqrt();
            let tau = -Vec3::new(major, confining, confining);
            let tr = tau.x + tau.y + tau.z;
            let dev = (tau - Vec3::splat(tr / 3.0)).length();
            let f = dev - c.alpha * (-tr) - c.k;
            assert!(
                f.abs() < 1e-3 * c.k,
                "confining {confining}: f {f}, k {}",
                c.k
            );
        }
        assert_eq!(Cone::new(&GranularMaterial::dry_sand(), 33.0).k, 0.0);
    }

    #[test]
    fn tension_cap_stops_at_the_cone_apex() {
        let mut m = GranularMaterial::damp_sand();
        m.tensile_strength = 1e9;
        let c = Cone::new(&m, m.friction_angle);
        let apex = m.cohesion / m.friction_angle.to_radians().tan();
        assert!(
            (c.tension - apex).abs() < 1e-3 * apex,
            "{} vs {apex}",
            c.tension
        );
        assert_eq!(damp().tension, 500.0);
        assert_eq!(cone().tension, 0.0);
    }

    #[test]
    fn cohesion_holds_mild_tension_elastically() {
        let c = damp();
        let eps = strain_of(Vec3::new(300.0, 250.0, 200.0), c);
        let sigma = Vec3::new(eps.x.exp(), eps.y.exp(), eps.z.exp());
        let p = project(sigma, 0.0, c);
        assert_eq!(p.plastic, 0.0);
        assert_eq!(p.volume_correction, 0.0);
        assert!((p.log_strain - eps).abs().max_element() < 1e-7);
        let dry = project(sigma, 0.0, cone());
        assert_eq!(dry.log_strain, Vec3::ZERO);
        assert!(dry.volume_correction > 0.0);
    }

    #[test]
    fn tension_beyond_the_cap_is_clamped_and_stored() {
        let c = damp();
        let p = project(Vec3::splat(1.01), 0.0, c);
        let (f, mean) = stress_yield(p.log_strain, c);
        assert!((mean - c.tension).abs() < 1e-3 * c.tension, "mean {mean}");
        assert!(f <= 1e-3 * c.k);
        let cap = c.tension / (c.lambda + 2.0 * c.mu / 3.0);
        assert!((p.volume_correction - (3.0 * 1.01f32.ln() - cap)).abs() < 1e-6);
        let q = project(Vec3::splat(0.999), p.volume_correction, c);
        assert!(q.volume_correction < p.volume_correction);
        assert!(stress_yield(q.log_strain, c).1 <= c.tension * (1.0 + 1e-3));
    }

    #[test]
    fn sheared_cohesive_state_lands_on_the_shifted_cone() {
        let c = damp();
        let tau = Vec3::new(-4000.0, -1000.0, 2000.0);
        let eps = strain_of(tau, c);
        let sigma = Vec3::new(eps.x.exp(), eps.y.exp(), eps.z.exp());
        let p = project(sigma, 0.0, c);
        assert!(p.plastic > 0.0);
        let (f, _) = stress_yield(p.log_strain, c);
        assert!(f.abs() < 2e-3 * c.k, "f {f}");
        let tr_in = eps.x + eps.y + eps.z;
        let tr_out = p.log_strain.x + p.log_strain.y + p.log_strain.z;
        assert!((tr_in - tr_out).abs() < 1e-6);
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
