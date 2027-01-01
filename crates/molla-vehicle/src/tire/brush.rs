//! Analytic brush tyre: elastic tread bristles on a rigid carcass, parabolic
//! contact pressure and one friction coefficient (Pacejka, ch. 3). Adhesion
//! acts along the stiffness-weighted slip and sliding friction along the slip
//! velocity, so with unequal stiffnesses the force turns toward the slip as the
//! patch slides.

use super::{TireCompliance, TireForces, TireModel, TireParams, TireSlip};
use molla_math::Real;
use std::f64::consts::FRAC_PI_2;

/// Brush model of a tyre. The contact half-length grows with the square root of
/// the load, so slip stiffness rises with load and the friction coefficient may fall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrushTire {
    /// Free radius (m).
    pub radius: Real,
    /// Reference load (N).
    pub fz0: Real,
    /// Contact half-length at the reference load (m).
    pub half_length: Real,
    /// Longitudinal tread stiffness per unit contact length (N/m^2).
    pub cpx: Real,
    /// Lateral tread stiffness per unit contact length (N/m^2).
    pub cpy: Real,
    /// Friction coefficient at the reference load.
    pub mu: Real,
    /// Change of the friction coefficient per unit relative load change.
    pub mu_load: Real,
    /// Rolling-resistance coefficient: moment = coefficient x load x radius.
    pub rolling_resistance: Real,
    /// Rolling speed below which the rolling-resistance moment fades out (m/s).
    pub low_speed: Real,
}

impl BrushTire {
    /// A brush whose slip stiffnesses at the reference load are `cx` and `cy`
    /// times that load, with a contact half-length of `half_length`.
    pub fn from_slip_stiffness(
        radius: Real,
        fz0: Real,
        half_length: Real,
        cx: Real,
        cy: Real,
        mu: Real,
    ) -> Self {
        let a2 = 2.0 * half_length * half_length;
        Self {
            radius,
            fz0,
            half_length,
            cpx: cx * fz0 / a2,
            cpy: cy * fz0 / a2,
            mu,
            mu_load: 0.0,
            rolling_resistance: 0.0,
            low_speed: 0.5,
        }
    }

    /// Contact half-length (m) at load `fz`.
    pub fn half_length_at(&self, fz: Real) -> Real {
        self.half_length * (fz.max(0.0) / self.fz0).sqrt()
    }

    /// Friction coefficient at load `fz` on a surface of relative friction `friction`.
    pub fn mu_at(&self, fz: Real, friction: Real) -> Real {
        (self.mu * (1.0 + self.mu_load * (fz - self.fz0) / self.fz0)).max(0.0) * friction.max(0.0)
    }
}

impl TireModel for BrushTire {
    fn forces(&self, s: &TireSlip) -> TireForces {
        let fz = s.fz.max(0.0);
        let mu = self.mu_at(fz, s.friction);
        let a = self.half_length_at(fz);
        let my = -self.rolling_resistance
            * fz
            * self.radius
            * (((1.0 + s.kappa) * s.vx.abs() / self.low_speed).clamp(-1.0, 1.0) * FRAC_PI_2).sin()
            * s.vx.signum();
        if fz <= 0.0 || mu <= 0.0 || a <= 0.0 {
            return TireForces {
                my,
                ..TireForces::default()
            };
        }
        let cap = mu * fz;
        let slip = [s.kappa, -s.alpha.tan()];
        let stiff = [self.cpx * slip[0], self.cpy * slip[1]];
        let k = stiff[0].hypot(stiff[1]);
        if k == 0.0 {
            return TireForces {
                my,
                ..TireForces::default()
            };
        }
        let adhesion = [stiff[0] / k, stiff[1] / k];
        let along = slip[0].hypot(slip[1]);
        let sliding = [slip[0] / along, slip[1] / along];
        let rolling = 1.0 + s.kappa;
        let psi = if rolling > 0.0 {
            2.0 * a * a * k / (3.0 * cap * rolling)
        } else {
            Real::INFINITY
        };
        let [stuck, slide, stuck_moment, slide_moment] = if psi < 1.0 {
            let xs = a * (2.0 * psi - 1.0);
            let k = 3.0 * cap * psi / (2.0 * a * a);
            [
                3.0 * cap * psi * (1.0 - psi) * (1.0 - psi),
                cap * psi * psi * (3.0 - 2.0 * psi),
                k * (a * a * a / 6.0 - a * xs * xs / 2.0 + xs * xs * xs / 3.0),
                cap * 3.0 / (4.0 * a) * (xs * xs / 2.0 - xs.powi(4) / (4.0 * a * a) - a * a / 4.0),
            ]
        } else {
            [0.0, cap, 0.0, 0.0]
        };
        TireForces {
            fx: stuck * adhesion[0] + slide * sliding[0],
            fy: stuck * adhesion[1] + slide * sliding[1],
            mz: stuck_moment * adhesion[1] + slide_moment * sliding[1],
            my,
        }
    }

    fn compliance(&self, s: &TireSlip) -> TireCompliance {
        let fz = s.fz.max(0.0);
        let a = self.half_length_at(fz).max(1.0e-4);
        TireCompliance {
            slip_stiffness: [2.0 * self.cpx * a * a, 2.0 * self.cpy * a * a],
            relaxation_length: [a, a],
            grip: self.mu_at(fz, s.friction) * fz,
        }
    }

    fn low_speed(&self) -> Real {
        self.low_speed
    }

    fn params(&self) -> Option<TireParams> {
        Some(TireParams::Brush(*self))
    }
}
