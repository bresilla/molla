//! Energy projection of VBD velocities: after an implicit Euler substep, which moves the
//! particles by `dt v1`, the free velocities are rescaled to the kinetic energy that keeps the
//! total energy, the work of the forces along that displacement taken by the trapezoidal rule,
//! `KE0 + dt/2 Σ m (a0 + a1)·v1`, with `a0` the previous substep's acceleration, which implicit
//! Euler makes the force at the substep's start over the mass.

use crate::math::{Real, Vec3};

/// Largest factor a projection scales velocities by; its inverse is the smallest.
pub(crate) const RANGE: Real = 1.5;
/// Substeps a clamped projection carries the energy it could not reach.
pub(crate) const CARRY: u32 = 8;

/// What one projection did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Projection {
    /// The velocities were rescaled to the target.
    Scaled,
    /// The target lay beyond [`RANGE`]; the velocities were rescaled by its limit, or kept when
    /// they had no kinetic energy, and the rest is carried to the next substep.
    Clamped,
    /// No previous acceleration to measure the work with.
    Unready,
}

/// Kinetic energy owed to the velocities by clamped projections.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Ledger {
    carry: Real,
    age: u32,
}

impl Ledger {
    /// Rescales the free velocities `v1` of a substep from `v0` over `dt`, with accelerations
    /// `a0` of the substep before and `a1` of this one. With `about_mean`, the velocities relative
    /// to their mass-weighted mean take the kinetic energy relative to it, which a uniform field
    /// does no work on, and the mean is kept. A carry older than [`CARRY`] substeps is dropped.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project(
        &mut self,
        inv_mass: &[Real],
        v0: &[Vec3],
        v1: &mut [Vec3],
        a0: &[Vec3],
        a1: &[Vec3],
        dt: Real,
        about_mean: bool,
    ) -> Projection {
        let n = v1.len();
        if a0.len() != n || a1.len() != n || v0.len() != n || inv_mass.len() != n {
            *self = Self::default();
            return Projection::Unready;
        }
        let free = || (0..n).filter(|&i| inv_mass[i] > 0.0);
        let (mut mass, mut start, mut momentum) = (0.0, Vec3::ZERO, Vec3::ZERO);
        for i in free() {
            mass += 1.0 / inv_mass[i];
            start += v0[i] / inv_mass[i];
            momentum += v1[i] / inv_mass[i];
        }
        let (start, mean) = if about_mean && mass > 0.0 {
            (start / mass, momentum / mass)
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        };
        let (mut target, mut relative, mut kinetic) = (self.carry, 0.0, 0.0);
        for i in free() {
            let m = 1.0 / inv_mass[i];
            target += 0.5 * m * (v0[i] - start).length_squared()
                + 0.5 * dt * m * (a0[i] + a1[i]).dot(v1[i] - mean);
            relative += 0.5 * m * (v1[i] - mean).length_squared();
            kinetic += 0.5 * m * v1[i].length_squared();
        }
        let moving = relative > Real::EPSILON * kinetic;
        let scale = if moving {
            (target.max(0.0) / relative).sqrt()
        } else {
            1.0
        };
        let clamped = scale.clamp(1.0 / RANGE, RANGE);
        for i in free() {
            v1[i] = mean + (v1[i] - mean) * clamped;
        }
        if moving && clamped == scale {
            *self = Self::default();
            return Projection::Scaled;
        }
        self.age += 1;
        self.carry = if self.age > CARRY {
            self.age = 0;
            0.0
        } else {
            target - relative * clamped * clamped
        };
        Projection::Clamped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rigid_fall_about_its_mean_is_left_alone() {
        let (g, dt) = (Vec3::new(0.0, -9.81, 0.0), 0.01);
        let v0 = vec![Vec3::new(0.3, -1.0, 0.0); 3];
        let mut v1: Vec<Vec3> = v0.iter().map(|v| *v + g * dt).collect();
        let before = v1.clone();
        let a = vec![g; 3];
        let mut ledger = Ledger::default();
        let outcome = ledger.project(&[1.0, 2.0, 0.5], &v0, &mut v1, &a, &a, dt, true);
        assert_eq!(outcome, Projection::Clamped);
        assert_eq!(v1, before);
        assert!(ledger.carry.abs() < 1.0e-12);
    }

    #[test]
    fn a_linear_spring_keeps_its_energy() {
        let (dt, k) = (0.01, 40.0);
        let (x0, v0) = (0.2, 1.0);
        let v1 = (v0 - dt * k * x0) / (1.0 + dt * dt * k);
        let x1 = x0 + dt * v1;
        let (a_prev, a1) = (-k * x0, (v1 - v0) / dt);
        let mut v = [Vec3::X * v1];
        let outcome = Ledger::default().project(
            &[1.0],
            &[Vec3::X * v0],
            &mut v,
            &[Vec3::X * a_prev],
            &[Vec3::X * a1],
            dt,
            false,
        );
        assert_eq!(outcome, Projection::Scaled);
        let energy = 0.5 * v[0].length_squared() + 0.5 * k * x1 * x1;
        assert!((energy - (0.5 * v0 * v0 + 0.5 * k * x0 * x0)).abs() < 1.0e-12);
        assert!(v[0].x * v1 > 0.0);
    }

    #[test]
    fn the_mean_velocity_is_kept_and_pins_are_left_alone() {
        let dt = 0.01;
        let v0 = [Vec3::X, -Vec3::X, Vec3::Y, Vec3::ZERO];
        let mut v1 = [Vec3::X * 0.9, -Vec3::X * 0.9, Vec3::Y * 1.1, Vec3::ZERO];
        let a1: Vec<Vec3> = v1.iter().zip(&v0).map(|(a, b)| (*a - *b) / dt).collect();
        let a0 = [Vec3::X * -5.0, Vec3::X * 5.0, Vec3::Y * 3.0, Vec3::Z];
        let inv_mass = [1.0, 1.0, 0.5, 0.0];
        let mean = |v: &[Vec3]| (v[0] + v[1] + v[2] * 2.0) / 4.0;
        let before = mean(&v1);
        let outcome = Ledger::default().project(&inv_mass, &v0, &mut v1, &a0, &a1, dt, true);
        assert_eq!(outcome, Projection::Scaled);
        assert!((mean(&v1) - before).length() < 1.0e-12);
        assert_eq!(v1[3], Vec3::ZERO);
    }

    #[test]
    fn a_clamped_target_is_carried_and_then_dropped() {
        let zero = [Vec3::ZERO];
        let mut ledger = Ledger::default();
        let mut step = |v0: Vec3| {
            let mut v1 = [Vec3::X];
            (
                ledger.project(&[1.0], &[v0], &mut v1, &zero, &zero, 0.01, false),
                v1[0],
            )
        };
        assert_eq!(step(Vec3::X * 10.0), (Projection::Clamped, Vec3::X * RANGE));
        for _ in 1..CARRY {
            assert_eq!(step(Vec3::X), (Projection::Clamped, Vec3::X * RANGE));
        }
        assert_eq!(step(Vec3::X), (Projection::Clamped, Vec3::X * RANGE));
        assert_eq!(step(Vec3::X), (Projection::Scaled, Vec3::X));
        assert_eq!(
            ledger.project(&[1.0], &[Vec3::X], &mut [Vec3::X], &[], &zero, 0.01, false),
            Projection::Unready
        );
    }
}
