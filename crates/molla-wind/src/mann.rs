//! Mann's spectral tensor: isotropic von Kármán turbulence sheared for the lifetime of an eddy.
//!
//! Wave vectors are in the axes along the wind, across it and up. Lengths are in units of the
//! eddy length and velocities in units of the strength before the shear.

use molla_math::{Mat3, Real, Vec3};
use std::f64::consts::PI;

/// Shortest and longest wave number of the field, times the eddy length.
pub(crate) const BAND: [Real; 2] = [0.05, 60.0];
/// Level of the energy spectrum of unit velocity variance.
const LEVEL: Real = 1.452_762_1;

/// Energy per wave number of isotropic turbulence with unit variance of each component.
fn energy(k: Real) -> Real {
    LEVEL * k.powi(4) / (1.0 + k * k).powf(17.0 / 6.0)
}

/// Shear times lifetime of an eddy of wave number `k`.
pub(crate) fn lifetime(shear: Real, k: Real) -> Real {
    const N: usize = 200;
    let inverse = k.powi(-2);
    let mean = (0..N)
        .map(|i| {
            let s = (i as Real + 0.5) / N as Real;
            (1.0 + inverse * s.powi(3)).powf(-17.0 / 6.0)
        })
        .sum::<Real>()
        / N as Real;
    shear * k.powf(-2.0 / 3.0) / mean.sqrt()
}

/// Two velocity vectors whose outer products sum to the spectral tensor at `k`, for an eddy of
/// shear times lifetime `strain`.
pub(crate) fn factors(k: Vec3, strain: Real) -> [Vec3; 2] {
    let before = Vec3::new(k.x, k.y, k.z + strain * k.x);
    let (now, was) = (k.length_squared(), before.length_squared());
    let flat = k.x * k.x + k.y * k.y;
    let c1 = strain * k.x * k.x * (was - 2.0 * before.z * before.z + strain * k.x * before.z)
        / (now * flat);
    let c2 = k.y * was / flat.powf(1.5)
        * (strain * k.x * flat.sqrt()).atan2(was - before.z * k.x * strain);
    let along = c1 - k.y / k.x * c2;
    let across = k.y / k.x * c1 + c2;
    let scale = (energy(was.sqrt()) / (4.0 * PI * was)).sqrt();
    let a = before.cross(Vec3::Z).normalize();
    let b = before.normalize().cross(a);
    [a, b].map(|v| Vec3::new(v.x + along * v.z, v.y + across * v.z, was / now * v.z) * scale)
}

/// Covariance of the velocity along the wind, across it and up, over the band of the field, in
/// units of the variance before the shear.
pub fn covariance(shear: Real) -> Mat3 {
    const RADII: usize = 80;
    const HEIGHTS: usize = 48;
    const TURNS: usize = 64;
    let mut sum = Mat3::ZERO;
    let step = (BAND[1] / BAND[0]).ln() / RADII as Real;
    for i in 0..RADII {
        let k = BAND[0] * (step * (i as Real + 0.5)).exp();
        let strain = lifetime(shear, k);
        for j in 0..HEIGHTS {
            let z = (2 * j + 1) as Real / HEIGHTS as Real - 1.0;
            for t in 0..TURNS {
                let turn = 2.0 * PI * (t as Real + 0.5) / TURNS as Real;
                let flat = (1.0 - z * z).sqrt();
                let direction = Vec3::new(flat * turn.cos(), flat * turn.sin(), z);
                for v in factors(direction * k, strain) {
                    let share = 4.0 * PI * k.powi(3) * step / (HEIGHTS * TURNS) as Real;
                    sum += Mat3::from_cols(v * v.x, v * v.y, v * v.z) * share;
                }
            }
        }
    }
    sum
}
