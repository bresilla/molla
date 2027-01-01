//! Shape geometry of the ellipsoid fluid model: equivalent semi-axes and
//! the added mass and inertia of the displaced fluid.

use molla_math::{Mat3, Real, SpatialMatrix6, Vec3};

use crate::ShapeGeometry;
use crate::layer::EllipsoidFluid;

const BOUND_EPS: Real = 1e-14;

/// Compiled ellipsoid fluid data of one shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeFluid {
    /// Lift and drag coefficients.
    pub coefficients: EllipsoidFluid,
    /// Semi-axes of the equivalent ellipsoid in the shape frame.
    pub semi_axes: Vec3,
    /// Added mass per unit fluid density along the shape axes.
    pub virtual_mass: Vec3,
    /// Added rotational inertia per unit fluid density about the shape axes.
    pub virtual_inertia: Vec3,
}

impl ShapeFluid {
    /// Compile `coefficients` for an ellipsoid with `semi_axes`.
    #[must_use]
    pub fn new(coefficients: EllipsoidFluid, semi_axes: Vec3) -> Self {
        let (dx, dy, dz) = (semi_axes.x, semi_axes.y, semi_axes.z);
        let volume = 4.0 / 3.0 * std::f64::consts::PI * dx * dy * dz;
        let kx = added_mass_kappa(dx, dy, dz);
        let ky = added_mass_kappa(dy, dz, dx);
        let kz = added_mass_kappa(dz, dx, dy);
        let factor = |a: Real, b: Real, ka: Real, kb: Real| {
            let d = a * a - b * b;
            d * d * (kb - ka).abs() / (2.0 * d + (a * a + b * b) * (ka - kb)).abs().max(BOUND_EPS)
        };
        Self {
            coefficients,
            semi_axes,
            virtual_mass: Vec3::new(kx, ky, kz).map(|k| volume * k / (2.0 - k).max(BOUND_EPS)),
            virtual_inertia: Vec3::new(
                factor(dy, dz, ky, kz),
                factor(dz, dx, kz, kx),
                factor(dx, dy, kx, ky),
            ) * (volume / 5.0),
        }
    }
}

/// Semi-axes of the ellipsoid standing in for `geometry`, or `None` for shapes
/// without a volume-like extent.
#[must_use]
pub fn fluid_semi_axes(geometry: &ShapeGeometry) -> Option<Vec3> {
    match *geometry {
        ShapeGeometry::Sphere { radius } => Some(Vec3::splat(radius)),
        ShapeGeometry::Box { half_extents } => Some(half_extents),
        ShapeGeometry::Capsule {
            half_height,
            radius,
        } => Some(Vec3::new(radius, half_height + radius, radius)),
        ShapeGeometry::Cylinder {
            half_height,
            radius,
        } => Some(Vec3::new(radius, half_height, radius)),
        ShapeGeometry::RoundCylinder {
            half_height,
            radius,
            border_radius,
        } => Some(Vec3::new(
            radius + border_radius,
            half_height + border_radius,
            radius + border_radius,
        )),
        ShapeGeometry::Ellipsoid { half_axes } => Some(half_axes),
        _ => None,
    }
    .filter(|a| a.is_finite() && a.min_element() > 0.0)
}

/// Added-mass coefficient of an ellipsoid along its `dx` axis:
/// `dx dy dz ∫₀^∞ dλ / ((dx²+λ)^{3/2} (dy²+λ)^{1/2} (dz²+λ)^{1/2})`.
#[must_use]
pub fn added_mass_kappa(dx: Real, dy: Real, dz: Real) -> Real {
    2.0 / 3.0 * dx * dy * dz * carlson_rd(dy * dy, dz * dz, dx * dx)
}

/// Carlson's symmetric elliptic integral of the second kind `R_D(x, y, z)`.
#[must_use]
pub fn carlson_rd(x: Real, y: Real, z: Real) -> Real {
    const C1: Real = 3.0 / 14.0;
    const C2: Real = 1.0 / 6.0;
    const C3: Real = 9.0 / 22.0;
    const C4: Real = 3.0 / 26.0;
    const C5: Real = 0.25 * C3;
    const C6: Real = 1.5 * C4;
    let (mut x, mut y, mut z) = (x, y, z);
    let (mut sum, mut fac) = (0.0, 1.0);
    let (mut ave, mut dx, mut dy, mut dz);
    let mut iterations = 0;
    loop {
        let (sx, sy, sz) = (x.sqrt(), y.sqrt(), z.sqrt());
        let lambda = sx * (sy + sz) + sy * sz;
        sum += fac / (sz * (z + lambda));
        fac *= 0.25;
        x = 0.25 * (x + lambda);
        y = 0.25 * (y + lambda);
        z = 0.25 * (z + lambda);
        ave = 0.2 * (x + y + 3.0 * z);
        dx = (ave - x) / ave;
        dy = (ave - y) / ave;
        dz = (ave - z) / ave;
        iterations += 1;
        if dx.abs().max(dy.abs()).max(dz.abs()) < 1e-4 || iterations > 64 {
            break;
        }
    }
    let ea = dx * dy;
    let eb = dz * dz;
    let ec = ea - eb;
    let ed = ea - 6.0 * eb;
    let ee = ed + ec + ec;
    3.0 * sum
        + fac
            * (1.0
                + ed * (-C1 + C5 * ed - C6 * dz * ee)
                + dz * (C2 * ee + dz * (-C3 * ec + dz * C4 * ea)))
            / (ave * ave.sqrt())
}

/// Inertia and damping that the medium around a body adds to it. Forward dynamics solves with
/// `M + inertia + h damping`, which keeps a light body stable in a dense medium.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediumInertia {
    pub inertia: SpatialMatrix6,
    pub damping: SpatialMatrix6,
}

impl MediumInertia {
    pub const ZERO: Self = Self {
        inertia: SpatialMatrix6::ZERO,
        damping: SpatialMatrix6::ZERO,
    };

    /// The matrix over a step `h` about the origin of world axes, for a body with its centre of
    /// mass at `center` and turned by `rotation`.
    #[must_use]
    pub fn about_origin(&self, h: Real, rotation: Mat3, center: Vec3) -> SpatialMatrix6 {
        self.inertia
            .add(&self.damping.scale(h))
            .congruent(&SpatialMatrix6::twist_at(rotation, center))
    }
}
