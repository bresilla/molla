//! Quadratic air drag on cloth triangles in the wind.

use crate::Result;
use crate::math::{Real, Vec3};
use crate::sim::Model;
use molla_wind::Wind;

/// Air around the cloth: density, wind and the drag coefficients of a triangle.
#[derive(Clone, Debug, PartialEq)]
pub struct Air {
    /// Density (kg/m³); zero turns the drag off.
    pub density: Real,
    /// A velocity (m/s, world) or a field.
    pub wind: Wind,
    /// Time at which the wind is sampled (s); a solver moves it on with every step.
    pub time: Real,
    /// Pressure drag coefficient of the flow across a triangle.
    pub normal_drag: Real,
    /// Friction drag coefficient of the flow along a triangle, both faces together.
    pub skin_friction: Real,
}

impl Air {
    /// No air.
    pub const NONE: Self = Self {
        density: 0.0,
        wind: Wind::uniform(Vec3::ZERO),
        time: 0.0,
        normal_drag: 0.0,
        skin_friction: 0.0,
    };

    /// Sea-level air blowing at `wind`, with the drag of a flat plate across the flow (1.2)
    /// and of fabric along it (0.01).
    #[must_use]
    pub fn new(wind: impl Into<Wind>) -> Self {
        Self {
            density: 1.225,
            wind: wind.into(),
            time: 0.0,
            normal_drag: 1.2,
            skin_friction: 0.01,
        }
    }

    /// Whether the air exerts no force.
    #[must_use]
    pub fn is_still(&self) -> bool {
        self.density == 0.0
    }

    /// Whether the wind is finite and the density and coefficients are finite and not negative.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.wind.is_finite()
            && self.time.is_finite()
            && [self.density, self.normal_drag, self.skin_friction]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
    }
}

/// Velocity change the air gives each particle over `dt` from positions `x` and velocities
/// `v`. Each triangle's drag `-½ ρ A (C_n |u_n| u_n n + C_t |u_t| u_t)`, for its mean velocity
/// `u` relative to the wind, is shared equally by its corners; a particle's change is divided
/// by its drag rate times `dt` where that exceeds one.
pub(crate) fn velocity_change(
    model: &Model,
    air: &Air,
    x: &[Vec3],
    v: &[Vec3],
    inv_mass: &[Real],
    dt: Real,
) -> Result<Vec<Vec3>> {
    let mut out = vec![Vec3::ZERO; x.len()];
    if air.is_still() || model.membrane_count == 0 {
        return Ok(out);
    }
    let ids = model.membrane_indices.host()?;
    let mut rate = vec![0.0; x.len()];
    for t in ids.chunks_exact(3) {
        let [a, b, c] = [t[0] as usize, t[1] as usize, t[2] as usize];
        let cross = (x[b] - x[a]).cross(x[c] - x[a]);
        let twice_area = cross.length();
        if twice_area <= 0.0 {
            continue;
        }
        let n = cross / twice_area;
        let wind = air.wind.at((x[a] + x[b] + x[c]) / 3.0, air.time);
        let u = (v[a] + v[b] + v[c]) / 3.0 - wind;
        let un = u.dot(n);
        let ut = u - n * un;
        let scale = air.density * twice_area / 12.0;
        let force = -(n * (air.normal_drag * un.abs() * un)
            + ut * (air.skin_friction * ut.length()))
            * scale;
        let drag = (air.normal_drag * un.abs() + air.skin_friction * ut.length()) * scale;
        for p in [a, b, c] {
            out[p] += force * (inv_mass[p] * dt);
            rate[p] += drag * inv_mass[p] * dt;
        }
    }
    for (dv, r) in out.iter_mut().zip(rate) {
        *dv /= r.max(1.0);
    }
    Ok(out)
}
