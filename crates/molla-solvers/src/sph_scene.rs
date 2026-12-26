//! Host-side SPH scene description: solver configuration, boundary
//! sampling of walls and solid shapes, and rigid bodies seen by the fluid.
//! Shared by the GPU solver `crate::sph` and the CPU reference
//! [`crate::sph_oracle`].

use crate::math::{Mat3, Transform, Vec3};

/// Fraction of `h² / nu` the explicit viscous terms are stable for.
pub const VISCOUS_STEP: f32 = 0.125;

/// SPH solver configuration. The neighbour grid is derived from
/// `domain_*` and `h` (cell size = `2 * h`, the cubic-spline support).
#[derive(Copy, Clone, Debug)]
pub struct SphConfig {
    /// Buffer capacity; `set_scene` and `set_fsi_scene` reject more.
    pub max_particles: u32,
    /// Smoothing length `h`, also the particle spacing (support `2h`).
    pub h: f32,
    /// Rest density `rho0` (kg/m³).
    pub rest_density: f32,
    /// Per-particle mass (kg), `rest_density * h³` for a lattice at spacing `h`.
    pub particle_mass: f32,
    /// Tait stiffness `B` (Pa); sound speed is `sqrt(B * gamma / rho0)`.
    pub stiffness_b: f32,
    /// Tait exponent `gamma` (7 for water).
    pub gamma: f32,
    /// Kinematic viscosity `nu` of the fluid (m²/s); water is about `1e-6`.
    pub viscosity: f32,
    /// Kinematic viscosity at the walls and bodies (m²/s); `0` is a free-slip wall.
    pub boundary_viscosity: f32,
    /// WCSPH's stabiliser: Monaghan artificial viscosity `alpha` (~0.1–0.5)
    /// at the Tait sound speed, between approaching fluid pairs. DFSPH has
    /// no sound speed and ignores it.
    ///
    /// It thickens the fluid to a kinematic viscosity of about
    /// `alpha c h / 20`, with `c` the Tait sound speed. A Taylor–Green vortex
    /// in the water preset (`alpha` 0.25, `c` 18.7 m/s) decays as 2.2e-3 m²/s
    /// at `h` = 10 mm and 1.3e-3 m²/s at 5 mm.
    pub wcsph_artificial_viscosity: f32,
    /// Gravity vector (m/s²).
    pub gravity: [f32; 3],
    /// Domain box minimum corner; fluid is clamped to it as a backstop.
    pub domain_min: [f32; 3],
    /// Domain box maximum corner.
    pub domain_max: [f32; 3],
    /// Domain-clamp bounce coefficient (0 = particles stick, 1 = elastic).
    pub wall_restitution: f32,
    /// Fixed per-cell bucket capacity.
    pub max_per_cell: u32,
    /// Granular Coulomb friction coefficient `mu`. `0` = ordinary fluid;
    /// `> 0` caps shear so a pile holds an angle of repose near `atan(mu)`.
    pub friction: f32,
}

impl SphConfig {
    /// Water-like preset at `h = 0.05` with a moderate Tait stiffness.
    pub fn water() -> Self {
        let h = 0.05_f32;
        let rest_density = 1000.0_f32;
        Self {
            max_particles: 200_000,
            h,
            rest_density,
            particle_mass: rest_density * h * h * h,
            stiffness_b: 50_000.0,
            gamma: 7.0,
            viscosity: 1e-6,
            boundary_viscosity: 1e-6,
            wcsph_artificial_viscosity: 0.25,
            gravity: [0.0, -9.81, 0.0],
            domain_min: [-0.5, 0.0, -0.5],
            domain_max: [0.5, 1.0, 0.5],
            wall_restitution: 0.0,
            max_per_cell: 64,
            friction: 0.0,
        }
    }

    /// Water at spacing `h`, thickened to the viscosity the WCSPH stabiliser
    /// gives it there: `alpha c h / 20` with the preset's `alpha` and sound
    /// speed, 4.1e-3 m²/s at 17.5 mm, about 4,000 times water. For scenes
    /// stepped with `SphSimulation::step_coupled`, where water's own viscosity
    /// leaves a pool at rest unsettled.
    pub fn thickened_water(h: f32) -> Self {
        let water = Self::water().with_spacing(h);
        let nu = water.wcsph_artificial_viscosity * water.sound_speed() * h / 20.0;
        Self {
            viscosity: nu,
            boundary_viscosity: nu,
            ..water
        }
    }

    /// Dry-sand-like granular preset, `mu = 0.6` (repose near 31°).
    pub fn sand() -> Self {
        Self {
            wcsph_artificial_viscosity: 0.4,
            friction: 0.6,
            ..Self::water()
        }
    }

    /// Same material at particle spacing `h`, with the matching particle mass.
    pub fn with_spacing(self, h: f32) -> Self {
        Self {
            h,
            particle_mass: self.rest_density * h * h * h,
            ..self
        }
    }

    /// Tait stiffness chosen for the numerical sound speed `c` (WCSPH wants `c >= 10 v_max`).
    pub fn with_sound_speed(self, c: f32) -> Self {
        Self {
            stiffness_b: self.rest_density * c * c / self.gamma,
            ..self
        }
    }

    /// Sound speed derived from the Tait parameters.
    pub fn sound_speed(&self) -> f32 {
        (self.stiffness_b * self.gamma / self.rest_density).sqrt()
    }

    /// Largest stable time step, `0.4 h / c`.
    pub fn stable_dt(&self) -> f32 {
        0.4 * self.h / self.sound_speed()
    }

    /// Largest step the explicit viscous terms allow, `0.125 h² / nu` for the
    /// larger of [`Self::viscosity`] and [`Self::boundary_viscosity`].
    pub fn viscous_dt(&self) -> f32 {
        let nu = self.viscosity.max(self.boundary_viscosity);
        if nu > 0.0 {
            VISCOUS_STEP * self.h * self.h / nu
        } else {
            f32::INFINITY
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn cell_size(&self) -> f32 {
        2.0 * self.h
    }
}

/// Uniform grid on the rectangle `origin + s u + t v`, `s, t ∈ [0, 1]`,
/// with sample spacing at most `spacing`.
fn rectangle(origin: Vec3, u: Vec3, v: Vec3, spacing: f64, out: &mut Vec<Vec3>) {
    let nu = (u.length() / spacing).ceil().max(1.0) as usize;
    let nv = (v.length() / spacing).ceil().max(1.0) as usize;
    let nv = if v.length() == 0.0 { 0 } else { nv };
    let nu = if u.length() == 0.0 { 0 } else { nu };
    for i in 0..=nu {
        for j in 0..=nv {
            let s = if nu == 0 { 0.0 } else { i as f64 / nu as f64 };
            let t = if nv == 0 { 0.0 } else { j as f64 / nv as f64 };
            out.push(origin + u * s + v * t);
        }
    }
}

/// Drop samples closer than `tolerance` to an earlier one.
fn dedup(points: Vec<Vec3>, tolerance: f64) -> Vec<Vec3> {
    let mut seen = std::collections::HashSet::new();
    points
        .into_iter()
        .filter(|p| {
            let key = (*p / tolerance).round();
            seen.insert((key.x as i64, key.y as i64, key.z as i64))
        })
        .collect()
}

/// Depth of a boundary sample layer inside the solid surface it stands
/// for, in particle spacings. A fluid lattice whose first layer sits half a
/// spacing from the surface then starts at rest density, corners included.
pub const BOUNDARY_INSET: f64 = 0.6;

/// One layer of static samples on the floor and four side walls of an
/// open-topped tank whose fluid fills `[min, max]`; the samples sit
/// [`BOUNDARY_INSET`] spacings outside that box.
pub fn box_tank_walls(min: [f32; 3], max: [f32; 3], spacing: f32) -> Vec<[f32; 3]> {
    let s = spacing as f64;
    let pad = Vec3::splat(BOUNDARY_INSET * s);
    let lo = Vec3::new(min[0] as f64, min[1] as f64, min[2] as f64) - pad;
    let hi = Vec3::new(max[0] as f64, max[1] as f64, max[2] as f64) + pad;
    let hi = Vec3::new(hi.x, max[1] as f64, hi.z);
    let d = hi - lo;
    let mut out = Vec::new();
    rectangle(lo, Vec3::X * d.x, Vec3::Z * d.z, s, &mut out);
    rectangle(lo, Vec3::Y * d.y, Vec3::Z * d.z, s, &mut out);
    rectangle(
        lo + Vec3::X * d.x,
        Vec3::Y * d.y,
        Vec3::Z * d.z,
        s,
        &mut out,
    );
    rectangle(lo, Vec3::X * d.x, Vec3::Y * d.y, s, &mut out);
    rectangle(
        lo + Vec3::Z * d.z,
        Vec3::X * d.x,
        Vec3::Y * d.y,
        s,
        &mut out,
    );
    dedup(out, 0.25 * s)
        .into_iter()
        .map(|p| [p.x as f32, p.y as f32, p.z as f32])
        .collect()
}

/// Surface samples of the box with half extents `half`, centred at the origin.
pub fn surface_box(half: Vec3, spacing: f64) -> Vec<Vec3> {
    let d = half * 2.0;
    let mut out = Vec::new();
    for (axis, other) in [(0, [1, 2]), (1, [0, 2]), (2, [0, 1])] {
        let unit = |k: usize| Vec3::AXES[k] * d[k];
        for side in [-1.0, 1.0] {
            let origin = -half + Vec3::AXES[axis] * (half[axis] * (1.0 + side));
            rectangle(origin, unit(other[0]), unit(other[1]), spacing, &mut out);
        }
    }
    dedup(out, 0.25 * spacing)
}

/// Surface samples of the sphere of `radius` (Fibonacci lattice).
pub fn surface_sphere(radius: f64, spacing: f64) -> Vec<Vec3> {
    let count = (4.0 * std::f64::consts::PI * radius * radius / (spacing * spacing))
        .ceil()
        .max(4.0) as usize;
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (0..count)
        .map(|k| {
            let y = 1.0 - 2.0 * (k as f64 + 0.5) / count as f64;
            let r = (1.0 - y * y).sqrt();
            let a = golden * k as f64;
            Vec3::new(r * a.cos(), y, r * a.sin()) * radius
        })
        .collect()
}

/// Ring of points at height `y` and radius `r` in the XZ plane.
fn ring(y: f64, r: f64, spacing: f64, phase: f64, out: &mut Vec<Vec3>) {
    if r < 0.25 * spacing {
        out.push(Vec3::new(0.0, y, 0.0));
        return;
    }
    let n = (std::f64::consts::TAU * r / spacing).ceil().max(3.0) as usize;
    for k in 0..n {
        let a = phase + std::f64::consts::TAU * k as f64 / n as f64;
        out.push(Vec3::new(r * a.cos(), y, r * a.sin()));
    }
}

/// Surface samples of the cylinder along Y with `radius` and `half_height`.
pub fn surface_cylinder(radius: f64, half_height: f64, spacing: f64) -> Vec<Vec3> {
    let mut out = Vec::new();
    let rows = (2.0 * half_height / spacing).ceil().max(1.0) as usize;
    for k in 0..=rows {
        let y = -half_height + 2.0 * half_height * k as f64 / rows as f64;
        ring(y, radius, spacing, 0.5 * k as f64, &mut out);
    }
    let rings = (radius / spacing).ceil().max(1.0) as usize;
    for y in [-half_height, half_height] {
        for k in 0..rings {
            ring(y, radius * k as f64 / rings as f64, spacing, 0.0, &mut out);
        }
    }
    out
}

/// Surface samples of the capsule along Y with `radius` and segment `half_height`.
pub fn surface_capsule(radius: f64, half_height: f64, spacing: f64) -> Vec<Vec3> {
    let mut out = Vec::new();
    let rows = (2.0 * half_height / spacing).ceil() as usize;
    for k in 0..=rows {
        let t = if rows == 0 {
            0.5
        } else {
            k as f64 / rows as f64
        };
        ring(
            -half_height + 2.0 * half_height * t,
            radius,
            spacing,
            0.5 * k as f64,
            &mut out,
        );
    }
    let bands = (0.5 * std::f64::consts::PI * radius / spacing)
        .ceil()
        .max(1.0) as usize;
    for side in [-1.0, 1.0] {
        for k in 1..=bands {
            let polar = 0.5 * std::f64::consts::PI * k as f64 / bands as f64;
            let y = side * (half_height + radius * polar.sin());
            ring(y, radius * polar.cos(), spacing, 0.0, &mut out);
        }
    }
    out
}

/// A rigid body seen by the fluid: boundary samples fixed in the body
/// frame, placed from the body state before every step of the GPU
/// solver `crate::sph::SphSimulation`. Its inverse mass and inertia are the
/// free-body response from which a coupled step predicts its motion between
/// the rigid solver's answers; zero predicts a body that keeps its velocity.
#[derive(Clone, Debug)]
pub struct SphRigidBody {
    /// Sample positions in the body frame.
    pub samples: Vec<Vec3>,
    /// Body pose.
    pub pose: Transform,
    /// World centre of mass, the reference point for the torque.
    pub com: Vec3,
    /// Linear velocity of the centre of mass.
    pub linear_velocity: Vec3,
    /// Angular velocity (world frame).
    pub angular_velocity: Vec3,
    /// Inverse mass (1/kg).
    pub inverse_mass: f64,
    /// Inverse inertia about the centre of mass, body frame.
    pub inverse_inertia: Mat3,
}

impl SphRigidBody {
    /// Body at rest at the origin with the given body-frame samples.
    pub fn new(samples: Vec<Vec3>) -> Self {
        Self {
            samples,
            pose: Transform::IDENTITY,
            com: Vec3::ZERO,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            inverse_mass: 0.0,
            inverse_inertia: Mat3::ZERO,
        }
    }

    /// World position and velocity of every sample.
    pub fn world_samples(&self) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
        self.samples.iter().map(|local| {
            let p = self.pose.transform_point(*local);
            (
                p,
                self.linear_velocity + self.angular_velocity.cross(p - self.com),
            )
        })
    }
}

/// Force and torque (about the body centre of mass) from the fluid.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct SphWrench {
    /// Force (N).
    pub force: Vec3,
    /// Torque about the centre of mass (N m).
    pub torque: Vec3,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thickened_water_has_the_viscosity_the_wcsph_stabiliser_gave_it() {
        let thick = SphConfig::thickened_water(0.01);
        let formula = 2.34e-3;
        assert!(
            (thick.viscosity / formula - 1.0).abs() < 0.01,
            "thickened water at 10 mm: nu {:.4e} m²/s, alpha c h / 20 is {formula:.2e}",
            thick.viscosity
        );
        assert_eq!(thick.boundary_viscosity, thick.viscosity);
        assert_eq!(thick.h, 0.01);
        assert_eq!(
            thick.particle_mass,
            SphConfig::water().with_spacing(0.01).particle_mass
        );
        assert_eq!(SphConfig::water().viscosity, 1e-6);
    }
}
