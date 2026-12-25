//! Camera lights: directional, point and spot sources with optional shadow rays, and the
//! linear shading every camera pixel receives. The GPU camera evaluates the same model in
//! `f32`; these host functions are its reference.

use molla_core::{Error, Result};
use molla_math::{Real, Vec3};

/// Most lights one camera shades with.
pub const MAX_CAMERA_LIGHTS: usize = 8;

/// Shadow ray origin offset along the normal per metre of hit distance, at least one metre.
pub const SHADOW_BIAS: Real = 1e-4;

/// Where a light is and how its irradiance falls off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LightKind {
    /// Parallel light travelling along `direction`.
    Directional { direction: Vec3 },
    /// Light from `position` in every direction, falling off with distance squared.
    Point { position: Vec3 },
    /// Point light limited to a cone around `direction`: full inside the `inner` half-angle,
    /// none outside the `outer` half-angle (rad), with the glTF smooth falloff between.
    Spot {
        position: Vec3,
        direction: Vec3,
        inner: Real,
        outer: Real,
    },
}

/// One light of a camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraLight {
    pub kind: LightKind,
    /// RGB irradiance for a directional light, RGB intensity per steradian otherwise.
    pub color: Vec3,
    /// Trace a shadow ray toward this light from every pixel it lights.
    pub cast_shadows: bool,
}

/// Ray from a shaded point toward a light; anything hit before `max_distance` hides it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowRay {
    pub origin: Vec3,
    pub direction: Vec3,
    pub max_distance: Real,
}

impl CameraLight {
    pub fn directional(direction: Vec3, color: Vec3) -> Self {
        Self {
            kind: LightKind::Directional { direction },
            color,
            cast_shadows: false,
        }
    }

    pub fn point(position: Vec3, color: Vec3) -> Self {
        Self {
            kind: LightKind::Point { position },
            color,
            cast_shadows: false,
        }
    }

    pub fn spot(position: Vec3, direction: Vec3, inner: Real, outer: Real, color: Vec3) -> Self {
        Self {
            kind: LightKind::Spot {
                position,
                direction,
                inner,
                outer,
            },
            color,
            cast_shadows: false,
        }
    }

    pub fn with_shadows(mut self) -> Self {
        self.cast_shadows = true;
        self
    }

    /// Unit vector from `p` toward the light and the distance to it (infinite if directional).
    pub fn toward(&self, p: Vec3) -> (Vec3, Real) {
        match self.kind {
            LightKind::Directional { direction } => (-direction.normalize(), Real::INFINITY),
            LightKind::Point { position } | LightKind::Spot { position, .. } => {
                let d = position - p;
                let r = d.length();
                (if r > 1e-12 { d / r } else { Vec3::Y }, r)
            }
        }
    }

    /// Irradiance at `p` on a surface with unit normal `n`, ignoring occlusion.
    pub fn irradiance(&self, p: Vec3, n: Vec3) -> Vec3 {
        let (l, r) = self.toward(p);
        let falloff = match self.kind {
            LightKind::Directional { .. } => 1.0,
            LightKind::Point { .. } => 1.0 / (r * r).max(1e-12),
            LightKind::Spot {
                direction,
                inner,
                outer,
                ..
            } => spot_falloff(-l.dot(direction.normalize()), inner, outer) / (r * r).max(1e-12),
        };
        self.color * (n.dot(l).max(0.0) * falloff)
    }

    /// Shadow ray from hit point `p` at hit distance `t` with unit normal `n`; `None` when the
    /// surface faces away from the light. Rays end at the light or at `max_distance`.
    pub fn shadow_ray(&self, p: Vec3, n: Vec3, t: Real, max_distance: Real) -> Option<ShadowRay> {
        let (l, _) = self.toward(p);
        if n.dot(l) <= 0.0 {
            return None;
        }
        let origin = p + n * (SHADOW_BIAS * t.max(1.0));
        let (direction, reach) = self.toward(origin);
        Some(ShadowRay {
            origin,
            direction,
            max_distance: reach.min(max_distance),
        })
    }

    /// Reject non-finite or negative values, zero directions and cones outside `0 <= inner <=
    /// outer <= pi / 2`.
    pub fn validate(&self) -> Result<()> {
        let finite = |v: Vec3| v.is_finite() && v.as_vec3().is_finite();
        let unit = |v: Vec3| finite(v) && v.length_squared() > 1e-24;
        let ok = finite(self.color)
            && self.color.min_element() >= 0.0
            && match self.kind {
                LightKind::Directional { direction } => unit(direction),
                LightKind::Point { position } => finite(position),
                LightKind::Spot {
                    position,
                    direction,
                    inner,
                    outer,
                } => {
                    finite(position)
                        && unit(direction)
                        && (0.0..=outer).contains(&inner)
                        && outer <= std::f64::consts::FRAC_PI_2
                }
            };
        if !ok {
            return Err(Error::Solver(
                "camera light: non-finite, negative or degenerate parameters".into(),
            ));
        }
        Ok(())
    }
}

/// glTF spot cone falloff for `cos_angle` between the light axis and the shaded point.
pub fn spot_falloff(cos_angle: Real, inner: Real, outer: Real) -> Real {
    let (cos_inner, cos_outer) = (inner.cos(), outer.cos());
    let s = ((cos_angle - cos_outer) / (cos_inner - cos_outer).max(1e-3)).clamp(0.0, 1.0);
    s * s
}

/// Up to [`MAX_CAMERA_LIGHTS`] lights, stored inline so camera configs stay `Copy`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraLights {
    lights: [CameraLight; MAX_CAMERA_LIGHTS],
    len: usize,
}

const UNUSED: CameraLight = CameraLight {
    kind: LightKind::Directional {
        direction: Vec3::NEG_Y,
    },
    color: Vec3::ZERO,
    cast_shadows: false,
};

impl CameraLights {
    pub const NONE: Self = Self {
        lights: [UNUSED; MAX_CAMERA_LIGHTS],
        len: 0,
    };

    pub fn new(lights: &[CameraLight]) -> Result<Self> {
        let mut out = Self::NONE;
        for &light in lights {
            out.push(light)?;
        }
        Ok(out)
    }

    pub fn one(light: CameraLight) -> Self {
        let mut out = Self::NONE;
        out.lights[0] = light;
        out.len = 1;
        out
    }

    pub fn push(&mut self, light: CameraLight) -> Result<()> {
        if self.len == MAX_CAMERA_LIGHTS {
            return Err(Error::Solver(format!(
                "camera lights: at most {MAX_CAMERA_LIGHTS}"
            )));
        }
        self.lights[self.len] = light;
        self.len += 1;
        Ok(())
    }

    pub fn as_slice(&self) -> &[CameraLight] {
        &self.lights[..self.len]
    }

    pub fn as_mut_slice(&mut self) -> &mut [CameraLight] {
        &mut self.lights[..self.len]
    }

    /// Whether any light traces shadow rays.
    pub fn casts_shadows(&self) -> bool {
        self.as_slice().iter().any(|light| light.cast_shadows)
    }

    /// Validate every light.
    pub fn validate(&self) -> Result<()> {
        self.as_slice().iter().try_for_each(CameraLight::validate)
    }
}

impl std::ops::Deref for CameraLights {
    type Target = [CameraLight];
    fn deref(&self) -> &[CameraLight] {
        self.as_slice()
    }
}

/// Linear radiance of a hit with `albedo` at point `p`, distance `t` and unit normal `n`:
/// albedo times ambient plus every light not hidden. `hidden` answers the shadow rays of
/// lights that cast shadows.
#[allow(clippy::too_many_arguments)]
pub fn shade(
    ambient: Vec3,
    lights: &[CameraLight],
    albedo: Vec3,
    p: Vec3,
    n: Vec3,
    t: Real,
    max_distance: Real,
    mut hidden: impl FnMut(&ShadowRay) -> bool,
) -> Vec3 {
    let mut irradiance = ambient;
    for light in lights {
        if light.cast_shadows
            && light
                .shadow_ray(p, n, t, max_distance)
                .is_some_and(|ray| hidden(&ray))
        {
            continue;
        }
        irradiance += light.irradiance(p, n);
    }
    albedo * irradiance
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_light_falls_off_with_distance_squared_and_cosine() {
        let light = CameraLight::point(Vec3::new(0.0, 2.0, 0.0), Vec3::splat(8.0));
        let below = light.irradiance(Vec3::ZERO, Vec3::Y);
        assert!((below - Vec3::splat(2.0)).abs().max_element() < 1e-12);
        let p = Vec3::new(2.0, 0.0, 0.0);
        let r: Real = 8.0_f64.sqrt();
        let expected = 8.0 * (2.0 / r) / (r * r);
        assert!((light.irradiance(p, Vec3::Y).x - expected).abs() < 1e-12);
        assert_eq!(light.irradiance(Vec3::ZERO, -Vec3::Y), Vec3::ZERO);
    }

    #[test]
    fn spot_cone_is_full_inside_zero_outside_and_smooth_between() {
        let (inner, outer) = (0.3, 0.5);
        let light = CameraLight::spot(Vec3::Y, -Vec3::Y, inner, outer, Vec3::ONE);
        let at = |angle: Real| {
            light
                .irradiance(Vec3::new(angle.tan(), 0.0, 0.0), Vec3::Y)
                .x
        };
        let full = |angle: Real| angle.cos().powi(3);
        assert!((at(0.29) - full(0.29)).abs() < 1e-12);
        assert_eq!(at(0.51), 0.0);
        let s = (0.4_f64.cos() - outer.cos()) / (inner.cos() - outer.cos());
        assert!((at(0.4) - full(0.4) * s * s).abs() < 1e-12);
        assert_eq!(spot_falloff(1.0, 0.2, 0.2), 1.0);
        assert_eq!(spot_falloff(0.2_f64.cos() - 2e-3, 0.2, 0.2), 0.0);
    }

    #[test]
    fn shadow_rays_start_off_the_surface_and_end_at_the_light() {
        let point = CameraLight::point(Vec3::new(0.0, 3.0, 0.0), Vec3::ONE);
        let ray = point.shadow_ray(Vec3::ZERO, Vec3::Y, 0.5, 100.0).unwrap();
        assert_eq!(ray.origin, Vec3::new(0.0, SHADOW_BIAS, 0.0));
        assert_eq!(ray.direction, Vec3::Y);
        assert!((ray.max_distance - (3.0 - SHADOW_BIAS)).abs() < 1e-12);
        assert!(point.shadow_ray(Vec3::ZERO, -Vec3::Y, 0.5, 100.0).is_none());
        let far = point.shadow_ray(Vec3::ZERO, Vec3::Y, 20.0, 2.0).unwrap();
        assert_eq!(far.origin.y, 20.0 * SHADOW_BIAS);
        assert_eq!(far.max_distance, 2.0);
        let sun = CameraLight::directional(Vec3::new(0.0, -2.0, 0.0), Vec3::ONE);
        let ray = sun.shadow_ray(Vec3::ZERO, Vec3::Y, 1.0, 7.0).unwrap();
        assert_eq!((ray.direction, ray.max_distance), (Vec3::Y, 7.0));
    }

    #[test]
    fn shading_skips_hidden_shadow_casters_only() {
        let sun = CameraLight::directional(-Vec3::Y, Vec3::splat(0.5));
        let lamp = CameraLight::point(Vec3::new(0.0, 1.0, 0.0), Vec3::splat(0.25)).with_shadows();
        let lights = [sun, lamp];
        let albedo = Vec3::new(1.0, 0.5, 0.0);
        let mut asked = 0;
        let lit = shade(
            Vec3::splat(0.1),
            &lights,
            albedo,
            Vec3::ZERO,
            Vec3::Y,
            1.0,
            10.0,
            |_| {
                asked += 1;
                true
            },
        );
        assert_eq!(asked, 1);
        assert!((lit - albedo * 0.6).abs().max_element() < 1e-12);
        let open = shade(
            Vec3::ZERO,
            &lights,
            albedo,
            Vec3::ZERO,
            Vec3::Y,
            1.0,
            10.0,
            |_| false,
        );
        assert!((open - albedo * 0.75).abs().max_element() < 1e-12);
    }

    #[test]
    fn light_lists_hold_eight_valid_lights() {
        let sun = CameraLight::directional(-Vec3::Y, Vec3::ONE);
        let mut lights = CameraLights::new(&[sun; MAX_CAMERA_LIGHTS]).unwrap();
        assert!(lights.push(sun).is_err());
        assert_eq!(lights.len(), MAX_CAMERA_LIGHTS);
        assert!(!lights.casts_shadows());
        lights.as_mut_slice()[3].cast_shadows = true;
        assert!(lights.casts_shadows());
        assert!(lights.validate().is_ok());
        let bad = [
            CameraLight::directional(Vec3::ZERO, Vec3::ONE),
            CameraLight::point(Vec3::splat(Real::NAN), Vec3::ONE),
            CameraLight::point(Vec3::ZERO, -Vec3::ONE),
            CameraLight::spot(Vec3::ZERO, -Vec3::Y, 0.4, 0.3, Vec3::ONE),
            CameraLight::spot(Vec3::ZERO, -Vec3::Y, 0.1, 1.6, Vec3::ONE),
        ];
        for light in bad {
            assert!(CameraLights::one(light).validate().is_err(), "{light:?}");
        }
        assert_eq!(CameraLights::NONE, CameraLights::new(&[]).unwrap());
    }
}
