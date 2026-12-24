//! Nearest-hit ray casting behind every ray sensor, and its CPU backend on a live rigid scene.

use molla_core::{BodyId, Error, Result};
use molla_geometry::raycast_cpu::CpuRaycaster;
use molla_math::{Real, Vec3};
use molla_sim::runtime::RigidScene;

/// Nearest hit of one ray: distance (infinite for a miss) and body
/// (`BodyId::NONE` for static geometry or a miss).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearestHit {
    pub t: Real,
    pub body: BodyId,
}

impl NearestHit {
    pub const MISS: Self = Self {
        t: Real::INFINITY,
        body: BodyId::NONE,
    };
}

/// Ray casting for the ray sensors.
pub trait RayQuery {
    /// Nearest hits of rays from `origins` along unit `directions` within
    /// `max_distance`, one per ray.
    fn cast(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
    ) -> Result<Vec<NearestHit>>;

    /// Like [`RayQuery::cast`], ignoring every shape of body `exclude`.
    fn cast_excluding(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
        exclude: BodyId,
    ) -> Result<Vec<NearestHit>> {
        if exclude != BodyId::NONE {
            return Err(Error::Build(
                "this ray query cannot exclude a body's shapes".into(),
            ));
        }
        self.cast(origins, directions, max_distance)
    }
}

/// [`RayQuery`] on a live rigid scene on the CPU. Keep `caster` between
/// calls so prepared collider geometry is reused.
pub struct RigidRays<'a> {
    pub scene: &'a RigidScene,
    pub caster: &'a mut CpuRaycaster,
}

impl RigidRays<'_> {
    fn cast_with(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
        exclude: BodyId,
    ) -> Result<Vec<NearestHit>> {
        let scene = self.scene;
        let skip = (exclude != BodyId::NONE)
            .then(|| scene.body_handle(exclude))
            .flatten();
        origins
            .iter()
            .zip(directions)
            .map(|(&origin, &direction)| {
                let hit =
                    self.caster
                        .cast_ray_filtered(scene, origin, direction, max_distance, |id| {
                            skip.is_none()
                                || scene.collider(id).is_none_or(|desc| desc.parent != skip)
                        })?;
                Ok(hit.map_or(NearestHit::MISS, |h| NearestHit {
                    t: h.distance,
                    body: h
                        .body
                        .and_then(|b| scene.body_index(b))
                        .unwrap_or(BodyId::NONE),
                }))
            })
            .collect()
    }
}

impl RayQuery for RigidRays<'_> {
    fn cast(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
    ) -> Result<Vec<NearestHit>> {
        self.cast_with(origins, directions, max_distance, BodyId::NONE)
    }

    fn cast_excluding(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
        exclude: BodyId,
    ) -> Result<Vec<NearestHit>> {
        self.cast_with(origins, directions, max_distance, exclude)
    }
}
