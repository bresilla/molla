//! Surface ray casts behind the echo sensors: nearest hit with shape and
//! normal, plus the body motion that gives each hit its velocity.

use crate::ray_query::RigidRays;
use molla_core::{BodyId, Result};
use molla_math::{Real, SpatialVector, Transform, Vec3};
use molla_sim::{Model, State};

/// Nearest surface along one ray; `t` is infinite and `shape` is `None` for a miss.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceHit {
    pub t: Real,
    pub shape: Option<u32>,
    pub body: BodyId,
    pub point: Vec3,
    pub normal: Vec3,
}

impl SurfaceHit {
    pub const MISS: Self = Self {
        t: Real::INFINITY,
        shape: None,
        body: BodyId::NONE,
        point: Vec3::ZERO,
        normal: Vec3::Z,
    };

    pub fn is_hit(&self) -> bool {
        self.shape.is_some() && self.t.is_finite()
    }
}

/// Poses, velocities and centres of mass of every body, read once per sensor update.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BodyMotion {
    pub pose: Vec<Transform>,
    pub velocity: Vec<SpatialVector>,
    pub com: Vec<Vec3>,
}

impl BodyMotion {
    /// Host copies of `state` and `model`.
    pub fn from_state(model: &Model, state: &State) -> Result<Self> {
        Ok(Self {
            pose: state.body_q.host()?.to_vec(),
            velocity: state.body_qd.host()?.to_vec(),
            com: model.body_com.host()?.to_vec(),
        })
    }

    /// World velocity of the material point of `body` at world `at`; zero for static geometry.
    pub fn point_velocity(&self, body: BodyId, at: Vec3) -> Vec3 {
        let i = body.index();
        match (self.pose.get(i), self.velocity.get(i), self.com.get(i)) {
            (Some(q), Some(qd), Some(c)) if body != BodyId::NONE => {
                qd.linear + qd.angular.cross(at - q.transform_point(*c))
            }
            _ => Vec3::ZERO,
        }
    }
}

/// Nearest-surface casts for the echo sensors.
pub trait SurfaceQuery {
    /// Nearest surfaces along unit `directions` from `origins` within
    /// `max_distance`; ray `i` skips every shape of body `excludes[i]`.
    fn cast_surfaces(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
        excludes: &[BodyId],
    ) -> Result<Vec<SurfaceHit>>;

    /// Body motion at the instant of the cast.
    fn motion(&self) -> Result<BodyMotion>;

    /// Shapes of the model; hit shape ids at or past it belong to deformable layers.
    fn shape_count(&self) -> usize;
}

fn check_excludes(origins: &[Vec3], excludes: &[BodyId]) -> Result<()> {
    if origins.len() == excludes.len() {
        Ok(())
    } else {
        Err(molla_core::Error::Build(format!(
            "surface cast: {} rays but {} excluded bodies",
            origins.len(),
            excludes.len()
        )))
    }
}

impl SurfaceQuery for RigidRays<'_> {
    fn cast_surfaces(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
        excludes: &[BodyId],
    ) -> Result<Vec<SurfaceHit>> {
        check_excludes(origins, excludes)?;
        let scene = self.scene;
        origins
            .iter()
            .zip(directions)
            .zip(excludes)
            .map(|((&origin, &direction), &exclude)| {
                let skip = (exclude != BodyId::NONE)
                    .then(|| scene.body_handle(exclude))
                    .flatten();
                let hit = self.caster.cast_ray_filtered(
                    scene,
                    origin,
                    direction,
                    max_distance,
                    |id| {
                        skip.is_none() || scene.collider(id).is_none_or(|desc| desc.parent != skip)
                    },
                )?;
                Ok(hit.map_or(SurfaceHit::MISS, |h| SurfaceHit {
                    t: h.distance,
                    shape: scene.collider_index(h.collider).map(|s| s.0),
                    body: h
                        .body
                        .and_then(|b| scene.body_index(b))
                        .unwrap_or(BodyId::NONE),
                    point: h.point,
                    normal: h.normal,
                }))
            })
            .collect()
    }

    fn motion(&self) -> Result<BodyMotion> {
        BodyMotion::from_state(self.scene.model(), self.scene.state())
    }

    fn shape_count(&self) -> usize {
        self.scene.model().shape_count
    }
}

/// GPU casts on a [`SensorScene`](crate::SensorScene), with body motion read
/// from the source `model` (the sensor scene keeps only shapes).
#[cfg(feature = "gpu")]
pub struct SceneSurfaces<'a> {
    pub rays: crate::ray_sensors::SceneRays<'a>,
    pub model: &'a Model,
}

#[cfg(feature = "gpu")]
impl SurfaceQuery for SceneSurfaces<'_> {
    fn cast_surfaces(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
        excludes: &[BodyId],
    ) -> Result<Vec<SurfaceHit>> {
        check_excludes(origins, excludes)?;
        let convert = |h: &crate::raycast::RayHit| SurfaceHit {
            t: h.t,
            shape: h.shape_id,
            body: h.body_id,
            point: h.point,
            normal: h.normal,
        };
        let rays = &mut self.rays;
        let mut hits: Vec<SurfaceHit> = rays
            .raycaster
            .cast_scene(
                rays.engine,
                rays.scene,
                rays.state,
                origins,
                directions,
                max_distance,
            )?
            .iter()
            .map(convert)
            .collect();
        let excluded =
            |hits: &[SurfaceHit], i: usize| hits[i].is_hit() && hits[i].body == excludes[i];
        if excludes.iter().all(|&b| b == BodyId::NONE) {
            return Ok(hits);
        }
        for _ in 0..4 {
            let again: Vec<usize> = (0..hits.len()).filter(|&i| excluded(&hits, i)).collect();
            if again.is_empty() {
                break;
            }
            let offsets: Vec<Real> = again
                .iter()
                .map(|&i| hits[i].t + 1e-4 * hits[i].t.max(1.0))
                .collect();
            let starts: Vec<Vec3> = again
                .iter()
                .zip(&offsets)
                .map(|(&i, &t)| origins[i] + directions[i] * t)
                .collect();
            let dirs: Vec<Vec3> = again.iter().map(|&i| directions[i]).collect();
            let more = rays.raycaster.cast_scene(
                rays.engine,
                rays.scene,
                rays.state,
                &starts,
                &dirs,
                max_distance,
            )?;
            for ((&i, h), &offset) in again.iter().zip(&more).zip(&offsets) {
                let mut hit = convert(h);
                hit.t += offset;
                if hit.t > max_distance {
                    hit = SurfaceHit::MISS;
                }
                hits[i] = hit;
            }
        }
        for i in 0..hits.len() {
            if excluded(&hits, i) {
                hits[i] = SurfaceHit::MISS;
            }
        }
        Ok(hits)
    }

    fn motion(&self) -> Result<BodyMotion> {
        BodyMotion::from_state(self.model, self.rays.state)
    }

    fn shape_count(&self) -> usize {
        self.model.shape_count
    }
}
