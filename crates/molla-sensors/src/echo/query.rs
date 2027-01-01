//! Surface ray casts behind the echo sensors: nearest hit with shape and
//! normal, plus the body motion that gives each hit its velocity.

use crate::ray_query::{RayFilter, RigidRays, collider_filter};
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

/// Poses, velocities, centres of mass and worlds of every body, read once per sensor update.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BodyMotion {
    pub pose: Vec<Transform>,
    pub velocity: Vec<SpatialVector>,
    pub com: Vec<Vec3>,
    pub world: Vec<i32>,
}

impl BodyMotion {
    /// Host copies of `state` and `model`.
    pub fn from_state(model: &Model, state: &State) -> Result<Self> {
        Ok(Self {
            pose: state.body_q.host()?.to_vec(),
            velocity: state.body_qd.host()?.to_vec(),
            com: model.body_com.host()?.to_vec(),
            world: model.body_world.host()?.to_vec(),
        })
    }

    /// Rays of `mount`'s world that skip `mount` itself; every world for `BodyId::NONE`.
    pub fn mounted(&self, mount: BodyId) -> RayFilter {
        let world = match self.world.get(mount.index()) {
            Some(&w) if mount != BodyId::NONE => w.max(-1),
            _ => -1,
        };
        RayFilter {
            exclude: mount,
            world,
        }
    }

    /// World pose of `body`; the identity for static geometry.
    pub fn body_pose(&self, body: BodyId) -> Transform {
        match self.pose.get(body.index()) {
            Some(pose) if body != BodyId::NONE => *pose,
            _ => Transform::IDENTITY,
        }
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
    /// `max_distance`; ray `i` skips the shapes `filters[i]` rules out.
    fn cast_surfaces(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
        filters: &[RayFilter],
    ) -> Result<Vec<SurfaceHit>>;

    /// Body motion at the instant of the cast.
    fn motion(&self) -> Result<BodyMotion>;

    /// Shapes of the model; hit shape ids at or past it belong to deformable layers.
    fn shape_count(&self) -> usize;
}

fn check_filters(origins: &[Vec3], filters: &[RayFilter]) -> Result<()> {
    if origins.len() == filters.len() {
        Ok(())
    } else {
        Err(molla_core::Error::Build(format!(
            "surface cast: {} rays but {} filters",
            origins.len(),
            filters.len()
        )))
    }
}

impl SurfaceQuery for RigidRays<'_> {
    fn cast_surfaces(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
        filters: &[RayFilter],
    ) -> Result<Vec<SurfaceHit>> {
        check_filters(origins, filters)?;
        let scene = self.scene;
        origins
            .iter()
            .zip(directions)
            .zip(filters)
            .map(|((&origin, &direction), &filter)| {
                let hit = self.caster.cast_ray_filtered(
                    scene,
                    origin,
                    direction,
                    max_distance,
                    collider_filter(scene, filter),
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
        filters: &[RayFilter],
    ) -> Result<Vec<SurfaceHit>> {
        check_filters(origins, filters)?;
        let convert = |h: &crate::raycast::RayHit| SurfaceHit {
            t: h.t,
            shape: h.shape_id,
            body: h.body_id,
            point: h.point,
            normal: h.normal,
        };
        let worlds: Vec<RayFilter> = if filters.iter().all(|f| f.world < 0) {
            Vec::new()
        } else {
            filters
                .iter()
                .map(|f| RayFilter::world(f.world.max(-1)))
                .collect()
        };
        let rays = &mut self.rays;
        let mut hits: Vec<SurfaceHit> = rays
            .raycaster
            .cast_scene_in(
                rays.engine,
                rays.scene,
                rays.state,
                origins,
                directions,
                &worlds,
                max_distance,
            )?
            .iter()
            .map(convert)
            .collect();
        let excluded = |hits: &[SurfaceHit], i: usize| {
            hits[i].is_hit()
                && filters[i].exclude != BodyId::NONE
                && hits[i].body == filters[i].exclude
        };
        if filters.iter().all(|f| f.exclude == BodyId::NONE) {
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
            let again_worlds: Vec<RayFilter> = if worlds.is_empty() {
                Vec::new()
            } else {
                again.iter().map(|&i| worlds[i]).collect()
            };
            let more = rays.raycaster.cast_scene_in(
                rays.engine,
                rays.scene,
                rays.state,
                &starts,
                &dirs,
                &again_worlds,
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
