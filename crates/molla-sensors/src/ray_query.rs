//! Nearest-hit ray casting behind every ray sensor, and its CPU backend on a live rigid scene.
//!
//! Worlds follow the collision rule: a shape belongs to its body's world, static shapes
//! and bodies of world -1 are shared, a ray of world `w` sees world `w` and shared
//! shapes, and a ray of world -1 sees every shape.

use molla_core::{BodyId, Error, Result};
use molla_geometry::raycast_cpu::CpuRaycaster;
use molla_math::{Real, Vec3};
use molla_sim::Model;
use molla_sim::runtime::{ColliderHandle, RigidScene};

/// Largest ray world the GPU kernels carry exactly.
pub const MAX_RAY_WORLD: i32 = (1 << 24) - 2;

/// World of `body`, or -1 for `BodyId::NONE` and bodies outside the model.
pub fn body_world(model: &Model, body: BodyId) -> i32 {
    if body == BodyId::NONE {
        return -1;
    }
    let worlds = model.body_world.host().unwrap_or(&[]);
    worlds.get(body.index()).copied().unwrap_or(-1).max(-1)
}

/// World of `shape`: its body's world, or -1 for static shapes.
pub fn shape_world(model: &Model, shape: usize) -> i32 {
    let bodies = model.shape_body.host().unwrap_or(&[]);
    match bodies.get(shape) {
        Some(&body) if body >= 0 => body_world(model, BodyId(body as u32)),
        _ => -1,
    }
}

/// Whether a ray of `ray_world` sees a shape of `shape_world`.
pub fn world_sees(ray_world: i32, shape_world: i32) -> bool {
    ray_world < 0 || shape_world < 0 || ray_world == shape_world
}

/// Whether a ray of `world` sees `shape` of `model`.
pub fn shape_in_world(model: &Model, shape: usize, world: i32) -> bool {
    world_sees(world, shape_world(model, shape))
}

pub(crate) fn check_ray_worlds(worlds: &[i32], rays: usize) -> Result<()> {
    if !worlds.is_empty() && worlds.len() != rays {
        return Err(Error::Solver("ray worlds: give none or one per ray".into()));
    }
    if worlds.iter().any(|&w| !(-1..=MAX_RAY_WORLD).contains(&w)) {
        return Err(Error::Solver(format!(
            "ray worlds: each must lie in -1..={MAX_RAY_WORLD}"
        )));
    }
    Ok(())
}

/// Ray world as the GPU kernels read it from ray origin `w`: zero means every world.
#[cfg(any(feature = "gpu", test))]
pub(crate) fn world_tag(world: i32) -> f32 {
    (world.max(-1) + 1) as f32
}

/// Shapes a cast skips: every shape of body `exclude`, and shapes outside `world`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RayFilter {
    pub exclude: BodyId,
    pub world: i32,
}

impl Default for RayFilter {
    fn default() -> Self {
        Self::ALL
    }
}

impl RayFilter {
    /// Every shape of every world.
    pub const ALL: Self = Self {
        exclude: BodyId::NONE,
        world: -1,
    };

    pub fn world(world: i32) -> Self {
        Self { world, ..Self::ALL }
    }

    pub fn excluding(body: BodyId) -> Self {
        Self {
            exclude: body,
            ..Self::ALL
        }
    }

    /// Rays of `body`'s world that skip `body` itself, as for a sensor mounted on it.
    pub fn mounted(model: &Model, body: BodyId) -> Self {
        Self {
            exclude: body,
            world: body_world(model, body),
        }
    }

    pub fn is_all(&self) -> bool {
        self.exclude == BodyId::NONE && self.world < 0
    }
}

/// Collider predicate for [`CpuRaycaster::cast_ray_filtered`] on `scene` that applies `filter`.
pub fn collider_filter(
    scene: &RigidScene,
    filter: RayFilter,
) -> impl Fn(ColliderHandle) -> bool + '_ {
    let skip = (filter.exclude != BodyId::NONE)
        .then(|| scene.body_handle(filter.exclude))
        .flatten();
    move |id| {
        let body = skip.is_none() || scene.collider(id).is_none_or(|desc| desc.parent != skip);
        let world = filter.world < 0
            || scene
                .collider_index(id)
                .is_none_or(|shape| shape_in_world(scene.model(), shape.index(), filter.world));
        body && world
    }
}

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
    /// `max_distance`, one per ray, over every shape of every world.
    fn cast(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
    ) -> Result<Vec<NearestHit>>;

    /// Like [`RayQuery::cast`], skipping the shapes `filter` rules out.
    fn cast_filtered(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
        filter: RayFilter,
    ) -> Result<Vec<NearestHit>> {
        if !filter.is_all() {
            return Err(Error::Build(
                "this ray query cannot filter by body or world".into(),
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

impl RayQuery for RigidRays<'_> {
    fn cast(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
    ) -> Result<Vec<NearestHit>> {
        self.cast_filtered(origins, directions, max_distance, RayFilter::ALL)
    }

    fn cast_filtered(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
        filter: RayFilter,
    ) -> Result<Vec<NearestHit>> {
        let scene = self.scene;
        let include = collider_filter(scene, filter);
        origins
            .iter()
            .zip(directions)
            .map(|(&origin, &direction)| {
                let hit = self.caster.cast_ray_filtered(
                    scene,
                    origin,
                    direction,
                    max_distance,
                    &include,
                )?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use molla_core::WorldId;
    use molla_math::Transform;
    use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc, ColliderGeometry};
    use molla_sim::{BodyParams, ModelBuilder};

    #[test]
    fn shapes_take_their_body_world_and_static_or_world_minus_one_shapes_are_shared() {
        let mut b = ModelBuilder::new();
        let a = b.add_body(BodyParams::new().with_world(WorldId(0)));
        let c = b.add_body(BodyParams::new().with_world(WorldId(3)));
        let shared = b.add_body(BodyParams::new().with_world(WorldId(1)));
        for body in [a, c, shared, BodyId::NONE] {
            b.add_shape_sphere(body, 0.1, Transform::IDENTITY).unwrap();
        }
        let mut model = b.build().unwrap();
        model.body_world.host_mut().unwrap()[shared.index()] = -1;
        assert_eq!(body_world(&model, a), 0);
        assert_eq!(body_world(&model, c), 3);
        assert_eq!(body_world(&model, BodyId::NONE), -1);
        assert_eq!(body_world(&model, BodyId(99)), -1);
        assert_eq!(
            (0..5).map(|s| shape_world(&model, s)).collect::<Vec<_>>(),
            [0, 3, -1, -1, -1]
        );
        for (ray, expect) in [
            (-1, [true; 4]),
            (0, [true, false, true, true]),
            (3, [false, true, true, true]),
            (7, [false, false, true, true]),
        ] {
            let seen: Vec<bool> = (0..4).map(|s| shape_in_world(&model, s, ray)).collect();
            assert_eq!(seen, expect, "ray world {ray}");
        }
        assert!(world_sees(2, -1) && world_sees(-1, 2) && !world_sees(2, 1));
        let mounted = RayFilter::mounted(&model, c);
        assert_eq!((mounted.exclude, mounted.world), (c, 3));
        assert!(RayFilter::default().is_all() && !RayFilter::world(0).is_all());
        assert!(!RayFilter::excluding(a).is_all());
    }

    #[test]
    fn ray_world_lists_and_tags_follow_the_kernel_convention() {
        assert!(check_ray_worlds(&[], 5).is_ok());
        assert!(check_ray_worlds(&[-1, 0, MAX_RAY_WORLD], 3).is_ok());
        assert!(check_ray_worlds(&[0, 0], 3).is_err());
        assert!(check_ray_worlds(&[-2], 1).is_err());
        assert!(check_ray_worlds(&[MAX_RAY_WORLD + 1], 1).is_err());
        assert_eq!(world_tag(-1), 0.0);
        assert_eq!(world_tag(0), 1.0);
        let top = world_tag(MAX_RAY_WORLD);
        assert_eq!(top as i32 - 1, MAX_RAY_WORLD);
        assert_eq!(top, (MAX_RAY_WORLD + 1) as f32);
    }

    struct Unfiltered;

    impl RayQuery for Unfiltered {
        fn cast(&mut self, origins: &[Vec3], _: &[Vec3], _: Real) -> Result<Vec<NearestHit>> {
            Ok(vec![NearestHit::MISS; origins.len()])
        }
    }

    #[test]
    fn rigid_rays_skip_other_worlds_and_the_excluded_body() {
        let mut scene = RigidScene::new().unwrap();
        let body = scene
            .insert_body(BodyDesc {
                kind: BodyKind::Fixed,
                params: BodyParams::new().with_pose(Transform::from_translation(Vec3::X * 2.0)),
                ..Default::default()
            })
            .unwrap();
        let mut cube = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::splat(0.5),
        });
        cube.parent = Some(body);
        scene.insert_collider(cube).unwrap();
        let mut wall = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::new(0.1, 2.0, 2.0),
        });
        wall.pose = Transform::from_translation(Vec3::X * 4.0);
        scene.insert_collider(wall).unwrap();
        let index = scene.body_index(body).unwrap();
        let mut caster = CpuRaycaster::default();
        let mut rays = RigidRays {
            scene: &scene,
            caster: &mut caster,
        };
        let model = scene.model();
        let cases = [
            (RayFilter::ALL, 1.5, index),
            (RayFilter::world(0), 1.5, index),
            (RayFilter::world(1), 3.9, BodyId::NONE),
            (RayFilter::excluding(index), 3.9, BodyId::NONE),
            (RayFilter::mounted(model, index), 3.9, BodyId::NONE),
        ];
        for (filter, t, hit) in cases {
            let out = rays
                .cast_filtered(&[Vec3::ZERO], &[Vec3::X], 10.0, filter)
                .unwrap();
            assert!((out[0].t - t).abs() < 1e-9, "{filter:?}: {}", out[0].t);
            assert_eq!(out[0].body, hit, "{filter:?}");
        }
        let mut plain = Unfiltered;
        assert!(
            plain
                .cast_filtered(&[Vec3::ZERO], &[Vec3::X], 1.0, RayFilter::ALL)
                .is_ok()
        );
        assert!(
            plain
                .cast_filtered(&[Vec3::ZERO], &[Vec3::X], 1.0, RayFilter::world(0))
                .is_err()
        );
    }
}
