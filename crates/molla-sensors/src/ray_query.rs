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

/// Largest body index GPU rays can exclude exactly.
pub const MAX_RAY_EXCLUDE: u32 = (1 << 24) - 2;

/// Excluded body as the GPU kernels read it from ray direction `w`: zero excludes none.
#[cfg(any(feature = "gpu", test))]
pub(crate) fn exclude_tag(body: BodyId) -> f32 {
    if body == BodyId::NONE {
        0.0
    } else {
        (body.0 + 1) as f32
    }
}

/// Empty filters or one per ray, with worlds and excluded bodies the kernels carry exactly.
pub(crate) fn check_ray_filters(filters: &[RayFilter], rays: usize) -> Result<()> {
    if !filters.is_empty() && filters.len() != rays {
        return Err(Error::Solver(
            "ray filters: give none or one per ray".into(),
        ));
    }
    for filter in filters {
        check_ray_worlds(&[filter.world], 1)?;
        if filter.exclude != BodyId::NONE && filter.exclude.0 > MAX_RAY_EXCLUDE {
            return Err(Error::Solver(format!(
                "ray filters: excluded body must lie in 0..={MAX_RAY_EXCLUDE}"
            )));
        }
    }
    Ok(())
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

    /// Like [`RayQuery::cast_filtered`] with one filter per ray; by default rays
    /// sharing a filter are cast together.
    fn cast_each(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
        filters: &[RayFilter],
    ) -> Result<Vec<NearestHit>> {
        check_filters(origins, directions, filters)?;
        let mut groups: Vec<(RayFilter, Vec<usize>)> = Vec::new();
        for (ray, &filter) in filters.iter().enumerate() {
            match groups.iter_mut().find(|(f, _)| *f == filter) {
                Some((_, rays)) => rays.push(ray),
                None => groups.push((filter, vec![ray])),
            }
        }
        let mut out = vec![NearestHit::MISS; origins.len()];
        for (filter, rays) in groups {
            let o: Vec<Vec3> = rays.iter().map(|&i| origins[i]).collect();
            let d: Vec<Vec3> = rays.iter().map(|&i| directions[i]).collect();
            let hits = self.cast_filtered(&o, &d, max_distance, filter)?;
            for (&ray, hit) in rays.iter().zip(hits) {
                out[ray] = hit;
            }
        }
        Ok(out)
    }

    /// World of model body `body` in the queried scene; -1 for shared bodies or a
    /// query that does not track worlds.
    fn body_world(&self, body: BodyId) -> i32 {
        let _ = body;
        -1
    }
}

pub(crate) fn check_filters(
    origins: &[Vec3],
    directions: &[Vec3],
    filters: &[RayFilter],
) -> Result<()> {
    if directions.len() != origins.len() || filters.len() != origins.len() {
        return Err(Error::Build(
            "ray query: one direction and one filter per ray".into(),
        ));
    }
    Ok(())
}

/// Filter of a sensor on `mount`: rays of `world`, or of the mount's world when `None`.
pub(crate) fn sensor_filter(query: &dyn RayQuery, mount: BodyId, world: Option<i32>) -> RayFilter {
    RayFilter::world(world.unwrap_or_else(|| query.body_world(mount)))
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
        let include = collider_filter(self.scene, filter);
        origins
            .iter()
            .zip(directions)
            .map(|(&origin, &direction)| self.nearest(origin, direction, max_distance, &include))
            .collect()
    }

    fn cast_each(
        &mut self,
        origins: &[Vec3],
        directions: &[Vec3],
        max_distance: Real,
        filters: &[RayFilter],
    ) -> Result<Vec<NearestHit>> {
        check_filters(origins, directions, filters)?;
        (0..origins.len())
            .map(|i| {
                let include = collider_filter(self.scene, filters[i]);
                self.nearest(origins[i], directions[i], max_distance, &include)
            })
            .collect()
    }

    fn body_world(&self, body: BodyId) -> i32 {
        body_world(self.scene.model(), body)
    }
}

impl RigidRays<'_> {
    fn nearest(
        &mut self,
        origin: Vec3,
        direction: Vec3,
        max_distance: Real,
        include: &impl Fn(ColliderHandle) -> bool,
    ) -> Result<NearestHit> {
        let scene = self.scene;
        let hit = self
            .caster
            .cast_ray_filtered(scene, origin, direction, max_distance, include)?;
        Ok(hit.map_or(NearestHit::MISS, |h| NearestHit {
            t: h.distance,
            body: h
                .body
                .and_then(|b| scene.body_index(b))
                .unwrap_or(BodyId::NONE),
        }))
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

    #[test]
    fn ray_filters_tag_the_excluded_body_in_direction_w() {
        let body = BodyId(MAX_RAY_EXCLUDE);
        assert!(check_ray_filters(&[], 4).is_ok());
        assert!(check_ray_filters(&[RayFilter::excluding(body), RayFilter::ALL], 2).is_ok());
        assert!(check_ray_filters(&[RayFilter::ALL], 2).is_err());
        assert!(
            check_ray_filters(&[RayFilter::excluding(BodyId(MAX_RAY_EXCLUDE + 1))], 1).is_err()
        );
        assert!(check_ray_filters(&[RayFilter::world(-2)], 1).is_err());
        assert_eq!(exclude_tag(BodyId::NONE), 0.0);
        assert_eq!(exclude_tag(BodyId(0)), 1.0);
        assert_eq!(exclude_tag(body) as u32 - 1, MAX_RAY_EXCLUDE);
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
        let filters: Vec<RayFilter> = cases.iter().map(|c| c.0).collect();
        let each = rays
            .cast_each(&[Vec3::ZERO; 5], &[Vec3::X; 5], 10.0, &filters)
            .unwrap();
        for ((filter, t, hit), out) in cases.iter().zip(&each) {
            assert!((out.t - t).abs() < 1e-9 && out.body == *hit, "{filter:?}");
        }
        assert_eq!(
            (rays.body_world(index), rays.body_world(BodyId::NONE)),
            (0, -1)
        );
        assert!(
            rays.cast_each(&[Vec3::ZERO; 5], &[Vec3::X; 5], 10.0, &filters[..4])
                .is_err()
        );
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
        assert_eq!(plain.body_world(index), -1);
    }

    /// Hits at `world + 10` metres for the world each cast is filtered by.
    struct ByWorld {
        casts: Vec<(RayFilter, usize)>,
    }

    impl RayQuery for ByWorld {
        fn cast(&mut self, origins: &[Vec3], d: &[Vec3], t: Real) -> Result<Vec<NearestHit>> {
            self.cast_filtered(origins, d, t, RayFilter::ALL)
        }

        fn cast_filtered(
            &mut self,
            origins: &[Vec3],
            _: &[Vec3],
            _: Real,
            filter: RayFilter,
        ) -> Result<Vec<NearestHit>> {
            self.casts.push((filter, origins.len()));
            let hit = NearestHit {
                t: filter.world as Real + 10.0,
                body: filter.exclude,
            };
            Ok(vec![hit; origins.len()])
        }
    }

    #[test]
    fn cast_each_groups_rays_by_filter_and_scatters_hits_back() {
        let filters = [
            RayFilter::world(2),
            RayFilter::ALL,
            RayFilter::world(2),
            RayFilter::excluding(BodyId(3)),
            RayFilter::ALL,
            RayFilter::world(0),
        ];
        let mut query = ByWorld { casts: Vec::new() };
        let hits = query
            .cast_each(&[Vec3::ZERO; 6], &[Vec3::X; 6], 5.0, &filters)
            .unwrap();
        for (hit, filter) in hits.iter().zip(&filters) {
            assert_eq!(hit.t, filter.world as Real + 10.0);
            assert_eq!(hit.body, filter.exclude);
        }
        assert_eq!(
            query.casts,
            [
                (RayFilter::world(2), 2),
                (RayFilter::ALL, 2),
                (RayFilter::excluding(BodyId(3)), 1),
                (RayFilter::world(0), 1),
            ]
        );
        assert!(
            query
                .cast_each(&[Vec3::ZERO; 2], &[Vec3::X], 5.0, &filters[..2])
                .is_err()
        );
        let unmounted = sensor_filter(&query, BodyId(1), None);
        assert_eq!(unmounted, RayFilter::ALL);
        assert_eq!(
            sensor_filter(&query, BodyId(1), Some(4)),
            RayFilter::world(4)
        );
    }
}
