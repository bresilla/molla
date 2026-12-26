//! The per-mesh BVH keeps the shape-vs-trimesh narrow phase from visiting every triangle: a
//! sphere on a grid with 64 times the triangles costs a few times as much, not 64 times.

use molla_core::BodyId;
use molla_geometry::CollisionPipeline;
use molla_math::{Mat3, SpatialInertia, Transform, Vec3 as V3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder, State, TriMesh};
use std::time::{Duration, Instant};

const CELL: f64 = 0.1;
/// Quads along the sides of the two grids: 64 times as many triangles in the large one.
const SMALL: usize = 4;
const LARGE: usize = 32;
/// Largest allowed cost of the large grid, in costs of the small one.
const MAX_RATIO: f64 = 8.0;

fn sphere_inertia(mass: f64, r: f64) -> Mat3 {
    let i = (2.0 / 5.0) * mass * r * r;
    Mat3::from_diagonal(V3::new(i, i, i))
}

/// `n` by `n` quads, two triangles each, in the plane y = 0.
fn build_grid_mesh(n: usize) -> TriMesh {
    let mut mesh = TriMesh::new();
    for j in 0..=n {
        for i in 0..=n {
            mesh.vertices.push(V3::new(
                (i as f64 - n as f64 * 0.5) * CELL,
                0.0,
                (j as f64 - n as f64 * 0.5) * CELL,
            ));
        }
    }
    let row = (n + 1) as u32;
    for j in 0..n as u32 {
        for i in 0..n as u32 {
            let v00 = j * row + i;
            let v10 = j * row + i + 1;
            let v01 = (j + 1) * row + i;
            let v11 = (j + 1) * row + i + 1;
            mesh.indices.push([v00, v10, v11]);
            mesh.indices.push([v00, v11, v01]);
        }
    }
    mesh
}

/// A sphere touching a grid one cell in from its corner.
struct Scene {
    model: Model,
    state: State,
    contacts: Contacts,
    pipeline: CollisionPipeline,
}

impl Scene {
    fn new(n: usize) -> Self {
        let mesh = build_grid_mesh(n);
        assert_eq!(mesh.indices.len(), 2 * n * n);
        let mut b = ModelBuilder::new();
        let (mass, radius) = (1.0, 0.05);
        let corner = (1.0 - n as f64 * 0.5) * CELL;
        let body = b.add_body(
            BodyParams::new()
                .with_spatial_inertia(SpatialInertia {
                    mass,
                    com: V3::ZERO,
                    inertia: sphere_inertia(mass, radius),
                })
                .with_position(V3::new(corner, radius, corner)),
        );
        b.add_shape_sphere(body, radius, Transform::IDENTITY)
            .unwrap();
        let mesh_id = b.add_mesh(mesh);
        b.add_shape_trimesh(BodyId::NONE, mesh_id, Transform::IDENTITY)
            .unwrap();
        let model = b.build().unwrap();
        let state = model.state().unwrap();
        Self {
            model,
            state,
            contacts: Contacts::with_capacity(64),
            pipeline: CollisionPipeline::new(),
        }
    }

    /// Wall time of `calls` collision passes.
    fn collide(&mut self, calls: usize) -> Duration {
        let start = Instant::now();
        for _ in 0..calls {
            self.contacts.clear();
            self.pipeline
                .collide(&self.model, &self.state, &mut self.contacts)
                .unwrap();
        }
        start.elapsed()
    }
}

/// The two grids take turns, and the quickest turn of each counts, so a busy machine slows both
/// alike.
#[test]
fn bvh_accelerates_sphere_on_grid_mesh() {
    let mut scenes = [SMALL, LARGE].map(Scene::new);
    let mut quickest = [Duration::MAX; 2];
    for _ in 0..200 {
        for (scene, best) in scenes.iter_mut().zip(&mut quickest) {
            *best = scene.collide(5).min(*best);
        }
    }
    let ratio = quickest[1].as_secs_f64() / quickest[0].as_secs_f64();
    eprintln!("5 calls: {quickest:?}, ratio {ratio:.2}");
    for scene in &scenes {
        assert_eq!(scene.pipeline.mesh_bvh_build_count(), 1);
        assert!(scene.contacts.count > 0, "the sphere touches no triangle");
        assert!(
            scene.contacts.count <= 4,
            "expected at most 4 contacts, got {}",
            scene.contacts.count
        );
    }
    assert!(
        ratio < MAX_RATIO,
        "64 times the triangles cost {ratio:.1} times as much"
    );
}
