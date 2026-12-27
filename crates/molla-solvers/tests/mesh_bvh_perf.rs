//! Verifies the per-mesh BVH actually accelerates shape-vs-trimesh
//! narrow phase. Builds a 1024-triangle grid mesh and a sphere
//! sitting near one corner; with BVH on, the contact search visits
//! only a few triangles. Without BVH (legacy meshes have no nodes)
//! it would visit all 1024.
//!
//! Asserts that the processor time of contact generation is well under what
//! the old O(N) iteration would cost — modest budget, just enough
//! to catch regressions.

use molla_core::BodyId;
use molla_geometry::CollisionPipeline;
use molla_math::{Mat3, SpatialInertia, Transform, Vec3 as V3};
use molla_sim::{BodyParams, Contacts, ModelBuilder, TriMesh};

/// Processor time of this process over all its threads (s).
fn cpu_seconds() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime only writes the timespec behind this valid pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) };
    t.tv_sec as f64 + 1e-9 * t.tv_nsec as f64
}

fn sphere_inertia(mass: f64, r: f64) -> Mat3 {
    let i = (2.0 / 5.0) * mass * r * r;
    Mat3::from_diagonal(V3::new(i, i, i))
}

fn build_grid_mesh(n: usize) -> TriMesh {
    // n×n quads = 2·n² triangles, all in the y=0 plane.
    let mut mesh = TriMesh::new();
    for j in 0..=n {
        for i in 0..=n {
            mesh.vertices.push(V3::new(
                (i as f64 - n as f64 * 0.5) * 0.1,
                0.0,
                (j as f64 - n as f64 * 0.5) * 0.1,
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

#[test]
fn bvh_accelerates_sphere_on_grid_mesh() {
    let n = 32; // 32×32 quads = 2048 triangles
    let mesh = build_grid_mesh(n);
    assert_eq!(mesh.indices.len(), 2 * n * n);

    let mut b = ModelBuilder::new();
    let mass = 1.0_f64;
    let radius = 0.05_f64;
    let inertia = sphere_inertia(mass, radius);
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia {
                mass,
                com: V3::ZERO,
                inertia,
            })
            // Place the sphere near one corner so it overlaps few triangles.
            .with_position(V3::new(-1.5, radius, -1.5)),
    );
    let _ = b
        .add_shape_sphere(body, radius, Transform::IDENTITY)
        .unwrap();
    let mesh_id = b.add_mesh(mesh);
    b.add_shape_trimesh(BodyId::NONE, mesh_id, Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();

    let state = model.state().unwrap();
    let mut contacts = Contacts::with_capacity(64);
    let mut pipeline = CollisionPipeline::new();

    // Time 1000 collide() calls.
    let t0 = cpu_seconds();
    let iters = 1000;
    for _ in 0..iters {
        contacts.clear();
        pipeline.collide(&model, &state, &mut contacts).unwrap();
    }
    let dt_us = (cpu_seconds() - t0) * 1e6 / iters as f64;
    assert_eq!(pipeline.mesh_bvh_build_count(), 1);
    eprintln!(
        "32x32 mesh + 1 sphere narrow-phase: {dt_us:.1} µs of processor time / call ({} contacts)",
        contacts.count
    );
    // Sanity: each call should produce at most a small handful of
    // contacts — the sphere only touches 1-2 triangles.
    assert!(
        contacts.count <= 4,
        "expected ≤4 contacts, got {}",
        contacts.count
    );
    // Processor time per call with the tree in use; unoptimised builds get a wide budget that
    // still catches a search of every triangle.
    let budget_us = if cfg!(debug_assertions) {
        20_000.0
    } else {
        200.0
    };
    assert!(
        dt_us < budget_us,
        "narrow phase too slow ({dt_us:.1} µs of processor time > {budget_us} µs); BVH may not be wired in"
    );
}
