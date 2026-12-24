//! Stage 33.1 — Edge-Edge (EE) cross-mesh soft contact integration tests.
//!
//! VT alone misses cloth folds passing sideways through a tet block:
//! every cloth vertex can stay outside the tet's volume even though
//! the cloth's own edges cross the tet's faces. Stage 33.1 adds the
//! EE narrow-phase to catch the case. These tests pin down (i) the
//! edge-extraction count for a unit-cube tet mesh, (ii) the no-op
//! behaviour when meshes are far apart, (iii) the refusal of a start
//! whose edges already cross triangles, and (iv) a fast crosswise
//! edge-edge approach stopped in the solve.

use molla_core::WorldId;
use molla_geometry::SoftBvh;
use molla_math::{Real, Vec3};
use molla_sim::{ModelBuilder, TetMaterial, compute_surface_edges, compute_tet_surface_triangles};
use molla_solvers::{EeContact, SoftContact, gather_ee_contacts, gather_soft_contacts};

/// Six-tet decomposition of a unit cube — same convention as
/// `tests/soft_vt_contact.rs`. Vertex order:
///   0 = (0,0,0), 1 = (1,0,0), 2 = (0,1,0), 3 = (1,1,0),
///   4 = (0,0,1), 5 = (1,0,1), 6 = (0,1,1), 7 = (1,1,1).
fn cube_to_six_tets(c: [u32; 8]) -> [[u32; 4]; 6] {
    [
        [c[0], c[1], c[3], c[7]],
        [c[0], c[3], c[2], c[7]],
        [c[0], c[2], c[6], c[7]],
        [c[0], c[6], c[4], c[7]],
        [c[0], c[4], c[5], c[7]],
        [c[0], c[5], c[1], c[7]],
    ]
}

/// A 6-tet unit cube has 12 boundary tris (2 per cube face × 6
/// faces). The unique undirected edges of those 12 tris cover the
/// 12 cube edges + 6 face diagonals (one per face) = **18 edges**.
/// This test pins that count down so the EE narrow-phase has a
/// stable per-surface edge slice to walk.
#[test]
fn surface_edge_extraction_unit_cube() {
    let tets = cube_to_six_tets([0, 1, 2, 3, 4, 5, 6, 7]);
    let bnd = compute_tet_surface_triangles(&tets);
    assert_eq!(
        bnd.len(),
        12,
        "expected 12 boundary tris, got {}",
        bnd.len()
    );
    let edges = compute_surface_edges(&bnd);
    assert_eq!(
        edges.len(),
        18,
        "expected 18 unique surface edges (12 cube + 6 face diagonals), got {}",
        edges.len()
    );
    // Every edge must reference verts in [0, 8).
    for e in &edges {
        assert!(e[0] < 8 && e[1] < 8, "edge {e:?} out of cube range");
        assert!(e[0] < e[1], "edge {e:?} not stored as [min, max]");
    }
}

/// Two non-touching meshes 10 m apart on Y → `gather_ee_contacts`
/// returns empty. Smoke test for the BVH segment query culling and
/// the per-surface edge filter; should run in microseconds.
#[test]
fn ee_zero_when_no_overlap() {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.0);
    let _ = b.add_cloth_grid(
        Vec3::new(-0.5, 0.0, -0.5),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        4,
        4,
        0.05,
        0.02,
        1.0e-4,
        0.5,
        WorldId(0),
    );
    let _ = b.add_cloth_grid(
        Vec3::new(-0.5, 10.0, -0.5),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        4,
        4,
        0.05,
        0.02,
        1.0e-4,
        0.5,
        WorldId(0),
    );
    let model = b.build().unwrap();
    let state = model.state().unwrap();
    let bvh = SoftBvh::build(&model, &state);
    let contacts: Vec<EeContact> = gather_ee_contacts(&model, &state, &bvh, 0.05);
    assert_eq!(
        contacts.len(),
        0,
        "expected 0 EE contacts at 10 m separation, got {}",
        contacts.len()
    );
}

/// A pinned unit tet cube centred at the origin and a cloth strip at height `y` whose two long
/// edges run along x from -1.5 to 1.5 at z = ±0.3; returns the builder and the strip's first
/// particle.
fn strip_across_block(y: Real) -> (ModelBuilder, u32) {
    let mut b = ModelBuilder::new();
    let mut corners = [0u32; 8];
    for (i, id) in corners.iter_mut().enumerate() {
        let p = Vec3::new(
            (i & 1) as Real,
            ((i >> 1) & 1) as Real,
            ((i >> 2) & 1) as Real,
        );
        *id = b.add_particle(p - Vec3::splat(0.5), 0.0, 0.02, WorldId(0));
    }
    let tets = cube_to_six_tets(corners);
    let mat = vec![TetMaterial::neo_hookean(2.0e5, 0.3).unwrap()];
    b.add_tet_mesh_per_material(&tets, &mat, &[0; 6], None)
        .expect("tet block");
    let (first, _, _) = b.add_cloth_grid(
        Vec3::new(-1.5, y, -0.3),
        Vec3::new(3.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.6),
        2,
        2,
        0.05,
        0.02,
        1.0e-5,
        0.05,
        WorldId(0),
    );
    (b, first)
}

/// A strip threaded through the block at mid-height is refused at build, naming an edge of one
/// and a triangle of the other that it passes through; the same strip 0.1 m above the block
/// builds.
#[test]
fn strip_threaded_through_a_block_is_refused() {
    let (b, first) = strip_across_block(0.0);
    let err = b
        .build()
        .expect_err("a threaded start must not build")
        .to_string();
    eprintln!("{err}");
    let ids: Vec<u32> = err
        .split(|c: char| !c.is_ascii_digit())
        .filter_map(|w| w.parse().ok())
        .collect();
    let [_, a, b_end, _, c0, c1, c2] = ids[..] else {
        panic!("unexpected message: {err}");
    };
    let at = |p: u32| {
        if p < first {
            Vec3::new(
                Real::from(p & 1),
                Real::from((p >> 1) & 1),
                Real::from(p >> 2),
            ) - 0.5
        } else {
            let k = p - first;
            Vec3::new(
                -1.5 + 3.0 * Real::from(k % 2),
                0.0,
                -0.3 + 0.6 * Real::from(k / 2),
            )
        }
    };
    let on_strip = |p: u32| p >= first;
    assert!(on_strip(a) == on_strip(b_end), "{err}");
    assert!(
        [c0, c1, c2].iter().all(|&c| on_strip(c) != on_strip(a)),
        "{err}"
    );
    let (p0, p1, [t0, t1, t2]) = (at(a), at(b_end), [c0, c1, c2].map(at));
    let normal = (t1 - t0).cross(t2 - t0);
    let (h0, h1) = (normal.dot(p0 - t0), normal.dot(p1 - t0));
    assert!(
        h0 * h1 < 0.0,
        "edge does not span the triangle's plane: {err}"
    );
    let hit = p0 + (p1 - p0) * (h0 / (h0 - h1));
    let inside = [(t0, t1), (t1, t2), (t2, t0)]
        .iter()
        .all(|&(u, w)| (w - u).cross(hit - u).dot(normal) >= 0.0);
    assert!(inside, "edge passes beside the triangle: {err}");
    assert!(strip_across_block(0.6).0.build().is_ok());
}

/// A 2 m pinned strip along x at y = 0, 1 cm wide, and 0.9 m below it a free strip along z,
/// 1 cm wide, tied by tension-only springs of 500 N/m and rest length 0.5 m to anchors 1.2 m
/// above the pinned one. Only the strips' long edges can meet: neither strip's vertices lie
/// over the other strip. Returns the model and the free strip's first particle.
fn crosswise_strips() -> (molla_sim::Model, u32) {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let (fixed, _, _) = b.add_cloth_grid(
        Vec3::new(-1.0, 0.0, -0.005),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.01),
        2,
        2,
        0.01,
        0.002,
        1.0e-6,
        0.05,
        WorldId(0),
    );
    for i in 0..4 {
        b.pin_particle(fixed + i);
    }
    let (free, _, _) = b.add_cloth_grid(
        Vec3::new(-0.005, -0.9, -1.0),
        Vec3::new(0.01, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 2.0),
        2,
        2,
        0.01,
        0.002,
        1.0e-6,
        0.05,
        WorldId(0),
    );
    for i in 0..4 {
        let at = Vec3::new(
            -0.005 + 0.01 * Real::from(i % 2),
            1.2,
            -1.0 + 2.0 * Real::from(i / 2),
        );
        let anchor = b.add_particle(at, 0.0, 0.002, WorldId(0));
        b.add_tension_element(free + i, anchor, 0.5, 500.0).unwrap();
    }
    (b.build().unwrap(), free)
}

/// Unbounded, the springs snap the free strip from rest 1.5 m up in one step of dt 1/60, about
/// 100 m/s, from outside every pair through the pinned strip. At 8 and 32 iterations and dt 1/60
/// and 1/240, each long edge of the free strip stays below each long edge of the pinned strip
/// where they cross.
#[test]
fn snapped_strip_stops_at_a_crosswise_strip() {
    use molla_sim::Contacts;
    use molla_solvers::{Solver, VbdSolver};
    for dt in [1.0 / 60.0, 1.0 / 240.0] {
        for iterations in [8, 32] {
            let (model, free) = crosswise_strips();
            let mut solver = VbdSolver::new_cpu()
                .with_iterations(iterations)
                .with_contact_stiffness(1.0e5)
                .with_vt_contact_margin(0.01);
            let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
            let (control, contacts) = (model.control(), Contacts::with_capacity(8));
            let mut highest = Real::NEG_INFINITY;
            for _ in 0..(1.0 / dt) as usize {
                Solver::step(&mut solver, &model, &a, &control, &contacts, dt, &mut b).unwrap();
                std::mem::swap(&mut a, &mut b);
                let q = a.particle_q.host().unwrap();
                for side in 0..2 {
                    let (p0, p1) = (q[(free + side) as usize], q[(free + 2 + side) as usize]);
                    for z in [-0.005, 0.005] {
                        let t = (z - p0.z) / (p1.z - p0.z);
                        highest = highest.max(p0.y + (p1.y - p0.y) * t);
                    }
                }
            }
            eprintln!("dt {dt:.5}, {iterations} iterations: highest crossing {highest:.6} m");
            assert!(
                highest < 0.0,
                "strip passed to y = {highest} at dt {dt}, {iterations} iterations"
            );
        }
    }
}

/// EE narrow-phase smoke test: two cloth grids stacked one above the
/// other, with the upper grid rotated 90° in the XZ plane. The
/// cross-grid edges are now perpendicular at every overlap, so the
/// segment-segment narrow-phase emits one `EeContact` per
/// (lower-edge, upper-edge) candidate that lies inside the other
/// grid's footprint (skipping the parallel-edge skip path).
///
/// Verifies (i) at least one EE contact fires, and (ii) every
/// emitted contact has unit-length normal + barycentrics in `[0, 1]`.
#[test]
fn ee_contacts_emit_for_close_meshes() {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.0);
    // Lower grid: aligned with X / Z axes, occupies (0..0.4) × y=0 × (0..0.4).
    let _ = b.add_cloth_grid(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.4, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.4),
        5,
        5,
        0.05,
        0.02,
        1.0e-4,
        0.5,
        WorldId(0),
    );
    // Upper grid: rotated 45° in the XZ plane. The new `u` and `v`
    // axes (sqrt(2)/2 along X+Z and -X+Z) are at 45° to the lower
    // grid's axes — so cross-grid edge pairs are NOT parallel and
    // survive the segment-segment skip.
    let s: Real = (0.5 as Real).sqrt() * 0.4;
    let _ = b.add_cloth_grid(
        Vec3::new(0.2 - s * 0.5 - s * 0.5, 0.01, 0.2 + s * 0.5 - s * 0.5),
        Vec3::new(s, 0.0, -s),
        Vec3::new(s, 0.0, s),
        5,
        5,
        0.05,
        0.02,
        1.0e-4,
        0.5,
        WorldId(0),
    );
    let model = b.build().unwrap();
    let state = model.state().unwrap();
    let bvh = SoftBvh::build(&model, &state);
    let contacts: Vec<SoftContact> = gather_soft_contacts(&model, &state, &bvh, 0.05);
    let n_ee = contacts
        .iter()
        .filter(|c| matches!(c, SoftContact::Ee(_)))
        .count();
    assert!(
        n_ee > 0,
        "expected > 0 EE contacts between two perpendicular cloth grids 1 cm apart, got 0"
    );
    // Every emitted EE contact must have a unit-length normal +
    // barycentrics in `[0, 1]`.
    for c in &contacts {
        if let SoftContact::Ee(ee) = c {
            let n = Vec3::new(ee.normal[0], ee.normal[1], ee.normal[2]);
            let len = n.length();
            assert!(
                (len - 1.0).abs() < 1.0e-4,
                "EE contact normal not unit length: |n| = {len}"
            );
            assert!(
                ee.t_a >= 0.0 && ee.t_a <= 1.0,
                "t_a out of range: {}",
                ee.t_a
            );
            assert!(
                ee.t_b >= 0.0 && ee.t_b <= 1.0,
                "t_b out of range: {}",
                ee.t_b
            );
        }
    }
}
