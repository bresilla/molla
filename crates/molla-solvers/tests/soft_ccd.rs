//! Vertex-triangle time of impact on toy geometry, and a fast soft impact the VBD soft pairs
//! stop without a CCD pass.

use molla_core::WorldId;
use molla_geometry::vt_ccd;
use molla_math::{Real, Vec3};
use molla_sim::{Contacts, ModelBuilder, TetMaterial};
use molla_solvers::{Solver, VbdSolver};

/// Six-tet decomposition of a unit-cell cube — same vertex order as
/// the Stage 33 tests' helper.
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

#[test]
fn vt_ccd_finds_simple_pass_through() {
    // Vertex starts at y=-0.5 and moves to y=+0.5. Triangle is a
    // horizontal sheet at y=0 covering [-1, 1] × [-1, 1]. Static.
    let v0 = Vec3::new(0.0, -0.5, 0.0);
    let v1 = Vec3::new(0.0, 0.5, 0.0);
    let tri0 = [
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    let toi = vt_ccd(v0, v1, tri0, tri0).expect("must find a TOI");
    println!("[CCD] simple_pass_through TOI = {toi}");
    assert!((toi - 0.5).abs() < 1.0e-3, "expected TOI ≈ 0.5, got {toi}");
}

#[test]
fn vt_ccd_returns_none_when_no_crossing() {
    // Same geometry as above but vertex moves from y=-0.5 to y=-0.1
    // — never crosses the y=0 plane.
    let v0 = Vec3::new(0.0, -0.5, 0.0);
    let v1 = Vec3::new(0.0, -0.1, 0.0);
    let tri0 = [
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    assert!(
        vt_ccd(v0, v1, tri0, tri0).is_none(),
        "vertex never crosses plane — must return None"
    );
}

#[test]
fn vt_ccd_returns_none_when_outside_tri() {
    // Triangle in [0, 1] × [0, 1] on y=0; vertex passes y=0 at
    // x=10 (way outside). The plane crossing is real but the
    // projection lies far outside the triangle, so the CCD must
    // reject the root.
    let v0 = Vec3::new(10.0, -0.5, 0.0);
    let v1 = Vec3::new(10.0, 0.5, 0.0);
    let tri0 = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    assert!(
        vt_ccd(v0, v1, tri0, tri0).is_none(),
        "vertex passes plane far outside tri — must return None"
    );
}

#[test]
fn vt_ccd_returns_none_for_grazing_parallel_motion() {
    // The vertex moves tangentially across the triangle footprint but
    // stays a fixed small distance above the plane. This is a common
    // near-contact case for cloth/soft CCD: the root finder must not
    // turn "almost touching while sliding" into a false impact.
    let eps: Real = 1.0e-3;
    let v0 = Vec3::new(-0.5, eps, 0.0);
    let v1 = Vec3::new(0.5, eps, 0.0);
    let tri0 = [
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];

    assert!(
        vt_ccd(v0, v1, tri0, tri0).is_none(),
        "grazing parallel motion above the triangle must not produce a TOI"
    );
}

#[test]
fn vt_ccd_returns_none_when_separating_from_triangle_plane() {
    // The vertex starts above the triangle and moves farther away. A
    // broad-phase sweep may overlap the triangle AABB, but the signed
    // plane distance never crosses zero, so CCD must not snap it back.
    let v0 = Vec3::new(0.0, 0.05, 0.0);
    let v1 = Vec3::new(0.0, 0.35, 0.0);
    let tri0 = [
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];

    assert!(
        vt_ccd(v0, v1, tri0, tri0).is_none(),
        "separating motion away from the triangle plane must not produce a TOI"
    );
}

/// A small soft tet cube launched downward at 5 m/s onto a pinned cloth stops on it at 8 and 32
/// iterations: no cube vertex drops below the lowest cloth vertex, and the cloth springs it back
/// no faster than it arrived.
#[test]
fn fast_soft_impact_no_tunnel() {
    /// Build the model. Returns (model, cloth_first, cube_first,
    /// cube_total, cloth_count, cloth_y).
    fn build_model() -> (molla_sim::Model, u32, u32, u32, u32, Real) {
        let mut b = ModelBuilder::new();
        b.set_linear_damping(0.20);

        let cloth_n = 16u32;
        let cloth_w: Real = 0.6;
        let cloth_y: Real = 0.5;
        let (cloth_first, _, _) = b.add_cloth_grid(
            Vec3::new(-cloth_w * 0.5, cloth_y, -cloth_w * 0.5),
            Vec3::new(cloth_w, 0.0, 0.0),
            Vec3::new(0.0, 0.0, cloth_w),
            cloth_n,
            cloth_n,
            0.05,   // particle mass
            0.02,   // particle radius
            5.0e-6, // stretch compliance (stiff)
            0.05,   // max stretch
            WorldId(0),
        );
        // Pin all four edges so the cloth is taut.
        for ix in 0..cloth_n {
            b.pin_particle(cloth_first + ix);
            b.pin_particle(cloth_first + (cloth_n - 1) * cloth_n + ix);
            b.pin_particle(cloth_first + ix * cloth_n);
            b.pin_particle(cloth_first + ix * cloth_n + cloth_n - 1);
        }

        // Soft small tet cube above the cloth, launched downward at
        // 5 m/s.
        let nx = 3u32;
        let dx: Real = 0.05;
        let cube_lo_y: Real = 0.65; // 15 cm above the cloth.
        let cube_origin = Vec3::new(
            -dx * (nx as Real - 1.0) * 0.5,
            cube_lo_y,
            -dx * (nx as Real - 1.0) * 0.5,
        );
        for kk in 0..nx {
            for jj in 0..nx {
                for ii in 0..nx {
                    let p =
                        cube_origin + Vec3::new(ii as Real * dx, jj as Real * dx, kk as Real * dx);
                    b.add_particle(p, 0.05, dx * 0.4, WorldId(0));
                }
            }
        }
        let cloth_count = cloth_n * cloth_n;
        let v_at =
            |i: u32, j: u32, k: u32| -> u32 { cloth_first + cloth_count + (k * nx + j) * nx + i };
        let mut tets = Vec::new();
        for kk in 0..nx - 1 {
            for jj in 0..nx - 1 {
                for ii in 0..nx - 1 {
                    let c = [
                        v_at(ii, jj, kk),
                        v_at(ii + 1, jj, kk),
                        v_at(ii, jj + 1, kk),
                        v_at(ii + 1, jj + 1, kk),
                        v_at(ii, jj, kk + 1),
                        v_at(ii + 1, jj, kk + 1),
                        v_at(ii, jj + 1, kk + 1),
                        v_at(ii + 1, jj + 1, kk + 1),
                    ];
                    let cell_tets = cube_to_six_tets(c);
                    tets.extend_from_slice(&cell_tets);
                }
            }
        }
        let materials = vec![TetMaterial::neo_hookean(2.0e5, 0.3).unwrap()];
        let mat_idx: Vec<u32> = vec![0; tets.len()];
        let _ = b
            .add_tet_mesh_per_material(&tets, &materials, &mat_idx, None)
            .expect("tet mesh");

        let model = b.build().unwrap();
        let cube_total = nx * nx * nx;
        let cube_first = cloth_first + cloth_count;
        (
            model,
            cloth_first,
            cube_first,
            cube_total,
            cloth_count,
            cloth_y,
        )
    }

    /// Lowest cube-minus-cloth height and fastest upward mean cube speed over 0.5 s.
    fn run(
        model: &molla_sim::Model,
        iterations: usize,
        cube_first: u32,
        cube_total: u32,
        cloth_first: u32,
        cloth_count: u32,
    ) -> (Real, Real) {
        let mut solver = VbdSolver::new_cpu()
            .with_iterations(iterations)
            .with_contact_stiffness(1.0e5)
            .with_vt_contact_margin(0.02);
        let mut s_a = model.state().unwrap();
        let mut s_b = model.state().unwrap();
        let control = model.control();
        let contacts = Contacts::with_capacity(8);
        {
            let qd = s_a.particle_qd.host_mut().unwrap();
            for i in cube_first..cube_first + cube_total {
                qd[i as usize] = Vec3::new(0.0, -5.0, 0.0);
            }
        }
        let cube = cube_first as usize..(cube_first + cube_total) as usize;
        let cloth = cloth_first as usize..(cloth_first + cloth_count) as usize;
        let (mut gap, mut rebound) = (Real::INFINITY, Real::NEG_INFINITY);
        for _ in 0..60 {
            Solver::step(
                &mut solver,
                model,
                &s_a,
                &control,
                &contacts,
                1.0 / 120.0,
                &mut s_b,
            )
            .unwrap();
            std::mem::swap(&mut s_a, &mut s_b);
            let q = s_a.particle_q.host().unwrap();
            let qd = s_a.particle_qd.host().unwrap();
            let lowest =
                |r: std::ops::Range<usize>| r.map(|i| q[i].y).fold(Real::INFINITY, Real::min);
            gap = gap.min(lowest(cube.clone()) - lowest(cloth.clone()));
            let vy = cube.clone().map(|i| qd[i].y).sum::<Real>() / cube_total as Real;
            rebound = rebound.max(vy);
        }
        (gap, rebound)
    }

    let (model, cloth_first, cube_first, cube_total, cloth_count, _) = build_model();
    for iterations in [8, 32] {
        let (gap, rebound) = run(
            &model,
            iterations,
            cube_first,
            cube_total,
            cloth_first,
            cloth_count,
        );
        println!("iterations {iterations}: lowest gap {gap:.4} m, rebound {rebound:.3} m/s");
        assert!(
            gap > -1.0e-3,
            "cube passed {gap} m below the cloth at {iterations} iterations"
        );
        assert!(
            rebound < 5.0,
            "cube rebounds at {rebound} m/s at {iterations} iterations"
        );
    }
}
