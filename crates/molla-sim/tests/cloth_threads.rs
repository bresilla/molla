//! Membrane rest frames follow the cloth's threads, whatever the triangles' corner order or
//! the mesh's diagonal pattern.

use molla_core::WorldId;
use molla_math::constitutive::ElementLaw;
use molla_math::{Mat3, Quat, Real, Vec3};
use molla_sim::{ClothMaterial, ClothThreads, Model, ModelBuilder};

const SIDE: Real = 0.1;
const THICKNESS: Real = 1.0e-3;
const WARP: Real = 2.0e5;
const WEFT: Real = 5.0e4;
const SHEAR: Real = 1.0e4;

fn woven() -> ClothMaterial {
    let k = |pa: Real| pa * THICKNESS;
    ClothMaterial::woven(k(WARP), k(WEFT), k(SHEAR), THICKNESS, 0.1).unwrap()
}

/// Energy of every membrane of `model` with its particles moved by `map`.
fn energies(model: &Model, map: impl Fn(Vec3) -> Vec3) -> Vec<(Real, Real)> {
    let q: Vec<Vec3> = model
        .initial_particle_q
        .host()
        .unwrap()
        .iter()
        .map(|p| map(*p))
        .collect();
    let ids = model.membrane_indices.host().unwrap();
    let rest = model.membrane_inverse_rest.host().unwrap();
    let measure = model.membrane_measure.host().unwrap();
    let selector = model.membrane_model.host().unwrap();
    let (mu, lambda) = (
        model.membrane_mu.host().unwrap(),
        model.membrane_lambda.host().unwrap(),
    );
    let weft = model.membrane_weft.host().unwrap();
    (0..model.membrane_count)
        .map(|t| {
            let p = [0, 1, 2].map(|k| q[ids[3 * t + k] as usize]);
            let f = Mat3::from_cols(p[1] - p[0], p[2] - p[0], Vec3::ZERO) * rest[t];
            let law = ElementLaw::decode(selector[t], [mu[t], lambda[t], weft[t]]).unwrap();
            (law.energy(f, 2).unwrap() * measure[t], measure[t])
        })
        .collect()
}

fn close(a: Real, b: Real) -> bool {
    (a - b).abs() <= 1.0e-12 * a.abs().max(b.abs())
}

#[test]
fn both_halves_of_a_square_stretch_along_the_warp_at_rest_and_turned() {
    let tilt = Quat::from_rotation_x(0.4) * Quat::from_rotation_z(-0.3);
    for angle in [0.0, 0.7, 2.0] {
        let turn = tilt * Quat::from_rotation_y(angle);
        let (u, v) = (turn * Vec3::X, turn * Vec3::Z);
        let origin = Vec3::new(0.3, 1.0, -0.2);
        let mut b = ModelBuilder::new();
        b.add_cloth_sheet(origin, u * SIDE, v * SIDE, 2, 2, woven(), 0.0, WorldId(0))
            .unwrap();
        let model = b.build().unwrap();
        for (axis, stiffness) in [(u, WARP), (v, WEFT)] {
            let pulled = energies(&model, |p| p + axis * (0.1 * (p - origin).dot(axis)));
            let expected = 0.5 * stiffness * 0.1 * 0.1;
            for (energy, measure) in &pulled {
                assert!(
                    close(energy / measure, expected),
                    "turned {angle}: energy density {} against {expected}",
                    energy / measure
                );
            }
        }
        let at_rest = energies(&model, |p| p);
        assert!(at_rest.iter().all(|(e, _)| e.abs() < 1.0e-20));
    }
}

/// Triangles of an `n x n` grid of quads in the XZ plane, each split by `diagonal(quad)`.
fn grid(n: u32, diagonal: impl Fn(u32) -> bool) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let h = SIDE / Real::from(n);
    let id = |i: u32, j: u32| j * (n + 1) + i;
    let vertices = (0..=n)
        .flat_map(|j| (0..=n).map(move |i| Vec3::new(Real::from(i) * h, 0.0, Real::from(j) * h)))
        .collect();
    let mut triangles = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
            if diagonal(j * n + i) {
                triangles.extend([[a, b, c], [a, c, d]]);
            } else {
                triangles.extend([[a, b, d], [b, c, d]]);
            }
        }
    }
    (vertices, triangles)
}

#[test]
fn diagonal_pattern_leaves_a_uniform_shear_alone() {
    let n = 4;
    let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
    let random: Vec<bool> = (0..n * n)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed & 1 == 1
        })
        .collect();
    let gamma = 0.2;
    let shear = |p: Vec3| p + Vec3::X * (gamma * p.z);
    let psi =
        0.5 * WEFT * ((1.0 + gamma * gamma).sqrt() - 1.0).powi(2) + 0.5 * SHEAR * gamma * gamma;
    let expected = SIDE * SIDE * THICKNESS * psi;
    let patterns: [Box<dyn Fn(u32) -> bool>; 3] = [
        Box::new(|_| true),
        Box::new(|q| (q + q / n) % 2 == 0),
        Box::new(move |q| random[q as usize]),
    ];
    for (k, pattern) in patterns.iter().enumerate() {
        let (vertices, triangles) = grid(n, pattern);
        let mut b = ModelBuilder::new();
        b.add_cloth_mesh_with_threads(
            &vertices,
            &triangles,
            woven(),
            ClothThreads::Warp(Vec3::X),
            0.0,
            WorldId(0),
        )
        .unwrap();
        let total: Real = energies(&b.build().unwrap(), shear)
            .iter()
            .map(|(e, _)| e)
            .sum();
        assert!(
            close(total, expected),
            "pattern {k}: {total} against {expected}"
        );
    }
}

#[test]
fn corner_coordinates_set_the_frame_of_their_u_direction() {
    let (vertices, triangles) = grid(3, |q| q % 3 != 0);
    let angle: Real = 0.6;
    let warp = Vec3::new(angle.cos(), 0.0, angle.sin());
    let weft = Vec3::new(-angle.sin(), 0.0, angle.cos());
    let corners: Vec<[[Real; 2]; 3]> = triangles
        .iter()
        .map(|t| {
            t.map(|v| {
                [
                    7.0 * vertices[v as usize].dot(warp),
                    3.0 * vertices[v as usize].dot(weft),
                ]
            })
        })
        .collect();
    let rest = |threads: ClothThreads<'_>| {
        let mut b = ModelBuilder::new();
        b.add_cloth_mesh_with_threads(&vertices, &triangles, woven(), threads, 0.0, WorldId(0))
            .unwrap();
        b.build()
            .unwrap()
            .membrane_inverse_rest
            .host()
            .unwrap()
            .to_vec()
    };
    let from_corners = rest(ClothThreads::Corners(&corners));
    let from_warp = rest(ClothThreads::Warp(warp * 5.0 + Vec3::Y));
    for (a, b) in from_corners.iter().zip(&from_warp) {
        assert!(a.abs_diff_eq(*b, 1.0e-9 / SIDE), "{a} against {b}");
    }
}

#[test]
fn threads_must_lie_in_the_cloth_and_match_its_triangles() {
    let (vertices, triangles) = grid(2, |_| true);
    let mut b = ModelBuilder::new();
    let along_normal = ClothThreads::Warp(Vec3::Y);
    assert!(
        b.add_cloth_mesh_with_threads(
            &vertices,
            &triangles,
            woven(),
            along_normal,
            0.0,
            WorldId(0)
        )
        .is_err()
    );
    let unset = ClothThreads::Unset;
    assert!(
        b.add_cloth_mesh_with_threads(&vertices, &triangles, woven(), unset, 0.0, WorldId(0))
            .is_err()
    );
    assert!(
        b.add_cloth_mesh(&vertices, &triangles, woven(), 0.0, WorldId(0))
            .is_err()
    );
    let short = vec![[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]; triangles.len() - 1];
    assert!(
        b.add_cloth_mesh_with_threads(
            &vertices,
            &triangles,
            woven(),
            ClothThreads::Corners(&short),
            0.0,
            WorldId(0)
        )
        .is_err()
    );
}
