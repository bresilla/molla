use molla_math::{
    Mat3, Real, Vec3,
    constitutive::{ElasticMaterial, ElasticModel, Hinge, PlasticStep, VonMises, dihedral_angle, shape_gradient},
};

fn tet_rest() -> [Vec3; 4] {
    [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.1, 0.0),
        Vec3::new(0.2, 0.9, 0.1),
        Vec3::new(0.1, 0.2, 1.1),
    ]
}

fn tri_rest() -> [Vec3; 3] {
    [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.3, 0.8, 0.0)]
}

fn inverse_rest(rest: &[Vec3]) -> (Mat3, Real) {
    if rest.len() == 4 {
        let dm = Mat3::from_cols(rest[1] - rest[0], rest[2] - rest[0], rest[3] - rest[0]);
        (dm.inverse(), dm.determinant() / 6.0)
    } else {
        let a = rest[1] - rest[0];
        let b = rest[2] - rest[0];
        let dm = Mat3::from_cols(Vec3::new(a.x, a.y, 0.0), Vec3::new(b.x, b.y, 0.0), Vec3::Z);
        let mut inv = dm.inverse();
        inv.z_axis = Vec3::ZERO;
        inv.x_axis.z = 0.0;
        inv.y_axis.z = 0.0;
        (inv, 0.5 * a.cross(b).length())
    }
}

fn deformation(x: &[Vec3], inv: Mat3) -> Mat3 {
    let c = if x.len() == 4 { x[3] - x[0] } else { Vec3::ZERO };
    Mat3::from_cols(x[1] - x[0], x[2] - x[0], c) * inv
}

fn energy(material: ElasticMaterial, x: &[Vec3], inv: Mat3, measure: Real) -> Real {
    material.energy(deformation(x, inv), x.len() - 1).unwrap() * measure
}

fn element_blocks(material: ElasticMaterial, x: &[Vec3], inv: Mat3, measure: Real) -> Vec<(Vec3, Mat3)> {
    let n = x.len() - 1;
    let f = deformation(x, inv);
    (0..x.len())
        .map(|v| {
            let b = material.vertex_block(f, shape_gradient(inv, n, v), measure, n).unwrap();
            (b.force, b.hessian)
        })
        .collect()
}

fn min_eigen(h: Mat3) -> Real {
    power_min((h + h.transpose()) * 0.5)
}

fn power_min(sym: Mat3) -> Real {
    let shift = sym.to_cols_array().iter().map(|v| v.abs()).sum::<Real>() + 1.0;
    let b = Mat3::from_diagonal(Vec3::splat(shift)) - sym;
    let mut v = Vec3::new(0.3, -0.7, 0.5).normalize();
    for _ in 0..500 {
        v = (b * v).normalize();
    }
    shift - v.dot(b * v)
}

fn deformed(rest: &[Vec3], f: Mat3) -> Vec<Vec3> {
    rest.iter().map(|p| f * *p + Vec3::new(0.05, -0.02, 0.01)).collect()
}

fn check_fd(material: ElasticMaterial, rest: &[Vec3], x: &[Vec3], hessian_exact: bool) {
    let (inv, measure) = inverse_rest(rest);
    let blocks = element_blocks(material, x, inv, measure);
    let eps = 1.0e-6;
    for v in 0..x.len() {
        for a in 0..3 {
            let mut plus = x.to_vec();
            let mut minus = x.to_vec();
            plus[v][a] += eps;
            minus[v][a] -= eps;
            let fd = -(energy(material, &plus, inv, measure) - energy(material, &minus, inv, measure)) / (2.0 * eps);
            let exact = blocks[v].0[a];
            assert!(
                (fd - exact).abs() < 1.0e-6 * (1.0 + exact.abs()),
                "{:?} v={v} a={a}: force {exact} != fd {fd}",
                material.model
            );
            if hessian_exact {
                let fp = element_blocks(material, &plus, inv, measure)[v].0;
                let fm = element_blocks(material, &minus, inv, measure)[v].0;
                let column = -(fp - fm) / (2.0 * eps);
                let h = blocks[v].1.col(a);
                assert!(
                    (column - h).abs().max_element() < 1.0e-5 * (1.0 + h.abs().max_element()),
                    "{:?} v={v} a={a}: hessian {h} != fd {column}",
                    material.model
                );
            }
        }
        assert!(min_eigen(blocks[v].1) > -1.0e-9 * (1.0 + blocks[v].1.abs().to_cols_array().iter().sum::<Real>()));
    }
}

#[test]
fn neo_hookean_solid_vertex_blocks_match_finite_differences() {
    let material = ElasticMaterial::from_youngs_poisson(ElasticModel::StableNeoHookean, 1.0e4, 0.35, 3).unwrap();
    let rest = tet_rest();
    for f in [
        Mat3::IDENTITY,
        Mat3::from_cols(Vec3::new(1.2, 0.1, -0.1), Vec3::new(0.3, 0.8, 0.2), Vec3::new(0.1, -0.2, 1.1)),
        Mat3::from_diagonal(Vec3::new(0.6, 1.4, 0.9)),
    ] {
        check_fd(material, &rest, &deformed(&rest, f), true);
    }
}

#[test]
fn neo_hookean_membrane_vertex_blocks_match_finite_differences() {
    let material = ElasticMaterial::from_youngs_poisson(ElasticModel::StableNeoHookean, 1.0e4, 0.3, 2).unwrap();
    let rest = tri_rest();
    let rotate = Mat3::from_quat(molla_math::Quat::from_euler(glam::EulerRot::XYZ, 0.4, -0.3, 0.9));
    let stretched = rotate * Mat3::from_diagonal(Vec3::new(1.3, 1.2, 1.0));
    check_fd(material, &rest, &deformed(&rest, stretched), true);
    let sheared = rotate * Mat3::from_cols(Vec3::new(1.4, 0.2, 0.0), Vec3::new(0.3, 1.1, 0.4), Vec3::Z);
    check_fd(material, &rest, &deformed(&rest, sheared), true);
    let compressed = rotate * Mat3::from_diagonal(Vec3::new(0.8, 0.9, 1.0));
    check_fd(material, &rest, &deformed(&rest, compressed), false);
}

#[test]
fn spectral_models_give_consistent_vertex_forces() {
    let rest = tet_rest();
    let f = Mat3::from_cols(Vec3::new(1.1, 0.1, 0.0), Vec3::new(-0.1, 0.9, 0.1), Vec3::new(0.05, 0.0, 1.2));
    for model in [ElasticModel::Corotated, ElasticModel::QuarticStretch] {
        let material = ElasticMaterial::from_youngs_poisson(model, 5.0e3, 0.3, 3).unwrap();
        check_fd(material, &rest, &deformed(&rest, f), false);
    }
    let rest = tri_rest();
    for model in [ElasticModel::Corotated, ElasticModel::BaraffWitkin] {
        let material = ElasticMaterial::from_youngs_poisson(model, 5.0e3, 0.3, 2).unwrap();
        check_fd(material, &rest, &deformed(&rest, f), false);
    }
}

#[test]
fn youngs_poisson_matches_linear_elasticity() {
    let (e, nu) = (2.0e5, 0.3);
    let mu = e / (2.0 * (1.0 + nu));
    let lame = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let strain = 1.0e-6;
    let f = Mat3::from_diagonal(Vec3::new(1.0 + strain, 1.0, 1.0));
    for model in [ElasticModel::StableNeoHookean, ElasticModel::Corotated] {
        let m = ElasticMaterial::from_youngs_poisson(model, e, nu, 3).unwrap();
        let p = m.evaluate(f, 3, false).unwrap().gradient;
        assert!((p.x_axis.x / strain - (lame + 2.0 * mu)).abs() < 1.0e-3 * (lame + 2.0 * mu), "{model:?}");
        assert!((p.y_axis.y / strain - lame).abs() < 1.0e-3 * lame, "{model:?}");
    }
    let plane = e * nu / (1.0 - nu * nu);
    let m = ElasticMaterial::from_youngs_poisson(ElasticModel::StableNeoHookean, e, nu, 2).unwrap();
    let p = m.evaluate(f, 2, false).unwrap().gradient;
    assert!((p.x_axis.x / strain - e / (1.0 - nu * nu)).abs() < 1.0e-3 * e);
    assert!((p.y_axis.y / strain - plane).abs() < 1.0e-3 * plane);
    assert!(ElasticMaterial::from_youngs_poisson(ElasticModel::StableNeoHookean, e, 0.5, 3).is_err());
}

fn hinge_points(theta: Real) -> [Vec3; 4] {
    let (s, c) = theta.sin_cos();
    [
        Vec3::new(0.3, -0.9, 0.0),
        Vec3::new(0.6, 0.8 * c, 0.8 * s),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.1, 0.05, 0.0),
    ]
}

#[test]
fn dihedral_angle_is_signed_and_zero_when_flat() {
    let flat = dihedral_angle(hinge_points(0.0)).unwrap();
    assert!(flat.abs() < 1.0e-9, "{flat}");
    let up = dihedral_angle(hinge_points(0.5)).unwrap();
    let down = dihedral_angle(hinge_points(-0.5)).unwrap();
    assert!((up + down).abs() < 1.0e-9 && up.abs() > 0.3, "{up} {down}");
}

#[test]
fn hinge_gradient_and_rest_hessian_match_finite_differences() {
    let eps = 1.0e-6;
    for (theta, offset) in [(0.4, 0.4), (-0.7, -0.9), (0.3, 0.0), (1.2, 0.0)] {
        let x = hinge_points(theta);
        let rest_angle = dihedral_angle(x).unwrap() - offset;
        let hinge = Hinge { stiffness: 2.5, rest_angle };
        let grad = hinge.gradient(x);
        for v in 0..4 {
            let block = hinge.vertex_block(x, v);
            assert!((block.force + grad[v]).length() < 1.0e-12);
            for a in 0..3 {
                let mut plus = x;
                let mut minus = x;
                plus[v][a] += eps;
                minus[v][a] -= eps;
                let fd = (hinge.energy(plus) - hinge.energy(minus)) / (2.0 * eps);
                assert!((fd - grad[v][a]).abs() < 1.0e-6, "theta={theta} v={v} a={a}: {fd} != {}", grad[v][a]);
                if offset == 0.0 {
                    let column = (hinge.gradient(plus)[v] - hinge.gradient(minus)[v]) / (2.0 * eps);
                    assert!(
                        (column - block.hessian.col(a)).length() < 1.0e-5,
                        "rest hessian v={v} a={a}: {column} != {}",
                        block.hessian.col(a)
                    );
                }
            }
            assert!(min_eigen(block.hessian) > -1.0e-12);
        }
    }
}

#[test]
fn plate_hinges_reproduce_cylinder_bending_energy() {
    let (length, width, n) = (0.4, 0.4, 40usize);
    let radius = 1.0;
    let d = 0.02;
    let grid: Vec<Vec3> = (0..=n)
        .flat_map(|j| (0..=n).map(move |i| Vec3::new(length * i as Real / n as Real, width * j as Real / n as Real, 0.0)))
        .collect();
    let id = |i: usize, j: usize| j * (n + 1) + i;
    let mut tris = Vec::new();
    for j in 0..n {
        for i in 0..n {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let bend_x = |p: Vec3| {
        let a = p.x / radius;
        Vec3::new(radius * a.sin(), p.y, radius * (1.0 - a.cos()))
    };
    let bend_y = |p: Vec3| {
        let a = p.y / radius;
        Vec3::new(p.x, radius * a.sin(), radius * (1.0 - a.cos()))
    };
    let mut edges = std::collections::HashMap::<(usize, usize), Vec<usize>>::new();
    for t in &tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            edges.entry((a.min(b), a.max(b))).or_default().push(t[(k + 2) % 3]);
        }
    }
    let area = |t: [usize; 3]| 0.5 * (grid[t[1]] - grid[t[0]]).cross(grid[t[2]] - grid[t[0]]).length();
    let tri_area = area(tris[0]);
    let hinges: Vec<_> = edges
        .into_iter()
        .filter(|(_, opposite)| opposite.len() == 2)
        .map(|((a, b), o)| {
            let rest = [grid[o[0]], grid[o[1]], grid[a], grid[b]];
            let length = (grid[b] - grid[a]).length();
            ([o[0], o[1], a, b], Hinge::plate(d, length, 2.0 * tri_area, dihedral_angle(rest).unwrap()).unwrap())
        })
        .collect();
    let expected = 0.5 * d / (radius * radius) * length * width;
    for bend in [&bend_x as &dyn Fn(Vec3) -> Vec3, &bend_y] {
        let curved: Vec<Vec3> = grid.iter().map(|&p| bend(p)).collect();
        let total: Real = hinges.iter().map(|(ids, h)| h.energy(ids.map(|i| curved[i]))).sum();
        let ratio = total / expected;
        assert!((ratio - 1.0).abs() < 0.08, "discrete/continuum bending energy {ratio}");
    }
}

#[test]
fn von_mises_yields_only_past_the_yield_stress() {
    let mu = 1.0e4;
    let plastic = VonMises { yield_stress: 50.0, hardening: 0.0, kinematic_hardening: 0.0 };
    let small = Mat3::from_diagonal(Vec3::new(1.0005, 0.99975, 0.99975));
    assert_eq!(plastic.return_map(mu, small, Mat3::IDENTITY, 0.0, Mat3::ZERO), PlasticStep::Elastic);
    let large = Mat3::from_diagonal(Vec3::new(1.2, 0.92, 0.92));
    let PlasticStep::Flow { f_plastic, plastic_strain, .. } = plastic.return_map(mu, large, Mat3::IDENTITY, 0.0, Mat3::ZERO) else {
        panic!("expected plastic flow");
    };
    assert!(plastic_strain > 0.0 && f_plastic.x_axis.x > 1.0);
    assert_eq!(VonMises::NONE.return_map(mu, large, Mat3::IDENTITY, 0.0, Mat3::ZERO), PlasticStep::Elastic);
}
