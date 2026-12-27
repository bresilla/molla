use molla_math::{
    Mat3, Real, Vec3,
    constitutive::{
        ElasticMaterial, ElasticModel, ElementLaw, HingeTerm, PlasticStep, PlateBending, VonMises,
        Woven, dihedral_angle, dihedral_angle_gradient, hinge_vertex_block, shape_gradient,
    },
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
    [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.3, 0.8, 0.0),
    ]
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
    let c = if x.len() == 4 {
        x[3] - x[0]
    } else {
        Vec3::ZERO
    };
    Mat3::from_cols(x[1] - x[0], x[2] - x[0], c) * inv
}

fn energy(material: ElementLaw, x: &[Vec3], inv: Mat3, measure: Real) -> Real {
    material.energy(deformation(x, inv), x.len() - 1).unwrap() * measure
}

fn element_blocks(material: ElementLaw, x: &[Vec3], inv: Mat3, measure: Real) -> Vec<(Vec3, Mat3)> {
    let n = x.len() - 1;
    let f = deformation(x, inv);
    (0..x.len())
        .map(|v| {
            let b = material
                .vertex_block(f, shape_gradient(inv, n, v), measure, n)
                .unwrap();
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
    rest.iter()
        .map(|p| f * *p + Vec3::new(0.05, -0.02, 0.01))
        .collect()
}

fn check_fd(material: impl Into<ElementLaw>, rest: &[Vec3], x: &[Vec3], hessian_exact: bool) {
    let material = material.into();
    let (inv, measure) = inverse_rest(rest);
    let blocks = element_blocks(material, x, inv, measure);
    let eps = 1.0e-6;
    for v in 0..x.len() {
        for a in 0..3 {
            let mut plus = x.to_vec();
            let mut minus = x.to_vec();
            plus[v][a] += eps;
            minus[v][a] -= eps;
            let fd = -(energy(material, &plus, inv, measure)
                - energy(material, &minus, inv, measure))
                / (2.0 * eps);
            let exact = blocks[v].0[a];
            assert!(
                (fd - exact).abs() < 1.0e-6 * (1.0 + exact.abs()),
                "{material:?} v={v} a={a}: force {exact} != fd {fd}"
            );
            if hessian_exact {
                let fp = element_blocks(material, &plus, inv, measure)[v].0;
                let fm = element_blocks(material, &minus, inv, measure)[v].0;
                let column = -(fp - fm) / (2.0 * eps);
                let h = blocks[v].1.col(a);
                assert!(
                    (column - h).abs().max_element() < 1.0e-5 * (1.0 + h.abs().max_element()),
                    "{material:?} v={v} a={a}: hessian {h} != fd {column}"
                );
            }
        }
        assert!(
            min_eigen(blocks[v].1)
                > -1.0e-9 * (1.0 + blocks[v].1.abs().to_cols_array().iter().sum::<Real>())
        );
    }
}

#[test]
fn neo_hookean_solid_vertex_blocks_match_finite_differences() {
    let material =
        ElasticMaterial::from_youngs_poisson(ElasticModel::StableNeoHookean, 1.0e4, 0.35, 3)
            .unwrap();
    let rest = tet_rest();
    for f in [
        Mat3::IDENTITY,
        Mat3::from_cols(
            Vec3::new(1.2, 0.1, -0.1),
            Vec3::new(0.3, 0.8, 0.2),
            Vec3::new(0.1, -0.2, 1.1),
        ),
        Mat3::from_diagonal(Vec3::new(0.6, 1.4, 0.9)),
    ] {
        check_fd(material, &rest, &deformed(&rest, f), true);
    }
}

#[test]
fn neo_hookean_membrane_vertex_blocks_match_finite_differences() {
    let material =
        ElasticMaterial::from_youngs_poisson(ElasticModel::StableNeoHookean, 1.0e4, 0.3, 2)
            .unwrap();
    let rest = tri_rest();
    let rotate = Mat3::from_quat(molla_math::Quat::from_euler(
        glam::EulerRot::XYZ,
        0.4,
        -0.3,
        0.9,
    ));
    let stretched = rotate * Mat3::from_diagonal(Vec3::new(1.3, 1.2, 1.0));
    check_fd(material, &rest, &deformed(&rest, stretched), true);
    let sheared =
        rotate * Mat3::from_cols(Vec3::new(1.4, 0.2, 0.0), Vec3::new(0.3, 1.1, 0.4), Vec3::Z);
    check_fd(material, &rest, &deformed(&rest, sheared), true);
    let compressed = rotate * Mat3::from_diagonal(Vec3::new(0.8, 0.9, 1.0));
    check_fd(material, &rest, &deformed(&rest, compressed), false);
}

#[test]
fn spectral_models_give_consistent_vertex_forces() {
    let rest = tet_rest();
    let f = Mat3::from_cols(
        Vec3::new(1.1, 0.1, 0.0),
        Vec3::new(-0.1, 0.9, 0.1),
        Vec3::new(0.05, 0.0, 1.2),
    );
    for model in [ElasticModel::Corotated, ElasticModel::QuarticStretch] {
        let material = ElasticMaterial::from_youngs_poisson(model, 5.0e3, 0.3, 3).unwrap();
        check_fd(material, &rest, &deformed(&rest, f), false);
    }
    let rest = tri_rest();
    let material =
        ElasticMaterial::from_youngs_poisson(ElasticModel::Corotated, 5.0e3, 0.3, 2).unwrap();
    check_fd(material, &rest, &deformed(&rest, f), false);
    let woven = Woven {
        warp: 5.0e3,
        weft: 2.0e3,
        shear: 1.0e3,
    };
    let compressed = Mat3::from_cols(Vec3::new(0.7, 0.3, 0.1), Vec3::new(-0.4, 0.6, 0.0), Vec3::Z);
    for f in [f, compressed] {
        check_fd(woven, &rest, &deformed(&rest, f), false);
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
        assert!(
            (p.x_axis.x / strain - (lame + 2.0 * mu)).abs() < 1.0e-3 * (lame + 2.0 * mu),
            "{model:?}"
        );
        assert!(
            (p.y_axis.y / strain - lame).abs() < 1.0e-3 * lame,
            "{model:?}"
        );
    }
    let plane = e * nu / (1.0 - nu * nu);
    let m = ElasticMaterial::from_youngs_poisson(ElasticModel::StableNeoHookean, e, nu, 2).unwrap();
    let p = m.evaluate(f, 2, false).unwrap().gradient;
    assert!((p.x_axis.x / strain - e / (1.0 - nu * nu)).abs() < 1.0e-3 * e);
    assert!((p.y_axis.y / strain - plane).abs() < 1.0e-3 * plane);
    assert!(
        ElasticMaterial::from_youngs_poisson(ElasticModel::StableNeoHookean, e, 0.5, 3).is_err()
    );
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
fn dihedral_angle_gradient_matches_finite_differences() {
    let eps = 1.0e-6;
    for theta in [0.4, -0.7, 0.0, 1.2] {
        let x = hinge_points(theta);
        let (angle, gradient) = dihedral_angle_gradient(x).unwrap();
        assert!((angle - dihedral_angle(x).unwrap()).abs() < 1.0e-14);
        for v in 0..4 {
            for a in 0..3 {
                let mut plus = x;
                let mut minus = x;
                plus[v][a] += eps;
                minus[v][a] -= eps;
                let fd =
                    (dihedral_angle(plus).unwrap() - dihedral_angle(minus).unwrap()) / (2.0 * eps);
                assert!(
                    (fd - gradient[v][a]).abs() < 1.0e-7,
                    "theta={theta} v={v} a={a}: {fd} != {}",
                    gradient[v][a]
                );
            }
        }
    }
}

/// Patch of a triangle `[0, 1, 2]` with opposite vertices `3, 4, 5` across its edges.
fn patch(kind: usize) -> (Vec<Vec3>, [[usize; 4]; 3]) {
    let s = (3.0 as Real).sqrt();
    let x = match kind {
        0 => vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [2.0, 1.0],
            [0.0, 1.0],
            [0.0, -1.0],
        ],
        1 => vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.5, 0.5 * s],
            [1.0, s],
            [-0.5, 0.5 * s],
            [0.5, -0.5 * s],
        ],
        _ => vec![
            [0.0, 0.0],
            [1.1, 0.1],
            [0.4, 0.9],
            [1.3, 1.0],
            [-0.6, 0.7],
            [0.6, -0.8],
        ],
    };
    let points = x
        .iter()
        .map(|p| Vec3::new(p[0] + 0.2, p[1] - 0.1, 0.0))
        .collect();
    (points, [[0, 3, 1, 2], [1, 4, 2, 0], [2, 5, 0, 1]])
}

fn lifted(points: &[Vec3], k: [Real; 3]) -> Vec<Vec3> {
    points
        .iter()
        .map(|p| {
            Vec3::new(
                p.x,
                p.y,
                0.5 * (k[0] * p.x * p.x + 2.0 * k[2] * p.x * p.y + k[1] * p.y * p.y),
            )
        })
        .collect()
}

#[test]
fn plate_triangle_stiffness_is_exact_for_quadratic_deflections() {
    for poisson in [0.0, 0.3] {
        let plate = PlateBending {
            rigidity: 0.7,
            poisson,
        };
        for kind in 0..3 {
            let (rest, hinges) = patch(kind);
            let stiffness = plate
                .triangle_stiffness(
                    [rest[0], rest[1], rest[2]],
                    &hinges.map(|h| h.map(|i| rest[i])),
                )
                .unwrap();
            let area = 0.5 * (rest[1] - rest[0]).cross(rest[2] - rest[0]).length();
            for k in [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.7, -0.4, 0.3],
            ] {
                let k = k.map(|v: Real| v * 1.0e-4);
                let x = lifted(&rest, k);
                let theta = hinges.map(|h| dihedral_angle(h.map(|i| x[i])).unwrap());
                let energy: Real = (0..3)
                    .flat_map(|i| (0..3).map(move |j| (i, j)))
                    .map(|(i, j)| 0.5 * stiffness[i][j] * theta[i] * theta[j])
                    .sum();
                let expected = area * plate.energy_density(k);
                assert!(
                    (energy / expected - 1.0).abs() < 1.0e-3,
                    "kind {kind} nu {poisson} k {k:?}: {energy} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn free_edge_leaves_unseen_curvature_free() {
    let plate = PlateBending {
        rigidity: 1.3,
        poisson: 0.25,
    };
    let (rest, hinges) = patch(2);
    let triangle = [rest[0], rest[1], rest[2]];
    let seen = [hinges[0], hinges[2]];
    let stiffness = plate
        .triangle_stiffness(triangle, &seen.map(|h| h.map(|i| rest[i])))
        .unwrap();
    assert!(stiffness[2].iter().all(|&v| v == 0.0));
    let area = 0.5 * (rest[1] - rest[0]).cross(rest[2] - rest[0]).length();
    let angles = |k: [Real; 3]| {
        let x = lifted(&rest, k.map(|v| v * 1.0e-4));
        seen.map(|h| dihedral_angle(h.map(|i| x[i])).unwrap() * 1.0e4)
    };
    let k = [0.8, -0.3, 0.5];
    let theta = angles(k);
    let energy: Real = (0..2)
        .flat_map(|i| (0..2).map(move |j| (i, j)))
        .map(|(i, j)| 0.5 * stiffness[i][j] * theta[i] * theta[j])
        .sum();
    let basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(angles);
    let null = {
        let (a, b) = (
            Vec3::new(basis[0][0], basis[1][0], basis[2][0]),
            Vec3::new(basis[0][1], basis[1][1], basis[2][1]),
        );
        a.cross(b).normalize()
    };
    let best = (-4000..=4000)
        .map(|s| {
            let t = s as Real * 1.0e-3;
            area * plate.energy_density([k[0] + t * null.x, k[1] + t * null.y, k[2] + t * null.z])
        })
        .fold(Real::INFINITY, Real::min);
    assert!((energy / best - 1.0).abs() < 1.0e-3, "{energy} vs {best}");
    assert!(energy < area * plate.energy_density(k));
}

#[test]
fn coupled_hinge_blocks_match_finite_differences() {
    let plate = PlateBending {
        rigidity: 0.9,
        poisson: 0.3,
    };
    let (rest, hinges) = patch(2);
    let stiffness = plate
        .triangle_stiffness(
            [rest[0], rest[1], rest[2]],
            &hinges.map(|h| h.map(|i| rest[i])),
        )
        .unwrap();
    let rest_angle = hinges.map(|h| dihedral_angle(h.map(|i| rest[i])).unwrap());
    let energy = |x: &[Vec3]| -> Real {
        let d: Vec<Real> = (0..3)
            .map(|i| dihedral_angle(hinges[i].map(|v| x[v])).unwrap() - rest_angle[i])
            .collect();
        (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|(i, j)| 0.5 * stiffness[i][j] * d[i] * d[j])
            .sum()
    };
    let block = |x: &[Vec3], v: usize| {
        let angles: Vec<(Real, [Vec3; 4])> = hinges
            .iter()
            .map(|h| dihedral_angle_gradient(h.map(|i| x[i])).unwrap())
            .collect();
        let terms: Vec<HingeTerm> = (0..3)
            .filter_map(|i| {
                let order = hinges[i].iter().position(|&p| p == v)?;
                let moment = (0..3)
                    .map(|j| stiffness[i][j] * (angles[j].0 - rest_angle[j]))
                    .sum();
                Some(HingeTerm {
                    hinge: i as u32,
                    gradient: angles[i].1[order],
                    moment,
                })
            })
            .collect();
        hinge_vertex_block(&terms, |i, j| stiffness[i as usize][j as usize])
    };
    let eps = 1.0e-6;
    let bent = lifted(&rest, [0.3, -0.2, 0.25]);
    for v in 0..6 {
        let b = block(&bent, v);
        let at_rest = block(&rest, v);
        for a in 0..3 {
            let (mut plus, mut minus) = (bent.clone(), bent.clone());
            plus[v][a] += eps;
            minus[v][a] -= eps;
            let fd = -(energy(&plus) - energy(&minus)) / (2.0 * eps);
            assert!(
                (fd - b.force[a]).abs() < 1.0e-6,
                "v={v} a={a}: {fd} != {}",
                b.force[a]
            );
            let (mut plus, mut minus) = (rest.clone(), rest.clone());
            plus[v][a] += eps;
            minus[v][a] -= eps;
            let column = (block(&minus, v).force - block(&plus, v).force) / (2.0 * eps);
            assert!(
                (column - at_rest.hessian.col(a)).length() < 1.0e-5,
                "rest hessian v={v} a={a}"
            );
        }
        assert!(min_eigen(b.hessian) > -1.0e-12);
    }
}

#[test]
fn von_mises_yields_only_past_the_yield_stress() {
    let mu = 1.0e4;
    let plastic = VonMises {
        yield_stress: 50.0,
        hardening: 0.0,
        kinematic_hardening: 0.0,
    };
    let small = Mat3::from_diagonal(Vec3::new(1.0005, 0.99975, 0.99975));
    assert_eq!(
        plastic.return_map(mu, small, Mat3::IDENTITY, 0.0, Mat3::ZERO),
        PlasticStep::Elastic
    );
    let large = Mat3::from_diagonal(Vec3::new(1.2, 0.92, 0.92));
    let PlasticStep::Flow {
        f_plastic,
        plastic_strain,
        ..
    } = plastic.return_map(mu, large, Mat3::IDENTITY, 0.0, Mat3::ZERO)
    else {
        panic!("expected plastic flow");
    };
    assert!(plastic_strain > 0.0 && f_plastic.x_axis.x > 1.0);
    assert_eq!(
        VonMises::NONE.return_map(mu, large, Mat3::IDENTITY, 0.0, Mat3::ZERO),
        PlasticStep::Elastic
    );
}
