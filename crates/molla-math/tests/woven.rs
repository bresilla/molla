use molla_math::{
    Mat3, Real, Vec3,
    constitutive::{ElementLaw, MaterialHessian, Woven, contract},
};

type Matrix = [[Real; 6]; 6];

fn membrane(h: &MaterialHessian) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| h[i][j]))
}

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..6).map(|k| a[i][k] * b[k][j]).sum()))
}

/// Eigenvalues of a symmetric matrix by cyclic Jacobi rotations.
fn eigenvalues(mut a: Matrix) -> [Real; 6] {
    for _ in 0..100 {
        for p in 0..6 {
            for q in p + 1..6 {
                if a[p][q].abs() < 1.0e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..6 {
                    let (kp, kq) = (a[k][p], a[k][q]);
                    a[k][p] = c * kp - s * kq;
                    a[k][q] = s * kp + c * kq;
                }
                for k in 0..6 {
                    let (pk, qk) = (a[p][k], a[q][k]);
                    a[p][k] = c * pk - s * qk;
                    a[q][k] = s * pk + c * qk;
                }
            }
        }
    }
    std::array::from_fn(|i| a[i][i])
}

fn gradients() -> Vec<Mat3> {
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as Real / (1u64 << 53) as Real * 2.0 - 1.0
    };
    let mut cases = vec![
        Mat3::from_cols(
            Vec3::new(1.1, 0.0, 0.0),
            Vec3::new(0.0, 0.9, 0.0),
            Vec3::ZERO,
        ),
        Mat3::from_cols(
            Vec3::new(0.6, 0.0, 0.0),
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::ZERO,
        ),
        Mat3::from_cols(
            Vec3::new(0.7, 0.2, 0.1),
            Vec3::new(-0.65, 0.3, 0.0),
            Vec3::ZERO,
        ),
        Mat3::from_cols(
            Vec3::new(1.0, 0.1, 0.0),
            Vec3::new(0.95, 0.2, 0.05),
            Vec3::ZERO,
        ),
    ];
    for _ in 0..40 {
        let u = Vec3::new(next(), next(), next()) * 1.5;
        let v = Vec3::new(next(), next(), next()) * 1.5;
        if u.cross(v).length() > 1.0e-3 {
            cases.push(Mat3::from_cols(u, v, Vec3::ZERO));
        }
    }
    cases
}

/// The projected tangent of each term is its spectral positive part `P` of the raw tangent
/// `H`: `P` positive semi-definite, `H - P` negative semi-definite, and `P (H - P) = 0`.
#[test]
fn each_projected_term_is_the_positive_part_of_its_tangent() {
    let terms = [
        Woven {
            warp: 3.0,
            weft: 0.0,
            shear: 0.0,
        },
        Woven {
            warp: 0.0,
            weft: 2.0,
            shear: 0.0,
        },
        Woven {
            warp: 0.0,
            weft: 0.0,
            shear: 5.0,
        },
    ];
    for f in gradients() {
        for term in terms {
            let raw = membrane(&term.evaluate(f, false).unwrap().hessian);
            let positive = membrane(&term.evaluate(f, true).unwrap().hessian);
            let negative: Matrix =
                std::array::from_fn(|i| std::array::from_fn(|j| raw[i][j] - positive[i][j]));
            let scale = 1.0 + raw.iter().flatten().map(|v| v.abs()).fold(0.0, Real::max);
            for i in 0..6 {
                for j in 0..6 {
                    assert!((positive[i][j] - positive[j][i]).abs() < 1.0e-12 * scale);
                }
            }
            let up = eigenvalues(positive);
            let down = eigenvalues(negative);
            assert!(
                up.iter().all(|&l| l > -1.0e-10 * scale),
                "{term:?} {f}: {up:?}"
            );
            assert!(
                down.iter().all(|&l| l < 1.0e-10 * scale),
                "{term:?} {f}: {down:?}"
            );
            let cross = product(&positive, &negative);
            let worst = cross.iter().flatten().map(|v| v.abs()).fold(0.0, Real::max);
            assert!(worst < 1.0e-10 * scale * scale, "{term:?} {f}: {worst}");
        }
    }
}

#[test]
fn vertex_blocks_contract_the_projected_tangent() {
    let woven = Woven {
        warp: 7.0,
        weft: 2.0,
        shear: 0.3,
    };
    let weights = [
        Vec3::new(-1.0, -1.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(-0.4, 1.3, 0.0),
    ];
    for f in gradients() {
        let r = woven.evaluate(f, true).unwrap();
        for m in weights {
            let expected = contract(r.gradient, &r.hessian, m, 2);
            let block = ElementLaw::Woven(woven)
                .vertex_block(f, m, 0.25, 2)
                .unwrap();
            let scale = 1.0 + expected.hessian.abs().to_cols_array().iter().sum::<Real>();
            assert!((block.force - expected.force * 0.25).length() < 1.0e-12 * scale);
            let off = (block.hessian - expected.hessian * 0.25)
                .abs()
                .to_cols_array();
            assert!(off.iter().copied().fold(0.0, Real::max) < 1.0e-12 * scale);
        }
    }
}

#[test]
fn threads_and_shear_answer_to_their_own_stiffness() {
    let woven = Woven {
        warp: 7.0,
        weft: 2.0,
        shear: 0.3,
    };
    let pull = |u: Vec3, v: Vec3| {
        woven
            .evaluate(Mat3::from_cols(u, v, Vec3::ZERO), false)
            .unwrap()
    };
    let warp = pull(Vec3::X * 1.1, Vec3::Y);
    assert!((warp.energy - 0.5 * 7.0 * 0.01).abs() < 1.0e-14);
    assert!((warp.gradient.x_axis - Vec3::X * 0.7).length() < 1.0e-14);
    let weft = pull(Vec3::X, Vec3::Y * 0.9);
    assert!((weft.energy - 0.5 * 2.0 * 0.01).abs() < 1.0e-14);
    assert!((weft.gradient.y_axis + Vec3::Y * 0.2).length() < 1.0e-14);
    let gamma: Real = 0.2;
    let shear = pull(
        Vec3::X,
        Vec3::new(gamma, 1.0, 0.0) / (1.0 + gamma * gamma).sqrt(),
    );
    let i6 = gamma / (1.0 + gamma * gamma).sqrt();
    assert!((shear.energy - 0.5 * 0.3 * i6 * i6).abs() < 1.0e-14);
    assert!(
        Woven {
            warp: -1.0,
            ..woven
        }
        .validate()
        .is_err()
    );
    assert!(
        Woven {
            shear: Real::NAN,
            ..woven
        }
        .validate()
        .is_err()
    );
    assert!(ElementLaw::Woven(woven).validate(3).is_err());
    assert!(
        woven
            .evaluate(Mat3::from_cols(Vec3::X, Vec3::X * 2.0, Vec3::ZERO), true)
            .is_err()
    );
}

#[test]
fn coefficients_survive_the_solver_buffers() {
    let law = ElementLaw::Woven(Woven {
        warp: 7.0,
        weft: 2.0,
        shear: 0.3,
    });
    let (selector, values) = law.encode();
    let back = ElementLaw::decode(selector, values).unwrap();
    let f = Mat3::from_cols(
        Vec3::new(1.1, 0.2, 0.0),
        Vec3::new(0.1, 0.8, 0.1),
        Vec3::ZERO,
    );
    assert_eq!(law.energy(f, 2).unwrap(), back.energy(f, 2).unwrap());
    assert!(matches!(back, ElementLaw::Woven(w) if w.weft == 2.0 && w.shear == 0.3));
}
