use molla_gas::{GasBox, GasConfig, Grid, Poisson, Side};
use molla_math::iterative::cg_solve;
use molla_math::{Real, Vec3};

fn noise(seed: u64) -> impl FnMut() -> Real {
    let mut s = seed;
    move || {
        s = s.wrapping_add(0x9e3779b97f4a7c15);
        let v = (s ^ (s >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((v ^ (v >> 31)) >> 11) as Real / (1u64 << 53) as Real - 0.5
    }
}

/// Rough velocity that differs in every cell.
fn rough(p: Vec3) -> Vec3 {
    let wave = |k: Vec3| (p.dot(k) * 40.0).sin();
    Vec3::new(
        wave(Vec3::new(1.0, 2.3, 0.7)) + 0.4,
        wave(Vec3::new(-1.7, 0.9, 1.9)),
        wave(Vec3::new(0.6, -2.1, 1.3)),
    )
}

#[test]
fn projection_removes_divergence_with_open_closed_and_mixed_sides() {
    let mixed = [
        [Side::Flow(Vec3::X), Side::Open],
        [Side::NoSlip(Vec3::ZERO), Side::Slip],
        [Side::Slip, Side::Open],
    ];
    for sides in [[[Side::Open; 2]; 3], [[Side::Slip; 2]; 3], mixed] {
        for cells in [[32, 24, 20], [33, 17, 5], [40, 40, 1]] {
            let grid = Grid::new(cells, 0.05, Vec3::new(-0.3, 0.0, 0.2)).unwrap();
            let mut gas = GasBox::new(GasConfig {
                sides,
                tolerance: 1e-10,
                ..GasConfig::new(grid)
            })
            .unwrap();
            gas.set_velocity(rough).unwrap();
            let d = gas.diagnostics();
            println!("{cells:?} {:?} {d:?}", gas.solve());
            assert!(d.leak <= 1e-9 * d.speed && d.speed > 0.5);
        }
    }
}

#[test]
fn pressure_agrees_with_plain_conjugate_gradients() {
    let n = [9, 6, 7];
    let mut random = noise(3);
    let k: [Vec<Real>; 3] = std::array::from_fn(|a| {
        let mut f = n;
        f[a] += 1;
        (0..f.iter().product()).map(|_| random() + 0.7).collect()
    });
    let count: usize = n.iter().product();
    let b: Vec<Real> = (0..count).map(|_| random()).collect();
    let faces = k.clone();
    let apply = move |x: &[Real]| -> Vec<Real> {
        let cell = |p: [usize; 3]| (p[2] * n[1] + p[1]) * n[0] + p[0];
        let mut out = vec![0.0; count];
        for z in 0..n[2] {
            for y in 0..n[1] {
                for xx in 0..n[0] {
                    let p = [xx, y, z];
                    for a in 0..3 {
                        let mut f = n;
                        f[a] += 1;
                        for up in 0..2 {
                            let mut face = p;
                            face[a] += up;
                            let k = faces[a][(face[2] * f[1] + face[1]) * f[0] + face[0]];
                            let mut q = p;
                            let beyond = if up == 0 { p[a] == 0 } else { p[a] + 1 == n[a] };
                            if !beyond {
                                q[a] = p[a] + 2 * up - up - (1 - up);
                            }
                            let other = if beyond { 0.0 } else { x[cell(q)] };
                            out[cell(p)] += k * (x[cell(p)] - other);
                        }
                    }
                }
            }
        }
        out
    };
    let expected = cg_solve(apply, &b, &vec![0.0; count], 1e-13, 2000);
    let mut x = vec![0.0; count];
    let solve = Poisson::new(n, k).solve(&b, &mut x, 1e-12, 100);
    println!("{solve:?}, plain {}", expected.iters);
    assert!(solve.residual <= 1e-12);
    for (a, b) in x.iter().zip(&expected.x) {
        assert!((a - b).abs() < 1e-10, "{a} {b}");
    }
}

#[test]
fn uniform_flow_and_air_at_rest_stay_as_they_are() {
    let wind = Vec3::new(3.0, 0.4, -1.1);
    let grid = Grid::new([20, 16, 12], 0.1, Vec3::ZERO).unwrap();
    for (side, wind) in [(Side::Flow(wind), wind), (Side::Slip, Vec3::ZERO)] {
        let mut gas = GasBox::new(GasConfig {
            sides: [[side; 2]; 3],
            tolerance: 1e-12,
            ..GasConfig::new(grid)
        })
        .unwrap();
        gas.set_velocity(|_| wind).unwrap();
        for _ in 0..20 {
            gas.step(0.02).unwrap();
        }
        let off = |p: Vec3| gas.velocity_at(p).distance(wind);
        assert!(off(Vec3::new(1.03, 0.77, 0.58)) < 1e-9);
        assert!((gas.diagnostics().speed - wind.abs().max_element()).abs() < 1e-9);
    }
}

#[test]
fn wrong_input_is_refused() {
    assert!(Grid::new([0, 4, 4], 0.1, Vec3::ZERO).is_err());
    assert!(Grid::new([4; 3], -0.1, Vec3::ZERO).is_err());
    let grid = Grid::new([4; 3], 0.1, Vec3::ZERO).unwrap();
    let mut config = GasConfig::new(grid);
    config.sides[0][0] = Side::NoSlip(Vec3::X);
    assert!(GasBox::new(config).is_err());
    let mut gas = GasBox::new(GasConfig::new(grid)).unwrap();
    assert!(gas.step(0.0).is_err() && gas.step(Real::NAN).is_err());
    assert!(gas.set_velocity(|_| Vec3::splat(Real::NAN)).is_err());
}
