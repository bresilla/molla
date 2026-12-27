//! The wind field against closed formulas and against a separate evaluation of Mann's tensor.

use molla_math::{Real, Vec3};
use molla_wind::{Gust, GustShape, Wind, WindSpec};
use std::f64::consts::PI;

const SPEED: Real = 10.0;
const LENGTH: Real = 5.6;
/// Far enough from the ground for its effect to be gone.
const HIGH: Real = 2_000.0;

fn spec(seed: u64) -> WindSpec {
    WindSpec {
        roughness: 0.0,
        turbulence: 0.1,
        seed,
        ..WindSpec::new(Vec3::X * SPEED, Vec3::Y)
    }
}

/// Velocity along the wind, across it and up, without the mean.
fn gusts(wind: &Wind, point: Vec3, time: Real) -> [Real; 3] {
    let v = wind.at(point, time) - wind.mean(point);
    [v.x, -v.z, v.y]
}

#[test]
fn a_uniform_wind_is_returned_bit_for_bit() {
    let v = Vec3::new(0.1 + 0.2, -7.3e-9, 1.0 / 3.0);
    let wind = Wind::from(v);
    for i in 0..100 {
        let s = Real::from(i) * 17.3;
        assert_eq!(wind.at(Vec3::new(s, -s, 2.0 * s), s), v);
    }
    assert_eq!(wind.as_uniform(), Some(v));
}

/// Divergence by an eighth order difference, over the root mean square gradient.
fn divergence(wind: &Wind, points: &[(Vec3, Real)]) -> Real {
    const STEP: Real = 5e-3;
    const C: [Real; 4] = [4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0];
    let (mut worst, mut size): (Real, Real) = (0.0, 0.0);
    for &(p, t) in points {
        let slope = |axis: Vec3| {
            (1..=4)
                .map(|n| {
                    let d = axis * (STEP * Real::from(n));
                    (wind.at(p + d, t) - wind.at(p - d, t)) * (C[n as usize - 1] / STEP)
                })
                .sum::<Vec3>()
        };
        let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(slope);
        worst = worst.max((x.x + y.y + z.z).abs());
        size += x.length_squared() + y.length_squared() + z.length_squared();
    }
    worst / (size / points.len() as Real).sqrt()
}

#[test]
fn turbulence_and_gusts_have_no_divergence() {
    let points: Vec<_> = (0..200)
        .map(|i| {
            let s = Real::from(i);
            let p = Vec3::new(
                37.1 * (s * 0.7).sin(),
                0.05 + 0.1 * s,
                31.0 * (s * 1.3).cos(),
            );
            (p, s * 0.31)
        })
        .collect();
    let turbulent = Wind::new(spec(3)).unwrap();
    let relative = divergence(&turbulent, &points);
    assert!(relative < 1e-10, "turbulence {relative:e}");
    for shape in [GustShape::Front, GustShape::Pulse] {
        let wind = Wind::new(WindSpec {
            turbulence: 0.0,
            gusts: vec![Gust {
                shape,
                wind: Vec3::new(3.0, 0.0, 4.0),
                velocity: Vec3::new(3.0, 0.0, 4.0) * 1.8,
                arrival: 2.0,
                length: 60.0,
                height: 25.0,
            }],
            ..spec(1)
        })
        .unwrap();
        let inside: Vec<_> = (0..100)
            .map(|i| {
                let s = Real::from(i) * 0.01;
                (Vec3::new(5.0 * s, 0.05 + 30.0 * s, -3.0 * s), 3.0 + 4.0 * s)
            })
            .collect();
        let relative = divergence(&wind, &inside);
        assert!(relative < 1e-10, "{shape:?} {relative:e}");
    }
}

#[test]
fn no_air_flows_through_the_ground() {
    for up in [Vec3::Y, Vec3::Z] {
        let mean = if up == Vec3::Y { Vec3::Z } else { Vec3::X } * 8.0;
        let wind = Wind::new(WindSpec {
            ground: 1.5,
            gusts: vec![Gust {
                shape: GustShape::Front,
                wind: mean,
                velocity: mean,
                arrival: 0.0,
                length: 20.0,
                height: 10.0,
            }],
            ..WindSpec::new(mean, up)
        })
        .unwrap();
        let mut above: Real = 0.0;
        for i in 0..200 {
            let s = Real::from(i);
            let p = (Vec3::ONE - up) * Vec3::new(s, 0.3 * s, -0.7 * s) + up * 1.5;
            assert!(wind.at(p, 0.1 * s).dot(up).abs() < 1e-12);
            above = above.max(wind.at(p + up * 2.0, 0.1 * s).dot(up).abs());
        }
        assert!(above > 0.2, "the air moves up and down above it: {above}");
    }
}

#[test]
fn the_mean_grows_with_the_logarithm_of_the_height() {
    let wind = Wind::new(WindSpec {
        turbulence: 0.0,
        ..WindSpec::new(Vec3::X * SPEED, Vec3::Y)
    })
    .unwrap();
    for height in [0.0, 0.01, 0.3, 1.0, 2.0, 10.0, 50.0] {
        let z0: Real = 0.03;
        let expected = SPEED * ((height + z0) / z0).ln() / ((10.0 + z0) / z0).ln();
        let got = wind.at(Vec3::new(3.0, height, -8.0), 5.0).x;
        assert!((got - expected).abs() < 1e-12 * SPEED, "{height}: {got}");
    }
}

#[test]
fn gusts_travel_with_the_wind() {
    let wind = Wind::new(spec(5)).unwrap();
    for i in 0..100 {
        let s = Real::from(i);
        let p = Vec3::new(2.0 * s, 0.1 * s, -s);
        let later = wind.at(p + Vec3::X * SPEED * 1.7, 0.3 * s + 1.7);
        assert!((later - wind.at(p, 0.3 * s)).length() < 1e-12 * SPEED);
    }
    let pulse = Wind::new(WindSpec {
        turbulence: 0.0,
        gusts: vec![Gust {
            shape: GustShape::Pulse,
            wind: Vec3::X * 6.0,
            velocity: Vec3::X * 12.0,
            arrival: 1.0,
            length: 24.0,
            height: 30.0,
        }],
        ..spec(1)
    })
    .unwrap();
    let dt = 1.0 / 240.0;
    let peak = |x: Real| {
        let speed = |n: &u32| pulse.at(Vec3::X * x, Real::from(*n) * dt).x;
        let n = (0..4800).max_by(|a, b| speed(a).total_cmp(&speed(b)));
        Real::from(n.unwrap()) * dt
    };
    for (x, expected) in [(0.0, 2.0), (30.0, 4.5), (90.0, 9.5)] {
        assert!((peak(x) - expected).abs() <= dt, "{x} m: {}", peak(x));
    }
}

#[test]
fn a_seed_repeats_and_another_differs() {
    let at = |seed| {
        Wind::new(spec(seed))
            .unwrap()
            .at(Vec3::new(1.0, 2.0, 3.0), 4.0)
    };
    assert_eq!(at(7), at(7));
    assert!((at(7) - at(8)).length() > 1e-3);
}

#[test]
fn bad_settings_are_refused() {
    let good = spec(1);
    let bad = [
        WindSpec {
            mean: Vec3::new(1.0, 1.0, 0.0),
            ..good.clone()
        },
        WindSpec {
            up: Vec3::Y * 2.0,
            ..good.clone()
        },
        WindSpec {
            waves: 257,
            ..good.clone()
        },
        WindSpec {
            waves: 0,
            ..good.clone()
        },
        WindSpec {
            turbulence: Real::NAN,
            ..good.clone()
        },
        WindSpec {
            reference_height: 0.0,
            ..good.clone()
        },
    ];
    for spec in bad {
        assert!(Wind::new(spec.clone()).is_err(), "{spec:?}");
    }
    assert!(Wind::new(good).is_ok());
}

/// Real and imaginary parts of the discrete Fourier transform of a power of two samples.
fn fourier(v: &[Real]) -> Vec<[Real; 2]> {
    if v.len() == 1 {
        return vec![[v[0], 0.0]];
    }
    let half = |odd: usize| fourier(&v.iter().skip(odd).step_by(2).copied().collect::<Vec<_>>());
    let (even, odd) = (half(0), half(1));
    let n = v.len();
    (0..n)
        .map(|i| {
            let (s, c) = (-2.0 * PI * i as Real / n as Real).sin_cos();
            let (a, b) = (even[i % (n / 2)], odd[i % (n / 2)]);
            [a[0] + c * b[0] - s * b[1], a[1] + c * b[1] + s * b[0]]
        })
        .collect()
}

const COUNT: usize = 4096;
const DT: Real = 0.025;

/// Transforms of the three components over time at a fixed point, weighted by a Hann window.
fn series(wind: &Wind, point: Vec3) -> [Vec<[Real; 2]>; 3] {
    let mut v = [const { Vec::new() }; 3];
    for i in 0..COUNT {
        let window = (8.0f64 / 3.0).sqrt() * (PI * i as Real / COUNT as Real).sin().powi(2);
        let sample = gusts(wind, point, i as Real * DT);
        for (list, s) in v.iter_mut().zip(sample) {
            list.push(s * window);
        }
    }
    v.map(|v| fourier(&v))
}

/// Real part of the cross power in bands of wave number along the wind times eddy length.
fn bands(a: &[[Real; 2]], b: &[[Real; 2]], edges: &[Real]) -> Vec<Real> {
    let mut out = vec![0.0; edges.len() - 1];
    for i in 1..COUNT / 2 {
        let k = 2.0 * PI * i as Real / (COUNT as Real * DT * SPEED) * LENGTH;
        if let Some(n) = edges.windows(2).position(|e| k >= e[0] && k < e[1]) {
            let power = a[i][0] * b[i][0] + a[i][1] * b[i][1];
            out[n] += 2.0 * power / (COUNT * COUNT) as Real;
        }
    }
    out
}

/// Without shear the spectra along and across are von Kármán's.
#[test]
fn unsheared_turbulence_has_von_karmans_spectra() {
    let edges = [0.3, 0.6, 1.2, 2.4, 4.8, 9.6];
    let along = |k: Real| (1.0 + k * k).powf(-5.0 / 6.0);
    let across = |k: Real| (3.0 + 8.0 * k * k) / 6.0 * (1.0 + k * k).powf(-11.0 / 6.0);
    // Both integrate to the same variance over all wave numbers.
    let total: Real = (0..2_000_000)
        .map(|i| along((Real::from(i) + 0.5) * 1e-3) * 1e-3)
        .sum::<Real>()
        + 1.5 * 2000.0f64.powf(-2.0 / 3.0);
    let mut sums = [[0.0; 5]; 3];
    for seed in 0..64 {
        let wind = Wind::new(WindSpec {
            shear: 0.0,
            ..spec(seed)
        })
        .unwrap();
        let v = series(&wind, Vec3::Y * HIGH);
        for (sum, v) in sums.iter_mut().zip(&v) {
            for (s, b) in sum.iter_mut().zip(bands(v, v, &edges)) {
                *s += b / 64.0;
            }
        }
    }
    // The field has the strength asked for within its band, which holds this share.
    let share = 1.0 - 1.5 * 1.452_76 * 60.0f64.powf(-2.0 / 3.0) / 1.5;
    for (n, e) in edges.windows(2).enumerate() {
        let part = |f: &dyn Fn(Real) -> Real| {
            let step = (e[1] - e[0]) / 1000.0;
            (0..1000)
                .map(|i| f(e[0] + step * (Real::from(i) + 0.5)) * step)
                .sum::<Real>()
                / total
                / share
        };
        for (sum, expected) in sums
            .iter()
            .zip([part(&along), part(&across), part(&across)])
        {
            let ratio = sum[n] / expected;
            println!("band {e:?} measured / formula {ratio:.3}");
            assert!((ratio - 1.0).abs() < 0.2, "band {e:?}: {ratio}");
        }
    }
}

/// Sum of `work` over the seeds, on four threads.
fn over_seeds<const N: usize>(seeds: u64, work: impl Fn(&Wind) -> [Real; N] + Sync) -> [Real; N] {
    let part = |first: u64| {
        let mut sum = [0.0; N];
        for seed in (first..seeds).step_by(4) {
            let values = work(&Wind::new(spec(seed)).unwrap());
            sum.iter_mut().zip(values).for_each(|(s, v)| *s += v);
        }
        sum
    };
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4).map(|n| scope.spawn(move || part(n))).collect();
        let mut sum = [0.0; N];
        for thread in threads {
            let values = thread.join().unwrap();
            sum.iter_mut().zip(values).for_each(|(s, v)| *s += v);
        }
        sum
    })
}

/// Variances across and up over that along the wind, and the covariance of the last two, from a
/// separate Monte Carlo evaluation of the tensor.
const RATIOS: [Real; 3] = [1.5133 / 3.0069, 0.7758 / 3.0069, -0.7569 / 3.0069];

#[test]
fn turbulence_has_the_strength_of_manns_tensor() {
    let sum = over_seeds(64, |wind| {
        let mut sum = [0.0; 4];
        for i in 0..2000 {
            let part = |k: Real| (Real::from(i) * k).fract() * 1e5;
            let p = Vec3::new(part(0.618_034), HIGH + part(0.754_878), part(0.569_840));
            let [u, v, w] = gusts(wind, p, 0.0);
            for (s, value) in sum.iter_mut().zip([u * u, v * v, w * w, u * w]) {
                *s += value / 2000.0 / 64.0;
            }
        }
        sum
    });
    println!("variances and covariance over the asked variance along the wind {sum:.3?}");
    let expected = [1.0, RATIOS[0], RATIOS[1], RATIOS[2]];
    for ((got, expected), limit) in sum.iter().zip(expected).zip([0.05, 0.08, 0.05, 0.08]) {
        assert!((got / expected - 1.0).abs() < limit, "{got} for {expected}");
    }
}

/// Band edges in wave number times eddy length, and values of the separate evaluation for the
/// wind along, across and up.
const EDGES: [Real; 5] = [0.1, 0.3, 1.0, 3.0, 10.0];
const POWER: [[Real; 3]; 4] = [
    [0.2492, 0.0696, 0.0260],
    [0.2228, 0.1303, 0.0548],
    [0.1141, 0.1312, 0.0669],
    [0.0596, 0.0817, 0.0607],
];
/// Separation across the wind and up (m) with the correlation in each band.
const CORRELATION: [([Real; 2], [[Real; 3]; 4]); 4] = [
    (
        [2.0, 0.0],
        [
            [0.899, 0.957, 0.797],
            [0.740, 0.897, 0.692],
            [0.376, 0.736, 0.487],
            [0.023, 0.338, 0.181],
        ],
    ),
    (
        [0.0, 2.0],
        [
            [0.943, 0.912, 0.910],
            [0.823, 0.786, 0.851],
            [0.458, 0.434, 0.674],
            [-0.002, -0.046, 0.292],
        ],
    ),
    (
        [5.0, 0.0],
        [
            [0.617, 0.849, 0.493],
            [0.222, 0.616, 0.294],
            [-0.094, 0.250, 0.092],
            [-0.008, 0.005, 0.007],
        ],
    ),
    (
        [0.0, 5.0],
        [
            [0.793, 0.745, 0.743],
            [0.466, 0.334, 0.581],
            [-0.006, -0.209, 0.242],
            [-0.021, -0.056, 0.015],
        ],
    ),
];

#[test]
fn turbulence_has_manns_spectra_and_correlation() {
    const SEEDS: u64 = 256;
    let sums = over_seeds(SEEDS, |wind| {
        let mut out = [0.0; 60];
        let base = Vec3::Y * HIGH;
        let here = series(wind, base);
        for axis in 0..3 {
            for (n, b) in bands(&here[axis], &here[axis], &EDGES)
                .into_iter()
                .enumerate()
            {
                out[3 * n + axis] = b;
            }
        }
        for (s, ([across, up], _)) in CORRELATION.iter().enumerate() {
            let there = series(wind, base + Vec3::new(0.0, *up, -*across));
            for axis in 0..3 {
                let cross = bands(&here[axis], &there[axis], &EDGES);
                for (n, b) in cross.into_iter().enumerate() {
                    out[12 * (s + 1) + 3 * n + axis] = b;
                }
            }
        }
        out
    });
    let mut faults = Vec::new();
    for n in 0..4 {
        for axis in 0..3 {
            let power = sums[3 * n + axis];
            let ratio = power / SEEDS as Real / POWER[n][axis];
            println!("band {n} component {axis}: power {ratio:.3} of Mann's");
            if (ratio - 1.0).abs() > 0.2 {
                faults.push(format!("band {n} component {axis}: power ratio {ratio:.3}"));
            }
            for (s, (apart, expected)) in CORRELATION.iter().enumerate() {
                let got = sums[12 * (s + 1) + 3 * n + axis] / power;
                let expected = expected[n][axis];
                println!("    {apart:?} m: correlation {got:.3}, Mann {expected:.3}");
                if (got - expected).abs() > 0.08 {
                    faults.push(format!(
                        "band {n} component {axis} {apart:?}: {got:.3} for {expected:.3}"
                    ));
                }
            }
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

/// Height over the ground (m), then variance along the wind, across it and up and the
/// covariance of the first and the last, over the variance along the wind far above; from a
/// separate evaluation of the tensor with the flow that keeps the ground closed.
const NEAR_GROUND: [(Real, [Real; 4]); 4] = [
    (0.0, [1.1141, 0.6472, 0.0, 0.0]),
    (0.5, [1.0400, 0.5447, 0.0689, -0.0506]),
    (2.0, [1.0152, 0.4960, 0.1605, -0.1205]),
    (10.0, [1.0049, 0.4958, 0.2368, -0.2130]),
];

#[test]
fn turbulence_near_the_ground_lies_flat() {
    let sum = over_seeds(64, |wind| {
        let mut sum = [0.0; 16];
        for (n, (height, _)) in NEAR_GROUND.iter().enumerate() {
            for i in 0..1000 {
                let part = |k: Real| (Real::from(i) * k).fract() * 1e5;
                let p = Vec3::new(part(0.618_034), *height, part(0.569_840));
                let [u, v, w] = gusts(wind, p, 0.0);
                for (j, value) in [u * u, v * v, w * w, u * w].into_iter().enumerate() {
                    sum[4 * n + j] += value / 1000.0 / 64.0;
                }
            }
        }
        sum
    });
    for ((height, expected), got) in NEAR_GROUND.iter().zip(sum.chunks(4)) {
        println!("{height} m: {got:.3?} for {expected:.3?}");
        for ((got, expected), limit) in got.iter().zip(expected).zip([0.05, 0.04, 0.02, 0.02]) {
            assert!(
                (got - expected).abs() < limit,
                "{height} m: {got} for {expected}"
            );
        }
    }
}

#[test]
fn a_lull_takes_two_thirds_of_the_wind_at_every_height() {
    let wind = Wind::new(WindSpec {
        turbulence: 0.0,
        gusts: vec![Gust {
            shape: GustShape::Pulse,
            wind: Vec3::NEG_X * 6.0,
            velocity: Vec3::X * 9.0,
            arrival: 0.0,
            length: 90.0,
            height: 60.0,
        }],
        ..WindSpec::new(Vec3::X * 9.0, Vec3::Y)
    })
    .unwrap();
    // Half the length has passed after 5 s at the origin and 1 s later 9 m downwind.
    for (x, time) in [(0.0, 5.0), (9.0, 6.0)] {
        for height in [0.1, 0.3, 1.0, 3.0, 10.0, 30.0] {
            let p = Vec3::new(x, height, 0.0);
            let (air, mean) = (wind.at(p, time).x, wind.mean(p).x);
            println!("{height} m: {air:.2} of {mean:.2} m/s");
            assert!(
                air > 0.33 * mean && air < 0.55 * mean,
                "{height} m: {air} of {mean}"
            );
        }
        let hub = wind.at(Vec3::new(x, 10.0, 0.0), time).x;
        assert!((hub - 3.0).abs() < 0.2, "{hub}");
    }
}
