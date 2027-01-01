use molla_math::Real;
use molla_terrain::{Column, Field, Ground, Layer, Slope, Surface, UNIT_MASS};

const SAND: Layer = Layer {
    thickness: 0.6,
    density: 1600.0,
    loose_density: 1450.0,
    kind: 0,
};
const LOAM: Layer = Layer {
    thickness: 0.6,
    density: 1250.0,
    loose_density: 1000.0,
    kind: 1,
};
const AROUND: [[isize; 2]; 4] = [[1, 0], [0, 1], [1, 1], [1, -1]];

fn field(spacing: Real, size: [usize; 2], layer: Layer) -> Field {
    let ground = Ground {
        surface: Surface::Flat(0.0),
        layers: vec![layer],
    };
    Field::new([0.0; 2], spacing, size, ground).unwrap()
}

fn rest(f: &mut Field, slope: &Slope) {
    for _ in 0..40_000 {
        if f.at_rest() {
            return;
        }
        f.settle(slope, &[], 10).unwrap();
    }
    panic!("the soil never came to rest");
}

/// Heap of a tenth of a cubic metre poured on the middle column.
fn heap(spacing: Real, slope: &Slope) -> (Field, usize) {
    let n = (2.2 / spacing) as usize | 1;
    let mut f = field(spacing, [n, n], SAND);
    let given = f.total();
    let c = f.column(n / 2, n / 2).unwrap();
    let units = (0.1 * SAND.loose_density / UNIT_MASS / 100.0) as u32;
    for _ in 0..100 {
        f.add(c, units, 0).unwrap();
        f.settle(slope, &[], 20).unwrap();
    }
    rest(&mut f, slope);
    assert_eq!(f.total(), given + 100 * u64::from(units));
    (f, n)
}

fn heights(f: &Field) -> Vec<Real> {
    let [nx, nz] = f.size();
    (0..nx * nz).map(|c| f.surface(Column(c as u32))).collect()
}

/// Steepest angles between neighbours and of the gradient, degrees.
fn steepest(f: &Field) -> [Real; 2] {
    let ([nx, nz], h, s) = (f.size(), heights(f), f.spacing());
    let at = |i: usize, k: usize| h[k * nx + i];
    let mut worst: [Real; 2] = [0.0; 2];
    for k in 1..nz - 1 {
        for i in 1..nx - 1 {
            for [di, dk] in AROUND {
                let o = at(i.wrapping_add_signed(di), k.wrapping_add_signed(dk));
                let away = s * ((di * di + dk * dk) as Real).sqrt();
                worst[0] = worst[0].max(((at(i, k) - o).abs() / away).atan());
            }
            let slope = (at(i + 1, k) - at(i - 1, k)).hypot(at(i, k + 1) - at(i, k - 1));
            worst[1] = worst[1].max((slope / (2.0 * s)).atan());
        }
    }
    worst.map(Real::to_degrees)
}

#[test]
fn a_poured_heap_stands_at_the_limit_as_an_octagon() {
    let slope = Slope {
        angle: 30.0_f64.to_radians(),
        wall: 0.0,
    };
    for spacing in [0.05, 0.02] {
        let (f, n) = heap(spacing, &slope);
        let top = f.surface(f.column(n / 2, n / 2).unwrap());
        let want = (0.3 * slope.angle.tan().powi(2) / (2.0 * 2.0_f64.sqrt())).cbrt();
        let [pair, gradient] = steepest(&f);
        println!("{spacing} m: top {top} of {want} m, slopes {pair} and {gradient} degrees");
        assert!((top / want - 1.0).abs() < 0.04, "{top} m against {want}");
        assert!(pair < 30.5 && pair > 29.0, "{pair}");
        assert!(gradient < 32.5, "{gradient}");
        let h = heights(&f);
        for k in 0..n {
            for i in 0..n {
                let v = h[k * n + i].to_bits();
                assert_eq!(v, h[k * n + n - 1 - i].to_bits());
                assert_eq!(v, h[i * n + k].to_bits());
            }
        }
    }
}

/// The same work on a mirrored and a quarter-turned field leaves the same heights there.
#[test]
fn no_direction_is_preferred() {
    const N: u32 = 75;
    let maps: [fn(u32, u32) -> (u32, u32); 3] =
        [|i, k| (i, k), |i, k| (N - 1 - i, k), |i, k| (N - 1 - k, i)];
    let slope = Slope {
        angle: 0.5,
        wall: 0.03,
    };
    let results = maps.map(|map| {
        let ground = Ground {
            surface: Surface::Flat(0.0),
            layers: vec![
                Layer {
                    thickness: 0.2,
                    ..SAND
                },
                LOAM,
            ],
        };
        let mut f = Field::new([0.0; 2], 0.05, [N as usize; 2], ground).unwrap();
        let mut seed = 12345u32;
        let mut next = |n: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % n
        };
        for _ in 0..300 {
            let (i, k) = (3 + next(N - 6), 3 + next(N - 6));
            let at = |f: &Field, i: u32, k: u32| {
                let (i, k) = map(i, k);
                f.column(i as usize, k as usize).unwrap()
            };
            let c = at(&f, i, k);
            let units = next(700_000);
            match next(4) {
                0 => f.press(c, Real::from(next(90)) * 1e-3).unwrap(),
                1 => f.add(c, units, next(2) as u8).unwrap(),
                2 => assert!(f.take(c, units).is_ok()),
                _ => {
                    let to = [
                        (at(&f, i + 1, k), 5),
                        (at(&f, i, k - 1), 9),
                        (at(&f, i - 2, k + 1), 2),
                    ];
                    assert!(f.push(c, units, &to).is_ok());
                }
            }
            f.settle(&slope, &[c], 3).unwrap();
        }
        rest(&mut f, &slope);
        let mut out = Vec::new();
        for k in 0..N {
            for i in 0..N {
                let (i, k) = map(i, k);
                let c = f.column(i as usize, k as usize).unwrap();
                out.push((f.surface(c).to_bits(), f.units(c)));
            }
        }
        (out, f.ledger())
    });
    assert_eq!(results[0], results[1]);
    assert_eq!(results[0], results[2]);
}

/// A step of firm soil half a metre high.
fn step() -> Field {
    let mut f = field(0.05, [40, 12], LOAM);
    let units = (0.5 * 0.0025 * LOAM.density / UNIT_MASS) as u32;
    for k in 0..12 {
        for i in 0..20 {
            let c = f.column(i, k).unwrap();
            assert_eq!(f.take(c, units).unwrap(), units);
        }
    }
    f
}

#[test]
fn an_edge_of_firm_soil_stands_up_to_its_height() {
    let slope = |wall| Slope { angle: 0.52, wall };
    let mut f = step();
    let before = heights(&f);
    let done = f.settle(&slope(1.0), &[], 50).unwrap();
    assert_eq!(done.moved, 0);
    assert!(f.at_rest());
    assert_eq!(heights(&f), before);

    let mut f = step();
    let total = f.total();
    rest(&mut f, &slope(0.2));
    assert_eq!(f.total(), total);
    let mut highest: Real = 0.0;
    for k in 0..12 {
        for i in 0..39 {
            let (a, b) = (f.column(i, k).unwrap(), f.column(i + 1, k).unwrap());
            let firm = f.surface(b) - f.cover(b);
            let edge = (firm - f.surface(a)).max(0.0);
            highest = highest.max(edge);
            let base = if edge > 0.0 { firm } else { f.surface(a) };
            let slip = f.surface(b) - base;
            assert!(slip <= 0.05 * 0.52_f64.tan() + 1e-5, "{slip} m at {i} {k}");
        }
    }
    println!("edge left {highest} m");
    assert!(highest <= 0.2 && highest > 0.1);
}

#[test]
fn closed_columns_neither_give_nor_take() {
    let slope = Slope {
        angle: 0.5,
        wall: 0.0,
    };
    let mut f = field(0.05, [21, 21], SAND);
    let shut: Vec<Column> = (0..21).map(|k| f.column(12, k).unwrap()).collect();
    let c = f.column(10, 10).unwrap();
    f.add(c, 6_000_000, 0).unwrap();
    f.press(shut[10], 0.04).unwrap();
    for _ in 0..200 {
        f.settle(&slope, &shut, 5).unwrap();
    }
    assert_eq!(f.surface(shut[10]), -0.04);
    assert_eq!(f.cover(shut[9]), 0.0);
    assert!(f.surface(f.column(11, 10).unwrap()) > 0.05);
    assert_eq!(f.cover(f.column(13, 10).unwrap()), 0.0);
    assert!(!f.at_rest());
    rest(&mut f, &slope);
    assert!(f.surface(shut[10]) > -0.03);
    assert!(f.cover(f.column(13, 10).unwrap()) > 0.0);
}

/// A wheel holds soil back beside columns that nothing has changed. Once it is gone, the soil
/// slips as if the wheel had never stood there.
#[test]
fn soil_that_waited_beside_closed_columns_slips_later() {
    let slope = Slope {
        angle: 0.5,
        wall: 0.0,
    };
    let mut f = field(0.05, [21, 21], SAND);
    let shut: Vec<Column> = (0..21).map(|k| f.column(12, k).unwrap()).collect();
    f.add(f.column(10, 10).unwrap(), 6_000_000, 0).unwrap();
    for _ in 0..200 {
        f.settle(&slope, &shut, 5).unwrap();
    }
    assert!(steepest(&f)[0] > 40.0);
    rest(&mut f, &slope);
    assert!(steepest(&f)[0] < 0.5_f64.to_degrees() + 0.1);
}

#[test]
fn pushing_shares_by_weight_and_keeps_the_rest() {
    let mut f = field(0.05, [30, 30], SAND);
    let c = |i: u32, k: u32| Column(k * 30 + i);
    let given = f.total();
    let to = [(c(4, 5), 3), (c(6, 5), 3), (c(5, 6), 1)];
    assert_eq!(f.push(c(5, 5), 1000, &to).unwrap(), 428 + 428 + 142);
    assert_eq!(f.total(), given);
    let each = f.units(c(0, 0));
    assert_eq!(f.units(c(5, 5)), each - 998);
    assert_eq!(f.units(c(4, 5)), each + 428);
    assert_eq!(f.surface(c(5, 5)), 0.0);
    assert_eq!(f.push(c(5, 5), 1000, &[]).unwrap(), 0);
    assert!(f.push(c(5, 5), 1000, &[(Column(900), 1)]).is_err());
    let much = f.push(c(9, 9), u32::MAX, &[(c(9, 10), 7)]).unwrap();
    assert_eq!(u64::from(much), each);
    assert_eq!(f.units(c(9, 9)), 0);
}
