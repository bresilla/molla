use molla_math::Real;
use molla_terrain::{Column, Field, Ground, Layer, Surface};

const FLOOR: Real = -0.2;

fn field() -> Field {
    let layer = Layer {
        thickness: 0.6,
        density: 1600.0,
        loose_density: 1450.0,
        kind: 0,
    };
    let ground = Ground {
        surface: Surface::Flat(0.0),
        layers: vec![layer],
    };
    let mut f = Field::new([0.0; 2], 0.05, [40, 8], ground).unwrap();
    f.press(Column(3), 0.03).unwrap();
    f.set_creep(Column(3), 0.004).unwrap();
    f.add(Column(5), 2_000_000, 0).unwrap();
    f
}

fn units(f: &Field, c: Column) -> u32 {
    let mut layers = Vec::new();
    f.above(c, FLOOR, &mut layers);
    layers.iter().map(|l| l.units).sum()
}

fn state(f: &Field, c: Column) -> (u64, Real, Real, [Real; 3]) {
    let p = f.footing(c);
    (
        f.units(c),
        f.surface(c),
        f.cover(c),
        [p.level, p.plastic, p.creep],
    )
}

#[test]
fn soil_above_a_height_is_what_lies_there() {
    let f = field();
    let per_metre = 1600.0 * 0.0025 / molla_terrain::UNIT_MASS;
    let plain = Real::from(units(&f, Column(0)));
    assert!((plain / (0.2 * per_metre) - 1.0).abs() < 1e-6);
    // Loose soil on top comes on top of that, pressed soil fills the same room with more.
    let covered = Real::from(units(&f, Column(5)));
    assert!((covered - plain - 2e6).abs() < 2.0);
    assert!(units(&f, Column(3)) > units(&f, Column(0)) - (0.03 * per_metre) as u32);
}

#[test]
fn a_buried_column_is_as_it_was() {
    let mut f = field();
    let total = f.total();
    for c in [0, 3, 5, 300].map(Column) {
        let before = state(&f, c);
        let n = units(&f, c);
        let dug = f.dig(c, n, FLOOR).unwrap();
        assert_eq!(f.total(), total - u64::from(n));
        assert!((f.surface(c) - FLOOR).abs() < 1e-12);
        f.bury(&dug).unwrap();
        assert_eq!(state(&f, c), before);
        assert_eq!(f.total(), total);
    }
}

#[test]
fn filling_takes_the_measured_height() {
    let mut f = field();
    let total = f.total();
    for (c, surface) in [(0, 0.0), (1, -0.02), (2, 0.01), (3, -0.03)] {
        let c = Column(c);
        let n = units(&f, c);
        f.dig(c, n, FLOOR).unwrap();
        f.fill(c, n, 0, surface).unwrap();
        assert!((f.surface(c) - surface).abs() < 1e-7, "{}", f.surface(c));
        assert_eq!(f.total(), total);
    }
    // Lower than given is pressed, higher is loose on top.
    assert!((f.footing(Column(1)).plastic - 0.02).abs() < 1e-6);
    assert_eq!(f.cover(Column(1)), 0.0);
    assert!(f.cover(Column(2)) > 0.05);
    assert!((f.footing(Column(3)).plastic - 0.03).abs() < 1e-3);
}

#[test]
fn a_column_gives_no_more_than_it_has() {
    let mut f = field();
    let all = f.units(Column(0)) as u32;
    let total = f.total();
    assert!(f.dig(Column(0), all + 1, FLOOR).is_err());
    assert!(f.fill(Column(0), u32::MAX, 0, 0.0).is_err());
    assert_eq!(f.total(), total);
}

#[test]
fn crumbled_soil_is_remembered() {
    let mut f = field();
    // It is counted in steps of a part in 8191 of a whole column.
    let off = f.units(Column(9)) / 8000;
    let pushed = f.push(Column(9), 500_000, &[(Column(10), 1)]).unwrap();
    assert!(f.crumbled(Column(10)).abs_diff(u64::from(pushed)) <= off);
    assert_eq!(f.crumbled(Column(9)), 0);
    // Pressed again it is firm but has still crumbled, and goes first when soil is taken.
    f.press(Column(10), 0.0).unwrap();
    assert_eq!(f.cover(Column(10)), 0.0);
    assert!(f.crumbled(Column(10)).abs_diff(u64::from(pushed)) <= off);
    let mut other = field();
    other.restore(&f.save()).unwrap();
    assert!(other.crumbled(Column(10)).abs_diff(u64::from(pushed)) <= off);
    let n = units(&f, Column(10));
    let before = state(&f, Column(10));
    let dug = f.dig(Column(10), n, FLOOR).unwrap();
    assert_eq!(f.crumbled(Column(10)), 0);
    f.bury(&dug).unwrap();
    assert!(f.crumbled(Column(10)).abs_diff(u64::from(pushed)) <= off);
    assert_eq!(state(&f, Column(10)), before);
    f.dig(Column(10), n, FLOOR).unwrap();
    f.fill(Column(10), n, 300_000, 0.0).unwrap();
    assert!(f.crumbled(Column(10)).abs_diff(300_000) <= off);
    f.take(Column(10), 100_000).unwrap();
    assert!(f.crumbled(Column(10)).abs_diff(200_000) <= off);
}
