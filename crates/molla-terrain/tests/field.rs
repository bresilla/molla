use molla_math::Real;
use molla_terrain::{Column, ColumnLayer, Field, Ground, Layer, Slope, Surface, TILE, UNIT_MASS};

const DARK: Layer = Layer {
    thickness: 0.25,
    density: 1250.0,
    loose_density: 1000.0,
    kind: 3,
};
const LIGHT: Layer = Layer {
    thickness: 0.35,
    density: 1500.0,
    loose_density: 1200.0,
    kind: 7,
};

fn ground(surface: Surface) -> Ground {
    Ground {
        surface,
        layers: vec![DARK, LIGHT],
    }
}

fn field(size: [usize; 2]) -> Field {
    Field::new([-1.0, 2.0], 0.05, size, ground(Surface::Flat(0.3))).unwrap()
}

/// Whole numbers below `n` from a fixed start (xorshift).
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

const SLOPE: Slope = Slope {
    angle: 0.5,
    wall: 0.05,
};

fn balance(f: &Field, given: u64) {
    let l = f.ledger();
    assert_eq!(f.total() + l.taken, given + l.added, "units went astray");
}

#[test]
fn untouched_ground_takes_one_table_entry_per_tile() {
    let f = Field::new([0.0; 2], 0.05, [8000, 10000], ground(Surface::Flat(0.0))).unwrap();
    let mut layers = Vec::new();
    for c in (0..80_000_000).step_by(100_003).map(Column) {
        assert_eq!(f.surface(c), 0.0);
        assert_eq!(f.footing(c).plastic, 0.0);
        f.layers(c, &mut layers);
        assert!(f.units(c) > 0 && layers.len() >= 2);
    }
    assert_eq!(f.touched_tiles(), 0);
    assert!(f.bytes() <= 500_000, "{} bytes", f.bytes());
    let mass = Field::mass(f.total());
    let want = 80e6 * 0.05 * 0.05 * (0.25 * 1250.0 + 0.35 * 1500.0);
    assert!((mass / want - 1.0).abs() < 1e-6, "{mass} kg against {want}");
}

#[test]
#[ignore = "takes a quarter of a gigabyte"]
fn two_hectares_all_touched_stay_below_a_quarter_gigabyte() {
    let mut f = field([4000, 2000]);
    let all: Vec<Column> = (0..2000)
        .step_by(TILE)
        .flat_map(|k| (0..4000).step_by(TILE).map(move |i| (i, k)))
        .map(|(i, k)| f.column(i, k).unwrap())
        .collect();
    f.touch(&all).unwrap();
    println!("{} tiles, {} bytes", f.touched_tiles(), f.bytes());
    assert_eq!(f.touched_tiles(), 125 * 63);
    assert!(f.bytes() <= 250_000_000, "{} bytes", f.bytes());
}

#[test]
fn pressing_keeps_the_mass_and_makes_soil_denser() {
    let mut f = field([70, 40]);
    let given = f.total();
    let c = f.column(40, 35).unwrap();
    f.press(c, 0.06).unwrap();
    assert_eq!(f.total(), given);
    assert!((f.surface(c) - 0.24).abs() < 1e-15);
    assert_eq!(f.footing(c).plastic, 0.06);
    assert_eq!(f.footing(c).level, 0.3);
    let mut layers = Vec::new();
    f.layers(c, &mut layers);
    let density = |l: &ColumnLayer| Real::from(l.units) * UNIT_MASS / (0.0025 * l.thickness);
    assert!((density(&layers[0]) / (1250.0 / 0.8) - 1.0).abs() < 1e-5);
    assert!((density(layers.last().unwrap()) / 1500.0 - 1.0).abs() < 1e-5);
    assert_eq!(f.touched_tiles(), 1);
    assert_eq!(f.surface(f.column(41, 35).unwrap()), 0.3);
}

#[test]
fn layers_add_up_to_the_column() {
    let mut dice = Dice(41);
    let mut f = field([64, 64]);
    let mut layers = Vec::new();
    for _ in 0..4000 {
        let c = Column(dice.below(64 * 64) as u32);
        match dice.below(4) {
            0 => f.press(c, dice.below(150) as Real * 1e-3).unwrap(),
            1 => f.add(c, dice.below(90_000) as u32, 3).unwrap(),
            2 => f.add(c, dice.below(90_000) as u32, 7).unwrap(),
            _ => assert!(f.take(c, dice.below(200_000) as u32).is_ok()),
        }
        f.layers(c, &mut layers);
        let units: u64 = layers.iter().map(|l| u64::from(l.units)).sum();
        let thick: Real = layers.iter().map(|l| l.thickness).sum();
        assert_eq!(units, f.units(c));
        let want = f.surface(c) - f.given(c) + 0.6;
        assert!((thick - want).abs() < 1e-9, "{thick} m against {want}");
        assert!(layers.iter().all(|l| l.thickness >= 0.0));
    }
}

#[test]
fn no_unit_goes_astray_in_a_hundred_thousand_changes() {
    let mut dice = Dice(7);
    let mut f = field([90, 70]);
    let given = f.total();
    for n in 0..100_000 {
        let c = Column(dice.below(90 * 70) as u32);
        let units = dice.below(60_000) as u32;
        match dice.below(5) {
            0 => f.press(c, dice.below(120) as Real * 1e-3).unwrap(),
            1 => f.add(c, units, [3, 7][dice.below(2) as usize]).unwrap(),
            2 => assert!(f.take(c, units).unwrap() <= units),
            3 => {
                let to = [1, 5, 11].map(|n| (Column((c.0 + n) % (90 * 70)), 3 * n + 1));
                assert!(f.push(c, units, &to).unwrap() <= units);
            }
            _ => {
                let closed = [c, Column(c.0 / 2)];
                f.settle(&SLOPE, &closed, 1 + n % 3).unwrap();
            }
        }
        if n % 997 == 0 {
            balance(&f, given);
        }
    }
    balance(&f, given);
    assert!(f.ledger().changed_kind > 0);
}

#[test]
fn loose_soil_in_a_rut_gives_the_old_depth_back() {
    let mut f = field([20, 20]);
    let c = f.column(5, 5).unwrap();
    f.press(c, 0.05).unwrap();
    let units = (0.02 * 0.0025 * 1000.0 / UNIT_MASS) as u32;
    f.add(c, units, 3).unwrap();
    assert!((f.cover(c) - 0.02).abs() < 1e-6);
    assert!((f.footing(c).plastic - 0.034).abs() < 1e-6);
    assert!((f.surface(c) - 0.27).abs() < 1e-6);
    f.press(c, 0.05).unwrap();
    assert_eq!((f.cover(c), f.footing(c).plastic), (0.0, 0.05));
    let digged = (0.01 * 0.0025 * 1250.0 / UNIT_MASS) as u32;
    assert_eq!(f.take(c, digged).unwrap(), digged);
    assert_eq!(f.footing(c).plastic, 0.05);
    assert!((f.surface(c) - 0.24).abs() < 1e-6);
}

#[test]
fn full_columns_and_full_memory_are_refused_without_a_trace() {
    let mut f = field([80, 20]);
    let c = f.column(3, 3).unwrap();
    f.add(c, u32::MAX, 3).unwrap();
    let before = (f.total(), f.ledger(), f.surface(c), f.changed(0).0);
    assert!(f.add(c, 1, 3).is_err());
    assert!(f.press(c, 0.01).is_err());
    assert!(f.add(c, 0, 9).is_err());
    assert!(f.press(Column(1600), 0.0).is_err());
    assert!(f.press(c, Real::NAN).is_err());
    let after = (f.total(), f.ledger(), f.surface(c), f.changed(0).0);
    assert_eq!(before, after);

    f.set_limit(f.bytes());
    let far = [f.column(40, 3).unwrap(), f.column(79, 19).unwrap()];
    assert!(f.touch(&far).is_err());
    assert!(f.press(far[0], 0.01).is_err());
    assert_eq!(f.touched_tiles(), 1);
    assert_eq!(f.surface(far[0]), 0.3);
}

#[test]
fn every_reader_sees_every_changed_tile_once() {
    let mut dice = Dice(99);
    let mut f = field([200, 130]);
    let mut readers = [(0u64, 1usize), (0, 7)];
    let mut due: [Vec<[usize; 2]>; 2] = Default::default();
    for n in 1..400 {
        let c = Column(dice.below(200 * 130) as u32);
        f.press(c, 0.01).unwrap();
        let [i, k] = f.steps(c);
        for (r, (seen, every)) in readers.iter_mut().enumerate() {
            due[r].push([i / TILE, k / TILE]);
            if n % *every == 0 {
                let (now, tiles) = f.changed(*seen);
                let mut got: Vec<_> = tiles.collect();
                *seen = now;
                got.sort_unstable();
                due[r].sort_unstable();
                due[r].dedup();
                assert_eq!(got, due[r]);
                due[r].clear();
            }
        }
    }
    assert_eq!(f.tile_columns([6, 4]), [192..200, 128..130]);
}

#[test]
fn surfaces_on_a_coarse_grid_are_bilinear() {
    let coarse = Surface::Coarse {
        origin: [0.0, 0.0],
        spacing: 1.0,
        size: [3, 2],
        heights: vec![0.0, 1.0, 1.0, 2.0, 3.0, 5.0],
    };
    let f = Field::new([0.0; 2], 0.25, [13, 5], ground(coarse)).unwrap();
    let at = |i, k| f.given(f.column(i, k).unwrap());
    assert_eq!(
        [at(0, 0), at(4, 0), at(2, 2), at(6, 4)],
        [0.0, 1.0, 1.5, 4.0]
    );
    assert_eq!(at(12, 4), 5.0);
    assert_eq!(f.height(0.125, 0.0), Some(0.125));
    assert_eq!(f.height(3.01, 0.0), None);
    assert_eq!(f.nearest(0.13, 0.0), f.column(1, 0));
    assert_eq!(f.nearest(-0.2, 0.0), None);
}

#[test]
fn impossible_fields_are_refused() {
    let new = |s, size, ground| Field::new([0.0; 2], s, size, ground).is_err();
    let flat = || ground(Surface::Flat(0.0));
    assert!(new(0.0, [4, 4], flat()));
    assert!(new(0.05, [0, 4], flat()));
    assert!(new(1e-4, [4, 4], flat()));
    assert!(new(3.0, [4, 4], flat()));
    assert!(new(0.05, [70_000, 70_000], flat()));
    assert!(new(0.05, [2, 2], ground(Surface::Every(vec![0.0; 3]))));
    let layers = |layers| Ground {
        surface: Surface::Flat(0.0),
        layers,
    };
    assert!(new(0.05, [2, 2], layers(vec![])));
    let swollen = Layer {
        loose_density: 1300.0,
        ..DARK
    };
    assert!(new(0.05, [2, 2], layers(vec![swollen])));
    let twin = Layer { kind: 3, ..LIGHT };
    assert!(new(0.05, [2, 2], layers(vec![DARK, twin])));
}
