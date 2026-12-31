use molla_math::Real;
use molla_terrain::{Column, Field, Ground, Layer, Slope, Surface};

const SLOPE: Slope = Slope {
    angle: 0.5,
    wall: 0.02,
};

fn field(level: Real) -> Field {
    let layer = |thickness, kind| Layer {
        thickness,
        density: 1400.0,
        loose_density: 1200.0,
        kind,
    };
    let ground = Ground {
        surface: Surface::Flat(level),
        layers: vec![layer(0.2, 1), layer(0.4, 2)],
    };
    Field::new([0.0; 2], 0.05, [100, 80], ground).unwrap()
}

/// Works the field for `steps` steps that follow from the number of each step.
fn work(f: &mut Field, from: u32, steps: u32) {
    for n in from..from + steps {
        let c = Column(n.wrapping_mul(2_654_435_761) % 8000);
        match n % 5 {
            0 => f.press(c, Real::from(n % 83) * 1e-3).unwrap(),
            1 => f.add(c, 500_000 + n * 1000, 1 + (n % 2) as u8).unwrap(),
            2 => assert!(f.take(c, 90_000).is_ok()),
            3 => f.set_creep(c, 1e-3).unwrap(),
            _ => assert!(
                f.push(c, 70_000, &[(Column(n), 2), (Column(n + 1), 3)])
                    .is_ok()
            ),
        }
        f.settle(&SLOPE, &[c], 1).unwrap();
    }
}

fn same(a: &Field, b: &Field) {
    assert_eq!(
        (a.total(), a.ledger(), a.at_rest()),
        (b.total(), b.ledger(), b.at_rest())
    );
    for c in (0..8000).map(Column) {
        assert_eq!(a.surface(c).to_bits(), b.surface(c).to_bits());
        assert_eq!((a.footing(c), a.units(c)), (b.footing(c), b.units(c)));
    }
}

#[test]
fn a_restored_field_goes_on_bit_for_bit() {
    let mut a = field(0.1);
    work(&mut a, 1, 300);
    assert!(!a.at_rest());
    let saved = a.save();
    work(&mut a, 301, 200);
    let mut b = field(0.1);
    work(&mut b, 900, 40);
    b.restore(&saved).unwrap();
    assert_eq!(b.save(), saved);
    work(&mut b, 301, 200);
    same(&a, &b);
    let ((x, seen), (y, other)) = (a.changed(0), b.changed(0));
    assert_eq!(x, y);
    assert!(seen.eq(other));
}

#[test]
fn a_damaged_or_foreign_state_changes_nothing() {
    let mut a = field(0.1);
    work(&mut a, 1, 60);
    let saved = a.save();
    let mut b = field(0.1);
    work(&mut b, 200, 60);
    let before = b.clone();
    assert!(b.restore(&saved[..saved.len() - 1]).is_err());
    assert!(b.restore(&saved[..100]).is_err());
    let mut longer = saved.clone();
    longer.push(0);
    assert!(b.restore(&longer).is_err());
    let mut layout = saved.clone();
    layout[0] = 9;
    assert!(b.restore(&layout).is_err());
    let mut kind = saved.clone();
    kind[56 + 24 + 28] = 200;
    assert!(b.restore(&kind).is_err());
    same(&b, &before);
    assert!(field(0.2).restore(&saved).is_err());
    b.restore(&saved).unwrap();
    same(&a, &b);
}
