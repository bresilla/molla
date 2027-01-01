//! Columns that turn into grains on the card and back.

#![cfg(feature = "gpu")]

use molla_granular::cpu::CpuGranular;
use molla_granular::ground::{Disturber, GrainHost, Look, Owners, Worked, WorkedConfig};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld};
use molla_terrain::{Column, Field, Ground, Layer, Surface};

const WIDE: f64 = 0.05;
const CELL: f32 = 0.025;
const SPACING: f32 = 0.0125;
const FRAME: f32 = 1.0 / 60.0;

fn bed() -> (Worked, Field, GranularWorld) {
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
    let field = Field::new([0.5 * WIDE; 2], WIDE, [32, 20], ground).unwrap();
    let sand = GranularMaterial::dry_sand();
    let mut config = WorkedConfig::new(CELL, SPACING, -0.2);
    config.block = 4;
    config.walls = [true; 2];
    let mut solver =
        GranularConfig::new([0.0, -0.3, 0.0], [1.6, 0.4, 1.0]).with_grain_spacing(SPACING);
    solver.cell_size = CELL;
    solver.max_particles = 1 << 19;
    let engine = molla_granular::engine().expect("this test needs a GPU adapter");
    (
        Worked::new(&field, config, &sand).unwrap(),
        field,
        GranularWorld::new(&engine, solver, sand).unwrap(),
    )
}

fn surfaces(f: &Field) -> Vec<f64> {
    (0..640).map(|c| f.surface(Column(c))).collect()
}

fn tool(blade: &Collider) -> Disturber {
    let (min, max) = blade.bounds(&[]).unwrap();
    Disturber {
        min: min.to_array(),
        max: max.to_array(),
        velocity: blade.linear_velocity,
        load: 0.0,
        load_rate: 0.0,
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn ground_that_nothing_moves_rests_as_it_was() {
    let (mut w, mut f, mut world) = bed();
    let (before, total) = (surfaces(&f), w.total(&f));
    let shape = ColliderShape::Box {
        half_extents: [0.05; 3],
    };
    let near = [tool(&Collider::new(shape, [0.8, 0.05, 0.5]))];
    for frame in 0..60 {
        let tools = if frame < 30 { &near[..] } else { &[] };
        w.wake(&mut f, &mut world, tools).unwrap();
        world.step(FRAME).unwrap();
        w.rest(&mut f, &mut world, tools, FRAME).unwrap();
        assert_eq!(w.total(&f), total);
    }
    let counts = w.counts();
    assert!(counts.woken > 0 && w.awake().count() == 0, "{counts:?}");
    assert_eq!(counts.untouched, counts.woken, "{counts:?}");
    assert!(surfaces(&f) == before);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn a_blade_leaves_a_furrow_in_the_columns() {
    let (mut w, mut f, mut world) = bed();
    let total = w.total(&f);
    let shape = ColliderShape::Box {
        half_extents: [0.03, 0.1, 0.1],
    };
    for frame in 0..150 {
        let x = 0.4 + 0.4 * FRAME * frame as f32;
        let blade = Collider::new(shape, [x.min(1.1), 0.04, 0.5])
            .with_velocity([if x < 1.1 { 0.4 } else { 0.0 }, 0.0, 0.0], [0.0; 3]);
        w.wake(&mut f, &mut world, &[tool(&blade)]).unwrap();
        assert_eq!(w.total(&f), total);
        world.set_colliders(&[blade]).unwrap();
        world.step(FRAME).unwrap();
        w.rest(&mut f, &mut world, &[tool(&blade)], FRAME).unwrap();
        assert_eq!(w.total(&f), total);
        if frame == 75 {
            let grains = world.stresses().unwrap();
            assert_eq!(grains.len(), world.moving());
            assert!(grains.iter().any(|g| g.stress.x_axis.x < -1000.0));
        }
    }
    let counts = w.counts();
    assert!(counts.packed > 0, "{counts:?}");
    let behind = f.nearest(0.55, 0.5).unwrap();
    assert!(!w.is_awake(0.55, 0.5));
    let depth = -f.surface(behind);
    assert!(depth > 0.02, "{depth} m, {counts:?}");
    // Grains that rolled onto ground at rest come back too.
    w.rest_all(&mut f, &mut world, true).unwrap();
    assert_eq!((world.moving(), f.total()), (0, total));
}

/// The card sums the pressure of the grains against the sides of a block as the processor does.
#[test]
#[ignore = "needs a GPU adapter"]
fn the_push_on_ground_is_summed_as_on_the_processor() {
    let (mut w, mut f, mut world) = bed();
    let blade = Collider::new(
        ColliderShape::Box {
            half_extents: [0.03, 0.1, 0.1],
        },
        [0.6, 0.0, 0.5],
    );
    w.wake(&mut f, &mut world, &[tool(&blade)]).unwrap();
    let grains: Vec<_> = world.stresses().unwrap();
    let mut cpu = CpuGranular::new(*world.config(), world.materials()[0]);
    cpu.add(&grains).unwrap();
    let side = 4.0 * WIDE;
    let owners = Owners {
        side,
        slack: 0.5 * CELL,
        awake: w.awake().collect(),
    };
    let look = Look {
        limit: 0.1,
        swing: 0.0,
        strip: 2.0 * CELL,
        fast: 0.05,
        dt: FRAME,
        renew: false,
    };
    let card = world.activity(&owners, look).unwrap();
    let host = cpu.activity(&owners, look).unwrap();
    assert!(!host.is_empty());
    assert_eq!(card.len(), host.len());
    let mut most = 0.0f32;
    for ((k, a), (l, b)) in card.iter().zip(&host) {
        assert_eq!((k, a.grains, a.fast), (l, b.grains, b.fast));
        for (p, q) in a.press.iter().flatten().zip(b.press.iter().flatten()) {
            most = most.max(q.abs());
            assert!((p - q).abs() < 1e-3 * q.abs() + 1.0, "{p} against {q} Pa");
        }
    }
    assert!(most > 1000.0, "{most} Pa");
}
