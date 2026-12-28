//! A thin blade in living ground: grains that wake beside it start without marks, and the tile it
//! stands in stays awake.
//!
//! Run with `make test-granular-thin`.

use glam::Vec3;
use molla_granular::ground::{
    GivenGround, GivenSurface, GroundLayer, LivingConfig, LivingGround, TileKey,
};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId};

const CELL: f32 = 0.02;
const FRAME: f32 = 1.0 / 60.0;
const SPEED: f32 = 0.5;

/// A blade 8 mm thick, 16 cm wide and 8 cm deep on its way along x through dry sand. Ground wakes
/// five cells around it, or far around it and never rests.
fn ploughed(always: bool) -> LivingGround {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let mut cfg = GranularConfig::new([-0.8, -0.28, -0.6], [0.8, 0.3, 0.6]);
    cfg.cell_size = CELL;
    cfg.max_particles = 1 << 20;
    let given = GivenGround {
        surface: GivenSurface::Flat(0.0),
        layers: vec![GroundLayer {
            thickness: 0.05,
            material: MaterialId(0),
            tag: 1,
        }],
        spacing: 0.5 * CELL,
        columns: 16,
        grains: 20,
        seed: 7,
    };
    let mut living = LivingConfig::new(given, CELL);
    living.wake_margin = 5.0 * CELL;
    if always {
        living.wake_margin = 25.0 * CELL;
        living.rest_time = f32::INFINITY;
    }
    let mut g = LivingGround::new(&engine, cfg, living, &[GranularMaterial::dry_sand()]).unwrap();
    g.world_mut().set_colliders(&[blade(SPEED)]).unwrap();
    g
}

fn blade(speed: f32) -> Collider {
    let shape = ColliderShape::Box {
        half_extents: [0.004, 0.1, 0.08],
    };
    Collider::new(shape, [-0.4, 0.02, 0.0])
        .with_thin(true)
        .with_friction(0.4)
        .with_velocity([speed, 0.0, 0.0], [0.0; 3])
}

/// Mean draught (N) over the second half of 1.2 s.
fn draught(g: &mut LivingGround) -> f32 {
    let mut sum = 0.0;
    for k in 0..72 {
        g.step(FRAME).unwrap();
        if k >= 36 {
            sum -= g.world().read_wrenches().unwrap()[0].force[0] / 36.0;
        }
    }
    sum
}

#[test]
#[ignore = "needs a GPU"]
fn a_blade_in_living_ground_feels_what_it_feels_in_grains() {
    let mut living = ploughed(false);
    let force = draught(&mut living);
    let mut grains = ploughed(true);
    let all = draught(&mut grains);
    let awake = [&living, &grains].map(|g| g.living().awake().count());
    println!("GROUND draught {force:.2} N, in grains alone {all:.2} N, tiles awake {awake:?}");
    assert!(awake[0] < awake[1], "{awake:?}");
    assert!((force / all - 1.0).abs() < 0.05, "{force} {all}");

    let mut still = living.world().colliders()[0];
    still.linear_velocity = [0.0; 3];
    living.world_mut().set_colliders(&[still]).unwrap();
    for _ in 0..60 {
        living.step(FRAME).unwrap();
    }
    let l = living.living();
    let here = TileKey::of(Vec3::from(still.position), f64::from(8.0 * CELL));
    println!("GROUND tile {here:?} awake {}", l.is_awake(here));
    assert!(l.is_awake(here));
}
