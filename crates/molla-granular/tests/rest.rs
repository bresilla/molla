//! Sand at rest stays at rest: a settled column keeps its height.
//!
//! A dry column confined by frictionless walls and a free-standing block of
//! damp sand settle for 2 s under gravity and then sit for 10 s. Their mean
//! and top heights must not move by more than 0.1 mm (0.1% of the column).
//!
//! Run with `make test-granular-rest`.

use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, MaterialId};

const HEIGHT: f32 = 0.1;
const DRIFT: f32 = 1.0e-4;

struct Rest {
    mean: f32,
    top: f32,
    speed: f32,
}

fn rest(world: &GranularWorld) -> Rest {
    let ps = world.read_particles().expect("read particles");
    let mut ys: Vec<f32> = ps.iter().map(|p| p.position[1]).collect();
    ys.sort_by(f32::total_cmp);
    Rest {
        mean: ys.iter().sum::<f32>() / ys.len() as f32,
        top: ys[ys.len() * 99 / 100],
        speed: ps
            .iter()
            .map(|p| glam::Vec3::from(p.velocity).length())
            .fold(0.0, f32::max),
    }
}

fn hold(material: GranularMaterial, half: f32, label: &str) {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let mut cfg = GranularConfig::new([-0.03, 0.0, -0.03], [0.03, 0.15, 0.03]);
    cfg.cell_size = 0.004;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 1 << 18;
    let mut world = GranularWorld::new(&engine, cfg, material).expect("world");
    world
        .spawn_box(
            [-half, 0.0, -half],
            [half, HEIGHT, half],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .expect("spawn");
    world.step(2.0).expect("settle");
    let a = rest(&world);
    world.step(10.0).expect("hold");
    let b = rest(&world);
    println!(
        "{label}: mean {:.3} -> {:.3} mm, top {:.3} -> {:.3} mm, fastest grain {:.1e} m/s",
        1e3 * a.mean,
        1e3 * b.mean,
        1e3 * a.top,
        1e3 * b.top,
        b.speed
    );
    assert!(
        (b.mean - a.mean).abs() < DRIFT,
        "{label}: mean height moved"
    );
    assert!((b.top - a.top).abs() < DRIFT, "{label}: top moved");
    assert!(b.top < HEIGHT, "{label}: settled above its spawn height");
    assert!(b.speed < 1e-3, "{label}: not at rest");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn confined_dry_column_holds_its_height() {
    hold(GranularMaterial::dry_sand(), 0.03, "dry column");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn damp_block_holds_its_height() {
    hold(GranularMaterial::damp_sand(), 0.02, "damp block");
}
