//! Rigid bodies coupled two ways with a sand bed. Each case uses the quarter
//! of a symmetric setup in the corner of frictionless walls, so a body carries
//! a quarter of its mass and the walls act as mirror planes.
//!
//! Run with `make test-granular-bodies`.

use molla_granular::{
    Body, Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId,
};

const CELL: f32 = 0.004;

/// Settled quarter bed `half` wide and `depth` deep on a rough half-space at
/// `floor` (collider 0); returns the world and its surface height.
fn bed(
    engine: &molla_compute::Engine,
    half: f32,
    depth: f32,
    top: f32,
    floor: f32,
) -> (GranularWorld, f32) {
    let mut cfg = GranularConfig::new([0.0, 0.0, 0.0], [half, top, half]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 20;
    let mut world = GranularWorld::new(engine, cfg, GranularMaterial::dry_sand()).unwrap();
    world
        .set_colliders(&[Collider::new(ColliderShape::HalfSpace, [0.0, floor, 0.0])])
        .unwrap();
    world
        .spawn_box(
            [0.0, floor, 0.0],
            [half, floor + depth, half],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    for _ in 0..18 {
        world.step(1.0 / 60.0).unwrap();
    }
    let surface = surface_near(&world, 0.03);
    (world, surface)
}

/// Mean height of the top grains within `radius` of the corner axis.
fn surface_near(world: &GranularWorld, radius: f32) -> f32 {
    let pts = world.read_positions().unwrap();
    let mut tops: Vec<f32> = pts
        .iter()
        .filter(|p| p[0] * p[0] + p[2] * p[2] < radius * radius)
        .map(|p| p[1])
        .collect();
    tops.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let n = (tops.len() / 20).max(1);
    tops[..n].iter().sum::<f32>() / n as f32
}

#[test]
#[ignore = "needs a GPU adapter"]
fn resting_box_carries_its_weight() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let floor = 2.0 * CELL;
    let (mut world, surface) = bed(&engine, 0.12, 0.08, 0.16, floor);
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let mut sand_only = Vec::new();
    for _ in 0..30 {
        world.step(1.0 / 60.0).unwrap();
        sand_only.push(-world.read_wrenches().unwrap()[0].force[1]);
    }
    let sand_weight = world.particle_count() as f32
        * GranularMaterial::dry_sand().density
        * world.config().particle_volume()
        * 9.81;
    let half = [0.04, 0.02, 0.04];
    let shape = ColliderShape::Box { half_extents: half };
    let full = Body::solid(Collider::new(shape, [0.0, surface + half[1], 0.0]), 2000.0).unwrap();
    let quarter = Body {
        mass: 0.25 * full.mass,
        ..full
    }
    .with_free_axes([false, true, false], [false; 3]);
    let id = world.add_body(quarter).unwrap();
    let weight = quarter.mass * 9.81;
    let (mut carried, mut floor_load, mut heights) = (Vec::new(), Vec::new(), Vec::new());
    for frame in 0..90 {
        world.step(1.0 / 60.0).unwrap();
        if frame >= 30 {
            carried.push(world.body_load(id).unwrap().force[1]);
            floor_load.push(-world.read_wrenches().unwrap()[0].force[1]);
            heights.push(world.body(id).unwrap().collider.position[1] - half[1]);
        }
    }
    let (carried, before, after) = (mean(&carried), mean(&sand_only), mean(&floor_load));
    let swing = heights.iter().fold(f32::MIN, |a, &b| a.max(b))
        - heights.iter().fold(f32::MAX, |a, &b| a.min(b));
    println!(
        "box quarter {:.3} kg, weight {weight:.4} N: box load {carried:.4} N ({:+.2}%), floor carries {:.4} N more than the sand weight ({:+.2}%)",
        quarter.mass,
        100.0 * (carried / weight - 1.0),
        after - sand_weight,
        100.0 * ((after - sand_weight) / weight - 1.0)
    );
    println!(
        "floor carries {before:.3} N under {sand_weight:.3} N of sand; box bottom {:.2} mm from the top grains, swing {:.3} mm",
        1e3 * (mean(&heights) - surface),
        1e3 * swing
    );
    assert!(
        (carried / weight - 1.0).abs() < 0.03,
        "box load {carried} N, weight {weight} N"
    );
    assert!(
        ((after - sand_weight) / weight - 1.0).abs() < 0.05,
        "floor carries {} N beyond the sand, box weight {weight} N",
        after - sand_weight
    );
    assert!(
        (before / sand_weight - 1.0).abs() < 0.01,
        "floor carries {before} N of {sand_weight} N sand"
    );
    assert!(swing < 0.5 * CELL, "box swings {swing} m");
}

/// Penetration of a steel sphere entering the bed at the speed of a fall from `drop`.
fn penetration(engine: &molla_compute::Engine, drop: f32) -> (f32, f32) {
    let (mut world, surface) = bed(engine, 0.12, 0.1, 0.16, 0.0);
    let radius = 0.025;
    let speed = (2.0 * 9.81 * drop).sqrt();
    let collider = Collider::new(
        ColliderShape::Sphere { radius },
        [0.0, surface + radius + CELL, 0.0],
    )
    .with_velocity([0.0, -speed, 0.0], [0.0; 3]);
    let full = Body::solid(collider, 7800.0).unwrap();
    let quarter = Body {
        mass: 0.25 * full.mass,
        ..full
    }
    .with_free_axes([false, true, false], [false; 3]);
    let id = world.add_body(quarter).unwrap();
    let mut rebound = 0.0f32;
    for _ in 0..30 {
        world.step(1.0 / 60.0).unwrap();
        rebound = rebound.max(world.body(id).unwrap().collider.linear_velocity[1]);
    }
    let bottom = world.body(id).unwrap().collider.position[1] - radius;
    (surface - bottom, rebound)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn penetration_grows_with_impact_energy() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let drops = [0.02f32, 0.05, 0.1, 0.2, 0.4];
    let runs: Vec<(f32, f32)> = drops.iter().map(|&h| penetration(&engine, h)).collect();
    let mu = 33.0f32.to_radians().tan();
    let ratio = (7800.0f32 / GranularMaterial::dry_sand().density).sqrt();
    for (h, (d, up)) in drops.iter().zip(&runs) {
        let total = h + d;
        let ambroso = 0.14 / mu * ratio * 0.05f32.powf(2.0 / 3.0) * total.powf(1.0 / 3.0);
        println!(
            "drop {h:.2} m ({:.2} m/s): depth {:.1} mm, Ambroso 2005 {:.1} mm, rebound {up:.3} m/s",
            (2.0 * 9.81 * h).sqrt(),
            1e3 * d,
            1e3 * ambroso
        );
        let ratio_to_law = d / ambroso;
        assert!(
            (0.6..1.4).contains(&ratio_to_law),
            "drop {h} m: depth {d} m is {ratio_to_law} of Ambroso 2005"
        );
    }
    for pair in runs.windows(2) {
        assert!(
            pair[1].0 > pair[0].0,
            "depth does not grow with energy: {runs:?}"
        );
    }
    let xs: Vec<f32> = drops
        .iter()
        .zip(&runs)
        .map(|(h, (d, _))| (h + d).ln())
        .collect();
    let ys: Vec<f32> = runs.iter().map(|(d, _)| d.ln()).collect();
    let n = xs.len() as f32;
    let (mx, my) = (xs.iter().sum::<f32>() / n, ys.iter().sum::<f32>() / n);
    let sxy: f32 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let sxx: f32 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    let exponent = sxy / sxx;
    println!("depth ~ H^{exponent:.3} (Ambroso 2005: 1/3)");
    assert!(
        (exponent - 1.0 / 3.0).abs() < 0.1,
        "depth exponent {exponent}, Ambroso 1/3"
    );
}
