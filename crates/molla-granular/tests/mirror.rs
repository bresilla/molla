//! Mirror faces against full domains. A low-cohesion column collapses and a
//! cohesive block is stretched sideways, each run whole across x = 0 and as
//! its x >= 0 half against a mirror at x = 0; the half runs must match the
//! whole ones to the grid spacing. The same halves against a frictionless
//! wall instead of the mirror are printed for comparison.
//!
//! Run with `make test-granular-mirror`.

use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, MaterialId, Particle};

const CELL: f32 = 0.0025;
const WIDTH: f32 = 0.04;
const HEIGHT: f32 = 0.06;
const THICKNESS: f32 = 2.0 * CELL;
const REACH: f32 = 0.5 * WIDTH + 2.5 * HEIGHT;
const DURATION: f32 = 0.6;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Plane {
    Full,
    Mirror,
    Wall,
}

/// Deposit seen on the x >= 0 side, with |x| for the whole domain.
struct Deposit {
    /// Second-highest grain in each column one cell wide, from x = 0 out.
    profile: Vec<f32>,
    /// Outermost column holding at least half a column of grains.
    runout: f32,
    /// Widest distance from x = 0 to the nearest grain over the height bands
    /// below 80 % of the height at the plane.
    gap: f32,
}

/// Release `WIDTH` x `HEIGHT` of damp sand with `cohesion` centred on x = 0,
/// moving sideways at `stretch * x / (WIDTH / 2)`, and let it settle.
fn run(engine: &molla_compute::Engine, plane: Plane, cohesion: f32, stretch: f32) -> Deposit {
    let lo = if plane == Plane::Full { -REACH } else { 0.0 };
    let mut cfg = GranularConfig::new([lo, 0.0, 0.0], [REACH, 1.2 * HEIGHT, THICKNESS]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 16;
    if plane == Plane::Mirror {
        cfg = cfg.with_mirror(0, 0);
    }
    let material = GranularMaterial {
        cohesion,
        ..GranularMaterial::damp_sand()
    };
    let mut world = GranularWorld::new(engine, cfg, material).unwrap();
    let s = cfg.particle_spacing();
    let half = (0.5 * WIDTH / s).round() as i32;
    let first = if plane == Plane::Full { -half } else { 0 };
    let mut grains = Vec::new();
    for i in first..half {
        let x = (i as f32 + 0.5) * s;
        for j in 0..(HEIGHT / s).round() as i32 {
            for k in 0..(THICKNESS / s).round() as i32 {
                grains.push(Particle {
                    position: [x, (j as f32 + 0.5) * s, (k as f32 + 0.5) * s],
                    velocity: [stretch * x / (0.5 * WIDTH), 0.0, 0.0],
                    material: MaterialId(0),
                    tag: 0,
                    id: 0,
                    variation: 0,
                });
            }
        }
    }
    assert_eq!(
        world.spawn_particles(&grains).unwrap() as usize,
        grains.len()
    );
    let frames = (DURATION * 60.0).round() as u32;
    for _ in 0..frames {
        world.step(1.0 / 60.0).unwrap();
    }
    let points: Vec<[f32; 3]> = world
        .read_positions()
        .unwrap()
        .iter()
        .map(|p| [p[0].abs(), p[1], p[2]])
        .collect();
    let bins = (REACH / CELL).ceil() as usize;
    let mut top = vec![[0.0f32; 2]; bins];
    let mut count = vec![0usize; bins];
    let bands = (1.2 * HEIGHT / s).ceil() as usize + 1;
    let mut nearest = vec![f32::MAX; bands];
    for p in &points {
        let b = ((p[0] / CELL) as usize).min(bins - 1);
        count[b] += 1;
        if p[1] > top[b][0] {
            top[b] = [p[1], top[b][0]];
        } else if p[1] > top[b][1] {
            top[b][1] = p[1];
        }
        let k = ((p[1] / s) as usize).min(bands - 1);
        nearest[k] = nearest[k].min(p[0]);
    }
    let per_column = (THICKNESS / s * CELL / s).round() as usize;
    let weight = if plane == Plane::Full { 2 } else { 1 };
    let columns = count
        .iter()
        .take_while(|&&n| n >= weight * per_column / 2)
        .count();
    let profile: Vec<f32> = top.iter().map(|t| t[1]).collect();
    let plane_height = profile[0];
    let gap = (0..bands)
        .filter(|&k| (k as f32 + 1.0) * s < 0.8 * plane_height)
        .map(|k| nearest[k])
        .fold(0.0f32, f32::max);
    Deposit {
        profile,
        runout: columns as f32 * CELL,
        gap,
    }
}

/// Largest height difference over the columns either deposit reaches.
fn worst(a: &Deposit, b: &Deposit) -> f32 {
    a.profile
        .iter()
        .zip(&b.profile)
        .filter(|(x, y)| **x > 0.0 || **y > 0.0)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn compare(cohesion: f32, stretch: f32) -> (Deposit, Deposit) {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let full = run(&engine, Plane::Full, cohesion, stretch);
    let mirror = run(&engine, Plane::Mirror, cohesion, stretch);
    let wall = run(&engine, Plane::Wall, cohesion, stretch);
    for (name, d) in [("full", &full), ("mirror", &mirror), ("wall", &wall)] {
        let row: Vec<String> = d.profile[..20]
            .iter()
            .map(|h| format!("{:.1}", 1e3 * h))
            .collect();
        println!(
            "cohesion {cohesion} Pa, stretch {stretch} m/s, {name:6}: height at plane {:.1} mm, runout {:.1} mm, gap {:.2} mm, worst column against full {:.1} mm, profile [{}]",
            1e3 * d.profile[0],
            1e3 * d.runout,
            1e3 * d.gap,
            1e3 * worst(d, &full),
            row.join(" ")
        );
    }
    (full, mirror)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn half_column_collapse_against_a_mirror_matches_the_whole_column() {
    let (full, mirror) = compare(20.0, 0.0);
    assert!(
        full.runout > 1.5 * WIDTH,
        "column did not collapse: {}",
        full.runout
    );
    assert!((mirror.runout - full.runout).abs() <= CELL);
    assert!(worst(&mirror, &full) <= CELL, "{}", worst(&mirror, &full));
    assert!(mirror.gap <= CELL, "{}", mirror.gap);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn stretched_cohesive_block_stays_on_the_mirror() {
    let (full, mirror) = compare(300.0, 0.3);
    assert!(
        full.profile[0] > 0.9 * HEIGHT,
        "whole block tore: {}",
        full.profile[0]
    );
    assert!((mirror.runout - full.runout).abs() <= CELL);
    assert!(worst(&mirror, &full) <= CELL, "{}", worst(&mirror, &full));
    assert!(mirror.gap <= 0.5 * CELL, "{}", mirror.gap);
}
