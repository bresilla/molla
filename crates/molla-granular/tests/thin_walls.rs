//! Grains held by a plate from a fiftieth of a cell to five cells thick, under a resting
//! column and after an impact, across plate thicknesses and grid phases; the weight a
//! resting body reads under a pile; and the step time against the number of colliders.
//! The bins are mirrored on all four
//! sides, so the plate is the only way down.
//!
//! Run with `cargo test -p molla-granular --test thin_walls -- --ignored --nocapture`.

use std::collections::HashSet;
use std::time::Instant;

use molla_compute::Engine;
use molla_granular::{
    Body, Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId,
};

const CELL: f32 = 0.01;
const WIDTH_CELLS: f32 = 20.0;
const DEPTH_CELLS: f32 = 4.0;
/// Height of the plate's mid-plane above the floor in cells, before the phase is added.
const PLATE_CELLS: f32 = 12.0;
const COLUMN_CELLS: f32 = 40.0;
/// Fall of the dropped block onto the plate (m) and its height in cells.
const DROP: f32 = 0.3;
const BLOCK_CELLS: f32 = 10.0;
const SECONDS: f32 = 2.0;
const FRAME: f32 = 1.0 / 30.0;
const THICKNESS_CELLS: [f32; 11] = [0.02, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0];
/// Offsets of the plate's mid-plane from a node layer, in cells.
const PHASES: [f32; 4] = [0.0, 0.25, 0.5, 0.75];

fn engine() -> Engine {
    molla_granular::engine().expect("granular GPU tests need a GPU adapter")
}

/// A bin `WIDTH_CELLS` by `DEPTH_CELLS` cells mirrored on its four sides, up to `top`.
fn bin(top: f32) -> GranularConfig {
    let mut cfg = GranularConfig::new(
        [0.0; 3],
        [WIDTH_CELLS * CELL, top + 2.0 * CELL, DEPTH_CELLS * CELL],
    )
    .with_mirror(0, 0)
    .with_mirror(0, 1)
    .with_mirror(2, 0)
    .with_mirror(2, 1);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.max_particles = 1 << 16;
    cfg
}

/// A plate across the whole bin with its mid-plane at `mid` and `cells` thick.
fn plate(mid: f32, cells: f32) -> Collider {
    let (width, depth) = (WIDTH_CELLS * CELL, DEPTH_CELLS * CELL);
    Collider::new(
        ColliderShape::Box {
            half_extents: [width, 0.5 * cells * CELL, depth],
        },
        [0.5 * width, mid, 0.5 * depth],
    )
    .with_friction(0.5)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Load {
    Column,
    Impact,
}

struct Held {
    total: usize,
    /// Grains below the plate's lower face at the end.
    below: usize,
    /// Grains that were below the lower face at the end of any frame.
    ever: usize,
    /// Deepest grain still above the mid-plane, in cells below the upper face.
    deepest: f32,
}

fn held(engine: &Engine, cells: f32, phase: f32, load: Load) -> Held {
    let mid = (PLATE_CELLS + phase) * CELL;
    let (top, bottom) = (mid + 0.5 * cells * CELL, mid - 0.5 * cells * CELL);
    let (lo, hi) = match load {
        Load::Column => (top, top + COLUMN_CELLS * CELL),
        Load::Impact => (top + DROP, top + DROP + BLOCK_CELLS * CELL),
    };
    let mut world = GranularWorld::new(engine, bin(hi), GranularMaterial::dry_sand()).unwrap();
    world
        .spawn_box(
            [0.0, lo, 0.0],
            [WIDTH_CELLS * CELL, hi, DEPTH_CELLS * CELL],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    world.set_colliders(&[plate(mid, cells)]).unwrap();
    let mut ever = HashSet::new();
    let mut t = 0.0;
    while t < SECONDS - 1e-4 {
        world.step(FRAME).unwrap();
        t += FRAME;
        for p in world.read_particles().unwrap() {
            if p.position[1] < bottom {
                ever.insert(p.id);
            }
        }
    }
    let grains = world.read_particles().unwrap();
    Held {
        total: grains.len(),
        below: grains.iter().filter(|p| p.position[1] < bottom).count(),
        ever: ever.len(),
        deepest: grains
            .iter()
            .filter(|p| p.position[1] > mid)
            .map(|p| (top - p.position[1]) / CELL)
            .fold(f32::NEG_INFINITY, f32::max),
    }
}

#[test]
#[ignore]
fn plates_of_any_thickness_hold_their_grains() {
    let engine = engine();
    println!("load    cells phase  grains below   ever  deepest");
    let mut let_through = Vec::new();
    for load in [Load::Column, Load::Impact] {
        for cells in THICKNESS_CELLS {
            for phase in PHASES {
                let h = held(&engine, cells, phase, load);
                println!(
                    "{load:<7?} {cells:>5.2} {phase:>5.2} {:>6} {:>5} {:>6} {:>8.3}",
                    h.total, h.below, h.ever, h.deepest
                );
                if h.ever > 0 {
                    let_through.push((load, cells, phase, h.ever));
                }
            }
        }
    }
    assert!(let_through.is_empty(), "{let_through:?}");
}

#[test]
#[ignore]
fn the_last_of_many_colliders_holds_its_grains() {
    let engine = engine();
    let mid = PLATE_CELLS * CELL;
    let top = mid + 0.25 * CELL;
    let hi = top + 10.0 * CELL;
    let mut world = GranularWorld::new(&engine, bin(hi), GranularMaterial::dry_sand()).unwrap();
    world
        .spawn_box(
            [0.0, top, 0.0],
            [WIDTH_CELLS * CELL, hi, DEPTH_CELLS * CELL],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    let away = Collider::new(ColliderShape::Sphere { radius: CELL }, [0.0, -10.0, 0.0]);
    let mut colliders = vec![away; 300];
    colliders.push(plate(mid, 0.5));
    world.set_colliders(&colliders).unwrap();
    for _ in 0..15 {
        world.step(FRAME).unwrap();
    }
    let grains = world.read_particles().unwrap();
    let below = grains.iter().filter(|p| p.position[1] < mid).count();
    assert_eq!(below, 0, "of {}", grains.len());
}

/// Grains left behind by an upright blade half a cell thick that crosses the bin at 1 m/s.
#[test]
#[ignore]
fn a_thin_blade_pushes_every_grain_ahead_of_it() {
    let engine = engine();
    let hi = 6.0 * CELL;
    let (speed, half) = (1.0, 0.25 * CELL);
    let from = 4.0 * CELL;
    let mut world =
        GranularWorld::new(&engine, bin(2.0 * hi), GranularMaterial::dry_sand()).unwrap();
    world
        .spawn_box(
            [from + half, 0.0, 0.0],
            [0.6 * WIDTH_CELLS * CELL, hi, DEPTH_CELLS * CELL],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    let frame = 1.0 / 240.0;
    let mut x = from;
    for _ in 0..16 {
        let blade = Collider::new(
            ColliderShape::Box {
                half_extents: [half, 1.0, 1.0],
            },
            [x, 0.0, 0.0],
        )
        .with_velocity([speed, 0.0, 0.0], [0.0; 3]);
        world.set_colliders(&[blade]).unwrap();
        world.step(frame).unwrap();
        x += speed * frame;
    }
    let grains = world.read_particles().unwrap();
    let behind = grains.iter().filter(|p| p.position[0] < x).count();
    assert_eq!(behind, 0, "of {}", grains.len());
}

/// Vertical load a locked plate body reads under a settled pile, over the pile's weight.
fn pile_on_a_body(engine: &Engine, cells: f32, phase: f32) -> f64 {
    let mid = (PLATE_CELLS + phase) * CELL;
    let top = mid + 0.5 * cells * CELL;
    let hi = top + 20.0 * CELL;
    let mut world = GranularWorld::new(engine, bin(hi), GranularMaterial::dry_sand()).unwrap();
    world
        .spawn_box(
            [0.0, top, 0.0],
            [WIDTH_CELLS * CELL, hi, DEPTH_CELLS * CELL],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    let id = world
        .add_body(
            Body::new(plate(mid, cells), 1.0, [1.0; 3]).with_free_axes([false; 3], [false; 3]),
        )
        .unwrap();
    for _ in 0..30 {
        world.step(FRAME).unwrap();
    }
    let mut load = 0.0;
    let frames = 15;
    for _ in 0..frames {
        world.step(FRAME).unwrap();
        load -= f64::from(world.body_load(id).unwrap().force[1]) / f64::from(frames);
    }
    let cfg = world.config();
    let grain = f64::from(GranularMaterial::dry_sand().density * cfg.particle_volume());
    let above = world
        .read_particles()
        .unwrap()
        .iter()
        .filter(|p| p.position[1] > mid)
        .count();
    load / (above as f64 * grain * f64::from(-cfg.gravity[1]))
}

#[test]
#[ignore]
fn a_pile_on_a_resting_body_weighs_its_grains() {
    let engine = engine();
    let mut worst: f64 = 0.0;
    for cells in [4.0, 6.0] {
        for phase in PHASES {
            let ratio = pile_on_a_body(&engine, cells, phase);
            println!(
                "plate {cells:.0} cells phase {phase:.2}: load / weight - 1 = {:+.5}",
                ratio - 1.0
            );
            worst = worst.max((ratio - 1.0).abs());
        }
    }
    assert!(worst < 0.01, "{worst}");
}

/// Load of a fixed plate with a bed on it and another one filled in up to its lower face,
/// over the weight of the upper bed: one when the plate keeps the two apart.
fn plate_between_beds(engine: &Engine, cells: f32, phase: f32) -> f64 {
    let mid = (PLATE_CELLS + phase) * CELL;
    let (top, bottom) = (mid + 0.5 * cells * CELL, mid - 0.5 * cells * CELL);
    let hi = top + 20.0 * CELL;
    let mut world = GranularWorld::new(engine, bin(hi), GranularMaterial::dry_sand()).unwrap();
    for (lo, hi) in [(0.0, bottom), (top, hi)] {
        world
            .spawn_box(
                [0.0, lo, 0.0],
                [WIDTH_CELLS * CELL, hi, DEPTH_CELLS * CELL],
                MaterialId(0),
                0,
                [0.0; 3],
            )
            .unwrap();
    }
    world.set_colliders(&[plate(mid, cells)]).unwrap();
    for _ in 0..30 {
        world.step(FRAME).unwrap();
    }
    let mut load = 0.0;
    let frames = 15;
    for _ in 0..frames {
        world.step(FRAME).unwrap();
        load -= f64::from(world.read_wrenches().unwrap()[0].force[1]) / f64::from(frames);
    }
    let cfg = world.config();
    let grain = f64::from(GranularMaterial::dry_sand().density * cfg.particle_volume());
    let grains = world.read_particles().unwrap();
    let above = grains.iter().filter(|p| p.position[1] > mid).count();
    load / (above as f64 * grain * f64::from(-cfg.gravity[1]))
}

#[test]
#[ignore]
fn a_plate_between_two_beds_carries_the_upper_one() {
    let engine = engine();
    for cells in THICKNESS_CELLS {
        let shares: Vec<_> = PHASES
            .iter()
            .map(|&p| format!("{:.3}", plate_between_beds(&engine, cells, p)))
            .collect();
        println!("between {cells:>5.2} cells: {}", shares.join(" "));
    }
}

/// Wall time of one 1/60 s frame of a bed of over a million grains with `n` small spheres
/// resting in its surface, or `None` when the world takes fewer colliders.
fn frame_time(engine: &Engine, n: usize) -> Option<f64> {
    let cell = 0.008;
    let mut cfg = GranularConfig::new([0.0; 3], [0.6, 0.3, 0.6]);
    cfg.cell_size = cell;
    cfg.max_particles = 1 << 21;
    let mut world = GranularWorld::new(engine, cfg, GranularMaterial::dry_sand()).unwrap();
    world
        .spawn_box([0.0; 3], [0.6, 0.2, 0.6], MaterialId(0), 0, [0.0; 3])
        .unwrap();
    let mut seed = 12345u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f32::from(u16::try_from(seed >> 16).unwrap()) / 65535.0
    };
    let spheres: Vec<_> = (0..n)
        .map(|_| {
            let p = [0.03 + 0.54 * next(), 0.2, 0.03 + 0.54 * next()];
            Collider::new(ColliderShape::Sphere { radius: 0.02 }, p)
        })
        .collect();
    world.set_colliders(&spheres).ok()?;
    for _ in 0..3 {
        world.step(1.0 / 60.0).unwrap();
    }
    let frames = 6;
    let start = Instant::now();
    for _ in 0..frames {
        world.step(1.0 / 60.0).unwrap();
    }
    Some(start.elapsed().as_secs_f64() * 1e3 / f64::from(frames))
}

#[test]
#[ignore]
fn frame_time_against_colliders() {
    let engine = engine();
    for n in [0, 1, 30, 64, 300] {
        match frame_time(&engine, n) {
            Some(ms) => println!("{n:>4} colliders: {ms:.2} ms per 1/60 s frame"),
            None => println!("{n:>4} colliders: above the world's limit"),
        }
    }
}
