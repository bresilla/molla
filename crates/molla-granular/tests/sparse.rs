//! Block-sparse grid: storage follows the occupied blocks, not the domain box,
//! grows on demand and reports when a step outran it.
//!
//! Run with `make test-granular-sparse`.

use molla_compute::Engine;
use molla_granular::{
    Emitter, GranularConfig, GranularMaterial, GranularWorld, MaterialId, Particle,
};

const CELL: f32 = 0.01;
const FRAME: f32 = 1.0 / 60.0;

fn engine() -> Engine {
    molla_granular::engine().expect("granular GPU tests need a GPU adapter")
}

/// A 0.2 x 0.06 x `depth` heap thrown sideways onto the floor of the box `[min, max]`.
fn heap(engine: &Engine, min: [f32; 3], max: [f32; 3], depth: f32, capacity: u32) -> GranularWorld {
    let mut cfg = GranularConfig::new(min, max);
    cfg.cell_size = CELL;
    cfg.block_capacity = capacity;
    cfg.max_particles = 1 << 17;
    let mut world = GranularWorld::new(engine, cfg, GranularMaterial::dry_sand()).unwrap();
    world
        .spawn_box(
            [0.0, 0.0, 0.0],
            [0.2, 0.06, depth],
            MaterialId(0),
            0,
            [0.5, 0.0, 0.0],
        )
        .unwrap();
    world
}

fn run(world: &mut GranularWorld, frames: u32) {
    for _ in 0..frames {
        world.step(FRAME).unwrap();
    }
}

fn by_id(world: &GranularWorld) -> Vec<Particle> {
    let mut p = world.read_particles().unwrap();
    p.sort_by_key(|p| p.id);
    p
}

fn largest_gap(a: &[Particle], b: &[Particle]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(p, q)| {
            (0..3)
                .map(|k| (p.position[k] - q.position[k]).abs())
                .fold(0.0, f32::max)
        })
        .fold(0.0, f32::max)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn storage_follows_the_heap_not_the_box() {
    let engine = engine();
    let mut small = heap(&engine, [-0.05, 0.0, -0.05], [0.8, 0.3, 0.4], 0.1, 1024);
    let mut huge = heap(&engine, [-0.05, 0.0, -0.05], [60.0, 0.3, 60.0], 0.1, 1024);
    run(&mut small, 30);
    run(&mut huge, 30);
    let (s, h) = (small.grid_usage(), huge.grid_usage());
    let spanned = huge.config().block_count();
    let dense = spanned * 64 * 32;
    let gap = largest_gap(&by_id(&small), &by_id(&huge));
    println!(
        "small box {s:?}; 60 m box {h:?} spanning {spanned} blocks ({:.1} GB dense); largest position gap {gap:.2e} m",
        dense as f64 * 1e-9
    );
    assert_eq!(
        s.peak_blocks, h.peak_blocks,
        "both heaps cover the same blocks"
    );
    assert_eq!(
        s.grid_bytes, h.grid_bytes,
        "grid storage is independent of the box"
    );
    assert!(
        h.grid_bytes * 1000 < dense,
        "the 60 m box stores a sliver of its span"
    );
    assert!(
        gap < 1e-4,
        "the heaps move alike in both boxes, gap {gap} m"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn blocks_grow_in_step_with_the_bed_area() {
    let engine = engine();
    let peak = |depth: f32| {
        let mut cfg = GranularConfig::new([0.0; 3], [0.4, 0.3, depth]);
        cfg.cell_size = CELL;
        cfg.max_particles = 1 << 18;
        let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
        world
            .spawn_box([0.0; 3], [0.4, 0.1, depth], MaterialId(0), 0, [0.0; 3])
            .unwrap();
        run(&mut world, 2);
        world.grid_usage().peak_blocks
    };
    let blocks: Vec<u32> = [0.16, 0.32, 0.64].into_iter().map(peak).collect();
    let (first, second) = (blocks[1] - blocks[0], blocks[2] - blocks[1]);
    println!("peak blocks {blocks:?} for beds 0.16, 0.32 and 0.64 m deep: +{first} then +{second}");
    assert!(first > 0 && second == 2 * first, "blocks {blocks:?}");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn grid_grows_from_a_single_block() {
    let engine = engine();
    let mut tight = heap(&engine, [-0.05, 0.0, -0.05], [0.8, 0.3, 0.5], 0.3, 1);
    let mut roomy = heap(&engine, [-0.05, 0.0, -0.05], [0.8, 0.3, 0.5], 0.3, 4096);
    run(&mut tight, 30);
    run(&mut roomy, 30);
    let usage = tight.grid_usage();
    let gap = largest_gap(&by_id(&tight), &by_id(&roomy));
    println!("grown grid {usage:?}; largest position gap {gap:.2e} m");
    assert!(usage.capacity_blocks >= 2 * usage.peak_blocks);
    assert!(gap < 1e-4, "growth changed the motion by {gap} m");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn outgrown_steps_are_redone_on_the_grown_grid() {
    let engine = engine();
    let pour = |capacity: u32| {
        let mut cfg = GranularConfig::new([-0.5, 0.0, -0.5], [0.5, 0.4, 0.5]);
        cfg.cell_size = CELL;
        cfg.block_capacity = capacity;
        let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
        world
            .spawn_box(
                [-0.45, 0.0, -0.45],
                [-0.35, 0.05, -0.35],
                MaterialId(0),
                0,
                [1.0, 0.0, 0.0],
            )
            .unwrap();
        world.add_emitter(Emitter::new([0.0, 0.3, 0.0], [0.0, -1.0, 0.0], 0.4, 1.0));
        let substeps: Vec<u32> = (0..6).map(|_| world.step(FRAME).unwrap()).collect();
        (world, substeps)
    };
    let (tight, tight_steps) = pour(1);
    let (roomy, roomy_steps) = pour(1 << 14);
    let (a, b) = (by_id(&tight), by_id(&roomy));
    let gap = largest_gap(&a, &b);
    let (t, r) = (tight.grid_usage(), roomy.grid_usage());
    println!(
        "1-slot grid {t:?}; 16384-slot grid {r:?}; {} and {} grains, largest position gap {gap:.2e} m",
        a.len(),
        b.len()
    );
    assert!(t.redone_steps > 0 && r.redone_steps == 0, "{t:?} {r:?}");
    assert_eq!(tight_steps, roomy_steps);
    assert_eq!(a.len(), b.len());
    assert_eq!(tight.time(), roomy.time());
    assert!(gap < 1e-4, "redone steps moved the grains by {gap} m");
}

/// Without the copy of the grains a world runs as with it, and one that outgrows its grid within a
/// step stops for good with every grain still there.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_world_without_a_copy_runs_the_same_or_stops() {
    let engine = engine();
    let make = |redo_steps: bool, capacity: u32| {
        let mut cfg = GranularConfig::new([-0.5, 0.0, -0.5], [0.5, 0.4, 0.5]);
        cfg.cell_size = CELL;
        cfg.block_capacity = capacity;
        cfg.redo_steps = redo_steps;
        let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
        let (low, high) = ([-0.45, 0.0, -0.45], [-0.35, 0.05, -0.35]);
        world
            .spawn_box(low, high, MaterialId(0), 0, [1.0, 0.0, 0.0])
            .unwrap();
        world
    };
    let slide = |redo_steps: bool| {
        let mut world = make(redo_steps, 1);
        for _ in 0..6 {
            world.step(FRAME).unwrap();
        }
        world
    };
    let with = [slide(true), slide(true), slide(true)];
    let bare = slide(false);
    let same = with.each_ref().map(by_id);
    let c = by_id(&bare);
    // the card adds shares in changing order, so runs with the copy differ as well
    let scatter = [(0, 1), (0, 2), (1, 2)].map(|(a, b)| largest_gap(&same[a], &same[b]));
    let scatter = scatter.into_iter().fold(0.0, f32::max);
    let gap = same.iter().map(|a| largest_gap(a, &c)).fold(0.0, f32::max);
    let (copied, without) = (with[0].grid_usage(), bare.grid_usage());
    println!(
        "{copied:?}; {without:?}; three runs with a copy lie {scatter:.2e} m apart at most, the one without {gap:.2e} m from them"
    );
    let count = same[0].len();
    assert_eq!(count, c.len());
    assert!(without.particle_bytes < copied.particle_bytes);
    assert_eq!((copied.redone_steps, without.redone_steps), (0, 0));
    assert!(gap <= 2.0 * scatter, "{gap} m against {scatter} m");

    // the same slab with a source far away, which needs a grid many times as large at once
    let mut world = make(false, 1);
    world.add_emitter(Emitter::new([0.0, 0.3, 0.0], [0.0, -1.0, 0.0], 0.4, 1.0));
    let fresh = world.save().unwrap();
    let mut error = None;
    for _ in 0..6 {
        if let Err(e) = world.step(FRAME) {
            error = Some(e.to_string());
            break;
        }
    }
    let error = error.expect("the grid was never outgrown");
    println!("{error}");
    assert!(error.contains("grid slots"), "{error}");
    let left = world.particle_count();
    assert!(left as usize >= count);
    assert_eq!(world.step(FRAME).unwrap_err().to_string(), error);
    assert_eq!(world.particle_count(), left);

    // it is not saved like that, and runs again from a state saved before
    assert_eq!(world.save().unwrap_err().to_string(), error);
    world.restore(&fresh).unwrap();
    assert_eq!(world.particle_count() as usize, count);
    world.step(1e-4).unwrap();
}

#[test]
#[ignore = "needs a GPU adapter"]
fn a_lone_grain_activates_only_the_blocks_under_its_stencil() {
    let engine = engine();
    let blocks = |node: f32| {
        let mut cfg = GranularConfig::new([0.0; 3], [0.4; 3]);
        cfg.cell_size = CELL;
        cfg.gravity = [0.0; 3];
        let o = cfg.grid_origin();
        let p = o.map(|c| c + node * CELL);
        let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
        world.spawn(&[p], [0.0; 3], MaterialId(0), 0).unwrap();
        run(&mut world, 1);
        world.grid_usage().peak_blocks
    };
    let (inside, straddling) = (blocks(13.0), blocks(15.0));
    println!(
        "blocks under a grain at node 13 (stencil 12..14): {inside}; at node 15 (stencil 14..16): {straddling}"
    );
    assert_eq!((inside, straddling), (1, 8));
}
