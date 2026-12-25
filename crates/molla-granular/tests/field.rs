//! A four-wheel cart driven across a 10 m x 4 m bed on the sparse grid: the
//! wheels sink and leave ruts, the grid holds only the blocks of the bed, and
//! the step time and memory are reported.
//!
//! Run with `make test-granular-field`.

use std::time::Instant;

use molla_granular::{
    BodyId, DrivenWheel, GranularConfig, GranularMaterial, GranularWorld, MaterialId,
};

const LENGTH: f32 = 10.0;
const WIDTH: f32 = 4.0;
const BED: f32 = 0.1;
const CELL: f32 = 0.025;
const FRAME: f32 = 1.0 / 60.0;
const RADIUS: f32 = 0.25;
const TRACK: f32 = 1.2;
const BASE: f32 = 1.0;
const DRIVE: f32 = 2.0;

#[test]
#[ignore = "needs a GPU adapter"]
fn cart_ruts_a_ten_by_four_metre_bed() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let mut cfg = GranularConfig::new([0.0, 0.0, 0.0], [LENGTH, BED + 2.5 * RADIUS, WIDTH]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.3;
    cfg.max_particles = 3 << 20;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let grains = world
        .spawn_box([0.0; 3], [LENGTH, BED, WIDTH], MaterialId(0), 0, [0.0; 3])
        .unwrap();
    for _ in 0..12 {
        world.step(FRAME).unwrap();
    }
    let surface = world
        .read_positions()
        .unwrap()
        .iter()
        .map(|p| p[1])
        .fold(0.0, f32::max);
    let wheel = DrivenWheel {
        radius: RADIUS,
        width: 0.2,
        load: 300.0,
        forward_speed: 1.0,
        slip: 0.2,
        friction: 0.6,
    };
    let g = world.config().gravity[1];
    let mut wheels: Vec<BodyId> = Vec::new();
    for x in [1.0, 1.0 + BASE] {
        for z in [0.5 * (WIDTH - TRACK), 0.5 * (WIDTH + TRACK)] {
            wheels.push(world.add_body(wheel.body([x, surface, z], g)).unwrap());
        }
    }
    let frames = (DRIVE / wheel.forward_speed / FRAME).round() as u32;
    let start = Instant::now();
    let mut substeps = 0;
    for _ in 0..frames {
        substeps += world.step(FRAME).unwrap();
    }
    let wall = start.elapsed().as_secs_f64();
    let sinkage: Vec<f32> = wheels
        .iter()
        .map(|&id| {
            let body = world.body(id).unwrap();
            wheel
                .report(body, &world.body_load(id).unwrap(), surface)
                .sinkage
        })
        .collect();
    let rut = rut_depth(&world.read_positions().unwrap(), surface);
    let usage = world.grid_usage();
    let spanned = world.config().block_count();
    let bed_blocks = [LENGTH, BED, WIDTH]
        .map(|s| (s / (4.0 * CELL)).ceil() + 2.0)
        .iter()
        .product::<f32>();
    let per_frame = 1e3 * wall / f64::from(frames);
    println!(
        "{grains} grains, {frames} frames ({substeps} substeps) in {wall:.1} s: {per_frame:.1} ms per frame, \
         {:.2} ms per substep; sinkage {:?} mm; rut {:.1} mm deep behind the cart; grid {usage:?}, {} of {spanned} \
         spanned blocks ({bed_blocks:.0} in the bed), {:.0} MB grid + {:.0} MB particles",
        1e3 * wall / substeps as f64,
        sinkage
            .iter()
            .map(|s| (1e3 * s).round())
            .collect::<Vec<_>>(),
        1e3 * rut,
        usage.peak_blocks,
        usage.grid_bytes as f64 * 1e-6,
        usage.particle_bytes as f64 * 1e-6,
    );
    assert!(grains > 2_000_000, "{grains} grains");
    assert!(
        sinkage.iter().all(|&s| s > 0.005 && s < 0.08),
        "sinkage {sinkage:?}"
    );
    assert!(rut > 0.005, "rut {rut} m");
    assert!(
        (usage.peak_blocks as f32) <= 1.1 * bed_blocks,
        "{} blocks for a bed of {bed_blocks}",
        usage.peak_blocks
    );
    assert!(usage.capacity_blocks <= 4 * usage.peak_blocks);
    assert!(
        1e3 * wall / (substeps as f64) < 20.0,
        "{per_frame} ms per frame over {substeps} substeps"
    );
}

/// Depth of the wheel tracks below `surface`, from the grains in two strips
/// behind the cart where the right-hand wheels ran.
fn rut_depth(positions: &[[f32; 3]], surface: f32) -> f32 {
    let track = 0.5 * (WIDTH + TRACK);
    let mut strip: Vec<f32> = positions
        .iter()
        .filter(|p| (1.4..2.6).contains(&p[0]) && (p[2] - track).abs() < 0.04)
        .map(|p| p[1])
        .collect();
    strip.sort_by(f32::total_cmp);
    let top = strip[strip.len() - strip.len() / 50 - 1];
    surface - top
}
