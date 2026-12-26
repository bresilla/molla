//! GPU runs of wheel C of arXiv:1901.10667 (Agarwal et al. 2019) on their
//! medium sand (MS) at 130 N, in a 3D bin at the 5 mm grid their MPM used.
//! Half the bin is simulated, mirrored at the wheel's mid-plane, with a
//! frictionless far wall 0.12 m past the rim. The friction angle was fitted
//! once, in this bin, to the measured zero-slip sinkage; every other point is
//! a prediction. Their braking slip `1 - v / (r w)` is converted to
//! `r w / v - 1`. Two plane-strain slab runs at slip 0.3, at the 5 mm cell and
//! half of it, give the grid change.
//!
//! Each run is its own test and writes its settings and steady values to
//! `AGARWAL_STORE`. `make test-granular-agarwal` names the store by this
//! binary's hash, takes the GPU lock once per run, skips runs this binary
//! already stored, and then runs the checks in `agarwal_check.rs` on them.
//!
//! Run with `make test-granular-agarwal`.

use std::path::PathBuf;

use molla_granular::{DrivenWheel, GranularConfig, GranularMaterial, GranularWorld, MaterialId};

const CELL: f32 = 0.005;
const PHI: f32 = 24.4;
const SLAB_PHI: f32 = 21.75;
const STIFFNESS: f32 = 16.0;
const RADIUS: f32 = 0.13;
const WIDTH: f32 = 0.16;
const RIM_FRICTION: f32 = 0.55;
const DENSITY: f32 = 1560.0;
const HALF_BIN: f32 = 0.2;
const SLAB_CELLS: f32 = 8.0;
const LENGTH: f32 = 0.75;
const BED: f32 = 0.16;
const SPEED: f32 = 0.15;
const START: f32 = 0.18;
const TRAVEL: f32 = 0.4;
const AVERAGE: f32 = 1.2;
const FRAME: f32 = 1.0 / 60.0;
const LOAD: f32 = 130.0;

/// One GPU run per test, so the lane takes the GPU lock once per run.
macro_rules! gpu_runs {
    ($($name:ident: $bed:expr, $cell:expr, $slip:expr;)*) => {
        $(
            #[test]
            #[ignore = "GPU run of `make test-granular-agarwal`"]
            fn $name() {
                record(stringify!($name), $bed, $cell, $slip);
            }
        )*
    };
}

gpu_runs! {
    run_bin_slip_minus_0_7: Bed::Bin, CELL, -0.7;
    run_bin_slip_minus_0_5: Bed::Bin, CELL, -0.5;
    run_bin_slip_minus_0_3: Bed::Bin, CELL, -0.3;
    run_bin_slip_minus_0_1: Bed::Bin, CELL, -0.1;
    run_bin_slip_0: Bed::Bin, CELL, 0.0;
    run_bin_slip_0_1: Bed::Bin, CELL, 0.1;
    run_bin_slip_0_3: Bed::Bin, CELL, 0.3;
    run_bin_slip_0_5: Bed::Bin, CELL, 0.5;
    run_bin_slip_0_7: Bed::Bin, CELL, 0.7;
    run_slab_slip_0_3_at_5_mm: Bed::Slab, CELL, 0.3;
    run_slab_slip_0_3_at_2_5_mm: Bed::Slab, 0.5 * CELL, 0.3;
}
/// Slip in the convention of [`DrivenWheel`].
fn our_slip(paper: f32) -> f32 {
    if paper < 0.0 {
        paper / (1.0 - paper)
    } else {
        paper
    }
}

/// Medium between the wheel and the far wall.
#[derive(Clone, Copy, Debug)]
enum Bed {
    /// Half the bin, mirrored at the wheel's mid-plane.
    Bin,
    /// Plane-strain slab between frictionless walls.
    Slab,
}

/// Drive the wheel across the settled bed and return the full-width pull,
/// torque and sinkage averaged over the last `AVERAGE` seconds.
fn drive(engine: &molla_compute::Engine, bed: Bed, cell: f32, slip: f32) -> [f32; 3] {
    let slab = SLAB_CELLS * cell;
    let (depth, phi, width, centre, scale) = match bed {
        Bed::Bin => (HALF_BIN, PHI, WIDTH, 0.0, 2.0),
        Bed::Slab => (slab, SLAB_PHI, slab + 4.0 * cell, 0.5 * slab, WIDTH / slab),
    };
    let material = GranularMaterial {
        density: DENSITY,
        friction_angle: phi,
        youngs: GranularMaterial::dry_sand().youngs * STIFFNESS,
        ..GranularMaterial::dry_sand()
    };
    let mut cfg = GranularConfig::new([0.0; 3], [LENGTH, BED + 2.0 * RADIUS + 0.03, depth]);
    if let Bed::Bin = bed {
        cfg = cfg.with_mirror(2, 0);
    }
    cfg.cell_size = cell;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = (LENGTH * BED * depth / (0.5 * cell).powi(3) * 1.05) as u32 + 4096;
    let mut world = GranularWorld::new(engine, cfg, material).unwrap();
    world
        .spawn_box([0.0; 3], [LENGTH, BED, depth], MaterialId(0), 0, [0.0; 3])
        .unwrap();
    for _ in 0..24 {
        world.step(FRAME).unwrap();
    }
    let mut heights: Vec<f32> = world
        .read_positions()
        .unwrap()
        .iter()
        .map(|p| p[1])
        .collect();
    heights.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let top = heights.len() / 100;
    let surface = heights[..top].iter().sum::<f32>() / top as f32;
    let wheel = DrivenWheel {
        radius: RADIUS,
        width,
        load: LOAD / scale,
        forward_speed: SPEED,
        slip,
        friction: RIM_FRICTION,
    };
    let g = world.config().gravity[1];
    let id = world
        .add_body(wheel.body([START, surface, centre], g))
        .unwrap();
    let frames = (TRAVEL / SPEED / FRAME).round() as u32;
    let window = (AVERAGE / FRAME).round() as u32;
    let mut sum = [0.0; 3];
    for f in 0..frames {
        world.step(FRAME).unwrap();
        if f + window >= frames {
            let r = wheel.report(
                world.body(id).unwrap(),
                &world.body_load(id).unwrap(),
                surface,
            );
            sum[0] += r.drawbar_pull * scale / window as f32;
            sum[1] += r.driving_torque * scale / window as f32;
            sum[2] += 1e3 * r.sinkage / window as f32;
        }
    }
    sum
}

/// Settings of a run, the first line of its stored file.
fn setup(bed: Bed, cell: f32, slip: f32) -> String {
    let phi = match bed {
        Bed::Bin => PHI,
        Bed::Slab => SLAB_PHI,
    };
    format!(
        "{bed:?} phi {phi} E x{STIFFNESS} cell {cell} slip {slip} bin {HALF_BIN} length {LENGTH} travel {TRAVEL} average {AVERAGE}"
    )
}

/// Stored run `name`, in `AGARWAL_STORE` when set, else in a `manual`
/// directory under `CARGO_TARGET_TMPDIR`.
fn run_file(name: &str) -> PathBuf {
    std::env::var_os("AGARWAL_STORE")
        .map_or_else(
            || PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("agarwal/manual"),
            PathBuf::from,
        )
        .join(format!("{name}.txt"))
}

/// Drive one point, paper slip `slip`, and store its steady values.
fn record(name: &str, bed: Bed, cell: f32, slip: f32) {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let v = drive(&engine, bed, cell, our_slip(slip));
    let path = run_file(name);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let text = format!("{}\n{} {} {}\n", setup(bed, cell, slip), v[0], v[1], v[2]);
    let partial = path.with_extension("part");
    std::fs::write(&partial, text).unwrap();
    std::fs::rename(&partial, &path).unwrap();
    println!(
        "{name}: {}: pull {:+.2} N, torque {:.2} N m, sinkage {:.2} mm",
        setup(bed, cell, slip),
        v[0],
        v[1],
        v[2]
    );
}

#[test]
fn braking_slip_converts_to_the_wheel_convention() {
    let wheel = DrivenWheel {
        radius: RADIUS,
        width: WIDTH,
        load: LOAD,
        forward_speed: SPEED,
        slip: our_slip(-0.3),
        friction: RIM_FRICTION,
    };
    let paper = 1.0 - SPEED / (RADIUS * wheel.angular_speed());
    assert!((paper + 0.3).abs() < 1e-5, "paper slip {paper}");
    assert_eq!(our_slip(0.3), 0.3);
}
