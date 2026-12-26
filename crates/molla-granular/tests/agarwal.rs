//! Wheel C of arXiv:1901.10667 (Agarwal et al. 2019) on their medium sand
//! (MS) at 130 N, in a 3D bin at the 5 mm grid their MPM used. Half the bin
//! is simulated, mirrored at the wheel's mid-plane, with a frictionless far
//! wall 0.12 m past the rim. The friction angle was fitted once, in this
//! bin, to the measured zero-slip sinkage; every other point is a
//! prediction. Their braking slip `1 - v / (r w)` is converted to
//! `r w / v - 1`.
//!
//! The nine slips of their Fig. 11 are run, and the mean absolute errors of
//! drawbar pull, driving torque and sinkage against the measured means are
//! held to no more than those of the paper's own plane-strain MPM over the
//! same slips (their Table 5). Their MPM values are read from the dashed
//! curves of Fig. 11 and reproduce Table 5.
//!
//! `grid_error_at_half_the_cell` halves the cell on the plane-strain slab,
//! where a 2.5 mm run is affordable, and prints how far each quantity moves.
//!
//! Each GPU run is its own test and writes its steady values to
//! `AGARWAL_STORE`, so `make test-granular-agarwal` takes the GPU lock once
//! per run, in a store named by the test binary's hash, and skips runs the
//! same binary already stored; the two checks then read the runs back.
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
const FIT_SINKAGE: f32 = 1.5;
const QUANTITIES: [(&str, &str); 3] = [("pull", "N"), ("torque", "N m"), ("sinkage", "mm")];

/// Mean absolute error of the paper's MPM on MS at 130 N (Table 5): pull,
/// torque, sinkage.
const TABLE_5: [f32; 3] = [9.74, 1.17, 3.45];

/// A slip of Fig. 11 at 130 N in their convention, the lane's run of it, the
/// measured means and their MPM, each as pull (N), torque (N m) and sinkage
/// (mm).
struct Point {
    slip: f32,
    run: &'static str,
    measured: [f32; 3],
    mpm: [f32; 3],
}

const FIG_11: [Point; 9] = [
    point(
        -0.7,
        "run_bin_slip_minus_0_7",
        [-60.22, -0.17, 6.69],
        [-44.99, 1.40, 13.47],
    ),
    point(
        -0.5,
        "run_bin_slip_minus_0_5",
        [-51.61, 0.02, 13.45],
        [-38.99, 1.50, 10.80],
    ),
    point(
        -0.3,
        "run_bin_slip_minus_0_3",
        [-38.66, 0.35, 12.86],
        [-32.47, 2.40, 9.52],
    ),
    point(
        -0.1,
        "run_bin_slip_minus_0_1",
        [-21.81, 1.05, 9.64],
        [-20.98, 2.78, 7.60],
    ),
    point(
        0.0,
        "run_bin_slip_0",
        [-4.48, 3.29, 12.86],
        [-14.46, 3.13, 7.60],
    ),
    point(
        0.1,
        "run_bin_slip_0_1",
        [6.53, 5.05, 13.47],
        [-9.05, 3.90, 9.25],
    ),
    point(
        0.3,
        "run_bin_slip_0_3",
        [18.06, 7.16, 17.90],
        [2.14, 5.90, 14.27],
    ),
    point(
        0.5,
        "run_bin_slip_0_5",
        [21.13, 8.17, 21.07],
        [12.91, 7.40, 20.02],
    ),
    point(
        0.7,
        "run_bin_slip_0_7",
        [24.98, 8.72, 28.81],
        [21.86, 8.40, 26.71],
    ),
];

const fn point(slip: f32, run: &'static str, measured: [f32; 3], mpm: [f32; 3]) -> Point {
    Point {
        slip,
        run,
        measured,
        mpm,
    }
}

/// Slab runs of the grid check at slip 0.3, at the lane's cell and half of it.
const SLAB_SLIP: f32 = 0.3;
const SLAB_RUNS: [(&str, f32); 2] = [
    ("run_slab_slip_0_3_at_5_mm", CELL),
    ("run_slab_slip_0_3_at_2_5_mm", 0.5 * CELL),
];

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
    run_slab_slip_0_3_at_5_mm: Bed::Slab, CELL, SLAB_SLIP;
    run_slab_slip_0_3_at_2_5_mm: Bed::Slab, 0.5 * CELL, SLAB_SLIP;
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

/// Settings a stored run must have been made with.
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

/// Steady values of a stored run made with the current settings.
fn recorded(name: &str, bed: Bed, cell: f32, slip: f32) -> [f32; 3] {
    let want = setup(bed, cell, slip);
    let text = std::fs::read_to_string(run_file(name)).unwrap_or_default();
    let mut lines = text.lines();
    assert_eq!(
        lines.next(),
        Some(want.as_str()),
        "no run {name} with {want}: run `make test-granular-agarwal`"
    );
    let v: Vec<f32> = lines
        .next()
        .unwrap_or_default()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    [v[0], v[1], v[2]]
}

/// Mean absolute error against the measured means of Fig. 11 of one value
/// per slip.
fn mean_error(values: &[[f32; 3]]) -> [f32; 3] {
    let mut error = [0.0; 3];
    for (p, v) in FIG_11.iter().zip(values) {
        for q in 0..3 {
            error[q] += (v[q] - p.measured[q]).abs() / FIG_11.len() as f32;
        }
    }
    error
}

#[test]
fn paper_mpm_points_reproduce_table_5() {
    let mpm: Vec<[f32; 3]> = FIG_11.iter().map(|p| p.mpm).collect();
    let error = mean_error(&mpm);
    for q in 0..3 {
        assert!(
            (error[q] - TABLE_5[q]).abs() < 0.01,
            "{} error of the read MPM points is {:.3}, Table 5 has {}",
            QUANTITIES[q].0,
            error[q],
            TABLE_5[q]
        );
    }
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

/// Nine slips at 130 N in the bin: the mean absolute error of each quantity
/// is held to that of the paper's MPM, and the fitted zero-slip sinkage to
/// 1.5 mm.
#[test]
#[ignore = "check of `make test-granular-agarwal`, after its GPU runs"]
fn wheel_c_on_medium_sand_errs_no_more_than_the_paper_mpm() {
    println!(
        "wheel C, MS sand, {LOAD} N, phi {PHI} deg, E x{STIFFNESS}, {} mm cells, {} m bin mirrored at the wheel",
        1e3 * CELL,
        2.0 * HALF_BIN
    );
    let ours: Vec<[f32; 3]> = FIG_11
        .iter()
        .map(|p| recorded(p.run, Bed::Bin, CELL, p.slip))
        .collect();
    for (p, s) in FIG_11.iter().zip(&ours) {
        for (q, (name, unit)) in QUANTITIES.iter().enumerate() {
            println!(
                "  slip {:+.1} {name:<8} ours {:7.2}  measured {:7.2}  paper MPM {:7.2}  error ours {:6.2}  MPM {:6.2} {unit}",
                p.slip,
                s[q],
                p.measured[q],
                p.mpm[q],
                (s[q] - p.measured[q]).abs(),
                (p.mpm[q] - p.measured[q]).abs()
            );
        }
    }
    let error = mean_error(&ours);
    let mut over = Vec::new();
    for (q, (name, unit)) in QUANTITIES.iter().enumerate() {
        println!(
            "  mean error over nine slips, {name}: ours {:.2} {unit}, paper MPM {:.2} {unit}",
            error[q], TABLE_5[q]
        );
        if error[q] > TABLE_5[q] {
            over.push(format!(
                "{name} {:.2} over {:.2} {unit}",
                error[q], TABLE_5[q]
            ));
        }
    }
    let fit = FIG_11.iter().position(|p| p.slip == 0.0).unwrap();
    let off = (ours[fit][2] - FIG_11[fit].measured[2]).abs();
    assert!(
        off <= FIT_SINKAGE,
        "fitted zero-slip sinkage is off by {off:.2} mm, over {FIT_SINKAGE} mm"
    );
    assert!(
        over.is_empty(),
        "mean error over the paper MPM: {}",
        over.join("; ")
    );
}

#[test]
#[ignore = "check of `make test-granular-agarwal`, after its GPU runs"]
fn grid_error_at_half_the_cell() {
    let sinkage_sd = 5.58;
    let [coarse, fine] = SLAB_RUNS.map(|(name, cell)| recorded(name, Bed::Slab, cell, SLAB_SLIP));
    for (q, (name, unit)) in QUANTITIES.iter().enumerate() {
        println!(
            "  slab, {LOAD} N slip {SLAB_SLIP}: {name} {:+.2} {unit} ({:.2} -> {:.2}) from {} to {} mm",
            fine[q] - coarse[q],
            coarse[q],
            fine[q],
            1e3 * CELL,
            5e2 * CELL
        );
    }
    assert!(
        (fine[2] - coarse[2]).abs() < sinkage_sd,
        "sinkage moved by more than the measured spread when the cell was halved"
    );
}
