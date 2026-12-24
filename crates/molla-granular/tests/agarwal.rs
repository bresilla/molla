//! Wheel C of arXiv:1901.10667 (Agarwal et al. 2019) on their medium sand
//! (MS), in plane strain at the 5 mm grid their MPM used. The friction angle
//! was fitted once to the zero-slip sinkage at 130 N; every other point is a
//! prediction against the mean and standard deviation of their Fig. 11.
//! Their braking slip `1 - v / (r w)` is converted to `r w / v - 1`.
//!
//! The limits are the errors of the 5 mm model rounded up, not the measured
//! spread: torque and sinkage stay near the measurements, while driving pull
//! is under-predicted by up to 31 N. The lane stops at 130 N: at 150-190 N
//! it sinks 2.5-14 mm too deep and loses 30-57 N of pull. Pull is not
//! converged at 5 mm either; `grid_error_at_half_the_cell` prints how far
//! it moves at 2.5 mm.
//!
//! Run with `make test-granular-agarwal`.

use molla_granular::{DrivenWheel, GranularConfig, GranularMaterial, GranularWorld, MaterialId};

const CELL: f32 = 0.005;
const PHI: f32 = 21.75;
const STIFFNESS: f32 = 16.0;
const RADIUS: f32 = 0.13;
const WIDTH: f32 = 0.16;
const RIM_FRICTION: f32 = 0.55;
const DENSITY: f32 = 1560.0;
const SLAB_CELLS: f32 = 8.0;
const LENGTH: f32 = 0.9;
const BED: f32 = 0.16;
const SPEED: f32 = 0.15;
const START: f32 = 0.18;
const TRAVEL: f32 = 0.5;
const AVERAGE: f32 = 1.2;
const FRAME: f32 = 1.0 / 60.0;

/// Steady pull (N), driving torque (N m) and sinkage (mm) of the full-width wheel.
#[derive(Clone, Copy, Debug)]
struct Steady {
    pull: f32,
    torque: f32,
    sinkage: f32,
}

/// A measured point of Fig. 11: load, slip in their convention, then mean
/// and one standard deviation of pull, torque and sinkage.
struct Measured {
    load: f32,
    slip: f32,
    pull: (f32, f32),
    torque: (f32, f32),
    sinkage: (f32, f32),
}

/// Slip in the convention of [`DrivenWheel`].
fn our_slip(paper: f32) -> f32 {
    if paper < 0.0 {
        paper / (1.0 - paper)
    } else {
        paper
    }
}

/// Drive the wheel across a settled plane-strain slab between frictionless
/// walls and average the last `AVERAGE` seconds.
fn drive(engine: &molla_compute::Engine, cell: f32, load: f32, slip: f32) -> Steady {
    let depth = SLAB_CELLS * cell;
    let scale = WIDTH / depth;
    let material = GranularMaterial {
        density: DENSITY,
        friction_angle: PHI,
        youngs: GranularMaterial::dry_sand().youngs * STIFFNESS,
        ..GranularMaterial::dry_sand()
    };
    let mut cfg = GranularConfig::new([0.0; 3], [LENGTH, BED + 2.0 * RADIUS + 0.03, depth]);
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
        width: depth + 4.0 * cell,
        load: load / scale,
        forward_speed: SPEED,
        slip,
        friction: RIM_FRICTION,
    };
    let g = world.config().gravity[1];
    let id = world
        .add_body(wheel.body([START, surface, 0.5 * depth], g))
        .unwrap();
    let frames = (TRAVEL / SPEED / FRAME).round() as u32;
    let window = (AVERAGE / FRAME).round() as u32;
    let mut sum = Steady {
        pull: 0.0,
        torque: 0.0,
        sinkage: 0.0,
    };
    for f in 0..frames {
        world.step(FRAME).unwrap();
        if f + window >= frames {
            let r = wheel.report(
                world.body(id).unwrap(),
                &world.body_load(id).unwrap(),
                surface,
            );
            sum.pull += r.drawbar_pull * scale / window as f32;
            sum.torque += r.driving_torque * scale / window as f32;
            sum.sinkage += 1e3 * r.sinkage / window as f32;
        }
    }
    sum
}

/// Largest allowed |simulated - measured mean| for pull (N), torque (N m) and sinkage (mm).
struct Tolerance {
    pull: f32,
    torque: f32,
    sinkage: f32,
}

fn check(engine: &molla_compute::Engine, m: &Measured, tol: &Tolerance) -> bool {
    let s = drive(engine, CELL, m.load, our_slip(m.slip));
    let row = |name: &str, sim: f32, (mean, sd): (f32, f32), limit: f32| {
        let err = sim - mean;
        println!(
            "  {:>3.0} N slip {:+.1} {name:<8} {sim:7.2} paper {mean:7.2} +/- {sd:4.2}  error {err:+7.2} (limit {limit})",
            m.load, m.slip
        );
        err.abs() <= limit
    };
    let pull = row("pull", s.pull, m.pull, tol.pull);
    let torque = row("torque", s.torque, m.torque, tol.torque);
    let sinkage = row("sinkage", s.sinkage, m.sinkage, tol.sinkage);
    pull && torque && sinkage
}

#[test]
#[ignore = "GPU lane: run with `make test-granular-agarwal`"]
fn grid_error_at_half_the_cell() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let (load, slip, sinkage_sd) = (130.0, 0.3, 5.58);
    let coarse = drive(&engine, CELL, load, slip);
    let fine = drive(&engine, 0.5 * CELL, load, slip);
    println!(
        "grid error at {load} N slip {slip}: pull {:+.1} N ({:.1} -> {:.1}), torque {:+.2} N m ({:.2} -> {:.2}), sinkage {:+.1} mm ({:.1} -> {:.1}), from {} to {} mm",
        fine.pull - coarse.pull,
        coarse.pull,
        fine.pull,
        fine.torque - coarse.torque,
        coarse.torque,
        fine.torque,
        fine.sinkage - coarse.sinkage,
        coarse.sinkage,
        fine.sinkage,
        1e3 * CELL,
        5e2 * CELL
    );
    assert!(
        (fine.sinkage - coarse.sinkage).abs() < sinkage_sd,
        "sinkage moved by more than the measured spread when the cell was halved"
    );
}

/// Fig. 11 point: load (N), paper slip, then (mean, sd) of pull, torque and sinkage.
fn point(
    load: f32,
    slip: f32,
    pull: (f32, f32),
    torque: (f32, f32),
    sinkage: (f32, f32),
) -> Measured {
    Measured {
        load,
        slip,
        pull,
        torque,
        sinkage,
    }
}

#[test]
#[ignore = "GPU lane: run with `make test-granular-agarwal`"]
fn wheel_c_on_medium_sand_at_a_5_mm_grid() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let fitted = Tolerance {
        pull: 35.0,
        torque: 3.0,
        sinkage: 1.5,
    };
    let predicted = Tolerance {
        pull: 35.0,
        torque: 3.0,
        sinkage: 5.0,
    };
    let cases = [
        (
            point(130.0, 0.0, (-4.48, 1.53), (3.29, 0.0), (12.86, 0.0)),
            &fitted,
        ),
        (
            point(130.0, -0.3, (-38.66, 2.65), (0.35, 0.20), (12.86, 6.10)),
            &predicted,
        ),
        (
            point(130.0, 0.3, (18.06, 1.39), (7.16, 0.11), (17.90, 5.58)),
            &predicted,
        ),
        (
            point(80.0, 0.0, (-3.16, 1.17), (1.76, 0.0), (4.61, 0.0)),
            &predicted,
        ),
        (
            point(80.0, 0.3, (15.05, 0.34), (4.97, 0.06), (10.09, 4.18)),
            &predicted,
        ),
    ];
    println!(
        "wheel C, MS sand, phi {PHI} deg, E x{STIFFNESS}, {} mm cells, plane strain",
        1e3 * CELL
    );
    for (m, tol) in &cases {
        assert!(
            check(&engine, m, tol),
            "{} N slip {} is outside its limits",
            m.load,
            m.slip
        );
    }
}
