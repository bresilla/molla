//! Plane-strain collapse of granular columns against the runout scaling of
//! Lube et al., Phys. Rev. E 72, 041301 (2005): (d - d0)/d0 = 1.2 a for low
//! aspect ratios and 1.9 a^(2/3) for high ones.
//!
//! Run with `make test-granular-collapse`.

use molla_granular::measure::deposit_front;
use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, MaterialId};

const AREA: f32 = 0.008;
const CELL: f32 = 0.0025;
const LAYERS: f32 = 4.0;
const FRICTION_ANGLE: f32 = 28.0;

struct Deposit {
    aspect: f32,
    runout: f32,
    height: f32,
    speed: f32,
}

/// Release a column `a` times taller than wide against the frictionless back
/// wall of a thin frictionless channel with a rough floor, and measure the deposit.
fn collapse(engine: &molla_compute::Engine, aspect: f32) -> Deposit {
    let width = (AREA / aspect).sqrt();
    let height = aspect * width;
    let thickness = LAYERS * CELL;
    let reach = width * (1.0 + 3.0 * (1.2 * aspect).max(1.9 * aspect.powf(2.0 / 3.0)));
    let mut cfg = GranularConfig::new([0.0, 0.0, 0.0], [reach, 1.05 * height + 0.02, thickness]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 1 << 17;
    let material = GranularMaterial {
        friction_angle: FRICTION_ANGLE,
        ..GranularMaterial::dry_sand()
    };
    let mut world = GranularWorld::new(engine, cfg, material).unwrap();
    world
        .spawn_box(
            [0.0, 0.0, 0.0],
            [width, height, thickness],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    let duration = 0.4 + 6.0 * (height / 9.81).sqrt();
    let frames = (duration * 60.0).ceil() as u32;
    for _ in 0..frames {
        world.step(1.0 / 60.0).unwrap();
    }
    let ps = world.read_particles().unwrap();
    let points: Vec<[f32; 3]> = ps.iter().map(|p| p.position).collect();
    let s = cfg.particle_spacing();
    let per_column = (thickness / s).round() as usize * (CELL / s).round() as usize;
    let front = deposit_front(&points, 0.0, CELL, per_column / 2);
    let top = points
        .iter()
        .filter(|p| p[0] < 0.25 * width)
        .map(|p| p[1])
        .fold(0.0f32, f32::max);
    let speed = ps
        .iter()
        .map(|p| glam::Vec3::from(p.velocity).length())
        .fold(0.0f32, f32::max);
    Deposit {
        aspect,
        runout: (front - width) / width,
        height: top / height,
        speed,
    }
}

/// Least-squares exponent `k` of `runout = c a^k` in log-log space.
fn exponent(runs: &[Deposit]) -> f32 {
    let n = runs.len() as f32;
    let xs: Vec<f32> = runs.iter().map(|r| r.aspect.ln()).collect();
    let ys: Vec<f32> = runs.iter().map(|r| r.runout.ln()).collect();
    let mx = xs.iter().sum::<f32>() / n;
    let my = ys.iter().sum::<f32>() / n;
    let sxx: f32 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    let sxy: f32 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    sxy / sxx
}

/// Mean of `runout / a^k` over the runs.
fn prefactor(runs: &[Deposit], k: f32) -> f32 {
    runs.iter()
        .map(|r| r.runout / r.aspect.powf(k))
        .sum::<f32>()
        / runs.len() as f32
}

#[test]
#[ignore = "needs a GPU adapter"]
fn column_runout_follows_the_two_regimes() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let low: Vec<Deposit> = [0.5, 0.8, 1.2]
        .iter()
        .map(|&a| collapse(&engine, a))
        .collect();
    let high: Vec<Deposit> = [3.0, 5.0, 8.0]
        .iter()
        .map(|&a| collapse(&engine, a))
        .collect();
    for r in low.iter().chain(&high) {
        let lube = if r.aspect < 2.0 {
            1.2 * r.aspect
        } else {
            1.9 * r.aspect.powf(2.0 / 3.0)
        };
        println!(
            "a {:4.1}: runout {:6.3} (Lube {lube:6.3}), height {:.3} of initial, max speed {:.3} m/s",
            r.aspect, r.runout, r.height, r.speed
        );
        assert!(
            r.speed < 0.05,
            "a {} still moving at {} m/s",
            r.aspect,
            r.speed
        );
    }
    let (k_low, k_high) = (exponent(&low), exponent(&high));
    let (c_low, c_high) = (prefactor(&low, 1.0), prefactor(&high, 2.0 / 3.0));
    println!(
        "low a: exponent {k_low:.3}, 1.2 a fit {c_low:.3}; high a: exponent {k_high:.3}, 1.9 a^(2/3) fit {c_high:.3}"
    );
    assert!(
        (k_low - 1.0).abs() < 0.25,
        "low-a exponent {k_low}, expected 1"
    );
    assert!(
        (k_high - 2.0 / 3.0).abs() < 0.1,
        "high-a exponent {k_high}, expected 2/3"
    );
    assert!(
        k_low - k_high > 0.3,
        "no regime change: exponents {k_low} and {k_high}"
    );
    assert!(
        (c_low / 1.2 - 1.0).abs() < 0.15,
        "low-a prefactor {c_low}, Lube 1.2"
    );
    assert!(
        (c_high / 1.9 - 1.0).abs() < 0.15,
        "high-a prefactor {c_high}, Lube 1.9"
    );
}
