//! Discharge of a flat-bottomed silo through a slot against the Beverloo law,
//! which for a plane (slot) orifice reads `W = C rho sqrt(g) (D - k d)^(3/2)`.
//!
//! Run with `make test-granular-silo`.

use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId,
};

const CELL: f32 = 0.003;
const HALF_WIDTH: f32 = 0.25;
const PLATE: f32 = 0.3;
const PLATE_THICKNESS: f32 = 0.012;
const FILL: f32 = 0.45;
const DEPTH: f32 = 4.0 * CELL;
const SAMPLE: f32 = 0.025;
const WINDOW: (f32, f32) = (0.2, 0.7);

/// Mass flow per unit depth (kg/s/m) through a slot of width `d`.
fn discharge(engine: &molla_compute::Engine, d: f32) -> f32 {
    let top = PLATE + PLATE_THICKNESS + FILL + 0.02;
    let mut cfg = GranularConfig::new([-HALF_WIDTH, 0.0, 0.0], [HALF_WIDTH, top, DEPTH]);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 20;
    let material = GranularMaterial::dry_sand();
    let mut world = GranularWorld::new(engine, cfg, material).unwrap();
    let floor = PLATE + PLATE_THICKNESS;
    world
        .spawn_box(
            [-HALF_WIDTH, floor, 0.0],
            [HALF_WIDTH, floor + FILL, DEPTH],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    let half = 0.5 * (HALF_WIDTH - 0.5 * d) + 0.02;
    let plate = |side: f32| {
        Collider::new(
            ColliderShape::Box {
                half_extents: [half, 0.5 * PLATE_THICKNESS, DEPTH],
            },
            [
                side * (0.5 * d + half),
                PLATE + 0.5 * PLATE_THICKNESS,
                0.5 * DEPTH,
            ],
        )
        .with_friction(0.5)
    };
    world.set_colliders(&[plate(-1.0), plate(1.0)]).unwrap();
    let mut samples = Vec::new();
    let mut t = 0.0f32;
    while t < WINDOW.1 + 1e-4 {
        world.step(SAMPLE).unwrap();
        t += SAMPLE;
        if t >= WINDOW.0 - 1e-4 {
            let out = world
                .read_positions()
                .unwrap()
                .iter()
                .filter(|p| p[1] < PLATE - 2.0 * CELL)
                .count();
            samples.push((t, out as f32));
        }
    }
    let n = samples.len() as f32;
    let mt = samples.iter().map(|s| s.0).sum::<f32>() / n;
    let mc = samples.iter().map(|s| s.1).sum::<f32>() / n;
    let stt: f32 = samples.iter().map(|s| (s.0 - mt) * (s.0 - mt)).sum();
    let stc: f32 = samples.iter().map(|s| (s.0 - mt) * (s.1 - mc)).sum();
    let mass = material.density * cfg.particle_volume();
    stc / stt * mass / DEPTH
}

/// Exponent of `W = C (D - D0)^n` with `D0` searched over `[-limit, limit]`;
/// a negative `D0` is an opening wider than drawn.
fn beverloo_fit(widths: &[f32], flows: &[f32], limit: f32) -> (f32, f32, f32) {
    let mut best = (f32::INFINITY, 0.0, 0.0, 0.0);
    for step in 0..=200 {
        let d0 = limit * (step as f32 / 100.0 - 1.0);
        let xs: Vec<f32> = widths.iter().map(|d| (d - d0).ln()).collect();
        let ys: Vec<f32> = flows.iter().map(|w| w.ln()).collect();
        let n = xs.len() as f32;
        let mx = xs.iter().sum::<f32>() / n;
        let my = ys.iter().sum::<f32>() / n;
        let sxx: f32 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
        let sxy: f32 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
        let k = sxy / sxx;
        let c = my - k * mx;
        let res: f32 = xs
            .iter()
            .zip(&ys)
            .map(|(x, y)| (y - c - k * x).powi(2))
            .sum();
        if res < best.0 {
            best = (res, k, d0, c.exp());
        }
    }
    (best.1, best.2, best.3)
}

/// Offset `D0` of `W = C (D - D0)^(3/2)` from a straight line through `W^(2/3)` against `D`.
fn offset_at_three_halves(widths: &[f32], flows: &[f32]) -> f32 {
    let ys: Vec<f32> = flows.iter().map(|w| w.powf(2.0 / 3.0)).collect();
    let n = widths.len() as f32;
    let mx = widths.iter().sum::<f32>() / n;
    let my = ys.iter().sum::<f32>() / n;
    let sxx: f32 = widths.iter().map(|x| (x - mx) * (x - mx)).sum();
    let sxy: f32 = widths
        .iter()
        .zip(&ys)
        .map(|(x, y)| (x - mx) * (y - my))
        .sum();
    mx - my * sxx / sxy
}

#[test]
fn fits_recover_an_opening_wider_than_drawn() {
    let widths = [0.04f32, 0.05, 0.06, 0.075, 0.09];
    let flows: Vec<f32> = widths.iter().map(|d| 2.0 * (d + 0.004).powf(1.5)).collect();
    let (n, d0, _) = beverloo_fit(&widths, &flows, 3.0 * CELL);
    assert!(
        (d0 + 0.004).abs() < 1e-4 && (n - 1.5).abs() < 0.01,
        "{d0} {n}"
    );
    let fixed = offset_at_three_halves(&widths, &flows);
    assert!((fixed + 0.004).abs() < 1e-5, "{fixed}");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn slot_discharge_follows_beverloo() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let widths = [0.04f32, 0.05, 0.06, 0.075, 0.09];
    let flows: Vec<f32> = widths.iter().map(|&d| discharge(&engine, d)).collect();
    let rho = GranularMaterial::dry_sand().density;
    for (d, w) in widths.iter().zip(&flows) {
        println!(
            "D {:.3} m: {w:.3} kg/s per m depth, W / (rho sqrt(g) D^1.5) = {:.3}",
            d,
            w / (rho * 9.81f32.sqrt() * d.powf(1.5))
        );
    }
    let (n, d0, c) = beverloo_fit(&widths, &flows, 3.0 * CELL);
    println!(
        "fit: exponent {n:.3}, offset {:.2} mm ({:.2} cells), C = {:.3}",
        d0 * 1e3,
        d0 / CELL,
        c / (rho * 9.81f32.sqrt())
    );
    let (free, _, _) = beverloo_fit(&widths, &flows, 0.0);
    println!("fit with no offset: exponent {free:.3}");
    let fixed = offset_at_three_halves(&widths, &flows);
    println!(
        "fit with the 3/2 exponent: offset {:.2} mm ({:.2} cells)",
        fixed * 1e3,
        fixed / CELL
    );
    assert!(
        (n - 1.5).abs() < 0.15,
        "slot discharge exponent {n}, Beverloo 3/2"
    );
}
