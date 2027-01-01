//! Discharge of a flat-bottomed silo through a slot against the Beverloo law,
//! which for a plane (slot) orifice reads `W = C rho sqrt(g) (D - k d)^(3/2)`.
//!
//! The bin meets the conditions quoted by Mankoc et al. 2007 (Granular Matter 9,
//! "The flow rate of granular materials through an orifice", sec. I): bin width
//! over 2.5 `D` and over `D + 30 d`, with `d` taken as the cell, and fill height
//! over 1.2 bin widths to the end of the measurement. The criterion fixes the
//! exponent at 3/2 and takes the offset `k d` of a continuum without grains as
//! zero within one cell (Staron, Lagree, Popinet 2014, EPJE 37:5, find
//! `k = 0.56` grains for their mu(I) continuum); every width must lie on that
//! law within the spread of its own flow rate over four parts of the window.
//! `slot_discharge_follows_beverloo` spans 10 to 40 cells across at a 3 mm cell;
//! `slots_of_thirteen_cells_or_more_follow_beverloo` runs new widths of 13 cells
//! or more, one of them at a 2.25 mm cell.
//!
//! Run with `make test-granular-silo`.

use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId,
};

const CELL: f32 = 0.003;
const DEPTH_CELLS: f32 = 4.0;
const HALF_WIDTH: f32 = 0.16;
const PLATE: f32 = 0.6;
const PLATE_THICKNESS: f32 = 0.012;
const FILL: f32 = 0.8;
const SAMPLE: f32 = 0.025;
const WINDOW: (f32, f32) = (0.2, 0.7);
const PARTS: usize = 4;
const TENTHS: usize = 5;
const CAPACITY: u32 = 1 << 21;
const WIDTHS: [f32; 7] = [0.03, 0.04, 0.05, 0.06, 0.075, 0.09, 0.12];
/// Slots of 13 cells or more, as `(width, cell)`, none of them among `WIDTHS`.
const RESOLVED: [(f32, f32); 6] = [
    (0.045, CELL),
    (0.055, CELL),
    (0.0675, CELL),
    (0.0825, CELL),
    (0.105, CELL),
    (0.03, 0.00225),
];

/// Discharge through one slot, per m depth.
struct Discharge {
    /// Mean mass flow over the window, kg/s.
    flow: f32,
    /// Standard deviation of the flow over `PARTS` equal parts of the window, kg/s.
    scatter: f32,
    /// Fill height left in the bin at the end of the window, m.
    fill_end: f32,
    /// Mean mass flow over each 0.1 s of the window, kg/s.
    tenths: Vec<f32>,
}

/// Flow rates of `parts` equal parts of `(time, count)` samples, in counts per second.
fn part_rates(samples: &[(f32, f32)], parts: usize) -> Vec<f32> {
    let per = (samples.len() - 1) / parts;
    (0..parts)
        .map(|k| {
            let (a, b) = (samples[k * per], samples[(k + 1) * per]);
            (b.1 - a.1) / (b.0 - a.0)
        })
        .collect()
}

/// Sample standard deviation.
fn spread(values: &[f32]) -> f32 {
    let n = values.len() as f32;
    let mean = values.iter().sum::<f32>() / n;
    (values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (n - 1.0)).sqrt()
}

/// Discharge through a slot `d` wide at cells of `cell`, in a bin `DEPTH_CELLS` cells deep
/// holding at most `capacity` particles.
fn discharge(engine: &molla_compute::Engine, d: f32, cell: f32, capacity: u32) -> Discharge {
    let depth = DEPTH_CELLS * cell;
    let top = PLATE + PLATE_THICKNESS + FILL + 0.02;
    let mut cfg = GranularConfig::new([-HALF_WIDTH, 0.0, 0.0], [HALF_WIDTH, top, depth]);
    cfg.cell_size = cell;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = capacity;
    let material = GranularMaterial::dry_sand();
    let mut world = GranularWorld::new(engine, cfg, material).unwrap();
    let floor = PLATE + PLATE_THICKNESS;
    world
        .spawn_box(
            [-HALF_WIDTH, floor, 0.0],
            [HALF_WIDTH, floor + FILL, depth],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    let total = world.particle_count() as f32;
    let half = 0.5 * (HALF_WIDTH - 0.5 * d) + 0.02;
    let plate = |side: f32| {
        Collider::new(
            ColliderShape::Box {
                half_extents: [half, 0.5 * PLATE_THICKNESS, depth],
            },
            [
                side * (0.5 * d + half),
                PLATE + 0.5 * PLATE_THICKNESS,
                0.5 * depth,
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
                .filter(|p| p[1] < PLATE - 2.0 * cell)
                .count();
            samples.push((t, out as f32));
        }
    }
    let n = samples.len() as f32;
    let mt = samples.iter().map(|s| s.0).sum::<f32>() / n;
    let mc = samples.iter().map(|s| s.1).sum::<f32>() / n;
    let stt: f32 = samples.iter().map(|s| (s.0 - mt) * (s.0 - mt)).sum();
    let stc: f32 = samples.iter().map(|s| (s.0 - mt) * (s.1 - mc)).sum();
    let unit = material.density * cfg.particle_volume() / depth;
    let left = total - samples.last().unwrap().1;
    Discharge {
        flow: stc / stt * unit,
        scatter: spread(&part_rates(&samples, PARTS)) * unit,
        fill_end: left * cfg.particle_volume() / (2.0 * HALF_WIDTH * depth),
        tenths: part_rates(&samples, TENTHS)
            .iter()
            .map(|r| r * unit)
            .collect(),
    }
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

/// Offset `D0` and slope `s` of `W^(2/3) = s (D - D0)`, the law with exponent 3/2,
/// from a straight line through `W^(2/3)` against `D`.
fn three_halves_line(widths: &[f32], flows: &[f32]) -> (f32, f32) {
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
    let slope = sxy / sxx;
    (mx - my / slope, slope)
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
    let (fixed, slope) = three_halves_line(&widths, &flows);
    assert!((fixed + 0.004).abs() < 1e-5, "{fixed}");
    assert!((slope - 2.0f32.powf(2.0 / 3.0)).abs() < 1e-4, "{slope}");
}

#[test]
fn window_parts_give_rates_and_their_spread() {
    let samples: Vec<(f32, f32)> = (0..=8)
        .map(|i| {
            let t = 0.1 * i as f32;
            (
                t,
                if i <= 4 {
                    10.0 * t
                } else {
                    4.0 + 30.0 * (t - 0.4)
                },
            )
        })
        .collect();
    let rates = part_rates(&samples, 4);
    assert_eq!(rates.len(), 4);
    for (r, want) in rates.iter().zip([10.0, 10.0, 30.0, 30.0]) {
        assert!((r - want).abs() < 1e-3, "{rates:?}");
    }
    let sd = spread(&rates);
    assert!((sd - (400.0f32 / 3.0).sqrt()).abs() < 1e-3, "{sd}");
}

/// Breaches of the criterion for discharges `runs` through slots `widths` of a bin `bin` wide.
fn beverloo_failures(widths: &[f32], runs: &[Discharge], bin: f32) -> Vec<String> {
    let flows: Vec<f32> = runs.iter().map(|r| r.flow).collect();
    let (d0, slope) = three_halves_line(widths, &flows);
    let mut failures = Vec::new();
    for (&d, r) in widths.iter().zip(runs) {
        let off = r.flow - (slope * (d - d0)).powf(1.5);
        if bin <= 2.5 * d || bin <= d + 30.0 * CELL {
            failures.push(format!("D {d}: bin {bin} m too narrow"));
        }
        if r.fill_end <= 1.2 * bin {
            failures.push(format!("D {d}: fill fell to {:.3} m", r.fill_end));
        }
        if off.abs() > r.scatter {
            failures.push(format!(
                "D {d}: {off:.3} off the 3/2 line, spread {:.3}",
                r.scatter
            ));
        }
    }
    if d0.abs() > CELL {
        failures.push(format!("offset {:.2} cells, over one", d0 / CELL));
    }
    failures
}

#[test]
fn criterion_holds_the_law_offset_scatter_and_bin() {
    let runs = |d0: f32, kick: f32, fill: f32| -> Vec<Discharge> {
        WIDTHS
            .iter()
            .enumerate()
            .map(|(i, d)| Discharge {
                flow: 1000.0 * (d - d0).powf(1.5) * if i == 3 { 1.0 + kick } else { 1.0 },
                scatter: 0.4,
                fill_end: fill,
                tenths: Vec::new(),
            })
            .collect()
    };
    assert!(beverloo_failures(&WIDTHS, &runs(0.5 * CELL, 0.0, 0.5), 0.32).is_empty());
    let wide = beverloo_failures(&WIDTHS, &runs(-1.5 * CELL, 0.0, 0.5), 0.32);
    assert_eq!(wide, ["offset -1.50 cells, over one"]);
    let narrow = beverloo_failures(&WIDTHS, &runs(1.5 * CELL, 0.0, 0.5), 0.32);
    assert_eq!(narrow, ["offset 1.50 cells, over one"]);
    let kicked = beverloo_failures(&WIDTHS, &runs(0.0, 0.1, 0.5), 0.32);
    assert!(
        kicked.iter().any(|f| f.starts_with("D 0.06:")),
        "{kicked:?}"
    );
    let low = beverloo_failures(&WIDTHS, &runs(0.0, 0.0, 0.38), 0.32);
    assert_eq!(low.len(), WIDTHS.len(), "{low:?}");
    let tight = beverloo_failures(&WIDTHS, &runs(0.0, 0.0, 0.5), 0.29);
    assert_eq!(tight, ["D 0.12: bin 0.29 m too narrow"]);
}

#[test]
#[ignore = "GPU; fails: the 30 mm slot, 10 cells across, flows 20% below the 3/2 line"]
fn slot_discharge_follows_beverloo() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let runs: Vec<Discharge> = WIDTHS
        .iter()
        .map(|&d| discharge(&engine, d, CELL, 1 << 20))
        .collect();
    let flows: Vec<f32> = runs.iter().map(|r| r.flow).collect();
    let rho = GranularMaterial::dry_sand().density;
    let bin = 2.0 * HALF_WIDTH;
    let (d0, slope) = three_halves_line(&WIDTHS, &flows);
    println!(
        "fit with the 3/2 exponent: offset {:.2} mm ({:.2} cells)",
        d0 * 1e3,
        d0 / CELL
    );
    for (&d, r) in WIDTHS.iter().zip(&runs) {
        println!(
            "D {d:.3} m: {:.3} +- {:.3} kg/s per m depth, W / (rho sqrt(g) D^1.5) = {:.3}, \
             off the 3/2 line {:+.3}, bin / D {:.2}, end fill / bin {:.2}",
            r.flow,
            r.scatter,
            r.flow / (rho * 9.81f32.sqrt() * d.powf(1.5)),
            r.flow - (slope * (d - d0)).powf(1.5),
            bin / d,
            r.fill_end / bin
        );
    }
    let (n, free, _) = beverloo_fit(&WIDTHS, &flows, 3.0 * CELL);
    println!(
        "free exponent: {n:.3} at offset {:.2} cells (search bound 3)",
        free / CELL
    );
    let failures = beverloo_failures(&WIDTHS, &runs, bin);
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
#[ignore = "GPU; fails: its 3 mm slots sit 5% below those of the first run, cause open"]
fn slots_of_thirteen_cells_or_more_follow_beverloo() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let widths: Vec<f32> = RESOLVED.iter().map(|r| r.0).collect();
    let runs: Vec<Discharge> = RESOLVED
        .iter()
        .map(|&(d, cell)| discharge(&engine, d, cell, CAPACITY))
        .collect();
    let flows: Vec<f32> = runs.iter().map(|r| r.flow).collect();
    let rho = GranularMaterial::dry_sand().density;
    let bin = 2.0 * HALF_WIDTH;
    let (d0, slope) = three_halves_line(&widths, &flows);
    let coarse = RESOLVED.len() - 1;
    let (d0_coarse, slope_coarse) = three_halves_line(&widths[..coarse], &flows[..coarse]);
    println!(
        "fit with the 3/2 exponent: offset {:.2} mm ({:.2} cells); {CELL} m cells only: {:.2} mm",
        d0 * 1e3,
        d0 / CELL,
        d0_coarse * 1e3
    );
    for (&(d, cell), r) in RESOLVED.iter().zip(&runs) {
        println!(
            "D {d:.4} m at {cell} m cells ({:.1} across): {:.3} +- {:.3} kg/s per m depth, \
             W / (rho sqrt(g) D^1.5) = {:.3}, off the 3/2 line {:+.3}, \
             off the {CELL} m line {:+.3}, bin / D {:.2}, end fill / bin {:.2}",
            d / cell,
            r.flow,
            r.scatter,
            r.flow / (rho * 9.81f32.sqrt() * d.powf(1.5)),
            r.flow - (slope * (d - d0)).powf(1.5),
            r.flow - (slope_coarse * (d - d0_coarse)).powf(1.5),
            bin / d,
            r.fill_end / bin
        );
    }
    let failures = beverloo_failures(&widths, &runs, bin);
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
#[ignore = "GPU diagnostic: repeats and particle capacity at 40, 45 and 50 mm"]
fn repeats_and_capacity_at_40_45_50_mm() {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let rho = GranularMaterial::dry_sand().density;
    for capacity in [1u32 << 20, 1 << 21] {
        for repeat in 1..=2 {
            for d in [0.04f32, 0.045, 0.05] {
                let r = discharge(&engine, d, CELL, capacity);
                let tenths: Vec<String> = r.tenths.iter().map(|w| format!("{w:.2}")).collect();
                println!(
                    "capacity 2^{} repeat {repeat} D {d:.3} m: {:.3} +- {:.3} kg/s per m depth, \
                     W / (rho sqrt(g) D^1.5) = {:.3}, per 0.1 s [{}]",
                    capacity.trailing_zeros(),
                    r.flow,
                    r.scatter,
                    r.flow / (rho * 9.81f32.sqrt() * d.powf(1.5)),
                    tenths.join(", ")
                );
            }
        }
    }
}
