//! Probe, not committed: the gap two bodies of sand keep when they meet on the grid.
use molla_granular::{GranularConfig, GranularMaterial, cpu::CpuGranular};

const CELL: f32 = 0.01;

fn run(gravity: f32, speed: f32, gap: f32, cell: f32) {
    let (w, d) = (12.0 * cell, 4.0 * cell);
    let mut cfg = GranularConfig::new([0.0; 3], [40.0 * cell, d, d])
        .with_mirror(0, 0)
        .with_mirror(1, 0)
        .with_mirror(1, 1)
        .with_mirror(2, 0)
        .with_mirror(2, 1);
    cfg.cell_size = cell;
    cfg.gravity = [-gravity, 0.0, 0.0];
    let mut s = CpuGranular::new(cfg, GranularMaterial::dry_sand());
    s.spawn_box([0.0; 3], [w, d, d], [0.0; 3]);
    let first = s.particles.len();
    s.spawn_box(
        [w + gap * cell, 0.0, 0.0],
        [2.0 * w + gap * cell, d, d],
        [-speed, 0.0, 0.0],
    );
    let dt = 5e-5;
    for k in 0..=8000 {
        if k % 1000 == 0 {
            let edge = |r: &[molla_granular::cpu::CpuParticle], up: bool| {
                let xs = r.iter().map(|p| p.x.x);
                if up {
                    xs.fold(f32::MIN, f32::max)
                } else {
                    xs.fold(f32::MAX, f32::min)
                }
            };
            let hi = edge(&s.particles[..first], true);
            let lo = edge(&s.particles[first..], false);
            let mid = 0.5 * (hi + lo);
            let bins: Vec<String> = (-4..4)
                .map(|b| {
                    let a = mid + b as f32 * 0.5 * cell;
                    let c = a + 0.5 * cell;
                    let within = |x: f32| x >= a && x < c;
                    let n = s.particles.iter().filter(|p| within(p.x.x)).count();
                    format!("{:.2}", n as f32 / 64.0)
                })
                .collect();
            let near: Vec<_> = s
                .particles
                .iter()
                .filter(|p| (p.x.x - mid).abs() < 1.5 * cell)
                .collect();
            let n = near.len().max(1) as f32;
            let gain = near.iter().map(|p| p.volume_correction).sum::<f32>() / n;
            let j = near.iter().map(|p| p.f.determinant()).sum::<f32>() / n;
            println!(
                "GAP g {gravity} v {speed} start {gap} cell {cell} t {:.2} gap {:.2} cells density {} near: gain {gain:.4} det F {j:.4}",
                k as f32 * dt,
                (lo - hi) / cell,
                bins.join(" ")
            );
        }
        s.substep(dt, k as f32 * dt);
    }
}

#[test]
#[ignore]
fn gap_that_two_bodies_keep() {
    run(0.0, 0.1, 3.0, CELL);
    run(9.81, 0.0, 3.0, CELL);
    run(9.81, 0.0, 1.0, CELL);
    run(9.81, 0.0, 3.0, 0.5 * CELL);
}
