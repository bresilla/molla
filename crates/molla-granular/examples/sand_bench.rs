//! Substep timing of a collapsing sand block at several particle counts.
//!
//! `cargo run --release -p molla-granular --example sand_bench -- 100000 300000 1000000`

use std::time::Instant;

use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, MaterialId};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let counts: Vec<u32> = std::env::args()
        .skip(1)
        .map(|a| a.parse())
        .collect::<Result<_, _>>()?;
    let counts = if counts.is_empty() {
        vec![100_000, 300_000, 1_000_000]
    } else {
        counts
    };
    let engine = molla_granular::engine()?;
    if let Some(info) = engine.adapter_info() {
        println!(
            "adapter: {} ({}, driver {})",
            info.name, info.backend, info.driver_info
        );
    }
    for n in counts {
        let mut cfg = GranularConfig::new([-0.75, 0.0, -0.75], [0.75, 0.9, 0.75]);
        cfg.max_particles = n + 1024;
        let spacing = cfg.particle_spacing();
        let side = (n as f32).cbrt() * spacing;
        let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand())?;
        world.spawn_box(
            [-0.75, 0.0, -side / 2.0],
            [-0.75 + side, side, side / 2.0],
            MaterialId(0),
            0,
            [0.0; 3],
        )?;
        let dt = world.stable_substep();
        world.step_substeps(dt, 64)?;
        world.wait()?;
        let substeps = 150;
        let mut ms = f64::INFINITY;
        for _ in 0..4 {
            let start = Instant::now();
            world.step_substeps(dt, substeps)?;
            world.wait()?;
            ms = ms.min(start.elapsed().as_secs_f64() * 1e3 / f64::from(substeps));
        }
        let frame = (1.0 / 60.0 / f64::from(dt)).ceil();
        println!(
            "particles {:>8}  grid {:?}  native_atomics {}  wall (best of 4 x 150) {:.3} ms/substep  dt {:.2e} s  1/60 s frame = {} substeps = {:.1} ms",
            world.particle_count(),
            world.config().grid_dims(),
            world.uses_native_atomics(),
            ms,
            dt,
            frame,
            ms * frame
        );
        if let Ok(p) = world.profile_substeps(dt, 64) {
            println!(
                "    gpu per substep: blocks {:.3}  p2g {:.3}  grid {:.3}  g2p {:.3}  sort {:.3} ({} sorts / 64)  total {:.3} ms  {:?}",
                p.blocks_ms,
                p.p2g_ms,
                p.grid_ms,
                p.g2p_ms,
                p.sort_ms,
                p.sorts,
                p.total_ms(),
                world.grid_usage()
            );
        }
    }
    Ok(())
}
