//! Two identical sand castles released side by side: dry sand on the left
//! slumps into a heap, the damp-sand preset on the right keeps its walls,
//! towers and crenels.
//!
//! `cargo run --release -p molla-granular --example sand_castle -- out.mp4`

mod common;

use std::time::Instant;

use common::{Camera, Look, Renderer, VideoWriter, ease};
use glam::Vec3;
use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, MaterialId};

const FPS: u32 = 30;
const CENTRES: [f32; 2] = [-0.17, 0.17];
const KEEP: f32 = 0.06;
const KEEP_TOP: f32 = 0.07;
const TOWER: f32 = 0.014;
const TOWER_TOP: f32 = 0.1;
const SPIRE: f32 = 0.024;
const SPIRE_TOP: f32 = 0.12;
const STILL_FRAMES: u32 = 24;
const SLOW_FRAMES: u32 = 96;
const SLOW_MOTION: f32 = 4.0;
const END_FRAMES: u32 = 150;

/// Non-overlapping boxes `(min, max, tag)` of a castle centred on `cx`.
fn castle(cx: f32) -> Vec<([f32; 3], [f32; 3], u32)> {
    let mut parts = vec![([cx - KEEP, 0.0, -KEEP], [cx + KEEP, KEEP_TOP, KEEP], 0)];
    let corner = KEEP - TOWER;
    for sx in [-1.0, 1.0] {
        for sz in [-1.0, 1.0] {
            let (tx, tz) = (cx + sx * corner, sz * corner);
            parts.push((
                [tx - TOWER, KEEP_TOP, tz - TOWER],
                [tx + TOWER, TOWER_TOP, tz + TOWER],
                1,
            ));
            for (ox, oz) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                let (bx, bz) = (tx + ox * 0.01, tz + oz * 0.01);
                parts.push((
                    [bx - 0.004, TOWER_TOP, bz - 0.004],
                    [bx + 0.004, TOWER_TOP + 0.01, bz + 0.004],
                    1,
                ));
            }
        }
    }
    parts.push((
        [cx - SPIRE, KEEP_TOP, -SPIRE],
        [cx + SPIRE, SPIRE_TOP, SPIRE],
        1,
    ));
    for a in [-0.026f32, -0.006, 0.014] {
        for s in [-1.0f32, 1.0] {
            let edge = s * (KEEP - 0.006);
            parts.push((
                [cx + a, KEEP_TOP, edge - 0.006],
                [cx + a + 0.01, KEEP_TOP + 0.012, edge + 0.006],
                0,
            ));
            parts.push((
                [cx + edge - 0.006, KEEP_TOP, a],
                [cx + edge + 0.006, KEEP_TOP + 0.012, a + 0.01],
                0,
            ));
        }
    }
    parts
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "target/granular/sand_castle.mp4".into());
    let engine = molla_granular::engine()?;
    let mut cfg = GranularConfig::new([-0.36, 0.0, -0.16], [0.36, 0.2, 0.16]);
    cfg.cell_size = 0.004;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 1 << 20;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand())?;
    let damp = world.add_material(GranularMaterial::damp_sand())?;
    for (cx, material, base) in [(CENTRES[0], MaterialId(0), 0), (CENTRES[1], damp, 2)] {
        for (min, max, tag) in castle(cx) {
            world.spawn_box(min, max, material, base + tag, [0.0; 3])?;
        }
    }

    let look = Look {
        sun: Vec3::new(0.4, 0.75, 0.52).normalize(),
        grid_spacing: 0.05,
        ..Look::new(
            0.62 * cfg.particle_spacing(),
            Vec3::new(0.0, 0.05, 0.0),
            0.4,
        )
    };
    let renderer = Renderer::new(&world, look);
    renderer.set_palette(&[
        [0.90, 0.79, 0.58],
        [0.84, 0.71, 0.50],
        [0.56, 0.43, 0.29],
        [0.49, 0.37, 0.24],
    ]);

    let total = STILL_FRAMES + SLOW_FRAMES + END_FRAMES;
    let mut video = VideoWriter::new(&out, FPS)?;
    let start = Instant::now();
    for frame in 0..total {
        let substeps = if frame < STILL_FRAMES {
            0
        } else if frame < STILL_FRAMES + SLOW_FRAMES {
            world.step(1.0 / (FPS as f32 * SLOW_MOTION))?
        } else {
            world.step(1.0 / FPS as f32)?
        };
        let k = ease(frame as f32 / (total - 1) as f32);
        let camera = Camera::orbit(
            Vec3::new(0.0, 0.045, 0.0),
            0.78 - 0.1 * k,
            0.2 + 0.08 * k,
            200.0 + 50.0 * k,
            40.0,
        );
        let rgb = renderer.render(&world, &[], &camera);
        video.push(&rgb)?;
        if frame % 15 == 0 || frame + 1 == total {
            let ps = world.read_particles()?;
            let top = |m: u32| {
                ps.iter()
                    .filter(|p| p.material.0 == m)
                    .map(|p| p.position[1])
                    .fold(0.0f32, f32::max)
            };
            println!(
                "frame {frame:3}  sim time {:.3} s  substeps {substeps}  particles {}  top dry {:.1} mm damp {:.1} mm  wall {:.0} s",
                world.time(),
                ps.len(),
                1e3 * top(0),
                1e3 * top(damp.0),
                start.elapsed().as_secs_f64()
            );
        }
    }
    video.finish()?;
    Ok(())
}
