//! Dry sand poured from a nozzle onto a rough floor, filmed to H.264.
//!
//! `cargo run --release -p molla-granular --example sand_pour -- out.mp4 [seconds]`

mod common;

use std::time::Instant;

use common::{Camera, Look, Renderer, Shape, ShapeKind, VideoWriter};
use glam::{Mat4, Vec3};
use molla_granular::{Emitter, GranularConfig, GranularMaterial, GranularWorld};

const FPS: u32 = 30;
const SECONDS: f32 = 16.0;
const POUR_SECONDS: f32 = 11.0;
const BAND_SECONDS: f32 = 1.5;
const NOZZLE: [f32; 3] = [0.0, 0.3, 0.0];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "target/granular/sand_pour.mp4".into());
    let engine = molla_granular::engine()?;
    let mut cfg = GranularConfig::new([-0.6, 0.0, -0.6], [0.6, 0.6, 0.6]);
    cfg.cell_size = 0.008;
    cfg.wall_friction = 0.6;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 700_000;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand())?;
    let nozzle = world.add_emitter(Emitter::new(NOZZLE, [0.0, -1.0, 0.0], 0.035, 0.6));

    let look = Look::new(0.62 * cfg.particle_spacing(), Vec3::new(0.0, 0.2, 0.0), 0.8);
    let renderer = Renderer::new(&world, look);
    renderer.set_palette(&[[0.86, 0.72, 0.52], [0.66, 0.45, 0.31]]);
    let tube = Shape {
        gloss: 0.6,
        ..Shape::new(
            ShapeKind::Cylinder,
            Mat4::from_translation(Vec3::from(NOZZLE) + Vec3::new(0.0, 0.05, 0.0))
                * Mat4::from_scale(Vec3::new(0.041, 0.05, 0.041)),
            [0.55, 0.57, 0.6],
        )
    };

    let mut video = VideoWriter::new(&out, FPS)?;
    let seconds: f32 = std::env::args()
        .nth(2)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(SECONDS);
    let frames = (seconds * FPS as f32) as u32;
    let dt = 1.0 / FPS as f32;
    let start = Instant::now();
    for frame in 0..frames {
        let t = frame as f32 * dt;
        if let Some(e) = world.emitter_mut(nozzle) {
            e.enabled = t < POUR_SECONDS;
            e.tag = (t / BAND_SECONDS) as u32 % 2;
        }
        let sim = Instant::now();
        let substeps = world.step(dt)?;
        world.wait()?;
        let sim_ms = sim.elapsed().as_secs_f64() * 1e3;
        let camera = Camera::orbit(Vec3::new(0.0, 0.1, 0.0), 1.0, 0.36, 35.0 + 6.0 * t, 40.0);
        let rgb = renderer.render(&world, &[tube], &camera);
        video.push(&rgb)?;
        if frame % 30 == 0 {
            println!(
                "t {t:5.2} s  particles {:>7}  substeps {substeps}  sim {sim_ms:6.1} ms  wall {:.0} s",
                world.particle_count(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    video.finish()?;
    Ok(())
}
