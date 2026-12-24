//! Three steel balls dropped from different heights into a layered sand bed,
//! cut in half along the frictionless front wall so the craters show in section.
//!
//! `cargo run --release -p molla-granular --example sand_impact -- out.mp4`

mod common;

use std::time::Instant;

use common::{Camera, Look, Renderer, Shape, VideoWriter, ease};
use glam::Vec3;
use molla_granular::{
    Body, BodyId, Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld,
    MaterialId,
};

const FPS: u32 = 30;
const HALF_WIDTH: f32 = 0.3;
const DEPTH: f32 = 0.15;
const BED: f32 = 0.1;
const BANDS: u32 = 5;
const RADIUS: f32 = 0.03;
const DROPS: [(f32, f32); 3] = [(-0.19, 0.04), (0.0, 0.15), (0.19, 0.4)];
const HOLD_FRAMES: u32 = 15;
const IMPACT_FRAMES: u32 = 120;
const SLOW_MOTION: f32 = 4.0;
const END_FRAMES: u32 = 150;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "target/granular/sand_impact.mp4".into());
    let engine = molla_granular::engine()?;
    let mut cfg = GranularConfig::new([-HALF_WIDTH, 0.0, 0.0], [HALF_WIDTH, 0.6, DEPTH]);
    cfg.cell_size = 0.004;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 21;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand())?;
    let band = BED / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        world.spawn_box(
            [-HALF_WIDTH, y, 0.0],
            [HALF_WIDTH, y + band, DEPTH],
            MaterialId(0),
            b % 2,
            [0.0; 3],
        )?;
    }
    for _ in 0..20 {
        world.step(1.0 / 60.0)?;
    }
    let surface = world
        .read_positions()?
        .iter()
        .map(|p| p[1])
        .fold(0.0f32, f32::max);

    let look = Look {
        sun: Vec3::new(0.45, 0.72, -0.53).normalize(),
        grid_spacing: 0.05,
        ..Look::new(
            0.62 * cfg.particle_spacing(),
            Vec3::new(0.0, 0.15, 0.5 * DEPTH),
            0.45,
        )
    };
    let renderer = Renderer::new(&world, look);
    renderer.set_palette(&[[0.88, 0.76, 0.56], [0.55, 0.36, 0.24]]);

    let mut video = VideoWriter::new(&out, FPS)?;
    let total = HOLD_FRAMES + IMPACT_FRAMES + END_FRAMES;
    let mut balls: Vec<BodyId> = Vec::new();
    let start = Instant::now();
    for frame in 0..total {
        if frame == HOLD_FRAMES {
            for &(x, h) in &DROPS {
                let at = [x, surface + h + RADIUS, 0.0];
                let full = Body::solid(
                    Collider::new(ColliderShape::Sphere { radius: RADIUS }, at),
                    7800.0,
                )
                .ok_or("sphere has a solid mass")?;
                let half = Body {
                    mass: 0.5 * full.mass,
                    ..full
                }
                .with_free_axes([true, true, false], [false, false, true]);
                balls.push(world.add_body(half)?);
            }
        }
        let dt = if (HOLD_FRAMES..HOLD_FRAMES + IMPACT_FRAMES).contains(&frame) {
            1.0 / (FPS as f32 * SLOW_MOTION)
        } else {
            1.0 / FPS as f32
        };
        let substeps = world.step(dt)?;
        let mut shapes = Vec::new();
        for b in world.bodies() {
            for mut s in Shape::from_collider(&b.collider, [0.72, 0.74, 0.78]) {
                s.gloss = 0.8;
                shapes.push(s);
            }
        }
        let t = frame as f32 / FPS as f32;
        let k = ease(t / (total as f32 / FPS as f32));
        let camera = Camera::orbit(
            Vec3::new(0.0, 0.11 + 0.02 * k, 0.5 * DEPTH * k),
            0.82 - 0.12 * k,
            0.06 + 0.34 * k,
            268.0 - 26.0 * k,
            40.0,
        );
        let rgb = renderer.render(&world, &shapes, &camera);
        video.push(&rgb)?;
        if frame % 15 == 0 || frame + 1 == total {
            let depths: Vec<String> = balls
                .iter()
                .map(|&id| {
                    let c = world.body(id).unwrap().collider;
                    format!(
                        "{:+.1} mm @ {:+.2} m/s",
                        1e3 * (surface - (c.position[1] - RADIUS)),
                        c.linear_velocity[1]
                    )
                })
                .collect();
            println!(
                "frame {frame:3}  sim time {:.3} s  substeps {substeps}  particles {}  penetration [{}]  wall {:.0} s",
                world.time(),
                world.particle_count(),
                depths.join(", "),
                start.elapsed().as_secs_f64()
            );
        }
    }
    video.finish()?;
    Ok(())
}
