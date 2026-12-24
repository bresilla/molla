//! A steel ball driven down through a dry mound and a damp-sand mound,
//! cut in half along the frictionless front wall so the bores show in section.
//!
//! `cargo run --release -p molla-granular --example sand_mound -- out.mp4`

mod common;

use std::time::Instant;

use common::{Camera, Look, Renderer, Shape, VideoWriter, ease};
use glam::Vec3;
use molla_granular::{
    Body, BodyId, Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld,
    MaterialId,
};

const FPS: u32 = 30;
const CENTRES: [f32; 2] = [-0.16, 0.16];
const RADIUS: f32 = 0.13;
const SLOPE_DEG: f32 = 30.0;
const BANDS: u32 = 6;
const BALL: f32 = 0.028;
const SPEED: f32 = 3.5;
const STILL_FRAMES: u32 = 15;
const SETTLE_FRAMES: u32 = 15;
const IMPACT_FRAMES: u32 = 150;
const SLOW_MOTION: f32 = 4.0;
const END_FRAMES: u32 = 120;

/// Jittered lattice points of spacing `s` inside the half cone at `cx`.
fn mound(cx: f32, s: f32) -> Vec<[f32; 3]> {
    let height = RADIUS * SLOPE_DEG.to_radians().tan();
    let n = (RADIUS / s).ceil() as i32;
    let mut out = Vec::new();
    let mut h = 0x9e37_79b9u32;
    let mut jitter = || {
        h ^= h << 13;
        h ^= h >> 17;
        h ^= h << 5;
        (h & 0xffff) as f32 / 65535.0
    };
    for i in -n..n {
        for j in 0..(height / s).ceil() as i32 {
            for k in 0..n {
                let p = Vec3::new(
                    (i as f32 + jitter()) * s,
                    (j as f32 + jitter()) * s,
                    (k as f32 + jitter()) * s,
                );
                let r = (p.x * p.x + p.z * p.z).sqrt();
                if p.y < height * (1.0 - r / RADIUS) {
                    out.push([cx + p.x, p.y, p.z]);
                }
            }
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "target/granular/sand_mound.mp4".into());
    let engine = molla_granular::engine()?;
    let mut cfg = GranularConfig::new([-0.32, 0.0, 0.0], [0.32, 0.2, 0.16]);
    cfg.cell_size = 0.003;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 1 << 20;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand())?;
    let damp = world.add_material(GranularMaterial::damp_sand())?;
    let height = RADIUS * SLOPE_DEG.to_radians().tan();
    for (cx, material, base) in [(CENTRES[0], MaterialId(0), 0), (CENTRES[1], damp, 2)] {
        let points = mound(cx, cfg.particle_spacing());
        let band = height / BANDS as f32;
        for b in 0..BANDS {
            let layer: Vec<[f32; 3]> = points
                .iter()
                .copied()
                .filter(|p| ((p[1] / band) as u32).min(BANDS - 1) == b)
                .collect();
            world.spawn(&layer, [0.0; 3], material, base + b % 2)?;
        }
    }

    let look = Look {
        sun: Vec3::new(0.45, 0.72, -0.53).normalize(),
        grid_spacing: 0.05,
        ..Look::new(
            0.62 * cfg.particle_spacing(),
            Vec3::new(0.0, 0.05, 0.06),
            0.38,
        )
    };
    let renderer = Renderer::new(&world, look);
    renderer.set_palette(&[
        [0.90, 0.79, 0.58],
        [0.72, 0.56, 0.38],
        [0.56, 0.43, 0.29],
        [0.40, 0.29, 0.19],
    ]);

    let total = STILL_FRAMES + SETTLE_FRAMES + IMPACT_FRAMES + END_FRAMES;
    let impact = STILL_FRAMES + SETTLE_FRAMES;
    let mut video = VideoWriter::new(&out, FPS)?;
    let mut balls: Vec<BodyId> = Vec::new();
    let start = Instant::now();
    for frame in 0..total {
        if frame == impact {
            for cx in CENTRES {
                let mut c = Collider::new(
                    ColliderShape::Sphere { radius: BALL },
                    [cx, height + BALL + 0.004, 0.0],
                );
                c.linear_velocity = [0.0, -SPEED, 0.0];
                let full = Body::solid(c, 7800.0).ok_or("sphere has a solid mass")?;
                let half = Body {
                    mass: 0.5 * full.mass,
                    ..full
                }
                .with_free_axes([true, true, false], [false, false, true]);
                balls.push(world.add_body(half)?);
            }
        }
        let substeps = if frame < STILL_FRAMES {
            0
        } else if (impact..impact + IMPACT_FRAMES).contains(&frame) {
            world.step(1.0 / (FPS as f32 * SLOW_MOTION))?
        } else {
            world.step(1.0 / FPS as f32)?
        };
        let mut shapes = Vec::new();
        for b in world.bodies() {
            for mut s in Shape::from_collider(&b.collider, [0.72, 0.74, 0.78]) {
                s.gloss = 0.8;
                shapes.push(s);
            }
        }
        let k = ease(frame as f32 / (total - 1) as f32);
        let camera = Camera::orbit(
            Vec3::new(0.0, 0.04, 0.04 * k),
            0.74 - 0.08 * k,
            0.07 + 0.2 * k,
            270.0 - 22.0 * k,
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
                        "bottom {:+.1} mm @ {:+.2} m/s",
                        1e3 * (c.position[1] - BALL),
                        c.linear_velocity[1]
                    )
                })
                .collect();
            println!(
                "frame {frame:3}  sim time {:.3} s  substeps {substeps}  particles {}  apex {:.1} mm  balls [{}]  wall {:.0} s",
                world.time(),
                world.particle_count(),
                1e3 * height,
                depths.join(", "),
                start.elapsed().as_secs_f64()
            );
        }
    }
    video.finish()?;
    Ok(())
}
