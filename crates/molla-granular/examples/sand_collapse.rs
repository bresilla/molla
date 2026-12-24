//! A layered sand column released by a rising gate in a frictionless channel,
//! the plane-strain collapse of `tests/collapse.rs`, filmed to H.264.
//!
//! `cargo run --release -p molla-granular --example sand_collapse -- out.mp4`

mod common;

use std::time::Instant;

use common::{Camera, Look, Renderer, Shape, ShapeKind, VideoWriter, ease};
use glam::{Mat4, Vec3};
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId,
};

const FPS: u32 = 30;
const WIDTH: f32 = 0.1;
const HEIGHT: f32 = 0.3;
const DEPTH: f32 = 0.12;
const BANDS: u32 = 10;
const HOLD_FRAMES: u32 = 30;
const SLOW_FRAMES: u32 = 192;
const SLOW_MOTION: f32 = 4.0;
const END_FRAMES: u32 = 60;
const GATE_SPEED: f32 = 3.0;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "target/granular/sand_collapse.mp4".into());
    let engine = molla_granular::engine()?;
    let mut cfg = GranularConfig::new([0.0, 0.0, 0.0], [0.65, HEIGHT + 0.04, DEPTH]);
    cfg.cell_size = 0.004;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 600_000;
    let material = GranularMaterial {
        friction_angle: 28.0,
        ..GranularMaterial::dry_sand()
    };
    let mut world = GranularWorld::new(&engine, cfg, material)?;
    let band = HEIGHT / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        world.spawn_box(
            [0.0, y, 0.0],
            [WIDTH, y + band, DEPTH],
            MaterialId(0),
            b % 2,
            [0.0; 3],
        )?;
    }
    let gate_half = [0.005, 0.22, 0.5 * DEPTH + 0.01];
    let mut gate = Collider::new(
        ColliderShape::Box {
            half_extents: gate_half,
        },
        [WIDTH + gate_half[0], gate_half[1], 0.5 * DEPTH],
    )
    .with_friction(0.0);
    world.set_colliders(&[gate])?;

    let look = Look {
        grid_spacing: 0.05,
        ..Look::new(
            0.62 * cfg.particle_spacing(),
            Vec3::new(0.3, 0.12, 0.5 * DEPTH),
            0.5,
        )
    };
    let renderer = Renderer::new(&world, look);
    renderer.set_palette(&[[0.88, 0.76, 0.56], [0.55, 0.36, 0.24]]);
    let back = Shape::new(
        ShapeKind::Box,
        Mat4::from_translation(Vec3::new(-0.006, 0.5 * HEIGHT + 0.02, 0.5 * DEPTH))
            * Mat4::from_scale(Vec3::new(0.006, 0.5 * HEIGHT + 0.02, 0.5 * DEPTH + 0.01)),
        [0.5, 0.52, 0.56],
    );

    let mut video = VideoWriter::new(&out, FPS)?;
    let total = HOLD_FRAMES + SLOW_FRAMES + END_FRAMES;
    let start = Instant::now();
    for frame in 0..total {
        let dt = if (HOLD_FRAMES..HOLD_FRAMES + SLOW_FRAMES).contains(&frame) {
            1.0 / (FPS as f32 * SLOW_MOTION)
        } else {
            1.0 / FPS as f32
        };
        if frame == HOLD_FRAMES {
            gate = Collider {
                linear_velocity: [0.0, GATE_SPEED, 0.0],
                ..world.colliders()[0]
            };
            world.set_colliders(&[gate])?;
        }
        let gate_open = world
            .colliders()
            .first()
            .is_some_and(|c| c.position[1] - gate_half[1] > HEIGHT + 0.05);
        if gate_open {
            world.set_colliders(&[])?;
        }
        let substeps = world.step(dt)?;
        let mut shapes = vec![back];
        if let Some(c) = world.colliders().first() {
            shapes.extend(Shape::from_collider(c, [0.62, 0.64, 0.68]));
        }
        let t = frame as f32 / FPS as f32;
        let k = ease((frame as f32 - HOLD_FRAMES as f32) / SLOW_FRAMES as f32);
        let camera = Camera::orbit(
            Vec3::new(0.12 + 0.13 * k, 0.15 - 0.09 * k, 0.5 * DEPTH),
            0.86 - 0.22 * k,
            0.26,
            64.0 + 3.0 * t,
            40.0,
        );
        let rgb = renderer.render(&world, &shapes, &camera);
        video.push(&rgb)?;
        if frame % 30 == 0 {
            println!(
                "frame {frame:3}  sim time {:.3} s  substeps {substeps}  particles {}  wall {:.0} s",
                world.time(),
                world.particle_count(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    video.finish()?;
    Ok(())
}
