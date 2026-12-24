//! A layered sand silo draining through a slot onto the floor, the geometry of
//! `tests/silo.rs` in a deeper slab, filmed to H.264.
//!
//! `cargo run --release -p molla-granular --example sand_silo -- out.mp4`

mod common;

use std::time::Instant;

use common::{Camera, Look, Renderer, Shape, ShapeKind, VideoWriter, ease};
use glam::{Mat4, Vec3};
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId,
};

const FPS: u32 = 30;
const HALF_WIDTH: f32 = 0.2;
const PLATE: f32 = 0.25;
const PLATE_THICKNESS: f32 = 0.012;
const FILL: f32 = 0.35;
const DEPTH: f32 = 0.06;
const SLOT: f32 = 0.06;
const BANDS: u32 = 7;
const HOLD_FRAMES: u32 = 30;
const FLOW_FRAMES: u32 = 270;
const SLOW_MOTION: f32 = 2.0;
const END_FRAMES: u32 = 45;
const WALL: f32 = 0.006;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "target/granular/sand_silo.mp4".into());
    let engine = molla_granular::engine()?;
    let top = PLATE + PLATE_THICKNESS + FILL + 0.02;
    let mut cfg = GranularConfig::new([-HALF_WIDTH, 0.0, 0.0], [HALF_WIDTH, top, DEPTH]);
    cfg.cell_size = 0.004;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 21;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand())?;
    let floor = PLATE + PLATE_THICKNESS;
    let band = FILL / BANDS as f32;
    for b in 0..BANDS {
        let y = floor + b as f32 * band;
        world.spawn_box(
            [-HALF_WIDTH, y, 0.0],
            [HALF_WIDTH, y + band, DEPTH],
            MaterialId(0),
            b % 2,
            [0.0; 3],
        )?;
    }
    let half = 0.5 * (HALF_WIDTH - 0.5 * SLOT) + 0.02;
    let plate = |side: f32| {
        Collider::new(
            ColliderShape::Box {
                half_extents: [half, 0.5 * PLATE_THICKNESS, DEPTH],
            },
            [
                side * (0.5 * SLOT + half),
                PLATE + 0.5 * PLATE_THICKNESS,
                0.5 * DEPTH,
            ],
        )
        .with_friction(0.5)
    };
    let gate = Collider::new(
        ColliderShape::Box {
            half_extents: [0.5 * SLOT + 0.004, 0.5 * PLATE_THICKNESS, DEPTH],
        },
        [0.0, PLATE + 0.5 * PLATE_THICKNESS, 0.5 * DEPTH],
    )
    .with_friction(0.5);
    let plates = [plate(-1.0), plate(1.0)];
    world.set_colliders(&[plates[0], plates[1], gate])?;

    let look = Look {
        grid_spacing: 0.05,
        ..Look::new(
            0.62 * cfg.particle_spacing(),
            Vec3::new(0.0, 0.3, 0.5 * DEPTH),
            0.5,
        )
    };
    let renderer = Renderer::new(&world, look);
    renderer.set_palette(&[[0.88, 0.76, 0.56], [0.55, 0.36, 0.24]]);
    let wall_color = [0.52, 0.54, 0.58];
    let slab = |center: Vec3, half: Vec3| {
        Shape::new(
            ShapeKind::Box,
            Mat4::from_translation(center) * Mat4::from_scale(half),
            wall_color,
        )
    };
    let walls = [
        slab(
            Vec3::new(-HALF_WIDTH - WALL, 0.5 * top, 0.5 * DEPTH - 0.5 * WALL),
            Vec3::new(WALL, 0.5 * top, 0.5 * DEPTH + 0.5 * WALL),
        ),
        slab(
            Vec3::new(HALF_WIDTH + WALL, 0.5 * top, 0.5 * DEPTH - 0.5 * WALL),
            Vec3::new(WALL, 0.5 * top, 0.5 * DEPTH + 0.5 * WALL),
        ),
        slab(
            Vec3::new(0.0, 0.5 * top, -WALL),
            Vec3::new(HALF_WIDTH + 2.0 * WALL, 0.5 * top, WALL),
        ),
    ];

    let mut video = VideoWriter::new(&out, FPS)?;
    let total = HOLD_FRAMES + FLOW_FRAMES + END_FRAMES;
    let start = Instant::now();
    for frame in 0..total {
        let dt = if (HOLD_FRAMES..HOLD_FRAMES + FLOW_FRAMES).contains(&frame) {
            1.0 / (FPS as f32 * SLOW_MOTION)
        } else {
            1.0 / FPS as f32
        };
        if frame == HOLD_FRAMES {
            let opening = Collider {
                linear_velocity: [0.0, -2.0, 0.0],
                ..gate
            };
            world.set_colliders(&[plates[0], plates[1], opening])?;
        }
        if world.colliders().len() == 3 && world.colliders()[2].position[1] < PLATE - 0.08 {
            world.set_colliders(&plates)?;
        }
        let substeps = world.step(dt)?;
        let mut shapes = walls.to_vec();
        for c in world.colliders() {
            shapes.extend(Shape::from_collider(c, [0.62, 0.64, 0.68]));
        }
        let t = frame as f32 / FPS as f32;
        let k = ease(t / (total as f32 / FPS as f32));
        let camera = Camera::orbit(
            Vec3::new(0.0, 0.3 - 0.06 * k, 0.5 * DEPTH),
            1.05,
            0.12 + 0.1 * k,
            72.0 + 3.0 * t,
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
