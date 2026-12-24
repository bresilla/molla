//! A shoe sole sampled into an SDF grid pressed into layered sand and lifted,
//! cut in half along the frictionless front wall so the imprint shows in section.
//!
//! `cargo run --release -p molla-granular --example sand_footprint -- out.mp4`

mod common;

use std::time::Instant;

use common::{Camera, Look, Renderer, Shape, VideoWriter, ease};
use glam::{Vec2, Vec3};
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId, SdfGrid,
};

const FPS: u32 = 30;
const HALF_LENGTH: f32 = 0.16;
const DEPTH: f32 = 0.12;
const BED: f32 = 0.06;
const BANDS: u32 = 6;
const HALF_THICK: f32 = 0.015;
const CORNER: f32 = 0.015;
const HOVER: f32 = 0.01;
const PRESS: f32 = 0.018;
const SPEED: f32 = 0.05;
const SLOW_MOTION: f32 = 2.0;
const HOLD: f32 = 0.3;
const LIFT: f32 = 0.1;
const END_FRAMES: u32 = 90;
const PADS: [(Vec2, Vec2); 2] = [
    (Vec2::new(0.05, 0.0), Vec2::new(0.045, 0.035)),
    (Vec2::new(-0.06, 0.0), Vec2::new(0.03, 0.028)),
];

/// Signed distance to the sole outline in the ground plane.
fn outline(x: f32, z: f32) -> f32 {
    let p = Vec2::new(x, z);
    PADS.iter()
        .map(|&(c, h)| {
            let q = (p - c).abs() - (h - Vec2::splat(CORNER));
            q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0) - CORNER
        })
        .fold(f32::INFINITY, f32::min)
}

fn sole() -> SdfGrid {
    SdfGrid::from_fn(
        [-0.1, -0.025, -0.045],
        [0.105, 0.025, 0.045],
        0.0025,
        |p: Vec3| {
            let w = Vec2::new(outline(p.x, p.z), p.y.abs() - HALF_THICK);
            w.max(Vec2::ZERO).length() + w.x.max(w.y).min(0.0)
        },
    )
}

/// The half of the sole inside the domain as boxes and corner cylinders.
fn sole_shapes(y: f32) -> Vec<Shape> {
    let mut parts = Vec::new();
    for (c, h) in PADS {
        let r = CORNER.min(0.5 * h.y);
        let inner = h.y - r;
        parts.push(Collider::new(
            ColliderShape::Box {
                half_extents: [h.x, HALF_THICK, 0.5 * inner],
            },
            [c.x, y, 0.5 * inner],
        ));
        parts.push(Collider::new(
            ColliderShape::Box {
                half_extents: [h.x - r, HALF_THICK, 0.5 * r],
            },
            [c.x, y, h.y - 0.5 * r],
        ));
        for side in [-1.0, 1.0] {
            parts.push(Collider::new(
                ColliderShape::Cylinder {
                    radius: r,
                    half_height: HALF_THICK,
                },
                [c.x + side * (h.x - r), y, inner],
            ));
        }
    }
    let mut shapes = Vec::new();
    for p in &parts {
        for mut s in Shape::from_collider(p, [0.42, 0.36, 0.78]) {
            s.gloss = 0.5;
            shapes.push(s);
        }
    }
    shapes
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "target/granular/sand_footprint.mp4".into());
    let engine = molla_granular::engine()?;
    let mut cfg = GranularConfig::new([-HALF_LENGTH, 0.0, 0.0], [HALF_LENGTH, 0.25, DEPTH]);
    cfg.cell_size = 0.003;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 21;
    let sand = GranularMaterial {
        youngs: 10.0 * GranularMaterial::dry_sand().youngs,
        ..GranularMaterial::dry_sand()
    };
    let mut world = GranularWorld::new(&engine, cfg, sand)?;
    let band = BED / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        world.spawn_box(
            [-HALF_LENGTH, y, 0.0],
            [HALF_LENGTH, y + band, DEPTH],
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
    let sdf = world.add_sdf(sole())?;
    let mut stamp = Collider::new(
        ColliderShape::Grid { sdf },
        [0.0, surface + HALF_THICK + HOVER, 0.0],
    )
    .with_friction(0.5);
    world.set_colliders(&[stamp])?;

    let look = Look {
        sun: Vec3::new(0.45, 0.72, -0.53).normalize(),
        grid_spacing: 0.05,
        ..Look::new(
            0.62 * cfg.particle_spacing(),
            Vec3::new(0.0, 0.05, 0.5 * DEPTH),
            0.25,
        )
    };
    let renderer = Renderer::new(&world, look);
    renderer.set_palette(&[[0.88, 0.76, 0.56], [0.55, 0.36, 0.24]]);

    let slow = 1.0 / (FPS as f32 * SLOW_MOTION);
    let frames = |seconds: f32| (seconds / slow).round() as u32;
    let phases = [
        (frames((HOVER + PRESS) / SPEED), -SPEED),
        (frames(HOLD), 0.0),
        (frames(LIFT / SPEED), SPEED),
    ];
    let moving: u32 = phases.iter().map(|p| p.0).sum();
    let total = moving + END_FRAMES;
    let mut video = VideoWriter::new(&out, FPS)?;
    let start = Instant::now();
    let mut phase = 0;
    let mut left = phases[0].0;
    for frame in 0..total {
        let (speed, dt) = if frame < moving {
            while left == 0 {
                phase += 1;
                left = phases[phase].0;
            }
            left -= 1;
            (phases[phase].1, slow)
        } else {
            (0.0, 1.0 / FPS as f32)
        };
        stamp.linear_velocity = [0.0, speed, 0.0];
        world.set_colliders(&[stamp])?;
        let substeps = world.step(dt)?;
        stamp = world.colliders()[0];
        let shapes = sole_shapes(stamp.position[1]);
        let k = ease(frame as f32 / (total - 1) as f32);
        let camera = Camera::orbit(
            Vec3::new(0.0, 0.04, 0.03 * k),
            0.5 - 0.08 * k,
            0.08 + 0.22 * k,
            262.0 - 42.0 * k,
            40.0,
        );
        let rgb = renderer.render(&world, &shapes, &camera);
        video.push(&rgb)?;
        if frame % 15 == 0 || frame + 1 == total {
            println!(
                "frame {frame:3}  sim time {:.3} s  substeps {substeps}  stamp bottom {:+.1} mm  load {:.1} N  particles {}  wall {:.0} s",
                world.time(),
                1e3 * (stamp.position[1] - HALF_THICK - surface),
                world.read_wrenches()?[0].force[1],
                world.particle_count(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    video.finish()?;
    Ok(())
}
