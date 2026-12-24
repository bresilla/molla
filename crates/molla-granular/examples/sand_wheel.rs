//! A rigid wheel driven at fixed slip through a layered sand bed, cut in half
//! along the frictionless front wall so the rut shows in section.
//!
//! `cargo run --release -p molla-granular --example sand_wheel -- out.mp4`

mod common;

use std::time::Instant;

use common::{Camera, Look, Renderer, Shape, VideoWriter, ease};
use glam::{Quat, Vec3};
use molla_granular::{
    Collider, ColliderShape, DrivenWheel, GranularConfig, GranularMaterial, GranularWorld,
    MaterialId,
};

const FPS: u32 = 30;
const START: f32 = -0.05;
const END: f32 = 0.75;
const DEPTH: f32 = 0.12;
const BED: f32 = 0.1;
const BANDS: u32 = 5;
const SETTLE_FRAMES: u32 = 20;
const DRIVE_FRAMES: u32 = 135;
const SLOW_MOTION: f32 = 2.0;
const END_FRAMES: u32 = 105;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "target/granular/sand_wheel.mp4".into());
    let engine = molla_granular::engine()?;
    let mut cfg = GranularConfig::new([START, 0.0, 0.0], [END, 0.4, DEPTH]);
    cfg.cell_size = 0.004;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 21;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand())?;
    let band = BED / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        world.spawn_box(
            [START, y, 0.0],
            [END, y + band, DEPTH],
            MaterialId(0),
            b % 2,
            [0.0; 3],
        )?;
    }
    for _ in 0..SETTLE_FRAMES {
        world.step(1.0 / 60.0)?;
    }
    let surface = world
        .read_positions()?
        .iter()
        .map(|p| p[1])
        .fold(0.0f32, f32::max);

    let wheel = DrivenWheel {
        radius: 0.1,
        width: 0.1,
        load: 80.0,
        forward_speed: 0.2,
        slip: 0.5,
        friction: 0.6,
    };
    let gravity = world.config().gravity[1];
    let id = world.add_body(wheel.body([0.07, surface, 0.0], gravity))?;

    let look = Look {
        sun: Vec3::new(0.45, 0.72, -0.53).normalize(),
        grid_spacing: 0.05,
        ..Look::new(
            0.62 * cfg.particle_spacing(),
            Vec3::new(0.35, 0.15, 0.5 * DEPTH),
            0.5,
        )
    };
    let renderer = Renderer::new(&world, look);
    renderer.set_palette(&[[0.88, 0.76, 0.56], [0.55, 0.36, 0.24]]);

    let mut video = VideoWriter::new(&out, FPS)?;
    let total = DRIVE_FRAMES + END_FRAMES;
    let start = Instant::now();
    let mut follow = 0.07f32;
    for frame in 0..total {
        if frame == DRIVE_FRAMES {
            let c = &mut world.body_mut(id).ok_or("wheel body")?.collider;
            c.linear_velocity[0] = 0.0;
            c.angular_velocity = [0.0; 3];
        }
        let dt = if frame < DRIVE_FRAMES {
            1.0 / (FPS as f32 * SLOW_MOTION)
        } else {
            1.0 / FPS as f32
        };
        let substeps = world.step(dt)?;
        let body = world.body(id).ok_or("wheel body")?;
        let shapes = wheel_shapes(&wheel, &body.collider);
        let x = body.collider.position[0];
        follow += 0.08 * (x - follow);
        let t = frame as f32 / (total - 1) as f32;
        let k = ease(t);
        let camera = Camera::orbit(
            Vec3::new(follow - 0.08 * k, 0.1, 0.5 * DEPTH * k),
            0.85 - 0.1 * k,
            0.12 + 0.2 * k,
            262.0 - 40.0 * k,
            40.0,
        );
        let rgb = renderer.render(&world, &shapes, &camera);
        video.push(&rgb)?;
        if frame % 15 == 0 || frame + 1 == total {
            let r = wheel.report(body, &world.body_load(id).ok_or("wheel load")?, surface);
            println!(
                "frame {frame:3}  sim time {:.3} s  substeps {substeps}  x {x:.3} m  sinkage {:.1} mm  pull {:+.2} N  torque {:+.3} N m  load {:.1} N  wall {:.0} s",
                world.time(),
                1e3 * r.sinkage,
                r.drawbar_pull,
                r.driving_torque,
                r.normal_load,
                start.elapsed().as_secs_f64()
            );
        }
    }
    video.finish()?;
    Ok(())
}

/// The half of the wheel inside the domain, with spokes on its cut face.
fn wheel_shapes(wheel: &DrivenWheel, c: &Collider) -> Vec<Shape> {
    let half = Collider {
        shape: ColliderShape::Cylinder {
            radius: wheel.radius,
            half_height: 0.25 * wheel.width,
        },
        position: [c.position[0], c.position[1], 0.25 * wheel.width],
        ..*c
    };
    let mut shapes = Shape::from_collider(&half, [0.30, 0.32, 0.36]);
    let base = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let spin = Quat::from_array(c.rotation) * base.inverse();
    for k in 0..3 {
        let turn = spin * Quat::from_rotation_z(k as f32 * std::f32::consts::FRAC_PI_3);
        let spoke = Collider::new(
            ColliderShape::Box {
                half_extents: [0.92 * wheel.radius, 0.006, 0.002],
            },
            [c.position[0], c.position[1], -0.002],
        )
        .with_rotation(turn.to_array());
        shapes.extend(Shape::from_collider(&spoke, [0.80, 0.62, 0.20]));
    }
    for s in &mut shapes {
        s.gloss = 0.6;
    }
    shapes
}
