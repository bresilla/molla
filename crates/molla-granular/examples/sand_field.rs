//! A four-wheel cart driven down a long, wide sand bed on the sparse grid,
//! pressing two ruts into a two-tone layered bed.
//!
//! `cargo run --release -p molla-granular --example sand_field -- [out.mp4] [length] [width] [cell] [wheel load] [frames]`
//!
//! Without a video path (`-`) it only times the run and prints the memory.

mod common;

use std::time::Instant;

use common::{Camera, Look, Renderer, Shape, VideoWriter, ease};
use glam::{Quat, Vec3};
use molla_granular::{
    BodyId, Collider, ColliderShape, DrivenWheel, GranularConfig, GranularMaterial, GranularWorld,
    MaterialId,
};

const FPS: u32 = 30;
const BED: f32 = 0.15;
const TOP: f32 = 0.025;
const RADIUS: f32 = 0.3;
const TRACK: f32 = 1.4;
const BASE: f32 = 1.3;
const SPEED: f32 = 1.2;
const SETTLE_FRAMES: u32 = 15;
const PULL_BACK: u32 = 60;
const END_FRAMES: u32 = 120;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let out = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "target/granular/sand_field.mp4".into());
    let length: f32 = args.get(2).map_or(Ok(24.0), |a| a.parse())?;
    let width: f32 = args.get(3).map_or(Ok(3.5), |a| a.parse())?;
    let cell: f32 = args.get(4).map_or(Ok(0.025), |a| a.parse())?;
    let load: f32 = args.get(5).map_or(Ok(1200.0), |a| a.parse())?;
    let limit: u32 = args.get(6).map_or(Ok(u32::MAX), |a| a.parse())?;
    let engine = molla_granular::engine()?;
    let mut cfg = GranularConfig::new([0.0, 0.0, 0.0], [length, BED + 2.5 * RADIUS, width]);
    cfg.cell_size = cell;
    cfg.wall_friction = 0.3;
    let spacing = cfg.particle_spacing();
    cfg.max_particles = (length * BED * width / spacing.powi(3) * 1.02) as u32 + 4096;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand())?;
    world.spawn_box(
        [0.0; 3],
        [length, BED - TOP, width],
        MaterialId(0),
        1,
        [0.0; 3],
    )?;
    world.spawn_box(
        [0.0, BED - TOP, 0.0],
        [length, BED, width],
        MaterialId(0),
        0,
        [0.0; 3],
    )?;
    let settle = Instant::now();
    for _ in 0..SETTLE_FRAMES {
        world.step(1.0 / 60.0)?;
    }
    world.wait()?;
    println!(
        "{} grains in a {length} m x {width} m bed at {cell} m cells, settled in {:.1} s; {:?}",
        world.particle_count(),
        settle.elapsed().as_secs_f64(),
        world.grid_usage()
    );
    let surface = BED;
    let wheel = DrivenWheel {
        radius: RADIUS,
        width: 0.25,
        load,
        forward_speed: SPEED,
        slip: 0.25,
        friction: 0.6,
    };
    let g = world.config().gravity[1];
    let start_x = 0.8;
    let mut wheels: Vec<BodyId> = Vec::new();
    for x in [start_x, start_x + BASE] {
        for z in [0.5 * (width - TRACK), 0.5 * (width + TRACK)] {
            wheels.push(world.add_body(wheel.body([x, surface, z], g))?);
        }
    }
    let drive_frames = ((length - 2.0 * BASE - start_x) / SPEED * FPS as f32) as u32;
    let total = (drive_frames + END_FRAMES).min(limit);

    let look = Look {
        sun: Vec3::new(0.25, 0.42, -0.87).normalize(),
        grid_spacing: 1.0,
        ground_extent: 2.0 * length,
        ..Look::new(
            0.62 * spacing,
            Vec3::new(0.5 * length, 0.0, 0.5 * width),
            0.55 * length,
        )
    };
    let video = out != "-";
    let renderer = video.then(|| Renderer::new(&world, look));
    if let Some(r) = &renderer {
        r.set_palette(&[[0.90, 0.78, 0.58], [0.58, 0.43, 0.30]]);
    }
    let mut writer = if video {
        Some(VideoWriter::new(&out, FPS)?)
    } else {
        None
    };
    let run = Instant::now();
    let mut sim_ms = 0.0;
    let mut substeps = 0u64;
    let mut follow = start_x + 0.5 * BASE;
    for frame in 0..total {
        if frame == drive_frames {
            for &id in &wheels {
                let c = &mut world.body_mut(id).ok_or("wheel body")?.collider;
                c.linear_velocity[0] = 0.0;
                c.angular_velocity = [0.0; 3];
            }
        }
        let t0 = Instant::now();
        substeps += u64::from(world.step(1.0 / FPS as f32)?);
        world.wait()?;
        sim_ms += t0.elapsed().as_secs_f64() * 1e3;
        let x = world.body(wheels[0]).ok_or("wheel body")?.collider.position[0] + 0.5 * BASE;
        follow += 0.05 * (x - follow);
        if let (Some(r), Some(w)) = (&renderer, writer.as_mut()) {
            let mut shapes = Vec::new();
            for &id in &wheels {
                shapes.extend(wheel_shapes(
                    &wheel,
                    &world.body(id).ok_or("wheel body")?.collider,
                ));
            }
            shapes.extend(chassis(width, &world, &wheels));
            let k = ease((frame.saturating_sub(drive_frames) as f32 / PULL_BACK as f32).min(1.0));
            let near = Vec3::new(follow - 0.5, 0.1, 0.5 * width);
            let far = Vec3::new(0.5 * length, 0.0, 0.5 * width);
            let camera = Camera::orbit(
                near.lerp(far, k),
                4.5 + (0.62 * length - 4.5) * k,
                1.8 + (0.3 * length - 1.8) * k,
                215.0 - 15.0 * k,
                40.0,
            );
            w.push(&r.render(&world, &shapes, &camera))?;
        }
        if frame % 30 == 0 || frame + 1 == total {
            let id = wheels[0];
            let rep = wheel.report(
                world.body(id).ok_or("wheel body")?,
                &world.body_load(id).ok_or("wheel load")?,
                surface,
            );
            println!(
                "frame {frame:3}  x {x:5.2} m  sinkage {:5.1} mm  pull {:+6.1} N  sim {:.0} ms/frame  {:?}  wall {:.0} s",
                1e3 * rep.sinkage,
                rep.drawbar_pull,
                sim_ms / f64::from(frame + 1),
                world.grid_usage(),
                run.elapsed().as_secs_f64()
            );
        }
    }
    if let Some(w) = writer {
        w.finish()?;
    }
    let usage = world.grid_usage();
    println!(
        "{} grains, {total} frames, {substeps} substeps: {:.1} ms per substep, {:.0} ms per 1/{FPS} s frame; grid {:.0} MB for {} blocks ({} spanned), particles {:.0} MB",
        world.particle_count(),
        sim_ms / substeps as f64,
        sim_ms / f64::from(total),
        usage.grid_bytes as f64 * 1e-6,
        usage.peak_blocks,
        world.config().block_count(),
        usage.particle_bytes as f64 * 1e-6
    );
    Ok(())
}

fn wheel_shapes(wheel: &DrivenWheel, c: &Collider) -> Vec<Shape> {
    let mut shapes = Shape::from_collider(c, [0.20, 0.21, 0.23]);
    let base = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let spin = Quat::from_array(c.rotation) * base.inverse();
    for k in 0..2 {
        let turn = spin * Quat::from_rotation_z(k as f32 * std::f32::consts::FRAC_PI_2);
        let spoke = Collider::new(
            ColliderShape::Box {
                half_extents: [0.9 * wheel.radius, 0.025, 0.5 * wheel.width + 0.004],
            },
            c.position,
        )
        .with_rotation(turn.to_array());
        shapes.extend(Shape::from_collider(&spoke, [0.85, 0.62, 0.18]));
    }
    shapes
}

/// Frame and deck of the cart over its four wheels.
fn chassis(width: f32, world: &GranularWorld, wheels: &[BodyId]) -> Vec<Shape> {
    let centre = wheels
        .iter()
        .filter_map(|&id| world.body(id))
        .map(|b| Vec3::from(b.collider.position))
        .sum::<Vec3>()
        / wheels.len() as f32;
    let deck = Collider::new(
        ColliderShape::Box {
            half_extents: [0.5 * BASE + 0.25, 0.05, 0.5 * TRACK - 0.18],
        },
        [centre.x, centre.y + 0.12, 0.5 * width],
    );
    let mut shapes = Shape::from_collider(&deck, [0.62, 0.16, 0.12]);
    for side in [-1.0f32, 1.0] {
        let axle = Collider::new(
            ColliderShape::Box {
                half_extents: [0.5 * BASE, 0.03, 0.03],
            },
            [centre.x, centre.y, 0.5 * width + side * 0.5 * TRACK],
        );
        shapes.extend(Shape::from_collider(&axle, [0.25, 0.25, 0.27]));
    }
    shapes
}
