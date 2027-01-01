//! A waffle stamp of three by three square pegs pressed into a dry bed and a
//! damp-sand bed on either side of a divider, then lifted clear: the damp imprint
//! keeps the thin walls between the pits, the dry one loses them.
//!
//! `cargo run --release -p molla-granular --example sand_stamp -- out.mp4`

mod common;

use std::time::Instant;

use common::{Camera, Look, Renderer, Shape, VideoWriter, ease};
use glam::Vec3;
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId, SdfGrid,
};

const FPS: u32 = 30;
const HALF_LENGTH: f32 = 0.2;
const HALF_DEPTH: f32 = 0.08;
const GAP: f32 = 0.004;
const BED: f32 = 0.05;
const BANDS: u32 = 5;
const CENTRES: [f32; 2] = [-0.1, 0.1];
const PEG: f32 = 0.008;
const PITCH: f32 = 0.028;
const PEG_HEIGHT: f32 = 0.025;
const PLATE: f32 = 0.006;
const PLATE_HALF: f32 = 0.046;
const HOVER: f32 = 0.008;
const PRESS: f32 = 0.014;
const SPEED: f32 = 0.05;
const SLOW_MOTION: f32 = 2.0;
const HOLD: f32 = 0.3;
const LIFT: f32 = 0.07;
const CLEAR_SPEED: f32 = 0.6;
const CLEAR_FRAMES: u32 = 15;
const END_FRAMES: u32 = 120;

/// Box `(centre, half extents)` parts of the stamp, peg tips at y = 0.
fn parts() -> Vec<(Vec3, Vec3)> {
    let mut out = vec![(
        Vec3::new(0.0, PEG_HEIGHT + PLATE, 0.0),
        Vec3::new(PLATE_HALF, PLATE, PLATE_HALF),
    )];
    for i in -1..=1 {
        for k in -1..=1 {
            out.push((
                Vec3::new(i as f32 * PITCH, 0.5 * PEG_HEIGHT, k as f32 * PITCH),
                Vec3::new(PEG, 0.5 * PEG_HEIGHT, PEG),
            ));
        }
    }
    out
}

fn box_sdf(p: Vec3, c: Vec3, h: Vec3) -> f32 {
    let q = (p - c).abs() - h;
    q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
}

fn stamp_sdf() -> SdfGrid {
    let parts = parts();
    let reach = PLATE_HALF + 0.006;
    SdfGrid::from_fn(
        [-reach, -0.006, -reach],
        [reach, PEG_HEIGHT + 2.0 * PLATE + 0.006, reach],
        0.002,
        |p: Vec3| {
            parts
                .iter()
                .map(|&(c, h)| box_sdf(p, c, h))
                .fold(f32::INFINITY, f32::min)
        },
    )
}

fn stamp_shapes(origin: Vec3) -> Vec<Shape> {
    let mut shapes = Vec::new();
    for (c, h) in parts() {
        let part = Collider::new(
            ColliderShape::Box {
                half_extents: h.to_array(),
            },
            (origin + c).to_array(),
        );
        for mut s in Shape::from_collider(&part, [0.30, 0.42, 0.70]) {
            s.gloss = 0.5;
            shapes.push(s);
        }
    }
    shapes
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "target/granular/sand_stamp.mp4".into());
    let engine = molla_granular::engine()?;
    let mut cfg = GranularConfig::new(
        [-HALF_LENGTH, 0.0, -HALF_DEPTH],
        [HALF_LENGTH, 0.16, HALF_DEPTH],
    );
    cfg.cell_size = 0.004;
    cfg.wall_friction = 0.3;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 20;
    let stiff = |m: GranularMaterial| GranularMaterial {
        youngs: 10.0 * m.youngs,
        ..m
    };
    let mut world = GranularWorld::new(&engine, cfg, stiff(GranularMaterial::dry_sand()))?;
    let damp = world.add_material(stiff(GranularMaterial::damp_sand()))?;
    let band = BED / BANDS as f32;
    for b in 0..BANDS {
        let y = b as f32 * band;
        for (x0, x1, material, base) in [
            (-HALF_LENGTH, -GAP, MaterialId(0), 0),
            (GAP, HALF_LENGTH, damp, 2),
        ] {
            world.spawn_box(
                [x0, y, -HALF_DEPTH],
                [x1, y + band, HALF_DEPTH],
                material,
                base + b % 2,
                [0.0; 3],
            )?;
        }
    }
    let divider = Collider::new(
        ColliderShape::Box {
            half_extents: [GAP, 0.04, HALF_DEPTH + 0.02],
        },
        [0.0, 0.04, 0.0],
    );
    world.set_colliders(&[divider])?;
    for _ in 0..20 {
        world.step(1.0 / 60.0)?;
    }
    let surface = world
        .read_positions()?
        .iter()
        .map(|p| p[1])
        .fold(0.0f32, f32::max);
    let sdf = world.add_sdf(stamp_sdf())?;
    let mut stamps: Vec<Collider> = CENTRES
        .iter()
        .map(|&x| {
            Collider::new(ColliderShape::Grid { sdf }, [x, surface + HOVER, 0.0]).with_friction(0.4)
        })
        .collect();

    let look = Look {
        sun: Vec3::new(0.35, 0.8, 0.48).normalize(),
        grid_spacing: 0.05,
        ..Look::new(
            0.62 * cfg.particle_spacing(),
            Vec3::new(0.0, 0.04, 0.0),
            0.26,
        )
    };
    let renderer = Renderer::new(&world, look);
    renderer.set_palette(&[
        [0.90, 0.79, 0.58],
        [0.80, 0.66, 0.46],
        [0.56, 0.43, 0.29],
        [0.46, 0.34, 0.22],
    ]);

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
        } else if frame < moving + CLEAR_FRAMES {
            (CLEAR_SPEED, 1.0 / FPS as f32)
        } else {
            (0.0, 1.0 / FPS as f32)
        };
        for s in &mut stamps {
            s.linear_velocity = [0.0, speed, 0.0];
        }
        let mut all = vec![divider];
        all.extend_from_slice(&stamps);
        world.set_colliders(&all)?;
        let substeps = world.step(dt)?;
        stamps.copy_from_slice(&world.colliders()[1..]);
        let mut shapes = Vec::new();
        for s in &stamps {
            shapes.extend(stamp_shapes(Vec3::from(s.position)));
        }
        for mut s in Shape::from_collider(&divider, [0.62, 0.64, 0.68]) {
            s.gloss = 0.2;
            shapes.push(s);
        }
        let k = ease(frame as f32 / (total - 1) as f32);
        let camera = Camera::orbit(
            Vec3::new(0.0, 0.03, 0.0),
            0.62 - 0.22 * k,
            0.16 + 0.6 * k,
            200.0 + 40.0 * k,
            40.0,
        );
        let rgb = renderer.render(&world, &shapes, &camera);
        video.push(&rgb)?;
        if frame % 15 == 0 || frame + 1 == total {
            println!(
                "frame {frame:3}  sim time {:.3} s  substeps {substeps}  peg tips {:+.1} mm  particles {}  wall {:.0} s",
                world.time(),
                1e3 * (stamps[0].position[1] - surface),
                world.particle_count(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    video.finish()?;
    Ok(())
}
