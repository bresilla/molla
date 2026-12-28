//! A heavy lugged tractor wheel on living ground against the same wheel on ground that is grains
//! throughout: pull, depth and rut, bed by bed.

use glam::{Quat, Vec3};
use molla_granular::ground::{GivenGround, GivenSurface, GroundLayer, LivingConfig, LivingGround};
use molla_granular::{
    ColliderShape, DrivenWheel, GranularConfig, GranularMaterial, MaterialId, SdfGrid, YieldSurface,
};

const CELL: f32 = 0.03;
const DEEP: f32 = 0.48;
const FRAME: f32 = 1.0 / 60.0;
const WHEEL: DrivenWheel = DrivenWheel {
    radius: 0.85,
    width: 0.5,
    load: 18_000.0,
    forward_speed: 1.75,
    slip: 0.1,
    friction: 0.6,
};

/// Distance to a tyre with straight lugs, the axle along z.
fn tyre() -> SdfGrid {
    let (height, count) = (0.05, 18);
    let half = 0.5 * WHEEL.width;
    let reach = [WHEEL.radius + 0.08, WHEEL.radius + 0.08, half + 0.08];
    let core = WHEEL.radius - height;
    let bar = Vec3::new(height, 0.028, half);
    SdfGrid::from_fn(reach.map(|v| -v), reach, 0.5 * CELL, |p| {
        let (out, side) = (p.x.hypot(p.y) - core, p.z.abs() - half);
        let body = out.max(0.0).hypot(side.max(0.0)) + out.max(side).min(0.0);
        (0..count)
            .map(|i| {
                let turn = std::f32::consts::TAU * i as f32 / count as f32;
                let q = (Quat::from_rotation_z(-turn) * p - Vec3::X * core).abs() - bar;
                q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
            })
            .fold(body, f32::min)
    })
}

/// One drive. `HEAVY` is `grains` for ground that is grains throughout, `BED` is `sand` or
/// `firm`, `SEED` the number of the bed.
#[test]
#[ignore = "study, needs a GPU adapter"]
fn heavy_wheel_drive() {
    let of = |name: &str| std::env::var(name).unwrap_or_default();
    let (mode, bed, seed) = (
        of("HEAVY"),
        of("BED"),
        of("SEED").parse::<u32>().unwrap_or(1),
    );
    let travel = of("WAY").parse::<f32>().unwrap_or(2.5);
    let engine = molla_granular::engine().unwrap();
    let soil = if bed == "firm" {
        GranularMaterial {
            density: 1700.0,
            youngs: 15e6,
            cohesion: 12e3,
            tensile_strength: 3.6e3,
            yield_surface: YieldSurface::MohrCoulomb,
            ..GranularMaterial::dry_sand()
        }
    } else {
        GranularMaterial::dry_sand()
    };
    let mut cfg = GranularConfig::new(
        [-0.5 * travel - 3.84, -0.6, -3.12],
        [0.5 * travel + 3.84, 2.0, 3.12],
    );
    cfg.cell_size = CELL;
    cfg.max_particles = (6.5e5 * (travel + 5.0)) as u32;
    let given = GivenGround {
        surface: GivenSurface::Flat(0.0),
        layers: vec![GroundLayer {
            thickness: DEEP,
            material: MaterialId(0),
            tag: 0,
        }],
        spacing: 0.5 * CELL,
        columns: 16,
        grains: (DEEP / (0.5 * CELL)).round() as u32,
        seed,
    };
    let mut living = LivingConfig::new(given, CELL);
    if mode == "grains" {
        living.wake_margin = 1.5;
        living.rest_time = f32::INFINITY;
    }
    let mut g = LivingGround::new(&engine, cfg, living, &[soil]).unwrap();
    let sdf = g.world_mut().add_sdf(tyre()).unwrap();
    let mut body = WHEEL.body([-0.5 * travel, 0.0, 0.0], -9.81);
    body.collider.shape = ColliderShape::Grid { sdf };
    body.collider.rotation = [0.0, 0.0, 0.0, 1.0];
    let id = g.world_mut().add_body(body).unwrap();
    let frames = (travel / WHEEL.forward_speed / FRAME).round() as u32;
    let (mut pull, mut load, mut depth, mut tiles, mut n) = (0.0, 0.0, 0.0, 0, 0.0);
    let mut most = 0;
    let clock = std::time::Instant::now();
    let mut spent = [0.0f32; 3];
    let mut steps = 0;
    // pull and depth on every half metre of the way
    let mut course = vec![[0.0f32; 3]; (travel / 0.5).ceil() as usize];
    for frame in 1..=frames {
        let since = std::time::Instant::now();
        g.wake().unwrap();
        spent[0] += since.elapsed().as_secs_f32();
        let since = std::time::Instant::now();
        steps += g.world_mut().step(FRAME).unwrap();
        spent[1] += since.elapsed().as_secs_f32();
        let since = std::time::Instant::now();
        g.rest().unwrap();
        spent[2] += since.elapsed().as_secs_f32();
        let part = ((frame - 1) as usize * course.len() / frames as usize).min(course.len() - 1);
        let sum = &mut course[part];
        sum[0] += g.world().body_load(id).unwrap().force[0];
        sum[1] += WHEEL.radius - g.world().body(id).unwrap().collider.position[1];
        sum[2] += 1.0;
        let awake = g.living().awake().count();
        most = most.max(awake);
        // the second half of the way
        if 2 * frame > frames {
            let force = g.world().body_load(id).unwrap().force;
            pull += force[0];
            load += force[1];
            depth += WHEEL.radius - g.world().body(id).unwrap().collider.position[1];
            tiles += awake;
            n += 1.0;
        }
    }
    // rut: mean of the highest grains in strips across, half a metre behind the wheel's middle
    let mut all = g.world().read_grain_states().unwrap();
    let kept: Vec<_> = g.living().store().iter().map(|(k, _)| k).collect();
    for k in kept {
        all.extend(g.living().resting_grains(k, &[soil]));
    }
    let end = g.world().body(id).unwrap().collider.position[0];
    let mut strips = vec![Vec::new(); 40];
    for p in all.iter().map(|g| g.position) {
        let i = ((p.z + 1.2) / 0.06).floor();
        if (end - 1.1..end - 0.6).contains(&p.x) && (0.0..40.0).contains(&i) {
            strips[i as usize].push(p.y);
        }
    }
    let rut: Vec<f32> = strips
        .iter_mut()
        .map(|v| {
            v.sort_by(|a, b| b.total_cmp(a));
            // two layers of grains
            let top = ((0.5 * 0.06 / (0.25 * CELL * CELL)) * 2.0) as usize;
            1e3 * v[..top.min(v.len())].iter().sum::<f32>() / top.min(v.len()).max(1) as f32
        })
        .collect();
    println!(
        "HEAVY {mode} {bed} {seed}: pull {:.1} N, load {:.1} N, depth {:.3} mm, tiles {:.1} most {most}, missed {}, {:.0} s, rut {rut:.2?}",
        pull / n,
        load / n,
        1e3 * depth / n,
        tiles as f32 / n,
        g.living().counts().missed,
        clock.elapsed().as_secs_f32()
    );
    let first = g.living().counts();
    println!("  HEAVY counts {first:?}");
    println!(
        "  HEAVY {steps} steps; waking {:.2} s, steps {:.2} s, resting {:.2} s",
        spent[0], spent[1], spent[2]
    );
    let each = |i: usize, by: f32| course.iter().map(|c| by * c[i] / c[2]).collect::<Vec<_>>();
    println!(
        "  HEAVY every half metre: pull {:.0?} N, depth {:.2?} mm",
        each(0, 1.0),
        each(1, 1e3)
    );
}
