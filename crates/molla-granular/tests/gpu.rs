//! GPU solver checks against the CPU reference and closed-form motion.
//!
//! Run with `make test-granular-gpu`.

use molla_compute::Engine;
use molla_granular::cpu::CpuGranular;
use molla_granular::{
    Body, Collider, ColliderShape, Emitter, GranularConfig, GranularMaterial, GranularWorld,
    Hardening, MaterialId, Particle, SdfGrid, Variation,
};

fn engine() -> Engine {
    molla_granular::engine().expect("granular GPU tests need a GPU adapter")
}

fn by_tag(particles: &[Particle]) -> Vec<Particle> {
    let mut sorted = particles.to_vec();
    sorted.sort_by_key(|p| p.tag);
    sorted
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Thrown block run on the CPU reference and the GPU; returns the CPU end
/// positions by tag.
fn impact_parity(engine: &Engine, material: GranularMaterial) -> Vec<[f32; 3]> {
    impact_parity_on(engine, material, &[])
}

/// The same with `bodies` in the way.
fn impact_parity_on(
    engine: &Engine,
    material: GranularMaterial,
    bodies: &[Collider],
) -> Vec<[f32; 3]> {
    let mut cfg = GranularConfig::new([0.0; 3], [0.3, 0.25, 0.3]);
    cfg.cell_size = 0.02;
    cfg.max_particles = 4096;
    cfg.sort_interval = 8;
    let mut cpu = CpuGranular::new(cfg, material);
    cpu.spawn_box([0.08, 0.03, 0.1], [0.18, 0.13, 0.2], [0.4, -0.2, 0.0]);
    let particles: Vec<Particle> = cpu
        .particles
        .iter()
        .enumerate()
        .map(|(i, p)| Particle {
            position: p.x.to_array(),
            velocity: p.v.to_array(),
            material: MaterialId(0),
            tag: i as u32,
            id: 0,
            variation: 0,
        })
        .collect();
    let mut gpu = GranularWorld::new(engine, cfg, material).unwrap();
    cpu.colliders = bodies.to_vec();
    gpu.set_colliders(bodies).unwrap();
    assert_eq!(
        gpu.spawn_particles(&particles).unwrap() as usize,
        particles.len()
    );

    let dt = 2e-4;
    let steps = 600;
    for _ in 0..steps {
        cpu.substep(dt, 0.0);
    }
    gpu.step_substeps(dt, steps).unwrap();
    let out = by_tag(&gpu.read_particles().unwrap());
    assert_eq!(out.len(), cpu.particles.len());
    assert!(
        out.iter().all(|p| p.id == p.tag),
        "spawn ids did not follow their particles through reordering"
    );
    assert!(
        out.iter()
            .zip(&cpu.particles)
            .all(|(g, c)| g.variation == c.variation),
        "a grain lost its variation"
    );

    let mut worst_x = 0.0f32;
    let mut worst_v = 0.0f32;
    let mut travel = 0.0f32;
    for (g, (c, p0)) in out.iter().zip(cpu.particles.iter().zip(&particles)) {
        worst_x = worst_x.max(distance(g.position, c.x.to_array()));
        worst_v = worst_v.max(distance(g.velocity, c.v.to_array()));
        travel = travel.max(distance(c.x.to_array(), p0.position));
    }
    println!(
        "{} particles, {steps} substeps: max |dx| {worst_x:.3e} m, max |dv| {worst_v:.3e} m/s, max travel {travel:.3} m",
        out.len()
    );
    assert!(travel > 0.03, "block barely moved ({travel} m)");
    assert!(
        worst_x < 1e-4,
        "GPU and CPU positions differ by {worst_x} m"
    );
    assert!(
        worst_v < 2e-3,
        "GPU and CPU velocities differ by {worst_v} m/s"
    );
    cpu.particles.iter().map(|p| p.x.to_array()).collect()
}

#[test]
#[ignore = "needs a GPU"]
fn gpu_matches_cpu_reference_through_impact() {
    impact_parity(&engine(), GranularMaterial::dry_sand());
}

#[test]
#[ignore = "needs a GPU"]
fn varied_gpu_matches_cpu_reference_through_impact() {
    let engine = engine();
    let varied = GranularMaterial {
        cohesion: 3000.0,
        tensile_strength: 1500.0,
        variation: Some(Variation {
            length: 0.05,
            ..Variation::natural(3)
        }),
        ..GranularMaterial::damp_sand()
    };
    let ends = impact_parity(&engine, varied);
    let plain = GranularMaterial {
        variation: None,
        ..varied
    };
    let same = impact_parity(&engine, plain);
    let moved = ends.iter().zip(&same).map(|(a, b)| distance(*a, *b));
    let moved = moved.fold(0.0f32, f32::max);
    println!("the variation moves a grain by up to {moved:.2e} m");
    assert!(moved > 1e-3);
}

/// Grains that carry a code of a material without spread move exactly as grains without one. The
/// grains stay in one block of the grid: the shares of others are added in no fixed order, which
/// changes the last bits from run to run.
#[test]
#[ignore = "needs a GPU"]
fn no_spread_leaves_every_bit() {
    let engine = engine();
    let run = |variation: Option<Variation>| {
        let mut cfg = GranularConfig::new([0.0; 3], [0.3, 0.25, 0.3]);
        cfg.cell_size = 0.02;
        cfg.max_particles = 4096;
        let material = GranularMaterial {
            variation,
            ..GranularMaterial::damp_sand()
        };
        let mut world = GranularWorld::new(&engine, cfg, material).unwrap();
        let mut grains = CpuGranular::new(cfg, material);
        // Middle of a block of four cells, with a plate in it to land on.
        let block = cfg.grid_origin().map(|o| o + 12.0 * cfg.cell_size);
        let [low, high] = [1.0, 3.0].map(|c| block.map(|b| b + c * cfg.cell_size));
        grains.spawn_box(low, high, [0.0; 3]);
        assert_eq!(grains.particles.len(), 64);
        let plate = [block[0], block[1] + 0.6 * cfg.cell_size, block[2]];
        world
            .set_colliders(&[Collider::new(ColliderShape::HalfSpace, plate).with_friction(0.5)])
            .unwrap();
        let points: Vec<[f32; 3]> = grains.particles.iter().map(|p| p.x.to_array()).collect();
        world
            .spawn(&points, [0.05, -0.4, 0.02], MaterialId(0), 0)
            .unwrap();
        world.step_substeps(2e-4, 300).unwrap();
        let mut out = world.read_particles().unwrap();
        out.sort_by_key(|p| p.id);
        for p in &out {
            let inside = (0..3).all(|a| (0.0..0.08).contains(&(p.position[a] - block[a])));
            assert!(inside, "a grain left its block: {p:?}");
        }
        out
    };
    let none = Variation {
        cohesion: 0.0,
        friction: 0.0,
        density: 0.0,
        ..Variation::natural(1)
    };
    let (plain, again, coded) = (run(None), run(None), run(Some(none)));
    assert_eq!(plain, again, "the run itself does not repeat");
    assert!(plain.iter().all(|p| p.variation == 0) && coded.iter().all(|p| p.variation != 0));
    for (a, b) in plain.iter().zip(&coded) {
        assert_eq!(a.position.map(f32::to_bits), b.position.map(f32::to_bits));
        assert_eq!(a.velocity.map(f32::to_bits), b.velocity.map(f32::to_bits));
    }
}

#[test]
#[ignore = "needs a GPU"]
fn cohesive_gpu_matches_cpu_and_holds_together() {
    let engine = engine();
    let dry = impact_parity(&engine, GranularMaterial::dry_sand());
    let damp = GranularMaterial {
        cohesion: 3000.0,
        tensile_strength: 1500.0,
        ..GranularMaterial::damp_sand()
    };
    let wet = impact_parity(&engine, damp);
    let spread = |x: &[[f32; 3]]| {
        let lo = x.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let hi = x.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        hi - lo
    };
    let (sd, sw) = (spread(&dry), spread(&wet));
    println!("impact spread along x: dry {sd:.4} m, cohesive {sw:.4} m");
    assert!(
        sw < 0.8 * sd,
        "cohesion did not hold the block together: {sw} vs dry {sd}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn hardening_gpu_matches_cpu_through_impact() {
    let sand = GranularMaterial {
        hardening: Some(Hardening::klar()),
        ..GranularMaterial::dry_sand()
    };
    impact_parity(&engine(), sand);
}

#[test]
#[ignore = "needs a GPU"]
fn crumbling_gpu_matches_cpu_and_falls_apart() {
    let engine = engine();
    let firm = GranularMaterial {
        cohesion: 3000.0,
        tensile_strength: 1500.0,
        ..GranularMaterial::damp_sand()
    };
    let crumbling = GranularMaterial {
        tear_strain: Some(0.05),
        ..firm
    };
    let moved = |material| impact_parity(&engine, material);
    let (whole, torn) = (moved(firm), moved(crumbling));
    let far = whole.iter().zip(&torn).map(|(a, b)| distance(*a, *b));
    let far = far.fold(0.0, f32::max);
    println!("the crumbling block ends up to {far:.4} m from the firm one");
    assert!(far > 5e-3, "the block did not crumble: {far} m");
}

#[test]
#[ignore = "needs a GPU"]
fn soil_that_packs_under_pressure_matches_cpu() {
    let engine = engine();
    let torn = GranularMaterial {
        cohesion: 3000.0,
        tensile_strength: 1500.0,
        tear_strain: Some(0.05),
        ..GranularMaterial::damp_sand()
    };
    let packs = GranularMaterial {
        tear_pressure: Some(2000.0),
        ..torn
    };
    let (all, some) = (impact_parity(&engine, torn), impact_parity(&engine, packs));
    let far = all.iter().zip(&some).map(|(a, b)| distance(*a, *b));
    let far = far.fold(0.0, f32::max);
    println!("pressure moves a grain by up to {far:.4} m");
    assert!(far > 1e-3, "pressure changed nothing: {far} m");
}

#[test]
#[ignore = "needs a GPU"]
fn crumbled_soil_with_a_loose_density_matches_cpu() {
    let engine = engine();
    let torn = GranularMaterial {
        cohesion: 300.0,
        tensile_strength: 150.0,
        tear_strain: Some(0.005),
        ..GranularMaterial::damp_sand()
    };
    let settles = GranularMaterial {
        loose_density: Some(0.9),
        ..torn
    };
    let (all, some) = (
        impact_parity(&engine, torn),
        impact_parity(&engine, settles),
    );
    let far = all.iter().zip(&some).map(|(a, b)| distance(*a, *b));
    let far = far.fold(0.0, f32::max);
    println!("the given density moves a grain by up to {far:.4} m");
    assert!(far > 1e-3, "the given density changed nothing: {far} m");
    let varied = GranularMaterial {
        variation: Some(Variation {
            density: 0.1,
            length: 0.05,
            ..Variation::natural(3)
        }),
        ..settles
    };
    impact_parity(&engine, varied);
    let half_extents = [0.05, 0.02, 0.2];
    let step = Collider::new(ColliderShape::Box { half_extents }, [0.24, 0.013, 0.15]);
    impact_parity_on(&engine, settles, &[step.with_friction(0.4)]);
}

#[test]
#[ignore = "needs a GPU"]
fn free_fall_follows_gravity() {
    let engine = engine();
    let mut cfg = GranularConfig::new([-0.2, 0.0, -0.2], [0.2, 0.6, 0.2]);
    cfg.max_particles = 1 << 16;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    world
        .spawn_box(
            [-0.05, 0.4, -0.05],
            [0.05, 0.5, 0.05],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    let before = world.read_positions().unwrap();
    let t = 0.2f32;
    let n = (t / world.stable_substep()).ceil() as u32;
    let dt = t / n as f32;
    world.step_substeps(dt, n).unwrap();
    let after = world.read_particles().unwrap();
    let mean = |ys: &mut dyn Iterator<Item = f32>| {
        let (s, k) = ys.fold((0.0f64, 0usize), |(s, k), y| (s + f64::from(y), k + 1));
        (s / k as f64) as f32
    };
    let drop =
        mean(&mut before.iter().map(|p| p[1])) - mean(&mut after.iter().map(|p| p.position[1]));
    let expected = 0.5 * 9.81 * t * (t + dt);
    let speed_spread = after
        .iter()
        .map(|p| (p.velocity[1] + 9.81 * t).abs())
        .fold(0.0f32, f32::max);
    println!("drop {drop:.5} m, expected {expected:.5} m, max |vy - g t| {speed_spread:.2e} m/s");
    assert!(
        (drop - expected).abs() < 5e-5,
        "fell {drop} m, expected {expected} m"
    );
    assert!(speed_spread < 1e-3, "velocity spread {speed_spread} m/s");
}

#[test]
#[ignore = "needs a GPU"]
fn confined_column_comes_to_rest() {
    let engine = engine();
    let mut cfg = GranularConfig::new([0.0; 3], [0.2, 0.3, 0.2]);
    cfg.max_particles = 1 << 17;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let count = world
        .spawn_box([0.0, 0.0, 0.0], [0.2, 0.1, 0.2], MaterialId(0), 0, [0.0; 3])
        .unwrap();
    let top0 = world
        .read_positions()
        .unwrap()
        .iter()
        .map(|p| p[1])
        .fold(f32::MIN, f32::max);
    for _ in 0..30 {
        world.step(1.0 / 60.0).unwrap();
    }
    let out = world.read_particles().unwrap();
    let max_speed = out
        .iter()
        .map(|p| distance(p.velocity, [0.0; 3]))
        .fold(0.0f32, f32::max);
    let top = out.iter().map(|p| p.position[1]).fold(f32::MIN, f32::max);
    let low = out.iter().map(|p| p.position[1]).fold(f32::MAX, f32::min);
    println!(
        "count {}, max speed {max_speed:.2e} m/s, top {top0:.4} -> {top:.4} m, lowest {low:.4} m",
        out.len()
    );
    assert_eq!(out.len() as u32, count);
    assert!(max_speed < 2e-2, "column still moving at {max_speed} m/s");
    assert!(
        (top0 - top).abs() < 3e-3,
        "surface moved from {top0} to {top}"
    );
    assert!(low >= 0.0, "particle below the floor at {low}");
}

#[test]
#[ignore = "needs a GPU"]
fn emitter_delivers_its_volume_rate() {
    let engine = engine();
    let mut cfg = GranularConfig::new([-0.2, 0.0, -0.2], [0.2, 0.4, 0.2]);
    cfg.max_particles = 1 << 16;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let emitter = Emitter::new([0.0, 0.3, 0.0], [0.0, -1.0, 0.0], 0.03, 1.0);
    let rate = emitter.volume_rate();
    world.add_emitter(emitter);
    let frames = 18;
    for _ in 0..frames {
        world.step(1.0 / 60.0).unwrap();
    }
    let expected = rate * frames as f32 / 60.0 / cfg.particle_volume();
    let got = world.particle_count() as f32;
    let positions = world.read_positions().unwrap();
    println!("emitted {got}, expected {expected:.0}");
    assert!(
        (got / expected - 1.0).abs() < 0.02,
        "emitted {got}, expected {expected}"
    );
    assert!(
        positions
            .iter()
            .all(|p| p.iter().all(|c| c.is_finite()) && p[1] >= 0.0 && p[1] <= 0.4),
        "particle escaped the domain"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn emitted_stream_follows_its_ballistic_path() {
    let engine = engine();
    let mut cfg = GranularConfig::new([-0.1, 0.0, -0.1], [0.1, 0.6, 0.1]);
    cfg.max_particles = 1 << 15;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let (y0, v0) = (0.5f32, 0.5f32);
    world.add_emitter(Emitter::new([0.0, y0, 0.0], [0.0, -1.0, 0.0], 0.02, v0));
    let frames = 6;
    let dt = 1.0 / 30.0;
    for _ in 0..frames {
        world.step(dt).unwrap();
    }
    let t = frames as f32 * dt;
    let s = cfg.particle_spacing();
    let layers = (v0 * t / s + 1e-3).floor() as usize;
    let ideal = (1..=layers)
        .map(|k| {
            let age = t - k as f32 * s / v0;
            y0 - v0 * age - 0.5 * 9.81 * age * age
        })
        .sum::<f32>()
        / layers as f32;
    let ps = world.read_particles().unwrap();
    let mean = ps.iter().map(|p| p.position[1]).sum::<f32>() / ps.len() as f32;
    println!(
        "{} particles in {layers} layers: mean height {mean:.5} m, ideal {ideal:.5} m",
        ps.len()
    );
    assert!(
        (mean - ideal).abs() < 0.15 * s,
        "stream mean height {mean} m, ideal {ideal} m"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn emitted_grains_keep_their_free_fall_speed() {
    let engine = engine();
    let mut cfg = GranularConfig::new([-0.1, 0.0, -0.1], [0.1, 0.6, 0.1]);
    cfg.max_particles = 1 << 15;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let (y0, v0) = (0.5f32, 0.5f32);
    world.add_emitter(Emitter::new([0.0, y0, 0.0], [0.0, -1.0, 0.0], 0.02, v0));
    for _ in 0..3 {
        world.step(1.0 / 15.0).unwrap();
    }
    let ps = world.read_particles().unwrap();
    let mut sum = 0.0f32;
    let mut worst = 0.0f32;
    let mut n = 0;
    for p in ps.iter().filter(|p| p.position[1] < y0 - 0.01) {
        let ideal = (v0 * v0 + 2.0 * 9.81 * (y0 - p.position[1])).sqrt();
        let err = (-p.velocity[1] - ideal).abs();
        sum += err * err;
        worst = worst.max(err);
        n += 1;
    }
    let rms = (sum / n as f32).sqrt();
    println!("{n} falling grains: rms speed error {rms:.4} m/s, worst {worst:.4} m/s");
    assert!(n > 200);
    assert!(
        rms < 0.01,
        "stream speeds depart from free fall: rms {rms} m/s"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn floor_friction_is_set_apart_from_the_walls() {
    let engine = engine();
    let slide = |floor: f32| {
        let mut cfg = GranularConfig::new([-0.3, 0.0, -0.08], [0.3, 0.1, 0.08]);
        cfg.wall_friction = 1.0;
        cfg.floor_friction = floor;
        let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
        world
            .spawn_box(
                [-0.2, 0.0, -0.03],
                [-0.1, 0.02, 0.03],
                MaterialId(0),
                0,
                [1.0, 0.0, 0.0],
            )
            .unwrap();
        world.step(0.1).unwrap();
        let ps = world.read_particles().unwrap();
        ps.iter().map(|p| p.velocity[0]).sum::<f32>() / ps.len() as f32
    };
    let free = slide(0.0);
    let rough = slide(0.5);
    let expected = 1.0 - 0.5 * 9.81 * 0.1;
    println!(
        "mean slide speed after 0.1 s: frictionless floor {free:.3} m/s, mu 0.5 {rough:.3} m/s (Coulomb {expected:.3})"
    );
    assert!(
        free > 0.97,
        "frictionless floor slowed the slab to {free} m/s"
    );
    assert!(
        (rough - expected).abs() < 0.08,
        "mu 0.5 floor gives {rough} m/s, Coulomb {expected} m/s"
    );
}

/// Gap under the grains and their mean rise speed on a plate lifted at `speed`,
/// either kinematic or a body with every axis locked.
fn lift(engine: &Engine, speed: f32, as_body: bool) -> (f32, f32) {
    let mut cfg = GranularConfig::new([-0.1, 0.0, -0.1], [0.1, 0.4, 0.1]);
    cfg.cell_size = 0.005;
    cfg.wall_friction = 0.0;
    let mut world = GranularWorld::new(engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let half = [0.2, 0.025, 0.2];
    let plate = Collider::new(ColliderShape::Box { half_extents: half }, [0.0, 0.025, 0.0])
        .with_velocity([0.0, speed, 0.0], [0.0; 3]);
    let body = if as_body {
        let locked = Body::new(plate, 1.0, [1.0; 3]).with_free_axes([false; 3], [false; 3]);
        Some(world.add_body(locked).unwrap())
    } else {
        world.set_colliders(&[plate]).unwrap();
        None
    };
    world
        .spawn_box(
            [-0.1, 0.05, -0.1],
            [0.1, 0.07, 0.1],
            MaterialId(0),
            0,
            [0.0, speed, 0.0],
        )
        .unwrap();
    for _ in 0..6 {
        world.step(1.0 / 60.0).unwrap();
    }
    let center = match body {
        Some(id) => world.body(id).unwrap().collider.position[1],
        None => world.colliders()[0].position[1],
    };
    let top = center + half[1];
    let ps = world.read_particles().unwrap();
    let lowest = ps.iter().map(|p| p.position[1]).fold(f32::MAX, f32::min);
    let mean_vy = ps.iter().map(|p| p.velocity[1]).sum::<f32>() / ps.len() as f32;
    (lowest - top, mean_vy)
}

#[test]
#[ignore = "needs a GPU"]
fn moving_plate_lifts_grains_with_it() {
    let engine = engine();
    let speed = 1.0;
    let (gap, mean_vy) = lift(&engine, speed, false);
    let (body_gap, body_vy) = lift(&engine, speed, true);
    println!(
        "gap {:.3} mm, speed {mean_vy:.4} m/s; as a locked body gap {:.3} mm, speed {body_vy:.4} m/s",
        1e3 * gap,
        1e3 * body_gap
    );
    assert!(gap.abs() < 0.005, "grains sit {gap} m off the plate");
    assert!(
        (mean_vy - speed).abs() < 0.02,
        "grains move at {mean_vy} m/s on a {speed} m/s plate"
    );
    assert!(
        (body_gap - gap).abs() < 2e-4 && (body_vy - mean_vy).abs() < 1e-3,
        "a locked body lifts grains unlike its kinematic twin"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn sliding_plate_torque_is_taken_about_its_moving_centre() {
    let engine = engine();
    let mut cfg = GranularConfig::new([-0.25, 0.0, -0.05], [0.45, 0.2, 0.05]);
    cfg.cell_size = 0.005;
    cfg.wall_friction = 0.0;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let speed = 1.0;
    let plate = Collider::new(
        ColliderShape::Box {
            half_extents: [0.2, 0.025, 0.1],
        },
        [0.0, 0.025, 0.0],
    )
    .with_velocity([speed, 0.0, 0.0], [0.0; 3]);
    world.set_colliders(&[plate]).unwrap();
    world
        .spawn_box(
            [-0.05, 0.05, -0.05],
            [0.05, 0.07, 0.05],
            MaterialId(0),
            0,
            [speed, 0.0, 0.0],
        )
        .unwrap();
    let mut lever = Vec::new();
    for _ in 0..6 {
        world.step(1.0 / 60.0).unwrap();
        let w = world.read_wrenches().unwrap()[0];
        lever.push(w.torque[2] / -w.force[1]);
    }
    let ps = world.read_particles().unwrap();
    let centroid = ps.iter().map(|p| p.position[0]).sum::<f32>() / ps.len() as f32;
    let offset = centroid - world.colliders()[0].position[0];
    let worst = lever.iter().fold(0.0f32, |a, &b| a.max((b - offset).abs()));
    println!(
        "load lever arm per step {lever:?} m, layer centroid {offset:.5} m ahead of the plate centre"
    );
    assert!(
        worst < 0.0005,
        "torque lever arm departs from the layer centroid by {worst} m"
    );
}

/// Grains sliding down a tilted plate: mean velocity and plate load after 0.3 s.
fn slide_on(engine: &Engine, grid: bool) -> (glam::Vec3, glam::Vec3) {
    let mut cfg = GranularConfig::new([-0.15, 0.0, -0.05], [0.15, 0.2, 0.05]);
    cfg.cell_size = 0.005;
    cfg.wall_friction = 0.0;
    let mut world = GranularWorld::new(engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let half = glam::Vec3::new(0.2, 0.02, 0.1);
    let shape = if grid {
        let sdf = SdfGrid::from_fn([-0.21, -0.03, -0.11], [0.21, 0.03, 0.11], 0.0025, |p| {
            let q = p.abs() - half;
            q.max(glam::Vec3::ZERO).length() + q.max_element().min(0.0)
        });
        ColliderShape::Grid {
            sdf: world.add_sdf(sdf).unwrap(),
        }
    } else {
        ColliderShape::Box {
            half_extents: half.to_array(),
        }
    };
    let tilt = glam::Quat::from_rotation_z(-15f32.to_radians());
    let plate = Collider::new(shape, [0.0, 0.05, 0.0])
        .with_rotation(tilt.to_array())
        .with_friction(0.2);
    world.set_colliders(&[plate]).unwrap();
    world
        .spawn_box(
            [-0.04, 0.09, -0.04],
            [0.04, 0.12, 0.04],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    let mut load = glam::Vec3::ZERO;
    for _ in 0..18 {
        world.step(1.0 / 60.0).unwrap();
        load = glam::Vec3::from(world.read_wrenches().unwrap()[0].force);
    }
    let ps = world.read_particles().unwrap();
    let v = ps
        .iter()
        .map(|p| glam::Vec3::from(p.velocity))
        .sum::<glam::Vec3>()
        / ps.len() as f32;
    (v, load)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn grid_collider_matches_its_analytic_twin() {
    let engine = engine();
    let (v_box, f_box) = slide_on(&engine, false);
    let (v_grid, f_grid) = slide_on(&engine, true);
    println!("tilted plate: box v {v_box} load {f_box}; grid v {v_grid} load {f_grid}");
    assert!(
        v_box.x > 0.1,
        "grains do not slide on the analytic plate: {v_box}"
    );
    assert!(
        (v_grid - v_box).length() < 0.03 * v_box.length(),
        "{v_grid} vs {v_box}"
    );
    assert!(
        (f_grid - f_box).length() < 0.03 * f_box.length(),
        "{f_grid} vs {f_box}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn body_follows_applied_loads_on_free_axes() {
    let engine = engine();
    let mut cfg = GranularConfig::new([0.0; 3], [1.0; 3]);
    cfg.cell_size = 0.05;
    cfg.max_particles = 1024;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let tilt = glam::Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let shape = ColliderShape::Box {
        half_extents: [0.1, 0.05, 0.02],
    };
    let body = Body::new(
        Collider::new(shape, [0.5; 3])
            .with_rotation(tilt.to_array())
            .with_velocity([0.0, 0.3, 0.0], [0.0; 3]),
        2.0,
        [1.0, 2.0, 4.0],
    )
    .with_free_axes([true, false, true], [true; 3])
    .with_applied([1.0, 5.0, 0.0], [0.0, 0.2, 0.0]);
    let spin = body.inverse_inertia_world() * glam::Vec3::from(body.applied_torque);
    let id = world.add_body(body).unwrap();
    let time = 0.5;
    for _ in 0..30 {
        world.step(time / 30.0).unwrap();
    }
    let c = &world.body(id).unwrap().collider;
    let v = glam::Vec3::from(c.linear_velocity);
    let w = glam::Vec3::from(c.angular_velocity);
    let x = c.position[0] - 0.5;
    println!("v {v} w {w} vs {} x {x}", spin * time);
    assert!(
        (v - glam::Vec3::new(0.5 * time, 0.3, 0.0)).length() < 1e-4,
        "{v}"
    );
    assert!(
        (w - spin * time).length() < 1e-3 * (spin * time).length(),
        "{w}"
    );
    assert!((x / (0.25 * time * time) - 1.0).abs() < 0.02, "x {x}");
    assert!((c.position[1] - 0.5 - 0.3 * time).abs() < 1e-4);
}

#[test]
#[ignore = "needs a GPU"]
fn empty_world_reads_back_nothing() {
    let cfg = GranularConfig::new([0.0; 3], [0.2, 0.2, 0.2]);
    let mut world = GranularWorld::new(&engine(), cfg, GranularMaterial::dry_sand()).unwrap();
    world.step_substeps(1e-4, 2).unwrap();
    assert!(world.read_particles().unwrap().is_empty());
    assert!(world.read_positions().unwrap().is_empty());
    assert!(world.read_wrenches().unwrap().is_empty());
}

#[test]
fn thin_colliders_are_named_with_their_thickness() {
    let engine = engine();
    let mut cfg = GranularConfig::new([0.0; 3], [0.4, 0.4, 0.4]);
    cfg.cell_size = 0.02;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let shell = world
        .add_sdf(SdfGrid::from_fn([0.0; 3], [0.2; 3], 0.01, |p| {
            (p.y - 0.1).abs() - 0.018
        }))
        .unwrap();
    let plate = |half: f32, y: f32| {
        Collider::new(
            ColliderShape::Box {
                half_extents: [0.2, half, 0.2],
            },
            [0.2, y, 0.2],
        )
    };
    world
        .set_colliders(&[
            Collider::new(ColliderShape::HalfSpace, [0.0; 3]),
            plate(0.018, 0.1),
            plate(0.05, 0.3),
            Collider::new(ColliderShape::Grid { sdf: shell }, [0.1; 3]),
        ])
        .unwrap();
    let ball = Collider::new(ColliderShape::Sphere { radius: 0.03 }, [0.2, 0.2, 0.2]);
    world.add_body(Body::new(ball, 0.5, [1e-4; 3])).unwrap();
    let thin: Vec<_> = world
        .thin_colliders()
        .iter()
        .map(|t| (t.index, t.body, (t.cells * 100.0).round() / 100.0))
        .collect();
    assert_eq!(
        thin,
        [(1, false, 1.8), (3, false, 1.8), (0, true, 3.0)],
        "{thin:?}"
    );
}

/// A rotor that turns about its length needs no smaller steps for being longer.
#[test]
#[ignore = "needs a real wgpu adapter"]
fn a_long_rotor_is_judged_by_its_rim() {
    let engine = engine();
    let step = |long: f32, spin: [f32; 3]| {
        let mut config = GranularConfig::new([-2.0; 3], [2.0; 3]).with_grain_spacing(0.05);
        config.cell_size = 0.1;
        config.max_particles = 1000;
        config.max_substep = 0.01;
        let mut world = GranularWorld::new(&engine, config, GranularMaterial::dry_sand()).unwrap();
        let half = [0.25, 0.25, long];
        let rotor = SdfGrid::from_fn(half.map(|h| -h), half, 0.05, |p| p.length() - 0.2);
        let sdf = world.add_sdf(rotor).unwrap();
        let rotor = Collider::new(ColliderShape::Grid { sdf }, [0.0; 3]);
        world
            .set_colliders(&[rotor.with_velocity([0.0; 3], spin)])
            .unwrap();
        world.stable_substep()
    };
    let (short, long) = (step(0.3, [0.0, 0.0, 200.0]), step(1.5, [0.0, 0.0, 200.0]));
    assert!((short / long - 1.0).abs() < 0.02, "{short} and {long} s");
    // End over end its ends are the fast ones.
    assert!(step(1.5, [0.0, 200.0, 0.0]) < 0.6 * long);
}
