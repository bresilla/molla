//! Thin blades on the card: every grain moves as on the reference solver, and the marks outlast
//! reordering.
//!
//! Run with `make test-granular-thin`.

use glam::{Quat, Vec3};
use molla_compute::Engine;
use molla_granular::cpu::CpuGranular;
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId, Particle,
    YieldSurface,
};

const CELL: f32 = 0.02;
const FRAME: f32 = 1.0 / 60.0;

fn engine() -> Engine {
    molla_granular::engine().expect("granular GPU tests need a GPU adapter")
}

/// Two blocks thrown at the faces of a tilted, turning and sliding blade.
fn thrown(sort_interval: u32) -> CpuGranular {
    let mut cfg = GranularConfig::new([0.0; 3], [16.0 * CELL, 16.0 * CELL, 8.0 * CELL]);
    cfg.cell_size = CELL;
    cfg.max_particles = 8192;
    cfg.sort_interval = sort_interval;
    let mut s = CpuGranular::new(cfg, GranularMaterial::dry_sand());
    for (x, speed) in [(3.0, 1.5), (10.0, -1.0)] {
        s.spawn_box(
            [x * CELL, 5.0 * CELL, 2.0 * CELL],
            [(x + 3.0) * CELL, 11.0 * CELL, 6.0 * CELL],
            [speed, 0.0, 0.3],
        );
    }
    let half_extents = [0.004, 3.5 * CELL, 1.0];
    let turn = Quat::from_rotation_z(20f32.to_radians());
    let at = [8.1 * CELL, 8.0 * CELL, 4.0 * CELL];
    s.colliders = vec![
        Collider::new(ColliderShape::Box { half_extents }, at)
            .with_thin(true)
            .with_friction(0.3)
            .with_rotation(turn.to_array())
            .with_velocity([0.1, 0.05, 0.0], [0.0, 0.0, 1.0]),
    ];
    s
}

#[test]
#[ignore = "needs a GPU"]
fn grains_at_a_moving_blade_match_the_reference() {
    let engine = engine();
    let mut cpu = thrown(8);
    let start = cpu.colliders[0];
    let mut gpu = GranularWorld::new(&engine, cpu.config, cpu.materials[0]).unwrap();
    let grains: Vec<Particle> = (0u32..)
        .zip(&cpu.particles)
        .map(|(i, p)| Particle {
            position: p.x.to_array(),
            velocity: p.v.to_array(),
            material: MaterialId(0),
            tag: i,
            id: 0,
        })
        .collect();
    gpu.spawn_particles(&grains).unwrap();
    gpu.set_colliders(&[start]).unwrap();
    assert!(gpu.thin_colliders().is_empty());

    let (dt, steps) = (2e-4, 300u32);
    let (mut impulse, mut turn) = (Vec3::ZERO, Vec3::ZERO);
    for k in 0..steps {
        let time = k as f32 * dt;
        cpu.substep(dt, time);
        let centre = Vec3::from(start.position) + Vec3::from(start.linear_velocity) * time;
        impulse += cpu.impulses[0];
        turn += cpu.turns[0] - centre.cross(cpu.impulses[0]);
    }
    gpu.step_substeps(dt, steps).unwrap();

    let mut out = gpu.read_particles().unwrap();
    out.sort_by_key(|p| p.tag);
    assert_eq!(out.len(), cpu.particles.len());
    let worst = |f: &dyn Fn(&Particle, usize) -> f32| {
        out.iter()
            .enumerate()
            .map(|(i, p)| f(p, i))
            .fold(0.0, f32::max)
    };
    let dx = worst(&|p, i| (Vec3::from(p.position) - cpu.particles[i].x).length());
    let dv = worst(&|p, i| (Vec3::from(p.velocity) - cpu.particles[i].v).length());
    let travel = worst(&|p, i| (Vec3::from(p.position) - Vec3::from(grains[i].position)).length());
    let time = steps as f32 * dt;
    let load = gpu.read_wrenches().unwrap()[0];
    let force_off = (Vec3::from(load.force) * time - impulse).length() / impulse.length();
    let torque_off = (Vec3::from(load.torque) * time - turn).length() / turn.length();
    println!(
        "THIN CARD {} grains travel {travel:.3} m, off {dx:.2e} m {dv:.2e} m/s, force off {force_off:.2e}, torque off {torque_off:.2e}, impulse {impulse}",
        out.len()
    );
    assert!(travel > 2.0 * CELL && impulse.length() > 0.0);
    assert!(dx < 1e-4 && dv < 2e-3, "{dx} {dv}");
    assert!(
        force_off < 0.01 && torque_off < 0.01,
        "{force_off} {torque_off}"
    );
}

/// Grains that were ever under a thin plate `cells` thick, `phase` cells off a node layer: with a
/// column 40 cells high on it, or with a block 10 cells high dropped from 0.3 m.
fn passed(engine: &Engine, cells: f32, phase: f32, dropped: bool) -> (usize, usize) {
    let cell = 0.01;
    let half = 0.5 * cells * cell;
    let middle = (12.0 + phase) * cell;
    let (from, high) = if dropped { (0.3, 10.0) } else { (0.0, 40.0) };
    let low = middle + half + from;
    let top = low + high * cell;
    let (wide, deep) = (20.0 * cell, 4.0 * cell);
    let mut cfg = GranularConfig::new([0.0; 3], [wide, top + 2.0 * cell, deep])
        .with_mirror(0, 0)
        .with_mirror(0, 1)
        .with_mirror(2, 0)
        .with_mirror(2, 1);
    cfg.cell_size = cell;
    cfg.max_particles = 1 << 16;
    let mut world = GranularWorld::new(engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let grains = world
        .spawn_box(
            [0.0, low, 0.0],
            [wide, top, deep],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    let shape = ColliderShape::Box {
        half_extents: [wide, half, deep],
    };
    let plate = Collider::new(shape, [0.5 * wide, middle, 0.5 * deep]).with_thin(true);
    world.set_colliders(&[plate]).unwrap();
    let mut under = std::collections::HashSet::new();
    for _ in 0..60 {
        world.step(2.0 * FRAME).unwrap();
        let all = world.read_particles().unwrap();
        under.extend(all.iter().filter(|p| p.position[1] < middle).map(|p| p.id));
    }
    (under.len(), grains as usize)
}

#[test]
#[ignore = "needs a GPU"]
fn no_grain_passes_a_plate_of_any_thickness() {
    let engine = engine();
    let mut let_through = Vec::new();
    for dropped in [false, true] {
        for cells in [0.02, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0] {
            let under = [0.0, 0.25, 0.5, 0.75].map(|phase| passed(&engine, cells, phase, dropped));
            println!("PLATE dropped {dropped} cells {cells} passed, of {under:?}");
            if under.iter().any(|u| u.0 > 0) {
                let_through.push((dropped, cells));
            }
        }
    }
    assert!(let_through.is_empty(), "{let_through:?}");
}

/// Width and depth of the cut (m), its friction, speed (m/s) and travel (m).
const WIDE: f32 = 0.3;
const DEPTH: f32 = 0.1;
const STEEL: f32 = 0.4;
const SPEED: f32 = 0.2;
const TRAVEL: f32 = 0.25;

fn clay() -> GranularMaterial {
    GranularMaterial {
        yield_surface: YieldSurface::MohrCoulomb,
        cohesion: 5e3,
        tensile_strength: 5e3,
        ..GranularMaterial::dry_sand()
    }
}

/// Mean draught (N) of an upright blade `thick` metres thick over the last 0.1 m of its travel, in
/// a bed 0.2 m deep. The soil behind its face is dug out before the start.
fn draught(engine: &Engine, cell: f32, thick: f32, thin: bool) -> f32 {
    let (bed, start) = (0.2, 0.2);
    let mut cfg = GranularConfig::new([0.0, 0.0, -0.5], [1.2, 0.5, 0.5]);
    cfg.cell_size = cell;
    cfg.max_particles = 1 << 20;
    let mut world = GranularWorld::new(engine, cfg, clay()).unwrap();
    let gap = 4.0 * 0.03;
    let half = 0.5 * WIDE;
    for (lo, hi) in [
        ([start, 0.0, -0.5], [1.2, bed, 0.5]),
        ([0.0, 0.0, -0.5], [start - gap, bed, 0.5]),
        ([start - gap, 0.0, -half], [start, bed - DEPTH, half]),
        ([start - gap, 0.0, -0.5], [start, bed, -half]),
        ([start - gap, 0.0, half], [start, bed, 0.5]),
    ] {
        world.spawn_box(lo, hi, MaterialId(0), 0, [0.0; 3]).unwrap();
    }
    let shape = ColliderShape::Box {
        half_extents: [0.5 * thick, 0.15, half],
    };
    let blade = |face: f32, speed: f32| {
        Collider::new(shape, [face - 0.5 * thick, bed - DEPTH + 0.15, 0.0])
            .with_friction(STEEL)
            .with_thin(thin)
            .with_velocity([speed, 0.0, 0.0], [0.0; 3])
    };
    world.set_colliders(&[blade(start, 0.0)]).unwrap();
    for _ in 0..12 {
        world.step(FRAME).unwrap();
    }
    let frames = (TRAVEL / SPEED / FRAME).round() as u32;
    let (mut sum, mut n) = (0.0, 0.0);
    for k in 0..frames {
        let gone = k as f32 * SPEED * FRAME;
        world.set_colliders(&[blade(start + gone, SPEED)]).unwrap();
        world.step(FRAME).unwrap();
        if gone > TRAVEL - 0.1 {
            sum -= world.read_wrenches().unwrap()[0].force[0];
            n += 1.0;
        }
    }
    sum / n
}

/// Draught (N) of the same blade by the wedge of Reece with the crescents of McKyes and Ali (1977),
/// from the weight and the cohesion of the soil.
fn by_hand() -> f32 {
    let (m, steel) = (clay(), STEEL.atan());
    let phi = m.friction_angle.to_radians();
    (150..1200)
        .map(|i| 1e-3 * i as f32)
        .filter_map(|b| {
            let ahead = DEPTH / b.tan();
            let weight = 0.5 * m.density * 9.81 * ahead * DEPTH * (WIDE + 2.0 * ahead / 3.0);
            let held =
                m.cohesion * DEPTH * (1.0 + 1.0 / (b.tan() * (b + phi).tan())) * (WIDE + ahead);
            let grip = steel.cos() / (b + phi).tan() - steel.sin();
            (grip > 0.0).then(|| (weight + held) * steel.cos() / grip)
        })
        .fold(f32::INFINITY, f32::min)
}

#[test]
#[ignore = "needs a GPU"]
fn a_thin_blade_cuts_cohesive_soil_like_a_thick_one() {
    let engine = engine();
    let hand = by_hand();
    let thick = draught(&engine, CELL, 4.0 * CELL, false);
    println!(
        "CUT thick {thick:.1} N by hand {hand:.1} N ratio {:.3}",
        thick / hand
    );
    let thin = [0.03, 0.02, 0.015].map(|cell| draught(&engine, cell, 0.008, true));
    let mean = thin.iter().sum::<f32>() / 3.0;
    let spread = (thin.iter().fold(0.0, |a: f32, b| a.max(*b))
        - thin.iter().fold(f32::INFINITY, |a: f32, b| a.min(*b)))
        / mean;
    println!(
        "CUT thin at 30, 20, 15 mm {thin:.1?} N, at 20 mm over thick {:.3}, over hand {:.3}, spread {spread:.3}",
        thin[1] / thick,
        thin[1] / hand
    );
    assert!((thin[1] / thick - 1.0).abs() < 0.1);
    assert!(spread < 0.1, "{spread}");
}
