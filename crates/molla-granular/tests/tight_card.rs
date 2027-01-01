//! Tight bodies on the card: every grain moves as on the reference solver.
//!
//! Run with `make test-granular-tight`.

use glam::{Quat, Vec3};
use molla_granular::cpu::CpuGranular;
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId, Particle,
    SdfGrid, SdfId,
};

const CELL: f32 = 0.02;

/// A turning `shape` driven into a floating block of sand.
fn thrown(shape: ColliderShape, grid: Option<SdfGrid>) -> CpuGranular {
    let mut cfg = GranularConfig::new([0.0; 3], [16.0 * CELL; 3]);
    cfg.cell_size = CELL;
    cfg.max_particles = 8192;
    cfg.sort_interval = 8;
    let mut s = CpuGranular::new(cfg, GranularMaterial::dry_sand());
    let (lo, hi) = (Vec3::new(4.0, 3.0, 3.0), Vec3::new(8.0, 13.0, 13.0));
    s.spawn_box(
        (lo * CELL).to_array(),
        (hi * CELL).to_array(),
        [0.3, 0.1, 0.0],
    );
    s.grids.extend(grid);
    s.colliders = vec![
        Collider::new(ColliderShape::Sphere { radius: 0.5 * CELL }, [0.0; 3]),
        Collider::new(shape, (Vec3::new(10.3, 8.0, 8.0) * CELL).to_array())
            .with_tight(true)
            .with_friction(0.3)
            .with_rotation(Quat::from_rotation_z(0.3).to_array())
            .with_velocity([-1.5, 0.0, 0.1], [0.5, 0.0, 2.0]),
    ];
    s
}

fn compare(name: &str, mut cpu: CpuGranular) {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let mut gpu = GranularWorld::new(&engine, cpu.config, cpu.materials[0]).unwrap();
    for g in &cpu.grids {
        gpu.add_sdf(g.clone()).unwrap();
    }
    let grains: Vec<Particle> = (0u32..)
        .zip(&cpu.particles)
        .map(|(tag, p)| Particle {
            position: p.x.to_array(),
            velocity: p.v.to_array(),
            material: MaterialId(0),
            tag,
            id: 0,
            variation: 0,
        })
        .collect();
    gpu.spawn_particles(&grains).unwrap();
    gpu.set_colliders(&cpu.colliders).unwrap();
    let body = cpu.colliders[1];
    // a grain that comes past an edge one step earlier is off by a step of its change of speed
    let (dt, steps) = (1e-4, 500u32);
    let (mut impulse, mut turn, mut inside) = (Vec3::ZERO, Vec3::ZERO, 0);
    for k in 0..steps {
        let time = k as f32 * dt;
        cpu.substep(dt, time);
        let centre = Vec3::from(body.position) + Vec3::from(body.linear_velocity) * time;
        impulse += cpu.impulses[1];
        turn += cpu.turns[1] - centre.cross(cpu.impulses[1]);
        inside += cpu.particles.iter().filter(|p| p.sunk.is_some()).count();
    }
    gpu.step_substeps(dt, steps).unwrap();
    let mut out = gpu.read_particles().unwrap();
    out.sort_by_key(|p| p.tag);
    assert_eq!(out.len(), cpu.particles.len());
    let worst = |f: &dyn Fn(&Particle, usize) -> f32| {
        let each = out.iter().enumerate().map(|(i, p)| f(p, i));
        each.fold(0.0, f32::max)
    };
    let dx = worst(&|p, i| (Vec3::from(p.position) - cpu.particles[i].x).length());
    let dv = worst(&|p, i| (Vec3::from(p.velocity) - cpu.particles[i].v).length());
    let time = steps as f32 * dt;
    let load = gpu.read_wrenches().unwrap()[1];
    let force_off = (Vec3::from(load.force) * time - impulse).length() / impulse.length();
    let turn_off = (Vec3::from(load.torque) * time - turn).length() / turn.length();
    println!(
        "TIGHT CARD {name}: {} grains, {inside} times a grain inside, off {dx:.2e} m {dv:.2e} m/s, force off {force_off:.2e}, torque off {turn_off:.2e}, impulse {impulse}",
        out.len()
    );
    assert!(inside > 1000, "{inside}");
    assert!(dx < 1e-4 && dv < 5e-3, "{dx} {dv}");
    assert!(
        force_off < 0.01 && turn_off < 0.01,
        "{force_off} {turn_off}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn grains_in_a_tight_box_and_disc_match_the_reference() {
    let half_extents = [1.3 * CELL, 3.0 * CELL, 3.0 * CELL];
    compare("box", thrown(ColliderShape::Box { half_extents }, None));
    let disc = ColliderShape::Cylinder {
        radius: 3.0 * CELL,
        half_height: 1.5 * CELL,
    };
    compare("disc", thrown(disc, None));
}

#[test]
#[ignore = "needs a GPU"]
fn grains_in_a_tight_distance_grid_match_the_reference() {
    let half = Vec3::new(1.3, 3.0, 3.0) * CELL;
    let pad = half + 2.0 * CELL;
    let grid = SdfGrid::from_fn((-pad).to_array(), pad.to_array(), 0.25 * CELL, |p| {
        let q = p.abs() - half;
        q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
    });
    let shape = ColliderShape::Grid { sdf: SdfId(0) };
    compare("grid", thrown(shape, Some(grid)));
}
