//! Angle of repose of a sand heap poured from a funnel that rises with the heap.
//!
//! Run with `make test-granular-gpu`.

use molla_granular::measure::{HeapSlope, heap_slope, radial_profile};
use molla_granular::{Emitter, GranularConfig, GranularMaterial, GranularWorld};

const CLEARANCE: f32 = 0.03;

/// Pour onto a rough floor, keep the nozzle just above the heap top, settle and fit the flank.
fn pour_heap(friction_angle: f32) -> HeapSlope {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let mut cfg = GranularConfig::new([-0.25, 0.0, -0.25], [0.25, 0.2, 0.25]);
    cfg.cell_size = 0.005;
    cfg.wall_friction = 2.0;
    cfg.floor_friction = 2.0;
    cfg.max_particles = 1 << 18;
    let material = GranularMaterial {
        friction_angle,
        ..GranularMaterial::dry_sand()
    };
    let mut world = GranularWorld::new(&engine, cfg, material).unwrap();
    let nozzle = world.add_emitter(Emitter::new([0.0, 0.06, 0.0], [0.0, -1.0, 0.0], 0.015, 0.3));
    let frame = 1.0 / 60.0;
    for k in 0..840 {
        world.step(frame).unwrap();
        if k % 10 == 9 {
            let top = world
                .read_particles()
                .unwrap()
                .iter()
                .filter(|p| {
                    p.velocity[1].abs() < 0.15
                        && p.position[0].abs() < 0.02
                        && p.position[2].abs() < 0.02
                })
                .map(|p| p.position[1])
                .fold(0.0f32, f32::max);
            world.emitter_mut(nozzle).unwrap().position[1] = (top + CLEARANCE).max(0.06);
        }
    }
    world.emitter_mut(nozzle).unwrap().enabled = false;
    for _ in 0..90 {
        world.step(frame).unwrap();
    }
    let points = world.read_positions().unwrap();
    let ring = cfg.cell_size;
    let profile = radial_profile(&points, [0.0, 0.0], 0.0, ring, 50);
    let slope = heap_slope(&profile, ring, 2.0 * cfg.particle_spacing(), 0.3, 0.9)
        .expect("heap has a measurable flank");
    println!(
        "friction {friction_angle} deg: {} particles, repose {:.1} deg, toe {:.3} m, peak {:.3} m, r2 {:.3}",
        points.len(),
        slope.angle_deg,
        slope.toe_radius,
        slope.peak,
        slope.r2
    );
    slope
}

#[test]
#[ignore = "needs a GPU"]
fn dry_sand_heap_stands_at_its_friction_angle() {
    let slope = pour_heap(GranularMaterial::dry_sand().friction_angle);
    assert!(slope.r2 > 0.98, "flank is not straight (r2 {})", slope.r2);
    assert!(
        (30.0..=35.0).contains(&slope.angle_deg),
        "repose angle {} deg outside 30..35",
        slope.angle_deg
    );
}

#[test]
#[ignore = "needs a GPU"]
fn repose_angle_follows_the_friction_angle() {
    for phi in [22.0f32, 40.0] {
        let slope = pour_heap(phi);
        assert!(
            (slope.angle_deg - phi).abs() < 3.5,
            "repose {} deg for a {phi} deg friction angle",
            slope.angle_deg
        );
    }
}
