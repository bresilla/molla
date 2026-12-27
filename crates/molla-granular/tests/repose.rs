//! Angle of repose of a heap poured from a funnel that rises with the heap.
//! The pour is laid out in cells and timed by Froude scaling, so heaps at
//! any cell size are geometrically similar.
//!
//! Run with `make test-granular-repose`.

use molla_granular::measure::{HeapSlope, heap_slope, radial_profile};
use molla_granular::{
    Emitter, GranularConfig, GranularMaterial, GranularWorld, Variation, YieldSurface,
};

const BASE_CELL: f32 = 0.005;

/// Pour onto a rough floor, keep the nozzle just above the heap top, settle and fit the flank.
fn pour_heap(material: GranularMaterial, cell: f32) -> HeapSlope {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    let time = (cell / BASE_CELL).sqrt();
    let mut cfg = GranularConfig::new(
        [-50.0 * cell, 0.0, -50.0 * cell],
        [50.0 * cell, 40.0 * cell, 50.0 * cell],
    );
    cfg.cell_size = cell;
    cfg.wall_friction = 2.0;
    cfg.floor_friction = 2.0;
    cfg.max_particles = 1 << 18;
    let mut world = GranularWorld::new(&engine, cfg, material).unwrap();
    let lowest = 12.0 * cell;
    let nozzle = world.add_emitter(Emitter::new(
        [0.0, lowest, 0.0],
        [0.0, -1.0, 0.0],
        3.0 * cell,
        0.3 * time,
    ));
    let frame = 1.0 / 60.0;
    for k in 0..(840.0 * time) as u32 {
        world.step(frame).unwrap();
        if k % 10 == 9 {
            let top = world
                .read_particles()
                .unwrap()
                .iter()
                .filter(|p| {
                    p.velocity[1].abs() < 0.15 * time
                        && p.position[0].abs() < 4.0 * cell
                        && p.position[2].abs() < 4.0 * cell
                })
                .map(|p| p.position[1])
                .fold(0.0f32, f32::max);
            world.emitter_mut(nozzle).unwrap().position[1] = (top + 6.0 * cell).max(lowest);
        }
    }
    world.emitter_mut(nozzle).unwrap().enabled = false;
    for _ in 0..(90.0 * time) as u32 {
        world.step(frame).unwrap();
    }
    let points = world.read_positions().unwrap();
    let profile = radial_profile(&points, [0.0, 0.0], 0.0, cell, 50);
    let slope = heap_slope(&profile, cell, 2.0 * cfg.particle_spacing(), 0.3, 0.9)
        .expect("heap has a measurable flank");
    println!(
        "friction {} deg, {:.1} mm cells: {} particles, repose {:.1} deg, toe {:.3} m, peak {:.3} m, r2 {:.3}",
        material.friction_angle,
        1e3 * cell,
        points.len(),
        slope.angle_deg,
        slope.toe_radius,
        slope.peak,
        slope.r2
    );
    slope
}

fn with_friction(friction_angle: f32) -> GranularMaterial {
    GranularMaterial {
        friction_angle,
        ..GranularMaterial::dry_sand()
    }
}

#[test]
#[ignore = "needs a GPU"]
fn dry_sand_heap_stands_at_its_friction_angle() {
    let slope = pour_heap(GranularMaterial::dry_sand(), BASE_CELL);
    assert!(slope.r2 > 0.98, "flank is not straight (r2 {})", slope.r2);
    assert!(
        (30.0..=35.0).contains(&slope.angle_deg),
        "repose angle {} deg outside 30..35",
        slope.angle_deg
    );
}

/// The Mohr-Coulomb pyramid flows without dilation and stands at the Davis
/// (1968) angle `atan(sin(phi))`, 28.6 deg for 33.
#[test]
#[ignore = "needs a GPU"]
fn coulomb_heap_stands_at_the_davis_angle() {
    let material = GranularMaterial {
        yield_surface: YieldSurface::MohrCoulomb,
        ..GranularMaterial::dry_sand()
    };
    let slope = pour_heap(material, BASE_CELL);
    let davis = material
        .friction_angle
        .to_radians()
        .sin()
        .atan()
        .to_degrees();
    assert!(slope.r2 > 0.98, "flank is not straight (r2 {})", slope.r2);
    assert!(
        (slope.angle_deg - davis).abs() < 1.5,
        "repose {} deg against the Davis angle {davis} deg",
        slope.angle_deg
    );
}

#[test]
#[ignore = "needs a GPU"]
fn repose_angle_follows_the_friction_angle() {
    for phi in [22.0f32, 40.0] {
        let slope = pour_heap(with_friction(phi), BASE_CELL);
        assert!(
            (slope.angle_deg - phi).abs() < 4.5,
            "repose {} deg for a {phi} deg friction angle",
            slope.angle_deg
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn gravel_and_grain_heap_at_their_friction_angles_and_grain_size() {
    for material in [GranularMaterial::gravel(), GranularMaterial::grain()] {
        let cell = GranularConfig::new([0.0; 3], [1.0; 3])
            .with_grain_size(material.grain_diameter)
            .cell_size;
        let slope = pour_heap(material, cell);
        assert!(slope.r2 > 0.95, "flank is not straight (r2 {})", slope.r2);
        assert!(
            (slope.angle_deg - material.friction_angle).abs() < 3.5,
            "repose {} deg for a {} deg preset",
            slope.angle_deg,
            material.friction_angle
        );
    }
}

/// Natural variation leaves heaps near the slope of the even one. A single heap says little: with
/// friction that scatters by 9 % from place to place its slope differs from seed to seed by about
/// 2 deg, so the mean of six seeds is compared.
#[test]
#[ignore = "needs a GPU"]
fn varied_heaps_stand_near_the_even_one() {
    let even = pour_heap(GranularMaterial::dry_sand(), BASE_CELL).angle_deg;
    let varied: Vec<f32> = (5..=10)
        .map(|seed| {
            let variation = Variation {
                length: 8.0 * BASE_CELL,
                ..Variation::natural(seed)
            };
            let material = GranularMaterial {
                variation: Some(variation),
                ..GranularMaterial::dry_sand()
            };
            pour_heap(material, BASE_CELL).angle_deg
        })
        .collect();
    let mean = varied.iter().sum::<f32>() / 6.0;
    let square = varied.iter().map(|a| (a - mean).powi(2)).sum::<f32>();
    let change = mean - even;
    println!(
        "variation changes the slope by {change:.2} deg, seeds scatter by {:.2} deg",
        (square / 5.0).sqrt()
    );
    assert!(change.abs() < 2.0, "slope changed by {change} deg");
}
