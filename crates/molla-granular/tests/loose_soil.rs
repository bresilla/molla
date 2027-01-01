//! Soil without any cohesion left comes to lie at the density given for it.

use glam::{Mat3, Vec3};
use molla_granular::cpu::{CpuGranular, CpuParticle};
use molla_granular::ground::Grain;
use molla_granular::plasticity::svd3;
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, Variation, YieldSurface,
};

const CELL: f32 = 0.015;
const WIDE: f32 = 0.12;
const DT: f32 = 6e-5;
/// Share of its density at which the soil is laid down.
const THROWN: f32 = 0.35;
const HIGH: f32 = 0.24;

fn soil(loose_density: Option<f32>) -> GranularMaterial {
    GranularMaterial {
        density: 1700.0,
        youngs: 15e6,
        cohesion: 12e3,
        tensile_strength: 3.6e3,
        tear_strain: Some(0.02 / CELL),
        tear_pressure: Some(48.4e3),
        loose_density,
        yield_surface: YieldSurface::MohrCoulomb,
        ..GranularMaterial::dry_sand()
    }
}

fn space(material: GranularMaterial) -> CpuGranular {
    room(material, 0.36)
}

fn room(material: GranularMaterial, high: f32) -> CpuGranular {
    let mut cfg = GranularConfig::new([0.0; 3], [WIDE, high, WIDE]);
    for axis in [0, 2] {
        cfg = cfg.with_mirror(axis, 0).with_mirror(axis, 1);
    }
    cfg.cell_size = CELL;
    CpuGranular::new(cfg, material)
}

/// Grains at `share` of the full density between two heights, each anywhere in its own part of the
/// space, all crumbled and remembering that their volume has grown by `opening`, a logarithm.
fn lay(sim: &mut CpuGranular, [low, high]: [f32; 2], share: f32, opening: f32, down: f32) {
    let mut one = space(sim.materials[0]);
    one.spawn_box([0.0; 3], [CELL; 3], [0.0; 3]);
    let one = one.particles[0];
    let volume = sim.config.particle_volume();
    let across = (WIDE / (volume / share).cbrt()).round();
    let gap = WIDE / across;
    let rows = ((high - low) * share * gap * gap / volume).round();
    let mut state = 7u64;
    let mut noise = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / 16_777_216.0 - 0.5
    };
    for n in 0..(across * across * rows) as usize {
        let side = across as usize;
        let cell = [n % side, n / (side * side), n / side % side].map(|k| k as f32);
        let at = Vec3::from(cell) + 0.5 + 0.98 * Vec3::new(noise(), noise(), noise());
        sim.particles.push(CpuParticle {
            x: Vec3::Y * low + at * Vec3::new(gap, (high - low) / rows, gap),
            v: Vec3::NEG_Y * down,
            volume_correction: opening,
            plastic: 1e3,
            id: sim.particles.len() as u32,
            ..one
        });
    }
}

/// Energy of motion, height and elastic strain, J.
fn energy(sim: &CpuGranular) -> f64 {
    let m = sim.materials[0];
    let (mu, lambda) = m.lame();
    let volume = sim.config.particle_volume();
    let mass = m.density * volume;
    let turning = 0.25 * sim.config.cell_size.powi(2);
    let one = |p: &CpuParticle| {
        let spin: f32 = p.c.to_cols_array().iter().map(|a| a * a).sum();
        let moving = 0.5 * mass * (p.v.length_squared() + turning * spin);
        let e = svd3(p.f).sigma.abs().map(f32::ln);
        let trace = e.element_sum();
        let pressed = volume * (mu * e.length_squared() + 0.5 * lambda * trace * trace);
        f64::from(moving + pressed) + f64::from(mass * 9.81) * f64::from(p.x.y)
    };
    sim.particles.iter().map(one).sum()
}

/// Mean density as a share of the full one, from the mean height of the grains.
fn density(sim: &CpuGranular) -> f32 {
    let n = sim.particles.len() as f32;
    let mean = sim.particles.iter().map(|p| p.x.y).sum::<f32>() / n;
    n * sim.config.particle_volume() / (WIDE * WIDE * 2.0 * mean)
}

/// Half the grains remember no opening at all, as behind a rotary tiller, and the others twice the
/// true one, so that the mean is right.
fn settle(loose_density: Option<f32>, seconds: f32) -> (f32, f64) {
    let mut sim = space(soil(loose_density));
    lay(&mut sim, [0.0, HIGH], THROWN, 0.0, 0.0);
    for p in sim.particles.iter_mut().filter(|p| p.id % 2 == 0) {
        p.volume_correction = -2.0 * THROWN.ln();
    }
    let start = energy(&sim);
    let (mut last, mut gained) = (start, 0.0f64);
    for _ in 0..(seconds / DT) as usize {
        sim.substep(DT, 0.0);
        let now = energy(&sim);
        gained = gained.max(now - last);
        last = now;
    }
    (density(&sim), gained / start)
}

/// Soil at rest opens and closes by next to nothing all the time. It keeps that in mind, or its grains
/// would take up load and drop it again from step to step.
#[test]
fn settled_soil_carries_steadily() {
    let mut sim = space(soil(Some(0.78)));
    lay(&mut sim, [0.0, 0.12], 0.8, 0.0, 0.0);
    for _ in 0..(0.3 / DT) as usize {
        sim.substep(DT, 0.0);
    }
    let steps = 1000;
    let mut changes = 0;
    for _ in 0..steps {
        let before: Vec<bool> = sim
            .particles
            .iter()
            .map(|p| p.volume_correction > 0.0)
            .collect();
        sim.substep(DT, 0.0);
        let now = sim.particles.iter().map(|p| p.volume_correction > 0.0);
        changes += now.zip(before).filter(|(a, b)| a != b).count();
    }
    let share = changes as f32 / (steps * sim.particles.len()) as f32;
    println!(
        "{:.3} of 1000 grains begin or cease to carry in a step",
        1e3 * share
    );
    assert!(share < 1e-3, "{share}");
}

#[test]
fn crumbled_soil_comes_to_lie_at_its_loose_density() {
    let (dense, gained) = settle(Some(0.78), 0.6);
    println!("density {dense:.3}, largest gain of energy in a step {gained:.1e} of all");
    assert!((0.74..0.86).contains(&dense), "{dense} of the full density");
    assert!(gained < 1e-5, "a step added {gained} of the energy");
}

/// Density between two heights as a share of the full one.
fn between(sim: &CpuGranular, low: f32, high: f32) -> f32 {
    let inside = |p: &&CpuParticle| (low..high).contains(&p.x.y);
    let n = sim.particles.iter().filter(inside).count() as f32;
    n * sim.config.particle_volume() / (WIDE * WIDE * (high - low))
}

/// A body fills half of what the grains at its surface see. They must not take that for loose soil
/// and pack more densely than the others.
#[test]
fn crumbled_soil_lies_no_denser_on_a_body() {
    let top = 0.0525;
    let mut sim = space(soil(Some(0.78)));
    let plate = ColliderShape::Box {
        half_extents: [WIDE, 0.03, WIDE],
    };
    let middle = [0.5 * WIDE, top - 0.03, 0.5 * WIDE];
    sim.colliders
        .push(Collider::new(plate, middle).with_friction(0.4));
    lay(&mut sim, [top, top + 0.2], THROWN, 0.0, 0.0);
    for _ in 0..(0.5 / DT) as usize {
        sim.substep(DT, 0.0);
    }
    let on = between(&sim, top - 0.25 * CELL, top + CELL);
    let over = between(&sim, top + CELL, top + 3.0 * CELL);
    println!("density in the first cell on the plate {on:.3}, in the next two {over:.3}");
    assert!(over > 0.74, "the soil over it lies at {over}");
    assert!(on < 1.1 * over, "{on} on the plate, {over} over it");
}

/// Heavy grains come to lie as heavy per volume as others and not as close together: the given
/// density is a share of the mean one, not of the grain's own.
#[test]
fn loose_density_is_a_share_of_the_mean_one() {
    let varied = GranularMaterial {
        variation: Some(Variation {
            density: 0.2,
            friction: 0.0,
            ..Variation::natural(1)
        }),
        ..soil(Some(0.78))
    };
    let [plain, heavy] = [0, 128 | 170 << 8].map(|code| {
        let mut sim = space(varied);
        lay(&mut sim, [0.0, 0.18], 0.5, 0.0, 0.0);
        sim.particles.iter_mut().for_each(|p| p.variation = code);
        for _ in 0..(0.4 / DT) as usize {
            sim.substep(DT, 0.0);
        }
        density(&sim) * varied.varied(code).density / varied.density
    });
    println!("grains of the mean density lie at {plain:.3}, grains a fifth heavier at {heavy:.3}");
    assert!((heavy / plain - 1.0).abs() < 0.05, "{heavy} and {plain}");
}

/// A grain alone in flight is as far opened as can be. Among others it lets go of that, and does not
/// have to be pressed together as far before it carries.
#[test]
fn soil_lets_go_of_what_it_opened_in_flight() {
    let mut sim = space(soil(Some(0.78)));
    lay(&mut sim, [0.0, 0.12], 0.8, 3.0, 0.0);
    for _ in 0..(0.3 / DT) as usize {
        sim.substep(DT, 0.0);
    }
    let dense = between(&sim, 0.0, 0.09);
    let far = sim
        .particles
        .iter()
        .filter(|p| p.x.y < 0.09 && p.volume_correction > 0.1);
    let far = far.count();
    println!("density {dense:.3}, {far} grains under the surface are still far open");
    assert!((0.74..0.9).contains(&dense), "{dense} of the full density");
}

/// Grains that fall one by one see next to nothing around them. Once they lie among others they carry
/// like these and are not pressed together further.
#[test]
fn soil_that_lands_grain_by_grain_lies_no_denser() {
    let (value, down) = (0.65, 3.0);
    let (bed, thick, thin) = (0.06, 0.035, 0.03);
    // With 8 grains a cell the density that a grain sees scatters by 0.02, and soil comes to rest up
    // to 6 % denser than the value.
    let limits = (value - 2.0 * 0.02)..=0.72;
    for (gravity, variation) in [
        (1.62, None),
        (9.81, None),
        (9.81, Some(Variation::natural(5))),
    ] {
        let material = GranularMaterial {
            variation,
            ..soil(Some(value))
        };
        let mut sim = room(material, 1.4);
        sim.config.gravity = [0.0, -gravity, 0.0];
        lay(&mut sim, [0.0, bed], 0.68, 0.0, 0.0);
        lay(&mut sim, [bed, bed + thick / thin], thin, 0.0, down);
        if let Some(v) = variation {
            for p in &mut sim.particles {
                p.variation = v.code_at(p.x.as_dvec3().to_array());
            }
        }
        for _ in 0..(1.0 / DT) as usize {
            sim.substep(DT, 0.0);
        }
        let under = between(&sim, 0.0, bed - CELL);
        let landed = [0.0, 1.0].map(|k| between(&sim, bed + k * CELL, bed + (k + 1.0) * CELL));
        println!(
            "gravity {gravity}, varied {}: bed {under:.3}, first two cells of the landed layer {landed:.3?}",
            variation.is_some()
        );
        assert!(limits.contains(&landed[0]), "landed at {landed:?}");
    }
}

/// Dust flung sideways at a wall on the Moon piles up at its foot, next to nothing pressing on it. It
/// must not come to lie closer there than undisturbed ground.
#[test]
#[ignore = "known fault: grains that arrive one by one in a full cell press on nothing and pack too densely"]
fn dust_flung_at_a_wall_does_not_pack_at_its_foot() {
    let (long, high, wide, step) = (0.45, 1.5, 0.06, 2e-4);
    let dust = GranularMaterial {
        density: 1500.0,
        friction_angle: 40.0,
        cohesion: 300.0,
        tensile_strength: 0.0,
        tear_strain: Some(0.005 / CELL),
        loose_density: Some(0.65),
        ..GranularMaterial::dry_sand()
    };
    let mut cfg = GranularConfig::new([-0.06, 0.0, 0.0], [long + 3.0, high, wide])
        .with_mirror(2, 0)
        .with_mirror(2, 1);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.gravity = [0.0, -1.62, 0.0];
    let mut sim = CpuGranular::new(cfg, dust);
    let wall = ColliderShape::Box {
        half_extents: [0.02, high, wide],
    };
    sim.colliders
        .push(Collider::new(wall, [-0.02, high, 0.0]).with_friction(0.4));
    let volume = cfg.particle_volume();
    let mut state = 7u64;
    let mut any = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / 16_777_216.0
    };
    // As much dust as fills 6 cm of the first 20 cm, in a cloud 2.9 m long.
    for _ in 0..(0.06 * 0.2 * wide / volume) as usize {
        let place = Vec3::new(long + 2.9 * any(), 0.7 + 0.7 * any(), wide * any());
        let mut grain = sim.grain_particle(&Grain {
            position: place,
            stress: Mat3::ZERO,
            volume_gain: 0.0,
            plastic: 1e3,
            material: 0,
            tag: 0,
            id: sim.particles.len() as u32,
            variation: 0,
        });
        grain.v = Vec3::NEG_X * 3.0;
        sim.particles.push(grain);
    }
    for _ in 0..(2.0 / step) as usize {
        sim.substep(step, 0.0);
    }
    let share = |x: f32, y: f32| {
        let inside =
            |p: &&CpuParticle| (x..x + CELL).contains(&p.x.x) && (y..y + CELL).contains(&p.x.y);
        sim.particles.iter().filter(inside).count() as f32 * volume / (CELL * CELL * wide)
    };
    let densest = [0, 1, 2, 3, 4, 5, 6, 7].map(|c| {
        let up = (0..30).map(|h| share(c as f32 * CELL, h as f32 * 0.5 * CELL));
        up.fold(0.0, f32::max)
    });
    println!("densest place by cell from the wall {densest:.2?}");
    assert!(densest.iter().all(|&d| d < 1.0), "{densest:?}");
}

fn same(a: &CpuGranular, b: &CpuGranular) -> bool {
    let bits = |p: &CpuParticle| {
        let all = [p.v.to_array(), p.x.to_array()].concat();
        let rest = [p.plastic, p.volume_correction];
        let f = p.f.to_cols_array();
        all.into_iter()
            .chain(rest)
            .chain(f)
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    let (a, b) = (&a.particles, &b.particles);
    a.len() == b.len() && a.iter().zip(b).all(|(p, q)| bits(p) == bits(q))
}

/// Without a tear strain nothing crumbles, and soil keeps its own rules as long as any of its
/// cohesion is left.
#[test]
fn sand_and_soil_that_still_holds_do_not_change() {
    let sand = GranularMaterial::dry_sand();
    let run = |material: GranularMaterial, plastic: f32| {
        let mut sim = space(material);
        lay(&mut sim, [0.0, 0.12], 0.6, 0.1, 0.5);
        for p in &mut sim.particles {
            p.plastic = plastic;
        }
        for _ in 0..500 {
            sim.substep(DT, 0.0);
        }
        sim
    };
    let with = |m: GranularMaterial| GranularMaterial {
        loose_density: Some(0.78),
        ..m
    };
    assert!(same(&run(sand, 1e3), &run(with(sand), 1e3)));
    let never = GranularMaterial {
        tear_strain: Some(1e6),
        ..soil(None)
    };
    assert!(same(&run(never, 0.0), &run(with(never), 0.0)));
    assert!(!same(&run(soil(None), 1e3), &run(with(soil(None)), 1e3)));
}
