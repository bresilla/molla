//! Soil without any cohesion left comes to lie at the density given for it.

use glam::Vec3;
use molla_granular::cpu::{CpuGranular, CpuParticle};
use molla_granular::plasticity::svd3;
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, YieldSurface};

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
    let mut cfg = GranularConfig::new([0.0; 3], [WIDE, 0.36, WIDE]);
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
