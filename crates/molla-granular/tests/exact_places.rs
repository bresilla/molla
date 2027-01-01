//! Slow grains far from the origin move at their speed when the places are exact.
//!
//! At x = 29 m two neighbouring numbers of `f32` lie 1.9 um apart, and a step of 48 us at less than
//! 20 mm/s moves a grain by less than half of that.

use molla_granular::cpu::CpuGranular;
use molla_granular::ground::Grain;
use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, MaterialId, Particle};

const STEP: f32 = 4.76e-5;
const X: f32 = 29.0;

/// Weightless grains far enough apart to be alone, all moving at `speed` along each axis.
fn alone(exact: bool, speed: f32) -> (GranularConfig, Vec<Particle>) {
    let mut cfg = GranularConfig::new([X - 0.12, 0.5, -0.12], [X + 0.12, 0.74, 0.12]);
    cfg.cell_size = 0.015;
    cfg.gravity = [0.0; 3];
    cfg.max_particles = 64;
    cfg.exact_places = exact;
    let at = |k: usize| 0.07 * k as f32 - 0.0683;
    let grains = (0..27)
        .map(|i| Particle {
            position: [X + at(i % 3), 0.62 + at(i / 3 % 3), at(i / 9)],
            velocity: [speed, -speed, 0.5 * speed],
            material: MaterialId(0),
            variation: 0,
            tag: i as u32,
            id: 0,
        })
        .collect();
    (cfg, grains)
}

/// Movement over what the speed gives in `time`, the least and the most of all grains, by axis.
fn share(from: &[Particle], to: &[[f32; 3]], time: f32) -> [[f64; 2]; 3] {
    std::array::from_fn(|a| {
        from.iter().zip(to).fold([f64::MAX, f64::MIN], |s, (p, q)| {
            let way = f64::from(q[a]) - f64::from(p.position[a]);
            let share = way / (f64::from(p.velocity[a]) * f64::from(time));
            [s[0].min(share), s[1].max(share)]
        })
    })
}

fn check(exact: bool, shares: [[f64; 2]; 3], name: &str) {
    println!("{name}, exact {exact}: least and most of the way by axis {shares:.4?}");
    if exact {
        for [least, most] in shares {
            assert!(least > 0.99 && most < 1.01, "{name}: {shares:?}");
        }
    } else {
        assert_eq!(shares[0], [0.0, 0.0], "{name}: rounding should stop it");
    }
}

#[test]
fn a_slow_grain_far_away_gets_there_on_the_processor() {
    let steps = 210_084;
    for exact in [false, true] {
        let (cfg, grains) = alone(exact, 3.0e-4);
        let mut sim = CpuGranular::new(cfg, GranularMaterial::dry_sand());
        for g in &grains {
            let mut grain = sim.grain_particle(&Grain {
                position: g.position.into(),
                stress: glam::Mat3::ZERO,
                volume_gain: 0.0,
                plastic: 0.0,
                material: 0,
                variation: 0,
                tag: g.tag,
                id: g.tag,
            });
            grain.v = g.velocity.into();
            sim.particles.push(grain);
        }
        for _ in 0..steps {
            sim.substep(STEP, 0.0);
        }
        let to: Vec<[f32; 3]> = sim.particles.iter().map(|p| p.x.to_array()).collect();
        let time = steps as f32 * STEP;
        check(exact, share(&grains, &to, time), "processor");
        let carried = sim.particles.iter().any(|p| p.carried != glam::Vec3::ZERO);
        assert_eq!(carried, exact);
    }
}

fn by_tag(world: &GranularWorld) -> Vec<[f32; 3]> {
    let mut all = world.read_particles().expect("particles");
    all.sort_by_key(|p| p.tag);
    all.iter().map(|p| p.position).collect()
}

fn world(exact: bool, speed: f32, sort_interval: u32) -> (GranularWorld, Vec<Particle>) {
    let engine = molla_granular::engine().expect("needs a GPU adapter");
    let (mut cfg, grains) = alone(exact, speed);
    cfg.sort_interval = sort_interval;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).expect("world");
    world.spawn_particles(&grains).expect("grains");
    (world, grains)
}

#[test]
#[ignore = "needs a GPU"]
fn a_slow_grain_far_away_gets_there_on_the_card() {
    let steps = 210_084;
    for exact in [false, true] {
        let (mut world, grains) = world(exact, 3.0e-4, 16);
        world.step_substeps(STEP, steps).expect("steps");
        let time = steps as f32 * STEP;
        check(exact, share(&grains, &by_tag(&world), time), "card");
    }
}

/// A sort at every step, and a state saved and brought into another world after every step, leave
/// each grain what it has still to make up for.
#[test]
#[ignore = "needs a GPU"]
fn sorting_and_saving_keep_what_was_rounded_away() {
    let steps = 1000u16;
    let speed = 5.0e-3;
    let time = f32::from(steps) * STEP;
    for exact in [false, true] {
        let (mut sorted, grains) = world(exact, speed, 1);
        sorted.step_substeps(STEP, u32::from(steps)).expect("steps");
        check(exact, share(&grains, &by_tag(&sorted), time), "sorted");

        let mut worlds = [world(exact, speed, 1).0, world(exact, speed, 1).0];
        for k in 0..usize::from(steps) {
            let from = &mut worlds[k % 2];
            from.step_substeps(STEP, 1).expect("step");
            let state = from.save().expect("save");
            worlds[(k + 1) % 2].restore(&state).expect("restore");
        }
        let last = by_tag(&worlds[usize::from(steps) % 2]);
        check(exact, share(&grains, &last, time), "saved");
        assert_eq!(last, by_tag(&sorted), "saved and restored");
    }
}
