//! Sand and water go on from their saved states. Their sums run in no fixed order on the GPU, so
//! the limits are set beforehand: the state comes back bit for bit, the next step differs by
//! rounding only, and after 0.2 s the mean motion agrees.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, MaterialId};
use molla_solvers::{SphConfig, SphSimulation, box_tank_walls};

/// Largest change of a grain's or particle's velocity by rounding in one step, m/s.
const ROUNDING: f32 = 2e-4;

fn engine() -> Engine {
    molla_granular::engine().expect("GPU adapter required")
}

fn farthest(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    assert_eq!(a.len(), b.len());
    let off =
        |(a, b): (&[f32; 3], &[f32; 3])| (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f32::max);
    a.iter().zip(b).map(off).fold(0.0, f32::max)
}

fn mean(of: &[[f32; 3]]) -> [f32; 3] {
    let sum = of.iter().fold([0.0f64; 3], |s, p| {
        std::array::from_fn(|k| s[k] + f64::from(p[k]))
    });
    sum.map(|s| (s / of.len() as f64) as f32)
}

/// A block of sand that falls apart, and an emitter pouring on it.
fn sand(engine: &Engine) -> GranularWorld {
    let mut config = GranularConfig::new([-0.12, 0.0, -0.03], [0.12, 0.2, 0.03]);
    config.cell_size = 0.006;
    config.floor_friction = 0.6;
    config.max_particles = 1 << 16;
    let mut world = GranularWorld::new(engine, config, GranularMaterial::dry_sand()).unwrap();
    world
        .spawn_box(
            [-0.03, 0.0, -0.03],
            [0.03, 0.1, 0.03],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    world.add_emitter(molla_granular::Emitter::new(
        [0.05, 0.18, 0.0],
        [0.0, -1.0, 0.0],
        0.01,
        0.5,
    ));
    world
}

/// Positions and velocities ordered by grain number.
fn grains(world: &GranularWorld) -> [Vec<[f32; 3]>; 2] {
    let mut all = world.read_particles().unwrap();
    all.sort_by_key(|p| p.id);
    [
        all.iter().map(|p| p.position).collect(),
        all.iter().map(|p| p.velocity).collect(),
    ]
}

#[test]
#[ignore = "needs a graphics card or a software driver"]
fn sand_goes_on_from_its_saved_state() {
    let engine = engine();
    let mut first = sand(&engine);
    first.step(0.12).unwrap();
    let saved = first.save().unwrap();
    let mut second = sand(&engine);
    second.restore(&saved).unwrap();
    assert!(
        second.save().unwrap() == saved,
        "the state changed on the way"
    );
    first.step(1e-4).unwrap();
    second.step(1e-4).unwrap();
    let (a, b) = (grains(&first), grains(&second));
    let step = farthest(&a[1], &b[1]);
    first.step(0.2).unwrap();
    second.step(0.2).unwrap();
    let (a, b) = (grains(&first), grains(&second));
    let place = farthest(&[mean(&a[0])], &[mean(&b[0])]);
    println!(
        "sand: {} grains, {step:.1e} m/s apart after a step, mean place {:.4} mm apart after 0.2 s",
        a[0].len(),
        1e3 * place
    );
    assert!(step < ROUNDING && place < 1e-4);
}

fn water(engine: &Engine) -> SphSimulation {
    let spacing = 0.012;
    let size = [0.36f32, 0.3, 0.12];
    let config = SphConfig {
        domain_min: [-2.0 * spacing; 3],
        domain_max: size.map(|s| s + 2.0 * spacing),
        ..SphConfig::water().with_spacing(spacing)
    };
    let mut fluid = Vec::new();
    for x in 0..12 {
        for y in 0..18 {
            for z in 0..10 {
                fluid.push([x, y, z].map(|i| (i as f32 + 0.5) * spacing));
            }
        }
    }
    let walls = box_tank_walls([0.0; 3], size, spacing);
    let mut sim = SphSimulation::new(engine, config).unwrap();
    sim.set_scene(engine.queue().unwrap(), &fluid, &walls)
        .unwrap();
    sim
}

#[test]
#[ignore = "needs a graphics card or a software driver"]
fn water_goes_on_from_its_saved_state() {
    let engine = engine();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let mut first = water(&engine);
    let dt = 1.0 / 1200.0;
    for _ in 0..180 {
        first.step(&engine, dt).unwrap();
    }
    let saved = first.save(&engine).unwrap();
    let mut second = water(&engine);
    second.restore(&engine, &saved).unwrap();
    assert!(
        second.save(&engine).unwrap() == saved,
        "the state changed on the way"
    );
    first.step(&engine, dt).unwrap();
    second.step(&engine, dt).unwrap();
    let speed = |sim: &mut SphSimulation| sim.read_velocities_with(device, queue).unwrap();
    let step = farthest(&speed(&mut first), &speed(&mut second));
    for _ in 0..240 {
        first.step(&engine, dt).unwrap();
        second.step(&engine, dt).unwrap();
    }
    let a = mean(&first.read_positions(&engine).unwrap());
    let b = mean(&second.read_positions(&engine).unwrap());
    let place = farthest(&[a], &[b]);
    println!(
        "water: {step:.1e} m/s apart after a step, mean place {:.4} mm apart after 0.2 s",
        1e3 * place
    );
    assert!(step < 1e-2 && place < 5e-4);
}
