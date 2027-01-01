//! Crumbled grains deep in a body keep a state that is a number, and the world says when one is not.

use glam::{Mat3, Vec3};
use molla_granular::cpu::CpuGranular;
use molla_granular::ground::{Grain, GrainHost};
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId, Particle,
};

const CELL: f32 = 0.015;
const STEP: f32 = 4e-5;
/// Ways of the grains past the middle between two nodes, in cells: the node they leave behind has
/// half the square of this as its weight.
const PAST: [f32; 4] = [3e-5, 1e-4, 1e-3, 1e-2];

fn config() -> GranularConfig {
    let mut cfg = GranularConfig::new([0.0; 3], [40.0 * CELL, 16.0 * CELL, 16.0 * CELL]);
    cfg.cell_size = CELL;
    cfg.max_particles = 1024;
    cfg
}

fn soil() -> GranularMaterial {
    GranularMaterial {
        density: 1700.0,
        youngs: 15e6,
        cohesion: 12e3,
        tensile_strength: 3.6e3,
        tear_strain: Some(1.0),
        loose_density: Some(0.78),
        ..GranularMaterial::dry_sand()
    }
}

/// A plate whose face lies between two planes of nodes, and crumbled grains within it that reach
/// only the nearer plane outside, each by another little weight. They lie in one block of nodes,
/// where the card sums in whole numbers, and have no node in common.
fn stuck() -> (Collider, Vec<Grain>) {
    let origin = Vec3::from(config().grid_origin());
    let face = origin.x + 10.3 * CELL;
    let half_extents = [3.0 * CELL, 8.0 * CELL, 8.0 * CELL];
    let middle = [face + half_extents[0], 8.0 * CELL, 8.0 * CELL];
    let plate = Collider::new(ColliderShape::Box { half_extents }, middle);
    let grains = PAST.iter().enumerate().map(|(n, past)| {
        let cells = Vec3::new(
            11.5 - past,
            8.2 + 3.0 * (n / 2) as f32,
            8.2 + 3.0 * (n % 2) as f32,
        );
        Grain {
            position: origin + cells * CELL,
            stress: Mat3::ZERO,
            volume_gain: 0.1,
            plastic: 1e3,
            material: 0,
            variation: 0,
            tag: n as u32,
            id: n as u32,
        }
    });
    (plate, grains.collect())
}

#[test]
fn the_processor_tells_no_density_from_a_node_at_the_rim() {
    let (plate, grains) = stuck();
    let mut sim = CpuGranular::new(config(), soil());
    sim.colliders = vec![plate];
    for g in &grains {
        let p = sim.grain_particle(g);
        sim.particles.push(p);
    }
    sim.substep(STEP, 0.0);
    let most = sim.particles.iter().map(|p| p.volume_correction);
    let most = most.fold(0.0, f32::max);
    println!("largest opening {most}");
    assert_eq!(sim.broken, 0);
    assert!(most < 1.0, "an opening of {most}");
}

fn world(grains: &[Grain]) -> GranularWorld {
    let engine = molla_granular::engine().expect("needs a GPU adapter");
    let mut world = GranularWorld::new(&engine, config(), soil()).expect("world");
    world.add(grains).expect("grains");
    world
}

#[test]
#[ignore = "needs a GPU"]
fn crumbled_grains_in_a_body_stay_where_they_are_on_the_card() {
    let (plate, grains) = stuck();
    let mut world = world(&grains);
    world.set_colliders(&[plate]).expect("plate");
    world.step_substeps(STEP, 3).expect("steps");
    for p in world.read_particles().expect("grains") {
        let from = grains[p.tag as usize].position;
        let way = from.distance(p.position.into());
        assert!(
            way < 1e-3,
            "grain {} went {way} m to {:?}",
            p.tag,
            p.position
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_grain_that_is_no_number_stops_the_world() {
    let (_, grains) = stuck();
    let mut world = world(&grains);
    let fast = Particle {
        position: [0.3, 0.1, 0.1],
        velocity: [f32::INFINITY, 0.0, 0.0],
        material: MaterialId(0),
        variation: 0,
        tag: 9,
        id: 0,
    };
    world.spawn_particles(&[fast]).expect("grain");
    let why = world.step_substeps(STEP, 1).expect_err("must stop");
    println!("{why}");
    let all = world.read_particles().expect("grains");
    assert_eq!(all.len(), grains.len() + 1);
    let shown = all.iter().filter(|p| !p.velocity[0].is_finite()).count();
    assert!(shown > 0, "the list hides the broken grain");
    assert!(why.to_string().contains("first one at [0.3000"), "{why}");
    assert!(world.step_substeps(STEP, 1).is_err(), "must stay stopped");
}
