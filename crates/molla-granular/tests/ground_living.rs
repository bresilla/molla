//! Tiles that turn into grains near a disturber and rest behind it, on the
//! host solver: nothing is lost, nothing creeps, and the same run repeats.
//!
//! Run with `make test-granular-ground`.

use glam::Vec3;
use molla_granular::cpu::CpuGranular;
use molla_granular::ground::{
    Disturber, GivenGround, GivenSurface, GrainHost, GroundLayer, Living, LivingConfig, TileKey,
};
use molla_granular::{GranularConfig, GranularMaterial, MaterialId};

const CELL: f32 = 0.02;
const DT: f32 = 4.0e-4;
const DEPTH: f32 = 0.12;

fn ground() -> LivingConfig {
    let given = GivenGround {
        surface: GivenSurface::Flat(0.0),
        layers: vec![GroundLayer {
            thickness: 0.05,
            material: MaterialId(0),
            tag: 3,
        }],
        spacing: 0.5 * CELL,
        columns: 12,
        grains: 12,
        seed: 1,
    };
    let mut c = LivingConfig::new(given, CELL);
    c.wake_margin = CELL;
    c.rest_margin = 0.0;
    c.look_ahead = 0.0;
    c.rest_time = 0.02;
    c
}

fn solver() -> CpuGranular {
    let mut cfg = GranularConfig::new([-0.96, -DEPTH - 0.1, -0.96], [0.96, 0.3, 0.96]);
    cfg.cell_size = CELL;
    CpuGranular::new(cfg, GranularMaterial::dry_sand())
}

/// Small box resting on the surface at `(x, z)`, moving along x at `speed`.
fn tool(x: f32, z: f32, speed: f32) -> Disturber {
    Disturber {
        min: [x - 0.02, 0.001, z - 0.02],
        max: [x + 0.02, 0.05, z + 0.02],
        velocity: [speed, 0.0, 0.0],
        load: 0.0,
        load_rate: 0.0,
    }
}

fn mean_height(living: &Living, key: TileKey, sim: &CpuGranular) -> f32 {
    let g = living.resting_grains(key, sim.materials());
    g.iter().map(|g| g.position.y).sum::<f32>() / g.len() as f32
}

#[test]
#[ignore = "runs in release"]
fn twenty_rests_and_wakes_lose_nothing_and_do_not_creep() {
    let mut config = ground();
    config.untouched = 0.0;
    let mut living = Living::new(config, &[GranularMaterial::dry_sand()]).unwrap();
    let mut sim = solver();
    let key = TileKey { z: 0, x: 0 };
    let per_tile = living.config().ground.grains_per_tile();
    let given = mean_height(&living, key, &sim);
    let mut heights = Vec::new();
    for round in 0..20 {
        living.wake(&mut sim, &[tool(0.06, 0.06, 0.0)]).unwrap();
        assert!(living.is_awake(key), "round {round}");
        let mut steps = 0;
        while living.awake().next().is_some() {
            sim.substep(DT, 0.0);
            living.rest(&mut sim, &[], DT).unwrap();
            living.wake(&mut sim, &[]).unwrap();
            steps += 1;
            assert!(steps < 5000, "round {round} does not come to rest");
        }
        assert!(sim.particles.is_empty());
        heights.push(mean_height(&living, key, &sim));
    }
    let kept: usize = living.store().iter().map(|(_, t)| t.len()).sum();
    let counts = living.counts();
    let mut ids: Vec<u32> = living
        .store()
        .iter()
        .flat_map(|(_, t)| t.grains().map(|g| g.id).collect::<Vec<_>>())
        .collect();
    ids.sort_unstable();
    ids.dedup();
    println!(
        "{counts:?}; mean height {:.5} cells above given after 1, {:.5} after 20 rounds",
        (heights[0] - given) / CELL,
        (heights[19] - given) / CELL
    );
    assert_eq!(counts.kept, 20 * living.store().iter().count() as u64);
    assert_eq!(kept, per_tile * living.store().iter().count());
    assert_eq!(ids.len(), kept);
    assert!((heights[0] - given).abs() < 0.02 * CELL);
    assert!((heights[19] - heights[0]).abs() < 0.02 * CELL);
}

#[test]
#[ignore = "runs in release"]
fn undisturbed_ground_leaves_no_trace() {
    let mut living = Living::new(ground(), &[GranularMaterial::dry_sand()]).unwrap();
    let mut sim = solver();
    for step in 0..2500 {
        let there = [tool(-0.6 + step as f32 * DT, 0.06, 1.0)];
        let near: &[Disturber] = if step < 1000 { &there } else { &[] };
        living.wake(&mut sim, near).unwrap();
        sim.substep(DT, 0.0);
        living.rest(&mut sim, near, DT).unwrap();
        if step > 1000 && living.awake().next().is_none() {
            break;
        }
    }
    println!("{:?}", living.counts());
    assert_eq!(living.awake().count(), 0);
    assert_eq!(living.counts().kept, 0);
    assert_eq!(living.store().bytes(), 0);
    assert!(living.counts().untouched >= 4);
}

#[test]
fn a_tool_that_speeds_up_or_turns_meets_only_grains() {
    let mut config = ground();
    config.wake_margin = 5.0 * CELL;
    let mut living = Living::new(config, &[GranularMaterial::dry_sand()]).unwrap();
    let mut sim = solver();
    let frame = 1.0 / 60.0;
    let (mut x, mut z) = (-0.6f32, 0.0f32);
    for step in 0..12 {
        let speed = if step < 4 { 0.0 } else { 5.0 };
        let turn = step >= 8;
        living.wake(&mut sim, &[tool(x, z, speed)]).unwrap();
        if turn {
            z += speed * frame;
        } else {
            x += speed * frame;
        }
        let mut now = tool(x, z, speed);
        now.min[1] = -0.05;
        living.rest(&mut sim, &[now], frame).unwrap();
    }
    assert_eq!(living.counts().missed, 0);
    let mut thrown = tool(0.6, -0.6, 0.0);
    thrown.min[1] = -0.05;
    living.rest(&mut sim, &[thrown], frame).unwrap();
    assert_eq!(living.counts().missed, 1);
}

#[test]
fn a_growing_load_wakes_the_ground_before_it_reaches_it() {
    let mut config = ground();
    config.look_ahead = 0.05;
    let mut living = Living::new(config, &[GranularMaterial::dry_sand()]).unwrap();
    let mut sim = solver();
    let mut plate = tool(0.06, 0.06, 0.0);
    let mut tiles = Vec::new();
    for step in 0..5 {
        plate.load = 100.0 * step as f32;
        plate.load_rate = 2000.0;
        living.wake(&mut sim, &[plate]).unwrap();
        tiles.push(living.awake().count());
        let next = Disturber {
            load: plate.load + 100.0,
            load_rate: 0.0,
            ..plate
        };
        let reach = living.margin(&next);
        assert!(living.margin(&plate) >= reach);
        let edge = plate.max[0] + reach;
        assert!(living.is_awake(TileKey::of(
            glam::Vec3::new(edge, 0.0, 0.06),
            living.config().ground.side()
        )));
    }
    assert!(tiles[4] > tiles[0], "{tiles:?}");
}

#[test]
fn a_full_store_keeps_the_grains_in_the_solver() {
    let mut config = ground();
    config.untouched = 0.0;
    config.memory_limit = 1000;
    let mut living = Living::new(config, &[GranularMaterial::dry_sand()]).unwrap();
    let mut sim = solver();
    living.wake(&mut sim, &[tool(0.06, 0.06, 0.0)]).unwrap();
    let n = sim.particles.len();
    for p in &mut sim.particles {
        p.x.y += 1e-4;
    }
    let mut failed = false;
    for _ in 0..200 {
        failed |= living.rest(&mut sim, &[], DT).is_err();
    }
    assert!(failed);
    assert_eq!(sim.particles.len(), n);
    assert_eq!(
        living.awake().count(),
        n / living.config().ground.grains_per_tile()
    );
}

#[test]
fn the_same_run_gives_the_same_tiles_and_grains() {
    let run = || {
        let mut living = Living::new(ground(), &[GranularMaterial::dry_sand()]).unwrap();
        let mut sim = solver();
        let mut order = Vec::new();
        for step in 0..12 {
            let d = tool(-0.3 + 0.05 * step as f32, 0.02, 1.0);
            living.wake(&mut sim, &[d]).unwrap();
            sim.substep(DT, 0.0);
            living.rest(&mut sim, &[d], DT).unwrap();
            order.push(living.awake().collect::<Vec<_>>());
        }
        let grains: Vec<_> = sim.particles.iter().map(|p| p.grain()).collect();
        (order, grains)
    };
    assert!(run() == run());
}

#[test]
#[ignore = "runs in release"]
fn one_awake_tile_stays_the_only_one_for_ten_seconds() {
    let mut living = Living::new(ground(), &[GranularMaterial::dry_sand()]).unwrap();
    let mut sim = solver();
    let hover = [tool(0.06, 0.06, 0.0)];
    let mut most = 0;
    for step in 0..(10.0 / DT) as u32 {
        living.wake(&mut sim, &hover).unwrap();
        sim.substep(DT, 0.0);
        living.rest(&mut sim, &hover, DT).unwrap();
        let awake = living.awake().count();
        assert!(awake <= 1, "{awake} tiles after {:.2} s", step as f32 * DT);
        most = most.max(awake);
    }
    let fastest = sim
        .particles
        .iter()
        .map(|p| p.v.length())
        .fold(0.0, f32::max);
    println!(
        "{:?}, fastest grain at the end {fastest:.1e} m/s",
        living.counts()
    );
    assert_eq!((most, living.counts().woken), (1, 1));
}

#[test]
fn grains_that_move_at_a_side_or_spill_over_it_wake_the_neighbour() {
    let own = TileKey { z: 0, x: 0 };
    let next = TileKey { z: 0, x: 1 };
    let start = || {
        let mut living = Living::new(ground(), &[GranularMaterial::dry_sand()]).unwrap();
        let mut sim = solver();
        living.wake(&mut sim, &[tool(0.06, 0.06, 0.0)]).unwrap();
        assert_eq!(living.awake().collect::<Vec<_>>(), [own]);
        (living, sim)
    };
    let after = |(mut living, mut sim): (Living, CpuGranular)| {
        living.rest(&mut sim, &[], DT).unwrap();
        living.wake(&mut sim, &[]).unwrap();
        living.awake().collect::<Vec<_>>()
    };
    let shove = |place: f32, speed: f32| {
        let (living, mut sim) = start();
        let hit = |x: Vec3| (x.x - place).abs() < 0.01 && (x.z - 0.06).abs() < 0.01;
        for p in sim.particles.iter_mut().filter(|p| hit(p.x)) {
            p.v.x = speed;
        }
        (living, sim)
    };
    assert_eq!(after(shove(0.11, 0.1)), [own, next]);
    assert_eq!(after(shove(0.11, 0.02)), [own]);
    assert_eq!(after(shove(0.06, 0.1)), [own]);
    let (living, mut sim) = start();
    sim.particles[0].x.x = 0.12 + CELL;
    assert_eq!(after((living, sim)), [own, next]);
}
