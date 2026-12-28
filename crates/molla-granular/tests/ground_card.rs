//! Living ground on the card: rest and waking keep every grain, a wheel leaves
//! the same rut as on ground that is grains throughout, and a larger world
//! costs nothing.
//!
//! Run with `make test-granular-ground-gpu`.

use molla_compute::Engine;
use molla_granular::ground::{GivenGround, GivenSurface, GroundLayer, LivingConfig, LivingGround};
use molla_granular::{BodyId, DrivenWheel, GranularConfig, GranularMaterial, MaterialId};

const CELL: f32 = 0.02;
const DEPTH: u32 = 20;
const FRAME: f32 = 1.0 / 60.0;
const RADIUS: f32 = 0.15;
const LOAD: f32 = 60.0;
const TRAVEL: f32 = 1.2;

fn engine() -> Engine {
    molla_granular::engine().expect("granular GPU tests need a GPU adapter")
}

fn ground(engine: &Engine, half: [f32; 2], seed: u32, always: bool) -> LivingGround {
    let bottom = -(DEPTH as f32) * 0.5 * CELL - 4.0 * CELL;
    let mut cfg = GranularConfig::new([-half[0], bottom, -half[1]], [half[0], 0.5, half[1]]);
    cfg.cell_size = CELL;
    cfg.max_particles = 1 << 20;
    let given = GivenGround {
        surface: GivenSurface::Flat(0.0),
        layers: vec![GroundLayer {
            thickness: 0.05,
            material: MaterialId(0),
            tag: 1,
        }],
        spacing: 0.5 * CELL,
        columns: 16,
        grains: DEPTH,
        seed,
    };
    let mut living = LivingConfig::new(given, CELL);
    living.wake_margin = 10.0 * CELL;
    if always {
        living.wake_margin = 25.0 * CELL;
        living.rest_time = f32::INFINITY;
    }
    LivingGround::new(engine, cfg, living, &[GranularMaterial::dry_sand()]).unwrap()
}

struct Track {
    sinkage: Vec<f32>,
    pull: Vec<f32>,
    /// Mean height of the top grains along the wheel's track, 4 cm steps.
    rut: Vec<f32>,
    most_awake: usize,
    peak_blocks: u32,
    substep_ms: f64,
}

/// Rolls a wheel along x and returns its loads and the rut.
fn roll(g: &mut LivingGround) -> Track {
    let wheel = DrivenWheel {
        radius: RADIUS,
        width: 0.12,
        load: LOAD,
        forward_speed: 1.0,
        slip: 0.2,
        friction: 0.6,
    };
    let gravity = g.world().config().gravity[1];
    let id: BodyId = g
        .world_mut()
        .add_body(wheel.body([-0.5 * TRAVEL, 0.0, 0.08], gravity))
        .unwrap();
    let frames = (TRAVEL / wheel.forward_speed / FRAME).round() as u32;
    let mut t = Track {
        sinkage: Vec::new(),
        pull: Vec::new(),
        rut: Vec::new(),
        most_awake: 0,
        peak_blocks: 0,
        substep_ms: 0.0,
    };
    let start = std::time::Instant::now();
    let mut substeps = 0;
    for _ in 0..frames {
        substeps += g.step(FRAME).unwrap();
        let w = g.world();
        let r = wheel.report(w.body(id).unwrap(), &w.body_load(id).unwrap(), 0.0);
        t.sinkage.push(r.sinkage);
        t.pull.push(r.drawbar_pull);
        t.most_awake = t.most_awake.max(g.living().awake().count());
        t.peak_blocks = t.peak_blocks.max(w.grid_usage().peak_blocks);
    }
    t.substep_ms = 1e3 * start.elapsed().as_secs_f64() / f64::from(substeps);
    let m = g.world().materials().to_vec();
    let mut all: Vec<[f32; 3]> = g
        .world()
        .read_grain_states()
        .unwrap()
        .iter()
        .map(|p| p.position.to_array())
        .collect();
    for (key, _) in g.living().store().iter() {
        let grains = g.living().resting_grains(key, &m);
        all.extend(grains.iter().map(|p| p.position.to_array()));
    }
    for i in 0..15 {
        let x = -0.4 + 0.04 * i as f32;
        let mut top: Vec<f32> = all
            .iter()
            .filter(|p| p[0] >= x && p[0] < x + 0.04 && (p[2] - 0.08).abs() < 0.03)
            .map(|p| p[1])
            .collect();
        top.sort_by(|a, b| b.total_cmp(a));
        let n = 24.min(top.len());
        t.rut.push(top[..n].iter().sum::<f32>() / n.max(1) as f32);
    }
    t
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0, f32::max)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wheel_leaves_the_same_rut_as_on_grains_alone() {
    let engine = engine();
    let half = [1.6, 0.96];
    let run = |seed, always| {
        let mut g = ground(&engine, half, seed, always);
        let t = roll(&mut g);
        println!(
            "seed {seed}, {}: sinkage {:.2} mm, pull {:.2} N, rut {:.2} mm, at most {} tiles awake, {:?}",
            if always { "all grains" } else { "living" },
            1e3 * mean(&t.sinkage[24..]),
            mean(&t.pull[24..]),
            -1e3 * mean(&t.rut),
            t.most_awake,
            g.living().counts()
        );
        (t, g.living().counts())
    };
    let full: Vec<Track> = (1..=5).map(|s| run(s, true).0).collect();
    let mut scatter = [0.0f32; 3];
    let apart = |a: &Track, b: &Track| {
        [
            (mean(&a.sinkage[24..]) - mean(&b.sinkage[24..])).abs(),
            (mean(&a.pull[24..]) - mean(&b.pull[24..])).abs(),
            worst(&a.rut, &b.rut),
        ]
    };
    for a in 0..5 {
        for b in 0..a {
            let d = apart(&full[a], &full[b]);
            scatter = std::array::from_fn(|i| scatter[i].max(d[i]));
        }
    }
    println!(
        "largest of ten pairs: sinkage {:.3} mm, pull {:.3} N, rut {:.3} mm",
        1e3 * scatter[0],
        scatter[1],
        1e3 * scatter[2]
    );
    let (living, counts) = run(1, false);
    let d = apart(&living, &full[0]);
    println!(
        "living against grains alone: sinkage {:.3} mm, pull {:.3} N, rut {:.3} mm",
        1e3 * d[0],
        d[1],
        1e3 * d[2]
    );
    assert!(counts.kept > 0 && counts.missed == 0, "{counts:?}");
    assert!(living.most_awake < full[0].most_awake / 2);
    for i in 0..3 {
        assert!(
            d[i] <= scatter[i],
            "measure {i}: {} against {}",
            d[i],
            scatter[i]
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn a_larger_world_costs_no_time_and_no_memory() {
    let engine = engine();
    let run = |half| {
        let mut g = ground(&engine, half, 1, false);
        let t = roll(&mut g);
        let u = g.world().grid_usage();
        println!(
            "world {:.1} x {:.1} m: {} tiles awake, {} blocks, {} grains, {:.2} MB on the card, {:.2} ms per substep",
            2.0 * half[0],
            2.0 * half[1],
            t.most_awake,
            t.peak_blocks,
            g.world().particle_count(),
            u.total_bytes() as f64 * 1e-6,
            t.substep_ms
        );
        (t.most_awake, t.peak_blocks, u.total_bytes())
    };
    let small = run([2.56, 1.28]);
    let large = run([5.12, 2.56]);
    let huge = run([20.48, 20.48]);
    assert_eq!(small, large);
    assert_eq!(small, huge);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn grains_leave_and_return_with_their_state() {
    use molla_granular::ground::{GrainHost, HeldGround, Owners, TileKey};
    let engine = engine();
    let mut g = ground(&engine, [1.28, 0.64], 1, false);
    let id = {
        let wheel = DrivenWheel {
            radius: RADIUS,
            width: 0.12,
            load: LOAD,
            forward_speed: 0.0,
            slip: 0.0,
            friction: 0.6,
        };
        g.world_mut()
            .add_body(wheel.body([0.08, 0.0, 0.08], -9.81))
            .unwrap()
    };
    for _ in 0..10 {
        g.step(FRAME).unwrap();
    }
    assert!(g.world().body_load(id).unwrap().force[1] > 0.0);
    let before = g.world().read_grain_states().unwrap();
    let awake: Vec<TileKey> = g.living().awake().collect();
    let owners = Owners {
        side: g.living().config().ground.side(),
        slack: 0.5 * CELL,
        awake: awake.clone(),
    };
    let half = &awake[..awake.len() / 2];
    let world = g.world_mut();
    assert_eq!(world.moving(), before.len());
    let lists = world.take(&owners, half).unwrap();
    assert_eq!(lists.len(), half.len());
    for (k, tile) in half.iter().zip(&lists) {
        assert!(tile.iter().all(|p| owners.owner(p.position) == *k));
    }
    let taken: Vec<_> = lists.into_iter().flatten().collect();
    assert_eq!(world.moving() + taken.len(), before.len());
    let left = world.read_grain_states().unwrap();
    assert!(!taken.is_empty() && !left.is_empty());
    assert_eq!(taken.len() + left.len(), before.len());
    let mut both: Vec<_> = taken.iter().chain(&left).copied().collect();
    both.sort_by_key(|p| p.id);
    assert!(both == before, "a grain changed on its way out");
    world.add(&taken).unwrap();
    let edge = world.read_grain_states().unwrap();
    assert!(edge == before, "a grain changed on its way back");
    let none = HeldGround::new([0.0; 2], CELL, [0, 0]);
    world.set_border(none.clone(), &taken[..100]).unwrap();
    assert_eq!(world.particle_count() as usize, before.len() + 100);
    assert_eq!(world.read_grain_states().unwrap().len(), before.len());
    world.set_border(none, &[]).unwrap();
    assert_eq!(world.particle_count() as usize, before.len());
}

/// Grains a few rounding steps around the sides of a tile leave with one tile
/// and are all handed over, whatever the processor makes of their places.
#[test]
#[ignore = "needs a GPU adapter"]
fn grains_on_the_side_of_a_tile_leave_with_one_tile() {
    use molla_granular::ground::{GrainHost, Owners, TileKey};
    let engine = engine();
    let wheel = DrivenWheel {
        radius: 0.3,
        width: 0.16,
        load: 300.0,
        forward_speed: 1.0,
        slip: 0.2,
        friction: 0.6,
    };
    let mut g = ground(&engine, [1.28, 0.64], 1, false);
    g.world_mut()
        .add_body(wheel.body([0.08, 0.0, 0.08], -9.81))
        .unwrap();
    g.wake().unwrap();
    let side = g.living().config().ground.side() as f32;
    let awake: Vec<TileKey> = g.living().awake().collect();
    let owners = Owners {
        side: g.living().config().ground.side(),
        slack: 0.5 * CELL,
        awake: awake.clone(),
    };
    let world = g.world_mut();
    let mut near = world.take(&owners, &awake).unwrap().concat();
    let ulp = f32::EPSILON * side;
    for (i, p) in near.iter_mut().enumerate() {
        let k = (i / 101 % 3) as f32 - 1.0;
        p.position.x = k * side + ((i % 101) as f32 - 50.0) * 0.5 * ulp;
        p.position.z = 0.5 * side;
    }
    world.add(&near).unwrap();
    let leaving: Vec<TileKey> = awake.iter().copied().step_by(2).collect();
    let lists = world.take(&owners, &leaving).unwrap();
    let pairs = || leaving.iter().zip(&lists);
    let other = pairs()
        .map(|(k, l)| l.iter().filter(|p| owners.owner(p.position) != *k).count())
        .sum::<usize>();
    let taken: usize = lists.iter().map(Vec::len).sum();
    println!(
        "{taken} of {} grains leave; the processor puts {other} of them in another tile",
        near.len()
    );
    assert!(taken > 0);
    assert_eq!(world.moving() + taken, near.len());
}
