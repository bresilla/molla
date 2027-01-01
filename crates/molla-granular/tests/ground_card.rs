//! Living ground on the card: rest and waking keep every grain, a wheel leaves
//! the same rut as on ground that is grains throughout, and a larger world
//! costs nothing.
//!
//! Run with `make test-granular-ground-gpu`.

use glam::{Quat, Vec3};
use molla_compute::Engine;
use molla_granular::ground::{
    GivenGround, GivenSurface, GroundCounts, GroundLayer, LivingConfig, LivingGround, TileKey,
};
use molla_granular::{
    Body, BodyId, Collider, ColliderShape, DrivenWheel, GranularConfig, GranularMaterial,
    MaterialId, SdfGrid, Variation,
};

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
    ground_of(engine, half, seed, always, GranularMaterial::dry_sand())
}

fn ground_of(
    engine: &Engine,
    half: [f32; 2],
    seed: u32,
    always: bool,
    material: GranularMaterial,
) -> LivingGround {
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
    LivingGround::new(engine, cfg, living, &[material]).unwrap()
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
    let varied = GranularMaterial {
        variation: Some(Variation::natural(6)),
        ..GranularMaterial::dry_sand()
    };
    let mut g = ground_of(&engine, [1.28, 0.64], 1, false, varied);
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
    assert!(before.iter().all(|p| p.variation != 0 && p.material == 0));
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

/// Distance to a wheel of `radius` and `width` with ten lugs 45 mm high, the
/// axle along z.
fn lugged(radius: f32, width: f32) -> SdfGrid {
    let (height, count) = (0.045, 10);
    let reach = [radius + 0.06, radius + 0.06, 0.5 * width + 0.06];
    let core = radius - height;
    let half = Vec3::new(height, 0.022, 0.5 * width);
    SdfGrid::from_fn(reach.map(|v| -v), reach, 0.015, |p| {
        let (out, side) = (p.x.hypot(p.y) - core, p.z.abs() - 0.5 * width);
        let body = out.max(0.0).hypot(side.max(0.0)) + out.max(side).min(0.0);
        (0..count)
            .map(|i| {
                let turn = std::f32::consts::TAU * i as f32 / count as f32;
                let q = (Quat::from_rotation_z(-turn) * p - Vec3::X * core).abs() - half;
                q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
            })
            .fold(body, f32::min)
    })
}

const FINE: f32 = 0.025;
const LUG_WHEEL: DrivenWheel = DrivenWheel {
    radius: 0.3,
    width: 0.24,
    load: 2500.0,
    forward_speed: 1.0,
    slip: 0.2,
    friction: 0.6,
};
const LUG_TRAVEL: f32 = 2.6;

/// Lugged wheel at the start of its way along x on 0.4 m of dry sand, which is
/// grains all around it for good unless it `rests`.
fn lugged_ground(engine: &Engine, rests: bool) -> (LivingGround, BodyId) {
    lugged_drive(engine, sandy(), LUG_TRAVEL, |c| {
        c.wake_margin = if rests { 10.0 * FINE } else { 1.0 };
        if !rests {
            c.rest_time = f32::INFINITY;
        }
    })
}

/// Soil and its depth in m.
type Bed = (GranularMaterial, f32);

fn sandy() -> Bed {
    (GranularMaterial::dry_sand(), 0.4)
}

/// Sticky soil that carries a tractor.
fn firm() -> Bed {
    let soil = GranularMaterial {
        density: 1700.0,
        youngs: 15e6,
        cohesion: 12e3,
        tensile_strength: 3.6e3,
        yield_surface: molla_granular::YieldSurface::MohrCoulomb,
        ..GranularMaterial::dry_sand()
    };
    (soil, 0.5)
}

/// The same for a way of `travel` metres on ground that rests as `set` says.
fn lugged_drive(
    engine: &Engine,
    (soil, depth): Bed,
    travel: f32,
    set: impl FnOnce(&mut LivingConfig),
) -> (LivingGround, BodyId) {
    let wheel = LUG_WHEEL;
    let mut cfg = GranularConfig::new(
        [-0.5 * travel - 2.5, -0.7, -1.6],
        [0.5 * travel + 2.5, 0.8, 1.6],
    );
    cfg.cell_size = FINE;
    cfg.max_particles = 1 << 22;
    let given = GivenGround {
        surface: GivenSurface::Flat(0.0),
        layers: vec![GroundLayer {
            thickness: depth,
            material: MaterialId(0),
            tag: 0,
        }],
        spacing: 0.5 * FINE,
        columns: 16,
        grains: (depth / (0.5 * FINE)).round() as u32,
        seed: 1,
    };
    let mut living = LivingConfig::new(given, FINE);
    set(&mut living);
    let mut g = LivingGround::new(engine, cfg, living, &[soil]).unwrap();
    let sdf = g
        .world_mut()
        .add_sdf(lugged(wheel.radius, wheel.width))
        .unwrap();
    let mut body = wheel.body([-0.5 * travel, 0.0, 0.0], -9.81);
    body.collider.shape = ColliderShape::Grid { sdf };
    body.collider.rotation = [0.0, 0.0, 0.0, 1.0];
    let id = g.world_mut().add_body(body).unwrap();
    (g, id)
}

/// Load of a lugged wheel frame by frame, and how far from its track and how
/// deep the ground moves for good, on ground that is grains throughout.
#[test]
#[ignore = "needs a GPU adapter"]
fn ground_a_lugged_wheel_moves_is_grains() {
    let engine = engine();
    let (wheel, travel) = (LUG_WHEEL, LUG_TRAVEL);
    let sand = GranularMaterial::dry_sand();
    let (mut g, id) = lugged_ground(&engine, false);
    let rule = g.living().config().clone();
    // grains of a slice across the track before the wheel reaches it
    let slice = |g: &LivingGround| {
        let all = g.world().read_grain_states().unwrap();
        let of = all.into_iter().filter(|p| p.position.x.abs() < 0.3);
        of.map(|p| (p.id, p))
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let frames = (travel / wheel.forward_speed / FRAME).round() as u32;
    let mut before = None;
    let mut loads = Vec::new();
    let mut sinkage = 0.0f32;
    for _ in 0..frames {
        g.step(FRAME).unwrap();
        let c = g.world().body(id).unwrap().collider;
        if before.is_none() && c.position[0] > -0.8 {
            before = Some(slice(&g));
        }
        loads.push(g.world().body_load(id).unwrap().force[1]);
        sinkage = sinkage.max(wheel.radius - c.position[1]);
    }
    println!(
        "lug loads N: {:?}",
        loads.iter().map(|l| l.round()).collect::<Vec<_>>()
    );
    println!("deepest {:.1} mm", 1e3 * sinkage);
    let before = before.unwrap();
    let after = slice(&g);
    // mean and largest way in cells and mean plastic strain, by distance and by depth
    let mut side = vec![[0.0f32; 4]; 14];
    let mut down = vec![[0.0f32; 4]; 8];
    for (id, p) in &before {
        let Some(q) = after.get(id) else {
            continue;
        };
        let way = (q.position - p.position).length() / FINE;
        let count = |bin: Option<&mut [f32; 4]>| {
            if let Some(b) = bin {
                *b = [b[0] + 1.0, b[1] + way, b[2].max(way), b[3] + q.plastic];
            }
        };
        count(side.get_mut((p.position.z.abs() / 0.1) as usize));
        if p.position.z.abs() < 0.12 {
            count(down.get_mut((-p.position.y / 0.05).max(0.0) as usize));
        }
    }
    let show = |name: &str, step: f32, bins: &[[f32; 4]]| {
        for (i, b) in bins.iter().enumerate().filter(|(_, b)| b[0] > 0.0) {
            println!(
                "{name} {:.2} m: way {:.4} cells on average, {:.3} at most, plastic strain {:.5}",
                step * (i as f32 + 0.5),
                b[1] / b[0],
                b[2],
                b[3] / b[0]
            );
        }
    };
    show("beside the track", 0.1, &side);
    show("below the track", 0.05, &down);
    // farthest strip whose ground moves by more than a fiftieth of a cell
    let moved = side
        .iter()
        .rposition(|b| b[0] > 0.0 && b[1] / b[0] > 0.02)
        .map_or(0.0, |i| 0.1 * (i + 1) as f32);
    let weight = 9.81 * sand.density;
    let reach = |load: f32| molla_granular::ground::load_radius(load, weight, 0.4, rule.load_share);
    let steady = &loads[30..];
    let peak = steady.iter().copied().fold(0.0, f32::max);
    let rise = |i: usize| steady[i] + 3.0 * (steady[i] - steady[i - 1]).max(0.0);
    let ahead = (1..steady.len()).map(rise).fold(0.0, f32::max);
    println!(
        "load {:.0} N on average, {peak:.0} N at most, {ahead:.0} N with the rise carried on; reach {:.2}, {:.2} and {:.2} m from the middle; ground moves out to {moved:.1} m",
        mean(steady),
        reach(mean(steady)),
        reach(peak),
        reach(ahead)
    );
    // one grain at a side is enough to wake a tile, so single grains count too
    let mut beyond: Vec<f32> = before
        .iter()
        .filter(|(_, p)| (reach(ahead)..1.1).contains(&p.position.z.abs()))
        .filter_map(|(id, p)| {
            after
                .get(id)
                .map(|q| q.position.distance(p.position) / FINE)
        })
        .collect();
    beyond.sort_by(f32::total_cmp);
    let over = beyond.iter().filter(|w| **w > rule.still).count();
    println!(
        "beyond the reach: {over} of {} grains move more than {} cells; 99.9 % within {:.4}, farthest {:.4}",
        beyond.len(),
        rule.still,
        beyond[(beyond.len() - 1) * 999 / 1000],
        beyond[beyond.len() - 1]
    );
    assert!(moved > 0.1);
    // ground beyond the reach would sleep, and sleeping ground wakes when a grain
    // at its side moves a tenth of a cell: less than that and nothing is missed
    let first = (reach(ahead) / 0.1).ceil() as usize;
    for b in side[first..].iter().filter(|b| b[0] > 0.0) {
        assert!(
            b[1] / b[0] < rule.still,
            "{} cells beyond the reach",
            b[1] / b[0]
        );
    }
}

/// Ground that came to rest behind a lugged wheel stays where it is when it
/// wakes again.
#[test]
#[ignore = "needs a GPU adapter"]
fn ground_at_rest_behind_a_lugged_wheel_wakes_without_a_kick() {
    let engine = engine();
    let (mut g, id) = lugged_ground(&engine, true);
    let speed = |v: [f32; 3]| Vec3::from(v).length();
    for _ in 0..(LUG_TRAVEL / LUG_WHEEL.forward_speed / FRAME).round() as u32 {
        g.step(FRAME).unwrap();
    }
    // rested ground wakes under a slab that does not touch it
    let body = g.world_mut().body_mut(id).unwrap();
    body.free_linear = [false; 3];
    body.collider.linear_velocity = [0.0; 3];
    body.collider.angular_velocity = [0.0; 3];
    let sand = [GranularMaterial::dry_sand()];
    let mut slept = std::collections::BTreeMap::new();
    let kept: Vec<TileKey> = g.living().store().iter().map(|(k, _)| k).collect();
    for k in kept {
        for p in g.living().resting_grains(k, &sand) {
            slept.insert(p.id, p.position);
        }
    }
    let slab = ColliderShape::Box {
        half_extents: [0.2, 0.02, 0.3],
    };
    g.world_mut()
        .set_colliders(&[Collider::new(slab, [-1.0, 0.09, 0.0])])
        .unwrap();
    let (mut top, mut woken) = (0.0f32, 0);
    for _ in 0..60 {
        g.step(FRAME).unwrap();
        let all = g.world().read_particles().unwrap();
        let near = all.iter().filter(|p| p.position[0] < -0.6);
        woken = near.clone().count();
        top = near.map(|p| speed(p.velocity)).fold(top, f32::max);
    }
    let mut ways: Vec<f32> = g
        .world()
        .read_grain_states()
        .unwrap()
        .iter()
        .filter(|p| p.position.x < -0.6)
        .filter_map(|p| slept.get(&p.id).map(|q| (p.position - *q).length() / FINE))
        .collect();
    ways.sort_by(f32::total_cmp);
    let share = |s: f32| ways[((ways.len() - 1) as f32 * s) as usize];
    println!(
        "{woken} grains woken again: {:.4} cells on average, 99 % within {:.4}, farthest {:.4}; fastest {:.1} mm/s",
        mean(&ways),
        share(0.99),
        share(1.0),
        1e3 * top
    );
    assert!(woken > 0);
    assert!(share(1.0) < 0.1, "{} cells", share(1.0));
}

/// Drives a lugged wheel eight metres. The tiles awake in the last two of them
/// are at most a quarter more than in the first two.
fn awake_does_not_grow_with_the_way(bed: Bed) {
    let engine = engine();
    let (mut g, id) = lugged_drive(&engine, bed, 8.0, |c| {
        c.wake_margin = 10.0 * FINE;
    });
    let side = g.living().config().ground.side() as f32;
    let mut awake = Vec::new();
    // farthest awake ground behind, ahead of and beside the middle of the wheel
    let mut reach: Vec<[f32; 3]> = Vec::new();
    let mut deepest = 0.0f32;
    for frame in 1..=(8.0 / LUG_WHEEL.forward_speed / FRAME) as u32 {
        g.step(FRAME).unwrap();
        let c = g.world().body(id).unwrap().collider.position;
        deepest = deepest.max(LUG_WHEEL.radius - c[1]);
        if frame % 30 == 0 {
            awake.push(g.living().awake().count());
            reach.push(g.living().awake().fold([0.0f32; 3], |m, k| {
                let (x, z) = (k.x as f32 * side, k.z as f32 * side);
                [
                    m[0].max(c[0] - x),
                    m[1].max(x + side - c[0]),
                    m[2].max((c[2] - z).max(z + side - c[2])),
                ]
            }));
        }
    }
    println!("tiles awake every 0.5 m: {awake:?}");
    println!("farthest behind, ahead and beside, m: {reach:.1?}");
    let x = g.world().body(id).unwrap().collider.position[0];
    // time since the middle of the wheel passed the nearest side of every tile
    let behind = |time: f32| {
        let far = time * LUG_WHEEL.forward_speed;
        let tiles = g.living().awake();
        tiles.filter(|k| x - (k.x + 1) as f32 * side >= far).count()
    };
    println!(
        "tiles awake at the end 0, 1, 2, 2.3, 3, 3.7, 4, 6 and 7.5 s or longer behind the wheel: {:?}",
        [0.0, 1.0, 2.0, 2.3, 3.0, 3.7, 4.0, 6.0, 7.5].map(behind)
    );
    println!(
        "wheel {:.0} mm deep at most; {:?}",
        1e3 * deepest,
        g.living().counts()
    );
    let sum = |v: &[usize]| v.iter().sum::<usize>() as f32;
    let (start, end) = (sum(&awake[..4]) / 4.0, sum(&awake[awake.len() - 4..]) / 4.0);
    assert!(end <= 1.25 * start, "{start} then {end} tiles awake");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn ground_awake_does_not_grow_with_the_way_on_firm_soil() {
    awake_does_not_grow_with_the_way(firm());
}

#[test]
#[ignore = "needs a GPU adapter"]
fn ground_awake_does_not_grow_with_the_way_on_dry_sand() {
    awake_does_not_grow_with_the_way(sandy());
}

/// On firm soil that rests behind it a lugged wheel pulls as hard and stands as
/// deep as on soil that is grains all around it for good.
#[test]
#[ignore = "needs a GPU adapter"]
fn firm_soil_at_rest_carries_a_lugged_wheel_like_grains() {
    let engine = engine();
    let run = |rests: bool| {
        let (mut g, id) = lugged_drive(&engine, firm(), 3.0, |c| {
            c.wake_margin = if rests { 10.0 * FINE } else { 1.0 };
            if !rests {
                c.rest_time = f32::INFINITY;
            }
        });
        let (mut pull, mut load, mut depth) = (Vec::new(), Vec::new(), Vec::new());
        // the first metre settles; the lugs strike a whole number of times after it
        for frame in 1..=(3.0 / LUG_WHEEL.forward_speed / FRAME) as u32 {
            g.step(FRAME).unwrap();
            if frame > 60 {
                let force = g.world().body_load(id).unwrap().force;
                pull.push(force[0]);
                load.push(force[1]);
                depth.push(LUG_WHEEL.radius - g.world().body(id).unwrap().collider.position[1]);
            }
        }
        let (n, half) = (g.living().counts(), depth.len() / 2);
        println!(
            "rests {rests}: pull {:.1} N, load {:.1} N, {:.2} mm deep, halves {:.2} and {:.2}; {n:?}",
            mean(&pull),
            mean(&load),
            1e3 * mean(&depth),
            1e3 * mean(&depth[..half]),
            1e3 * mean(&depth[half..])
        );
        (mean(&pull), mean(&depth), n.kept)
    };
    let (grains, rests) = (run(false), run(true));
    assert!(rests.2 > 0);
    assert!((rests.0 / grains.0 - 1.0).abs() < 0.02);
    assert!((rests.1 - grains.1).abs() < 2e-3);
}

/// How the surface of some tiles changes in the two seconds after they are first
/// looked at, measured in two ways from the same grains.
struct Surfaces {
    side: f32,
    tiles: std::collections::BTreeMap<molla_granular::ground::TileKey, Surface>,
}

/// Highest grain of every column one grain wide.
type Tops = std::collections::HashMap<(i32, i32), (u32, Vec3)>;
type Places = std::collections::HashMap<u32, Vec3>;

struct Surface {
    since: u32,
    tops: [Tops; 3],
    /// Places of the first top grains added up from 0, 1 and 2 s on, their
    /// number, and their lowest and highest in the first of these times.
    sums: [std::collections::HashMap<u32, (Vec3, f32)>; 3],
    swing: std::collections::HashMap<u32, (Vec3, Vec3)>,
}

/// Change of a surface, mm.
#[derive(Debug)]
struct Change {
    height: f32,
    height_99: f32,
    way: f32,
    /// Share of the grains that went more than 5 mm, and the farthest.
    far: f32,
    most: f32,
}

impl Change {
    fn of(mut heights: Vec<f32>, mut ways: Vec<f32>) -> Self {
        heights.sort_by(f32::total_cmp);
        ways.sort_by(f32::total_cmp);
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        Self {
            height: mean(&heights),
            height_99: heights[(heights.len() - 1) * 99 / 100],
            way: mean(&ways),
            far: ways.iter().filter(|w| **w > 5.0).count() as f32 / ways.len() as f32,
            most: ways[ways.len() - 1],
        }
    }

    fn is_small(&self) -> bool {
        self.height < 1.0
            && self.height_99 < 5.0
            && self.way < 1.0
            && self.far <= 0.01
            && self.most < 50.0
    }
}

impl Surfaces {
    /// Frames over which places are averaged: two lugs of the wheel pass.
    const MEAN: u32 = 20;

    fn new(side: f32) -> Self {
        Self {
            side,
            tiles: Default::default(),
        }
    }

    fn cell(v: f32, size: f32) -> i32 {
        (v / size).floor() as i32
    }

    fn look(
        &mut self,
        frame: u32,
        places: &Places,
        fresh: impl IntoIterator<Item = molla_granular::ground::TileKey>,
    ) {
        for k in fresh {
            self.tiles.entry(k).or_insert_with(|| Surface {
                since: frame,
                tops: Default::default(),
                sums: Default::default(),
                swing: Default::default(),
            });
        }
        for (n, later) in [0, 60, 120].into_iter().enumerate() {
            let side = self.side;
            let due = self.tiles.values().any(|t| t.since + later == frame);
            for (id, p) in places.iter().filter(|_| due) {
                let key = molla_granular::ground::TileKey {
                    z: Self::cell(p.z, side),
                    x: Self::cell(p.x, side),
                };
                let Some(t) = self.tiles.get_mut(&key) else {
                    continue;
                };
                if t.since + later == frame {
                    let at = (Self::cell(p.z, 0.5 * FINE), Self::cell(p.x, 0.5 * FINE));
                    let top = t.tops[n].entry(at).or_insert((*id, *p));
                    if p.y > top.1.y {
                        *top = (*id, *p);
                    }
                }
            }
            for t in self.tiles.values_mut() {
                if !(t.since + later..t.since + later + Self::MEAN).contains(&frame) {
                    continue;
                }
                for (id, _) in t.tops[0].values() {
                    let Some(p) = places.get(id) else { continue };
                    let sum = t.sums[n].entry(*id).or_default();
                    *sum = (sum.0 + *p, sum.1 + 1.0);
                    if n == 0 {
                        let s = t.swing.entry(*id).or_insert((*p, *p));
                        *s = (s.0.min(*p), s.1.max(*p));
                    }
                }
            }
        }
    }

    /// Change after 1 s and 2 s: by the highest grain of each column at one
    /// moment, and by the same grains at their mean places.
    fn tell(&self, name: &str) -> Vec<[Change; 2]> {
        let square = |at: &(i32, i32)| (at.0.div_euclid(4), at.1.div_euclid(4));
        type Squares = std::collections::HashMap<(i32, i32), (f32, f32)>;
        let add = |s: &mut Squares, at: &(i32, i32), v: f32| {
            let s = s.entry(square(at)).or_default();
            *s = (s.0 + v, s.1 + 1.0);
        };
        let mut swing: Vec<f32> = self
            .tiles
            .values()
            .flat_map(|t| {
                t.swing
                    .values()
                    .map(|(lo, hi)| 500.0 * (*hi - *lo).length())
            })
            .collect();
        swing.sort_by(f32::total_cmp);
        println!(
            "{name}: {} tiles; grains swing by {:.3} mm on average, 99 % by less than {:.3}",
            self.tiles.len(),
            swing.iter().sum::<f32>() / swing.len() as f32,
            swing[(swing.len() - 1) * 99 / 100]
        );
        let mut out = Vec::new();
        for n in 1..3 {
            let mut found: [(Vec<f32>, Vec<f32>); 2] = Default::default();
            for t in self.tiles.values().filter(|t| !t.tops[n].is_empty()) {
                let mut squares: [Squares; 2] = Default::default();
                let now: Places = t.tops[n].values().copied().collect();
                for (at, (id, p)) in &t.tops[0] {
                    if let Some((_, q)) = t.tops[n].get(at) {
                        add(&mut squares[0], at, 1e3 * (q.y - p.y));
                    }
                    if let Some(q) = now.get(id) {
                        found[0].1.push(1e3 * q.distance(*p));
                    }
                    let full = |m: &&(Vec3, f32)| m.1 == Self::MEAN as f32;
                    let (a, b) = (t.sums[0].get(id), t.sums[n].get(id));
                    if let (Some(a), Some(b)) = (a.filter(full), b.filter(full)) {
                        let way = 1e3 * (b.0 - a.0) / Self::MEAN as f32;
                        add(&mut squares[1], at, way.y);
                        found[1].1.push(way.length());
                    }
                }
                for (f, s) in found.iter_mut().zip(squares) {
                    f.0.extend(s.values().map(|s| (s.0 / s.1).abs()));
                }
            }
            let both = found.map(|(h, w)| Change::of(h, w));
            for (how, c) in ["highest grain, one moment", "same grains, mean places  "]
                .iter()
                .zip(&both)
            {
                println!(
                    "  {n} s, {how}: height {:.3} mm, 99 % {:.3}; way {:.3} mm, {:.2} % above 5 mm, most {:.1}: {}",
                    c.height,
                    c.height_99,
                    c.way,
                    100.0 * c.far,
                    c.most,
                    if c.is_small() { "within" } else { "OVER" }
                );
            }
            out.push(both);
        }
        out
    }
}

/// Ground at rest with no wheel, and the same grains moved as given: the measure
/// must see creep, and nothing where nothing moves.
#[test]
#[ignore = "needs a GPU adapter"]
fn the_measure_of_a_surface_sees_creep_and_only_creep() {
    let engine = engine();
    // once awake, the ground stays so
    let (mut g, id) = lugged_drive(&engine, sandy(), 1.0, |c| {
        c.rest_margin = 12.0;
        c.rest_time = f32::INFINITY;
    });
    // near enough to wake the ground, too high to touch it
    g.world_mut().body_mut(id).unwrap().collider.position[1] = LUG_WHEEL.radius + 0.06;
    let body = g.world_mut().body_mut(id).unwrap();
    (body.free_linear, body.free_angular) = ([false; 3], [false; 3]);
    body.collider.linear_velocity = [0.0; 3];
    let side = g.living().config().ground.side() as f32;
    let tiles = || (-3..3).flat_map(|z| (-3..3).map(move |x| TileKey { z, x }));
    let lug = std::f32::consts::TAU / 10.0;
    type Move = Box<dyn Fn(f32) -> Vec3>;
    let cases: [(&str, bool, Move); 6] = [
        ("at rest", true, Box::new(|_| Vec3::ZERO)),
        (
            "creeps 2 mm/s sideways",
            false,
            Box::new(|t| Vec3::X * 0.002 * t),
        ),
        ("sinks 2 mm/s", false, Box::new(|t| Vec3::NEG_Y * 0.002 * t)),
        (
            "creeps 2 mm/s down a slope",
            false,
            Box::new(|t| Vec3::new(0.0016, -0.0012, 0.0) * t),
        ),
        (
            "moved 1.28 mm sideways once",
            false,
            Box::new(|t| Vec3::X * 0.00128 * t.min(1.0)),
        ),
        (
            "swings by 0.7 mm in time with the lugs",
            true,
            Box::new(move |t| Vec3::X * 0.0007 * (t * 60.0 * lug + 1.0).sin()),
        ),
    ];
    let mut found: Vec<Surfaces> = cases.iter().map(|_| Surfaces::new(side)).collect();
    // the first step wakes the ground
    g.step(FRAME).unwrap();
    for frame in 0..=140 {
        if frame > 0 {
            g.step(FRAME).unwrap();
        }
        let mut all = g.world().read_particles().unwrap();
        // the surface of the tiles that are looked at
        all.retain(|p| {
            let [x, y, z] = p.position;
            x.abs().max(z.abs()) < 3.0 * side + 0.05 && y > -0.05
        });
        assert!(all.len() > 1000, "only {} grains are looked at", all.len());
        for (s, (_, _, way)) in found.iter_mut().zip(&cases) {
            let by = way(frame as f32 * FRAME);
            let places = all.iter().map(|p| (p.id, Vec3::from(p.position) + by));
            s.look(frame, &places.collect(), tiles().filter(|_| frame == 0));
        }
    }
    let mut wrong = Vec::new();
    for (s, (name, small, _)) in found.iter().zip(&cases) {
        let last = s.tell(name).pop().unwrap();
        if last[1].is_small() != *small {
            wrong.push(*name);
        }
    }
    assert!(wrong.is_empty(), "misjudged: {wrong:?}");
}

/// Tiles behind a lugged wheel that count as quiet but are kept as grains: how
/// far the grains at their surface still go in the next two seconds is what is
/// cut off when they rest.
#[test]
#[ignore = "needs a GPU adapter"]
fn quiet_dry_sand_hardly_moves_any_more() {
    let engine = engine();
    let (mut g, id) = lugged_drive(&engine, sandy(), 7.0, |c| {
        c.wake_margin = 10.0 * FINE;
        c.rest_margin = 12.0;
    });
    let side = g.living().config().ground.side() as f32;
    let mut found = Surfaces::new(side);
    for frame in 1..=(7.0 / LUG_WHEEL.forward_speed / FRAME) as u32 {
        g.step(FRAME).unwrap();
        let x = g.world().body(id).unwrap().collider.position[0];
        let mut all = g.world().read_particles().unwrap();
        // the surface of the tiles in the middle, behind the wheel
        all.retain(|p| {
            let [px, y, z] = p.position;
            z.abs() < side + 0.05 && y > -0.2 && px < x - 0.4
        });
        let fresh: Vec<_> = g
            .living()
            .awake()
            .filter(|k| {
                let passed = (k.x + 1) as f32 * side < x - 0.6 && k.x as f32 * side > -3.1;
                let settled = g.living().unrest(*k).is_some_and(|u| u.settled);
                passed && settled && (k.z == 0 || k.z == -1)
            })
            .collect();
        let places = all.iter().map(|p| (p.id, p.position.into())).collect();
        found.look(frame, &places, fresh);
    }
    let changes = found.tell("rut of a lugged wheel");
    assert!(changes.iter().all(|c| c[1].is_small()), "{changes:?}");
}

/// What a hill did: way of the grains at its surface, when all of it rested, and
/// the fastest that a tile moved, as a whole or at its top, when it came to rest.
struct Slide {
    way: f32,
    rested: Option<f32>,
    fastest: f32,
    /// Tiles that found no room in the solver.
    refused: u64,
}

/// Sand whose slopes give way at a known angle, and that angle in degrees.
fn known_sand() -> (GranularMaterial, f32) {
    let sand = GranularMaterial {
        yield_surface: molla_granular::YieldSurface::MohrCoulomb,
        ..GranularMaterial::dry_sand()
    };
    let holds = sand.friction_angle.to_radians().sin().atan().to_degrees();
    (sand, holds)
}

/// A round hill of `sand` with sides of `degrees`, let go for `time`.
fn hill(engine: &Engine, sand: GranularMaterial, degrees: f32, rests: bool, time: f32) -> Slide {
    use molla_granular::GranularWorld;
    use molla_granular::ground::{Disturber, Living, TileKey};
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    let slope = f64::from(degrees.to_radians().tan());
    let (step, n, high) = (0.02, 241, 0.6);
    let half = 0.5 * (n - 1) as f64 * step;
    let place = |i: usize| i as f64 * step - half;
    let height = |i: usize, k: usize| (high - slope * place(i).hypot(place(k))).max(0.0) as f32;
    let given = GivenGround {
        surface: GivenSurface::Heights {
            origin: [-half; 2],
            spacing: step,
            size: [n; 2],
            heights: (0..n)
                .flat_map(|k| (0..n).map(move |i| height(i, k)))
                .collect(),
        },
        layers: vec![GroundLayer {
            thickness: 0.3,
            material: MaterialId(0),
            tag: 0,
        }],
        spacing: 0.5 * FINE,
        columns: 16,
        grains: 24,
        seed: 1,
    };
    let mut config = LivingConfig::new(given, FINE);
    if !rests {
        config.rest_time = f32::INFINITY;
    }
    let side = config.ground.side() as f32;
    let mut cfg = GranularConfig::new([-2.2, -0.5, -2.2], [2.2, 1.0, 2.2]);
    cfg.cell_size = FINE;
    cfg.max_particles = 3_200_000;
    let mut living = Living::new(config, &[sand]).unwrap();
    let mut world = GranularWorld::new(engine, cfg, sand).unwrap();
    let radius = (high / slope) as f32 + 0.2;
    let all = [Disturber {
        min: [-radius, -0.3, -radius],
        max: [radius, 1.0, radius],
        velocity: [0.0; 3],
        load: 0.0,
        load_rate: 0.0,
    }];
    living.wake(&mut world, &all).unwrap();
    let places = |world: &GranularWorld| -> HashMap<u32, Vec3> {
        let all = world.read_particles().unwrap();
        all.iter().map(|p| (p.id, p.position.into())).collect()
    };
    let start = places(&world);
    // grains in the top two cells of the sides, away from the tip and the foot
    let foot = (high / slope) as f32;
    let seen = |p: &Vec3| {
        let r = p.x.hypot(p.z);
        let top = high as f32 - slope as f32 * r;
        (0.2 * foot..0.8 * foot).contains(&r) && p.y > top - 2.0 * FINE
    };
    let key = |p: &Vec3| TileKey {
        z: (p.z / side).floor() as i32,
        x: (p.x / side).floor() as i32,
    };
    let cell = |v: f32| (v / FINE).floor() as i32;
    // places by the number of the grain
    let compact = |of: &HashMap<u32, Vec3>| -> Vec<Vec3> {
        let most = of.keys().max().map_or(0, |id| *id as usize + 1);
        let mut out = vec![Vec3::NAN; most];
        of.iter().for_each(|(id, p)| out[*id as usize] = *p);
        out
    };
    let mut past = std::collections::VecDeque::from([compact(&start)]);
    let mut last: BTreeMap<u32, Vec3> = BTreeMap::new();
    let (mut rested, mut fastest, mut fastest_long) = (None, 0.0f32, 0.0f32);
    let window = 15;
    for frame in 1..=(time / FRAME).round() as usize {
        living.wake(&mut world, &[]).unwrap();
        world.step(FRAME).unwrap();
        let now = places(&world);
        let before: BTreeSet<TileKey> = living.awake().collect();
        living.rest(&mut world, &[], FRAME).unwrap();
        let slept: BTreeSet<TileKey> = before
            .iter()
            .filter(|k| !living.is_awake(**k))
            .copied()
            .collect();
        if !slept.is_empty() {
            let mut tops: HashMap<(i32, i32), f32> = HashMap::new();
            for p in now.values().filter(|p| slept.contains(&key(p))) {
                let top = tops.entry((cell(p.x), cell(p.z))).or_insert(p.y);
                *top = top.max(p.y);
            }
            let mut ways: BTreeMap<(TileKey, bool), (Vec3, f32)> = BTreeMap::new();
            let mut whole: BTreeMap<(TileKey, bool), Vec3> = BTreeMap::new();
            for (id, p) in now.iter().filter(|(_, p)| slept.contains(&key(p))) {
                last.insert(*id, *p);
                // mean places over two times that follow each other, so that neither
                // swinging nor what happened long before counts
                let mean = |of: std::ops::Range<usize>| -> Option<Vec3> {
                    let n = of.len() as f32;
                    let sum: Vec3 = of
                        .map(|k| past[k].get(*id as usize))
                        .sum::<Option<Vec3>>()?;
                    (!sum.is_nan()).then_some(sum / n)
                };
                if past.len() < window {
                    continue;
                }
                let (Some(q), Some(late)) = (mean(5..10), mean(10..15)) else {
                    continue;
                };
                let top = tops[&(cell(p.x), cell(p.z))] - p.y < 2.0 * FINE;
                for upper in [Some(false), top.then_some(true)].into_iter().flatten() {
                    let sum = ways.entry((key(p), upper)).or_default();
                    *sum = (sum.0 + (late - q) / FINE, sum.1 + 1.0);
                    let long = whole.entry((key(p), upper)).or_default();
                    *long += (*p - past[0][*id as usize]) / FINE;
                }
            }
            for (at, (sum, n)) in ways.iter().filter(|(_, w)| w.1 > 50.0) {
                let long = whole[at].length() / n / (window as f32 * FRAME);
                fastest_long = fastest_long.max(long);
                let speed = sum.length() / n / (5.0 * FRAME);
                fastest = fastest.max(speed);
            }
        }
        if living.awake().next().is_none() {
            rested = Some(frame as f32 * FRAME);
            break;
        }
        past.push_back(compact(&now));
        if past.len() > window {
            past.pop_front();
        }
    }
    let end = places(&world);
    let ways: Vec<f32> = start
        .iter()
        .filter(|(_, p)| seen(p))
        .filter_map(|(id, p)| Some(end.get(id).or(last.get(id))?.distance(*p) / FINE))
        .collect();
    let slide = Slide {
        way: ways.iter().sum::<f32>() / ways.len() as f32,
        rested,
        fastest,
        refused: living.counts().refused,
    };
    println!(
        "{degrees:.1} degrees, rests {rests}: {} surface grains moved {:.3} cells on average, all at rest after {:?} s, {} tiles awake; fastest tile as it came to rest {:.4} cells/s, over the last quarter second {fastest_long:.4}; {:?}",
        ways.len(),
        slide.way,
        slide.rested,
        living.awake().count(),
        slide.fastest,
        living.counts()
    );
    slide
}

/// Sides that must slide for long do so as far as without resting, and none of
/// their tiles rests while it still moves.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_long_slide_is_not_cut_short() {
    let engine = engine();
    let (sand, holds) = known_sand();
    println!("gives way at {holds:.1} degrees");
    let full = hill(&engine, sand, holds + 7.0, false, 2.0);
    let rests = hill(&engine, sand, holds + 7.0, true, 2.0);
    assert!(full.way > 5.0, "slides only {} cells", full.way);
    assert!((rests.way / full.way - 1.0).abs() < 0.05);
    assert!(rests.fastest <= 0.02, "{} cells/s", rests.fastest);
}

/// Sides flatter than the sand holds come to rest all over.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_flat_enough_hill_rests() {
    let (sand, holds) = known_sand();
    let hill = hill(&engine(), sand, holds - 3.0, true, 2.0);
    assert!(hill.rested.is_some() && hill.way < 0.5);
    assert!(hill.fastest <= 0.02, "{} cells/s", hill.fastest);
    assert_eq!(hill.refused, 0, "tiles without room");
}

/// A ridge of sand 24 cm high, `degrees` steep, woken and left to itself.
struct Ridge {
    ground: LivingGround,
    sand: GranularMaterial,
    cell: f32,
}

impl Ridge {
    /// `columns` grains along the side of a tile, on `under` m of flat ground.
    fn new(
        sand: GranularMaterial,
        cell: f32,
        (columns, under): (u32, f32),
        degrees: f64,
        seed: u32,
        rests: bool,
    ) -> Self {
        let (grid, n) = (0.025, 161);
        let tan = degrees.to_radians().tan();
        // it runs along z and ends in half cones, so that the slide ends too
        let at = |i: usize| (i as f64 - 80.0) * grid;
        let height =
            |x: f64, z: f64| (0.24 - tan * x.hypot((z.abs() - 0.4).max(0.0))).max(0.0) as f32;
        let given = GivenGround {
            surface: GivenSurface::Heights {
                origin: [-80.0 * grid; 2],
                spacing: grid,
                size: [n; 2],
                heights: (0..n)
                    .flat_map(|k| (0..n).map(move |i| height(at(i), at(k))))
                    .collect(),
            },
            layers: vec![GroundLayer {
                thickness: 0.4,
                material: MaterialId(0),
                tag: 0,
            }],
            spacing: 0.5 * cell,
            columns,
            grains: (under / (0.5 * cell)).round() as u32,
            seed,
        };
        let mut cfg = GranularConfig::new([-2.0, -0.6, -2.0], [2.0, 0.8, 2.0]);
        cfg.cell_size = cell;
        cfg.max_particles = if cell < FINE { 5_000_000 } else { 1 << 21 };
        let mut living = LivingConfig::new(given, cell);
        living.wake_margin = 0.3;
        if !rests {
            living.rest_time = f32::INFINITY;
        }
        let mut ground = LivingGround::new(&engine(), cfg, living, &[sand]).unwrap();
        // a thin plate just above the ridge wakes it and is taken away
        let plate = ColliderShape::Box {
            half_extents: [0.3, 0.01, 0.5],
        };
        ground
            .world_mut()
            .set_colliders(&[Collider::new(plate, [0.0, 0.3, 0.0])])
            .unwrap();
        ground.step(FRAME).unwrap();
        ground.world_mut().set_colliders(&[]).unwrap();
        Self { ground, sand, cell }
    }

    fn run(&mut self, seconds: f32) {
        for _ in 0..(seconds / FRAME).round() as u32 {
            self.ground.step(FRAME).unwrap();
        }
    }

    /// All grains, moving and at rest.
    fn grains(&self) -> Vec<Vec3> {
        let mut all = self.ground.world().read_grain_states().unwrap();
        let living = self.ground.living();
        for (k, _) in living.store().iter() {
            all.extend(living.resting_grains(k, &[self.sand]));
        }
        all.iter().map(|g| g.position).collect()
    }

    /// Mean height of the grains in strips one cell wide across the ridge, m.
    fn shape(&self) -> [f32; 32] {
        let mut strips = [(0.0f32, 0.0f32); 32];
        for p in self.grains().iter().filter(|p| p.z.abs() < 0.2) {
            let i = (p.x / self.cell + 16.0).floor();
            if (0.0..32.0).contains(&i) {
                strips[i as usize].0 += p.y;
                strips[i as usize].1 += 1.0;
            }
        }
        strips.map(|(y, n)| y / n)
    }

    /// Tiles awake that do not rest, with the slope of the plane through their surface, degrees.
    fn restless(&self) -> Vec<(TileKey, f32)> {
        let living = self.ground.living();
        let mut tops = std::collections::BTreeMap::<(i32, i32), Vec<f32>>::new();
        for p in self.grains() {
            let at = [p.x, p.z].map(|v| (v / self.cell).floor() as i32);
            tops.entry((at[0], at[1])).or_default().push(p.y);
        }
        // the four highest grains of every column one cell wide
        for y in tops.values_mut() {
            y.sort_by(|a, b| b.total_cmp(a));
            y.truncate(4);
        }
        let cells = (living.config().ground.side() as f32 / self.cell).round() as i32;
        let middle = 0.5 * (cells - 1) as f32;
        let steep = |k: TileKey| {
            let (mut lean, mut n) = (Vec3::ZERO, 0.0);
            for (i, j) in (0..cells).flat_map(|j| (0..cells).map(move |i| (i, j))) {
                let y = mean(&tops[&(k.x * cells + i, k.z * cells + j)]);
                lean += y * Vec3::new(i as f32 - middle, 0.0, j as f32 - middle);
                n += (i as f32 - middle).powi(2);
            }
            (lean.length() / (n * self.cell)).atan().to_degrees()
        };
        let restless = |k: &TileKey| living.unrest(*k).is_some_and(|u| !u.settled);
        living
            .awake()
            .filter(restless)
            .map(|k| (k, steep(k)))
            .collect()
    }
}

/// Resting stops no slide halfway: after 40 s the ridge has the shape it has without resting, and
/// every tile that still does not rest is steeper than its sand can hold. Whether all of it comes to
/// rest is not asked: in cells of 2.5 cm that takes longer than anyone would wait.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_steep_heap_ends_as_without_resting() {
    let sand = GranularMaterial::dry_sand();
    for (degrees, seed) in [(50.2, 1), (42.0, 7)] {
        let [free, rests] = [false, true].map(|rests| {
            let mut ridge = Ridge::new(sand, FINE, (16, 0.3), degrees, seed, rests);
            ridge.run(40.0);
            ridge
        });
        let far = free
            .shape()
            .into_iter()
            .zip(rests.shape())
            .map(|(a, b)| (a - b).abs());
        let far = far.fold(0.0, f32::max) / FINE;
        let restless = rests.restless();
        let steep: Vec<f32> = restless.iter().map(|(_, s)| *s).collect();
        let (awake, all) = (
            rests.ground.living().awake().count(),
            free.ground.living().awake().count(),
        );
        println!(
            "ridge of {degrees} degrees: strips at most {far:.4} cells apart; {awake} of {all} tiles awake, {} do not rest, {steep:.1?} degrees steep",
            steep.len()
        );
        assert!(far < 0.1, "{far} cells");
        assert!(awake < all, "nothing rests");
        assert!(
            steep.iter().all(|s| *s > sand.friction_angle + 2.0),
            "{steep:?}"
        );
    }
}

/// Dry sand 50 degrees steep comes down within seconds.
#[test]
#[ignore = "needs a GPU adapter; fails: cells of 2.5 cm hold a heap at 45 degrees for more than half a minute"]
fn a_steep_heap_slides_off_in_two_seconds() {
    let mut ridge = Ridge::new(
        GranularMaterial::dry_sand(),
        FINE,
        (16, 0.3),
        50.2,
        1,
        false,
    );
    ridge.run(2.0);
    let steepest = ridge.restless().iter().map(|(_, s)| *s).fold(0.0, f32::max);
    println!("steepest tile {steepest:.1} degrees after 2 s");
    assert!(steepest < 35.0, "{steepest} degrees");
}

/// A steel ball dropped on living ground, eight steps to a picture. Returns how
/// deep it lies after a second, the upward impulse that the ground reports and
/// the one that stopped the ball, N s.
fn drop_ball(bed: Bed, seed: u32, margin: Option<f32>) -> (f32, [f32; 2], GroundCounts) {
    let engine = engine();
    let mut cfg = GranularConfig::new([-1.6, -0.7, -1.6], [1.6, 1.0, 1.6]);
    cfg.cell_size = FINE;
    cfg.max_particles = 1 << 22;
    let given = GivenGround {
        surface: GivenSurface::Flat(0.0),
        layers: vec![GroundLayer {
            thickness: bed.1,
            material: MaterialId(0),
            tag: 0,
        }],
        spacing: 0.5 * FINE,
        columns: 16,
        grains: (bed.1 / (0.5 * FINE)).round() as u32,
        seed,
    };
    let mut living = LivingConfig::new(given, FINE);
    living.wake_margin = margin.map_or(1.0, |m| m * FINE);
    if margin.is_none() {
        living.rest_time = f32::INFINITY;
    }
    let mut g = LivingGround::new(&engine, cfg, living, &[bed.0]).unwrap();
    let radius = 0.1f32;
    let mass = 7800.0 * 4.0 / 3.0 * std::f32::consts::PI * radius.powi(3);
    let ball = Collider::new(ColliderShape::Sphere { radius }, [0.0, radius + 0.4, 0.0]);
    let round = 0.4 * mass * radius * radius;
    let ball = Body::new(ball, mass, [round; 3]);
    let id = g.world_mut().add_body(ball).unwrap();
    let mut told = 0.0;
    let frames = 60;
    for _ in 0..frames {
        g.wake().unwrap();
        for _ in 0..8 {
            g.world_mut().step(FRAME / 8.0).unwrap();
        }
        g.rest().unwrap();
        told += g.loads().sum::<f32>() * FRAME;
    }
    let c = g.world().body(id).unwrap().collider;
    let stopped = mass * (c.linear_velocity[1] + 9.81 * frames as f32 * FRAME);
    (radius - c.position[1], [told, stopped], g.living().counts())
}

/// A ball that drops on living ground lies as deep as on grains all around it,
/// and a blow shorter than a picture counts in full.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_dropped_ball_wakes_enough_ground_and_no_blow_is_lost() {
    for (name, bed) in [("dry sand", sandy()), ("firm soil", firm())] {
        let (deep, _, _) = drop_ball(bed, 1, None);
        let (living, [told, stopped], counts) = drop_ball(bed, 1, Some(10.0));
        println!(
            "{name}: ball {:.2} mm deep on grains, {:.2} mm on living ground; impulse {told:.2} N s reported, {stopped:.2} N s stopped it; {counts:?}",
            1e3 * deep,
            1e3 * living
        );
        assert!((deep - living).abs() < 1e-3, "{name}");
        assert!((told / stopped - 1.0).abs() < 0.02, "{name}");
        assert_eq!((counts.missed, counts.refused), (0, 0));
    }
}

/// Sand thrown at the wall of the box, on which a tile ends and beyond which the ground goes on:
/// the last tile inside becomes grains, the first one outside never does.
#[test]
#[ignore = "needs a GPU adapter"]
fn sand_thrown_at_the_wall_of_the_box_ends_no_run() {
    let engine = engine();
    let mut cfg = GranularConfig::new([-0.64, -0.3, -0.64], [0.64, 0.5, 0.64]);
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
        seed: 1,
    };
    let mut living = LivingConfig::new(given, CELL);
    living.wake_margin = 4.0 * CELL;
    let sand = [GranularMaterial::dry_sand()];
    let mut g = LivingGround::new(&engine, cfg, living, &sand).unwrap();
    let blade = ColliderShape::Box {
        half_extents: [0.02, 0.06, 0.1],
    };
    let mut blade = Collider::new(blade, [0.12, 0.03, 0.0]);
    let last = [-2, -1, 0, 1].map(|z| TileKey { z, x: 3 });
    let mut reached = false;
    for frame in 0..180 {
        blade.linear_velocity = [if frame < 6 { 2.5 } else { 0.0 }, 0.0, 0.0];
        if frame == 6 {
            blade.position[1] = 0.4;
        }
        g.world_mut().set_colliders(&[blade]).unwrap();
        g.step(FRAME)
            .unwrap_or_else(|e| panic!("frame {frame}: {e}"));
        blade.position[0] += blade.linear_velocity[0] * FRAME;
        reached |= last.iter().any(|k| g.living().is_awake(*k));
        assert!(g.living().awake().all(|k| k.x < 4), "frame {frame}");
    }
    println!("{:?}", g.living().counts());
    assert!(reached, "the sand never came to the wall");
}
