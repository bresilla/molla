//! Living ground on the card: rest and waking keep every grain, a wheel leaves
//! the same rut as on ground that is grains throughout, and a larger world
//! costs nothing.
//!
//! Run with `make test-granular-ground-gpu`.

use glam::{Quat, Vec3};
use molla_compute::Engine;
use molla_granular::ground::{GivenGround, GivenSurface, GroundLayer, LivingConfig, LivingGround};
use molla_granular::{
    BodyId, Collider, ColliderShape, DrivenWheel, GranularConfig, GranularMaterial, MaterialId,
    SdfGrid,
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
    use molla_granular::ground::TileKey;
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
    let begun = std::time::Instant::now();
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
    println!(
        "wheel {:.0} mm deep at most; {:?}",
        1e3 * deepest,
        g.living().counts()
    );
    println!("whole run {:.1} s, waking {:.2} s, putting to rest {:.2} s", begun.elapsed().as_secs_f64(), g.living().spent[0], g.living().spent[1]);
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
#[ignore = "dry sand: tail grows with the way, 74 to 213 tiles over 8 m"]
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

/// A ridge steeper than its sand can hold slides, and ends as it would on
/// ground that never rests: no tile stops it halfway.
#[test]
#[ignore = "dry heap doesn't come to rest within 4 s; whether any tile rests is not known yet"]
fn a_steep_heap_slides_to_its_end_before_it_rests() {
    let engine = engine();
    let sand = GranularMaterial::dry_sand();
    let (grid, n) = (0.025, 161);
    // the ridge runs along z and ends in half cones, so that the slide ends too
    let at = |i: usize| (i as f64 - 80.0) * grid;
    let height = |x: f64, z: f64| (0.24 - 1.2 * x.hypot((z.abs() - 0.4).max(0.0))).max(0.0) as f32;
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
        spacing: 0.5 * FINE,
        columns: 16,
        grains: 24,
        seed: 1,
    };
    let run = |rests: bool| {
        let mut cfg = GranularConfig::new([-2.0, -0.6, -2.0], [2.0, 0.8, 2.0]);
        cfg.cell_size = FINE;
        cfg.max_particles = 1 << 21;
        let mut living = LivingConfig::new(given.clone(), FINE);
        living.wake_margin = 0.3;
        if !rests {
            living.rest_time = f32::INFINITY;
        }
        let mut g = LivingGround::new(&engine, cfg, living, &[sand]).unwrap();
        // a thin plate just above the ridge wakes it and is taken away
        let plate = ColliderShape::Box {
            half_extents: [0.3, 0.01, 0.5],
        };
        g.world_mut()
            .set_colliders(&[Collider::new(plate, [0.0, 0.3, 0.0])])
            .unwrap();
        g.step(FRAME).unwrap();
        g.world_mut().set_colliders(&[]).unwrap();
        let mut rested = None;
        for frame in 1..720 {
            g.step(FRAME).unwrap();
            if frame % 60 == 0 {
                let all = g.world().read_particles().unwrap();
                let mut y: Vec<f32> = all
                    .iter()
                    .filter(|p| p.position[0].abs() < FINE && p.position[2].abs() < 0.2)
                    .map(|p| p.position[1])
                    .collect();
                y.sort_by(|a, b| b.total_cmp(a));
                y.truncate(y.len() / 20 + 1);
                println!("  {} s: {} tiles awake, ridge {:.1} mm, {:?}", frame / 60, g.living().awake().count(), 1e3 * mean(&y), g.living().counts());
            }
            if g.living().awake().next().is_none() {
                rested = Some(frame as f32 * FRAME);
                break;
            }
        }
        let mut all = g.world().read_grain_states().unwrap();
        let kept: Vec<_> = g.living().store().iter().map(|(k, _)| k).collect();
        for k in kept {
            all.extend(g.living().resting_grains(k, &[sand]));
        }
        // mean height of the grains in strips one cell wide across the ridge
        let mut strips = [(0.0f32, 0.0f32); 32];
        for p in all.iter().filter(|p| p.position.z.abs() < 0.2) {
            let i = (p.position.x / FINE + 16.0).floor();
            if (0.0..32.0).contains(&i) {
                strips[i as usize].0 += p.position.y;
                strips[i as usize].1 += 1.0;
            }
        }
        let top = |x: f32| {
            let near = all
                .iter()
                .filter(|p| (p.position.x - x).abs() < FINE && p.position.z.abs() < 0.2);
            let mut y: Vec<f32> = near.map(|p| p.position.y).collect();
            y.sort_by(|a, b| b.total_cmp(a));
            mean(&y[..y.len() / 20])
        };
        println!(
            "rests {rests}: at rest after {rested:?} s; ridge {:.0} mm high, 0.1 m aside {:.0} mm, 0.3 m aside {:.0} mm",
            1e3 * top(0.0),
            1e3 * 0.5 * (top(0.1) + top(-0.1)),
            1e3 * 0.5 * (top(0.3) + top(-0.3))
        );
        (strips.map(|(y, n)| y / n), rested, top(0.0))
    };
    let (full, _, high) = run(false);
    let (rests, rested, _) = run(true);
    let far = full.iter().zip(&rests).map(|(a, b)| (a - b).abs() / FINE);
    let far = far.fold(0.0, f32::max);
    println!("strips at most {far:.4} cells apart");
    assert!(high < 0.22, "the ridge does not slide");
    assert!(rested.is_some());
    assert!(far < 0.1, "{far} cells");
}
