//! Tiles that turn into grains near a disturber and rest behind it, on the
//! host solver: nothing is lost, nothing creeps, and the same run repeats.
//!
//! Run with `make test-granular-ground`.

use glam::{Quat, Vec3};
use molla_core::Result;
use molla_granular::cpu::CpuGranular;
use molla_granular::ground::{
    Activity, Disturber, GivenGround, GivenSurface, Grain, GrainHost, GroundLayer, HeldGround,
    Living, LivingConfig, Look, Outline, Owners, Sweep, TileKey,
};
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId, SdfGrid, SdfId,
};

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
    c.swing = Some(0.0);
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

/// Points on the surface of a box, `gap` apart.
fn box_surface(half: Vec3, gap: f32) -> Vec<Vec3> {
    let mut out = Vec::new();
    for a in 0..3 {
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        let n = |h: f32| (2.0 * h / gap).ceil() as usize;
        for i in 0..=n(half[b]) {
            for j in 0..=n(half[c]) {
                for side in [-1.0, 1.0] {
                    let mut p = Vec3::ZERO;
                    p[a] = side * half[a];
                    p[b] = half[b] * (2.0 * i as f32 / n(half[b]) as f32 - 1.0);
                    p[c] = half[c] * (2.0 * j as f32 / n(half[c]) as f32 - 1.0);
                    out.push(p);
                }
            }
        }
    }
    out
}

/// Points on the surface of a ball.
fn ball_surface(radius: f32, count: usize) -> Vec<Vec3> {
    (0..count)
        .map(|i| {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / count as f32;
            let r = (1.0 - y * y).sqrt();
            let turn = 2.399_963 * i as f32;
            radius * Vec3::new(r * turn.cos(), y, r * turn.sin())
        })
        .collect()
}

/// Wakes the ground for `body` over `time` seconds with a wake margin of `margin`, and checks
/// it against `surface`, a dense cover of the same body followed in 400 steps: every tile that
/// comes within the margin is awake, and none farther than four cells beyond it. Returns how
/// many of the close tiles the box of the body alone, with its velocity, leaves at rest.
fn wakes_all_it_comes_close_to(
    name: &str,
    body: Collider,
    grids: &[SdfGrid],
    surface: &[Vec3],
    [margin, time]: [f32; 2],
) -> usize {
    let outline = Outline::new(body.shape, grids, CELL).unwrap();
    let still = Collider::new(body.shape, [0.0; 3]);
    let own = outline.sweep(&still, CELL, 0.0).points;
    let apart = |p: &Vec3| {
        own.iter()
            .map(|q| p.distance(*q))
            .fold(f32::INFINITY, f32::min)
    };
    let widest = surface.iter().step_by(7).map(apart).fold(0.0, f32::max);
    assert!(widest <= 1.001 * CELL, "{name}: {} cells", widest / CELL);

    let mut config = ground();
    config.wake_margin = margin;
    config.look_ahead = time;
    let mut living = Living::new(config.clone(), &[GranularMaterial::dry_sand()]).unwrap();
    let mut boxed = Living::new(config, &[GranularMaterial::dry_sand()]).unwrap();
    let (low, high) = body.bounds(grids).unwrap();
    let near = Disturber {
        min: low.to_array(),
        max: high.to_array(),
        velocity: body.linear_velocity,
        load: 0.0,
        load_rate: 0.0,
    };
    let sweep = outline.sweep(&body, CELL, time);
    living.wake_near(&mut solver(), &[near], &[sweep]).unwrap();
    boxed.wake(&mut solver(), &[near]).unwrap();

    let side = living.config().ground.side() as f32;
    let mut closest = std::collections::BTreeMap::new();
    for i in 0..=400 {
        let t = time * i as f32 / 400.0;
        let turn = Quat::from_scaled_axis(Vec3::from(body.angular_velocity) * t)
            * Quat::from_array(body.rotation);
        let at = Vec3::from(body.position) + Vec3::from(body.linear_velocity) * t;
        for p in surface.iter().map(|p| at + turn * *p) {
            let near = margin + 4.0 * CELL;
            if p.y > near {
                continue;
            }
            let tile = |v: f32| (v / side).floor() as i32;
            for z in tile(p.z - near)..=tile(p.z + near) {
                for x in tile(p.x - near)..=tile(p.x + near) {
                    let out = |v: f32, k: i32| {
                        (k as f32 * side - v)
                            .max(v - (k + 1) as f32 * side)
                            .max(0.0)
                    };
                    let gap = Vec3::new(out(p.x, x), p.y.max(0.0), out(p.z, z)).length();
                    let best = closest.entry(TileKey { z, x }).or_insert(f32::INFINITY);
                    *best = gap.min(*best);
                }
            }
        }
    }
    let close = closest.iter().filter(|(_, gap)| **gap <= margin);
    let late: Vec<_> = close
        .clone()
        .filter(|(k, _)| !living.is_awake(**k))
        .collect();
    let early = living
        .awake()
        .filter(|k| closest.get(k).is_none_or(|gap| *gap > margin + 4.0 * CELL));
    assert!(close.clone().count() > 0, "{name} comes close to nothing");
    let missed = close.clone().filter(|(k, _)| !boxed.is_awake(**k)).count();
    println!(
        "{name}: surface at most {:.2} cells from a point; {} tiles close, {} awake; the box alone wakes {} and misses {missed}",
        widest / CELL,
        close.count(),
        living.awake().count(),
        boxed.awake().count()
    );
    assert!(late.is_empty(), "{name}: still at rest {late:?}");
    assert_eq!(early.count(), 0, "{name}");
    missed
}

#[test]
fn no_tile_slips_between_the_points_of_a_thin_or_a_fast_body() {
    let blade = Vec3::new(0.12, 0.002, 0.03);
    let blade_surface = box_surface(blade, 0.004);
    let shape = ColliderShape::Box {
        half_extents: blade.to_array(),
    };
    let share = Vec3::new(0.15, 0.012, 0.05);
    let grid = SdfGrid::from_fn([-0.2, -0.05, -0.1], [0.2, 0.05, 0.1], 0.01, |p| {
        let q = p.abs() - share;
        q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
    });
    let sampled = ColliderShape::Grid { sdf: SdfId(0) };
    let tilt = Quat::from_euler(glam::EulerRot::ZYX, 0.6, 0.4, 0.3).to_array();
    let small = ColliderShape::Sphere { radius: 0.02 };
    for margin in [0.01 * CELL, CELL, 5.0 * CELL] {
        // a blade on a shaft turns through more than a radian, its box says nothing of that
        let turning = Collider::new(shape, [0.03, 0.10, 0.05])
            .with_velocity([0.5, 0.0, 0.0], [0.0, 0.0, -28.0]);
        let missed =
            wakes_all_it_comes_close_to("blade", turning, &[], &blade_surface, [margin, 0.05]);
        // a box with a small margin does not see the blade swing down
        assert!(margin > CELL || missed > 0);
        let drawn = Collider::new(sampled, [-0.3, 0.02, 0.05])
            .with_rotation(tilt)
            .with_velocity([1.75, 0.0, 0.0], [0.0; 3]);
        let cover = box_surface(share, 0.006);
        wakes_all_it_comes_close_to("share", drawn, &[grid.clone()], &cover, [margin, 0.05]);
        // eight tiles and more within the time
        let fast =
            Collider::new(small, [-0.55, 0.019, -0.31]).with_velocity([20.0, 0.0, 7.0], [0.0; 3]);
        let cover = ball_surface(0.02, 400);
        wakes_all_it_comes_close_to("ball", fast, &[], &cover, [margin, 0.05]);
    }
}

#[test]
fn a_ball_wakes_what_it_comes_close_to_and_not_all_under_its_box() {
    let radius = 0.4f32;
    let ball = Collider::new(ColliderShape::Sphere { radius }, [0.06, radius, 0.06]);
    let (low, high) = ball.bounds(&[]).unwrap();
    let outline = Outline::new(ball.shape, &[], CELL).unwrap();
    let tiles = |sweeps: &[Sweep], load: f32| {
        let mut living = Living::new(ground(), &[GranularMaterial::dry_sand()]).unwrap();
        let ball = Disturber {
            min: low.to_array(),
            max: high.to_array(),
            velocity: [0.0; 3],
            load,
            load_rate: 0.0,
        };
        living.wake_near(&mut solver(), &[ball], sweeps).unwrap();
        living.awake().count()
    };
    let sweep = [outline.sweep(&ball, CELL, 0.0)];
    let (boxed, close, loaded) = (tiles(&[], 0.0), tiles(&sweep, 0.0), tiles(&sweep, 2000.0));
    println!("{boxed} tiles under the box, {close} close, {loaded} under load");
    assert!(2 * close < boxed);
    assert!(loaded > close);
    wakes_all_it_comes_close_to(
        "ball",
        ball,
        &[],
        &ball_surface(radius, 40_000),
        [CELL, 0.0],
    );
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
        living.rest(&mut sim, &[], DT).unwrap();
        failed |= living.is_full();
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
    // the first look only notes where every grain is
    let shove = |place: f32, way: f32| {
        let (mut living, mut sim) = start();
        living.rest(&mut sim, &[], DT).unwrap();
        let hit = |x: Vec3| (x.x - place).abs() < 0.01 && (x.z - 0.06).abs() < 0.01;
        for p in sim.particles.iter_mut().filter(|p| hit(p.x)) {
            p.x.y += way * CELL;
        }
        (living, sim)
    };
    assert_eq!(after(shove(0.11, 0.15)), [own, next]);
    assert_eq!(after(shove(0.11, 0.05)), [own]);
    assert_eq!(after(shove(0.06, 0.15)), [own]);
    let (living, mut sim) = start();
    sim.particles[0].x.x = 0.12 + CELL;
    assert_eq!(after((living, sim)), [own, next]);
}

/// All grains of a tile creep together, far slower than one of them may move: it
/// stays grains, also when it is only its top. Swinging to and fro ten times as fast, or creeping a tenth as
/// fast, it rests.
#[test]
fn creep_of_a_whole_tile_keeps_it_awake_and_swing_does_not() {
    let run = |deep: f32, way: &dyn Fn(f32) -> Vec3| {
        let mut config = ground();
        config.rest_time = 0.25;
        let mut living = Living::new(config, &[GranularMaterial::dry_sand()]).unwrap();
        let mut sim = solver();
        living.wake(&mut sim, &[tool(0.06, 0.06, 0.0)]).unwrap();
        let look = 1.0 / 60.0;
        let mut last = Vec3::ZERO;
        for i in 1..=90 {
            let now = way(i as f32 * look) * CELL;
            for p in sim.particles.iter_mut().filter(|p| p.x.y > -deep) {
                p.x += now - last;
            }
            last = now;
            living.rest(&mut sim, &[], look).unwrap();
            living.wake(&mut sim, &[]).unwrap();
            if living.awake().next().is_none() {
                return Some(i as f32 * look);
            }
        }
        None
    };
    let creep = |speed: f32| move |t: f32| Vec3::new(0.8, -0.6, 0.0) * speed * t;
    let (slow, fast) = (run(1.0, &creep(0.002)), run(1.0, &creep(0.05)));
    let top = run(2.0 * CELL, &creep(0.05));
    let swing = |t: f32| Vec3::X * 0.02 * (t * std::f32::consts::TAU * 6.0).sin();
    let swing = run(1.0, &swing);
    println!(
        "rests after {slow:?} s creeping slowly, {fast:?} faster, {top:?} when only the top does, {swing:?} swinging"
    );
    assert!(slow.is_some_and(|t| t < 0.4) && swing.is_some_and(|t| t < 0.8));
    assert_eq!((fast, top), (None, None));
}

/// More ground than the solver holds has to wake: the nearest tiles do, the
/// rest is counted and stays solid, and the run goes on. With room again the
/// others follow.
#[test]
fn a_full_solver_wakes_the_nearest_ground_first() {
    let mut config = ground();
    config.wake_margin = 0.26;
    let mut living = Living::new(config, &[GranularMaterial::dry_sand()]).unwrap();
    let mut sim = solver();
    let all = 25;
    sim.config.max_particles = 40_000;
    let near = [tool(0.06, 0.06, 0.0)];
    for _ in 0..3 {
        living.wake(&mut sim, &near).unwrap();
        sim.substep(DT, 0.0);
        living.rest(&mut sim, &near, DT).unwrap();
        assert!(sim.particles.len() <= 40_000, "{}", sim.particles.len());
    }
    let awake: Vec<_> = living.awake().collect();
    println!("{} of {all} tiles wake, {:?}", awake.len(), living.counts());
    assert!(living.is_crowded());
    assert!(awake.len() >= 9 && awake.len() < all);
    assert_eq!(living.counts().refused, 3 * (all - awake.len()) as u64);
    // the block of nine around the tool goes first
    for (z, x) in (-1..=1).flat_map(|z| (-1..=1).map(move |x| (z, x))) {
        assert!(living.is_awake(TileKey { z, x }), "{z} {x}");
    }
    sim.config.max_particles = 1 << 20;
    living.wake(&mut sim, &near).unwrap();
    assert_eq!(living.awake().count(), all);
}

/// A grain thrown far over ground at rest wakes nothing on its way, even when
/// the tile it came from rests meanwhile; where it lands it wakes the ground.
#[test]
fn a_thrown_grain_wakes_only_the_ground_it_lands_on() {
    let mut living = Living::new(ground(), &[GranularMaterial::dry_sand()]).unwrap();
    let mut sim = solver();
    let own = TileKey { z: 0, x: 0 };
    living.wake(&mut sim, &[tool(0.06, 0.06, 0.0)]).unwrap();
    let all = sim.particles.len();
    let p = &mut sim.particles[0];
    let id = p.id;
    (p.x, p.v) = (Vec3::new(0.06, 0.05, 0.06), Vec3::new(2.2, 1.4, 0.0));
    let (mut woken, mut rested, mut landed) = (Vec::new(), false, None);
    for step in 0..1500 {
        living.wake(&mut sim, &[]).unwrap();
        sim.substep(DT, 0.0);
        let at = sim.particles.iter().find(|p| p.id == id).map(|p| p.x);
        living.rest(&mut sim, &[], DT).unwrap();
        // two cells before it touches the ground there wakes
        let flies = at.is_some_and(|x| x.y > 4.2 * CELL);
        rested |= flies && living.awake().next().is_none();
        for k in living.awake().filter(|k| *k != own) {
            assert!(!flies, "{k:?} wakes under a grain at {at:?}");
            if !woken.contains(&k) {
                woken.push(k);
            }
        }
        if let Some(x) = at.filter(|_| !flies && step > 100) {
            landed.get_or_insert(x);
            assert!(x.y > -2.0 * CELL, "fell into ground at rest: {x}");
        }
    }
    let landed = landed.unwrap();
    println!("lands at {landed}, wakes {woken:?}; the first tile rests meanwhile: {rested}");
    assert!(rested && landed.x > 0.5);
    let near = (landed.x / (12.0 * 0.5 * CELL)).floor() as i32;
    assert!(!woken.is_empty() && woken.iter().all(|k| (k.x - near).abs() <= 2));
    let materials = [GranularMaterial::dry_sand()];
    let resting = woken.iter().chain([&own]).filter(|k| !living.is_awake(**k));
    let resting: usize = resting
        .map(|k| living.resting_grains(*k, &materials).len())
        .sum();
    assert_eq!(sim.particles.len() + resting, (woken.len() + 1) * all);
}

/// A grain that skims one cell above ground at rest touches it.
#[test]
fn a_skimming_grain_wakes_the_ground_under_it() {
    let mut living = Living::new(ground(), &[GranularMaterial::dry_sand()]).unwrap();
    let mut sim = solver();
    living.wake(&mut sim, &[tool(0.06, 0.06, 0.0)]).unwrap();
    sim.particles[0].x = Vec3::new(0.3, CELL, 0.06);
    living.rest(&mut sim, &[], DT).unwrap();
    living.wake(&mut sim, &[]).unwrap();
    assert!(living.is_awake(TileKey { z: 0, x: 2 }));
}

/// A clod that falls from a metre onto ground at rest, looked at once in 40
/// steps, sinks in as deep and dents the ground as much as on grains alone.
#[test]
fn a_falling_clod_hits_grains_not_solid_ground() {
    let run = |always: bool, rests: bool| {
        let mut config = ground();
        config.look_ahead = 0.0;
        if !rests {
            config.rest_time = f32::INFINITY;
        }
        let mut living = Living::new(config, &[GranularMaterial::dry_sand()]).unwrap();
        let mut sim = solver();
        let mut wide = tool(0.42, 0.06, 0.0);
        if always {
            (wide.min[0], wide.max[0]) = (0.2, 0.64);
            (wide.min[2], wide.max[2]) = (-0.16, 0.28);
        } else {
            wide = tool(-0.3, 0.06, 0.0);
        }
        living.wake(&mut sim, &[wide]).unwrap();
        let spare = sim.particles[0];
        for i in 0..512u32 {
            let at = [i % 8, i / 8 % 8, i / 64].map(|v| (v as f32 + 0.5) * 0.5 * CELL);
            let mut p = spare;
            p.x = Vec3::new(0.38, 0.15, 0.02) + Vec3::from(at);
            p.v = Vec3::new(0.0, -4.4, 0.0);
            (p.f, p.tau) = (glam::Mat3::IDENTITY, glam::Mat3::ZERO);
            (p.id, p.plastic, p.volume_correction, p.place) = (1 << 24 | i, 0.0, 0.0, None);
            sim.particles.push(p);
        }
        // momentum of the grains a rest takes, and what the solver has less
        let momentum = |sim: &CpuGranular| -> std::collections::BTreeMap<u32, Vec3> {
            sim.particles.iter().map(|p| (p.id, p.v)).collect()
        };
        let (mut taken, mut lost, mut gone) = (Vec3::ZERO, Vec3::ZERO, 0);
        let look = 40;
        let mut mean = 0.0;
        for step in 0..400 {
            let held = if always { vec![wide] } else { vec![] };
            if step % look == 0 {
                living.wake(&mut sim, &held).unwrap();
            }
            sim.substep(DT, 0.0);
            if step % look == look - 1 {
                mean += 0.1 * living.awake().count() as f32;
                let before = momentum(&sim);
                living.rest(&mut sim, &held, DT * look as f32).unwrap();
                let after = momentum(&sim);
                lost += before.values().sum::<Vec3>() - after.values().sum::<Vec3>();
                let left = before.iter().filter(|(id, _)| !after.contains_key(id));
                for (_, v) in left.filter(|(id, _)| **id >= 1 << 24) {
                    taken += *v;
                    gone += 1;
                }
            }
        }
        let mut all: Vec<Grain> = sim.particles.iter().map(|p| p.grain()).collect();
        let moving = all.iter().filter(|g| g.id >= 1 << 24).count();
        for (key, _) in living.store().iter() {
            all.extend(living.resting_grains(key, sim.materials()));
        }
        let own: Vec<_> = all.iter().filter(|g| g.id >= 1 << 24).collect();
        assert_eq!(own.len(), 512);
        let low = own.iter().map(|g| g.position.y).sum::<f32>() / 512.0;
        let seen = |p: &&Grain| sim.particles.iter().any(|q| q.id == p.id);
        let part = own
            .iter()
            .filter(|g| seen(g))
            .map(|g| g.position.y)
            .sum::<f32>()
            / 512.0;
        let missing = own
            .iter()
            .filter(|g| !seen(g))
            .map(|g| g.position.y)
            .sum::<f32>()
            / 512.0;
        println!(
            "rests {rests}: {gone} clod grains taken with a velocity sum of {taken:.4} m/s, all tiles taken {lost:.4}; mean height {:.2} mm in the solver + {:.2} at rest = {:.2}",
            1e3 * part,
            1e3 * missing,
            1e3 * low
        );
        let under: Vec<f32> = all
            .iter()
            .filter(|g| g.id < 1 << 24 && g.position.distance(Vec3::new(0.42, -0.05, 0.06)) < 0.04)
            .map(|g| g.plastic)
            .collect();
        let worked = under.iter().sum::<f32>() / under.len().max(1) as f32;
        println!(
            "always {always}, rests {rests}: clod at {:.2} mm, {moving} of its grains still in the solver, {} grains under it sheared {worked:.4}; {} tiles awake, {mean:.1} on average, {:?}",
            1e3 * low,
            under.len(),
            living.awake().count(),
            living.counts()
        );
        (low, worked)
    };
    let (grains, living, awake) = (run(true, true), run(false, true), run(false, false));
    for living in [living, awake] {
        assert!((grains.0 - living.0).abs() < 0.1 * CELL);
        assert!(living.1 > 0.0 && (living.1 / grains.1 - 1.0).abs() < 0.15);
    }
}

/// One tile in the middle of settled ground comes to rest while the tiles beside
/// it stay awake, and wakes again later: neither moves the ground beside it.
#[test]
#[ignore = "runs in release"]
fn one_tile_rests_and_wakes_without_a_jolt() {
    let mut config = ground();
    config.rest_time = 0.1;
    let limit = config.still;
    let mut living = Living::new(config, &[GranularMaterial::dry_sand()]).unwrap();
    let mut sim = solver();
    let side = 0.12;
    let middle = TileKey { z: 0, x: 0 };
    let block = |x: [f32; 2], z: [f32; 2]| {
        let mut d = tool(0.0, 0.0, 0.0);
        (d.min[0], d.max[0]) = (x[0] + 0.03, x[1] - 0.03);
        (d.min[2], d.max[2]) = (z[0] + 0.03, z[1] - 0.03);
        d
    };
    // five tiles square, first all of them, then all but the middle one
    let all = [block([-2.0 * side, 3.0 * side], [-2.0 * side, 3.0 * side])];
    let around = [
        block([-2.0 * side, 0.0], [-2.0 * side, 3.0 * side]),
        block([side, 3.0 * side], [-2.0 * side, 3.0 * side]),
        block([0.0, side], [-2.0 * side, 0.0]),
        block([0.0, side], [side, 3.0 * side]),
    ];
    let run = |living: &mut Living, sim: &mut CpuGranular, near: &[Disturber], n: u32| {
        for _ in 0..n {
            living.wake(sim, near).unwrap();
            sim.substep(DT, 0.0);
            living.rest(sim, near, DT).unwrap();
        }
    };
    run(&mut living, &mut sim, &all, 1500);
    assert_eq!(living.awake().count(), 25);
    let state = |sim: &CpuGranular| -> std::collections::BTreeMap<u32, (Vec3, f32)> {
        let all = sim.particles.iter();
        all.map(|p| (p.id, (p.x, -p.tau.y_axis.y))).collect()
    };
    // grains within three cells of the middle tile, those in it left out
    let beside = |p: Vec3| {
        let out = (p.x - 0.5 * side).abs().max((p.z - 0.5 * side).abs()) - 0.5 * side;
        (0.0..3.0 * CELL).contains(&out)
    };
    let mut worst = 0.0f32;
    for (what, near) in [
        ("stays", &all[..]),
        ("rests", &around[..]),
        ("wakes", &all[..]),
    ] {
        let start = state(&sim);
        let mut done = 0;
        for steps in [1, 10, 50, 125, 250, 500, 750] {
            run(&mut living, &mut sim, near, steps - done);
            done = steps;
            let now = state(&sim);
            let mut ways: Vec<f32> = Vec::new();
            let mut pressure = [0.0f64; 2];
            for (id, (p, t)) in start.iter().filter(|(_, (p, _))| beside(*p)) {
                let Some((q, u)) = now.get(id) else { continue };
                ways.push(q.distance(*p) / CELL);
                pressure = [pressure[0] + f64::from(*t), pressure[1] + f64::from(*u)];
            }
            ways.sort_by(f32::total_cmp);
            let fastest = sim.particles.iter().filter(|p| beside(p.x));
            let fastest = fastest.map(|p| p.v.length()).fold(0.0, f32::max);
            let far = ways[ways.len() - 1];
            println!(
                "{what}, {:.1} ms: middle awake {}; {} grains beside it moved {:.5} cells on average, farthest {far:.4}, fastest {:.2} mm/s; pressure {:.1} -> {:.1} Pa",
                1e3 * DT * steps as f32,
                living.is_awake(middle),
                ways.len(),
                ways.iter().sum::<f32>() / ways.len() as f32,
                1e3 * fastest,
                pressure[0] / ways.len() as f64,
                pressure[1] / ways.len() as f64
            );
            worst = worst.max(far);
        }
        assert_eq!(living.is_awake(middle), what != "rests", "{what}");
    }
    assert!(worst < 0.5 * limit, "{worst} cells");
}

/// Creeping ground far from the disturber rests with `rest_beyond` and is
/// counted; without it, or near the disturber, it stays grains.
#[test]
fn creeping_ground_rests_only_beyond_the_limit() {
    let run = |limit: Option<f32>, place: f32| {
        let mut config = ground();
        config.rest_beyond = limit;
        let mut living = Living::new(config, &[GranularMaterial::dry_sand()]).unwrap();
        let mut sim = solver();
        let own = TileKey { z: 0, x: 0 };
        living.wake(&mut sim, &[tool(0.06, 0.06, 0.0)]).unwrap();
        let away = [tool(place, 0.06, 0.0)];
        let first = sim.particles.iter().map(|p| p.id).min().unwrap();
        for _ in 0..4 {
            if let Some(p) = sim.particles.iter_mut().find(|p| p.id == first) {
                p.x.y += 0.2 * CELL;
            }
            living.rest(&mut sim, &away, DT).unwrap();
        }
        (living.is_awake(own), living.counts().cut)
    };
    assert_eq!(run(None, 1.0), (true, 0));
    assert_eq!(run(Some(0.5), 1.0), (false, 1));
    assert_eq!(run(Some(0.5), 0.3), (true, 0));
}

/// Solver that hands grains over with a fault.
struct Faulty {
    sim: CpuGranular,
    fault: Fault,
}

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    /// The grain nearest to this x lies a rounding error before it.
    Rounds(f32),
    /// One grain of the tiles taken is missing.
    Loses,
    None,
}

impl GrainHost for Faulty {
    fn materials(&self) -> &[GranularMaterial] {
        self.sim.materials()
    }

    fn add(&mut self, grains: &[Grain]) -> Result<()> {
        self.sim.add(grains)
    }

    fn activity(&mut self, owners: &Owners, look: Look) -> Result<Vec<(TileKey, Activity)>> {
        self.sim.activity(owners, look)
    }

    fn moving(&self) -> usize {
        self.sim.moving()
    }

    fn take(&mut self, owners: &Owners, tiles: &[TileKey]) -> Result<Vec<Vec<Grain>>> {
        let mut out = self.sim.take(owners, tiles)?;
        match self.fault {
            Fault::Rounds(x) => {
                let past = |g: &Grain| (g.position.x - x).abs();
                let all = out.iter_mut().flatten();
                let near = all.min_by(|a, b| past(a).total_cmp(&past(b)));
                near.unwrap().position.x = x - 1.0e-6;
            }
            Fault::Loses => {
                out[0].pop().unwrap();
            }
            Fault::None => {}
        }
        Ok(out)
    }

    fn set_border(&mut self, solid: HeldGround, edge: &[Grain]) -> Result<()> {
        self.sim.set_border(solid, edge)
    }
}

#[test]
#[ignore = "runs in release"]
fn a_grain_on_the_side_of_a_tile_rests_with_it() {
    let sand = GranularMaterial::dry_sand();
    let mut living = Living::new(ground(), &[sand]).unwrap();
    let side = living.config().ground.side() as f32;
    let mut sim = Faulty {
        sim: solver(),
        fault: Fault::Rounds(side),
    };
    let per_tile = living.config().ground.grains_per_tile();
    // both tiles wake, then the tool stays over the first alone
    living
        .wake(
            &mut sim,
            &[tool(0.5 * side, 0.06, 0.0), tool(1.5 * side, 0.06, 0.0)],
        )
        .unwrap();
    let next = TileKey { z: 0, x: 1 };
    assert!(living.is_awake(next));
    for step in 0.. {
        sim.sim.substep(DT, 0.0);
        living
            .rest(&mut sim, &[tool(0.5 * side, 0.06, 0.0)], DT)
            .unwrap();
        if !living.is_awake(next) {
            break;
        }
        assert!(step < 4000, "the tile does not come to rest");
    }
    assert!(living.is_awake(TileKey { z: 0, x: 0 }));
    let held: usize = living.store().iter().map(|(_, t)| t.len()).sum();
    let tiles = living.store().iter().count() + living.awake().count();
    assert_eq!(held + sim.sim.particles.len(), tiles * per_tile);
}

#[test]
#[ignore = "runs in release"]
fn a_missing_grain_is_an_error() {
    let sand = [GranularMaterial::dry_sand()];
    // `early` grains vanish while they move, not while they are handed over
    let quiet = |fault: Fault, early: usize| {
        let mut living = Living::new(ground(), &sand).unwrap();
        let mut sim = Faulty {
            sim: solver(),
            fault,
        };
        living.wake(&mut sim, &[tool(0.06, 0.06, 0.0)]).unwrap();
        let left = sim.sim.particles.len() - early;
        sim.sim.particles.truncate(left);
        for _ in 0..4000 {
            sim.sim.substep(DT, 0.0);
            living.rest(&mut sim, &[], DT)?;
            if living.awake().next().is_none() {
                break;
            }
        }
        Ok::<_, molla_core::Error>(())
    };
    quiet(Fault::None, 0).unwrap();
    let e = quiet(Fault::Loses, 0).unwrap_err().to_string();
    assert!(e.contains("came to rest"), "{e}");
    let e = quiet(Fault::None, 1).unwrap_err().to_string();
    assert!(e.contains("taken from the ground"), "{e}");
}

#[test]
#[ignore = "runs in release"]
fn a_store_that_fills_up_keeps_the_grains_of_later_tiles() {
    let sand = GranularMaterial::dry_sand();
    let mut config = ground();
    config.untouched = 0.0;
    let per_tile = config.ground.grains_per_tile();
    config.memory_limit = 40 * per_tile as u64;
    let mut living = Living::new(config, &[sand]).unwrap();
    let mut sim = solver();
    living.wake(&mut sim, &[tool(0.0, 0.0, 0.0)]).unwrap();
    let tiles = living.awake().count();
    assert!(tiles >= 4);
    let full = (0..4000).any(|_| {
        sim.substep(DT, 0.0);
        living.rest(&mut sim, &[], DT).unwrap();
        living.is_full()
    });
    assert!(full, "the store has room for all tiles");
    let held: usize = living.store().iter().map(|(_, t)| t.len()).sum();
    assert_eq!(held + sim.particles.len(), tiles * per_tile);
    // the run goes on with those grains
    for _ in 0..200 {
        sim.substep(DT, 0.0);
        living.rest(&mut sim, &[], DT).unwrap();
    }
    assert_eq!(living.store().grains(), held);
}

/// Ridge along z with sides of `degrees` and its top 60 mm above the ground.
fn ridge(degrees: f64, rests: bool) -> LivingConfig {
    let mut c = ground();
    let (spacing, n) = (0.01, 193);
    let slope = degrees.to_radians().tan();
    let row = |i: usize| {
        let x = (i as f64 - 96.0) * spacing;
        (0.06 - slope * x.abs()).max(0.0) as f32
    };
    c.ground.surface = GivenSurface::Heights {
        origin: [-96.0 * spacing; 2],
        spacing,
        size: [n; 2],
        heights: (0..n).flat_map(|_| (0..n).map(row)).collect(),
    };
    c.untouched = 0.0;
    let new = LivingConfig::new(c.ground.clone(), CELL);
    c.swing = new.swing;
    c.rest_time = if rests { new.rest_time } else { f32::INFINITY };
    c
}

/// Wakes the ridge around z = 0 with a tool that leaves again, runs for `time`
/// and returns all grains and the time at which all of it rested.
fn slide(living: &mut Living, sim: &mut CpuGranular, time: f32) -> (Vec<Grain>, Option<f32>) {
    let mut wide = tool(0.0, 0.0, 0.0);
    (wide.min[0], wide.max[0]) = (-0.23, 0.23);
    (wide.min[2], wide.max[2]) = (-0.05, 0.05);
    living.wake(sim, &[wide]).unwrap();
    let mut rested = None;
    for step in 0..(time / DT) as u32 {
        if living.awake().next().is_none() {
            rested = Some(step as f32 * DT);
            break;
        }
        sim.substep(DT, 0.0);
        living.rest(sim, &[], DT).unwrap();
        living.wake(sim, &[]).unwrap();
    }
    let mut all: Vec<Grain> = sim.particles.iter().map(|p| p.grain()).collect();
    for (key, _) in living.store().iter() {
        all.extend(living.resting_grains(key, sim.materials()));
    }
    all.sort_by_key(|g| g.id);
    (all, rested)
}

/// Mean height of the grains in strips one cell wide across the ridge.
fn profile(all: &[Grain]) -> Vec<f32> {
    let mut strips = [(0.0f32, 0.0f32); 24];
    for g in all.iter().filter(|g| g.position.z.abs() < 0.06) {
        let i = (g.position.x / CELL + 12.0).floor();
        if (0.0..24.0).contains(&i) {
            strips[i as usize].0 += g.position.y;
            strips[i as usize].1 += 1.0;
        }
    }
    strips.iter().map(|(y, n)| y / n).collect()
}

#[test]
#[ignore = "runs in release"]
fn a_slope_at_rest_stays_when_it_wakes_again() {
    let sand = GranularMaterial::dry_sand();
    let mut living = Living::new(ridge(24.0, true), &[sand]).unwrap();
    let mut sim = solver();
    let (first, rested) = slide(&mut living, &mut sim, 4.0);
    println!("rests after {rested:?} s");
    assert!(rested.is_some());
    for round in 0..3 {
        let (all, rested) = slide(&mut living, &mut sim, 4.0);
        let far = all
            .iter()
            .zip(&first)
            .map(|(a, b)| (a.position - b.position).length() / CELL)
            .fold(0.0, f32::max);
        println!("round {round}: rests after {rested:?} s, farthest grain {far:.4} cells");
        assert!(rested.is_some());
        assert!(far < 0.1, "{far} cells");
    }
}

#[test]
#[ignore = "runs in release"]
fn a_slide_ends_where_it_would_without_resting() {
    let sand = GranularMaterial::dry_sand();
    let run = |rests| {
        let mut living = Living::new(ridge(50.0, rests), &[sand]).unwrap();
        let mut sim = solver();
        slide(&mut living, &mut sim, 1.2)
    };
    let (full, _) = run(false);
    let (rests, when) = run(true);
    let (a, b) = (profile(&full), profile(&rests));
    let far = a
        .iter()
        .zip(&b)
        .map(|(a, b)| (a - b).abs() / CELL)
        .fold(0.0, f32::max);
    println!("rests after {when:?} s; strips at most {far:.4} cells apart");
    println!("{a:.4?}\n{b:.4?}");
    assert!(when.is_some());
    assert!(far < 0.1, "{far} cells");
}
