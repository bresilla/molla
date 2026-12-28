//! Time per picture on the card, rebuilds included, through scene trees in halves and cut at gaps.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Transform, Vec3};
use molla_sensors::{RayHit, Raycaster, SceneRebuildPolicy, SceneTree, SensorScene};
use molla_sim::{BodyParams, Model, ModelBuilder, State};
use std::f64::consts::TAU;
use std::time::{Duration, Instant};

/// Pictures per measurement: two default rebuild intervals.
const PICTURES: usize = 128;
const FEW: usize = 512;
const MANY: usize = 100_000;
const RINGS: usize = 12;
/// Fixed before the first run: a picture through the new tree takes at most this share of today's.
const SLOWEST: f64 = 1.05;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn within(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next()
    }

    fn vector(&mut self, reach: f64) -> Vec3 {
        let mut one = || self.within(-reach, reach);
        Vec3::new(one(), one(), one())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// Balls on rings that turn at different speeds.
    Rings,
    /// Boxes of very different sizes in a cube.
    Mixed,
    /// Rows of thin plants on the ground with a few sheds.
    Field,
    /// Balls that each fly their own way through a cube.
    Flock,
}

/// The model and the half width (m) of the scene.
fn scene(kind: Kind, n: usize) -> (Model, f64) {
    let mut g = Rng(7);
    let mut b = ModelBuilder::new();
    let side = (n as f64).cbrt();
    let at = Transform::from_translation;
    let size = match kind {
        Kind::Rings => {
            let size = 1.5 * side;
            let rings: Vec<BodyId> = (0..RINGS).map(|_| b.add_body(BodyParams::new())).collect();
            for i in 0..n {
                let ring = i % RINGS;
                let far = size * (0.3 + 0.7 * ring as f64 / RINGS as f64);
                let (s, c) = g.within(0.0, TAU).sin_cos();
                let (ts, tc) = (0.25 * ring as f64).sin_cos();
                let place = Vec3::new(c, s * ts, s * tc) * far + g.vector(1.0);
                b.add_shape_sphere(rings[ring], g.within(0.15, 0.6), at(place))
                    .unwrap();
            }
            size
        }
        Kind::Mixed => {
            for _ in 0..n {
                let mut half = || 0.05 * (3.5 * g.next() * g.next()).exp();
                let half = Vec3::new(half(), half(), half());
                b.add_shape_box(BodyId::NONE, half, at(g.vector(side)))
                    .unwrap();
            }
            side
        }
        Kind::Field => {
            let per = (n as f64).sqrt() as usize;
            let size = 0.35 * (n as f64).sqrt();
            for i in 0..n {
                if i % 997 == 5 {
                    let place = Vec3::new(g.within(-size, size), 2.0, g.within(-size, size));
                    let half = Vec3::new(g.within(2.0, 6.0), 2.0, g.within(2.0, 6.0));
                    b.add_shape_box(BodyId::NONE, half, at(place)).unwrap();
                    continue;
                }
                let tall = g.within(0.15, 0.5);
                let place = Vec3::new(
                    (i / per) as f64 * 0.7 - size + g.within(-0.05, 0.05),
                    tall,
                    (i % per) as f64 * 0.7 - size + g.within(-0.1, 0.1),
                );
                b.add_shape_cylinder(BodyId::NONE, tall, g.within(0.04, 0.15), at(place))
                    .unwrap();
            }
            size
        }
        Kind::Flock => {
            for _ in 0..n {
                let body = b.add_body(BodyParams::new().with_pose(at(g.vector(side))));
                b.add_shape_sphere(body, g.within(0.1, 0.4), Transform::IDENTITY)
                    .unwrap();
            }
            side
        }
    };
    (b.build().unwrap(), size)
}

/// Move the bodies to picture `k` and upload them.
fn pose(kind: Kind, engine: &Engine, state: &mut State, start: &[Transform], k: usize, size: f64) {
    let time = k as f64 / 30.0;
    let bodies = state.body_q.host_mut().unwrap();
    for (i, body) in bodies.iter_mut().enumerate() {
        match kind {
            Kind::Rings => {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                let axis = {
                    let (s, c) = (0.25 * i as f64).sin_cos();
                    Vec3::new(0.0, c, -s)
                };
                let angle = sign * (0.4 + 0.13 * i as f64) * time;
                body.rotation = molla_math::Quat::from_axis_angle(axis, angle);
            }
            Kind::Flock => {
                let way = Rng(i as u64).vector(4.0);
                let p = start[i].position + way * time + Vec3::splat(size);
                let wrap = |x: f64| x.rem_euclid(2.0 * size) - size;
                body.position = Vec3::new(wrap(p.x), wrap(p.y), wrap(p.z));
            }
            Kind::Mixed | Kind::Field => {}
        }
    }
    state
        .upload_to_device(engine.device().unwrap(), engine.queue().unwrap())
        .unwrap();
}

/// Rays of a LiDAR in the middle, of a camera outside and in any direction, `n` in all.
fn rays(kind: Kind, size: f64, n: usize) -> (Vec<Vec3>, Vec<Vec3>) {
    let mut g = Rng(99);
    let flat = kind == Kind::Field;
    (0..n)
        .map(|i| match i % 3 {
            0 => {
                let (up, around) = (g.within(-0.43, 0.26), g.within(0.0, TAU));
                let way = Vec3::new(up.cos() * around.cos(), up.sin(), up.cos() * around.sin());
                (Vec3::new(0.05, if flat { 1.8 } else { 0.0 }, 0.03), way)
            }
            1 => {
                let (u, v) = (g.within(-0.5, 0.5), g.within(-0.25, 0.25));
                let (high, down) = if flat {
                    (0.25 * size, 0.15)
                } else {
                    (0.0, 0.0)
                };
                (
                    Vec3::new(-1.6 * size, high, 0.01),
                    Vec3::new(1.0, v - down, u),
                )
            }
            _ => {
                let (mut from, mut way) = (g.vector(size), g.vector(1.0));
                if flat {
                    from.y = g.within(0.2, 3.0);
                    way.y = -0.3 * way.y.abs();
                }
                (from, way)
            }
        })
        .map(|(from, way)| (from, way.normalize()))
        .unzip()
}

fn bits(hit: &RayHit) -> (Option<u32>, [u64; 7]) {
    let (p, n) = (hit.point, hit.normal);
    (
        hit.shape_id,
        [hit.t, p.x, p.y, p.z, n.x, n.y, n.z].map(f64::to_bits),
    )
}

/// Seconds: mean over all pictures, and the middle one.
fn summary(times: &[f64]) -> (f64, f64) {
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    (
        times.iter().sum::<f64>() / times.len() as f64,
        sorted[times.len() / 2],
    )
}

#[test]
#[ignore = "requires GPU; measures times"]
fn pictures_through_a_tree_cut_at_gaps_are_as_right_and_as_fast() {
    let engine = Engine::new_gpu().unwrap();
    println!("{:?}", engine.adapter_info());
    let device = engine.device().unwrap();
    let wait = || {
        let timeout = Some(Duration::from_secs(60));
        let poll = wgpu::PollType::Wait {
            submission_index: None,
            timeout,
        };
        device.poll(poll).unwrap();
    };
    let sizes = [3164, 65_536, 1_000_000];
    let mut scenes: Vec<(Kind, usize)> = [Kind::Rings, Kind::Mixed, Kind::Field]
        .into_iter()
        .flat_map(|kind| sizes.map(|n| (kind, n)))
        .collect();
    scenes.push((Kind::Flock, 3164));
    let policies = [
        ("halves, every 64", SceneTree::Halves, 64),
        ("gaps, every 64", SceneTree::Gaps, 64),
        ("halves, every time", SceneTree::Halves, 1),
        ("gaps, every time", SceneTree::Gaps, 1),
    ];
    let mut faults = Vec::new();
    println!("ms per picture, mean (middle one)");
    for (kind, n) in scenes {
        let (model, size) = scene(kind, n);
        let mut state = model.state().unwrap();
        let start = state.body_q.host().unwrap().to_vec();
        let sensor = SensorScene::from_model(&engine, &model, Default::default()).unwrap();
        for count in [FEW, MANY] {
            let (from, along) = rays(kind, size, count);
            let mut casters: Vec<Raycaster> = policies
                .iter()
                .map(|&(_, tree, interval)| {
                    let mut caster = Raycaster::new(&engine, count as u32).unwrap();
                    let policy = SceneRebuildPolicy {
                        tree,
                        interval,
                        max_device_bytes: 1 << 30,
                        ..Default::default()
                    };
                    caster.set_scene_rebuild_policy(policy).unwrap();
                    caster
                })
                .collect();
            // One query each before the clock runs: it builds the pipelines and the first tree.
            pose(kind, &engine, &mut state, &start, 0, size);
            for caster in &mut casters {
                caster
                    .dispatch_scene(&engine, &sensor, &state, &from, &along, 1e4)
                    .unwrap();
                wait();
            }
            let mut times = vec![Vec::new(); casters.len()];
            for picture in 1..=PICTURES {
                pose(kind, &engine, &mut state, &start, picture, size);
                wait();
                // Each picture starts with another tree, so that none always runs first.
                for turn in 0..casters.len() {
                    let k = (turn + picture) % casters.len();
                    let clock = Instant::now();
                    casters[k]
                        .dispatch_scene(&engine, &sensor, &state, &from, &along, 1e4)
                        .unwrap();
                    wait();
                    times[k].push(clock.elapsed().as_secs_f64());
                }
                if picture % 32 != 0 {
                    continue;
                }
                let hits: Vec<Vec<RayHit>> = casters
                    .iter_mut()
                    .map(|c| {
                        c.cast_scene(&engine, &sensor, &state, &from, &along, 1e4)
                            .unwrap()
                    })
                    .collect();
                for (other, (name, _, _)) in hits.iter().zip(policies).skip(1) {
                    let parts = |(a, b): &(&RayHit, &RayHit)| bits(a) != bits(b);
                    let pairs = || hits[0].iter().zip(other);
                    let wrong = pairs().filter(parts).count();
                    if wrong > 0 {
                        let (ray, pair) = pairs().enumerate().find(|(_, p)| parts(p)).unwrap();
                        faults.push(format!(
                            "{kind:?} {n}, {name}, picture {picture}: {wrong} rays differ; \
                             ray {ray} from {:?} along {:?}: {pair:?}",
                            from[ray], along[ray]
                        ));
                    }
                }
            }
            let rows: Vec<(f64, f64)> = times.iter().map(|t| summary(t)).collect();
            let cells: Vec<String> = rows
                .iter()
                .zip(policies)
                .map(|((mean, middle), (name, _, _))| {
                    format!("{name} {:.3} ({:.3})", 1e3 * mean, 1e3 * middle)
                })
                .collect();
            println!("{kind:?} {n}, {count} rays: {}", cells.join(" | "));
            for (today, new) in [(0, 1), (2, 3)] {
                let share = rows[new].0 / rows[today].0;
                if share > SLOWEST {
                    faults.push(format!(
                        "{kind:?} {n}, {count} rays, {}: {share:.2} of today's time",
                        policies[new].0
                    ));
                }
            }
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}
