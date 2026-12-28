//! Scene trees cut at gaps: every ray finds what it finds through the tree in halves, bit for bit.
#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_math::{Quat, Transform, Vec3};
use molla_sensors::{RayHit, Raycaster, SceneRebuildPolicy, SceneTree, SensorScene};
use molla_sim::{BodyParams, Model, ModelBuilder, State, TriMesh};

const RAYS: usize = 4096;

fn number(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

fn vector(seed: &mut u64, reach: Vec3) -> Vec3 {
    let mut one = || 2.0 * number(seed) - 1.0;
    Vec3::new(one(), one(), one()) * reach
}

#[derive(Clone, Copy, Debug)]
enum Layout {
    /// Anywhere in a cube.
    Cube,
    /// Thin plants on flat ground, 700 m wide.
    Field,
    /// All at one point.
    Heap,
    /// Few places with many equal solids at each.
    Piles,
}

fn poses(layout: Layout, n: usize, seed: &mut u64) -> Vec<Transform> {
    (0..n)
        .map(|i| {
            let place = match layout {
                Layout::Cube => vector(seed, Vec3::splat(20.0)),
                Layout::Field => vector(seed, Vec3::new(350.0, 0.2, 350.0)),
                Layout::Heap => Vec3::new(1.0, -2.0, 3.0),
                Layout::Piles => Vec3::new((i % 5) as f64 * 4.0, 0.0, (i % 3) as f64 * 4.0),
            };
            let turn = match layout {
                Layout::Heap | Layout::Piles => Quat::IDENTITY,
                _ => Quat::from_axis_angle(Vec3::Y, 6.0 * number(seed)),
            };
            Transform::new(place, turn)
        })
        .collect()
}

fn model(layout: Layout, poses: &[Transform]) -> Model {
    let mut builder = ModelBuilder::new();
    let mesh = builder.add_mesh(TriMesh {
        vertices: vec![-Vec3::X, Vec3::X, Vec3::Y + Vec3::Z],
        indices: vec![[0, 1, 2]],
    });
    for (i, &pose) in poses.iter().enumerate() {
        let body = builder.add_body(BodyParams::new().with_pose(pose));
        let at = Transform::IDENTITY;
        match (layout, i % 4) {
            (Layout::Field, _) => builder.add_shape_cylinder(body, 0.4, 0.04, at),
            (_, 0) => builder.add_shape_trimesh(body, mesh, at),
            (_, 1) => builder.add_shape_box(body, Vec3::new(0.3, 0.5, 0.2), at),
            _ => builder.add_shape_sphere(body, 0.4, at),
        }
        .unwrap();
    }
    builder.build().unwrap()
}

fn rays(layout: Layout, poses: &[Transform], seed: &mut u64) -> (Vec<Vec3>, Vec<Vec3>) {
    let (far, near) = match layout {
        Layout::Field => (Vec3::new(360.0, 1.5, 360.0), Vec3::new(0.03, 0.2, 0.03)),
        _ => (Vec3::splat(25.0), Vec3::splat(0.2)),
    };
    (0..RAYS)
        .map(|k| {
            let from = vector(seed, far);
            let target = poses[k % poses.len()].position + vector(seed, near);
            (from, (target - from).normalize())
        })
        .unzip()
}

fn upload(engine: &Engine, state: &mut State, poses: &[Transform]) {
    state.body_q.host_mut().unwrap().copy_from_slice(poses);
    state
        .upload_to_device(engine.device().unwrap(), engine.queue().unwrap())
        .unwrap();
}

fn bits(hit: &RayHit) -> (Option<u32>, [u64; 7]) {
    let (p, n) = (hit.point, hit.normal);
    let numbers = [hit.t, p.x, p.y, p.z, n.x, n.y, n.z];
    (hit.shape_id, numbers.map(f64::to_bits))
}

fn caster(engine: &Engine, tree: SceneTree, interval: u32) -> Raycaster {
    let mut caster = Raycaster::new(engine, RAYS as u32).unwrap();
    let policy = SceneRebuildPolicy {
        interval,
        min_leaves: 2,
        tree,
        ..Default::default()
    };
    caster.set_scene_rebuild_policy(policy).unwrap();
    caster
}

#[test]
#[ignore = "requires GPU"]
fn trees_cut_at_gaps_give_the_same_hits_bit_for_bit() {
    let engine = Engine::new_gpu().unwrap();
    for layout in [Layout::Cube, Layout::Field, Layout::Heap, Layout::Piles] {
        for n in [2, 3, 64, 1000, 20_000] {
            let mut seed = n as u64;
            let start = poses(layout, n, &mut seed);
            let model = model(layout, &start);
            let mut state = model.state().unwrap();
            upload(&engine, &mut state, &start);
            let scene = SensorScene::from_model(&engine, &model, Default::default()).unwrap();
            let mut halves = caster(&engine, SceneTree::Halves, 0);
            // Every query rebuilds, only every third one, or only the first.
            let mut gaps = [1, 3, u32::MAX].map(|i| caster(&engine, SceneTree::Gaps, i));
            for frame in 0..4 {
                let now = match frame {
                    0 => start.clone(),
                    _ => poses(layout, n, &mut seed),
                };
                upload(&engine, &mut state, &now);
                let (from, along) = rays(layout, &now, &mut seed);
                let cast = |caster: &mut Raycaster| {
                    caster
                        .cast_scene(&engine, &scene, &state, &from, &along, 2000.0)
                        .unwrap()
                };
                let expected = cast(&mut halves);
                let found = expected.iter().filter(|h| h.shape_id.is_some()).count();
                assert!(found > 500, "{layout:?}, {n}: {found} hits");
                for caster in &mut gaps {
                    for (k, (a, b)) in expected.iter().zip(&cast(caster)).enumerate() {
                        assert_eq!(bits(a), bits(b), "{layout:?}, {n}, frame {frame}, ray {k}");
                    }
                }
            }
        }
    }
}

/// Fixed before the first run: a tree cut at gaps needs at most 0.7 of the box tests of a fresh
/// one in halves where solids lie apart. No ray may visit a box twice.
#[test]
#[ignore = "requires GPU"]
fn trees_cut_at_gaps_need_fewer_box_tests() {
    let engine = Engine::new_gpu().unwrap();
    for layout in [Layout::Cube, Layout::Field, Layout::Heap] {
        let n = 20_000;
        let mut seed = 5;
        let start = poses(layout, n, &mut seed);
        let model = model(layout, &start);
        let mut state = model.state().unwrap();
        upload(&engine, &mut state, &start);
        let scene = SensorScene::from_model(&engine, &model, Default::default()).unwrap();
        let (from, along) = rays(layout, &start, &mut seed);
        let tests = |tree| {
            caster(&engine, tree, 1)
                .count_scene_tests(&engine, &scene, &state, &from, &along, 2000.0)
                .unwrap()
        };
        let (halves, gaps) = (tests(SceneTree::Halves), tests(SceneTree::Gaps));
        let mean = |t: &[[u32; 2]]| t.iter().map(|t| f64::from(t[0])).sum::<f64>() / RAYS as f64;
        println!(
            "{layout:?}: {:.1} box tests per ray in halves, {:.1} cut at gaps",
            mean(&halves),
            mean(&gaps)
        );
        assert!(gaps.iter().all(|t| (t[0] as usize) < 2 * n));
        if !matches!(layout, Layout::Heap) {
            assert!(mean(&gaps) <= 0.7 * mean(&halves), "{layout:?}");
        }
    }
}
