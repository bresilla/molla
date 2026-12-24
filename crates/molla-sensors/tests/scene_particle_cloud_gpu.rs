//! Sensor scenes trace particle clouds of caller-owned position buffers: analytic sphere
//! hits and ids around rigid shapes, buffer swaps and in-place writes without a scene
//! rebuild, and `molla-granular` sand seen by a camera and by rays from 8 m away, checked
//! against a double-precision trace of the read-back grains.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::BodyId;
use molla_granular::{GranularConfig, GranularMaterial, GranularWorld, MaterialId};
use molla_math::{Real, Transform, Vec3};
use molla_sensors::{
    CameraChannels, Intrinsics, ParticleCloud, Raycaster, SensorScene, SensorSceneOptions,
    TiledCamera, TiledCameraConfig,
};
use molla_sim::{Model, ModelBuilder, State};
use std::sync::Mutex;
use wgpu::util::DeviceExt;

static GPU: Mutex<()> = Mutex::new(());

const BOX_CENTER: Vec3 = Vec3::new(-2.0, 0.5, 0.0);
const RADIUS: f32 = 0.1;
/// Five traced particles, then one past the cloud count.
const CLOUD: [[f32; 3]; 6] = [
    [0.0, 0.5, 0.0],
    [0.5, 0.5, 0.0],
    [1.0, 0.2, 0.0],
    [-2.0, 1.3, 0.0],
    [-2.8, 0.5, 0.0],
    [3.0, 0.5, 0.0],
];

/// Ground plane (shape 0) and a unit box (shape 1).
fn model(with_box: bool) -> Model {
    let mut b = ModelBuilder::new();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    if with_box {
        b.add_shape_box(
            BodyId::NONE,
            Vec3::splat(0.5),
            Transform::from_translation(BOX_CENTER),
        )
        .unwrap();
    }
    b.build().unwrap()
}

fn setup(engine: &Engine, with_box: bool, clouds: u32) -> (State, SensorScene) {
    let model = model(with_box);
    let mut state = model.state().unwrap();
    state
        .upload_to_device(engine.device().unwrap(), engine.queue().unwrap())
        .unwrap();
    let options = SensorSceneOptions {
        particle_clouds: clouds,
        ..Default::default()
    };
    (
        state,
        SensorScene::from_model(engine, &model, options).unwrap(),
    )
}

fn words(points: &[[f32; 3]]) -> Vec<[f32; 4]> {
    points.iter().map(|p| [p[0], p[1], p[2], 7.0]).collect()
}

fn positions(engine: &Engine, points: &[[f32; 3]], capacity: usize) -> wgpu::Buffer {
    let mut contents = words(points);
    contents.resize(capacity, [0.0; 4]);
    engine
        .device()
        .unwrap()
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test cloud"),
            contents: bytemuck::cast_slice(&contents),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        })
}

fn cloud(positions: &wgpu::Buffer, count: u32, radius: f32) -> Option<ParticleCloud> {
    Some(ParticleCloud {
        positions: positions.clone(),
        count,
        radius,
        world: -1,
    })
}

#[test]
#[ignore = "requires GPU"]
fn rays_hit_cloud_spheres_at_analytic_distances_and_ids() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let (state, mut scene) = setup(&engine, true, 2);
    assert_eq!(scene.shape_id_count(), 4);
    assert_eq!(scene.deformable_shapes(), None);
    let (a, b) = (
        scene.particle_cloud_shape(0).unwrap(),
        scene.particle_cloud_shape(1).unwrap(),
    );
    assert_eq!((a, b), (2, 3));
    assert_eq!(scene.particle_cloud_shape(2), None);
    let first = positions(&engine, &CLOUD, 64);
    scene
        .set_particle_cloud(0, cloud(&first, 5, RADIUS))
        .unwrap();
    let second = positions(&engine, &[[0.0, 0.5, 2.0]], 1);
    scene.set_particle_cloud(1, cloud(&second, 1, 0.2)).unwrap();
    let graze = (0.01 as Real - 0.0025).sqrt();
    let down = -Vec3::Y;
    let rays = [
        (Vec3::new(0.0, 3.0, 0.0), down, a, 2.4, Vec3::Y),
        (Vec3::new(0.5, 0.5, 4.0), -Vec3::Z, a, 3.9, Vec3::Z),
        (Vec3::new(-5.0, 0.5, 0.0), Vec3::X, a, 2.1, -Vec3::X),
        (Vec3::new(-2.0, 3.0, 0.0), down, a, 1.6, Vec3::Y),
        (Vec3::new(-2.0, 3.0, 0.3), down, 1, 2.0, Vec3::Y),
        (Vec3::new(3.0, 3.0, 0.0), down, 0, 3.0, Vec3::Y),
        (Vec3::new(0.0, 0.5, 4.0), -Vec3::Z, b, 1.8, Vec3::Z),
        (Vec3::new(0.0, 0.5, -4.0), Vec3::Z, a, 3.9, -Vec3::Z),
        (
            Vec3::new(1.05, 3.0, 0.0),
            down,
            a,
            2.8 - graze,
            Vec3::new(0.5, graze / 0.1, 0.0),
        ),
    ];
    let origins: Vec<Vec3> = rays.iter().map(|r| r.0).collect();
    let directions: Vec<Vec3> = rays.iter().map(|r| r.1).collect();
    let mut caster = Raycaster::new(&engine, 16).unwrap();
    let hits = caster
        .cast_scene(&engine, &scene, &state, &origins, &directions, 50.0)
        .unwrap();
    for (hit, &(o, d, id, t, n)) in hits.iter().zip(&rays) {
        assert_eq!(hit.shape_id, Some(id), "ray {o} {d}");
        assert!((hit.t - t).abs() < 1e-4, "ray {o} {d}: t {} vs {t}", hit.t);
        assert!(
            (hit.normal - n).length() < 1e-4,
            "ray {o} {d}: {}",
            hit.normal
        );
        assert!((hit.point - (o + d * t)).length() < 1e-4);
    }
    for id in [a, b] {
        assert_eq!(scene.resolve_body(scene.stamp(), id).unwrap(), BodyId::NONE);
    }
    assert_eq!(hits[0].body_id, BodyId::NONE);
    assert!(scene.resolve_body(scene.stamp(), 4).is_err());
    scene.set_particle_cloud(1, None).unwrap();
    let hits = caster
        .cast_scene(&engine, &scene, &state, &origins, &directions, 50.0)
        .unwrap();
    assert_eq!(hits[6].shape_id, Some(a));
    assert!((hits[6].t - 3.9).abs() < 1e-4, "{}", hits[6].t);
    assert!(
        scene
            .set_particle_cloud(2, cloud(&first, 1, RADIUS))
            .is_err()
    );
    assert!(
        scene
            .set_particle_cloud(0, cloud(&first, 65, RADIUS))
            .is_err()
    );
    assert!(scene.set_particle_cloud(0, cloud(&first, 5, 0.0)).is_err());
    assert!(
        scene
            .set_particle_cloud(0, cloud(&first, 5, f32::NAN))
            .is_err()
    );
    let uniform = engine
        .device()
        .unwrap()
        .create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
    assert!(
        scene
            .set_particle_cloud(0, cloud(&uniform, 1, RADIUS))
            .is_err()
    );
    assert!(scene.particle_cloud(0).is_some_and(|c| c.count == 5));
}

#[test]
#[ignore = "requires GPU"]
fn clouds_follow_their_buffers_without_rebuilding_the_scene() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let (state, mut scene) = setup(&engine, true, 1);
    let id = scene.particle_cloud_shape(0).unwrap();
    let front = positions(&engine, &[[0.0, 0.5, 0.0]], 4);
    let back = positions(&engine, &[[0.0, 1.5, 0.0], [0.7, 0.5, 0.0]], 4);
    let origins = [Vec3::new(0.0, 3.0, 0.0), Vec3::new(0.7, 3.0, 0.0)];
    let directions = [-Vec3::Y, -Vec3::Y];
    let mut caster = Raycaster::new(&engine, 4).unwrap();
    let mut expect = |scene: &SensorScene, want: [(u32, Real); 2]| {
        let hits = caster
            .cast_scene(&engine, scene, &state, &origins, &directions, 50.0)
            .unwrap();
        for (hit, (shape, t)) in hits.iter().zip(want) {
            assert_eq!(hit.shape_id, Some(shape), "{want:?}");
            assert!((hit.t - t).abs() < 1e-4, "{} vs {t}", hit.t);
        }
        caster.query_stats().scene_builds
    };
    expect(&scene, [(0, 3.0), (0, 3.0)]);
    scene
        .set_particle_cloud(0, cloud(&front, 1, RADIUS))
        .unwrap();
    expect(&scene, [(id, 2.4), (0, 3.0)]);
    scene
        .set_particle_cloud(0, cloud(&back, 2, RADIUS))
        .unwrap();
    expect(&scene, [(id, 1.4), (id, 2.4)]);
    scene
        .set_particle_cloud(0, cloud(&back, 1, RADIUS))
        .unwrap();
    expect(&scene, [(id, 1.4), (0, 3.0)]);
    let queue = engine.queue().unwrap();
    queue.write_buffer(&front, 0, bytemuck::cast_slice(&words(&[[0.0, 2.0, 0.0]])));
    scene
        .set_particle_cloud(0, cloud(&front, 1, RADIUS))
        .unwrap();
    expect(&scene, [(id, 0.9), (0, 3.0)]);
    queue.write_buffer(&front, 0, bytemuck::cast_slice(&words(&[[0.7, 0.5, 0.0]])));
    expect(&scene, [(0, 3.0), (id, 2.4)]);
    scene
        .set_particle_cloud(0, cloud(&front, 0, RADIUS))
        .unwrap();
    expect(&scene, [(0, 3.0), (0, 3.0)]);
    scene
        .set_particle_cloud(0, cloud(&back, 2, RADIUS))
        .unwrap();
    expect(&scene, [(id, 1.4), (id, 2.4)]);
    let mut many: Vec<[f32; 3]> = (0..2000)
        .map(|i| [5.0 + 0.01 * i as f32, -10.0, 0.0])
        .collect();
    many[1500] = [0.7, 0.5, 0.0];
    let wide = positions(&engine, &many, 2048);
    scene
        .set_particle_cloud(0, cloud(&wide, 2000, RADIUS))
        .unwrap();
    expect(&scene, [(0, 3.0), (id, 2.4)]);
    scene.set_particle_cloud(0, None).unwrap();
    assert_eq!(expect(&scene, [(0, 3.0), (0, 3.0)]), 1);
    scene
        .set_particle_cloud(0, cloud(&back, 2, RADIUS))
        .unwrap();
    scene.replace_model(&engine, &model(true)).unwrap();
    assert_eq!(scene.particle_cloud_shape(0), Some(id));
    expect(&scene, [(id, 1.4), (id, 2.4)]);
}

/// Distance below which a grain silhouette passing a ray counts as grazing.
const GRAZE: f64 = 2e-6;

/// Nearest hit `(id, t)` of the ground and the grains in double precision, and whether a
/// grain silhouette passes within `GRAZE` of the ray, where single precision may disagree.
fn reference(
    o: Vec3,
    d: Vec3,
    grains: &[[f32; 3]],
    radius: f64,
    id: u32,
) -> (Option<(u32, f64)>, bool) {
    let mut best = (d.y < 0.0).then(|| (0, -o.y / d.y));
    let mut grazing = false;
    for g in grains {
        let oc = o - Vec3::new(f64::from(g[0]), f64::from(g[1]), f64::from(g[2]));
        let b = oc.dot(d);
        if b > 0.0 {
            continue;
        }
        let perpendicular = (oc - d * b).length();
        grazing |= (perpendicular - radius).abs() < GRAZE;
        if perpendicular < radius {
            let t = -b - (radius * radius - perpendicular * perpendicular).sqrt();
            if best.is_none_or(|(_, s)| t < s) {
                best = Some((id, t));
            }
        }
    }
    (best, grazing)
}

/// Count rays whose GPU hit differs from the reference by more than `tol`, ignoring grazing
/// rays; returns (mismatches, grazing rays, cloud hits).
fn compare(
    rays: impl Iterator<Item = (Vec3, Vec3, Option<u32>, Real)>,
    grains: &[[f32; 3]],
    radius: f64,
    id: u32,
    tol: f64,
) -> (usize, usize, usize) {
    let (mut wrong, mut grazing, mut sand) = (0, 0, 0);
    for (o, d, shape, t) in rays {
        let (want, graze) = reference(o, d, grains, radius, id);
        let same = match (want, shape) {
            (Some((w, s)), Some(got)) => w == got && (t - s).abs() < tol,
            (None, None) => true,
            _ => false,
        };
        sand += usize::from(shape == Some(id));
        match (same, graze) {
            (true, _) => {}
            (false, true) => grazing += 1,
            (false, false) => {
                if wrong < 5 {
                    eprintln!("ray {o} {d}: gpu {shape:?} {t}, reference {want:?}");
                }
                wrong += 1;
            }
        }
    }
    (wrong, grazing, sand)
}

#[test]
#[ignore = "requires GPU"]
fn granular_sand_seen_by_a_camera_and_from_eight_meters() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = molla_granular::engine().unwrap();
    let mut config = GranularConfig::new([-0.2, 0.0, -0.2], [0.2, 0.2, 0.2]);
    config.cell_size = 0.01;
    config.max_particles = 1 << 14;
    let mut world = GranularWorld::new(&engine, config, GranularMaterial::dry_sand()).unwrap();
    world
        .spawn_box(
            [-0.04, 0.005, -0.04],
            [0.04, 0.065, 0.04],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    for _ in 0..10 {
        world.step(1.0 / 60.0).unwrap();
    }
    let grains = world.read_positions().unwrap();
    let radius = world.config().particle_spacing() * 0.5;
    assert!(grains.len() > 2000, "{} grains", grains.len());
    let (state, mut scene) = setup(&engine, false, 1);
    let id = scene.particle_cloud_shape(0).unwrap();
    scene
        .set_particle_cloud(
            0,
            Some(ParticleCloud {
                positions: world.position_buffer().clone(),
                count: world.particle_count(),
                radius,
                world: -1,
            }),
        )
        .unwrap();
    let radius = f64::from(radius);

    let (width, height) = (64, 48);
    let config = TiledCameraConfig {
        width,
        height,
        channels: CameraChannels::DEPTH | CameraChannels::SHAPE_INDEX,
        intrinsics: Some(Intrinsics {
            fx: 220.0,
            fy: 220.0,
            cx: 32.0,
            cy: 24.0,
        }),
        ..Default::default()
    };
    let mut camera = TiledCamera::new(&engine, config, 1).unwrap();
    camera
        .set_camera_look_at(
            0,
            Vec3::new(0.2, 0.18, 0.2),
            Vec3::new(0.0, 0.02, 0.0),
            Vec3::Y,
        )
        .unwrap();
    camera.dispatch_scene(&engine, &scene, &state).unwrap();
    let depth = camera.download_depth(&engine).unwrap().to_vec();
    let shape = camera.download_shape_index(&engine).unwrap().to_vec();
    let pose = camera.poses_host().unwrap()[0];
    let projection = config.camera_model();
    let pixels = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
    let rays = pixels.map(|(x, y)| {
        let i = camera.pixel_index(0, x, y);
        let d = pose.rotation * projection.pixel_direction(x, y);
        (
            pose.position,
            d,
            (shape[i] != u32::MAX).then_some(shape[i]),
            depth[i],
        )
    });
    let (wrong, grazing, sand) = compare(rays, &grains, radius, id, 1e-5);
    eprintln!("camera: {sand} sand pixels, {grazing} grazing, {wrong} wrong");
    assert_eq!(wrong, 0);
    assert!(
        grazing * 100 <= (width * height) as usize,
        "{grazing} grazing"
    );
    assert!(sand * 4 >= (width * height) as usize, "{sand} sand pixels");

    let (columns, rows) = (40, 30);
    let origins: Vec<Vec3> = (0..rows)
        .flat_map(|j| {
            (0..columns).map(move |i| {
                Vec3::new(
                    8.0,
                    0.002 + 0.04 * Real::from(j) / Real::from(rows),
                    -0.05 + 0.1 * Real::from(i) / Real::from(columns),
                )
            })
        })
        .collect();
    let directions = vec![-Vec3::X; origins.len()];
    let mut caster = Raycaster::new(&engine, origins.len() as u32).unwrap();
    let hits = caster
        .cast_scene(&engine, &scene, &state, &origins, &directions, 50.0)
        .unwrap();
    let rays = hits
        .iter()
        .zip(&origins)
        .map(|(hit, &o)| (o, -Vec3::X, hit.shape_id, hit.t));
    let (wrong, grazing, sand) = compare(rays, &grains, radius, id, 2e-5);
    eprintln!("8 m rays: {sand} sand hits, {grazing} grazing, {wrong} wrong");
    assert_eq!(wrong, 0);
    assert!(grazing * 100 <= origins.len(), "{grazing} grazing");
    assert!(sand * 2 >= origins.len(), "{sand} sand hits");
}
