//! Three worlds overlap at one origin over a shared ground and pillar. Rays, cameras and
//! LiDAR scans of a world see that world and the shared shapes only, hit for hit equal to a
//! CPU cast of a scene that holds nothing else, and world -1 sees every world. Each world
//! has rigid shapes, world 1 a mesh and a particle cloud, world 2 free particles and world 0
//! a cloth, so every kernel on the scene and model paths filters.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_math::{Real, Transform, Vec3};
use molla_sensors::readback::{ReadbackConfig, ReadbackRing, ReadbackStamp};
use molla_sensors::{
    CameraChannels, CpuRaycaster, Intrinsics, LidarBatch, LidarScan, NearestHit, ParticleCloud,
    RayFilter, RayHit, RayQuery, Raycaster, RigidRays, ScanMetadata, SensorCommandBatch,
    SensorFramePoolConfig, SensorScene, SensorSceneOptions, TiledCamera, TiledCameraConfig,
    body_world, cast_host, shape_world,
};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc, ColliderGeometry, RigidScene};
use molla_sim::{BodyParams, INVALID_VERT, Model, ModelBuilder, State, TriMesh};
use std::sync::Mutex;
use std::time::Duration;
use wgpu::util::DeviceExt;

static GPU: Mutex<()> = Mutex::new(());

const EYE: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const RANGE: Real = 12.0;
const TOLERANCE: Real = 2e-4;
const PARTICLE_RADIUS: Real = 0.25;
const PARTICLES: [Vec3; 3] = [
    Vec3::new(-2.5, 0.75, 0.0),
    Vec3::new(-2.5, 0.75, 0.5),
    Vec3::new(-2.5, 0.55, -0.5),
];
const CLOUD_WORLD: i32 = 1;
const CLOUD_RADIUS: f32 = 0.2;
const CLOUD: [[f32; 3]; 3] = [[0.3, 0.6, 2.6], [-0.3, 0.75, 2.5], [0.0, 0.45, 2.7]];
const CLOTH_CORNER: Vec3 = Vec3::new(-0.6, 0.3, 2.2);
const WORLDS: [i32; 4] = [0, 1, 2, -1];

#[derive(Clone)]
enum Solid {
    Plane,
    Cuboid(Vec3),
    Ball(Real),
    Capsule(Real, Real),
    Mesh(TriMesh),
}

/// Rigid shapes: world (-1 shared), centre and geometry.
fn rigid() -> Vec<(i32, Vec3, Solid)> {
    vec![
        (-1, Vec3::ZERO, Solid::Plane),
        (
            -1,
            Vec3::new(0.0, 1.0, -5.0),
            Solid::Cuboid(Vec3::new(0.3, 1.0, 0.3)),
        ),
        (0, Vec3::new(3.0, 0.6, 0.0), Solid::Cuboid(Vec3::splat(0.6))),
        (1, Vec3::new(2.5, 0.8, 0.3), Solid::Ball(0.7)),
        (1, Vec3::new(-3.0, 0.6, 0.0), Solid::Mesh(box_mesh(0.5))),
        (2, Vec3::new(0.25, 1.0, -2.5), Solid::Capsule(0.6, 0.4)),
    ]
}

fn box_mesh(h: Real) -> TriMesh {
    let mut mesh = TriMesh::new();
    mesh.vertices = (0..8)
        .map(|i| {
            let s = |bit: i32| if i & bit == 0 { -h } else { h };
            Vec3::new(s(1), s(2), s(4))
        })
        .collect();
    mesh.indices = vec![
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ];
    mesh
}

/// Shapeless mount bodies 0, 1 and 2 at the eye in worlds 0, 1 and 2, then the rigid
/// shapes, world 2 particles and a world 0 cloth.
fn model() -> Model {
    let mut b = ModelBuilder::new();
    for w in 0..3 {
        b.add_body(
            BodyParams::new()
                .with_pose(Transform::from_translation(EYE))
                .with_world(WorldId(w)),
        );
    }
    for (world, at, solid) in rigid() {
        let (body, pose) = if world < 0 {
            (BodyId::NONE, Transform::from_translation(at))
        } else {
            let params = BodyParams::new()
                .with_pose(Transform::from_translation(at))
                .with_world(WorldId(world as u32));
            (b.add_body(params), Transform::IDENTITY)
        };
        match solid {
            Solid::Plane => b.add_shape_plane(body, Vec3::Y, pose),
            Solid::Cuboid(half) => b.add_shape_box(body, half, pose),
            Solid::Ball(r) => b.add_shape_sphere(body, r, pose),
            Solid::Capsule(half_height, r) => b.add_shape_capsule(body, half_height, r, pose),
            Solid::Mesh(mesh) => {
                let id = b.add_mesh(mesh);
                b.add_shape_trimesh(body, id, pose)
            }
        }
        .unwrap();
    }
    for p in PARTICLES {
        b.add_particle(p, 1.0, PARTICLE_RADIUS, WorldId(2));
    }
    b.add_cloth_grid(
        CLOTH_CORNER,
        Vec3::X * 1.2,
        Vec3::Y * 0.8,
        4,
        3,
        0.05,
        0.02,
        5.0e-6,
        0.1,
        WorldId(0),
    );
    b.build().unwrap()
}

fn cloth_triangles(model: &Model, state: &State) -> Vec<[Vec3; 3]> {
    let q = state.particle_q.host().unwrap();
    model
        .soft_surface_tris
        .iter()
        .filter(|t| !t.contains(&INVALID_VERT))
        .map(|t| t.map(|v| q[v as usize]))
        .collect()
}

/// CPU scene of every shape a ray of `world` sees; deformables as balls and triangles.
fn cpu_scene(model: &Model, state: &State, world: i32, deformables: bool) -> RigidScene {
    let sees = |w: i32| world < 0 || w < 0 || w == world;
    let mut scene = RigidScene::new().unwrap();
    let mut add = |at: Vec3, geometry: ColliderGeometry| {
        let body = scene
            .insert_body(BodyDesc {
                kind: BodyKind::Fixed,
                params: BodyParams::new().with_pose(Transform::from_translation(at)),
                ..Default::default()
            })
            .unwrap();
        let mut desc = ColliderDesc::new(geometry);
        desc.parent = Some(body);
        scene.insert_collider(desc).unwrap();
    };
    for (_, at, solid) in rigid().into_iter().filter(|r| sees(r.0)) {
        let geometry = match solid {
            Solid::Plane => ColliderGeometry::Plane { normal: Vec3::Y },
            Solid::Cuboid(half_extents) => ColliderGeometry::Cuboid { half_extents },
            Solid::Ball(radius) => ColliderGeometry::Ball { radius },
            Solid::Capsule(half_height, radius) => ColliderGeometry::Capsule {
                half_height,
                radius,
            },
            Solid::Mesh(mesh) => ColliderGeometry::TriMesh(mesh),
        };
        add(at, geometry);
    }
    if !deformables {
        return scene;
    }
    if sees(2) {
        for p in PARTICLES {
            add(
                p,
                ColliderGeometry::Ball {
                    radius: PARTICLE_RADIUS,
                },
            );
        }
    }
    if sees(CLOUD_WORLD) {
        for c in CLOUD {
            let at = Vec3::new(c[0].into(), c[1].into(), c[2].into());
            add(
                at,
                ColliderGeometry::Ball {
                    radius: CLOUD_RADIUS.into(),
                },
            );
        }
    }
    if sees(0) {
        for [v0, v1, v2] in cloth_triangles(model, state) {
            add(Vec3::ZERO, ColliderGeometry::Triangle { v0, v1, v2 });
        }
    }
    scene
}

fn cpu_cast(scene: &RigidScene, origins: &[Vec3], directions: &[Vec3]) -> Vec<NearestHit> {
    let mut caster = CpuRaycaster::default();
    RigidRays {
        scene,
        caster: &mut caster,
    }
    .cast(origins, directions, RANGE)
    .unwrap()
}

struct Setup {
    engine: Engine,
    model: Model,
    state: State,
    scene: SensorScene,
}

fn setup() -> Setup {
    let engine = Engine::new_gpu().unwrap();
    let mut model = model();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    let mut state = model.state().unwrap();
    state.upload_to_device(device, queue).unwrap();
    let options = SensorSceneOptions {
        particle_clouds: 1,
        ..Default::default()
    };
    let mut scene = SensorScene::from_model(&engine, &model, options).unwrap();
    let contents: Vec<[f32; 4]> = CLOUD.iter().map(|c| [c[0], c[1], c[2], 0.0]).collect();
    let positions = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("world cloud"),
        contents: bytemuck::cast_slice(&contents),
        usage: wgpu::BufferUsages::STORAGE,
    });
    scene
        .set_particle_cloud(
            0,
            Some(ParticleCloud {
                positions,
                count: CLOUD.len() as u32,
                radius: CLOUD_RADIUS,
                world: CLOUD_WORLD,
            }),
        )
        .unwrap();
    Setup {
        engine,
        model,
        state,
        scene,
    }
}

/// World of a scene shape id: rigid shapes from the model, then cloth, particles, cloud.
fn hit_world(setup: &Setup, shape: u32) -> i32 {
    let count = setup.model.shape_count as u32;
    if shape < count {
        return shape_world(&setup.model, shape as usize);
    }
    let layer = setup.scene.deformable_shapes().unwrap();
    if Some(shape) == layer.particles {
        2
    } else if layer.contains(shape) {
        0
    } else {
        assert_eq!(Some(shape), setup.scene.particle_cloud_shape(0));
        CLOUD_WORLD
    }
}

/// Rays around the eye at three elevations, one per degree of azimuth.
fn fan() -> (Vec<Vec3>, Vec<Vec3>) {
    let mut directions = Vec::new();
    for elevation in [-0.09_f64, -0.21, -0.35] {
        for k in 0..360 {
            let azimuth = (k as Real).to_radians();
            directions.push(Vec3::new(
                elevation.cos() * azimuth.cos(),
                elevation.sin(),
                elevation.cos() * azimuth.sin(),
            ));
        }
    }
    (vec![EYE; directions.len()], directions)
}

/// Checks one world's GPU hits against the CPU and counts hits per hit world (0, 1, 2, shared).
fn compare(
    setup: &Setup,
    world: i32,
    gpu: impl Iterator<Item = (Option<u32>, Real)>,
    cpu: &[NearestHit],
    what: &str,
) -> [usize; 4] {
    let mut seen = [0; 4];
    for (i, ((shape, t), host)) in gpu.zip(cpu).enumerate() {
        assert_eq!(
            shape.is_some(),
            host.t.is_finite(),
            "{what} world {world} ray {i}: gpu {shape:?} at {t}, cpu {}",
            host.t
        );
        let Some(shape) = shape else { continue };
        assert!(
            (t - host.t).abs() <= TOLERANCE,
            "{what} world {world} ray {i}: gpu {t}, cpu {}",
            host.t
        );
        let w = hit_world(setup, shape);
        assert!(
            world < 0 || w < 0 || w == world,
            "{what} world {world} ray {i} hit shape {shape} of world {w}"
        );
        seen[if w < 0 { 3 } else { w as usize }] += 1;
    }
    seen
}

fn hits(hits: &[RayHit]) -> impl Iterator<Item = (Option<u32>, Real)> + '_ {
    hits.iter().map(|h| (h.shape_id, h.t))
}

#[test]
#[ignore = "requires GPU"]
fn rays_of_a_world_see_it_and_shared_shapes_on_scene_and_model_paths() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let setup = setup();
    let (engine, scene, state) = (&setup.engine, &setup.scene, &setup.state);
    let (origins, directions) = fan();
    let n = origins.len();
    let mut caster = Raycaster::new(engine, n as u32).unwrap();
    let legacy = caster
        .cast_scene(engine, scene, state, &origins, &directions, RANGE)
        .unwrap();
    let mut per_world = Vec::new();
    for world in WORLDS {
        let worlds = vec![RayFilter::world(world); n];
        let gpu = caster
            .cast_scene_in(engine, scene, state, &origins, &directions, &worlds, RANGE)
            .unwrap();
        let cpu = cpu_cast(
            &cpu_scene(&setup.model, state, world, true),
            &origins,
            &directions,
        );
        let seen = compare(&setup, world, hits(&gpu), &cpu, "scene");
        eprintln!("scene world {world:2}: hits by world 0/1/2/shared {seen:?}");
        if world >= 0 {
            assert!(seen[world as usize] >= 20, "world {world} sees itself");
        } else {
            assert!(seen.iter().all(|&s| s >= 20), "world -1 sees all: {seen:?}");
            for (a, b) in gpu.iter().zip(&legacy) {
                assert_eq!((a.shape_id, a.t.to_bits()), (b.shape_id, b.t.to_bits()));
            }
        }
        per_world.push(gpu);
    }
    let mixed: Vec<RayFilter> = (0..n).map(|i| RayFilter::world(WORLDS[i % 4])).collect();
    let gpu = caster
        .cast_scene_in(engine, scene, state, &origins, &directions, &mixed, RANGE)
        .unwrap();
    for (i, hit) in gpu.iter().enumerate() {
        let own = &per_world[i % 4][i];
        assert_eq!(
            (hit.shape_id, hit.t.to_bits()),
            (own.shape_id, own.t.to_bits())
        );
    }
    let mut pool = caster
        .output_pool(
            engine,
            SensorFramePoolConfig {
                slots: 1,
                max_total_bytes: 1 << 20,
            },
        )
        .unwrap();
    let mut commands = SensorCommandBatch::new(engine).unwrap();
    let receipt = caster
        .encode_scene_in(
            &mut commands,
            engine,
            scene,
            state,
            &origins,
            &directions,
            &mixed,
            RANGE,
            &mut pool,
            ReadbackStamp::default(),
        )
        .unwrap()
        .unwrap();
    let submitted = commands.submit().unwrap();
    let frame = submitted.frame(&receipt.frame).unwrap();
    let bytes = n as u64 * 16;
    let mut ring = ReadbackRing::new(
        engine,
        ReadbackConfig {
            slots: 1,
            bytes_per_slot: bytes,
            max_total_bytes: bytes,
        },
    )
    .unwrap();
    let sources = [
        frame
            .channel::<Real>(2)
            .unwrap()
            .readback_source(0..n)
            .unwrap(),
        frame
            .channel::<i32>(3)
            .unwrap()
            .readback_source(0..n)
            .unwrap(),
    ];
    let ticket = ring.try_enqueue(&sources, frame.stamp()).unwrap().unwrap();
    let encoded = ring.wait(&ticket, Duration::from_secs(30)).unwrap();
    let distance = encoded.channel::<Real>(0).unwrap();
    let shape = encoded.channel::<i32>(1).unwrap();
    for (i, hit) in gpu.iter().enumerate() {
        assert_eq!(
            shape[i],
            hit.shape_id.map_or(-1, |s| s as i32),
            "encoded ray {i}"
        );
        if hit.shape_id.is_some() {
            assert!((distance[i] - hit.t).abs() <= 1e-6, "encoded ray {i}");
        }
    }

    let model = &setup.model;
    for world in WORLDS {
        let worlds = vec![RayFilter::world(world); n];
        let gpu = caster
            .cast_in(engine, model, state, &origins, &directions, &worlds, RANGE)
            .unwrap();
        let cpu = cpu_cast(
            &cpu_scene(model, state, world, false),
            &origins,
            &directions,
        );
        let seen = compare(&setup, world, hits(&gpu), &cpu, "model");
        eprintln!("model world {world:2}: hits by world 0/1/2/shared {seen:?}");
        if world >= 0 {
            assert!(seen[world as usize] >= 20, "world {world} sees itself");
        } else {
            assert!(seen.iter().all(|&s| s >= 20), "world -1 sees all: {seen:?}");
        }
    }

    let mut scene = setup.scene;
    assert!(
        caster
            .cast_scene_in(
                engine,
                &scene,
                state,
                &origins,
                &directions,
                &[RayFilter::world(0); 3],
                RANGE
            )
            .is_err()
    );
    for bad in [-2, molla_sensors::MAX_RAY_WORLD + 1] {
        let worlds = vec![RayFilter::world(bad); n];
        assert!(
            caster
                .cast_scene_in(engine, &scene, state, &origins, &directions, &worlds, RANGE)
                .is_err()
        );
        let mut cloud = scene.particle_cloud(0).unwrap().clone();
        cloud.world = bad;
        assert!(scene.set_particle_cloud(0, Some(cloud)).is_err());
    }
}

#[test]
#[ignore = "requires GPU"]
fn cameras_and_lidar_scans_take_their_world_from_the_mount_body() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let setup = setup();
    let (engine, model, scene, state) = (&setup.engine, &setup.model, &setup.scene, &setup.state);
    let mount_world = |world: i32| {
        if world < 0 {
            -1
        } else {
            body_world(model, BodyId(world as u32))
        }
    };
    let cpu: Vec<RigidScene> = WORLDS
        .iter()
        .map(|&w| cpu_scene(model, state, w, true))
        .collect();

    let (width, height) = (48, 32);
    let config = TiledCameraConfig {
        width,
        height,
        max_distance: RANGE as f32,
        channels: CameraChannels::DEPTH | CameraChannels::SHAPE_INDEX,
        intrinsics: Some(Intrinsics {
            fx: 20.0,
            fy: 20.0,
            cx: 24.0,
            cy: 16.0,
        }),
        ..Default::default()
    };
    let mut camera = TiledCamera::new(engine, config, 8).unwrap();
    for c in 0..8 {
        let ahead = if c < 4 { Vec3::X } else { Vec3::NEG_X };
        camera
            .set_camera_look_at(c, EYE, EYE + ahead * 3.0 - Vec3::Y * 0.6, Vec3::Y)
            .unwrap();
        camera
            .set_camera_world(c, mount_world(WORLDS[c % 4]))
            .unwrap();
    }
    assert!(camera.set_camera_world(8, 0).is_err());
    assert!(camera.set_camera_world(0, -2).is_err());
    camera.dispatch_scene(engine, scene, state).unwrap();
    let depth = camera.download_depth(engine).unwrap().to_vec();
    let shape = camera.download_shape_index(engine).unwrap().to_vec();
    let projection = config.camera_model();
    let mut totals = [[0usize; 4]; 4];
    for c in 0..8 {
        let world = WORLDS[c % 4];
        assert_eq!(camera.camera_world(c), Some(world));
        let pose = camera.poses_host().unwrap()[c];
        let pixels: Vec<(u32, u32)> = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .collect();
        let directions: Vec<Vec3> = pixels
            .iter()
            .map(|&(x, y)| pose.rotation * projection.pixel_ray(x, y).1)
            .collect();
        let origins = vec![pose.position; directions.len()];
        let host = cpu_cast(&cpu[c % 4], &origins, &directions);
        let gpu = pixels.iter().map(|&(x, y)| {
            let i = camera.pixel_index(c as u32, x, y);
            ((shape[i] != u32::MAX).then_some(shape[i]), depth[i])
        });
        let seen = compare(&setup, world, gpu, &host, "camera");
        eprintln!("camera {c} world {world:2}: pixels by world 0/1/2/shared {seen:?}");
        for (total, s) in totals[c % 4].iter_mut().zip(seen) {
            *total += s;
        }
    }

    for (k, total) in totals.iter().enumerate() {
        let world = WORLDS[k];
        if world >= 0 {
            assert!(
                total[world as usize] >= 30,
                "cameras of world {world}: {total:?}"
            );
        } else {
            assert!(
                total.iter().all(|&s| s >= 10),
                "world -1 cameras: {total:?}"
            );
        }
    }

    let mut grid = ScanMetadata::spinning(EYE, Vec3::X, Vec3::Y, 8, 120, (-0.4, -0.06), 10.0);
    grid.max_distance = RANGE;
    let scans: Vec<LidarScan> = WORLDS
        .iter()
        .enumerate()
        .map(|(i, &w)| LidarScan::grid(i as u64, grid.clone()).with_world(mount_world(w)))
        .collect();
    let rays: u32 = scans.iter().map(|s| s.ray_count().unwrap()).sum();
    let mut batch = LidarBatch::new(engine, 4, rays).unwrap();
    assert!(
        batch
            .dispatch_scene(engine, scene, state, &[scans[0].clone().with_world(-2)])
            .is_err()
    );
    let bytes = u64::from(rays) * 64;
    let mut ring = ReadbackRing::new(
        engine,
        ReadbackConfig {
            slots: 1,
            bytes_per_slot: bytes,
            max_total_bytes: bytes,
        },
    )
    .unwrap();
    let view = batch.dispatch_scene(engine, scene, state, &scans).unwrap();
    let ranges = view.scans.to_vec();
    let n = view.hits.ray_count;
    let ticket = ring
        .try_enqueue(
            &[
                view.hits.distance.readback_source(0..n).unwrap(),
                view.hits.shape.readback_source(0..n).unwrap(),
            ],
            ReadbackStamp::default(),
        )
        .unwrap()
        .unwrap();
    let frame = ring.wait(&ticket, Duration::from_secs(30)).unwrap();
    let distance = frame.channel::<Real>(0).unwrap();
    let shapes = frame.channel::<i32>(1).unwrap();
    for (k, range) in ranges.iter().enumerate() {
        let world = WORLDS[k];
        assert_eq!(range.scan.world, world);
        let mut caster = CpuRaycaster::default();
        let host = cast_host(
            &range.scan.clone().with_world(-1),
            &mut RigidRays {
                scene: &cpu[k],
                caster: &mut caster,
            },
        )
        .unwrap();
        let rays = range.ray_offset as usize..(range.ray_offset + range.ray_count) as usize;
        let gpu = rays.map(|i| ((shapes[i] >= 0).then_some(shapes[i] as u32), distance[i]));
        let seen = compare(&setup, world, gpu, &host.hits, "lidar");
        eprintln!("lidar world {world:2}: returns by world 0/1/2/shared {seen:?}");
        if world >= 0 {
            assert!(seen[world as usize] >= 20, "scan of world {world} sees it");
        } else {
            assert!(
                seen.iter().all(|&s| s >= 20),
                "world -1 scan sees all: {seen:?}"
            );
        }
    }
}
