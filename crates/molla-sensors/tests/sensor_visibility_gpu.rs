//! Sensor visibility on the GPU against closed forms. A mesh box A and a box B ride bodies 0
//! and 1 in front of the eye, static walls close both directions and a cloth and a particle
//! cloud hang behind the eye. Rays that exclude a body pass through its shapes on the scene
//! and model paths, shapes whose sensor mask misses a query's view mask vanish from rays,
//! cameras, camera shadows and LiDAR scans, and every hit lands where the slab, plane or
//! sphere intersection of the remaining solids puts it.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_math::{Real, Transform, Vec3};
use molla_sensors::readback::{ReadbackConfig, ReadbackRing, ReadbackStamp};
use molla_sensors::{
    CameraChannels, CameraLight, CameraLights, Intrinsics, LidarBatch, LidarScan, MAX_RAY_EXCLUDE,
    ParticleCloud, RayFilter, RayHit, RayQuery, Raycaster, ScanMetadata, SceneRays, SensorScene,
    SensorSceneOptions, TiledCamera, TiledCameraConfig,
};
use molla_sim::{BodyParams, Model, ModelBuilder, State, TriMesh};
use std::sync::Mutex;
use std::time::Duration;
use wgpu::util::DeviceExt;

static GPU: Mutex<()> = Mutex::new(());

const EYE: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const RANGE: Real = 12.0;
const HALF: Real = 0.3;
const TOLERANCE: Real = 2e-4;
/// Box centres: A on body 0, B on body 1, then the static walls ahead and behind.
const BOXES: [Vec3; 4] = [
    Vec3::new(2.0, 1.0, 0.0),
    Vec3::new(4.0, 1.0, 0.0),
    Vec3::new(6.0, 1.0, 0.0),
    Vec3::new(-4.0, 1.0, 0.0),
];
const CLOTH_X: Real = -1.0;
const CLOUD_AT: Vec3 = Vec3::new(-2.0, 1.0, 0.0);
const CLOUD_RADIUS: f32 = 0.2;
const A: BodyId = BodyId(0);
const B: BodyId = BodyId(1);

/// Solids of the layout in shape-id order: A, B, the two walls, the cloth, the cloud.
const SOLIDS: usize = 6;
const CLOTH: usize = 4;
const CLOUD: usize = 5;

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

fn model() -> Model {
    let mut b = ModelBuilder::new();
    let body = |at: Vec3| {
        BodyParams::new()
            .with_pose(Transform::from_translation(at))
            .with_world(WorldId(0))
    };
    let a = b.add_body(body(BOXES[0]));
    let mesh = b.add_mesh(box_mesh(HALF));
    b.add_shape_trimesh(a, mesh, Transform::IDENTITY).unwrap();
    let bb = b.add_body(body(BOXES[1]));
    b.add_shape_box(bb, Vec3::splat(HALF), Transform::IDENTITY)
        .unwrap();
    for at in &BOXES[2..] {
        b.add_shape_box(
            BodyId::NONE,
            Vec3::splat(HALF),
            Transform::from_translation(*at),
        )
        .unwrap();
    }
    b.add_cloth_grid(
        Vec3::new(CLOTH_X, 0.5, -0.5),
        Vec3::Z,
        Vec3::Y,
        3,
        3,
        0.05,
        0.02,
        5.0e-6,
        0.1,
        WorldId(0),
    );
    b.build().unwrap()
}

struct Setup {
    engine: Engine,
    model: Model,
    state: State,
    scene: SensorScene,
    ids: [u32; SOLIDS],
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
    let positions = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("visibility cloud"),
        contents: bytemuck::cast_slice(&[CLOUD_AT.as_vec3().extend(0.0).to_array()]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let cloud = ParticleCloud {
        positions,
        count: 1,
        radius: CLOUD_RADIUS,
        world: -1,
    };
    scene.set_particle_cloud(0, Some(cloud)).unwrap();
    let cloth = scene.deformable_shapes().unwrap().first_surface;
    let cloud = scene.particle_cloud_shape(0).unwrap();
    Setup {
        engine,
        model,
        state,
        scene,
        ids: [0, 1, 2, 3, cloth, cloud],
    }
}

/// Entry distance of the ray into the axis-aligned box at `c`.
fn slab(o: Vec3, d: Vec3, c: Vec3, h: Real) -> Option<Real> {
    let (mut near, mut far) = (Real::NEG_INFINITY, Real::INFINITY);
    for k in 0..3 {
        let (a, b) = ((c[k] - h - o[k]) / d[k], (c[k] + h - o[k]) / d[k]);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    (near > 0.0 && near <= far).then_some(near)
}

/// Closed-form nearest hit among the `visible` solids: index and distance along unit `d`.
fn nearest(o: Vec3, d: Vec3, visible: [bool; SOLIDS]) -> Option<(usize, Real)> {
    let cloth = (d.x < 0.0).then(|| (CLOTH_X - o.x) / d.x).filter(|&t| {
        let p = o + d * t;
        (p.y - 1.0).abs() <= 0.5 && p.z.abs() <= 0.5
    });
    let r = Real::from(CLOUD_RADIUS);
    let m = CLOUD_AT - o;
    let (along, miss) = (m.dot(d), (m - d * m.dot(d)).length_squared());
    let cloud = (along > 0.0 && miss < r * r).then(|| along - (r * r - miss).sqrt());
    let candidates = [
        slab(o, d, BOXES[0], HALF),
        slab(o, d, BOXES[1], HALF),
        slab(o, d, BOXES[2], HALF),
        slab(o, d, BOXES[3], HALF),
        cloth,
        cloud,
    ];
    (0..SOLIDS)
        .filter(|&k| visible[k])
        .filter_map(|k| candidates[k].map(|t| (k, t)))
        .filter(|&(_, t)| t < RANGE)
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// [`nearest`] unless a ray `eps` off `d` picks another solid, as near an edge.
fn settled(o: Vec3, d: Vec3, visible: [bool; SOLIDS]) -> Option<Option<(usize, Real)>> {
    let eps = 2e-3;
    let want = nearest(o, d, visible);
    let offsets = [Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
    let stable = offsets
        .iter()
        .all(|&e| nearest(o, (d + e * eps).normalize(), visible).map(|h| h.0) == want.map(|h| h.0));
    stable.then_some(want)
}

fn visible_with(hidden: &[usize], exclude: BodyId) -> [bool; SOLIDS] {
    std::array::from_fn(|k| {
        let body = [A, B].get(k).copied().unwrap_or(BodyId::NONE);
        !hidden.contains(&k) && (exclude == BodyId::NONE || body != exclude)
    })
}

/// Rays from the eye along +X and -X, tilted up to 0.12 rad in both cross axes.
fn fan() -> Vec<Vec3> {
    let tilts = [-0.12, -0.05, 0.0, 0.05, 0.12];
    let mut out = Vec::new();
    for axis in [Vec3::X, -Vec3::X] {
        for a in tilts {
            for b in tilts {
                out.push((axis + Vec3::new(0.0, a, b)).normalize());
            }
        }
    }
    out
}

fn pairs(hits: &[RayHit]) -> Vec<(Option<u32>, Real)> {
    hits.iter().map(|h| (h.shape_id, h.t)).collect()
}

/// Shape and distance of every settled ray against [`nearest`], with `visible[i]` or the one
/// visibility of every ray.
fn check(
    setup: &Setup,
    hits: &[(Option<u32>, Real)],
    directions: &[Vec3],
    visible: &[[bool; SOLIDS]],
    what: &str,
) {
    let mut checked = 0;
    for (i, (&(shape, t), &d)) in hits.iter().zip(directions).enumerate() {
        let Some(want) = settled(EYE, d.normalize(), visible[i % visible.len()]) else {
            continue;
        };
        checked += 1;
        let got = shape.map(|s| (s, t));
        match (got, want) {
            (None, None) => {}
            (Some((s, t)), Some((k, tk))) => {
                assert_eq!(
                    s, setup.ids[k],
                    "{what} ray {i}: shape {s} at {t}, want solid {k}"
                );
                assert!((t - tk).abs() < TOLERANCE, "{what} ray {i}: {t} vs {tk}");
            }
            _ => panic!("{what} ray {i}: got {got:?}, want {want:?}"),
        }
    }
    assert!(
        checked * 10 >= hits.len() * 9,
        "{what}: {checked} of {} rays settled",
        hits.len()
    );
}

#[test]
#[ignore = "requires GPU"]
fn excluded_bodies_and_masked_shapes_drop_out_of_scene_and_model_rays() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut setup = setup();
    let directions = fan();
    let n = directions.len();
    let origins = vec![EYE; n];
    let mut caster = Raycaster::new(&setup.engine, n as u32).unwrap();
    let (engine, state) = (&setup.engine, &setup.state);
    let every = visible_with(&[], BodyId::NONE);

    let all = caster
        .cast_scene(engine, &setup.scene, state, &origins, &directions, RANGE)
        .unwrap();
    check(&setup, &pairs(&all), &directions, &[every], "scene");
    for body in [A, B] {
        let filters = vec![RayFilter::excluding(body); n];
        let hits = caster
            .cast_scene_in(
                engine,
                &setup.scene,
                state,
                &origins,
                &directions,
                &filters,
                RANGE,
            )
            .unwrap();
        let visible = [visible_with(&[], body)];
        check(
            &setup,
            &pairs(&hits),
            &directions,
            &visible,
            "scene exclude",
        );
        assert!(hits.iter().all(|h| h.body_id != body));
    }
    let cycle = [
        RayFilter::ALL,
        RayFilter::excluding(A),
        RayFilter::excluding(B),
    ];
    let mixed: Vec<RayFilter> = (0..n).map(|i| cycle[i % 3]).collect();
    let hits = caster
        .cast_scene_in(
            engine,
            &setup.scene,
            state,
            &origins,
            &directions,
            &mixed,
            RANGE,
        )
        .unwrap();
    let per_ray: Vec<[bool; SOLIDS]> = mixed.iter().map(|f| visible_with(&[], f.exclude)).collect();
    check(&setup, &pairs(&hits), &directions, &per_ray, "mixed");

    let ahead: Vec<Vec3> = directions.iter().copied().filter(|d| d.x > 0.0).collect();
    let near = vec![EYE; ahead.len()];
    for body in [BodyId::NONE, A, B] {
        let filters = vec![RayFilter::excluding(body); ahead.len()];
        let hits = caster
            .cast_in(engine, &setup.model, state, &near, &ahead, &filters, RANGE)
            .unwrap();
        let visible = [visible_with(&[], body)];
        check(&setup, &pairs(&hits), &ahead, &visible, "model exclude");
    }

    let mut rays = SceneRays {
        engine,
        raycaster: &mut caster,
        scene: &setup.scene,
        state,
    };
    let through = rays
        .cast_filtered(&[EYE], &[Vec3::X], RANGE, RayFilter::excluding(A))
        .unwrap();
    assert_eq!(through[0].body, B);
    assert!((through[0].t - (BOXES[1].x - HALF - EYE.x)).abs() < TOLERANCE);

    let ids = setup.scene.shape_id_count();
    assert_eq!(
        setup.scene.shape_sensor_masks().unwrap(),
        vec![u32::MAX; ids]
    );
    assert!(setup.scene.set_shape_sensor_masks(engine, &[1; 2]).is_err());
    assert!(caster.set_view_mask(0).is_err());
    let bad = RayFilter::excluding(BodyId(MAX_RAY_EXCLUDE + 1));
    assert!(
        caster
            .cast_scene_in(
                engine,
                &setup.scene,
                state,
                &[EYE],
                &[Vec3::X],
                &[bad],
                RANGE
            )
            .is_err()
    );

    let mut masks = vec![0b1; ids];
    masks[setup.ids[0] as usize] = 0b10;
    masks[setup.ids[CLOTH] as usize] = 0b10;
    masks[setup.ids[1] as usize] = 0b100;
    masks[setup.ids[CLOUD] as usize] = 0b100;
    setup.scene.set_shape_sensor_masks(engine, &masks).unwrap();
    assert_eq!(setup.scene.shape_sensor_masks().unwrap(), masks);
    let (engine, state) = (&setup.engine, &setup.state);
    for (view, hidden) in [
        (0b1, vec![0, 1, CLOTH, CLOUD]),
        (0b10, vec![1, 2, 3, CLOUD]),
        (0b11, vec![1, CLOUD]),
        (0b101, vec![0, CLOTH]),
        (u32::MAX, vec![]),
    ] {
        caster.set_view_mask(view).unwrap();
        assert_eq!(caster.view_mask(), view);
        let hits = caster
            .cast_scene(engine, &setup.scene, state, &origins, &directions, RANGE)
            .unwrap();
        let what = format!("view mask {view:#b}");
        let visible = [visible_with(&hidden, BodyId::NONE)];
        check(&setup, &pairs(&hits), &directions, &visible, &what);
        let filters = vec![RayFilter::excluding(B); n];
        let hits = caster
            .cast_scene_in(
                engine,
                &setup.scene,
                state,
                &origins,
                &directions,
                &filters,
                RANGE,
            )
            .unwrap();
        let visible = [visible_with(&hidden, B)];
        check(&setup, &pairs(&hits), &directions, &visible, &what);
    }
}

#[test]
#[ignore = "requires GPU"]
fn cameras_skip_masked_shapes_in_images_and_shadows() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut setup = setup();
    let ids = setup.scene.shape_id_count();
    let albedo = Vec3::new(0.7, 0.5, 0.3);
    let ambient = Vec3::splat(0.1);
    setup
        .scene
        .set_shape_colors(&setup.engine, &vec![albedo; ids])
        .unwrap();
    let mut masks = vec![0b1; ids];
    masks[setup.ids[0] as usize] = 0b10;
    setup
        .scene
        .set_shape_sensor_masks(&setup.engine, &masks)
        .unwrap();
    let (engine, scene, state) = (&setup.engine, &setup.scene, &setup.state);
    let sun = CameraLight::directional(Vec3::new(1.0, -0.16, 0.0), Vec3::ONE).with_shadows();
    let (width, height) = (32, 24);
    let config = TiledCameraConfig {
        width,
        height,
        channels: CameraChannels::ALL,
        ambient,
        lights: CameraLights::one(sun),
        max_distance: RANGE as f32,
        intrinsics: Some(Intrinsics {
            fx: 40.0,
            fy: 40.0,
            cx: 16.0,
            cy: 12.0,
        }),
        ..Default::default()
    };
    let zero = TiledCameraConfig {
        view_mask: 0,
        ..config
    };
    assert!(TiledCamera::new(engine, zero, 1).is_err());
    let mut camera = TiledCamera::new(engine, config, 1).unwrap();
    assert!(camera.set_config(zero).is_err());
    camera
        .set_camera_look_at(0, EYE, EYE + Vec3::X, Vec3::Y)
        .unwrap();
    let pose = camera.poses_host().unwrap()[0];
    let model = config.camera_model();
    let every = visible_with(&[], BodyId::NONE);
    let mut blocked_by_hidden_a = 0;
    for (view, hidden) in [
        (u32::MAX, vec![]),
        (0b1, vec![0]),
        (0b10, vec![1, 2, 3, CLOTH, CLOUD]),
    ] {
        camera
            .set_config(TiledCameraConfig {
                view_mask: view,
                ..config
            })
            .unwrap();
        camera.dispatch_scene(engine, scene, state).unwrap();
        let shape = camera.download_shape_index(engine).unwrap().to_vec();
        let depth = camera.download_depth(engine).unwrap().to_vec();
        let color = camera.download_hdr_color(engine).unwrap().to_vec();
        let visible = visible_with(&hidden, BodyId::NONE);
        let (mut shaded, mut empty, mut unveiled, mut footprint) = (0, 0, 0, 0);
        for y in 0..height {
            for x in 0..width {
                let i = camera.pixel_index(0, x, y);
                let d = (pose.rotation * model.pixel_ray(x, y).1).normalize();
                let what = format!("view {view:#b} pixel ({x}, {y})");
                assert!(
                    hidden.iter().all(|&k| shape[i] != setup.ids[k]),
                    "{what}: masked shape {} in the image",
                    shape[i]
                );
                footprint += usize::from(nearest(EYE, d, visible).is_some());
                let want = settled(EYE, d, visible);
                let unmasked = nearest(EYE, d, every).map(|h| h.0);
                if want.is_some() && unmasked.is_some_and(|k| hidden.contains(&k)) {
                    unveiled += 1;
                }
                let Some(want) = want else {
                    continue;
                };
                let Some((k, t)) = want else {
                    assert_eq!(shape[i], u32::MAX, "{what}: expected a miss");
                    assert!(depth[i] < 0.0, "{what}: miss depth {}", depth[i]);
                    empty += 1;
                    continue;
                };
                assert_eq!(shape[i], setup.ids[k], "{what}");
                assert!(
                    (depth[i] - t).abs() < 1e-3,
                    "{what}: depth {} vs {t}",
                    depth[i]
                );
                let p = EYE + d * t;
                let ray = sun.shadow_ray(p, -Vec3::X, t, RANGE).unwrap();
                let Some(blocker) = settled(ray.origin, ray.direction, visible) else {
                    continue;
                };
                if view == 0b1 && blocker.is_none() {
                    let unmasked = settled(ray.origin, ray.direction, every).flatten();
                    blocked_by_hidden_a += usize::from(unmasked.is_some_and(|h| h.0 == 0));
                }
                let light = sun.irradiance(p, -Vec3::X);
                let want = albedo * (ambient + if blocker.is_some() { Vec3::ZERO } else { light });
                let off = (color[i] - want).abs().max_element();
                assert!(off < 1e-3, "{what}: hdr {:?} vs {want:?}", color[i]);
                shaded += 1;
            }
        }
        eprintln!(
            "view {view:#b}: {shaded} of {footprint} hits and {empty} misses match the closed form; \
             {unveiled} settled pixels look past masked shapes"
        );
        assert!(
            footprint > 0 && shaded + width as usize >= footprint,
            "view {view:#b}: {shaded} of {footprint} hit pixels checked"
        );
        assert!(empty >= 300, "view {view:#b}: {empty} misses checked");
        if view == 0b1 {
            assert!(
                unveiled >= 100,
                "view {view:#b}: {unveiled} pixels behind A"
            );
        }
    }
    eprintln!("{blocked_by_hidden_a} lit pixels of B lie in the shadow of the hidden A");
    assert!(blocked_by_hidden_a >= 10);
}

#[test]
#[ignore = "requires GPU"]
fn lidar_scans_skip_their_excluded_body_and_masked_shapes() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut setup = setup();
    let ids = setup.scene.shape_id_count();
    let mut masks = vec![0b1; ids];
    masks[setup.ids[CLOTH] as usize] = 0b10;
    setup
        .scene
        .set_shape_sensor_masks(&setup.engine, &masks)
        .unwrap();
    let (engine, scene, state) = (&setup.engine, &setup.scene, &setup.state);
    let mut grid = ScanMetadata::spinning(EYE, Vec3::X, Vec3::Y, 4, 90, (-0.1, 0.1), 10.0);
    grid.max_distance = RANGE;
    let scans = [
        LidarScan::grid(0, grid.clone()),
        LidarScan::grid(1, grid.clone()).with_exclude(A),
        LidarScan::grid(2, grid).with_exclude(B),
    ];
    assert!(
        scans[0]
            .clone()
            .with_exclude(BodyId(MAX_RAY_EXCLUDE + 1))
            .validate()
            .is_err()
    );
    let rays: u32 = scans.iter().map(|s| s.ray_count().unwrap()).sum();
    let mut batch = LidarBatch::new(engine, scans.len(), rays).unwrap();
    for (view, hidden) in [(u32::MAX, vec![]), (0b1, vec![CLOTH])] {
        batch.set_view_mask(view).unwrap();
        assert_eq!(batch.view_mask(), view);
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
        let view_hits = batch.dispatch_scene(engine, scene, state, &scans).unwrap();
        let ranges = view_hits.scans.to_vec();
        let n = view_hits.hits.ray_count;
        let ticket = ring
            .try_enqueue(
                &[
                    view_hits.hits.distance.readback_source(0..n).unwrap(),
                    view_hits.hits.shape.readback_source(0..n).unwrap(),
                ],
                ReadbackStamp::default(),
            )
            .unwrap()
            .unwrap();
        let frame = ring.wait(&ticket, Duration::from_secs(30)).unwrap();
        let distance = frame.channel::<Real>(0).unwrap();
        let shapes = frame.channel::<i32>(1).unwrap();
        for range in &ranges {
            let layout = range.scan.layout().unwrap();
            let visible = visible_with(&hidden, range.scan.exclude);
            let hits: Vec<(Option<u32>, Real)> = (0..range.ray_count as usize)
                .map(|k| {
                    let i = range.ray_offset as usize + k;
                    ((shapes[i] >= 0).then_some(shapes[i] as u32), distance[i])
                })
                .collect();
            for o in &layout.origins {
                assert!((*o - EYE).length() < 1e-9);
            }
            let what = format!("lidar {} view {view:#b}", range.scan.sensor_id);
            check(&setup, &hits, &layout.directions, &[visible], &what);
        }
    }
}
