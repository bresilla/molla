#![cfg(feature = "gpu")]

//! Echo sensors cast on the GPU sensor scene against the same scene cast on
//! the CPU: a wall, a moving sphere in view and a sphere hidden behind the wall;
//! then three worlds overlapping at one origin, each radar seeing its own world.

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_math::{Real, SpatialVector, Transform, Vec3};
use molla_sensors::echo::{EchoMaterial, EchoSurfaces, MaterialClass, SceneSurfaces, Wave};
use molla_sensors::radar::{Radar, RadarDetection, RadarSpec};
use molla_sensors::raycast::Raycaster;
use molla_sensors::{
    CpuRaycaster, RigidRays, SceneRays, SensorScene, SensorSceneOptions, body_world,
};
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry, RigidScene};
use molla_sim::{BodyParams, Model, ModelBuilder, State};
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

/// Ground slab z <= 0; a wall face at x = 4.9 (y in +-2, z in [0, 4]); a
/// sphere at (10, 6, 1) moving +X at 1 m/s; a sphere behind the wall at (10, 0, 1).
fn scene() -> (RigidScene, EchoSurfaces) {
    let mut scene = RigidScene::new().unwrap();
    static_box(&mut scene, GROUND_AT, GROUND_HALF);
    static_box(
        &mut scene,
        Vec3::new(5.0, 0.0, 2.0),
        Vec3::new(0.1, 2.0, 2.0),
    );
    for (centre, velocity) in [
        (Vec3::new(10.0, 6.0, 1.0), Vec3::X),
        (Vec3::new(10.0, 0.0, 1.0), Vec3::ZERO),
    ] {
        moving_ball(&mut scene, centre, velocity);
    }
    (scene, surfaces())
}

const GROUND_AT: Vec3 = Vec3::new(0.0, 0.0, -0.05);
const GROUND_HALF: Vec3 = Vec3::new(40.0, 40.0, 0.05);

/// Metal everywhere except the ground, shape 0, which absorbs.
fn surfaces() -> EchoSurfaces {
    let mut surfaces = EchoSurfaces::of_class(MaterialClass::Metal, Wave::Radio, 77e9);
    surfaces.set(0, EchoMaterial::ABSORBER);
    surfaces
}

fn static_box(scene: &mut RigidScene, at: Vec3, half: Vec3) {
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    desc.pose = Transform::from_translation(at);
    scene.insert_collider(desc).unwrap();
}

fn moving_ball(scene: &mut RigidScene, centre: Vec3, velocity: Vec3) {
    let mut body = BodyDesc::default();
    body.params.pose = Transform::from_translation(centre);
    body.velocity = SpatialVector::new(velocity, Vec3::ZERO);
    let handle = scene.insert_body(body).unwrap();
    let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.5 });
    ball.parent = Some(handle);
    scene.insert_collider(ball).unwrap();
}

/// Device copy of the rigid scene's model and current state.
fn upload(engine: &Engine, rigid: &mut RigidScene) -> SensorScene {
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    rigid.upload_model_to_device(device, queue).unwrap();
    rigid.state_mut().upload_to_device(device, queue).unwrap();
    SensorScene::from_model(engine, rigid.model(), SensorSceneOptions::default()).unwrap()
}

fn radar_spec() -> RadarSpec {
    RadarSpec {
        thermal_noise: false,
        ..RadarSpec::default()
    }
}

fn pose() -> Transform {
    Transform::from_translation(Vec3::new(0.0, 0.0, 1.0))
}

fn find(detections: &[RadarDetection], range: Real, azimuth: Real) -> Option<RadarDetection> {
    detections
        .iter()
        .filter(|d| (d.range - range).abs() < 0.15 && (d.azimuth - azimuth).abs() < 0.03)
        .max_by(|a, b| a.power_dbm.total_cmp(&b.power_dbm))
        .copied()
}

fn check_targets(label: &str, detections: &[RadarDetection]) {
    let wall = find(detections, 4.9, 0.0).unwrap_or_else(|| panic!("wall: {detections:?}"));
    assert!(wall.radial_velocity.abs() < 0.05, "{wall:?}");
    let centre = 136f64.sqrt();
    let mover = find(detections, centre - 0.5, 0.6f64.atan())
        .unwrap_or_else(|| panic!("mover: {detections:?}"));
    assert!(
        (mover.radial_velocity - 10.0 / centre).abs() < 0.1,
        "{label}: {mover:?}"
    );
    assert!(
        detections
            .iter()
            .all(|d| !((d.range - 9.5).abs() < 0.5 && d.azimuth.abs() < 0.1)),
        "hidden sphere seen: {detections:?}"
    );
}

#[test]
#[ignore = "requires GPU"]
fn radar_on_the_gpu_scene_matches_the_cpu_scene() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let (mut rigid, surfaces) = scene();

    let mut caster = CpuRaycaster::default();
    let mut cpu_query = RigidRays {
        scene: &rigid,
        caster: &mut caster,
    };
    let mut radar = Radar::new(radar_spec(), 3).unwrap();
    let cpu = radar
        .scan(&mut cpu_query, pose(), BodyId::NONE, &surfaces)
        .unwrap();
    check_targets("cpu", &cpu.detections);

    let scene = upload(&engine, &mut rigid);
    let rays = radar.grid().len() as u32;
    let mut raycaster = Raycaster::new(&engine, rays).unwrap();
    let mut gpu_query = SceneSurfaces {
        rays: SceneRays {
            engine: &engine,
            raycaster: &mut raycaster,
            scene: &scene,
            state: rigid.state(),
        },
        model: rigid.model(),
    };
    let mut radar = Radar::new(radar_spec(), 3).unwrap();
    let gpu = radar
        .scan(&mut gpu_query, pose(), BodyId::NONE, &surfaces)
        .unwrap();
    check_targets("gpu", &gpu.detections);

    assert_eq!(cpu.echoes.len(), gpu.echoes.len());
    same_detections("gpu", &cpu.detections, &gpu.detections);
}

/// Detections pairwise within 1 mm, 1 mrad, 1 mm/s and 0.2 dB.
fn same_detections(label: &str, cpu: &[RadarDetection], gpu: &[RadarDetection]) {
    assert_eq!(cpu.len(), gpu.len(), "{label}: {cpu:?}\n{gpu:?}");
    for (c, g) in cpu.iter().zip(gpu) {
        assert!((c.range - g.range).abs() < 1e-3, "{label}: {c:?} {g:?}");
        assert!((c.azimuth - g.azimuth).abs() < 1e-3, "{label}: {c:?} {g:?}");
        assert!(
            (c.radial_velocity - g.radial_velocity).abs() < 1e-3,
            "{label}: {c:?} {g:?}"
        );
        assert!(
            (c.power_dbm - g.power_dbm).abs() < 0.2,
            "{label}: {c:?} {g:?}"
        );
    }
}

const PLATE_HALF: Vec3 = Vec3::new(0.01, 0.6, 0.3);
const PLATE_AT: Vec3 = Vec3::new(0.3, 0.0, 0.0);
/// Mounted radars of every world sit here, behind their bumper plates.
const RADAR_AT: Vec3 = Vec3::new(0.0, 0.0, 1.0);
/// An unmounted radar beside the bumpers, seeing every world.
const OVERSEER_AT: Vec3 = Vec3::new(0.0, -1.5, 1.0);
const SHARED_BALL: Vec3 = Vec3::new(10.0, -6.6, 1.0);
const WALL_AT: Vec3 = Vec3::new(18.0, 0.0, 2.0);
const WALL_HALF: Vec3 = Vec3::new(0.1, 8.0, 2.0);
/// Ball of each world: centre and velocity.
const TARGETS: [(Vec3, Vec3); 3] = [
    (Vec3::new(6.0, 0.0, 1.0), Vec3::ZERO),
    (Vec3::new(9.0, 2.5, 1.0), Vec3::new(1.0, 0.0, 0.0)),
    (Vec3::new(12.0, -3.0, 1.0), Vec3::new(-2.0, 0.0, 0.0)),
];

/// Body carrying a bumper plate ahead of a radar at `at`.
fn mount(scene: &mut RigidScene, at: Vec3) -> BodyId {
    let mut body = BodyDesc::default();
    body.params.pose = Transform::from_translation(at);
    let handle = scene.insert_body(body).unwrap();
    let mut plate = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: PLATE_HALF,
    });
    plate.parent = Some(handle);
    plate.pose = Transform::from_translation(PLATE_AT);
    scene.insert_collider(plate).unwrap();
    scene.body_index(handle).unwrap()
}

/// Three worlds overlapping at one origin over a shared ground, ball and wall: world `w`
/// holds a mount with a bumper at [`RADAR_AT`] and ball `TARGETS[w]`. Returns the model,
/// a state with the balls moving, and the mounts.
fn overlapping_worlds() -> (Model, State, Vec<BodyId>) {
    let mut b = ModelBuilder::new();
    let at = Transform::from_translation;
    b.add_shape_box(BodyId::NONE, GROUND_HALF, at(GROUND_AT))
        .unwrap();
    b.add_shape_sphere(BodyId::NONE, 0.5, at(SHARED_BALL))
        .unwrap();
    b.add_shape_box(BodyId::NONE, WALL_HALF, at(WALL_AT))
        .unwrap();
    let mut mounts = Vec::new();
    let mut balls = Vec::new();
    for (w, &(centre, _)) in TARGETS.iter().enumerate() {
        let world = WorldId(w as u32);
        let mount = b.add_body(BodyParams::new().with_pose(at(RADAR_AT)).with_world(world));
        b.add_shape_box(mount, PLATE_HALF, at(PLATE_AT)).unwrap();
        let ball = b.add_body(BodyParams::new().with_pose(at(centre)).with_world(world));
        b.add_shape_sphere(ball, 0.5, Transform::IDENTITY).unwrap();
        mounts.push(mount);
        balls.push(ball);
    }
    let model = b.build().unwrap();
    let mut state = model.state().unwrap();
    let velocities = state.body_qd.host_mut().unwrap();
    for (&ball, &(_, velocity)) in balls.iter().zip(&TARGETS) {
        velocities[ball.index()] = SpatialVector::new(velocity, Vec3::ZERO);
    }
    (model, state, mounts)
}

/// CPU scene of the shared shapes and the mounts and balls of `worlds`, in the
/// model's shape order; returns it with the mount of each world.
fn cpu_worlds(worlds: &[usize]) -> (RigidScene, Vec<BodyId>) {
    let mut scene = RigidScene::new().unwrap();
    static_box(&mut scene, GROUND_AT, GROUND_HALF);
    let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.5 });
    ball.pose = Transform::from_translation(SHARED_BALL);
    scene.insert_collider(ball).unwrap();
    static_box(&mut scene, WALL_AT, WALL_HALF);
    let mut mounts = Vec::new();
    for &w in worlds {
        mounts.push(mount(&mut scene, RADAR_AT));
        moving_ball(&mut scene, TARGETS[w].0, TARGETS[w].1);
    }
    (scene, mounts)
}

/// Range to the near face and azimuth of a ball at `centre` seen from `from`.
fn sight(from: Vec3, centre: Vec3) -> (Real, Real) {
    let d = centre - from;
    (d.length() - 0.5, d.y.atan2(d.x))
}

/// Three worlds overlap at one origin, each with a radar behind a bumper on its own
/// mount at the same spot, plus an unmounted radar that sees every world, with mirror
/// bounces on. One batched GPU cast gives each radar its own world's ball and the shared
/// shapes only, the frame it gets scanned alone, and the frame of a CPU scene that holds
/// nothing else.
#[test]
#[ignore = "requires GPU"]
fn overlapping_radar_worlds_each_scan_their_own_world() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let (mut model, mut state, mounts) = overlapping_worlds();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    state.upload_to_device(device, queue).unwrap();
    let device_scene =
        SensorScene::from_model(&engine, &model, SensorSceneOptions::default()).unwrap();
    let surfaces = surfaces();
    let metal = MaterialClass::Metal.material(Wave::Radio, 77e9);
    let mirrors = EchoSurfaces::uniform(EchoMaterial {
        diffuse: 0.0,
        ..metal
    })
    .with(0, EchoMaterial::ABSORBER);
    let spec = RadarSpec {
        multipath: Some(0.5),
        ..radar_spec()
    };
    let radar = |k: usize| Radar::new(spec.clone(), 11 + k as u64).unwrap();
    let mut sensors: Vec<(Transform, BodyId)> = mounts
        .iter()
        .map(|&m| (Transform::from_translation(RADAR_AT), m))
        .collect();
    sensors.push((Transform::from_translation(OVERSEER_AT), BodyId::NONE));
    let mut radars: Vec<Radar> = (0..sensors.len()).map(radar).collect();
    let rays = (sensors.len() * radars[0].grid().len()) as u32;
    let mut raycaster = Raycaster::new(&engine, rays).unwrap();
    let mut gpu_query = SceneSurfaces {
        rays: SceneRays {
            engine: &engine,
            raycaster: &mut raycaster,
            scene: &device_scene,
            state: &state,
        },
        model: &model,
    };
    let batch = Radar::scan_many(&mut radars, &mut gpu_query, &sensors, &surfaces).unwrap();

    for (k, frame) in batch.iter().enumerate() {
        let (at, mount) = sensors[k];
        let own: Vec<usize> = if k < 3 { vec![k] } else { vec![0, 1, 2] };
        let label = format!("radar {k}");
        assert!(frame.echoes.iter().any(|e| e.bounced), "{label}: no bounce");
        for echo in &frame.echoes {
            let w = body_world(&model, echo.body);
            assert!(
                w < 0 || own.contains(&(w as usize)),
                "{label}: echo off world {w}"
            );
            assert!(
                mount == BodyId::NONE || echo.body != mount,
                "{label}: echo off its mount"
            );
        }
        let (range, azimuth) = sight(at.position, SHARED_BALL);
        find(&frame.detections, range, azimuth)
            .unwrap_or_else(|| panic!("{label}: shared ball: {:?}", frame.detections));
        for (w, &(centre, velocity)) in TARGETS.iter().enumerate() {
            let (range, azimuth) = sight(at.position, centre);
            if own.contains(&w) {
                let ball = find(&frame.detections, range, azimuth)
                    .unwrap_or_else(|| panic!("{label}: ball {w}: {:?}", frame.detections));
                let radial = velocity.dot((centre - at.position).normalize());
                assert!(
                    (ball.radial_velocity - radial).abs() < 0.1,
                    "{label}: ball {w}: {ball:?}"
                );
            } else {
                assert!(
                    frame.detections.iter().all(|d| {
                        (d.range - range).abs() > 0.5 || (d.azimuth - azimuth).abs() > 0.1
                    }),
                    "{label} sees ball {w}: {:?}",
                    frame.detections
                );
            }
        }

        let alone = radar(k).scan(&mut gpu_query, at, mount, &surfaces).unwrap();
        assert_eq!(frame.echoes, alone.echoes, "{label} alone");
        assert_eq!(frame.detections, alone.detections, "{label} alone");

        let mirrored = radar(k).scan(&mut gpu_query, at, mount, &mirrors).unwrap();
        let (cpu_scene, cpu_mounts) = cpu_worlds(&own);
        let cpu_mount = if k < 3 { cpu_mounts[0] } else { BodyId::NONE };
        let mut caster = CpuRaycaster::default();
        let mut cpu_query = RigidRays {
            scene: &cpu_scene,
            caster: &mut caster,
        };
        let reference = radar(k)
            .scan(&mut cpu_query, at, cpu_mount, &mirrors)
            .unwrap();
        same_detections(&label, &reference.detections, &mirrored.detections);
    }
}
