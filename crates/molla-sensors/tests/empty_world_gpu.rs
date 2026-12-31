#![cfg(feature = "gpu")]

//! Worlds with nothing to see, through every GPU sensor and every route: each combination
//! must answer with misses, never with an error about a missing or stale device copy.

use molla_compute::Engine;
use molla_core::{BodyId, Error, Result};
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sensors::{
    CameraBatch, CameraChannels as Ch, CameraLight, CameraLights, CameraSpec, ContactSensor,
    DistanceSensors, DistanceSpec, FrameTarget, FrameTransformSensor, ImuMount, ImuSensor, Lidar,
    LidarScan, LightEnvironment, LightSensors, LightSource, LightSpec, ParticleCloud,
    PhysicalOptics, Raycaster, ScanMetadata, SceneRays, SensorCommandBatch, SensorFrame,
    SensorFramePoolConfig, SensorScene, SensorSceneOptions, ShapeLabel, TiledCamera,
    TiledCameraConfig,
    echo::{EchoSurfaces, MaterialClass, SceneSurfaces, Wave},
    radar::{Radar, RadarSpec},
    readback::{ReadbackConfig, ReadbackRing, ReadbackSource, ReadbackStamp},
};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder, State, TriMesh};
use std::time::Duration;

struct World {
    name: &'static str,
    model: Model,
    state: State,
    scene: SensorScene,
}

fn world(
    engine: &Engine,
    name: &'static str,
    uploaded: bool,
    particle_clouds: u32,
    build: impl FnOnce(&mut ModelBuilder),
) -> World {
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let mut builder = ModelBuilder::new();
    build(&mut builder);
    let mut model = builder.build().unwrap();
    let mut state = model.state().unwrap();
    if uploaded {
        model.upload_to_device(device, queue).unwrap();
        state.upload_to_device(device, queue).unwrap();
    }
    let options = SensorSceneOptions {
        particle_clouds,
        ..Default::default()
    };
    let scene = SensorScene::from_model(engine, &model, options)
        .unwrap_or_else(|e| panic!("scene of {name}: {e}"));
    World {
        name,
        model,
        state,
        scene,
    }
}

fn worlds(engine: &Engine) -> Vec<World> {
    let mut no_grains = world(engine, "a particle cloud of no grains", true, 1, |_| {});
    let positions = engine
        .device()
        .unwrap()
        .create_buffer(&wgpu::BufferDescriptor {
            label: Some("no grains"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
    no_grains
        .scene
        .set_particle_cloud(
            0,
            Some(ParticleCloud {
                positions,
                count: 0,
                radius: 0.1,
                world: -1,
            }),
        )
        .unwrap();
    vec![
        world(engine, "nothing, never uploaded", false, 0, |_| {}),
        world(engine, "nothing, uploaded", true, 0, |_| {}),
        world(engine, "a body without shapes", true, 0, |builder| {
            builder.add_body(BodyParams::new());
        }),
        world(engine, "a mesh without triangles", true, 0, |builder| {
            let mesh = builder.add_mesh(TriMesh {
                vertices: Vec::new(),
                indices: Vec::new(),
            });
            builder
                .add_shape_trimesh(BodyId::NONE, mesh, Transform::IDENTITY)
                .unwrap();
        }),
        world(engine, "an unset particle cloud", true, 1, |_| {}),
        no_grains,
    ]
}

const RAYS: usize = 3;

fn rays() -> (Vec<Vec3>, Vec<Vec3>) {
    (vec![Vec3::Y; RAYS], vec![Vec3::X, -Vec3::Y, Vec3::Z])
}

fn scan() -> LidarScan {
    LidarScan::grid(1, ScanMetadata::new(Vec3::Y, 1, RAYS as u32))
}

fn pool() -> SensorFramePoolConfig {
    SensorFramePoolConfig {
        slots: 1,
        max_total_bytes: 8 << 20,
    }
}

fn camera_config(name: &str) -> TiledCameraConfig {
    let plain = TiledCameraConfig {
        width: 5,
        height: 3,
        channels: Ch::ALL,
        lights: CameraLights::NONE,
        ..Default::default()
    };
    match name {
        "no lights" => plain,
        "a shadow light" => TiledCameraConfig {
            lights: CameraLights::one(CameraLight::directional(-Vec3::Y, Vec3::ONE).with_shadows()),
            ..plain
        },
        _ => TiledCameraConfig {
            optics: PhysicalOptics {
                lens_diameter_m: 0.1,
                focal_distance_m: 1.0,
                aperture_samples: 3,
                ..Default::default()
            },
            ..plain
        },
    }
}

const CONFIGS: [&str; 3] = ["no lights", "a shadow light", "a wide aperture"];

fn camera_spec(config: TiledCameraConfig) -> CameraSpec {
    CameraSpec {
        world: -1,
        sensor_id: 1,
        config,
        pose: Transform::new(Vec3::Z * 3.0, Quat::IDENTITY),
    }
}

fn check(ok: bool, what: &str) -> Result<()> {
    ok.then_some(())
        .ok_or_else(|| Error::Solver(format!("{what} is not a miss")))
}

/// Collects sources of depth and shape and checks that every one is a miss.
fn all_missed(engine: &Engine, depth: ReadbackSource<'_>, shape: ReadbackSource<'_>) -> Result<()> {
    let mut ring = ReadbackRing::new(
        engine,
        ReadbackConfig {
            slots: 1,
            bytes_per_slot: 4096,
            max_total_bytes: 4096,
        },
    )?;
    let ticket = ring
        .try_enqueue(&[depth, shape], ReadbackStamp::default())?
        .expect("free readback slot");
    let frame = ring.wait(&ticket, Duration::from_secs(30))?;
    let depth = frame.channel::<Real>(0)?;
    check(!depth.is_empty(), "no pixel")?;
    check(
        depth.iter().all(|&t| t < 0.0 || !t.is_finite() || t > 1e6),
        "depth",
    )?;
    // Cameras store shape ids unsigned and rays signed; both mark a miss with all bits set.
    let missed = match frame.channel::<u32>(1) {
        Ok(shapes) => shapes.iter().all(|&s| s == u32::MAX),
        Err(_) => frame.channel::<i32>(1)?.iter().all(|&s| s == -1),
    };
    check(missed, "shape")
}

fn frame_missed(engine: &Engine, frame: &SensorFrame, depth: usize, shape: usize) -> Result<()> {
    let depth = frame.channel::<Real>(depth)?;
    let n = depth.len();
    let depth = depth.readback_source(0..n)?;
    if let Ok(shape) = frame.channel::<u32>(shape) {
        return all_missed(engine, depth, shape.readback_source(0..n)?);
    }
    let shape = frame.channel::<i32>(shape)?;
    all_missed(engine, depth, shape.readback_source(0..n)?)
}

fn camera(engine: &Engine, config: TiledCameraConfig) -> Result<TiledCamera> {
    let mut camera = TiledCamera::new(engine, config, 1)?;
    camera.set_camera_pose(0, camera_spec(config).pose)?;
    Ok(camera)
}

fn drawn(engine: &Engine, camera: &TiledCamera) -> Result<()> {
    let n = (camera.config().width * camera.config().height) as usize;
    all_missed(
        engine,
        camera.readback_source(Ch::DEPTH, 0..n)?,
        camera.readback_source(Ch::SHAPE_INDEX, 0..n)?,
    )
}

fn camera_direct(e: &Engine, w: &World, config: TiledCameraConfig) -> Result<()> {
    let mut camera = camera(e, config)?;
    camera.dispatch(e, &w.model, &w.state)?;
    drawn(e, &camera)
}

fn camera_scene(e: &Engine, w: &World, config: TiledCameraConfig) -> Result<()> {
    let mut camera = camera(e, config)?;
    camera.dispatch_scene(e, &w.scene, &w.state)?;
    drawn(e, &camera)
}

fn camera_encoded(e: &Engine, w: &World, config: TiledCameraConfig) -> Result<()> {
    let mut camera = camera(e, config)?;
    let mut pool = camera.output_pool(e, pool())?;
    let mut batch = SensorCommandBatch::new(e)?;
    let out = camera
        .encode_scene(
            &mut batch,
            e,
            &w.scene,
            &w.state,
            &mut pool,
            Default::default(),
        )?
        .expect("free slot");
    let submitted = batch.submit()?;
    frame_missed(e, submitted.frame(&out.frame)?, 0, 4)
}

fn batch_drawn(
    e: &Engine,
    config: TiledCameraConfig,
    draw: impl FnOnce(&mut CameraBatch) -> Result<()>,
) -> Result<()> {
    let mut batch = CameraBatch::new(e, &[camera_spec(config)], Default::default())?;
    draw(&mut batch)
}

fn camera_batch_direct(e: &Engine, w: &World, config: TiledCameraConfig) -> Result<()> {
    batch_drawn(e, config, |batch| {
        let frame = batch.dispatch(e, &w.model, &w.state)?;
        let image = frame.image(1).expect("camera 1");
        all_missed(
            e,
            image.readback_source(Ch::DEPTH)?,
            image.readback_source(Ch::SHAPE_INDEX)?,
        )
    })
}

fn camera_batch_scene(e: &Engine, w: &World, config: TiledCameraConfig) -> Result<()> {
    batch_drawn(e, config, |batch| {
        let frame = batch.dispatch_scene(e, &w.scene, &w.state)?;
        let image = frame.image(1).expect("camera 1");
        all_missed(
            e,
            image.readback_source(Ch::DEPTH)?,
            image.readback_source(Ch::SHAPE_INDEX)?,
        )
    })
}

fn camera_batch_encoded(e: &Engine, w: &World, config: TiledCameraConfig) -> Result<()> {
    batch_drawn(e, config, |cameras| {
        let mut pool = cameras.output_pool(e, pool())?;
        let mut batch = SensorCommandBatch::new(e)?;
        let out = cameras
            .encode_scene(&mut batch, e, &w.scene, &w.state, &mut pool, None)?
            .expect("free slot");
        let submitted = batch.submit()?;
        frame_missed(e, submitted.frame(&out.groups[0].frame)?, 0, 4)
    })
}

fn camera_boxes(e: &Engine, w: &World, config: TiledCameraConfig) -> Result<()> {
    let labels: Vec<_> = (0..w.scene.shape_id_count() as u32)
        .map(|shape_id| ShapeLabel {
            shape_id,
            class_id: 0,
        })
        .collect();
    let boxes = camera(e, config)?.annotate_boxes(e, &w.scene, &w.state, &labels)?;
    check(boxes.len() == labels.len(), "box count")?;
    check(boxes.iter().all(|b| b.tight.is_none()), "box")
}

fn ray_direct(e: &Engine, w: &World) -> Result<()> {
    let (origins, directions) = rays();
    let hits = Raycaster::new(e, RAYS as u32)?.cast(
        e,
        &w.model,
        &w.state,
        &origins,
        &directions,
        100.0,
    )?;
    check(hits.iter().all(|h| h.shape_id.is_none()), "ray")
}

fn ray_scene(e: &Engine, w: &World) -> Result<()> {
    let (origins, directions) = rays();
    let hits = Raycaster::new(e, RAYS as u32)?.cast_scene(
        e,
        &w.scene,
        &w.state,
        &origins,
        &directions,
        100.0,
    )?;
    check(hits.iter().all(|h| h.shape_id.is_none()), "ray")
}

fn ray_encoded(e: &Engine, w: &World) -> Result<()> {
    let (origins, directions) = rays();
    let mut raycaster = Raycaster::new(e, RAYS as u32)?;
    let mut pool = raycaster.output_pool(e, pool())?;
    let mut batch = SensorCommandBatch::new(e)?;
    let out = raycaster
        .encode_scene(
            &mut batch,
            e,
            &w.scene,
            &w.state,
            &origins,
            &directions,
            100.0,
            &mut pool,
            Default::default(),
        )?
        .expect("free slot");
    let submitted = batch.submit()?;
    frame_missed(e, submitted.frame(&out.frame)?, 2, 3)
}

fn ray_tests(e: &Engine, w: &World) -> Result<()> {
    let (origins, directions) = rays();
    let tests = Raycaster::new(e, RAYS as u32)?.count_scene_tests(
        e,
        &w.scene,
        &w.state,
        &origins,
        &directions,
        100.0,
    )?;
    check(tests == vec![[0, 0]; RAYS], "test count")
}

fn lidar_direct(e: &Engine, w: &World) -> Result<()> {
    let scan = Lidar::new(e, RAYS as u32)?.cast(e, &w.model, &w.state, &scan())?;
    check(scan.hits.iter().all(|h| h.shape_id.is_none()), "beam")
}

fn lidar_scene(e: &Engine, w: &World) -> Result<()> {
    let scan = Lidar::new(e, RAYS as u32)?.cast_scene(e, &w.scene, &w.state, &scan())?;
    check(scan.hits.iter().all(|h| h.shape_id.is_none()), "beam")
}

fn lidar_encoded(e: &Engine, w: &World) -> Result<()> {
    let mut lidar = Lidar::new(e, RAYS as u32)?;
    let mut pool = lidar.batch().output_pool(e, pool())?;
    let mut batch = SensorCommandBatch::new(e)?;
    let out = lidar
        .batch_mut()
        .encode_scene(
            &mut batch,
            e,
            &w.scene,
            &w.state,
            &[scan()],
            &mut pool,
            Default::default(),
        )?
        .expect("free slot");
    let submitted = batch.submit()?;
    frame_missed(e, submitted.frame(&out.frame)?, 2, 3)
}

fn distance(e: &Engine, w: &World) -> Result<()> {
    let spec = DistanceSpec {
        rays: 5,
        aperture: 0.2,
        ..Default::default()
    };
    let readings = DistanceSensors::new(e, vec![spec])?.update(
        e,
        &w.scene,
        &w.state,
        &[Transform::IDENTITY],
    )?;
    check(readings[0].distance == Real::INFINITY, "distance")
}

fn light(e: &Engine, w: &World) -> Result<()> {
    let sun = LightSource::Directional {
        towards: Vec3::X,
        irradiance: 900.0,
    };
    for (sources, expected) in [(Vec::new(), 0.0), (vec![sun], 900.0)] {
        let environment = LightEnvironment {
            sources,
            ..Default::default()
        };
        let readings = LightSensors::new(e, vec![LightSpec::default()], 1)?.update(
            e,
            &w.scene,
            &w.state,
            &[Transform::IDENTITY],
            &environment,
        )?;
        check(
            (readings[0].direct - expected).abs() < 1e-9,
            "light in an empty world",
        )?;
    }
    Ok(())
}

fn radar(e: &Engine, w: &World) -> Result<()> {
    let mut radar = Radar::new(RadarSpec::default(), 1)?;
    let mut raycaster = Raycaster::new(e, radar.grid().len() as u32)?;
    let mut query = SceneSurfaces {
        rays: SceneRays {
            engine: e,
            raycaster: &mut raycaster,
            scene: &w.scene,
            state: &w.state,
        },
        model: &w.model,
    };
    let surfaces = EchoSurfaces::of_class(MaterialClass::Metal, Wave::Radio, 77e9);
    let frame = radar.scan(&mut query, Transform::IDENTITY, BodyId::NONE, &surfaces)?;
    check(frame.echoes.is_empty(), "echo")
}

fn contact(e: &Engine, w: &World) -> Result<()> {
    let mut sensor = ContactSensor::new(e, &w.model)?;
    for contacts in [Contacts::with_capacity(0), Contacts::with_capacity(4)] {
        let readings = sensor.update(e, &contacts)?;
        check(readings.len() == w.model.body_count, "reading count")?;
        check(readings.iter().all(|r| r.count == 0), "contact")?;
    }
    Ok(())
}

/// Motion sensors ride on a body: refused with a reason in a world without one.
fn riding(w: &World, made: Result<()>) -> Result<()> {
    match made {
        Err(Error::Solver(_)) if w.model.body_count == 0 => Ok(()),
        Ok(()) => check(w.model.body_count != 0, "a sensor on no body"),
        Err(error) => Err(error),
    }
}

fn imu(e: &Engine, w: &World) -> Result<()> {
    let mount = ImuMount {
        body: BodyId(0),
        local_pose: Transform::IDENTITY,
    };
    riding(
        w,
        ImuSensor::new(e, &w.model, &[mount])
            .and_then(|mut imu| imu.update(e, &w.model, &w.state, 0.01).map(|_| ())),
    )
}

fn frame_sensor(e: &Engine, w: &World) -> Result<()> {
    let target = FrameTarget {
        body: BodyId(0),
        local_pose: Transform::IDENTITY,
    };
    riding(
        w,
        FrameTransformSensor::new(e, &w.model, None, &[target])
            .and_then(|mut sensor| sensor.update(e, &w.state).map(|_| ())),
    )
}

type Route = fn(&Engine, &World) -> Result<()>;
type CameraRoute = fn(&Engine, &World, TiledCameraConfig) -> Result<()>;

const ROUTES: [(&str, Route); 13] = [
    ("rays, direct", ray_direct),
    ("rays, scene", ray_scene),
    ("rays, encoded", ray_encoded),
    ("rays, counted", ray_tests),
    ("lidar, direct", lidar_direct),
    ("lidar, scene", lidar_scene),
    ("lidar, encoded", lidar_encoded),
    ("distance", distance),
    ("light", light),
    ("radar", radar),
    ("contact", contact),
    ("motion", imu),
    ("frame", frame_sensor),
];

const CAMERA_ROUTES: [(&str, CameraRoute); 7] = [
    ("camera, direct", camera_direct),
    ("camera, scene", camera_scene),
    ("camera, encoded", camera_encoded),
    ("camera boxes", camera_boxes),
    ("camera batch, direct", camera_batch_direct),
    ("camera batch, scene", camera_batch_scene),
    ("camera batch, encoded", camera_batch_encoded),
];

#[test]
#[ignore = "requires GPU"]
fn every_sensor_and_route_answers_in_a_world_with_nothing_to_see() {
    let engine = Engine::new_gpu().expect("GPU required");
    let mut wrong = Vec::new();
    let mut count = 0;
    let mut note = |world: &World, route: &str, result: Result<()>| {
        count += 1;
        if let Err(error) = result {
            wrong.push(format!("{} | {route} | {error}", world.name));
        }
    };
    for world in worlds(&engine) {
        for (name, route) in ROUTES {
            note(&world, name, route(&engine, &world));
        }
        for (name, route) in CAMERA_ROUTES {
            for config in CONFIGS {
                let route = route(&engine, &world, camera_config(config));
                note(&world, &format!("{name}, {config}"), route);
            }
        }
    }
    eprintln!("{} of {count} combinations answered", count - wrong.len());
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}
