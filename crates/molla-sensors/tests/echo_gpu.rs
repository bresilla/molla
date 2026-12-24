#![cfg(feature = "gpu")]

//! Echo sensors cast on the GPU sensor scene against the same scene cast on
//! the CPU: a wall, a moving sphere in view and a sphere hidden behind the wall.

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Real, SpatialVector, Transform, Vec3};
use molla_sensors::echo::{EchoMaterial, EchoSurfaces, MaterialClass, SceneSurfaces, Wave};
use molla_sensors::radar::{Radar, RadarDetection, RadarSpec};
use molla_sensors::raycast::Raycaster;
use molla_sensors::{CpuRaycaster, RigidRays, SceneRays, SensorScene, SensorSceneOptions};
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry, RigidScene};
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

/// Ground slab z <= 0; a wall face at x = 4.9 (y in +-2, z in [0, 4]); a
/// sphere at (10, 6, 1) moving +X at 1 m/s; a sphere behind the wall at (10, 0, 1).
fn scene() -> (RigidScene, EchoSurfaces) {
    worlds(&[Vec3::ZERO])
}

/// One copy of [`scene`] per world, shifted by its origin.
fn worlds(origins: &[Vec3]) -> (RigidScene, EchoSurfaces) {
    let mut scene = RigidScene::new().unwrap();
    let slab = |scene: &mut RigidScene, at: Vec3, half: Vec3| {
        let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
        desc.pose = Transform::from_translation(at);
        let handle = scene.insert_collider(desc).unwrap();
        scene.collider_index(handle).unwrap().0
    };
    let mut surfaces = EchoSurfaces::of_class(MaterialClass::Metal, Wave::Radio, 77e9);
    for &origin in origins {
        let ground = slab(
            &mut scene,
            origin + Vec3::new(0.0, 0.0, -0.05),
            Vec3::new(40.0, 40.0, 0.05),
        );
        surfaces.set(ground, EchoMaterial::ABSORBER);
        slab(
            &mut scene,
            origin + Vec3::new(5.0, 0.0, 2.0),
            Vec3::new(0.1, 2.0, 2.0),
        );
        for (centre, velocity) in [
            (Vec3::new(10.0, 6.0, 1.0), Vec3::X),
            (Vec3::new(10.0, 0.0, 1.0), Vec3::ZERO),
        ] {
            let mut body = BodyDesc::default();
            body.params.pose = Transform::from_translation(origin + centre);
            body.velocity = SpatialVector::new(velocity, Vec3::ZERO);
            let handle = scene.insert_body(body).unwrap();
            let mut ball = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.5 });
            ball.parent = Some(handle);
            scene.insert_collider(ball).unwrap();
        }
    }
    (scene, surfaces)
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
    assert_eq!(
        cpu.detections.len(),
        gpu.detections.len(),
        "{:?}\n{:?}",
        cpu.detections,
        gpu.detections
    );
    for (c, g) in cpu.detections.iter().zip(&gpu.detections) {
        assert!((c.range - g.range).abs() < 1e-3, "{c:?} {g:?}");
        assert!((c.azimuth - g.azimuth).abs() < 1e-3, "{c:?} {g:?}");
        assert!(
            (c.radial_velocity - g.radial_velocity).abs() < 1e-3,
            "{c:?} {g:?}"
        );
        assert!((c.power_dbm - g.power_dbm).abs() < 0.2, "{c:?} {g:?}");
    }
}

/// Body carrying a bumper plate 0.3 m ahead of a radar at `at`.
fn mount(scene: &mut RigidScene, at: Vec3) -> BodyId {
    let mut body = BodyDesc::default();
    body.params.pose = Transform::from_translation(at);
    let handle = scene.insert_body(body).unwrap();
    let mut plate = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(0.01, 0.6, 0.3),
    });
    plate.parent = Some(handle);
    plate.pose = Transform::from_translation(Vec3::new(0.3, 0.0, 0.0));
    scene.insert_collider(plate).unwrap();
    scene.body_index(handle).unwrap()
}

/// Three worlds 200 m apart in one GPU scene, each radar behind a bumper on
/// its own mount, with mirror bounces on: one batched cast gives each radar
/// its frame scanned alone, and the frame it gets on the CPU in a scene of
/// its world only.
#[test]
#[ignore = "requires GPU"]
fn radars_of_many_worlds_in_one_gpu_cast_match_one_world() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let spec = RadarSpec {
        multipath: Some(0.5),
        ..radar_spec()
    };
    let origins: Vec<Vec3> = (0..3)
        .map(|w| Vec3::new(0.0, 200.0 * w as Real, 0.0))
        .collect();
    let (mut rigid, surfaces) = worlds(&origins);
    let mounts: Vec<(Transform, BodyId)> = origins
        .iter()
        .map(|&o| {
            let at = o + pose().position;
            (Transform::from_translation(at), mount(&mut rigid, at))
        })
        .collect();
    let device_scene = upload(&engine, &mut rigid);
    let radar = |w: usize| Radar::new(spec.clone(), 3 + w as u64).unwrap();
    let mut radars: Vec<Radar> = (0..3).map(radar).collect();
    let rays = 3 * radars[0].grid().len() as u32;
    let mut raycaster = Raycaster::new(&engine, rays).unwrap();
    let mut gpu_query = SceneSurfaces {
        rays: SceneRays {
            engine: &engine,
            raycaster: &mut raycaster,
            scene: &device_scene,
            state: rigid.state(),
        },
        model: rigid.model(),
    };
    let batch = Radar::scan_many(&mut radars, &mut gpu_query, &mounts, &surfaces).unwrap();

    let (mut single, single_surfaces) = scene();
    let single_mount = mount(&mut single, pose().position);
    let mut caster = CpuRaycaster::default();
    for (w, frame) in batch.iter().enumerate() {
        let (at, mount) = mounts[w];
        assert!(
            frame.echoes.iter().any(|e| e.bounced),
            "world {w}: no bounce"
        );
        assert!(frame.echoes.iter().all(|e| e.body != mount), "world {w}");
        check_targets(&format!("world {w}"), &frame.detections);
        let alone = radar(w).scan(&mut gpu_query, at, mount, &surfaces).unwrap();
        assert_eq!(frame.echoes, alone.echoes, "world {w} alone");
        assert_eq!(frame.detections, alone.detections, "world {w} alone");

        let mut cpu_query = RigidRays {
            scene: &single,
            caster: &mut caster,
        };
        let own = radar(w)
            .scan(&mut cpu_query, pose(), single_mount, &single_surfaces)
            .unwrap();
        assert_eq!(own.detections.len(), frame.detections.len(), "world {w}");
        for (c, g) in own.detections.iter().zip(&frame.detections) {
            assert!((c.range - g.range).abs() < 1e-3, "{c:?} {g:?}");
            assert!((c.azimuth - g.azimuth).abs() < 1e-3, "{c:?} {g:?}");
            assert!(
                (c.radial_velocity - g.radial_velocity).abs() < 1e-3,
                "{c:?} {g:?}"
            );
            assert!((c.power_dbm - g.power_dbm).abs() < 0.2, "{c:?} {g:?}");
        }
    }
}
