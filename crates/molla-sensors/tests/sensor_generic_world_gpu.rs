//! Four worlds overlap at one origin over a shared ground and far wall. Distance and
//! light sensors mounted on a body of each world read that world's wall, roof and
//! screen only, equal to a CPU scene that holds nothing else; a world -1 sensor reads
//! every world and an explicit world overrides the mount's.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sensors::{
    CpuRaycaster, DistanceKind, DistanceReading, DistanceSensors, DistanceSpec, LightEnvironment,
    LightReading, LightSensors, LightSource, LightSpec, MAX_RAY_EXCLUDE, MAX_RAY_WORLD, RayFilter,
    RayQuery, Raycaster, RigidRays, SceneRays, SensorScene, SensorSceneOptions,
};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc, ColliderGeometry, RigidScene};
use molla_sim::{BodyParams, Model, ModelBuilder, State};
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

const EYE: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const WORLDS: u32 = 4;
const SUN: Real = 1000.0;
const LAMP: Vec3 = Vec3::new(0.0, 1.0, -4.0);
const LAMP_INTENSITY: Real = 160.0;
const SKY: Real = 100.0;

/// World (-1 shared), centre and box half extents, or `None` for the ground plane.
fn solids() -> Vec<(i32, Vec3, Option<Vec3>)> {
    let mut out = vec![
        (-1, Vec3::ZERO, None),
        (-1, Vec3::new(8.1, 1.0, 0.0), Some(Vec3::new(0.1, 2.0, 2.0))),
    ];
    for w in 0..3 {
        let wall = Vec3::new(2.0 + w as Real, 1.0, 0.0);
        out.push((w, wall, Some(Vec3::new(0.1, 0.8, 0.8))));
    }
    out.push((1, Vec3::new(0.0, 2.5, 0.0), Some(Vec3::new(0.5, 0.05, 0.5))));
    out.push((
        2,
        Vec3::new(0.0, 1.0, -2.0),
        Some(Vec3::new(0.5, 0.5, 0.05)),
    ));
    out
}

/// Shapeless mounts 0..4 at the eye in worlds 0..4, then one body per world solid.
fn model() -> Model {
    let mut b = ModelBuilder::new();
    for w in 0..WORLDS {
        b.add_body(
            BodyParams::new()
                .with_pose(Transform::from_translation(EYE))
                .with_world(WorldId(w)),
        );
    }
    for (world, at, half) in solids() {
        let (body, pose) = if world < 0 {
            (BodyId::NONE, Transform::from_translation(at))
        } else {
            let params = BodyParams::new()
                .with_pose(Transform::from_translation(at))
                .with_world(WorldId(world as u32));
            (b.add_body(params), Transform::IDENTITY)
        };
        match half {
            None => b.add_shape_plane(body, Vec3::Y, pose),
            Some(half) => b.add_shape_box(body, half, pose),
        }
        .unwrap();
    }
    b.build().unwrap()
}

/// Fixed rigid scene of the solids `world` sees (every solid for -1).
fn cpu_scene(world: i32) -> RigidScene {
    let mut scene = RigidScene::new().unwrap();
    for (w, at, half) in solids() {
        if world >= 0 && w >= 0 && w != world {
            continue;
        }
        let body = scene
            .insert_body(BodyDesc {
                kind: BodyKind::Fixed,
                params: BodyParams::new().with_pose(Transform::from_translation(at)),
                ..Default::default()
            })
            .unwrap();
        let geometry = match half {
            None => ColliderGeometry::Plane { normal: Vec3::Y },
            Some(half_extents) => ColliderGeometry::Cuboid { half_extents },
        };
        let mut desc = ColliderDesc::new(geometry);
        desc.parent = Some(body);
        scene.insert_collider(desc).unwrap();
    }
    scene
}

struct Setup {
    engine: Engine,
    state: State,
    scene: SensorScene,
}

fn setup() -> Setup {
    let engine = Engine::new_gpu().unwrap();
    let mut model = model();
    model.gravity.host_mut().unwrap()[0] = Vec3::ZERO;
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    let mut state = model.state().unwrap();
    state.upload_to_device(device, queue).unwrap();
    let scene = SensorScene::from_model(&engine, &model, SensorSceneOptions::default()).unwrap();
    Setup {
        engine,
        state,
        scene,
    }
}

/// Sensor cases: mount and world override, and the world the sensor sees.
fn cases() -> Vec<(BodyId, Option<i32>, i32)> {
    let mut out: Vec<_> = (0..WORLDS).map(|w| (BodyId(w), None, w as i32)).collect();
    out.push((BodyId::NONE, None, -1));
    out.push((BodyId(0), Some(2), 2));
    out.push((BodyId(2), Some(-1), -1));
    out
}

fn distance_specs(mounted: bool) -> Vec<DistanceSpec> {
    let mut specs = Vec::new();
    for (mount, world, _) in cases() {
        for (kind, rays) in [(DistanceKind::Laser, 1), (DistanceKind::InfraRed, 7)] {
            specs.push(DistanceSpec {
                kind,
                rays,
                aperture: 0.3,
                max_range: 12.0,
                mount: if mounted { mount } else { BodyId::NONE },
                world: if mounted { world } else { None },
                ..Default::default()
            });
        }
    }
    specs
}

/// Facing (0, 1, -1): the sun overhead and the lamp behind both lie 45 degrees off the normal.
fn light_pose() -> Transform {
    let normal = Vec3::new(0.0, 1.0, -1.0).normalize();
    Transform::new(EYE, Quat::from_rotation_arc(Vec3::X, normal))
}

fn environment() -> LightEnvironment {
    LightEnvironment {
        sources: vec![
            LightSource::Directional {
                towards: Vec3::Y,
                irradiance: SUN,
            },
            LightSource::Point {
                position: LAMP,
                intensity: LAMP_INTENSITY,
            },
        ],
        sky: SKY,
        up: Vec3::Y,
    }
}

/// The world 1 roof hides the sun and the world 2 screen hides the lamp.
fn expected_light(world: i32) -> (u32, Real) {
    let cos = 0.5f64.sqrt();
    let sun = world != 1 && world >= 0;
    let lamp = world != 2 && world >= 0;
    let direct = cos
        * (if sun { SUN } else { 0.0 }
            + if lamp {
                LAMP_INTENSITY / (LAMP - EYE).length_squared()
            } else {
                0.0
            });
    (sun as u32 + lamp as u32, direct)
}

fn same_distance(gpu: &DistanceReading, cpu: &DistanceReading, what: &str) {
    if cpu.distance.is_finite() {
        assert!(
            (gpu.distance - cpu.distance).abs() < 2e-4,
            "{what}: gpu {gpu:?} cpu {cpu:?}"
        );
    } else {
        assert!(
            gpu.distance.is_infinite(),
            "{what}: gpu {gpu:?} cpu {cpu:?}"
        );
    }
}

fn same_light(gpu: &LightReading, cpu: &LightReading, what: &str) {
    assert_eq!(gpu.visible, cpu.visible, "{what}: gpu {gpu:?} cpu {cpu:?}");
    assert!(
        (gpu.irradiance - cpu.irradiance).abs() < 1e-6 * cpu.irradiance.max(1.0),
        "{what}: gpu {gpu:?} cpu {cpu:?}"
    );
}

#[test]
#[ignore = "requires GPU"]
fn distance_and_light_sensors_read_only_their_mount_world() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let setup = setup();
    let (engine, scene, state) = (&setup.engine, &setup.scene, &setup.state);
    let cases = cases();
    let forward = Transform::from_translation(EYE);

    let mut distance = DistanceSensors::new(engine, distance_specs(true)).unwrap();
    let poses = vec![forward; distance.specs().len()];
    let gpu = distance.update(engine, scene, state, &poses).unwrap();
    let wall_body = |w: i32| match w {
        0..=2 => BodyId(WORLDS + w as u32),
        -1 => BodyId(WORLDS),
        _ => BodyId::NONE,
    };
    for (k, &(_, _, world)) in cases.iter().enumerate() {
        let laser = &gpu[2 * k];
        let expected = match world {
            0..=2 => 1.9 + world as Real,
            3 => 8.0,
            _ => 1.9,
        };
        assert!(
            (laser.distance - expected).abs() < 2e-4,
            "case {k} world {world}: {laser:?}"
        );
        assert_eq!(laser.body, wall_body(world), "case {k} world {world}");
        let host = DistanceSensors::host(distance_specs(false)[2 * k..2 * k + 2].to_vec()).unwrap();
        let cpu_world = cpu_scene(world);
        let mut caster = CpuRaycaster::default();
        let cpu = host
            .update_with(
                &mut RigidRays {
                    scene: &cpu_world,
                    caster: &mut caster,
                },
                &[forward; 2],
            )
            .unwrap();
        same_distance(&gpu[2 * k], &cpu[0], &format!("laser case {k}"));
        same_distance(&gpu[2 * k + 1], &cpu[1], &format!("infra-red case {k}"));
        eprintln!(
            "case {k} world {world:2}: laser {:.4} m, infra-red {:.4} m",
            gpu[2 * k].distance,
            gpu[2 * k + 1].distance
        );
    }

    let specs: Vec<LightSpec> = cases
        .iter()
        .map(|&(mount, world, _)| LightSpec {
            mount,
            world,
            ..Default::default()
        })
        .collect();
    let environment = environment();
    let mut light = LightSensors::new(engine, specs.clone(), environment.sources.len()).unwrap();
    let poses = vec![light_pose(); specs.len()];
    let gpu = light
        .update(engine, scene, state, &poses, &environment)
        .unwrap();
    let sky = SKY * 0.5 * (1.0 + 0.5f64.sqrt());
    for (k, &(_, _, world)) in cases.iter().enumerate() {
        let (visible, direct) = expected_light(world);
        let r = &gpu[k];
        assert_eq!(r.visible, visible, "light case {k} world {world}: {r:?}");
        assert!(
            (r.direct - direct).abs() < 1e-6 && (r.sky - sky).abs() < 1e-9,
            "light case {k} world {world}: {r:?} expected {direct}"
        );
        let host = LightSensors::host(vec![LightSpec::default()]).unwrap();
        let cpu_world = cpu_scene(world);
        let mut caster = CpuRaycaster::default();
        let cpu = host
            .update_with(
                &mut RigidRays {
                    scene: &cpu_world,
                    caster: &mut caster,
                },
                &[light_pose()],
                &environment,
            )
            .unwrap();
        same_light(r, &cpu[0], &format!("light case {k}"));
        eprintln!(
            "light case {k} world {world:2}: {} visible, direct {:.3} W/m2",
            r.visible, r.direct
        );
    }
}

#[test]
#[ignore = "requires GPU"]
fn scene_rays_cast_each_ray_in_its_own_world_and_reject_bad_worlds() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let setup = setup();
    let (engine, scene, state) = (&setup.engine, &setup.scene, &setup.state);
    let mut raycaster = Raycaster::new(engine, 16).unwrap();
    let mut rays = SceneRays {
        engine,
        raycaster: &mut raycaster,
        scene,
        state,
    };
    for w in 0..WORLDS {
        assert_eq!(rays.body_world(BodyId(w)), w as i32);
    }
    assert_eq!(rays.body_world(BodyId::NONE), -1);
    assert_eq!(rays.body_world(BodyId(99)), -1);

    let worlds = [3, 2, -1, 0, 1, 2, 3, -1];
    let filters: Vec<RayFilter> = worlds.iter().map(|&w| RayFilter::world(w)).collect();
    let origins = vec![EYE; worlds.len()];
    let directions = vec![Vec3::X; worlds.len()];
    let hits = rays
        .cast_each(&origins, &directions, 12.0, &filters)
        .unwrap();
    for (hit, &w) in hits.iter().zip(&worlds) {
        let expected = match w {
            0..=2 => 1.9 + w as Real,
            3 => 8.0,
            _ => 1.9,
        };
        assert!((hit.t - expected).abs() < 2e-4, "world {w}: {hit:?}");
    }
    for (i, &w) in worlds.iter().enumerate() {
        let single = rays
            .cast_filtered(&[EYE], &[Vec3::X], 12.0, RayFilter::world(w))
            .unwrap();
        assert_eq!(single[0].t.to_bits(), hits[i].t.to_bits());
    }
    assert!(
        rays.cast_each(&origins, &directions, 12.0, &filters[..3])
            .is_err()
    );
    let mut excluding = filters.clone();
    excluding[1] = RayFilter::excluding(BodyId(4));
    let passed = rays
        .cast_each(&origins, &directions, 12.0, &excluding)
        .unwrap();
    for (i, hit) in passed.iter().enumerate() {
        let expected = if i == 1 { 2.9 } else { hits[i].t };
        assert!((hit.t - expected).abs() < 2e-4, "ray {i}: {hit:?}");
    }
    excluding[1] = RayFilter::excluding(BodyId(MAX_RAY_EXCLUDE + 1));
    assert!(
        rays.cast_each(&origins, &directions, 12.0, &excluding)
            .is_err()
    );
    let mut bad = filters;
    bad[0] = RayFilter::world(MAX_RAY_WORLD + 1);
    assert!(rays.cast_each(&origins, &directions, 12.0, &bad).is_err());

    for world in [-2, MAX_RAY_WORLD + 1] {
        let spec = DistanceSpec {
            world: Some(world),
            ..Default::default()
        };
        assert!(DistanceSensors::host(vec![spec]).is_err());
        let spec = LightSpec {
            world: Some(world),
            ..Default::default()
        };
        assert!(LightSensors::host(vec![spec]).is_err());
    }
}
