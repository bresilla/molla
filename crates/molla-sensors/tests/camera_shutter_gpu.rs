//! Rolling shutter and motion blur against closed forms. A camera sliding past the edge of a
//! wall and one turning toward it see every row where the row's exposure time puts them, in
//! ray and planar depth; a sliding camera with a finite exposure averages the wall over its
//! exposure samples on the raw and scene paths; and still cameras render bit-identically
//! under any shutter.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Real, Transform, Vec3};
use molla_sensors::{
    CameraChannels, CameraDepth, CameraShutter, Intrinsics, MISS_SHAPE_ID, ScanMotion, SensorScene,
    SensorSceneOptions, TiledCamera, TiledCameraConfig,
};
use molla_sim::{Model, ModelBuilder, State};
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FOCAL: Real = 50.0;
/// Depth of the wall face ahead of the cameras; the wall covers `0 < x < 12` of that plane.
const WALL: Real = 4.0;
const HALF: Vec3 = Vec3::new(6.0, 6.0, 0.1);
/// Distance from the wall edge inside which a ray counts as grazing it (m, 0.025 px).
const GRAZE: Real = 2e-3;

fn scene(engine: &Engine, ball: bool) -> (Model, State) {
    let mut b = ModelBuilder::new();
    let at = Vec3::new(HALF.x, 0.0, -WALL - HALF.z);
    b.add_shape_box(BodyId::NONE, HALF, Transform::from_translation(at))
        .unwrap();
    if ball {
        let at = Vec3::new(0.6, -0.2, -2.5);
        b.add_shape_sphere(BodyId::NONE, 0.5, Transform::from_translation(at))
            .unwrap();
    }
    let mut model = b.build().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    let mut state = model.state().unwrap();
    state.upload_to_device(device, queue).unwrap();
    (model, state)
}

fn config(shutter: CameraShutter, channels: CameraChannels) -> TiledCameraConfig {
    TiledCameraConfig {
        width: WIDTH,
        height: HEIGHT,
        channels,
        intrinsics: Some(Intrinsics {
            fx: FOCAL,
            fy: FOCAL,
            cx: 32.0,
            cy: 24.0,
        }),
        max_distance: 50.0,
        shutter,
        ..Default::default()
    }
}

/// Wall hit of pixel `(x, y)` seen from `pose`: ray distance, planar depth and whether it
/// hits; `None` when the ray grazes the wall edge.
fn wall(config: &TiledCameraConfig, pose: Transform, x: u32, y: u32) -> Option<(Real, Real, bool)> {
    let (o, d) = config.camera_model().pixel_ray(x, y);
    let (o, d) = (pose.transform_point(o), (pose.rotation * d).normalize());
    let t = (-WALL - o.z) / d.z;
    let p = o + d * t;
    if p.x.abs() < GRAZE {
        return None;
    }
    let hit = t > 0.0 && p.x > 0.0 && p.x < 2.0 * HALF.x && p.y.abs() < HALF.y;
    let forward = pose.rotation * -Vec3::Z;
    Some((t, (p - pose.position).dot(forward), hit))
}

#[test]
#[ignore = "requires GPU"]
fn rolling_shutter_shows_each_row_at_its_exposure_time() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let (model, state) = scene(&engine, false);
    let shutter = CameraShutter {
        line_time: 2e-3,
        ..CameraShutter::GLOBAL
    };
    let motions = [
        ScanMotion {
            linear: Vec3::new(5.0, 0.0, 0.0),
            angular: Vec3::ZERO,
        },
        ScanMotion {
            linear: Vec3::ZERO,
            angular: Vec3::new(0.0, 1.0, 0.0),
        },
    ];
    let span = Real::from(shutter.line_time) * Real::from(HEIGHT - 1);
    let slants = [
        -FOCAL * motions[0].linear.x * span / WALL,
        FOCAL * (motions[1].angular.y * span).tan(),
    ];
    for depth in [CameraDepth::Distance, CameraDepth::Planar] {
        let config = TiledCameraConfig {
            depth,
            ..config(shutter, CameraChannels::DEPTH | CameraChannels::SHAPE_INDEX)
        };
        let mut camera = TiledCamera::new(&engine, config, 2).unwrap();
        for (c, &motion) in motions.iter().enumerate() {
            camera.set_camera_motion(c, motion).unwrap();
            assert_eq!(camera.camera_motion(c), Some(motion));
        }
        assert!(camera.set_camera_motion(2, motions[0]).is_err());
        let bad = ScanMotion {
            linear: Vec3::new(Real::NAN, 0.0, 0.0),
            angular: Vec3::ZERO,
        };
        assert!(camera.set_camera_motion(0, bad).is_err());
        camera.dispatch(&engine, &model, &state).unwrap();
        let shape = camera.download_shape_index(&engine).unwrap().to_vec();
        let image = camera.download_depth(&engine).unwrap().to_vec();
        for (c, motion) in motions.iter().enumerate() {
            let (mut checked, mut edges) = (0, Vec::new());
            for y in 0..HEIGHT {
                let t = Real::from(shutter.time(y, 0, 1));
                let pose = motion.pose(Transform::IDENTITY, t);
                let mut edge = None;
                for x in 0..WIDTH {
                    let i = camera.pixel_index(c as u32, x, y);
                    if edge.is_none() && shape[i] == 0 {
                        edge = Some(x);
                    }
                    let Some((distance, planar, hit)) = wall(&config, pose, x, y) else {
                        continue;
                    };
                    let what = format!("{depth:?} camera {c} pixel ({x}, {y})");
                    if hit {
                        let want = if depth == CameraDepth::Planar {
                            planar
                        } else {
                            distance
                        };
                        assert_eq!(shape[i], 0, "{what}");
                        assert!(
                            (image[i] - want).abs() < 1e-4 * want,
                            "{what}: depth {} vs {want}",
                            image[i]
                        );
                    } else {
                        assert_eq!(shape[i], MISS_SHAPE_ID, "{what}");
                    }
                    checked += 1;
                }
                edges.push(Real::from(edge.expect("the wall edge crosses every row")));
            }
            assert!(
                checked >= WIDTH * HEIGHT - 2 * HEIGHT,
                "camera {c}: {checked}"
            );
            let slant = edges[HEIGHT as usize - 1] - edges[0];
            eprintln!(
                "{depth:?} camera {c}: edge slant {slant} px, closed form {}",
                slants[c]
            );
            assert!(
                (slant - slants[c]).abs() <= 1.0,
                "camera {c}: slant {slant}"
            );
        }
    }
}

#[test]
#[ignore = "requires GPU"]
fn motion_blur_averages_the_wall_over_the_exposure_samples() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let (model, state) = scene(&engine, false);
    let scene = SensorScene::from_model(&engine, &model, SensorSceneOptions::default()).unwrap();
    let channels = CameraChannels::COLOR
        | CameraChannels::HDR_COLOR
        | CameraChannels::DEPTH
        | CameraChannels::SHAPE_INDEX;
    let mut still = TiledCamera::new(&engine, config(CameraShutter::GLOBAL, channels), 1).unwrap();
    still.dispatch(&engine, &model, &state).unwrap();
    let lit = still.pixel_index(0, 50, 24);
    let flat = still.download_hdr_color(&engine).unwrap()[lit];
    let flat_color = still.download_color(&engine).unwrap()[lit];
    assert!(flat.min_element() > 0.05, "lit wall {flat:?}");

    let shutter = CameraShutter {
        line_time: 0.0,
        exposure: 0.04,
        samples: 16,
    };
    let config = config(shutter, channels);
    assert_eq!(config.samples(), 16);
    let motion = ScanMotion {
        linear: Vec3::new(10.0, 0.0, 0.0),
        angular: Vec3::ZERO,
    };
    let samples = config.samples();
    let poses: Vec<Transform> = (0..samples)
        .map(|s| {
            motion.pose(
                Transform::IDENTITY,
                Real::from(shutter.sample_time(s, samples)),
            )
        })
        .collect();
    for path in ["raw", "scene"] {
        let mut camera = TiledCamera::new(&engine, config, 1).unwrap();
        camera.set_camera_motion(0, motion).unwrap();
        if path == "raw" {
            camera.dispatch(&engine, &model, &state).unwrap();
        } else {
            camera.dispatch_scene(&engine, &scene, &state).unwrap();
        }
        let hdr = camera.download_hdr_color(&engine).unwrap().to_vec();
        let color = camera.download_color(&engine).unwrap().to_vec();
        let shape = camera.download_shape_index(&engine).unwrap().to_vec();
        let depth = camera.download_depth(&engine).unwrap().to_vec();
        let (mut checked, mut partial) = (0, 0);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let i = camera.pixel_index(0, x, y);
                let what = format!("{path} pixel ({x}, {y})");
                let Some(seen) = poses
                    .iter()
                    .map(|&pose| wall(&config, pose, x, y))
                    .collect::<Option<Vec<_>>>()
                else {
                    continue;
                };
                let hits = seen.iter().filter(|s| s.2).count();
                let weight = hits as Real / Real::from(samples);
                let want = flat * weight;
                assert!(
                    (hdr[i] - want).abs().max_element() < 1e-5,
                    "{what}: hdr {:?} vs {want:?}",
                    hdr[i]
                );
                for k in 0..3 {
                    let wall_lsb = Real::from((flat_color >> (8 * k)) & 255);
                    let got = Real::from((color[i] >> (8 * k)) & 255);
                    assert!(
                        (got - wall_lsb * weight).abs() <= 0.5 + 1e-9,
                        "{what}: lane {k}"
                    );
                }
                let (t, _, hit) = seen[0];
                if hit {
                    assert_eq!(shape[i], 0, "{what}");
                    assert!(
                        (depth[i] - t).abs() < 1e-4 * t,
                        "{what}: {} vs {t}",
                        depth[i]
                    );
                } else {
                    assert_eq!(shape[i], MISS_SHAPE_ID, "{what}");
                }
                partial += usize::from(hits > 0 && hits < samples as usize);
                checked += 1;
            }
        }
        eprintln!("{path}: {checked} pixels match, {partial} blurred across the edge");
        assert!(checked >= WIDTH * HEIGHT - 6 * HEIGHT, "{path}: {checked}");
        assert!(partial >= 3 * HEIGHT as usize, "{path}: {partial}");
        assert_eq!(camera.dispatch_stats().accumulator_buffer_allocations, 2);
    }
}

#[test]
#[ignore = "requires GPU"]
fn still_cameras_render_bit_identically_under_any_shutter() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let (model, state) = scene(&engine, true);
    let eye = Vec3::new(-0.5, 0.4, 1.0);
    let target = Vec3::new(0.5, 0.0, -4.0);
    let moving = ScanMotion {
        linear: Vec3::new(3.0, -1.0, 0.5),
        angular: Vec3::new(0.2, 0.7, -0.1),
    };
    let variants = [
        (CameraShutter::GLOBAL, ScanMotion::STILL),
        (
            CameraShutter {
                line_time: 3e-3,
                ..CameraShutter::GLOBAL
            },
            ScanMotion::STILL,
        ),
        (CameraShutter::GLOBAL, moving),
        (
            CameraShutter {
                exposure: 0.02,
                samples: 1,
                ..CameraShutter::GLOBAL
            },
            ScanMotion::STILL,
        ),
    ];
    let mut frames = Vec::new();
    for (shutter, motion) in variants {
        let mut camera =
            TiledCamera::new(&engine, config(shutter, CameraChannels::ALL), 1).unwrap();
        camera.set_camera_look_at(0, eye, target, Vec3::Y).unwrap();
        camera.set_camera_motion(0, motion).unwrap();
        camera.dispatch(&engine, &model, &state).unwrap();
        let bits = |v: &Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        let depth: Vec<u64> = camera
            .download_depth(&engine)
            .unwrap()
            .iter()
            .map(|d| d.to_bits())
            .collect();
        let normal: Vec<_> = camera
            .download_normal(&engine)
            .unwrap()
            .iter()
            .map(bits)
            .collect();
        let hdr: Vec<_> = camera
            .download_hdr_color(&engine)
            .unwrap()
            .iter()
            .map(bits)
            .collect();
        let color = camera.download_color(&engine).unwrap().to_vec();
        let albedo = camera.download_albedo(&engine).unwrap().to_vec();
        let shape = camera.download_shape_index(&engine).unwrap().to_vec();
        let body = camera.download_body_index(&engine).unwrap().to_vec();
        assert!(shape.contains(&0) && shape.contains(&1) && shape.contains(&MISS_SHAPE_ID));
        frames.push((depth, normal, hdr, color, albedo, shape, body));
    }
    for (k, frame) in frames.iter().enumerate().skip(1) {
        assert!(
            *frame == frames[0],
            "variant {k} differs from the still camera"
        );
    }

    let mut camera = TiledCamera::new(
        &engine,
        config(CameraShutter::GLOBAL, CameraChannels::ALL),
        1,
    )
    .unwrap();
    for shutter in [
        CameraShutter {
            samples: 0,
            ..CameraShutter::GLOBAL
        },
        CameraShutter {
            samples: CameraShutter::MAX_SAMPLES + 1,
            ..CameraShutter::GLOBAL
        },
        CameraShutter {
            line_time: -1e-3,
            ..CameraShutter::GLOBAL
        },
        CameraShutter {
            exposure: f32::INFINITY,
            ..CameraShutter::GLOBAL
        },
    ] {
        let bad = config(shutter, CameraChannels::ALL);
        assert!(TiledCamera::new(&engine, bad, 1).is_err());
        assert!(camera.set_config(bad).is_err());
    }
}
