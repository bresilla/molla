//! Tiled camera against analytic geometry: ray and planar depth and shape id of every pixel
//! of a known plane, box and sphere layout, for pinhole, Brown-Conrady, Kannala-Brandt and
//! orthographic lenses, with rays from the host `CameraModel`.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Real, Transform, Vec3};
use molla_sensors::{
    CameraChannels, CameraDepth, Intrinsics, Lens, PhysicalOptics, TiledCamera, TiledCameraConfig,
};
use molla_sim::ModelBuilder;
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

const BOX_CENTER: Vec3 = Vec3::new(0.8, 0.5, -0.3);
const BOX_HALF: Real = 0.5;
const BALL_CENTER: Vec3 = Vec3::new(-0.7, 0.4, 0.4);
const BALL_RADIUS: Real = 0.4;
/// Camera `max_distance`; farther hits read as misses.
const RANGE: Real = 100.0;

/// Nearest analytic hit of the plane `y = 0` (0), the box (1) and the sphere (2).
fn trace(o: Vec3, d: Vec3) -> Option<(u32, Real)> {
    let mut best: Option<(u32, Real)> = None;
    let mut keep = |id, t: Real| {
        if t > 0.0 && t < RANGE && best.is_none_or(|(_, b)| t < b) {
            best = Some((id, t));
        }
    };
    if d.y < 0.0 {
        keep(0, -o.y / d.y);
    }
    let (lo, hi) = (
        BOX_CENTER - Vec3::splat(BOX_HALF),
        BOX_CENTER + Vec3::splat(BOX_HALF),
    );
    let (mut near, mut far) = (Real::NEG_INFINITY, Real::INFINITY);
    for a in 0..3 {
        let (t0, t1) = ((lo[a] - o[a]) / d[a], (hi[a] - o[a]) / d[a]);
        near = near.max(t0.min(t1));
        far = far.min(t0.max(t1));
    }
    if near <= far {
        keep(1, near);
    }
    let oc = o - BALL_CENTER;
    let b = oc.dot(d);
    let disc = b * b - (oc.length_squared() - BALL_RADIUS * BALL_RADIUS);
    if disc >= 0.0 {
        keep(2, -b - disc.sqrt());
    }
    best
}

#[test]
#[ignore = "requires GPU"]
fn depth_and_segmentation_match_analytic_layout_for_every_lens() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let mut b = ModelBuilder::new();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    b.add_shape_box(
        BodyId::NONE,
        Vec3::splat(BOX_HALF),
        Transform::from_translation(BOX_CENTER),
    )
    .unwrap();
    b.add_shape_sphere(
        BodyId::NONE,
        BALL_RADIUS,
        Transform::from_translation(BALL_CENTER),
    )
    .unwrap();
    let mut model = b.build().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    let mut state = model.state().unwrap();
    state.upload_to_device(device, queue).unwrap();
    let (width, height) = (96, 72);
    let lenses = [
        (Lens::Pinhole, 70.0),
        (
            Lens::BrownConrady {
                k1: -0.25,
                k2: 0.06,
                p1: 0.002,
                p2: -0.001,
                k3: 0.0,
            },
            70.0,
        ),
        (
            Lens::KannalaBrandt {
                k1: 0.04,
                k2: -0.008,
                k3: 0.001,
                k4: -0.0002,
            },
            30.0,
        ),
        (Lens::Orthographic, 18.0),
    ];
    let eye = Vec3::new(0.3, 2.6, 2.4);
    for (lens, focal) in lenses {
        let mut config = TiledCameraConfig {
            width,
            height,
            channels: CameraChannels::DEPTH | CameraChannels::SHAPE_INDEX,
            intrinsics: Some(Intrinsics {
                fx: focal,
                fy: focal * 1.02,
                cx: 47.0,
                cy: 37.5,
            }),
            lens,
            ..Default::default()
        };
        let mut camera = TiledCamera::new(&engine, config, 1).unwrap();
        camera
            .set_camera_look_at(0, eye, Vec3::new(0.0, 0.3, 0.0), Vec3::Y)
            .unwrap();
        camera.dispatch(&engine, &model, &state).unwrap();
        let depth = camera.download_depth(&engine).unwrap().to_vec();
        let ids = camera.download_shape_index(&engine).unwrap().to_vec();
        config.depth = CameraDepth::Planar;
        camera.set_config(config).unwrap();
        camera.dispatch(&engine, &model, &state).unwrap();
        let planar = camera.download_depth(&engine).unwrap().to_vec();
        assert_eq!(camera.download_shape_index(&engine).unwrap(), ids);
        let pose = camera.poses_host().unwrap()[0];
        let forward = pose.rotation * Vec3::NEG_Z;
        let projection = config.camera_model();
        let (mut matched, mut edges, mut seen) = (0, 0, [0usize; 4]);
        for y in 0..height {
            for x in 0..width {
                let i = camera.pixel_index(0, x, y);
                let (o, d) = projection.pixel_ray(x, y);
                let (o, d) = (pose.transform_point(o), pose.rotation * d);
                let truth = trace(o, d);
                let id = (ids[i] != u32::MAX).then_some(ids[i]);
                seen[truth.map_or(3, |(s, _)| s as usize)] += 1;
                match (truth, id) {
                    (Some((s, t)), Some(g)) if s == g => {
                        let z = (o + d * t - pose.position).dot(forward);
                        assert!(
                            (depth[i] - t).abs() < 1e-3 * t.max(1.0)
                                && (planar[i] - z).abs() < 1e-3 * z.max(1.0),
                            "{lens:?} ({x}, {y}): depth {} vs {t}, planar {} vs {z}",
                            depth[i],
                            planar[i]
                        );
                        matched += 1;
                    }
                    (None, None) => {
                        assert_eq!((depth[i], planar[i]), (-1.0, -1.0));
                        matched += 1;
                    }
                    _ => edges += 1,
                }
            }
        }
        let total = (width * height) as usize;
        eprintln!("{lens:?}: {matched} of {total} pixels match, {edges} differ, seen {seen:?}");
        assert!(edges * 200 <= total, "{lens:?}: {edges} pixels disagree");
        assert!(
            seen[..3].iter().all(|&n| n > 30),
            "{lens:?}: layout {seen:?}"
        );
    }
}

#[test]
#[ignore = "requires GPU"]
fn planar_depth_of_a_facing_wall_is_constant_and_ray_depth_is_not() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let mut b = ModelBuilder::new();
    b.add_shape_plane(BodyId::NONE, Vec3::Z, Transform::IDENTITY)
        .unwrap();
    let mut model = b.build().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    let mut state = model.state().unwrap();
    state.upload_to_device(device, queue).unwrap();
    let wall: Real = 3.5;
    let mut config = TiledCameraConfig {
        width: 64,
        height: 48,
        fov_y_radians: 80f32.to_radians(),
        channels: CameraChannels::DEPTH,
        depth: CameraDepth::Planar,
        optics: PhysicalOptics {
            lens_diameter_m: 0.2,
            focal_distance_m: 2.0,
            aperture_samples: 4,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut camera = TiledCamera::new(&engine, config, 2).unwrap();
    let eyes = [Vec3::new(0.4, -0.2, wall), Vec3::new(-1.0, 0.7, wall)];
    for (k, eye) in eyes.into_iter().enumerate() {
        camera
            .set_camera_look_at(k, eye, eye - Vec3::Z, Vec3::Y)
            .unwrap();
    }
    camera.dispatch(&engine, &model, &state).unwrap();
    let planar = camera.download_depth(&engine).unwrap().to_vec();
    let worst = planar.iter().map(|d| (d - wall).abs()).fold(0.0, Real::max);
    assert!(worst < 1e-4 * wall, "planar depth off the wall by {worst}");
    config.depth = CameraDepth::Distance;
    camera.set_config(config).unwrap();
    camera.dispatch(&engine, &model, &state).unwrap();
    let distance = camera.download_depth(&engine).unwrap().to_vec();
    let projection = config.camera_model();
    let corner = camera.pixel_index(1, 0, 0);
    let (_, d) = projection.pixel_ray(0, 0);
    assert!((distance[corner] - wall / -d.z).abs() < 1e-3 * wall);
    assert!(distance[corner] > wall * 1.3);
}

#[test]
#[ignore = "requires GPU"]
fn orthographic_needs_intrinsics_and_no_aperture() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let ortho = TiledCameraConfig {
        lens: Lens::Orthographic,
        intrinsics: Some(Intrinsics::orthographic(128, 96, 4.0)),
        ..Default::default()
    };
    let mut camera = TiledCamera::new(&engine, ortho, 1).unwrap();
    let without = TiledCameraConfig {
        intrinsics: None,
        ..ortho
    };
    let aperture = TiledCameraConfig {
        optics: PhysicalOptics {
            lens_diameter_m: 0.05,
            ..Default::default()
        },
        ..ortho
    };
    for bad in [without, aperture] {
        assert!(TiledCamera::new(&engine, bad, 1).is_err());
        assert!(camera.set_config(bad).is_err());
        assert_eq!(*camera.config(), ortho);
    }
}

#[test]
#[ignore = "requires GPU"]
fn projected_points_land_on_the_pixels_that_see_them() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let mut b = ModelBuilder::new();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let marks = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.1, 0.0, -0.6),
        Vec3::new(-1.3, 0.0, 0.9),
    ];
    for &m in &marks {
        b.add_shape_sphere(BodyId::NONE, 0.1, Transform::from_translation(m))
            .unwrap();
    }
    let mut model = b.build().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    let mut state = model.state().unwrap();
    state.upload_to_device(device, queue).unwrap();
    let lens = Lens::BrownConrady {
        k1: -0.3,
        k2: 0.08,
        p1: 0.0,
        p2: 0.0,
        k3: 0.0,
    };
    let perspective = TiledCameraConfig {
        width: 160,
        height: 120,
        channels: CameraChannels::SHAPE_INDEX,
        intrinsics: Some(Intrinsics {
            fx: 95.0,
            fy: 95.0,
            cx: 80.0,
            cy: 60.0,
        }),
        lens,
        ..Default::default()
    };
    let orthographic = TiledCameraConfig {
        intrinsics: Some(Intrinsics::orthographic(160, 120, 3.2)),
        lens: Lens::Orthographic,
        ..perspective
    };
    for config in [perspective, orthographic] {
        let mut camera = TiledCamera::new(&engine, config, 1).unwrap();
        camera
            .set_camera_look_at(0, Vec3::new(0.0, 3.0, 1.5), Vec3::ZERO, Vec3::Y)
            .unwrap();
        camera.dispatch(&engine, &model, &state).unwrap();
        let ids = camera.download_shape_index(&engine).unwrap().to_vec();
        let pose = camera.poses_host().unwrap()[0];
        let projection = config.camera_model();
        for (k, &m) in marks.iter().enumerate() {
            let local = pose.inverse().transform_point(m);
            let [u, v] = projection.project(local).unwrap();
            let (x, y) = (u.floor() as u32, v.floor() as u32);
            assert_eq!(
                ids[camera.pixel_index(0, x, y)],
                k as u32 + 1,
                "{:?}: mark {k} projects to ({u:.2}, {v:.2})",
                config.lens
            );
        }
    }
}
