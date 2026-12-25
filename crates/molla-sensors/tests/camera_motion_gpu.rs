//! Camera motion vectors and body ids against closed forms: a camera translating past a
//! static wall for every lens, and a plate spinning at a known rate in front of a fixed
//! camera, on the raw dispatch path and the pooled frame path.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sensors::readback::{ReadbackConfig, ReadbackRing, ReadbackStamp};
use molla_sensors::{
    CameraChannels, Intrinsics, Lens, MISS_SHAPE_ID, MotionVector, SensorCommandBatch,
    SensorFramePoolConfig, SensorScene, TiledCamera, TiledCameraConfig, WORLD_BODY_ID,
};
use molla_sim::{BodyParams, Model, ModelBuilder, State};
use std::sync::Mutex;
use std::time::Duration;

static GPU: Mutex<()> = Mutex::new(());

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const MOTION: CameraChannels =
    CameraChannels(CameraChannels::MOTION.0 | CameraChannels::BODY_INDEX.0);

fn upload(engine: &Engine, model: &mut Model) -> State {
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    let mut state = model.state().unwrap();
    state.upload_to_device(device, queue).unwrap();
    state
}

fn config(lens: Lens, focal: Real) -> TiledCameraConfig {
    TiledCameraConfig {
        width: WIDTH,
        height: HEIGHT,
        channels: MOTION | CameraChannels::SHAPE_INDEX,
        intrinsics: Some(Intrinsics {
            fx: focal,
            fy: focal,
            cx: 32.0,
            cy: 24.0,
        }),
        lens,
        max_distance: 100.0,
        ..Default::default()
    }
}

fn frame(camera: &mut TiledCamera, engine: &Engine) -> (Vec<MotionVector>, Vec<u32>) {
    let motion = camera.download_motion(engine).unwrap().to_vec();
    (motion, camera.download_body_index(engine).unwrap().to_vec())
}

fn near(a: MotionVector, x: Real, y: Real, tolerance: Real) -> bool {
    (a.x - x).abs() <= tolerance && (a.y - y).abs() <= tolerance
}

#[test]
#[ignore = "requires GPU"]
fn translating_camera_shifts_a_static_wall_by_its_projection_for_every_lens() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let mut b = ModelBuilder::new();
    b.add_shape_plane(BodyId::NONE, Vec3::Z, Transform::IDENTITY)
        .unwrap();
    let mut model = b.build().unwrap();
    let state = upload(&engine, &mut model);
    let start = Transform::new(Vec3::new(0.3, -0.2, 4.0), Quat::IDENTITY);

    let focal = 60.0;
    let mut camera = TiledCamera::new(&engine, config(Lens::Pinhole, focal), 1).unwrap();
    assert!(camera.download_motion(&engine).is_err());
    camera.set_camera_pose(0, start).unwrap();
    camera.dispatch(&engine, &model, &state).unwrap();
    let (first, bodies) = frame(&mut camera, &engine);
    assert!(first.iter().all(|m| m.x == 0.0 && m.y == 0.0));
    assert!(bodies.iter().all(|&b| b == WORLD_BODY_ID));
    let (dx, dy) = (0.12, 0.05);
    let shifted = Transform::new(start.position + Vec3::new(dx, dy, 0.0), Quat::IDENTITY);
    camera.set_camera_pose(0, shifted).unwrap();
    camera.dispatch(&engine, &model, &state).unwrap();
    let (motion, _) = frame(&mut camera, &engine);
    let z = start.position.z;
    let (ex, ey) = (focal * dx / z, -focal * dy / z);
    for (i, m) in motion.iter().enumerate() {
        assert!(near(*m, ex, ey, 2e-3), "pixel {i}: {m:?} vs ({ex}, {ey})");
    }
    camera.reset_motion();
    camera.dispatch(&engine, &model, &state).unwrap();
    assert!(
        frame(&mut camera, &engine)
            .0
            .iter()
            .all(|m| m.x == 0.0 && m.y == 0.0)
    );
    assert_eq!(camera.dispatch_stats().motion_passes, 3);

    let moved = Transform::new(
        start.position + Vec3::new(-0.2, 0.15, -0.6),
        Quat::from_rotation_y(0.06) * Quat::from_rotation_x(-0.04),
    );
    let lenses = [
        (Lens::Pinhole, 60.0),
        (
            Lens::BrownConrady {
                k1: -0.2,
                k2: 0.05,
                p1: 0.002,
                p2: -0.001,
                k3: 0.0,
            },
            60.0,
        ),
        (
            Lens::KannalaBrandt {
                k1: 0.03,
                k2: -0.006,
                k3: 0.001,
                k4: -0.0002,
            },
            22.0,
        ),
        (Lens::Orthographic, 10.0),
    ];
    for (lens, focal) in lenses {
        let config = config(lens, focal);
        let mut camera = TiledCamera::new(&engine, config, 1).unwrap();
        camera.set_camera_pose(0, start).unwrap();
        camera.dispatch(&engine, &model, &state).unwrap();
        camera.set_camera_pose(0, moved).unwrap();
        camera.dispatch(&engine, &model, &state).unwrap();
        let (motion, bodies) = frame(&mut camera, &engine);
        let projection = config.camera_model();
        let (mut checked, mut missed) = (0, 0);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let i = camera.pixel_index(0, x, y);
                let (o, d) = projection.pixel_ray(x, y);
                let (o, d) = (moved.transform_point(o), moved.rotation * d);
                let t = -o.z / d.z;
                if !(t > 0.0) {
                    assert!(!motion[i].is_defined() && bodies[i] == MISS_SHAPE_ID);
                    missed += 1;
                    continue;
                }
                if t > 50.0 {
                    continue;
                }
                let p = o + d * t;
                let now = projection
                    .project(moved.inverse_transform_point(p))
                    .unwrap();
                let then = projection
                    .project(start.inverse_transform_point(p))
                    .unwrap();
                let (ex, ey) = (then[0] - now[0], then[1] - now[1]);
                let tolerance = 3e-3 + 2e-4 * ex.hypot(ey);
                assert!(
                    near(motion[i], ex, ey, tolerance),
                    "{lens:?} ({x}, {y}): {:?} vs ({ex}, {ey})",
                    motion[i]
                );
                assert_eq!(bodies[i], WORLD_BODY_ID);
                checked += 1;
            }
        }
        eprintln!("{lens:?}: {checked} pixels checked, {missed} misses");
        assert!(checked > 2000, "{lens:?}: {checked} pixels");
    }
}

/// Static backdrop at `z = -3` and a thin plate on body 0 at the origin facing the camera.
fn plate_scene(engine: &Engine) -> (Model, State) {
    let mut b = ModelBuilder::new();
    b.add_shape_plane(
        BodyId::NONE,
        Vec3::Z,
        Transform::from_translation(Vec3::new(0.0, 0.0, -3.0)),
    )
    .unwrap();
    let body = b.add_body(BodyParams::new());
    b.add_shape_box(body, PLATE, Transform::IDENTITY).unwrap();
    let mut model = b.build().unwrap();
    let state = upload(engine, &mut model);
    (model, state)
}

const PLATE: Vec3 = Vec3::new(2.0, 1.2, 0.05);
const EYE: Vec3 = Vec3::new(0.0, 0.0, 5.0);

fn spin(engine: &Engine, state: &mut State, angle: Real) {
    state.body_q.host_mut().unwrap()[0] = Transform::new(Vec3::ZERO, Quat::from_rotation_z(angle));
    state
        .upload_to_device(engine.device().unwrap(), engine.queue().unwrap())
        .unwrap();
}

/// Whether the pixel ray hits the plate face (`Some(true)`), the backdrop (`Some(false)`) or
/// lands within `margin` metres of the plate outline (`None`).
fn plate_pixel(
    config: &TiledCameraConfig,
    x: u32,
    y: u32,
    angle: Real,
    margin: Real,
) -> Option<bool> {
    let (o, d) = config.camera_model().pixel_ray(x, y);
    let o = o + EYE;
    let p = o + d * ((PLATE.z - o.z) / d.z);
    let local = Quat::from_rotation_z(-angle) * p;
    let inside = |m: Real| local.x.abs() < PLATE.x + m && local.y.abs() < PLATE.y + m;
    match (inside(-margin), inside(margin)) {
        (true, _) => Some(true),
        (false, false) => Some(false),
        _ => None,
    }
}

#[test]
#[ignore = "requires GPU"]
fn spinning_plate_moves_by_its_rotation_and_reports_its_body() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let engine = Engine::new_gpu().unwrap();
    let (model, mut state) = plate_scene(&engine);
    let scene = SensorScene::from_model(&engine, &model, Default::default()).unwrap();
    let config = config(Lens::Pinhole, 50.0);
    let pose = Transform::new(EYE, Quat::IDENTITY);
    let mut raw = TiledCamera::new(&engine, config, 1).unwrap();
    let mut pooled = TiledCamera::new(&engine, config, 1).unwrap();
    raw.set_camera_pose(0, pose).unwrap();
    pooled.set_camera_pose(0, pose).unwrap();
    let mut pool = pooled
        .output_pool(
            &engine,
            SensorFramePoolConfig {
                slots: 1,
                max_total_bytes: 1 << 20,
            },
        )
        .unwrap();
    let mut ring = ReadbackRing::new(
        &engine,
        ReadbackConfig {
            slots: 1,
            bytes_per_slot: 1 << 20,
            max_total_bytes: 1 << 20,
        },
    )
    .unwrap();
    let (start, step) = (0.3, 0.05);
    let mut pooled_frame = |state: &State| {
        let mut batch = SensorCommandBatch::new(&engine).unwrap();
        let encoded = pooled
            .encode_scene(
                &mut batch,
                &engine,
                &scene,
                state,
                &mut pool,
                ReadbackStamp::default(),
            )
            .unwrap()
            .unwrap();
        let submitted = batch.submit().unwrap();
        let frame = submitted.frame(&encoded.frame).unwrap();
        let motion = frame.channel::<MotionVector>(6).unwrap();
        let body = frame.channel::<u32>(7).unwrap();
        let ticket = ring
            .try_enqueue(
                &[
                    motion.readback_source(0..motion.len()).unwrap(),
                    body.readback_source(0..body.len()).unwrap(),
                ],
                ReadbackStamp::default(),
            )
            .unwrap()
            .unwrap();
        let read = ring.wait(&ticket, Duration::from_secs(30)).unwrap();
        (
            read.channel::<MotionVector>(0).unwrap(),
            read.channel::<u32>(1).unwrap(),
        )
    };
    for angle in [start, start + step] {
        spin(&engine, &mut state, angle);
        raw.dispatch_scene(&engine, &scene, &state).unwrap();
        let (motion, bodies) = pooled_frame(&state);
        assert_eq!(frame(&mut raw, &engine), (motion, bodies));
    }
    let (motion, bodies) = frame(&mut raw, &engine);
    let (c, s) = (step.cos(), step.sin());
    let (mut plate, mut backdrop) = (0, 0);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let i = raw.pixel_index(0, x, y);
            let m = motion[i];
            match plate_pixel(&config, x, y, start + step, 0.04) {
                Some(true) => {
                    let (a, b) = (Real::from(x) + 0.5 - 32.0, Real::from(y) + 0.5 - 24.0);
                    let (ex, ey) = (a * c - b * s - a, a * s + b * c - b);
                    assert!(near(m, ex, ey, 2e-3), "({x}, {y}): {m:?} vs ({ex}, {ey})");
                    assert_eq!(bodies[i], 0);
                    plate += 1;
                }
                Some(false) => {
                    assert!(near(m, 0.0, 0.0, 1e-6), "({x}, {y}): backdrop moved {m:?}");
                    assert_eq!(bodies[i], WORLD_BODY_ID);
                    backdrop += 1;
                }
                None => {}
            }
        }
    }
    eprintln!("spinning plate: {plate} plate and {backdrop} backdrop pixels");
    assert!(
        plate > 600 && backdrop > 800,
        "{plate} plate, {backdrop} backdrop pixels"
    );
}
