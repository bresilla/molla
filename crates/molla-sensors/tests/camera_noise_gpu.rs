//! Camera sensor noise against its host model: every GPU pixel equals `CameraNoise` applied to
//! the clean image at the same frame, pixel and lane; residuals over a flat lit wall follow
//! the shot, read and depth standard deviations; the pooled frame path draws what the raw
//! path draws.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::BodyId;
use molla_math::{Real, Transform, Vec3};
use molla_sensors::readback::{ReadbackConfig, ReadbackRing, ReadbackStamp};
use molla_sensors::{
    CameraChannels, CameraLight, CameraLights, CameraNoise, SensorCommandBatch,
    SensorFramePoolConfig, SensorScene, TiledCamera, TiledCameraConfig,
};
use molla_sim::{Model, ModelBuilder, State};
use std::time::Duration;

const WIDTH: u32 = 128;
const HEIGHT: u32 = 96;
const WALL_Z: Real = -6.0;
const CHANNELS: CameraChannels =
    CameraChannels(CameraChannels::COLOR.0 | CameraChannels::DEPTH.0 | CameraChannels::HDR_COLOR.0);
const NOISE: CameraNoise = CameraNoise {
    photons: 300.0,
    read: 0.01,
    depth: [0.002, 0.001],
    seed: 41,
};

struct Images {
    color: Vec<u32>,
    hdr: Vec<[f32; 3]>,
    depth: Vec<f32>,
}

fn scene(engine: &Engine) -> (Model, State, SensorScene) {
    let mut b = ModelBuilder::new();
    b.add_shape_box(
        BodyId::NONE,
        Vec3::new(20.0, 20.0, 0.5),
        Transform::from_translation(Vec3::new(0.0, 0.0, WALL_Z - 0.5)),
    )
    .unwrap();
    b.add_shape_sphere(
        BodyId::NONE,
        0.8,
        Transform::from_translation(Vec3::new(-0.8, 0.3, -3.0)),
    )
    .unwrap();
    let mut model = b.build().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    let mut state = model.state().unwrap();
    state.upload_to_device(device, queue).unwrap();
    let mut scene = SensorScene::from_model(engine, &model, Default::default()).unwrap();
    scene
        .set_shape_colors(
            engine,
            &[Vec3::new(0.6, 0.5, 0.4), Vec3::new(0.3, 0.7, 0.9)],
        )
        .unwrap();
    (model, state, scene)
}

fn config(noise: CameraNoise) -> TiledCameraConfig {
    TiledCameraConfig {
        width: WIDTH,
        height: HEIGHT,
        channels: CHANNELS,
        ambient: Vec3::splat(0.1),
        lights: CameraLights::one(CameraLight::directional(
            Vec3::NEG_Z,
            Vec3::new(0.7, 0.7, 0.7),
        )),
        max_distance: 50.0,
        noise,
        ..Default::default()
    }
}

fn images(camera: &mut TiledCamera, engine: &Engine) -> Images {
    let color = camera.download_color(engine).unwrap().to_vec();
    let hdr = camera
        .download_hdr_color(engine)
        .unwrap()
        .iter()
        .map(|c| c.as_vec3().to_array())
        .collect();
    let depth = camera
        .download_depth(engine)
        .unwrap()
        .iter()
        .map(|&d| d as f32)
        .collect();
    Images { color, hdr, depth }
}

/// Worst HDR and relative depth differences and the colour pixels one and more LSB off.
fn compare(clean: &Images, noisy: &Images, frame: u32) -> (f32, f32, usize, usize) {
    let (mut hdr, mut depth, mut one, mut more) = (0f32, 0f32, 0, 0);
    for i in 0..clean.depth.len() {
        let p = i as u32;
        let want = NOISE.hdr(clean.hdr[i], frame, p);
        for k in 0..3 {
            hdr = hdr.max((noisy.hdr[i][k] - want[k]).abs() / (1.0 + want[k]));
        }
        let d = NOISE.depth(clean.depth[i], frame, p);
        depth = depth.max((noisy.depth[i] - d).abs() / d.abs().max(1.0));
        let c = NOISE.color(clean.color[i], frame, p);
        for k in 0..4 {
            let lsb = ((noisy.color[i] >> (8 * k)) & 255).abs_diff((c >> (8 * k)) & 255);
            one += usize::from(lsb == 1);
            more += usize::from(lsb > 1);
        }
    }
    (hdr, depth, one, more)
}

#[test]
#[ignore = "requires GPU"]
fn noisy_frames_match_the_host_model_and_follow_their_deviations() {
    let engine = Engine::new_gpu().unwrap();
    let (_, state, scene) = scene(&engine);
    let mut camera = TiledCamera::new(&engine, config(CameraNoise::NONE), 1).unwrap();
    camera
        .set_camera_look_at(
            0,
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::new(0.0, 0.0, -5.0),
            Vec3::Y,
        )
        .unwrap();
    camera.dispatch_scene(&engine, &scene, &state).unwrap();
    let clean = images(&mut camera, &engine);
    assert_eq!(camera.noise_frame(), 0);
    assert_eq!(camera.dispatch_stats().noise_passes, 0);
    camera.set_config(config(NOISE)).unwrap();
    let mut previous: Option<Images> = None;
    for frame in 0..2 {
        assert_eq!(camera.noise_frame(), frame);
        camera.dispatch_scene(&engine, &scene, &state).unwrap();
        let noisy = images(&mut camera, &engine);
        let (hdr, depth, one, more) = compare(&clean, &noisy, frame);
        eprintln!(
            "frame {frame}: hdr {hdr:.2e}, depth {depth:.2e}, colour {one} one-LSB, {more} more"
        );
        assert!(hdr < 2e-5 && depth < 2e-6, "frame {frame}: {hdr} {depth}");
        assert_eq!(more, 0, "frame {frame}");
        assert!(
            one * 1000 < clean.color.len() * 3,
            "frame {frame}: {one} one-LSB"
        );
        if let Some(previous) = &previous {
            let same = (0..noisy.depth.len())
                .filter(|&i| noisy.depth[i] == previous.depth[i])
                .count();
            assert!(
                same * 100 < noisy.depth.len(),
                "{same} depths repeat a frame"
            );
        }
        previous = Some(noisy);
    }
    assert_eq!(camera.dispatch_stats().noise_passes, 2);
    let noisy = previous.unwrap();
    let (mut wall, mut sum, mut square, mut depth_sum, mut depth_square) = (0, 0.0, 0.0, 0.0, 0.0);
    for y in 0..HEIGHT {
        for x in WIDTH / 2..WIDTH {
            let i = camera.pixel_index(0, x, y);
            let (c, d) = (clean.hdr[i], clean.depth[i]);
            if !(d > 0.0) || (c[0] - clean.hdr[camera.pixel_index(0, WIDTH - 1, 0)][0]).abs() > 1e-6
            {
                continue;
            }
            for k in 0..3 {
                let z = f64::from((noisy.hdr[i][k] - c[k]) / NOISE.sigma(c[k]));
                sum += z;
                square += z * z;
            }
            let s = NOISE.depth[0] + NOISE.depth[1] * d * d;
            let z = f64::from((noisy.depth[i] - d) / s);
            depth_sum += z;
            depth_square += z * z;
            wall += 1;
        }
    }
    let n = f64::from(wall);
    let (mean, var) = (sum / (3.0 * n), square / (3.0 * n));
    let (depth_mean, depth_var) = (depth_sum / n, depth_square / n);
    eprintln!(
        "{wall} wall pixels: hdr z {mean:.3} / {var:.3}, depth z {depth_mean:.3} / {depth_var:.3}"
    );
    assert!(wall > 4000, "{wall} wall pixels");
    assert!(
        mean.abs() < 0.05 && (var - 1.0).abs() < 0.06,
        "hdr {mean} {var}"
    );
    assert!(
        depth_mean.abs() < 0.06 && (depth_var - 1.0).abs() < 0.08,
        "depth {depth_mean} {depth_var}"
    );
}

#[test]
#[ignore = "requires GPU"]
fn pooled_frames_draw_the_noise_of_raw_frames() {
    let engine = Engine::new_gpu().unwrap();
    let (_, state, scene) = scene(&engine);
    let mut raw = TiledCamera::new(&engine, config(NOISE), 2).unwrap();
    let mut pooled = TiledCamera::new(&engine, config(NOISE), 2).unwrap();
    for camera in [&mut raw, &mut pooled] {
        camera
            .set_camera_look_at(
                0,
                Vec3::new(0.0, 0.0, 2.0),
                Vec3::new(0.0, 0.0, -5.0),
                Vec3::Y,
            )
            .unwrap();
        camera
            .set_camera_look_at(
                1,
                Vec3::new(1.0, 0.5, 1.0),
                Vec3::new(0.0, 0.0, -5.0),
                Vec3::Y,
            )
            .unwrap();
        camera.set_noise_frame(7);
    }
    raw.dispatch_scene(&engine, &scene, &state).unwrap();
    let expected = images(&mut raw, &engine);
    let mut pool = pooled
        .output_pool(
            &engine,
            SensorFramePoolConfig {
                slots: 1,
                max_total_bytes: 1 << 22,
            },
        )
        .unwrap();
    let mut ring = ReadbackRing::new(
        &engine,
        ReadbackConfig {
            slots: 1,
            bytes_per_slot: 1 << 21,
            max_total_bytes: 1 << 21,
        },
    )
    .unwrap();
    let mut batch = SensorCommandBatch::new(&engine).unwrap();
    let encoded = pooled
        .encode_scene(
            &mut batch,
            &engine,
            &scene,
            &state,
            &mut pool,
            ReadbackStamp::default(),
        )
        .unwrap()
        .unwrap();
    let submitted = batch.submit().unwrap();
    let frame = submitted.frame(&encoded.frame).unwrap();
    let depth = frame.channel::<Real>(0).unwrap();
    let color = frame.channel::<u32>(1).unwrap();
    let hdr = frame.channel::<Vec3>(5).unwrap();
    let ticket = ring
        .try_enqueue(
            &[
                depth.readback_source(0..depth.len()).unwrap(),
                color.readback_source(0..color.len()).unwrap(),
                hdr.readback_source(0..hdr.len()).unwrap(),
            ],
            ReadbackStamp::default(),
        )
        .unwrap()
        .unwrap();
    let read = ring.wait(&ticket, Duration::from_secs(30)).unwrap();
    let depth: Vec<f32> = read
        .channel::<Real>(0)
        .unwrap()
        .iter()
        .map(|&d| d as f32)
        .collect();
    let color = read.channel::<u32>(1).unwrap();
    let hdr: Vec<[f32; 3]> = read
        .channel::<Vec3>(2)
        .unwrap()
        .iter()
        .map(|c| c.as_vec3().to_array())
        .collect();
    assert_eq!(pooled.noise_frame(), 8);
    assert_eq!(depth, expected.depth);
    assert_eq!(color, expected.color);
    assert_eq!(hdr, expected.hdr);
}
