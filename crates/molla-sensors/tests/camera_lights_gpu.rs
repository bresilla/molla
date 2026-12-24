//! Camera lights on the GPU against closed forms and a CPU reference. A floor under a point
//! light falls off as `h / r^3`, a spot light is full inside its inner angle, dark past the
//! outer one and glTF-smooth between, and a box under a tilted sun shadows exactly its swept
//! footprint. A scene lit by every light kind matches a CPU render pixel for pixel on the
//! model and owned-scene paths and through the frame pool, and shadow rays of a camera in a
//! world see that world's cloth and particle cloud only, darkening exactly the floor pixels a
//! closed-form trace of the cloth rectangle and grain spheres puts in full shadow.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_math::{Real, Transform, Vec3};
use molla_sensors::readback::{ReadbackConfig, ReadbackRing, ReadbackStamp};
use molla_sensors::{
    CameraChannels as Ch, CameraLight, CameraLights, CpuRaycaster, ParticleCloud,
    SensorCommandBatch, SensorFramePoolConfig, SensorScene, SensorSceneOptions, TiledCamera,
    TiledCameraConfig, camera_light::shade,
};
use molla_sim::runtime::{
    BodyDesc, BodyKind, ColliderDesc, ColliderGeometry, ColliderHandle, RigidScene,
};
use molla_sim::{BodyParams, INVALID_VERT, Model, ModelBuilder, State};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;
use wgpu::util::DeviceExt;

static GPU: Mutex<()> = Mutex::new(());

const SIZE: u32 = 128;
const EYE: Vec3 = Vec3::new(0.0, 5.0, 0.0);
const FLOOR: Vec3 = Vec3::new(0.8, 0.6, 0.4);
const BOX: Vec3 = Vec3::new(0.3, 0.5, 0.9);
const RANGE: f32 = 30.0;
const CLOTH: usize = 100;
const CLOUD: usize = 101;
const CLOUD_RADIUS: f32 = 0.15;

#[derive(Clone, Copy)]
enum Solid {
    Plane,
    Cuboid(Vec3),
    Ball(Real),
    Capsule(Real, Real),
}

/// Rigid shape: world (-1 shared), centre, geometry and albedo.
#[derive(Clone, Copy)]
struct Shape {
    world: i32,
    at: Vec3,
    solid: Solid,
    color: Vec3,
}

fn floor() -> Shape {
    Shape {
        world: -1,
        at: Vec3::ZERO,
        solid: Solid::Plane,
        color: FLOOR,
    }
}

fn shared(at: Vec3, solid: Solid, color: Vec3) -> Shape {
    Shape {
        world: -1,
        at,
        solid,
        color,
    }
}

fn builder(shapes: &[Shape]) -> ModelBuilder {
    let mut b = ModelBuilder::new();
    for shape in shapes {
        let (body, pose) = if shape.world < 0 {
            (BodyId::NONE, Transform::from_translation(shape.at))
        } else {
            let params = BodyParams::new()
                .with_pose(Transform::from_translation(shape.at))
                .with_world(WorldId(shape.world as u32));
            (b.add_body(params), Transform::IDENTITY)
        };
        let id = match shape.solid {
            Solid::Plane => b.add_shape_plane(body, Vec3::Y, pose),
            Solid::Cuboid(half) => b.add_shape_box(body, half, pose),
            Solid::Ball(r) => b.add_shape_sphere(body, r, pose),
            Solid::Capsule(half_height, r) => b.add_shape_capsule(body, half_height, r, pose),
        }
        .unwrap();
        b.set_shape_visual_material(id, shape.color, 0.0, 0.5)
            .unwrap();
    }
    b
}

struct Setup {
    engine: Engine,
    model: Model,
    state: State,
}

fn setup(model: Model) -> Setup {
    let engine = Engine::new_gpu().unwrap();
    let mut model = model;
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    model.upload_to_device(device, queue).unwrap();
    let mut state = model.state().unwrap();
    state.upload_to_device(device, queue).unwrap();
    Setup {
        engine,
        model,
        state,
    }
}

/// CPU scene of everything a camera of `world` sees, with each collider's label and albedo.
struct Cpu {
    scene: RigidScene,
    labels: BTreeMap<ColliderHandle, (usize, Vec3)>,
}

impl Cpu {
    fn new() -> Self {
        Self {
            scene: RigidScene::new().unwrap(),
            labels: BTreeMap::new(),
        }
    }

    fn add(&mut self, at: Vec3, geometry: ColliderGeometry, label: usize, color: Vec3) {
        let body = self
            .scene
            .insert_body(BodyDesc {
                kind: BodyKind::Fixed,
                params: BodyParams::new().with_pose(Transform::from_translation(at)),
                ..Default::default()
            })
            .unwrap();
        let mut desc = ColliderDesc::new(geometry);
        desc.parent = Some(body);
        let handle = self.scene.insert_collider(desc).unwrap();
        self.labels.insert(handle, (label, color));
    }

    fn rigid(shapes: &[Shape], world: i32) -> Self {
        let mut cpu = Self::new();
        for (label, shape) in shapes.iter().enumerate() {
            if world >= 0 && shape.world >= 0 && shape.world != world {
                continue;
            }
            let geometry = match shape.solid {
                Solid::Plane => ColliderGeometry::Plane { normal: Vec3::Y },
                Solid::Cuboid(half_extents) => ColliderGeometry::Cuboid { half_extents },
                Solid::Ball(radius) => ColliderGeometry::Ball { radius },
                Solid::Capsule(half_height, radius) => ColliderGeometry::Capsule {
                    half_height,
                    radius,
                },
            };
            cpu.add(shape.at, geometry, label, shape.color);
        }
        cpu
    }
}

#[derive(Clone, Copy, Debug)]
struct Pixel {
    label: usize,
    t: Real,
    hdr: Vec3,
}

/// CPU render of camera `pose`: nearest hits and the host lighting with CPU shadow rays.
fn cpu_render(cpu: &Cpu, config: &TiledCameraConfig, pose: Transform) -> Vec<Option<Pixel>> {
    let camera = config.camera_model();
    let max = Real::from(config.max_distance);
    let mut caster = CpuRaycaster::default();
    let mut out = Vec::new();
    for y in 0..config.height {
        for x in 0..config.width {
            let d = pose.rotation * camera.pixel_direction(x, y);
            let hit = caster.cast_ray(&cpu.scene, pose.position, d, max).unwrap();
            out.push(hit.filter(|h| h.distance < max).map(|hit| {
                let (label, albedo) = cpu.labels[&hit.collider];
                let hdr = shade(
                    config.ambient,
                    &config.lights,
                    albedo,
                    hit.point,
                    hit.normal,
                    hit.distance,
                    max,
                    |ray| {
                        caster
                            .cast_ray(&cpu.scene, ray.origin, ray.direction, ray.max_distance)
                            .unwrap()
                            .is_some_and(|h| h.distance < ray.max_distance)
                    },
                );
                Pixel {
                    label,
                    t: hit.distance,
                    hdr,
                }
            }));
        }
    }
    out
}

struct Frame {
    depth: Vec<Real>,
    color: Vec<u32>,
    shape: Vec<u32>,
    hdr: Vec<Vec3>,
}

fn download(camera: &mut TiledCamera, engine: &Engine) -> Frame {
    Frame {
        depth: camera.download_depth(engine).unwrap().to_vec(),
        color: camera.download_color(engine).unwrap().to_vec(),
        shape: camera.download_shape_index(engine).unwrap().to_vec(),
        hdr: camera.download_hdr_color(engine).unwrap().to_vec(),
    }
}

fn close(a: Vec3, b: Vec3) -> bool {
    (a - b).abs().max_element() <= 1e-4 + 1e-3 * b.abs().max_element()
}

fn config(width: u32, height: u32, ambient: Vec3, lights: &[CameraLight]) -> TiledCameraConfig {
    TiledCameraConfig {
        width,
        height,
        fov_y_radians: 60f32.to_radians(),
        channels: Ch::ALL,
        ambient,
        lights: CameraLights::new(lights).unwrap(),
        max_distance: RANGE,
        ..Default::default()
    }
}

/// Camera straight above the origin, image +x along world +x.
fn overhead(engine: &Engine, config: TiledCameraConfig) -> TiledCamera {
    let mut camera = TiledCamera::new(engine, config, 1).unwrap();
    camera
        .set_camera_look_at(0, EYE, Vec3::ZERO, -Vec3::Z)
        .unwrap();
    camera
}

/// Floor point of each overhead pixel, from the pixel ray and the plane.
fn floor_points(camera: &TiledCamera) -> Vec<Vec3> {
    let config = camera.config();
    let model = config.camera_model();
    let pose = camera.poses_host().unwrap()[0];
    let mut points = Vec::new();
    for y in 0..config.height {
        for x in 0..config.width {
            let d = pose.rotation * model.pixel_direction(x, y);
            points.push(pose.position + d * (pose.position.y / -d.y));
        }
    }
    points
}

fn packed(hdr: Vec3) -> [u32; 3] {
    hdr.to_array()
        .map(|c| (c.clamp(0.0, 1.0) as f32 * 255.0 + 0.5) as u32)
}

fn assert_color_packs_hdr(frame: &Frame) {
    for (i, (&c, &hdr)) in frame.color.iter().zip(&frame.hdr).enumerate() {
        let want = packed(hdr);
        let got = [c & 255, (c >> 8) & 255, (c >> 16) & 255];
        let off = (0..3).map(|k| got[k].abs_diff(want[k])).max().unwrap();
        assert!(off <= 1, "pixel {i}: color {got:?} for hdr {hdr}");
    }
}

#[test]
#[ignore = "requires GPU"]
fn point_light_falls_off_with_inverse_square_and_cosine() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = setup(builder(&[floor()]).build().unwrap());
    let lamp = Vec3::new(0.7, 2.0, -0.4);
    let intensity = Vec3::new(6.0, 4.0, 2.0);
    let light = CameraLight::point(lamp, intensity);
    let mut camera = overhead(&s.engine, config(SIZE, SIZE, Vec3::ZERO, &[light]));
    camera.dispatch(&s.engine, &s.model, &s.state).unwrap();
    let open = download(&mut camera, &s.engine);
    let points = floor_points(&camera);
    for (i, p) in points.iter().enumerate() {
        let r = (lamp - *p).length();
        let want = FLOOR * intensity * (lamp.y / (r * r * r));
        assert!(
            open.depth[i] > 0.0 && open.shape[i] == 0,
            "pixel {i} missed"
        );
        assert!(
            close(open.hdr[i], want),
            "pixel {i} at {p}: {} vs {want}",
            open.hdr[i]
        );
    }
    assert_color_packs_hdr(&open);

    let before = camera.dispatch_stats().shadow_passes;
    camera
        .set_config(config(SIZE, SIZE, Vec3::ZERO, &[light.with_shadows()]))
        .unwrap();
    camera.dispatch(&s.engine, &s.model, &s.state).unwrap();
    assert_eq!(camera.dispatch_stats().shadow_passes, before + 1);
    let shadowed = download(&mut camera, &s.engine);
    for (i, (a, b)) in shadowed.hdr.iter().zip(&open.hdr).enumerate() {
        assert!(close(*a, *b), "pixel {i} shadowed itself: {a} vs {b}");
    }
}

#[test]
#[ignore = "requires GPU"]
fn spot_light_cone_edges_follow_the_inner_and_outer_angles() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = setup(builder(&[floor()]).build().unwrap());
    let at = Vec3::new(0.3, 3.0, 0.2);
    let (inner, outer): (Real, Real) = (20f64.to_radians(), 35f64.to_radians());
    let light = CameraLight::spot(at, -Vec3::Y, inner, outer, Vec3::splat(9.0)).with_shadows();
    let mut camera = overhead(&s.engine, config(SIZE, SIZE, Vec3::ZERO, &[light]));
    camera.dispatch(&s.engine, &s.model, &s.state).unwrap();
    let frame = download(&mut camera, &s.engine);
    let footprint = 2.0 * EYE.y * 30f64.to_radians().tan() / SIZE as Real;
    let (inner_radius, outer_radius) = (at.y * inner.tan(), at.y * outer.tan());
    let (mut full, mut dark, mut rim, mut edge) = (0, 0, 0, 0.0_f64);
    for (i, p) in floor_points(&camera).iter().enumerate() {
        let r = (at - *p).length();
        let cos = at.y / r;
        let s = ((cos - outer.cos()) / (inner.cos() - outer.cos())).clamp(0.0, 1.0);
        let lit = Vec3::splat(9.0) * FLOOR * (cos / (r * r));
        let want = lit * (s * s);
        let hdr = frame.hdr[i];
        assert!(close(hdr, want), "pixel {i} at {p}: {hdr} vs {want}");
        let radius = Vec3::new(p.x - at.x, 0.0, p.z - at.z).length();
        if radius < inner_radius - footprint {
            assert!(
                close(hdr, lit),
                "pixel {i} inside the inner cone: {hdr} vs {lit}"
            );
            full += 1;
        } else if radius > outer_radius + footprint {
            assert_eq!(hdr, Vec3::ZERO, "pixel {i} outside the outer cone");
            dark += 1;
        } else if hdr.x > 1e-3 * lit.x && hdr.x < (1.0 - 1e-3) * lit.x {
            rim += 1;
        }
        if hdr.x > 0.0 {
            edge = edge.max(radius);
        }
    }
    assert!(
        full > 1200 && dark > 3000 && rim > 1000,
        "{full} {dark} {rim}"
    );
    assert!(
        (edge - outer_radius).abs() < 1.5 * footprint,
        "outermost lit radius {edge} vs {outer_radius}"
    );
    assert_color_packs_hdr(&frame);
}

#[test]
#[ignore = "requires GPU"]
fn box_shadow_edge_matches_the_swept_footprint() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let half = Vec3::splat(0.5);
    let centre = Vec3::new(0.0, 1.0, 0.0);
    let shapes = [floor(), shared(centre, Solid::Cuboid(half), BOX)];
    let s = setup(builder(&shapes).build().unwrap());
    let tilt: Real = 45f64.to_radians();
    let sun = CameraLight::directional(Vec3::new(tilt.sin(), -tilt.cos(), 0.0), Vec3::ONE);
    let ambient = Vec3::splat(0.1);
    let mut camera = overhead(
        &s.engine,
        config(SIZE, SIZE, ambient, &[sun.with_shadows()]),
    );
    camera.dispatch(&s.engine, &s.model, &s.state).unwrap();
    let frame = download(&mut camera, &s.engine);
    let (low, high) = (centre - half, centre + half);
    let x = (low.x + low.y * tilt.tan(), high.x + high.y * tilt.tan());
    let z = (low.z, high.z);
    let inside = |p: Vec3| {
        let dx = (p.x - x.0).min(x.1 - p.x);
        let dz = (p.z - z.0).min(z.1 - p.z);
        dx.min(dz)
    };
    let margin = 0.05;
    let (dark, bright) = (FLOOR * ambient, FLOOR * (ambient + Vec3::splat(tilt.cos())));
    let (mut shadowed, mut lit, mut top) = (0, 0, 0);
    for (i, p) in floor_points(&camera).iter().enumerate() {
        let q = EYE + (*p - EYE) * ((EYE.y - high.y) / EYE.y);
        match frame.shape[i] {
            0 if inside(*p) > margin => {
                assert!(
                    close(frame.hdr[i], dark),
                    "pixel {i} at {p} should be shadowed"
                );
                shadowed += 1;
            }
            0 if inside(*p) < -margin => {
                assert!(
                    close(frame.hdr[i], bright),
                    "pixel {i} at {p} should be lit"
                );
                lit += 1;
            }
            1 if q.x.abs().max(q.z.abs()) < half.x - margin => {
                let want = BOX * (ambient + Vec3::splat(tilt.cos()));
                assert!(close(frame.hdr[i], want), "box top pixel {i} at {q}");
                top += 1;
            }
            _ => {}
        }
    }
    assert!(
        shadowed > 300 && lit > 10000 && top > 300,
        "{shadowed} {lit} {top}"
    );
}

/// Floor, box, ball and capsule under a sun, two points and a spot, three casting shadows.
fn mixed() -> ([Shape; 4], TiledCameraConfig) {
    let shapes = [
        floor(),
        shared(
            Vec3::new(-1.0, 0.3, 0.5),
            Solid::Cuboid(Vec3::new(0.4, 0.3, 0.4)),
            BOX,
        ),
        shared(
            Vec3::new(1.0, 0.5, -0.5),
            Solid::Ball(0.5),
            Vec3::new(0.9, 0.2, 0.2),
        ),
        shared(
            Vec3::new(0.2, 0.6, 1.2),
            Solid::Capsule(0.4, 0.2),
            Vec3::new(0.2, 0.9, 0.3),
        ),
    ];
    let spot_at = Vec3::new(1.5, 3.0, 1.5);
    let lights = [
        CameraLight::directional(Vec3::new(0.3, -1.0, 0.2), Vec3::splat(0.6)).with_shadows(),
        CameraLight::point(Vec3::new(-0.5, 2.5, -1.0), Vec3::new(3.0, 2.5, 2.0)).with_shadows(),
        CameraLight::spot(
            spot_at,
            Vec3::new(0.5, 0.0, 0.5) - spot_at,
            15f64.to_radians(),
            30f64.to_radians(),
            Vec3::splat(8.0),
        )
        .with_shadows(),
        CameraLight::point(Vec3::new(2.0, 1.0, -2.0), Vec3::splat(1.0)),
    ];
    (shapes, config(160, 120, Vec3::splat(0.05), &lights))
}

fn mixed_camera(engine: &Engine, config: TiledCameraConfig) -> TiledCamera {
    let mut camera = TiledCamera::new(engine, config, 2).unwrap();
    camera
        .set_camera_look_at(0, Vec3::new(4.0, 4.0, 4.0), Vec3::ZERO, Vec3::Y)
        .unwrap();
    camera
        .set_camera_look_at(
            1,
            Vec3::new(-3.0, 5.0, 2.0),
            Vec3::new(0.3, 0.0, 0.0),
            Vec3::Y,
        )
        .unwrap();
    camera
}

/// Check one camera of `frame` against the CPU; returns how many pixels disagree.
fn compare(
    frame: &Frame,
    camera: usize,
    cpu: &[Option<Pixel>],
    label: impl Fn(u32) -> usize,
) -> (usize, usize) {
    let n = cpu.len();
    let (mut labels, mut shading) = (0, 0);
    for (k, want) in cpu.iter().enumerate() {
        let i = camera * n + k;
        let got = (frame.shape[i] != u32::MAX).then(|| label(frame.shape[i]));
        if got != want.map(|p| p.label) {
            labels += 1;
            continue;
        }
        let Some(want) = want else { continue };
        assert!(
            (frame.depth[i] - want.t).abs() < 2e-3,
            "camera {camera} pixel {k}: depth {} vs {}",
            frame.depth[i],
            want.t
        );
        if !close(frame.hdr[i], want.hdr) {
            shading += 1;
        }
    }
    (labels, shading)
}

#[test]
#[ignore = "requires GPU"]
fn every_light_kind_matches_the_cpu_on_model_and_scene_paths() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let (shapes, config) = mixed();
    let s = setup(builder(&shapes).build().unwrap());
    let scene =
        SensorScene::from_model(&s.engine, &s.model, SensorSceneOptions::default()).unwrap();
    let mut camera = mixed_camera(&s.engine, config);
    let cpu = Cpu::rigid(&shapes, -1);
    let mut unshadowed = config;
    for light in unshadowed.lights.as_mut_slice() {
        light.cast_shadows = false;
    }
    let poses = camera.poses_host().unwrap().to_vec();
    let mut frames = Vec::new();
    for path in ["model", "scene"] {
        let before = camera.dispatch_stats().shadow_passes;
        match path {
            "model" => camera.dispatch(&s.engine, &s.model, &s.state).unwrap(),
            _ => camera.dispatch_scene(&s.engine, &scene, &s.state).unwrap(),
        }
        assert_eq!(camera.dispatch_stats().shadow_passes, before + 3);
        let frame = download(&mut camera, &s.engine);
        for (c, &pose) in poses.iter().enumerate() {
            let want = cpu_render(&cpu, &config, pose);
            let open = cpu_render(&cpu, &unshadowed, pose);
            let darker = want
                .iter()
                .zip(&open)
                .filter(|(a, b)| a.zip(**b).is_some_and(|(a, b)| !close(a.hdr, b.hdr)))
                .count();
            let (labels, shading) = compare(&frame, c, &want, |id| id as usize);
            let n = want.len();
            assert!(
                darker > n / 50,
                "{path} camera {c}: shadows dim only {darker} pixels"
            );
            assert!(
                labels <= n / 200 && shading <= n / 100,
                "{path} camera {c}: {labels} label and {shading} shading mismatches of {n}"
            );
        }
        assert_color_packs_hdr(&frame);
        frames.push(frame);
    }

    let mut pool = camera
        .output_pool(
            &s.engine,
            SensorFramePoolConfig {
                slots: 1,
                max_total_bytes: 16 << 20,
            },
        )
        .unwrap();
    let mut batch = SensorCommandBatch::new(&s.engine).unwrap();
    let encoded = camera
        .encode_scene(
            &mut batch,
            &s.engine,
            &scene,
            &s.state,
            &mut pool,
            ReadbackStamp::default(),
        )
        .unwrap()
        .unwrap();
    let submitted = batch.submit().unwrap();
    let hdr = submitted
        .frame(&encoded.frame)
        .unwrap()
        .channel::<Vec3>(5)
        .unwrap();
    let mut ring = ReadbackRing::new(
        &s.engine,
        ReadbackConfig {
            slots: 1,
            bytes_per_slot: 4 << 20,
            max_total_bytes: 4 << 20,
        },
    )
    .unwrap();
    let ticket = ring
        .try_enqueue(
            &[hdr.readback_source(0..hdr.len()).unwrap()],
            ReadbackStamp::default(),
        )
        .unwrap()
        .unwrap();
    let pooled = ring.wait(&ticket, Duration::from_secs(30)).unwrap();
    assert_eq!(pooled.channel::<Vec3>(0).unwrap(), frames[1].hdr);
}

#[test]
#[ignore = "requires GPU"]
fn depth_of_field_hdr_is_the_mean_of_its_aperture_samples() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let s = setup(builder(&[floor()]).build().unwrap());
    let light = CameraLight::point(Vec3::new(0.4, 2.0, 0.3), Vec3::splat(5.0)).with_shadows();
    let pinhole = config(64, 64, Vec3::splat(0.05), &[light]);
    let mut camera = overhead(&s.engine, pinhole);
    camera.dispatch(&s.engine, &s.model, &s.state).unwrap();
    let sharp = download(&mut camera, &s.engine);
    let mut blurred = pinhole;
    blurred.optics.lens_diameter_m = 0.3;
    blurred.optics.focal_distance_m = EYE.y as f32;
    blurred.optics.aperture_samples = 6;
    camera.set_config(blurred).unwrap();
    let before = camera.dispatch_stats().shadow_passes;
    camera.dispatch(&s.engine, &s.model, &s.state).unwrap();
    assert_eq!(camera.dispatch_stats().shadow_passes, before + 6);
    let focused = download(&mut camera, &s.engine);
    for (i, (a, b)) in focused.hdr.iter().zip(&sharp.hdr).enumerate() {
        assert!(close(*a, *b), "pixel {i}: focused floor {a} vs pinhole {b}");
    }
}

/// Floor, a world 0 cloth and a world 1 particle cloud above it under a tilted sun.
fn layered() -> (Model, Vec<Vec3>) {
    let mut b = builder(&[floor()]);
    let ([x0, x1], y, [z0, z1]) = CLOTH_RECT;
    b.add_cloth_grid(
        Vec3::new(x0, y, z0),
        Vec3::X * (x1 - x0),
        Vec3::Z * (z1 - z0),
        5,
        5,
        0.05,
        0.02,
        5.0e-6,
        0.1,
        WorldId(0),
    );
    let cloud = (0..9)
        .map(|k| {
            Vec3::new(
                0.8 + 0.3 * (k % 3) as Real,
                1.0,
                -0.3 + 0.3 * (k / 3) as Real,
            )
        })
        .collect();
    (b.build().unwrap(), cloud)
}

/// Corners of the flat cloth of [`layered`]: `x` and `z` ranges at height `y`.
const CLOTH_RECT: ([Real; 2], Real, [Real; 2]) = ([-1.6, -0.4], 1.2, [-0.6, 0.6]);

/// Closed-form full shadow of floor point `p` under the overhead camera. Floor point `p` is
/// dark when the ray `p + s l` toward the sun crosses the cloth rectangle or passes within
/// `CLOUD_RADIUS` of a grain centre `c` ahead of it (`|(c - p) x l| < r`, `(c - p) . l > 0`),
/// and the eye still sees it: the segment from `EYE` to `p` crosses neither the rectangle nor
/// any grain.
fn analytic_shadow(p: Vec3, l: Vec3, cloth: bool, grains: &[Vec3]) -> bool {
    let ([x0, x1], y, [z0, z1]) = CLOTH_RECT;
    let in_rect = |q: Vec3| (x0..=x1).contains(&q.x) && (z0..=z1).contains(&q.z);
    let r = Real::from(CLOUD_RADIUS);
    let ray_hits = |c: Vec3| (c - p).dot(l) > 0.0 && (c - p).cross(l).length() < r;
    let segment_hits = |c: Vec3| {
        let d = p - EYE;
        let s = ((c - EYE).dot(d) / d.length_squared()).clamp(0.0, 1.0);
        (EYE + d * s - c).length() < r
    };
    let cloth_blocks_sun = cloth && in_rect(p + l * (y / l.y));
    let hidden_by_cloth = cloth && in_rect(EYE + (p - EYE) * ((EYE.y - y) / EYE.y));
    let dark = cloth_blocks_sun || grains.iter().any(|&c| ray_hits(c));
    dark && !hidden_by_cloth && !grains.iter().any(|&c| segment_hits(c))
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

#[test]
#[ignore = "requires GPU"]
fn shadow_rays_see_the_camera_world_and_its_deformables() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let (model, cloud) = layered();
    let s = setup(model);
    let options = SensorSceneOptions {
        particle_clouds: 1,
        ..Default::default()
    };
    let mut scene = SensorScene::from_model(&s.engine, &s.model, options).unwrap();
    let contents: Vec<[f32; 4]> = cloud
        .iter()
        .map(|c| [c.x as f32, c.y as f32, c.z as f32, 0.0])
        .collect();
    let device = s.engine.device().unwrap();
    let positions = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("shadow cloud"),
        contents: bytemuck::cast_slice(&contents),
        usage: wgpu::BufferUsages::STORAGE,
    });
    scene
        .set_particle_cloud(
            0,
            Some(ParticleCloud {
                positions,
                count: cloud.len() as u32,
                radius: CLOUD_RADIUS,
                world: 1,
            }),
        )
        .unwrap();
    let cloth_color = Vec3::new(0.9, 0.9, 0.2);
    let cloud_color = Vec3::new(0.2, 0.9, 0.9);
    let mut colors = vec![FLOOR; scene.shape_id_count()];
    let layer = scene.deformable_shapes().unwrap();
    let cloud_shape = scene.particle_cloud_shape(0).unwrap();
    for (id, color) in colors.iter_mut().enumerate() {
        if layer.contains(id as u32) {
            *color = cloth_color;
        } else if id as u32 == cloud_shape {
            *color = cloud_color;
        }
    }
    scene.set_shape_colors(&s.engine, &colors).unwrap();
    let label = |id: u32| {
        if id == cloud_shape {
            CLOUD
        } else if layer.contains(id) {
            CLOTH
        } else {
            id as usize
        }
    };

    let tilt: Real = 30f64.to_radians();
    let sun = CameraLight::directional(Vec3::new(tilt.sin(), -tilt.cos(), 0.0), Vec3::ONE);
    let config = config(SIZE, SIZE, Vec3::splat(0.1), &[sun.with_shadows()]);
    let worlds = [0, 1, -1];
    let mut camera = TiledCamera::new(&s.engine, config, worlds.len()).unwrap();
    for (c, &world) in worlds.iter().enumerate() {
        camera
            .set_camera_look_at(c, EYE, Vec3::ZERO, -Vec3::Z)
            .unwrap();
        camera.set_camera_world(c, world).unwrap();
    }
    camera.dispatch_scene(&s.engine, &scene, &s.state).unwrap();
    let frame = download(&mut camera, &s.engine);
    let pose = camera.poses_host().unwrap()[0];
    let triangles = cloth_triangles(&s.model, &s.state);
    let dark = FLOOR * 0.1;
    let floor_at = floor_points(&camera);
    let (toward_sun, _) = sun.toward(Vec3::ZERO);
    for (c, &world) in worlds.iter().enumerate() {
        let mut cpu = Cpu::rigid(&[floor()], world);
        if world != 1 {
            for &[v0, v1, v2] in &triangles {
                cpu.add(
                    Vec3::ZERO,
                    ColliderGeometry::Triangle { v0, v1, v2 },
                    CLOTH,
                    cloth_color,
                );
            }
        }
        if world != 0 {
            for &at in &cloud {
                let radius = Real::from(CLOUD_RADIUS);
                cpu.add(at, ColliderGeometry::Ball { radius }, CLOUD, cloud_color);
            }
        }
        let want = cpu_render(&cpu, &config, pose);
        let (labels, shading) = compare(&frame, c, &want, label);
        let n = want.len();
        assert!(
            labels <= n / 200 && shading <= n / 100,
            "world {world}: {labels} label and {shading} shading mismatches of {n}"
        );
        let grains: &[Vec3] = if world == 0 { &[] } else { &cloud };
        let (mut expected, mut mismatched) = (0, 0);
        for (k, &p) in floor_at.iter().enumerate() {
            let i = c * n + k;
            let truth = analytic_shadow(p, toward_sun, world != 1, grains);
            let gpu = frame.shape[i] == 0 && close(frame.hdr[i], dark);
            expected += usize::from(truth);
            mismatched += usize::from(truth != gpu);
        }
        eprintln!("world {world}: {expected} analytic shadow pixels, {mismatched} differ");
        assert!(
            expected > 50,
            "world {world}: layout casts no visible shadow"
        );
        assert!(
            mismatched <= expected / 50 + 2,
            "world {world}: {mismatched} of {expected} shadow pixels differ from the closed form"
        );
    }
}
