use crate::harness::prelude::*;
use molla_compute::Engine;
use molla_sensors::camera_light::shade;
use molla_sensors::{
    CameraLight, CameraLights, CpuRaycaster, LightKind, SensorScene, ShapeTexture, Texture,
    TextureFilter, TexturePixels, TextureSampler, TextureWrap, TiledCamera, TiledCameraConfig,
    primitive_uv,
};
use molla_sim::runtime::BodyKind;
use molla_sim::{Model, ShapeGeometry, State};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "camera_textures",
    about: "A camera sees textured objects lit by a sun and a circling lamp.",
    look_for: "the floor checker stays put while crates and balls carry their textures as they fall and tumble; the albedo panel shows the textures unlit, the plain panel the same scene without textures, the close-up the sharp nearest checker beside the smooth bilinear planks, and the HUD counts sampled pixels whose GPU colour differs from the CPU texture sampler.",
    view: View::Orbit {
        start: camera([0.0, 0.5, 0.0], 9.0, 0.6, 0.55),
        rate: 0.03,
    },
    seconds: 12.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const SUBSTEPS: usize = 8;
const IMAGE: (u32, u32) = (224, 140);
const RANGE: f32 = 40.0;
const AMBIENT: Vec3 = Vec3::new(0.12, 0.12, 0.14);
const GROUND: Vec3 = Vec3::new(0.78, 0.76, 0.72);
const LAMP_ORBIT: (f64, f64, f64) = (2.1, 1.6, 8.0);
const FRONT_EYE: Vec3 = Vec3::new(0.0, 3.4, 6.2);
const CLOSE_EYE: Vec3 = Vec3::new(2.6, 1.1, 0.6);
const CLOSE_TARGET: Vec3 = Vec3::new(1.5, 0.3, -0.8);
const REFERENCE_STRIDE: u32 = 4;
const REFERENCE_EVERY: usize = 6;
const FLOOR: u32 = 0;
const PLANKS: u32 = 1;
const STRIPES: u32 = 2;
const BANDS: u32 = 3;
/// UV scale of the 120 m ground face: one checker repeat every 4 m.
const FLOOR_SCALE: f32 = 30.0;

struct Cameras {
    engine: Engine,
    textured: SensorScene,
    plain: SensorScene,
    state: State,
    lit: TiledCamera,
    flat: TiledCamera,
    textures: Vec<Texture>,
    bindings: Vec<Option<ShapeTexture>>,
}

struct Textured {
    world: RigidWorld,
    bodies: Vec<BodyHandle>,
    cameras: Cameras,
    cpu: CpuRaycaster,
    time: f64,
    frame: usize,
    panels: Vec<Panel>,
    fewest_textured: usize,
    reference_pixels: usize,
    reference_misses: usize,
}

fn lamp_at(t: f64) -> Vec3 {
    let (r, y, period) = LAMP_ORBIT;
    let a = TAU * t / period;
    Vec3::new(r * a.cos(), y, r * a.sin())
}

fn lights(t: f64) -> CameraLights {
    let mut list = [
        CameraLight::directional(Vec3::new(-0.5, -0.8, -0.3), Vec3::new(0.6, 0.6, 0.55)),
        CameraLight::point(lamp_at(t), Vec3::new(1.0, 0.8, 0.55) * 3.0),
    ];
    for light in &mut list {
        light.cast_shadows = true;
    }
    CameraLights::new(&list).expect("two lights fit")
}

fn config(t: f64) -> TiledCameraConfig {
    TiledCameraConfig {
        width: IMAGE.0,
        height: IMAGE.1,
        fov_y_radians: 55f32.to_radians(),
        max_distance: RANGE,
        ambient: AMBIENT,
        lights: lights(t),
        ..Default::default()
    }
}

/// Floor checker, crate planks, pillar stripes and ball bands, in texture id order.
fn textures() -> Result<Vec<Texture>> {
    let checker: Vec<[u8; 4]> = (0..64)
        .map(|k| match (k % 8 + k / 8) % 2 {
            0 => [214, 206, 190, 255],
            _ => [70, 84, 104, 255],
        })
        .collect();
    let planks: Vec<[u8; 4]> = (0..256u32)
        .map(|k| {
            let (x, y) = (k % 16, k / 16);
            let grain = ((x * 7 + y * 3) % 5 * 6) as u8;
            match (x == 0 || x == 15 || y == 0 || y == 15, y % 5 == 0) {
                (true, _) => [92, 60, 34, 255],
                (false, true) => [124, 84, 50, 255],
                _ => [176 + grain, 128 + grain, 76, 255],
            }
        })
        .collect();
    let stripes: Vec<[u8; 4]> = (0..64)
        .map(|k| match (k % 8 + k / 8) / 2 % 2 {
            0 => [232, 232, 238, 255],
            _ => [196, 48, 40, 255],
        })
        .collect();
    let palette = [
        [0.85, 0.2, 0.15],
        [0.95, 0.8, 0.2],
        [0.15, 0.45, 0.85],
        [0.9, 0.9, 0.9],
    ];
    let bands: Vec<[f32; 4]> = (0..32 * 16)
        .map(|k| {
            let [r, g, b] = match k / 32 {
                0 | 15 => [0.95, 0.95, 0.95],
                _ => palette[k % 32 / 4 % 4],
            };
            [r, g, b, 1.0]
        })
        .collect();
    let bilinear = |wrap| TextureSampler {
        filter: TextureFilter::Bilinear,
        wrap,
    };
    Ok(vec![
        Texture::new(
            8,
            8,
            TexturePixels::Srgb8(&checker),
            TextureSampler::default(),
        )?,
        Texture::new(
            16,
            16,
            TexturePixels::Srgb8(&planks),
            bilinear(TextureWrap::Clamp),
        )?,
        Texture::new(
            8,
            8,
            TexturePixels::Srgb8(&stripes),
            TextureSampler::default(),
        )?,
        Texture::new(
            32,
            16,
            TexturePixels::LinearF32(&bands),
            bilinear(TextureWrap::Repeat),
        )?,
    ])
}

/// Texture binding of each model shape, chosen by its geometry.
fn bindings(model: &Model) -> Vec<Option<ShapeTexture>> {
    model
        .shape_geometry
        .iter()
        .map(|geometry| match *geometry {
            ShapeGeometry::Box { half_extents } if half_extents.x > 10.0 => {
                Some(ShapeTexture::new(FLOOR).with_scale([FLOOR_SCALE; 2]))
            }
            ShapeGeometry::Box { .. } => Some(ShapeTexture::new(PLANKS)),
            ShapeGeometry::Cylinder { .. } => {
                Some(ShapeTexture::new(STRIPES).with_scale([3.0, 2.0]))
            }
            ShapeGeometry::Sphere { .. } => Some(ShapeTexture::new(BANDS)),
            _ => None,
        })
        .collect()
}

/// Scene record kind and data of a primitive, as the sensor scene compiles it.
fn record(geometry: &ShapeGeometry) -> (u32, [f32; 3]) {
    let f = |v: Vec3| v.as_vec3().to_array();
    match *geometry {
        ShapeGeometry::Sphere { radius } => (0, f(Vec3::splat(radius))),
        ShapeGeometry::Box { half_extents } => (2, f(half_extents)),
        ShapeGeometry::Cylinder {
            half_height,
            radius,
        } => (4, f(Vec3::new(half_height, radius, 0.0))),
        _ => (u32::MAX, [0.0; 3]),
    }
}

/// Local normal snapped to the exact axis the trace uses for box faces and cylinder caps.
fn face_normal(kind: u32, n: Vec3) -> [f32; 3] {
    let a = n.abs();
    let axis = |k: usize| {
        let mut out = [0.0; 3];
        out[k] = n[k].signum() as f32;
        out
    };
    match kind {
        2 if a.x >= a.y && a.x >= a.z => axis(0),
        2 if a.y >= a.z => axis(1),
        2 => axis(2),
        4 if a.y > 0.5 => axis(1),
        _ => n.as_vec3().to_array(),
    }
}

/// Albedo the camera should show at a world hit: the shape's texture at its primitive UV.
fn textured_albedo(
    textures: &[Texture],
    binding: Option<ShapeTexture>,
    geometry: &ShapeGeometry,
    pose: &Transform,
    point: Vec3,
    normal: Vec3,
) -> Vec3 {
    let Some(binding) = binding else {
        return Vec3::ONE;
    };
    let q = pose.inverse_transform_point(point).as_vec3().to_array();
    let (kind, data) = record(geometry);
    let n = face_normal(kind, pose.rotation.inverse() * normal);
    let c =
        textures[binding.texture as usize].sample(binding.apply(primitive_uv(kind, data, q, n)));
    Vec3::new(c[0].into(), c[1].into(), c[2].into())
}

fn add(
    world: &mut RigidWorld,
    at: Vec3,
    geometry: ColliderGeometry,
    mass: Option<f64>,
) -> Result<BodyHandle> {
    let body = match mass {
        Some(mass) => {
            let inertia = match geometry {
                ColliderGeometry::Ball { radius } => rigid::ball_inertia(mass, radius),
                ColliderGeometry::Cuboid { half_extents } => rigid::box_inertia(mass, half_extents),
                _ => Vec3::splat(0.05 * mass),
            };
            let pose = Transform::new(at, Quat::from_rotation_y(at.x - at.z));
            rigid::body(world, pose, mass, inertia)?
        }
        None => rigid::fixed(world, Transform::from_translation(at))?,
    };
    rigid::collider(world, body, geometry, 0.7, 0.15)?;
    Ok(body)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.8)?;
    let cuboid = |x: f64, y: f64, z: f64| ColliderGeometry::Cuboid {
        half_extents: Vec3::new(x, y, z),
    };
    let ball = |radius: f64| ColliderGeometry::Ball { radius };
    let mut bodies = Vec::new();
    for (at, geometry) in [
        (
            Vec3::new(0.0, 0.9, 0.0),
            ColliderGeometry::Cylinder {
                half_height: 0.9,
                radius: 0.3,
            },
        ),
        (Vec3::new(1.5, 0.3, -0.8), cuboid(0.4, 0.3, 0.4)),
        (Vec3::new(-1.4, 0.5, 0.9), cuboid(0.3, 0.5, 0.3)),
        (Vec3::new(-1.3, 0.45, -1.2), ball(0.45)),
    ] {
        bodies.push(add(&mut world, at, geometry, None)?);
    }
    for (at, geometry, mass) in [
        (Vec3::new(0.8, 2.4, 0.5), ball(0.3), 1.0),
        (Vec3::new(-0.6, 2.8, -0.3), cuboid(0.25, 0.25, 0.25), 1.5),
        (Vec3::new(1.5, 2.6, -0.8), ball(0.28), 1.2),
        (Vec3::new(-1.4, 3.4, 0.9), cuboid(0.22, 0.3, 0.22), 1.2),
        (Vec3::new(0.3, 3.9, 1.4), ball(0.26), 0.8),
        (Vec3::new(-0.3, 4.5, -1.1), cuboid(0.28, 0.18, 0.28), 1.0),
    ] {
        bodies.push(add(&mut world, at, geometry, Some(mass))?);
    }
    let cameras = cameras(&world, &bodies)?;
    let mut scene = Textured {
        world,
        bodies,
        cameras,
        cpu: CpuRaycaster::default(),
        time: 0.0,
        frame: 0,
        panels: Vec::new(),
        fewest_textured: usize::MAX,
        reference_pixels: 0,
        reference_misses: 0,
    };
    scene.sense()?;
    Ok(Box::new(scene))
}

fn linear(c: Color32) -> Vec3 {
    Vec3::new(f64::from(c.r()), f64::from(c.g()), f64::from(c.b())) / 255.0
}

fn body_colour(world: &RigidWorld, bodies: &[BodyHandle], body: BodyHandle) -> Option<Color32> {
    let index = bodies.iter().position(|&b| b == body)?;
    match world.scene.body(body)?.kind {
        BodyKind::Dynamic => Some(palette::cycle(index)),
        _ => Some(palette::STEEL),
    }
}

/// Plain albedo of each model shape for the untextured panel.
fn plain_colours(world: &RigidWorld, bodies: &[BodyHandle]) -> Vec<Vec3> {
    let mut colours = vec![GROUND; world.scene.model().shape_geometry.len()];
    for (handle, desc) in world.scene.colliders() {
        let (Some(body), Some(shape)) = (desc.parent, world.scene.collider_index(handle)) else {
            continue;
        };
        if let Some(c) = body_colour(world, bodies, body) {
            colours[shape.index()] = linear(c);
        }
    }
    colours
}

fn cameras(world: &RigidWorld, bodies: &[BodyHandle]) -> Result<Cameras> {
    let engine = crate::harness::gpu::cached(Engine::new_gpu()?)?;
    let model = world.scene.model();
    let mut textured = SensorScene::from_model(&engine, model, Default::default())?;
    let mut plain = SensorScene::from_model(&engine, model, Default::default())?;
    plain.set_shape_colors(&engine, &plain_colours(world, bodies))?;
    textured.set_shape_colors(&engine, &vec![Vec3::ONE; textured.shape_id_count()])?;
    let textures = textures()?;
    for (id, texture) in textures.iter().enumerate() {
        textured.set_texture(&engine, id as u32, texture.clone())?;
    }
    let bindings = bindings(model);
    for (shape, binding) in bindings.iter().enumerate() {
        textured.set_shape_texture(&engine, shape as u32, *binding)?;
    }
    let mut lit = TiledCamera::new(&engine, config(0.0), 2)?;
    let mut flat = TiledCamera::new(&engine, config(0.0), 1)?;
    let target = Vec3::new(0.0, 0.3, 0.0);
    lit.set_camera_look_at(0, FRONT_EYE, target, Vec3::Y)?;
    lit.set_camera_look_at(1, CLOSE_EYE, CLOSE_TARGET, Vec3::Y)?;
    flat.set_camera_look_at(0, FRONT_EYE, target, Vec3::Y)?;
    Ok(Cameras {
        engine,
        textured,
        plain,
        state: model.state()?,
        lit,
        flat,
        textures,
        bindings,
    })
}

fn rgb(colors: &[u32]) -> Vec<Color32> {
    colors
        .iter()
        .map(|&c| Color32::from_rgb(c as u8, (c >> 8) as u8, (c >> 16) as u8))
        .collect()
}

fn close(a: Vec3, b: Vec3) -> bool {
    (a - b).abs().max_element() <= 2e-4 + 2e-3 * b.abs().max_element()
}

impl Textured {
    /// Render the textured and plain cameras at the current state.
    fn sense(&mut self) -> Result<()> {
        let c = &mut self.cameras;
        let (device, queue) = (
            c.engine.device().expect("gpu engine"),
            c.engine.queue().expect("gpu engine"),
        );
        c.state
            .body_q
            .host_mut()?
            .copy_from_slice(self.world.scene.state().body_q.host()?);
        c.state.upload_to_device(device, queue)?;
        c.lit.set_config(config(self.time))?;
        c.flat.set_config(config(self.time))?;
        c.lit.dispatch_scene(&c.engine, &c.textured, &c.state)?;
        c.flat.dispatch_scene(&c.engine, &c.plain, &c.state)?;
        let pixels = (IMAGE.0 * IMAGE.1) as usize;
        let lit_rgb = rgb(c.lit.download_color(&c.engine)?);
        let albedo = c.lit.download_albedo(&c.engine)?[..pixels].to_vec();
        let flat_rgb = rgb(c.flat.download_color(&c.engine)?);
        let hdr = c.lit.download_hdr_color(&c.engine)?.to_vec();
        let shape = c.lit.download_shape_index(&c.engine)?.to_vec();
        let textured = (0..pixels)
            .filter(|&i| shape[i] < u32::MAX - 1 && albedo[i] & 0x00ff_ffff != 0x00ff_ffff)
            .count();
        self.fewest_textured = self.fewest_textured.min(textured);
        if self.frame.is_multiple_of(REFERENCE_EVERY) {
            self.reference(&hdr, &shape)?;
        }
        self.frame += 1;
        let (w, h) = (IMAGE.0 as usize, IMAGE.1 as usize);
        self.panels = vec![
            Panel::new(
                "front, textured, sun + lamp with shadows",
                w,
                h,
                lit_rgb[..pixels].to_vec(),
            ),
            Panel::new("textured albedo, unlit", w, h, rgb(&albedo)),
            Panel::new("same scene, plain colours", w, h, flat_rgb),
            Panel::new(
                "close-up: nearest checker, bilinear planks",
                w,
                h,
                lit_rgb[pixels..].to_vec(),
            ),
        ];
        Ok(())
    }

    /// Shade a pixel grid of the front camera on the CPU with sampled textures.
    fn reference(&mut self, gpu: &[Vec3], shape: &[u32]) -> Result<()> {
        let c = &self.cameras;
        let config = c.lit.config();
        let model = config.camera_model();
        let pose = c.lit.poses_host()?[0];
        let max = Real::from(config.max_distance);
        let scene = &self.world.scene;
        let sim = scene.model();
        let parents = sim.shape_body.host()?;
        let local = sim.shape_transform.host()?;
        let bodies = scene.state().body_q.host()?;
        for y in (0..IMAGE.1).step_by(REFERENCE_STRIDE as usize) {
            for x in (0..IMAGE.0).step_by(REFERENCE_STRIDE as usize) {
                let i = c.lit.pixel_index(0, x, y);
                let d = pose.rotation * model.pixel_ray(x, y).1;
                let hit = self
                    .cpu
                    .cast_ray(scene, pose.position, d, max)?
                    .filter(|h| h.distance < max);
                let (label, hdr) = match hit {
                    None => (u32::MAX, Vec3::ZERO),
                    Some(hit) => {
                        let s = scene.collider_index(hit.collider).map_or(0, |s| s.index());
                        let shape_pose = match parents[s] {
                            b if b >= 0 => bodies[b as usize].compose(&local[s]),
                            _ => local[s],
                        };
                        let albedo = textured_albedo(
                            &c.textures,
                            c.bindings[s],
                            &sim.shape_geometry[s],
                            &shape_pose,
                            hit.point,
                            hit.normal,
                        );
                        let cpu = &mut self.cpu;
                        let hdr = shade(
                            config.ambient,
                            &config.lights,
                            albedo,
                            hit.point,
                            hit.normal,
                            hit.distance,
                            max,
                            |ray| {
                                cpu.cast_ray(scene, ray.origin, ray.direction, ray.max_distance)
                                    .ok()
                                    .flatten()
                                    .is_some_and(|h| h.distance < ray.max_distance)
                            },
                        );
                        (s as u32, hdr)
                    }
                };
                self.reference_pixels += 1;
                if shape[i] != label || !close(gpu[i], hdr) {
                    self.reference_misses += 1;
                }
            }
        }
        Ok(())
    }
}

impl Scene for Textured {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.time += h;
            self.world.step(h)?;
        }
        self.sense()
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        rigid::draw_colliders(&self.world, canvas, |body| {
            body_colour(&self.world, &self.bodies, body)
        });
        for light in lights(self.time).iter() {
            if let LightKind::Point { position } = light.kind {
                canvas.ball(position, 0.09, palette::AMBER);
            }
        }
        for p in &self.panels {
            canvas.panel(p.clone());
        }
        canvas.text(format!("t {:5.2} s", self.time));
        canvas.text("nearest: sRGB8 checker, stripes; bilinear: sRGB8 planks, f32 bands");
        canvas.text(format!(
            "fewest textured pixels per frame {}",
            self.fewest_textured
        ));
        canvas.text(format!(
            "CPU texture reference: {} of {} sampled pixels differ",
            self.reference_misses, self.reference_pixels
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_most(
                "GPU pixels that differ from the CPU texture reference",
                self.reference_misses as f64 / self.reference_pixels.max(1) as f64,
                0.01,
                "",
            ),
            Check::at_least(
                "fewest textured pixels in a frame",
                self.fewest_textured as f64,
                3000.0,
                "",
            ),
        ]
    }
}
