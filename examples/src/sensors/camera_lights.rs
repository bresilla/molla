use crate::harness::prelude::*;
use molla_compute::Engine;
use molla_sensors::camera_light::shade;
use molla_sensors::{
    CameraLight, CameraLights, CpuRaycaster, LightKind, SensorScene, TiledCamera, TiledCameraConfig,
};
use molla_sim::State;
use molla_sim::runtime::BodyKind;
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "camera_lights",
    about: "A camera sees a scene lit by a sun, a circling lamp and a sweeping spot, all casting shadows.",
    look_for: "shadows of the pillar, crates and falling bodies swing with the lamp and follow the spot; the no-shadow panel shows the same lights without shadow rays, the blocked-light panel is their difference, and the top view shows the spot's soft cone edge and the lamp's inverse-square pool of light.",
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
const AMBIENT: Vec3 = Vec3::new(0.06, 0.06, 0.08);
const GROUND: Vec3 = Vec3::new(0.78, 0.76, 0.72);
const LAMP_ORBIT: (f64, f64, f64) = (2.1, 1.4, 8.0);
const SPOT_HEIGHT: f64 = 4.5;
const SPOT_CONE: (f64, f64) = (0.16, 0.3);
const SPOT_SWEEP: (f64, f64, f64) = (2.0, 1.4, 6.0);
const FRONT_EYE: Vec3 = Vec3::new(0.0, 3.4, 6.2);
const TOP_EYE: Vec3 = Vec3::new(0.0, 9.0, 0.0);
const REFERENCE_STRIDE: u32 = 4;
const REFERENCE_EVERY: usize = 6;

struct Cameras {
    engine: Engine,
    scene: SensorScene,
    state: State,
    lit: TiledCamera,
    flat: TiledCamera,
    colours: Vec<Vec3>,
}

struct Lights {
    world: RigidWorld,
    bodies: Vec<BodyHandle>,
    cameras: Cameras,
    cpu: CpuRaycaster,
    time: f64,
    frame: usize,
    panels: Vec<Panel>,
    brighter: usize,
    fewest_shadowed: usize,
    shadow_passes: u64,
    reference_pixels: usize,
    reference_misses: usize,
}

/// Sun, lamp and spot at time `t`; `shadows` turns their shadow rays on.
fn lights(t: f64, shadows: bool) -> CameraLights {
    let lamp = lamp_at(t);
    let (r, z, period) = SPOT_SWEEP;
    let a = TAU * t / period;
    let target = Vec3::new(r * a.cos(), 0.0, z * (2.0 * a).sin());
    let spot_at = Vec3::new(0.0, SPOT_HEIGHT, 0.0);
    let mut list = [
        CameraLight::directional(Vec3::new(-0.5, -0.8, -0.3), Vec3::new(0.3, 0.3, 0.27)),
        CameraLight::point(lamp, Vec3::new(1.0, 0.72, 0.42) * 4.0),
        CameraLight::spot(
            spot_at,
            target - spot_at,
            SPOT_CONE.0,
            SPOT_CONE.1,
            Vec3::new(0.45, 0.7, 1.0) * 26.0,
        ),
    ];
    for light in &mut list {
        light.cast_shadows = shadows;
    }
    CameraLights::new(&list).expect("three lights fit")
}

fn lamp_at(t: f64) -> Vec3 {
    let (r, y, period) = LAMP_ORBIT;
    let a = TAU * t / period;
    Vec3::new(r * a.cos(), y, r * a.sin())
}

fn config(t: f64, shadows: bool) -> TiledCameraConfig {
    TiledCameraConfig {
        width: IMAGE.0,
        height: IMAGE.1,
        fov_y_radians: 55f32.to_radians(),
        max_distance: RANGE,
        ambient: AMBIENT,
        lights: lights(t, shadows),
        ..Default::default()
    }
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
            Vec3::new(0.0, 0.8, 0.0),
            ColliderGeometry::Cylinder {
                half_height: 0.8,
                radius: 0.22,
            },
        ),
        (Vec3::new(1.5, 0.3, -0.8), cuboid(0.4, 0.3, 0.4)),
        (Vec3::new(-1.4, 0.5, 0.9), cuboid(0.3, 0.5, 0.3)),
        (Vec3::new(-1.3, 0.35, -1.2), ball(0.35)),
        (Vec3::new(1.2, 0.15, 1.4), cuboid(0.6, 0.15, 0.25)),
    ] {
        bodies.push(add(&mut world, at, geometry, None)?);
    }
    for (at, geometry, mass) in [
        (Vec3::new(0.7, 2.2, 0.4), ball(0.22), 1.0),
        (Vec3::new(-0.6, 2.8, -0.3), cuboid(0.2, 0.2, 0.2), 1.5),
        (Vec3::new(1.5, 2.6, -0.8), ball(0.25), 1.2),
        (Vec3::new(-1.4, 3.4, 0.9), cuboid(0.18, 0.25, 0.18), 1.2),
        (Vec3::new(0.2, 3.8, 1.3), ball(0.2), 0.8),
        (Vec3::new(-0.3, 4.4, -1.1), cuboid(0.22, 0.15, 0.22), 1.0),
    ] {
        bodies.push(add(&mut world, at, geometry, Some(mass))?);
    }
    let cameras = cameras(&world, &bodies)?;
    let mut scene = Lights {
        world,
        bodies,
        cameras,
        cpu: CpuRaycaster::default(),
        time: 0.0,
        frame: 0,
        panels: Vec::new(),
        brighter: 0,
        fewest_shadowed: usize::MAX,
        shadow_passes: 0,
        reference_pixels: 0,
        reference_misses: 0,
    };
    scene.sense()?;
    Ok(Box::new(scene))
}

fn linear(c: Color32) -> Vec3 {
    Vec3::new(f64::from(c.r()), f64::from(c.g()), f64::from(c.b())) / 255.0
}

/// Albedo of each model shape: ground, steel fixtures and palette-coloured bodies.
fn colours(world: &RigidWorld, bodies: &[BodyHandle]) -> Vec<Vec3> {
    let mut colours = vec![GROUND; world.scene.model().shape_geometry.len()];
    for (handle, desc) in world.scene.colliders() {
        let (Some(body), Some(shape)) = (desc.parent, world.scene.collider_index(handle)) else {
            continue;
        };
        let Some(index) = bodies.iter().position(|&b| b == body) else {
            continue;
        };
        colours[shape.index()] = match world.scene.body(body).map(|b| b.kind) {
            Some(BodyKind::Dynamic) => linear(palette::cycle(index)),
            _ => linear(palette::STEEL),
        };
    }
    colours
}

fn cameras(world: &RigidWorld, bodies: &[BodyHandle]) -> Result<Cameras> {
    let engine = crate::harness::gpu::cached(Engine::new_gpu()?)?;
    let model = world.scene.model();
    let mut scene = SensorScene::from_model(&engine, model, Default::default())?;
    let colours = colours(world, bodies);
    scene.set_shape_colors(&engine, &colours)?;
    let mut lit = TiledCamera::new(&engine, config(0.0, true), 2)?;
    let mut flat = TiledCamera::new(&engine, config(0.0, false), 1)?;
    let target = Vec3::new(0.0, 0.3, 0.0);
    lit.set_camera_look_at(0, FRONT_EYE, target, Vec3::Y)?;
    lit.set_camera_look_at(1, TOP_EYE, Vec3::ZERO, Vec3::NEG_Z)?;
    flat.set_camera_look_at(0, FRONT_EYE, target, Vec3::Y)?;
    Ok(Cameras {
        engine,
        scene,
        state: model.state()?,
        lit,
        flat,
        colours,
    })
}

fn rgb(colors: &[u32]) -> Vec<Color32> {
    colors
        .iter()
        .map(|&c| Color32::from_rgb(c as u8, (c >> 8) as u8, (c >> 16) as u8))
        .collect()
}

fn luminance(c: Vec3) -> f64 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

fn close(a: Vec3, b: Vec3) -> bool {
    (a - b).abs().max_element() <= 2e-4 + 2e-3 * b.abs().max_element()
}

impl Lights {
    /// Render both cameras at the current state and compare them.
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
        c.lit.set_config(config(self.time, true))?;
        c.flat.set_config(config(self.time, false))?;
        let before = c.lit.dispatch_stats().shadow_passes;
        c.lit.dispatch_scene(&c.engine, &c.scene, &c.state)?;
        c.flat.dispatch_scene(&c.engine, &c.scene, &c.state)?;
        self.shadow_passes = c.lit.dispatch_stats().shadow_passes - before;
        let pixels = (IMAGE.0 * IMAGE.1) as usize;
        let lit_rgb = rgb(c.lit.download_color(&c.engine)?);
        let flat_rgb = rgb(c.flat.download_color(&c.engine)?);
        let lit_hdr = c.lit.download_hdr_color(&c.engine)?.to_vec();
        let shape = c.lit.download_shape_index(&c.engine)?.to_vec();
        let flat_hdr = c.flat.download_hdr_color(&c.engine)?[..pixels].to_vec();
        let blocked: Vec<f64> = (0..pixels)
            .map(|i| luminance(flat_hdr[i] - lit_hdr[i]))
            .collect();
        self.brighter = self.brighter.max(
            (0..pixels)
                .filter(|&i| (lit_hdr[i] - flat_hdr[i]).max_element() > 1e-6)
                .count(),
        );
        self.fewest_shadowed = self
            .fewest_shadowed
            .min(blocked.iter().filter(|&&b| b > 0.02).count());
        if self.frame.is_multiple_of(REFERENCE_EVERY) {
            self.reference(&lit_hdr, &shape)?;
        }
        self.frame += 1;
        let (w, h) = (IMAGE.0 as usize, IMAGE.1 as usize);
        self.panels = vec![
            Panel::new(
                "front, 3 lights with shadow rays",
                w,
                h,
                lit_rgb[..pixels].to_vec(),
            ),
            Panel::new("same lights, no shadow rays", w, h, flat_rgb),
            Panel::scalar(
                "light blocked by shadow rays",
                w,
                h,
                &blocked,
                (0.0, 0.8),
                panel::turbo,
            ),
            Panel::new("top view with shadows", w, h, lit_rgb[pixels..].to_vec()),
        ];
        Ok(())
    }

    /// Shade a pixel grid of the front camera on the CPU and count disagreements.
    fn reference(&mut self, gpu: &[Vec3], shape: &[u32]) -> Result<()> {
        let c = &self.cameras;
        let config = c.lit.config();
        let model = config.camera_model();
        let pose = c.lit.poses_host()?[0];
        let max = Real::from(config.max_distance);
        let scene = &self.world.scene;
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
                        let index = scene.collider_index(hit.collider).map_or(0, |s| s.index());
                        let cpu = &mut self.cpu;
                        let hdr = shade(
                            config.ambient,
                            &config.lights,
                            c.colours[index],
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
                        (index as u32, hdr)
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

impl Scene for Lights {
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
            let index = self.bodies.iter().position(|&b| b == body)?;
            match self.world.scene.body(body)?.kind {
                BodyKind::Dynamic => Some(palette::cycle(index)),
                _ => Some(palette::STEEL),
            }
        });
        for light in lights(self.time, true).iter() {
            match light.kind {
                LightKind::Point { position } => canvas.ball(position, 0.09, palette::AMBER),
                LightKind::Spot {
                    position,
                    direction,
                    outer,
                    ..
                } => {
                    let axis = direction.normalize();
                    canvas.cylinder(position, position + axis * 0.35, 0.08, palette::SKY);
                    let reach = position.y / -axis.y;
                    let centre = position + axis * reach;
                    let radius = reach * outer.tan();
                    let ring: Vec<Vec3> = (0..=48)
                        .map(|k| {
                            let a = TAU * f64::from(k) / 48.0;
                            centre + Vec3::new(a.cos(), 0.0, a.sin()) * radius + Vec3::Y * 0.01
                        })
                        .collect();
                    canvas.polyline(&ring, 0.015, palette::SKY);
                }
                LightKind::Directional { .. } => {}
            }
        }
        for p in &self.panels {
            canvas.panel(p.clone());
        }
        canvas.text(format!("t {:5.2} s", self.time));
        canvas.text(format!(
            "sun + orbiting lamp + sweeping spot, {} shadow traces per frame",
            self.shadow_passes
        ));
        canvas.text(format!(
            "CPU reference: {} of {} sampled pixels differ",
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
                "pixels brighter with shadow rays than without",
                self.brighter as f64,
                0.0,
                "",
            ),
            Check::at_least(
                "fewest shadowed pixels in a frame",
                self.fewest_shadowed as f64,
                400.0,
                "",
            ),
            Check::at_most(
                "GPU pixels that differ from the CPU reference",
                self.reference_misses as f64 / self.reference_pixels.max(1) as f64,
                0.01,
                "",
            ),
            Check::at_least(
                "shadow traces per frame",
                self.shadow_passes as f64,
                3.0,
                "",
            ),
        ]
    }
}
