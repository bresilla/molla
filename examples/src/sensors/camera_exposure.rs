use crate::harness::prelude::*;
use molla_compute::Engine;
use molla_sensors::{
    CameraChannels, CameraLight, CameraLights, CameraNoise, CameraShutter, MISS_SHAPE_ID,
    ScanMotion, SensorScene, TiledCamera, TiledCameraConfig,
};
use molla_sim::runtime::{BodyDesc, BodyKind};
use molla_sim::{ShapeGeometry, State};

pub const SPEC: Spec = Spec {
    name: "camera_exposure",
    about: "Four cameras pass a fence and a spinning cross: sharp, skewed, blurred and noisy.",
    look_for: "the global shutter keeps the pickets upright; the rolling shutter leans them one way while the pan swings right and the other way on the swing back; the blurred camera smears every picket sideways by the pan of its exposure and stays sharp at the turning points; the noisy camera puts grain on everything, most of all on the bright floor, and the last picture shows its distances going further wrong the further away things are.",
    view: View::Orbit {
        start: camera([0.5, 1.6, -1.0], 8.8, 0.35, 0.42),
        rate: 0.02,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const IMAGE: (u32, u32) = (160, 96);
const RANGE: f32 = 30.0;
const EYE: Vec3 = Vec3::new(0.0, 1.1, 1.5);
const PITCH: f64 = -0.04;
/// Vertical field of view (rad).
const FOV: f64 = 40.0 * std::f64::consts::PI / 180.0;
/// Pan amplitude (rad) and rate (rad/s), slide amplitude (m) and rate (rad/s).
const PAN: (f64, f64) = (0.36, 3.0);
const SLIDE: (f64, f64) = (0.5, 1.2);
/// Rolling shutter readout of the whole image (s).
const READOUT: f32 = 0.06;
const EXPOSURE: f32 = 0.04;
const SAMPLES: u32 = 8;
const NOISE: CameraNoise = CameraNoise {
    photons: 40.0,
    read: 0.01,
    depth: [0.004, 0.003],
    seed: 11,
};
const PICKETS: usize = 15;
const PICKET: Vec3 = Vec3::new(0.06, 1.0, 0.05);
const CROSS_AT: Vec3 = Vec3::new(0.6, 1.25, -1.2);
/// Cross spin about the view axis (rad/s).
const SPIN: f64 = 2.5;
const AMBIENT: f64 = 0.18;
const SUN: Vec3 = Vec3::new(-0.3, -0.8, -0.5);
/// Pixel offset of the probe rays that tell a settled pixel from an edge one.
const PROBE: f64 = 0.04;

const GLOBAL: usize = 0;
const ROLLING: usize = 1;
const BLURRED: usize = 2;
const NOISY: usize = 3;

#[derive(Default)]
struct Stats {
    settled: usize,
    shape_mismatches: usize,
    depth_error: f64,
    blur_error: f64,
    blurred: usize,
    noise_hdr_error: f64,
    noise_depth_error: f64,
    noise_lsb: usize,
    noisy: usize,
}

/// One frame of a camera: HDR colour, packed colour, depth and shape ids.
struct Frame {
    hdr: Vec<Vec3>,
    color: Vec<u32>,
    depth: Vec<Real>,
    shape: Vec<u32>,
}

struct Exposure {
    world: RigidWorld,
    cross: BodyHandle,
    wall: BodyHandle,
    engine: Engine,
    scene: SensorScene,
    state: State,
    cameras: Vec<TiledCamera>,
    albedo: Vec<Vec3>,
    tints: Vec<(BodyHandle, Color32)>,
    time: f64,
    panels: Vec<Panel>,
    stats: Stats,
}

/// World box of a shape: pose and half extents.
struct Solid {
    pose: Transform,
    half: Vec3,
}

/// Nearest host hit: shape, entered face, distance and outward world normal.
type Hit = (usize, usize, f64, Vec3);

fn linear(c: Color32) -> Vec3 {
    Vec3::new(f64::from(c.r()), f64::from(c.g()), f64::from(c.b())) / 255.0
}

fn cross_at(t: f64) -> (Transform, SpatialVector) {
    (
        Transform::new(CROSS_AT, Quat::from_rotation_z(SPIN * t)),
        SpatialVector::new(Vec3::ZERO, Vec3::Z * SPIN),
    )
}

/// Camera pose and velocity at time `t`.
fn rig(t: f64) -> (Transform, ScanMotion) {
    let (yaw, yaw_rate) = (PAN.0 * (PAN.1 * t).sin(), PAN.0 * PAN.1 * (PAN.1 * t).cos());
    let (x, x_rate) = (
        SLIDE.0 * (SLIDE.1 * t).sin(),
        SLIDE.0 * SLIDE.1 * (SLIDE.1 * t).cos(),
    );
    let pose = Transform::new(
        EYE + Vec3::X * x,
        Quat::from_rotation_y(yaw) * Quat::from_rotation_x(PITCH),
    );
    let motion = ScanMotion {
        linear: Vec3::X * x_rate,
        angular: Vec3::Y * yaw_rate,
    };
    (pose, motion)
}

fn config(camera: usize) -> TiledCameraConfig {
    let sun = CameraLight::directional(SUN.normalize(), Vec3::splat(0.9));
    let shutter = match camera {
        ROLLING => CameraShutter {
            line_time: READOUT / IMAGE.1 as f32,
            ..CameraShutter::GLOBAL
        },
        BLURRED => CameraShutter {
            exposure: EXPOSURE,
            samples: SAMPLES,
            ..CameraShutter::GLOBAL
        },
        _ => CameraShutter::GLOBAL,
    };
    TiledCameraConfig {
        width: IMAGE.0,
        height: IMAGE.1,
        fov_y_radians: FOV as f32,
        channels: CameraChannels::COLOR
            | CameraChannels::HDR_COLOR
            | CameraChannels::DEPTH
            | CameraChannels::SHAPE_INDEX,
        max_distance: RANGE,
        ambient: Vec3::splat(AMBIENT),
        lights: CameraLights::one(sun),
        noise: if camera == NOISY {
            NOISE
        } else {
            CameraNoise::NONE
        },
        shutter,
        ..Default::default()
    }
}

/// Entry of the ray `o + t d`, `d` of unit length, into a box: distance, face (axis * 2 + side) and
/// normal. Rays that pass its bounding sphere are dropped first.
fn enter(solid: &Solid, o: Vec3, d: Vec3) -> Option<(f64, usize, Vec3)> {
    let reach = 1.0001 * solid.half.length_squared();
    if (solid.pose.position - o).cross(d).length_squared() > reach {
        return None;
    }
    let (lo_o, lo_d) = (
        solid.pose.inverse_transform_point(o),
        solid.pose.rotation.inverse() * d,
    );
    let (mut near, mut far, mut face) = (0.0, f64::INFINITY, None);
    for k in 0..3 {
        if lo_d[k].abs() < 1e-15 {
            if lo_o[k].abs() > solid.half[k] {
                return None;
            }
            continue;
        }
        let (a, b) = (
            (-solid.half[k] - lo_o[k]) / lo_d[k],
            (solid.half[k] - lo_o[k]) / lo_d[k],
        );
        let (entry, side) = if a < b { (a, 0) } else { (b, 1) };
        if entry > near {
            near = entry;
            face = Some(k * 2 + side);
        }
        far = far.min(a.max(b));
    }
    let face = face.filter(|_| near <= far)?;
    let mut n = Vec3::ZERO;
    n[face / 2] = if face % 2 == 0 { -1.0 } else { 1.0 };
    Some((near, face, solid.pose.rotation * n))
}

/// Nearest box the ray enters, at any distance.
fn trace(solids: &[Solid], o: Vec3, d: Vec3) -> Option<Hit> {
    solids
        .iter()
        .enumerate()
        .filter_map(|(s, solid)| enter(solid, o, d).map(|(t, face, n)| (s, face, t, n)))
        .min_by(|a, b| a.2.total_cmp(&b.2))
}

impl Exposure {
    fn solids(&self) -> Result<Vec<Solid>> {
        let model = self.world.scene.model();
        let bodies = self.world.scene.state().body_q.host()?;
        let parents = model.shape_body.host()?;
        let locals = model.shape_transform.host()?;
        model
            .shape_geometry
            .iter()
            .enumerate()
            .map(|(s, geometry)| {
                let ShapeGeometry::Box { half_extents } = *geometry else {
                    return Err("camera exposure: every shape is a box".into());
                };
                let pose = match parents[s] {
                    b if b >= 0 => bodies[b as usize].compose(&locals[s]),
                    _ => locals[s],
                };
                Ok(Solid {
                    pose,
                    half: half_extents,
                })
            })
            .collect()
    }

    /// Host hit within range of image point `(x, y)` from `pose`, when probes around it see
    /// the same face and the hit is not at the range limit.
    fn settled(&self, solids: &[Solid], pose: Transform, x: u32, y: u32) -> Option<Option<Hit>> {
        let model = self.cameras[GLOBAL].config().camera_model();
        let range = Real::from(RANGE);
        let ray = |dx: f64, dy: f64| {
            let (o, d) = model.unproject_ray([Real::from(x) + 0.5 + dx, Real::from(y) + 0.5 + dy]);
            trace(
                solids,
                pose.transform_point(o),
                (pose.rotation * d).normalize(),
            )
        };
        let hit = ray(0.0, 0.0);
        if hit.is_some_and(|h| (h.2 - range).abs() < 1e-2) {
            return None;
        }
        let hit = hit.filter(|h| h.2 < range);
        let key = |h: Option<Hit>| h.filter(|h| h.2 < range).map(|h| (h.0, h.1));
        [(PROBE, 0.0), (-PROBE, 0.0), (0.0, PROBE), (0.0, -PROBE)]
            .iter()
            .all(|&(dx, dy)| key(ray(dx, dy)) == key(hit))
            .then_some(hit)
    }

    fn shade(&self, hit: Option<Hit>) -> Vec3 {
        let Some((shape, _, _, n)) = hit else {
            return Vec3::ZERO;
        };
        let light = 0.9 * n.dot(-SUN.normalize()).max(0.0);
        self.albedo[shape] * (AMBIENT + light)
    }

    fn sense(&mut self) -> Result<()> {
        let (device, queue) = (
            self.engine.device().expect("gpu engine"),
            self.engine.queue().expect("gpu engine"),
        );
        let bodies = self.world.scene.state().body_q.host()?.to_vec();
        self.state.body_q.host_mut()?.copy_from_slice(&bodies);
        self.state.upload_to_device(device, queue)?;
        let (pose, motion) = rig(self.time);
        let noise_frame = self.cameras[NOISY].noise_frame();
        let mut frames = Vec::new();
        for camera in &mut self.cameras {
            camera.set_camera_pose(0, pose)?;
            camera.set_camera_motion(0, motion)?;
            camera.dispatch_scene(&self.engine, &self.scene, &self.state)?;
            frames.push(Frame {
                hdr: camera.download_hdr_color(&self.engine)?.to_vec(),
                color: camera.download_color(&self.engine)?.to_vec(),
                depth: camera.download_depth(&self.engine)?.to_vec(),
                shape: camera.download_shape_index(&self.engine)?.to_vec(),
            });
        }
        self.score(&frames, pose, motion, noise_frame)?;
        self.panels = panels(&frames);
        Ok(())
    }

    fn score(
        &mut self,
        frames: &[Frame],
        pose: Transform,
        motion: ScanMotion,
        noise_frame: u32,
    ) -> Result<()> {
        let solids = self.solids()?;
        let mut s = std::mem::take(&mut self.stats);
        for y in 0..IMAGE.1 {
            for x in 0..IMAGE.0 {
                let i = self.cameras[GLOBAL].pixel_index(0, x, y);
                for camera in [GLOBAL, ROLLING, BLURRED] {
                    let shutter = self.cameras[camera].config().shutter;
                    let samples = self.cameras[camera].config().samples();
                    let at = |sample| {
                        let t = shutter.time(y, sample, samples);
                        motion.pose(pose, Real::from(t))
                    };
                    let Some(hit) = self.settled(&solids, at(0), x, y) else {
                        continue;
                    };
                    let f = &frames[camera];
                    s.settled += 1;
                    match hit {
                        Some((shape, _, t, _)) => {
                            s.shape_mismatches += usize::from(f.shape[i] != shape as u32);
                            s.depth_error = s.depth_error.max((f.depth[i] - t).abs());
                        }
                        None => s.shape_mismatches += usize::from(f.shape[i] != MISS_SHAPE_ID),
                    }
                    if camera != BLURRED {
                        continue;
                    }
                    let mut mean = Vec3::ZERO;
                    for sample in 0..samples {
                        let Some(hit) = self.settled(&solids, at(sample), x, y) else {
                            mean = Vec3::NAN;
                            break;
                        };
                        mean += self.shade(hit) / Real::from(samples);
                    }
                    if mean.is_finite() {
                        s.blurred += 1;
                        s.blur_error = s.blur_error.max((f.hdr[i] - mean).abs().max_element());
                    }
                }
                let (clean, noisy) = (&frames[GLOBAL], &frames[NOISY]);
                let c = clean.hdr[i].as_vec3().to_array();
                let want = NOISE.hdr(c, noise_frame, i as u32);
                for k in 0..3 {
                    let off = (noisy.hdr[i][k] - Real::from(want[k])).abs();
                    s.noise_hdr_error = s.noise_hdr_error.max(off);
                    let lane = |c: u32| ((c >> (8 * k)) & 255) as i32;
                    let expected = NOISE.color(clean.color[i], noise_frame, i as u32);
                    s.noise_lsb += usize::from((lane(noisy.color[i]) - lane(expected)).abs() > 1);
                }
                let d = NOISE.depth(clean.depth[i] as f32, noise_frame, i as u32);
                let off = (noisy.depth[i] - Real::from(d)).abs();
                s.noise_depth_error = s.noise_depth_error.max(off);
                s.noisy += 1;
            }
        }
        self.stats = s;
        Ok(())
    }
}

fn panels(frames: &[Frame]) -> Vec<Panel> {
    let (w, h) = (IMAGE.0 as usize, IMAGE.1 as usize);
    let rgb = |f: &Frame| {
        f.color
            .iter()
            .map(|&c| Color32::from_rgb(c as u8, (c >> 8) as u8, (c >> 16) as u8))
            .collect()
    };
    let pairs = || frames[NOISY].depth.iter().zip(&frames[GLOBAL].depth);
    let seen = |clean: f64, value: f64| if clean > 0.0 { value } else { f64::NAN };
    let depth: Vec<f64> = pairs().map(|(&d, &clean)| seen(clean, d)).collect();
    let wrong: Vec<f64> = pairs()
        .map(|(&d, &clean)| seen(clean, 100.0 * (d - clean).abs()))
        .collect();
    vec![
        Panel::new("sharp: all rows at once", w, h, rgb(&frames[GLOBAL])),
        Panel::new(
            format!("skewed: row by row in {:.0} ms", READOUT * 1e3),
            w,
            h,
            rgb(&frames[ROLLING]),
        ),
        Panel::new(
            format!("blurred: open for {:.0} ms", EXPOSURE * 1e3),
            w,
            h,
            rgb(&frames[BLURRED]),
        ),
        Panel::new("noisy: little light", w, h, rgb(&frames[NOISY])),
        Panel::scalar(
            "noisy distance, red = near",
            w,
            h,
            &depth,
            (2.0, 10.0),
            panel::nearness,
        ),
        Panel::scalar(
            "distance error, 0 to 40 cm",
            w,
            h,
            &wrong,
            (0.0, 40.0),
            panel::turbo,
        ),
    ]
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.8)?;
    let cuboid = |h: Vec3| ColliderGeometry::Cuboid { half_extents: h };
    let mut tints = Vec::new();
    let mut fixed = |world: &mut RigidWorld, at: Vec3, half: Vec3, colour: Color32| {
        let body = rigid::fixed(world, Transform::from_translation(at))?;
        rigid::collider(world, body, cuboid(half), 0.8, 0.0)?;
        tints.push((body, colour));
        Result::Ok(body)
    };
    let wall = fixed(
        &mut world,
        Vec3::new(0.0, 2.6, -5.0),
        Vec3::new(10.0, 2.6, 0.1),
        palette::SKY,
    )?;
    for k in 0..PICKETS {
        let x = -3.5 + 0.5 * k as f64;
        let colour = if k % 2 == 0 {
            palette::ROSE
        } else {
            palette::AMBER
        };
        fixed(&mut world, Vec3::new(x, PICKET.y, -2.5), PICKET, colour)?;
    }
    for y in [0.45, 1.6] {
        let rail = Vec3::new(3.8, 0.04, 0.03);
        fixed(&mut world, Vec3::new(0.0, y, -2.42), rail, palette::STEEL)?;
    }
    let (pose, velocity) = cross_at(0.0);
    let cross = world.scene.insert_body(BodyDesc {
        kind: BodyKind::Kinematic,
        params: molla_sim::BodyParams::new().with_pose(pose),
        ..Default::default()
    })?;
    for half in [Vec3::new(0.5, 0.06, 0.04), Vec3::new(0.06, 0.5, 0.04)] {
        rigid::collider(&mut world, cross, cuboid(half), 0.6, 0.1)?;
    }
    tints.push((cross, palette::CORAL));
    world.scene.set_body_velocity(cross, velocity)?;
    let engine = crate::harness::gpu::cached(Engine::new_gpu()?)?;
    let model = world.scene.model();
    let mut albedo = vec![linear(palette::IVORY); model.shape_count];
    for (handle, desc) in world.scene.colliders() {
        let (Some(body), Some(shape)) = (desc.parent, world.scene.collider_index(handle)) else {
            continue;
        };
        if let Some(&(_, colour)) = tints.iter().find(|(b, _)| *b == body) {
            albedo[shape.index()] = linear(colour);
        }
    }
    let mut scene = SensorScene::from_model(&engine, model, Default::default())?;
    scene.set_shape_colors(&engine, &albedo)?;
    let state = model.state()?;
    let cameras = (0..4)
        .map(|k| TiledCamera::new(&engine, config(k), 1))
        .collect::<molla_core::Result<Vec<_>>>()?;
    let mut scene = Exposure {
        world,
        cross,
        wall,
        engine,
        scene,
        state,
        cameras,
        albedo,
        tints,
        time: 0.0,
        panels: Vec::new(),
        stats: Stats::default(),
    };
    scene.sense()?;
    Ok(Box::new(scene))
}

impl Scene for Exposure {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        let (pose, velocity) = cross_at(self.time);
        self.world.scene.set_body_pose(self.cross, pose)?;
        self.world.scene.set_body_velocity(self.cross, velocity)?;
        self.world.step(dt)?;
        self.sense()
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        let tint = |body: BodyHandle| self.tints.iter().find(|t| t.0 == body).map(|t| t.1);
        rigid::draw_colliders(&self.world, canvas, |body| {
            tint(body).filter(|_| body == self.wall)
        });
        let (pose, motion) = rig(self.time);
        canvas.hero(|canvas| {
            rigid::draw_colliders(&self.world, canvas, |body| {
                tint(body).filter(|_| body != self.wall)
            });
            canvas.ball(pose.position, 0.14, palette::AMBER);
            // Outline of the view at one metre.
            let up = (0.5 * FOV).tan();
            let side = up * f64::from(IMAGE.0) / f64::from(IMAGE.1);
            let corners = [(-side, -up), (side, -up), (side, up), (-side, up)]
                .map(|(x, y)| pose.transform_point(Vec3::new(x, y, -1.0)));
            for k in 0..4 {
                let edges = [pose.position, corners[k], corners[(k + 1) % 4]];
                canvas.polyline(&edges, 0.015, palette::AMBER);
            }
        });
        for p in &self.panels {
            canvas.panel(p.clone());
        }
        let turn = motion.angular.y;
        let way = if turn > 0.0 { "left" } else { "right" };
        let focal = 0.5 * f64::from(IMAGE.1) / (0.5 * FOV).tan();
        canvas.text(format!(
            "cameras turn {way:5} {:3.0} deg/s",
            turn.abs().to_degrees()
        ));
        canvas.text(format!(
            "blur in one picture {:3.1} pixels",
            turn.abs() * f64::from(EXPOSURE) * focal
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let s = &self.stats;
        vec![
            Check::at_most(
                "shutter shape ids off the per-row closed form",
                s.shape_mismatches as f64,
                0.0,
                "",
            ),
            Check::at_most(
                "shutter depth off the per-row closed form",
                s.depth_error,
                1e-3,
                "m",
            ),
            Check::at_least("settled shutter pixels checked", s.settled as f64, 1e5, ""),
            Check::at_most(
                "blurred hdr off the mean of the host-shaded exposure samples",
                s.blur_error,
                1e-4,
                "",
            ),
            Check::at_least("blurred pixels checked", s.blurred as f64, 1e5, ""),
            Check::at_most(
                "noisy hdr off the host noise model",
                s.noise_hdr_error,
                2e-5,
                "",
            ),
            Check::at_most(
                "noisy depth off the host noise model",
                s.noise_depth_error,
                2e-5,
                "m",
            ),
            Check::at_most(
                "noisy colour lanes more than one LSB off the host model",
                s.noise_lsb as f64,
                0.0,
                "",
            ),
        ]
    }
}
