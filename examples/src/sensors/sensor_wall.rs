use super::solids::{Solid, solids};
use crate::harness::prelude::*;
use molla_compute::Engine;
use molla_sensors::camera_motion::MotionVector;
use molla_sensors::readback::{ReadbackConfig, ReadbackRing, ReadbackStamp};
use molla_sensors::tiled_camera::CameraChannels;
use molla_sensors::{
    CameraLight, CameraLights, Lidar, LidarScan, ScanMetadata, SensorScene, TiledCamera,
    TiledCameraConfig,
};
use molla_sim::State;
use molla_sim::runtime::{BodyDesc, BodyKind};
use std::f64::consts::TAU;
use std::time::Duration;

pub const SPEC: Spec = Spec {
    name: "sensor_wall",
    about: "One camera frame of a carousel sweeping blocks, in every channel, beside a LiDAR.",
    look_for: "the six panels show the same instant: colour, distance, surface direction, object identity, image motion and laser returns; the motion panel lights up only where something moves against the camera, and colours turn with its direction.",
    view: View::Orbit {
        start: camera([0.0, 0.35, 0.0], 8.2, 0.4, 0.5),
        rate: 0.03,
    },
    seconds: 15.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const SUBSTEPS: usize = 4;
const IMAGE: (u32, u32) = (448, 280);
const PIXELS: usize = (IMAGE.0 * IMAGE.1) as usize;
/// Camera channels in the order they are read back.
const CHANNELS: [CameraChannels; 5] = [
    CameraChannels::COLOR,
    CameraChannels::DEPTH,
    CameraChannels::NORMAL,
    CameraChannels::SHAPE_INDEX,
    CameraChannels::MOTION,
];
const RANGE: f64 = 14.0;
const EYE_RADIUS: f64 = 3.9;
const EYE_HEIGHT: f64 = 2.1;
const EYE_RATE: f64 = -0.12;
const TARGET: Vec3 = Vec3::new(0.0, 0.2, 0.0);
const PADDLE: Vec3 = Vec3::new(1.55, 0.13, 0.05);
const PADDLE_Y: f64 = 0.17;
const SPIN: f64 = 0.75;
const BEAMS: u32 = 32;
const COLUMNS: u32 = 900;
/// Image motion drawn at full saturation (px per frame).
const FLOW: f64 = 5.0;
/// Every n-th pixel is compared with the closed form.
const STRIDE: usize = 29;
/// Ray offset (px) that must keep hitting the same solid for a pixel to count as interior.
const MARGIN: f64 = 0.02;

struct Channels {
    colour: Vec<u32>,
    depth: Vec<f64>,
    normal: Vec<Vec3>,
    shape: Vec<u32>,
    motion: Vec<MotionVector>,
}

#[derive(Default)]
struct Scores {
    pixels: usize,
    wrong_shape: usize,
    depth: f64,
    normal: f64,
    flow_pixels: usize,
    flow: f64,
    moving: usize,
    lidar: f64,
    returns: usize,
}

struct SensorWall {
    world: RigidWorld,
    paddle: BodyHandle,
    colours: Vec<(BodyHandle, Color32)>,
    engine: Engine,
    scene: SensorScene,
    state: State,
    camera: TiledCamera,
    lidar: Lidar,
    /// One staging slot that brings back all channels of a frame together.
    ring: ReadbackRing,
    time: f64,
    previous: Option<(Transform, Vec<Solid>)>,
    panels: Vec<Panel>,
    points: Vec<Vec3>,
    scores: Scores,
}

fn eye(t: f64) -> Vec3 {
    let a = 1.5 + EYE_RATE * t;
    TARGET + Vec3::new(EYE_RADIUS * a.sin(), EYE_HEIGHT, EYE_RADIUS * a.cos())
}

fn paddle_pose(t: f64) -> Transform {
    Transform::new(Vec3::Y * PADDLE_Y, Quat::from_rotation_y(SPIN * t))
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.7)?;
    let mut colours = Vec::new();
    let post = rigid::fixed(&mut world, Transform::from_translation(Vec3::Y * 0.35))?;
    let post_shape = ColliderGeometry::Cylinder {
        half_height: 0.35,
        radius: 0.11,
    };
    rigid::collider(&mut world, post, post_shape, 0.4, 0.0)?;
    colours.push((post, palette::STEEL));
    let paddle = world.scene.insert_body(BodyDesc {
        kind: BodyKind::Kinematic,
        params: molla_sim::BodyParams::new().with_pose(paddle_pose(0.0)),
        ..Default::default()
    })?;
    let blade = ColliderGeometry::Cuboid {
        half_extents: PADDLE,
    };
    rigid::collider(&mut world, paddle, blade, 0.4, 0.1)?;
    let spin = SpatialVector::new(Vec3::ZERO, Vec3::Y * SPIN);
    world.scene.set_body_velocity(paddle, spin)?;
    colours.push((paddle, palette::CORAL));

    // Three towers of blocks, each block turned on the one below
    for (tower, angle) in [0.9_f64, 2.9, 5.0].into_iter().enumerate() {
        let foot = Vec3::new(angle.cos(), 0.0, -angle.sin()) * 1.05;
        for level in 0..5 {
            let half = Vec3::new(0.17, 0.12, 0.17);
            let y = half.y + 2.0 * half.y * f64::from(level);
            let pose = Transform::new(
                foot + Vec3::Y * y,
                Quat::from_rotation_y(angle + 0.25 * f64::from(level)),
            );
            let body = rigid::body(&mut world, pose, 1.0, rigid::box_inertia(1.0, half))?;
            let geometry = ColliderGeometry::Cuboid { half_extents: half };
            rigid::collider(&mut world, body, geometry, 0.55, 0.05)?;
            colours.push((body, palette::cycle(2 * tower + level as usize)));
        }
    }

    // Balls and drums between the towers
    for (i, angle) in [0.35_f64, 1.9, 2.3, 3.9, 4.3, 5.8].into_iter().enumerate() {
        let at = Vec3::new(angle.cos(), 0.0, -angle.sin()) * (0.75 + 0.12 * i as f64);
        let (geometry, lift, inertia) = if i % 2 == 0 {
            let radius = 0.17;
            (
                ColliderGeometry::Ball { radius },
                radius,
                rigid::ball_inertia(0.8, radius),
            )
        } else {
            let (radius, half_height) = (0.13, 0.2);
            let across = 0.8 * (3.0 * radius * radius + 4.0 * half_height * half_height) / 12.0;
            (
                ColliderGeometry::Cylinder {
                    half_height,
                    radius,
                },
                half_height,
                Vec3::new(across, 0.4 * radius * radius, across),
            )
        };
        let pose = Transform::from_translation(at + Vec3::Y * lift);
        let body = rigid::body(&mut world, pose, 0.8, inertia)?;
        rigid::collider(&mut world, body, geometry, 0.5, 0.3)?;
        colours.push((body, palette::cycle(i + 3)));
    }

    let engine = Engine::new_gpu()?;
    let model = world.scene.model();
    let mut scene = SensorScene::from_model(&engine, model, Default::default())?;
    let floor = palette::IVORY;
    let floor = Vec3::new(floor.r().into(), floor.g().into(), floor.b().into()) / 255.0;
    let mut paint = vec![floor; scene.shape_id_count()];
    for solid in solids(&world)? {
        if let Some((_, c)) = colours.iter().find(|(b, _)| Some(*b) == solid.body) {
            paint[solid.shape_id as usize] =
                Vec3::new(c.r().into(), c.g().into(), c.b().into()) / 255.0;
        }
    }
    scene.set_shape_colors(&engine, &paint)?;
    let state = model.state()?;
    let config = TiledCameraConfig {
        width: IMAGE.0,
        height: IMAGE.1,
        fov_y_radians: 42f32.to_radians(),
        channels: CameraChannels::COLOR
            | CameraChannels::DEPTH
            | CameraChannels::NORMAL
            | CameraChannels::SHAPE_INDEX
            | CameraChannels::MOTION,
        max_distance: 60.0,
        ambient: Vec3::new(0.35, 0.36, 0.42),
        lights: CameraLights::one(
            CameraLight::directional(Vec3::new(0.45, -0.8, -0.5), Vec3::new(0.95, 0.92, 0.85))
                .with_shadows(),
        ),
        ..Default::default()
    };
    let camera = TiledCamera::new(&engine, config, 1)?;
    let lidar = Lidar::new(&engine, BEAMS * COLUMNS)?;
    let bytes = 64 * PIXELS as u64;
    let staging = ReadbackConfig {
        slots: 1,
        bytes_per_slot: bytes,
        max_total_bytes: bytes,
    };
    let ring = ReadbackRing::new(&engine, staging)?;
    let mut scene = SensorWall {
        world,
        paddle,
        colours,
        engine,
        scene,
        state,
        camera,
        lidar,
        ring,
        time: 0.0,
        previous: None,
        panels: Vec::new(),
        points: Vec::new(),
        scores: Scores::default(),
    };
    scene.sense()?;
    Ok(Box::new(scene))
}

/// Hue from the direction of image motion, brightness from its length.
fn flow_colour(m: MotionVector) -> Color32 {
    if !m.is_defined() {
        return panel::EMPTY;
    }
    let h = (m.y.atan2(m.x) / TAU).rem_euclid(1.0) * 6.0;
    let v = (m.x.hypot(m.y) / FLOW).min(1.0).sqrt();
    let channel = |shift: f64| {
        let k = (h + shift).rem_euclid(6.0);
        let c = (k.min(4.0 - k)).clamp(0.0, 1.0);
        ((0.08 + 0.92 * v * (0.25 + 0.75 * c)) * 255.0).round() as u8
    };
    Color32::from_rgb(channel(5.0), channel(3.0), channel(1.0))
}

fn normal_colour(n: Vec3) -> Color32 {
    let c = |v: f64| ((0.5 + 0.5 * v) * 255.0).round().clamp(0.0, 255.0) as u8;
    if n.length_squared() < 0.5 {
        panel::EMPTY
    } else {
        Color32::from_rgb(c(n.x), c(n.y), c(n.z))
    }
}

/// Nearest solid along a ray within `range`.
fn first(solids: &[Solid], o: Vec3, d: Vec3) -> Option<(f64, usize)> {
    super::solids::nearest(solids, o, d)
}

impl SensorWall {
    /// Render every channel and cast the LiDAR against the current state, then score both.
    fn sense(&mut self) -> Result<()> {
        let (device, queue) = (
            self.engine.device().expect("gpu engine"),
            self.engine.queue().expect("gpu engine"),
        );
        self.state
            .body_q
            .host_mut()?
            .copy_from_slice(self.world.scene.state().body_q.host()?);
        self.state.upload_to_device(device, queue)?;
        let c = &mut self.camera;
        c.set_camera_look_at(0, eye(self.time), TARGET, Vec3::Y)?;
        c.dispatch_scene(&self.engine, &self.scene, &self.state)?;
        let pose = c.poses_host()?[0];
        let sources = CHANNELS
            .iter()
            .map(|&channel| c.readback_source(channel, 0..PIXELS))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let ticket = self
            .ring
            .try_enqueue(&sources, ReadbackStamp::default())?
            .ok_or("camera readback slot is busy")?;
        let solids = solids(&self.world)?;
        let top_view = self.scan(&solids)?;
        let frame = self.ring.wait(&ticket, Duration::from_secs(60))?;
        let out = Channels {
            colour: frame.channel(0)?,
            depth: frame.channel(1)?,
            normal: frame.channel(2)?,
            shape: frame.channel(3)?,
            motion: frame.channel(4)?,
        };
        self.score(pose, &solids, &out);
        self.panels = draw_panels(&out, top_view);
        self.previous = Some((pose, solids));
        Ok(())
    }

    /// Compare sampled pixels with the closed-form solids and their motion since last frame.
    fn score(&mut self, pose: Transform, solids: &[Solid], out: &Channels) {
        let model = self.camera.config().camera_model();
        let ray = |u: f64, v: f64| {
            let (o, d) = model.unproject_ray([u, v]);
            (pose.transform_point(o), pose.rotation * d)
        };
        for i in (0..out.depth.len()).step_by(STRIDE) {
            let (x, y) = (i % IMAGE.0 as usize, i / IMAGE.0 as usize);
            let (u, v) = (x as f64 + 0.5, y as f64 + 0.5);
            let (o, d) = ray(u, v);
            let Some((t, k)) = first(solids, o, d) else {
                continue;
            };
            let interior = [(MARGIN, 0.0), (-MARGIN, 0.0), (0.0, MARGIN), (0.0, -MARGIN)]
                .into_iter()
                .all(|(du, dv)| {
                    let (o, d) = ray(u + du, v + dv);
                    first(solids, o, d).is_some_and(|(s, j)| j == k && (s - t).abs() < 0.02)
                });
            if !interior || t > 30.0 {
                continue;
            }
            let s = &mut self.scores;
            s.pixels += 1;
            if out.shape[i] != solids[k].shape_id {
                s.wrong_shape += 1;
                continue;
            }
            let p = o + d * t;
            s.depth = s.depth.max((out.depth[i] - t).abs() / t);
            if let Some(n) = solids[k].normal(p, 2e-3) {
                s.normal = s.normal.max(out.normal[i].angle_between(n).to_degrees());
            }
            let (Some((camera_then, then)), true) = (&self.previous, out.motion[i].is_defined())
            else {
                continue;
            };
            let was = then[k]
                .pose
                .transform_point(solids[k].pose.inverse_transform_point(p));
            if let Some(q) = model.project(camera_then.inverse_transform_point(was)) {
                let truth = (q[0] - u, q[1] - v);
                let m = out.motion[i];
                s.flow = s.flow.max((m.x - truth.0).hypot(m.y - truth.1));
                s.flow_pixels += 1;
                s.moving += usize::from(truth.0.hypot(truth.1) > 1.0);
            }
        }
    }

    /// LiDAR on the camera mast: score its ranges and draw the returns from above.
    fn scan(&mut self, solids: &[Solid]) -> Result<Vec<(f64, f64, Color32)>> {
        let origin = eye(self.time) - Vec3::Y * 0.5;
        let mut meta = ScanMetadata::spinning(
            origin,
            (TARGET - origin).with_y(0.0),
            Vec3::Y,
            BEAMS,
            COLUMNS,
            (-48f64.to_radians(), 2f64.to_radians()),
            30.0,
        );
        meta.max_distance = RANGE;
        meta.min_distance = 0.2;
        let scan = LidarScan::grid(0, meta);
        let out = self
            .lidar
            .cast_scene(&self.engine, &self.scene, &self.state, &scan)?;
        self.points.clear();
        let mut dots = Vec::new();
        for pulse in 0..out.pulse_count() {
            let Some(hit) = out.first_hit(pulse) else {
                continue;
            };
            let d = out.pulse_direction(pulse);
            if (pulse as usize).is_multiple_of(STRIDE)
                && let Some((t, k)) = first(solids, origin, d)
                && hit.shape_id == Some(solids[k].shape_id)
            {
                self.scores.lidar = self.scores.lidar.max((hit.t - t).abs());
                self.scores.returns += 1;
            }
            let ground = hit.shape_id == Some(solids[0].shape_id);
            let colour = match hit.shape_id {
                Some(_) if ground => Color32::from_rgb(70, 84, 112),
                Some(id) => panel::label(id),
                None => continue,
            };
            if !ground {
                self.points.push(hit.point);
            }
            dots.push((hit.point.x, -hit.point.z, colour));
        }
        dots.sort_by_key(|d| d.2 != Color32::from_rgb(70, 84, 112));
        Ok(dots)
    }
}

fn draw_panels(out: &Channels, dots: Vec<(f64, f64, Color32)>) -> Vec<Panel> {
    let (w, h) = (IMAGE.0 as usize, IMAGE.1 as usize);
    let rgb = |&c: &u32| Color32::from_rgb(c as u8, (c >> 8) as u8, (c >> 16) as u8);
    let depth: Vec<f64> = out
        .depth
        .iter()
        .map(|&d| if d > 0.0 { -d } else { f64::NAN })
        .collect();
    let reach = 3.0;
    let wide = reach * IMAGE.0 as f64 / IMAGE.1 as f64;
    vec![
        Panel::new("colour", w, h, out.colour.iter().map(rgb).collect()),
        Panel::scalar(
            "distance, red = near",
            w,
            h,
            &depth,
            (-7.5, -2.8),
            panel::turbo,
        ),
        Panel::new(
            "surface normals",
            w,
            h,
            out.normal.iter().map(|&n| normal_colour(n)).collect(),
        ),
        Panel::labels("object identity", w, h, &out.shape, u32::MAX),
        Panel::new(
            "image motion",
            w,
            h,
            out.motion.iter().map(|&m| flow_colour(m)).collect(),
        ),
        Panel::scatter(
            "LiDAR from above",
            w,
            h,
            &dots,
            (-wide, wide),
            (-reach, reach),
            1,
        ),
    ]
}

impl Scene for SensorWall {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.world.step(h)?;
            self.time += h;
            self.world
                .scene
                .set_body_pose(self.paddle, paddle_pose(self.time))?;
        }
        self.sense()
    }

    fn draw(&self, canvas: &mut Canvas) {
        rigid::draw_colliders(&self.world, canvas, |body| {
            self.colours.iter().find(|c| c.0 == body).map(|c| c.1)
        });

        // Camera and LiDAR on their mast
        let at = eye(self.time);
        let back = (at - TARGET).normalize();
        let right = Vec3::Y.cross(back).normalize();
        let turn = Quat::from_mat3(&Mat3::from_cols(right, back.cross(right), back));
        let mast = at + back * 0.14;
        canvas.cylinder(mast.with_y(0.0), mast, 0.03, palette::STEEL);
        canvas.cylinder(mast.with_y(0.0), mast.with_y(0.03), 0.22, palette::GRAPHITE);
        canvas.cuboid(
            Transform::new(mast, turn),
            Vec3::new(0.11, 0.08, 0.12),
            palette::AMBER,
        );
        canvas.cylinder(at + back * 0.03, at - back * 0.03, 0.05, palette::SKY);
        let drum = mast.with_y(at.y - 0.5);
        canvas.cylinder(
            drum - Vec3::Y * 0.06,
            drum + Vec3::Y * 0.06,
            0.09,
            palette::IVORY,
        );
        let model = self.camera.config().camera_model();
        let rim = [
            (0, 0),
            (IMAGE.0 - 1, 0),
            (IMAGE.0 - 1, IMAGE.1 - 1),
            (0, IMAGE.1 - 1),
        ]
        .map(|(x, y)| at + turn * model.pixel_ray(x, y).1 * 1.0);
        for i in 0..4 {
            canvas.beam(at, rim[i], 0.005, palette::SKY);
            canvas.beam(rim[i], rim[(i + 1) % 4], 0.005, palette::SKY);
        }
        for p in self.points.iter().step_by(2) {
            canvas.spark(*p, 0.014, palette::CORAL);
        }
        for p in &self.panels {
            canvas.panel(p.clone());
        }
        let s = &self.scores;
        canvas.text(format!(
            "camera {} x {}, LiDAR {BEAMS} x {COLUMNS}",
            IMAGE.0, IMAGE.1
        ));
        canvas.text(format!("distance error  {:.4} %", 100.0 * s.depth));
        canvas.text(format!("motion error    {:.4} px", s.flow));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let s = &self.scores;
        vec![
            Check::at_least(
                "pixels compared with the closed form",
                s.pixels as f64,
                1e6,
                "",
            ),
            Check::at_most(
                "interior pixels with the wrong object",
                s.wrong_shape as f64,
                0.0,
                "",
            ),
            Check::at_most("worst relative distance error", s.depth, 1e-4, ""),
            Check::at_most("worst normal error", s.normal, 0.1, "deg"),
            Check::at_most("worst image motion error", s.flow, 0.05, "px"),
            Check::at_least("pixels moving faster than 1 px", s.moving as f64, 1e4, ""),
            Check::at_most("worst LiDAR range error", 1000.0 * s.lidar, 1.0, "mm"),
        ]
    }
}
