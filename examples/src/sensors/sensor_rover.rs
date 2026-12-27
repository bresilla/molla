use super::backdrop;
use crate::harness::prelude::*;
use molla_compute::Engine;
use molla_core::ShapeId;
use molla_sensors::{
    Lidar, LidarScan, ScanMetadata, ScanMotion, SensorScene, TiledCamera, TiledCameraConfig,
};
use molla_sim::State;
use molla_sim::runtime::{BodyDesc, BodyKind};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "sensor_rover",
    about: "A rover circles a yard while its camera and laser scanner watch things fall.",
    look_for: "the camera pictures turn with the rover and show the falling and rolling bodies; in the third one every body keeps one colour of its own; the rings of the laser scanner, coloured by distance, wrap around the obstacles beside the rover.",
    view: View::Orbit {
        start: camera([0.0, 0.3, 0.0], 10.5, 0.5, 0.55),
        rate: 0.035,
    },
    seconds: 14.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const SUBSTEPS: usize = 8;
const LOOP: (f64, f64) = (3.4, 2.2);
const LAP: f64 = 14.0;
/// Time between two camera pictures (s).
const FRAME: f64 = 1.0 / 30.0;
const ROVER_HALF: Vec3 = Vec3::new(0.45, 0.16, 0.3);
const WHEEL: f64 = 0.12;
const MAST: f64 = 0.35;
const IMAGE: (u32, u32) = (160, 160);
/// Side of the picture of laser hits (pixels).
const PLAN: usize = 240;
const COLUMNS: u32 = 450;
const RANGE: f64 = 14.0;
const PLOT: f64 = 8.0;

struct Sensors {
    engine: Engine,
    scene: SensorScene,
    state: State,
    camera: TiledCamera,
    lidar: Lidar,
    ground: u32,
}

struct Rover {
    world: RigidWorld,
    rover: BodyHandle,
    bodies: Vec<BodyHandle>,
    sensors: Sensors,
    time: f64,
    panels: Vec<Panel>,
    points: Vec<(Vec3, f64)>,
    ground_error: f64,
    depth_error: f64,
    ids_seen: usize,
    /// Time (s) for which one object has filled over half of the camera picture, now and at most.
    filled: [f64; 2],
    steep_misses: usize,
}

/// Rover pose and velocity on the elliptic loop at time `t`.
fn on_loop(t: f64) -> (Transform, SpatialVector) {
    loop_pose(t, LOOP, LAP, WHEEL + ROVER_HALF.y)
}

/// Pose and velocity at time `t` of a vehicle facing along an ellipse of semi-axes `axes`
/// at `height`, one lap every `lap` seconds.
pub(super) fn loop_pose(
    t: f64,
    axes: (f64, f64),
    lap: f64,
    height: f64,
) -> (Transform, SpatialVector) {
    let w = TAU / lap;
    let a = w * t;
    let position = Vec3::new(axes.0 * a.cos(), height, axes.1 * a.sin());
    let velocity = Vec3::new(-axes.0 * w * a.sin(), 0.0, axes.1 * w * a.cos());
    let yaw = (-velocity.z).atan2(velocity.x);
    let speed2 = velocity.length_squared();
    let accel = Vec3::new(-axes.0 * w * w * a.cos(), 0.0, -axes.1 * w * w * a.sin());
    let yaw_rate = (velocity.x * -accel.z + velocity.z * accel.x) / speed2;
    (
        Transform::new(position, Quat::from_rotation_y(yaw)),
        SpatialVector::new(velocity, Vec3::Y * yaw_rate),
    )
}

fn dynamic(
    world: &mut RigidWorld,
    at: Vec3,
    geometry: ColliderGeometry,
    mass: f64,
) -> Result<BodyHandle> {
    let inertia = match geometry {
        ColliderGeometry::Ball { radius } => rigid::ball_inertia(mass, radius),
        ColliderGeometry::Cuboid { half_extents } => rigid::box_inertia(mass, half_extents),
        _ => Vec3::splat(0.4 * mass * 0.1),
    };
    let body = rigid::body(
        world,
        Transform::new(at, Quat::from_rotation_y(at.x + at.z)),
        mass,
        inertia,
    )?;
    rigid::collider(world, body, geometry, 0.7, 0.1)?;
    Ok(body)
}

fn obstacle(world: &mut RigidWorld, at: Vec3, geometry: ColliderGeometry) -> Result<BodyHandle> {
    let body = rigid::fixed(world, Transform::from_translation(at))?;
    rigid::collider(world, body, geometry, 0.8, 0.0)?;
    Ok(body)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.9)?;
    let (pose, velocity) = on_loop(0.0);
    let rover = world.scene.insert_body(BodyDesc {
        kind: BodyKind::Kinematic,
        params: molla_sim::BodyParams::new().with_pose(pose),
        ..Default::default()
    })?;
    rigid::collider(
        &mut world,
        rover,
        ColliderGeometry::Cuboid {
            half_extents: ROVER_HALF,
        },
        0.8,
        0.0,
    )?;
    world.scene.set_body_velocity(rover, velocity)?;
    let mut bodies = Vec::new();
    let pillar = |r: f64, h: f64| ColliderGeometry::Cylinder {
        half_height: h,
        radius: r,
    };
    let crate_ = |x: f64, y: f64, z: f64| ColliderGeometry::Cuboid {
        half_extents: Vec3::new(x, y, z),
    };
    for (at, geometry) in [
        (Vec3::new(0.0, 0.9, 0.0), pillar(0.35, 0.9)),
        (Vec3::new(-1.6, 0.6, 0.2), pillar(0.2, 0.6)),
        (Vec3::new(1.5, 0.35, -0.4), crate_(0.5, 0.35, 0.4)),
        (Vec3::new(4.9, 0.5, 0.8), crate_(0.4, 0.5, 0.9)),
        (Vec3::new(-5.0, 0.7, -1.0), pillar(0.3, 0.7)),
        (Vec3::new(0.6, 0.4, 3.4), crate_(0.9, 0.4, 0.3)),
        (Vec3::new(-1.2, 0.3, -3.4), crate_(0.6, 0.3, 0.3)),
        (Vec3::new(2.8, 0.8, -3.1), pillar(0.25, 0.8)),
    ] {
        bodies.push(obstacle(&mut world, at, geometry)?);
    }
    for (at, geometry, mass) in [
        (Vec3::new(-0.6, 1.4, 0.9), crate_(0.25, 0.25, 0.25), 3.0),
        (Vec3::new(0.3, 1.8, -1.3), crate_(0.2, 0.3, 0.2), 2.5),
        (Vec3::new(1.4, 1.5, -0.4), crate_(0.3, 0.2, 0.3), 2.0),
        (
            Vec3::new(0.8, 1.5, 0.9),
            ColliderGeometry::Ball { radius: 0.3 },
            2.0,
        ),
        (
            Vec3::new(-2.4, 1.2, -0.6),
            ColliderGeometry::Ball { radius: 0.25 },
            1.5,
        ),
        (
            Vec3::new(2.2, 0.3, 1.0),
            ColliderGeometry::Ball { radius: 0.3 },
            2.0,
        ),
    ] {
        bodies.push(dynamic(&mut world, at, geometry, mass)?);
    }
    let roller = *bodies.last().expect("roller");
    world.scene.set_body_velocity(
        roller,
        SpatialVector::new(Vec3::new(-1.6, 0.0, -0.3), Vec3::ZERO),
    )?;
    let sensors = sensors(&world)?;
    let mut scene = Rover {
        world,
        rover,
        bodies,
        sensors,
        time: 0.0,
        panels: Vec::new(),
        points: Vec::new(),
        ground_error: 0.0,
        depth_error: 0.0,
        ids_seen: 0,
        filled: [0.0; 2],
        steep_misses: 0,
    };
    scene.sense()?;
    Ok(Box::new(scene))
}

fn shape_colour(world: &RigidWorld, shape: usize) -> Color32 {
    let body = world
        .scene
        .collider_handle(ShapeId::from_index(shape))
        .and_then(|c| world.scene.collider(c))
        .and_then(|desc| desc.parent);
    body.map_or(backdrop::FLOOR, |b| body_colour(world, b))
}

/// Colour of a body in the drawn scene and in the simulated camera.
fn body_colour(world: &RigidWorld, body: BodyHandle) -> Color32 {
    let index = world.scene.body_index(body).map_or(0, |b| b.index());
    match world.scene.body(body).map(|b| b.kind) {
        Some(BodyKind::Dynamic) => palette::cycle(index),
        Some(BodyKind::Kinematic) => palette::AMBER,
        _ if index == 0 => backdrop::FLOOR,
        _ => palette::cycle(index + 3),
    }
}

fn linear(c: Color32) -> Vec3 {
    Vec3::new(f64::from(c.r()), f64::from(c.g()), f64::from(c.b())) / 255.0
}

fn sensors(world: &RigidWorld) -> Result<Sensors> {
    let engine = crate::harness::gpu::cached(Engine::new_gpu()?)?;
    let model = world.scene.model();
    let mut scene = SensorScene::from_model(&engine, model, Default::default())?;
    let colours: Vec<Vec3> = (0..scene.shape_id_count())
        .map(|s| linear(shape_colour(world, s)))
        .collect();
    scene.set_shape_colors(&engine, &colours)?;
    let ground = world
        .scene
        .colliders()
        .find(|(_, desc)| {
            desc.parent
                .and_then(|b| world.scene.body(b))
                .is_some_and(|b| b.kind == BodyKind::Fixed)
        })
        .and_then(|(handle, _)| world.scene.collider_index(handle))
        .map_or(0, |s| s.index() as u32);
    let state = model.state()?;
    let config = TiledCameraConfig {
        width: IMAGE.0,
        height: IMAGE.1,
        fov_y_radians: 62f32.to_radians(),
        max_distance: 40.0,
        ambient: backdrop::AMBIENT,
        lights: backdrop::sun(Vec3::new(-0.4, -0.8, -0.45)),
        ..Default::default()
    };
    let camera = TiledCamera::new(&engine, config, 1)?;
    let lidar = Lidar::new(&engine, 16 * COLUMNS)?;
    Ok(Sensors {
        engine,
        scene,
        state,
        camera,
        lidar,
        ground,
    })
}

impl Rover {
    fn pose(&self) -> Transform {
        self.world
            .scene
            .body_pose(self.rover)
            .unwrap_or(Transform::IDENTITY)
    }

    /// Render the camera and cast the LiDAR against the current rigid state.
    fn sense(&mut self) -> Result<()> {
        let pose = self.pose();
        let s = &mut self.sensors;
        let (device, queue) = (
            s.engine.device().expect("gpu engine"),
            s.engine.queue().expect("gpu engine"),
        );
        s.state
            .body_q
            .host_mut()?
            .copy_from_slice(self.world.scene.state().body_q.host()?);
        s.state.upload_to_device(device, queue)?;
        let forward = pose.rotation * Vec3::X;
        let eye = pose.position + forward * (ROVER_HALF.x + 0.05) + Vec3::Y * 0.3;
        let inward = Vec3::new(-pose.position.x, 0.0, -pose.position.z).normalize_or_zero();
        s.camera.set_camera_look_at(
            0,
            eye,
            eye + forward * 4.0 + inward * 4.0 - Vec3::Y * 1.0,
            Vec3::Y,
        )?;
        s.camera.dispatch_scene(&s.engine, &s.scene, &s.state)?;
        let (w, h) = (IMAGE.0 as usize, IMAGE.1 as usize);
        let rgb: Vec<Color32> = s
            .camera
            .download_color(&s.engine)?
            .iter()
            .map(|&c| Color32::from_rgb(c as u8, (c >> 8) as u8, (c >> 16) as u8))
            .collect();
        let depth: Vec<f64> = s
            .camera
            .download_depth(&s.engine)?
            .iter()
            .map(|&d| if d > 0.0 { d } else { f64::NAN })
            .collect();
        let ids = s.camera.download_shape_index(&s.engine)?.to_vec();
        let camera_pose = s.camera.poses_host()?[0];
        let projection = s.camera.config().camera_model();
        let mut seen: Vec<u32> = ids.iter().copied().filter(|&i| i != u32::MAX).collect();
        seen.sort_unstable();
        let largest = seen
            .chunk_by(|a, b| a == b)
            .filter(|run| run[0] != s.ground)
            .map(<[u32]>::len)
            .max()
            .unwrap_or(0);
        self.filled[0] = match 2 * largest > ids.len() {
            true => self.filled[0] + FRAME,
            false => 0.0,
        };
        self.filled[1] = self.filled[1].max(self.filled[0]);
        seen.dedup();
        self.ids_seen = self.ids_seen.max(seen.len());
        for y in 0..IMAGE.1 {
            for x in 0..IMAGE.0 {
                let i = s.camera.pixel_index(0, x, y);
                if ids[i] == s.ground {
                    let d = camera_pose.rotation * projection.pixel_ray(x, y).1;
                    let truth = -camera_pose.position.y / d.y;
                    self.depth_error = self.depth_error.max((depth[i] - truth).abs() / truth);
                }
            }
        }
        let lidar_origin = pose.position + Vec3::Y * (ROVER_HALF.y + MAST);
        let (_, velocity) = on_loop(self.time);
        let mut meta = ScanMetadata::spinning(
            lidar_origin,
            forward,
            Vec3::Y,
            16,
            COLUMNS,
            (-15f64.to_radians(), 15f64.to_radians()),
            10.0,
        );
        meta.max_distance = RANGE;
        meta.min_distance = 0.3;
        let scan = LidarScan::grid(0, meta).with_motion(ScanMotion {
            linear: velocity.linear,
            angular: velocity.angular,
        });
        let out = s.lidar.cast_scene(&s.engine, &s.scene, &s.state, &scan)?;
        self.points.clear();
        let steep = -1.05 * lidar_origin.y / RANGE;
        for pulse in 0..out.pulse_count() {
            let hit = out.first_hit(pulse);
            if hit.is_none() && out.pulse_direction(pulse).y < steep {
                self.steep_misses += 1;
            }
            if let Some(hit) = hit {
                if hit.shape_id == Some(s.ground) {
                    self.ground_error = self.ground_error.max(hit.point.y.abs());
                }
                self.points.push((hit.point, hit.t));
            }
        }
        let inverse = pose.inverse();
        let dots: Vec<(f64, f64, Color32)> = self
            .points
            .iter()
            .map(|&(p, t)| {
                let local = inverse.transform_point(p);
                (-local.z, local.x, panel::nearness(t / RANGE))
            })
            .collect();
        self.panels = vec![
            Panel::new("camera", w, h, rgb),
            Panel::scalar(
                "distance, red = near",
                w,
                h,
                &depth,
                (0.0, 15.0),
                panel::nearness,
            ),
            Panel::labels("object by colour", w, h, &ids, u32::MAX),
            Panel::scatter(
                "laser scanner from above",
                PLAN,
                PLAN,
                &dots,
                (-PLOT, PLOT),
                (-PLOT, PLOT),
                1,
            ),
        ];
        backdrop::behind(&s.camera, &ids, &mut self.panels[..3])?;
        Ok(())
    }
}

impl Scene for Rover {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.time += h;
            let (pose, velocity) = on_loop(self.time);
            self.world.scene.set_body_pose(self.rover, pose)?;
            self.world.scene.set_body_velocity(self.rover, velocity)?;
            self.world.step(h)?;
        }
        self.sense()
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        let n = 96;
        let path: Vec<Vec3> = (0..=n)
            .map(|i| {
                let a = TAU * f64::from(i) / f64::from(n);
                Vec3::new(LOOP.0 * a.cos(), 0.005, LOOP.1 * a.sin())
            })
            .collect();
        canvas.polyline(&path, 0.015, palette::TEAL);
        rigid::draw_colliders(&self.world, canvas, |body| {
            (body == self.rover || self.bodies.contains(&body))
                .then(|| body_colour(&self.world, body))
        });
        let pose = self.pose();
        for (side, axle) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            let centre = pose.transform_point(Vec3::new(
                axle * ROVER_HALF.x * 0.7,
                -ROVER_HALF.y,
                side * (ROVER_HALF.z + 0.04),
            ));
            let half = pose.rotation * Vec3::Z * 0.04;
            canvas.cylinder(centre - half, centre + half, WHEEL, palette::GRAPHITE);
        }
        let head = pose.transform_point(Vec3::new(0.0, ROVER_HALF.y + MAST, 0.0));
        let deck = pose.transform_point(Vec3::new(0.0, ROVER_HALF.y, 0.0));
        canvas.cylinder(deck, head, 0.02, palette::STEEL);
        canvas.cylinder(
            head - Vec3::Y * 0.05,
            head + Vec3::Y * 0.05,
            0.07,
            palette::IVORY,
        );
        for (p, t) in self.points.iter().step_by(3) {
            canvas.dot(*p, 0.025, panel::nearness(t / RANGE));
        }
        for p in &self.panels {
            canvas.panel(p.clone());
        }
        canvas.text(format!("laser points           {:5}", self.points.len()));
        canvas.text(format!(
            "objects seen so far    {:5}",
            self.ids_seen.saturating_sub(1)
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let pose = self.pose();
        let (expected, _) = on_loop(self.time);
        vec![
            Check::at_most(
                "lidar ground returns off the plane",
                self.ground_error,
                1e-3,
                "m",
            ),
            Check::at_most(
                "camera ground depth relative error",
                self.depth_error,
                1e-3,
                "",
            ),
            Check::at_least(
                "shape ids seen by the camera",
                self.ids_seen as f64,
                6.0,
                "",
            ),
            Check::at_most(
                "lidar pulses that must reach the ground but miss",
                self.steep_misses as f64,
                0.0,
                "",
            ),
            Check::at_most(
                "longest time one object fills half the camera picture",
                self.filled[1],
                0.5,
                "s",
            ),
            Check::at_most(
                "rover off its loop",
                (pose.position - expected.position).length(),
                1e-6,
                "m",
            ),
            Check::at_least("bodies in the yard", self.bodies.len() as f64, 14.0, ""),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn loop_velocity_is_the_derivative_of_the_pose() {
        let h = 1e-6;
        for t in [0.0, 1.3, 5.0, 9.7] {
            let (a, v) = on_loop(t);
            let (b, _) = on_loop(t + h);
            let fd = (b.position - a.position) / h;
            assert!((fd - v.linear).length() < 1e-4);
            let yaw = |q: Quat| (q * Vec3::X).z.atan2((q * Vec3::X).x);
            let mut d = yaw(a.rotation) - yaw(b.rotation);
            d = (d + PI).rem_euclid(TAU) - PI;
            assert!(
                (d / h - v.angular.y).abs() < 1e-3,
                "{} vs {}",
                d / h,
                v.angular.y
            );
            assert!(((a.rotation * Vec3::X).normalize() - v.linear.normalize()).length() < 1e-9);
        }
    }
}
