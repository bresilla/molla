use crate::harness::follow::passing;
use crate::harness::prelude::*;
use molla_compute::Engine;
use molla_sensors::{
    CameraChannels, CameraLight, CameraLights, MotionVector, PixelBox, SensorScene, ShapeBoxes,
    ShapeLabel, TiledCamera, TiledCameraConfig, WORLD_BODY_ID,
};
use molla_sim::runtime::{BodyDesc, BodyKind};
use molla_sim::{ShapeGeometry, State};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "camera_annotations",
    about: "Two cameras label every moving object with its motion, its identity and boxes around it.",
    look_for: "solid boxes shrink to the visible part of an object while dashed ones keep its whole outline, so the solid box of the crate behind the wall covers only what shows; in the motion picture the still yard changes colour in one smooth sweep while the paddle and the falling bodies carry their own colours; the 3D view draws each object's 3D box.",
    view: View::Orbit {
        start: camera([0.8, 2.2, -0.6], 10.5, 0.6, 0.5),
        rate: 0.03,
    },
    seconds: 12.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const SUBSTEPS: usize = 8;
const IMAGE: (u32, u32) = (456, 226);
const RANGE: f32 = 30.0;
const GROUND: Vec3 = Vec3::new(0.78, 0.76, 0.72);
/// Paddle spin about the vertical (rad/s).
const SPIN: f64 = 1.5;
const PIVOT: Vec3 = Vec3::new(0.0, 0.55, 0.0);
const PADDLE: Vec3 = Vec3::new(0.9, 0.1, 0.14);
const HIDDEN: Vec3 = Vec3::new(2.8, 0.45, -2.2);
const HIDDEN_HALF: f64 = 0.45;
const WALL_HALF: Vec3 = Vec3::new(1.0, 1.0, 0.05);
const WALL_Z: f64 = -1.2;
const FIXED_EYE: Vec3 = Vec3::new(2.8, 1.8, 4.2);
const FIXED_TARGET: Vec3 = Vec3::new(2.8, 0.6, -2.2);
/// Orbit centre, radius, height above the centre, start angle and rate (rad/s).
const ORBIT: (Vec3, f64, f64, f64, f64) = (Vec3::new(0.8, 0.4, -0.6), 5.4, 3.0, 0.5, 0.22);
/// Motion magnitude drawn at full saturation (px).
const FLOW_SCALE: f64 = 5.0;
const ORBITING: u32 = 0;
const FIXED: u32 = 1;

#[derive(Default)]
struct Stats {
    frames: usize,
    motion_error: f64,
    motion_pixels: usize,
    still_motion: f64,
    body_mismatches: usize,
    tight_mismatches: usize,
    loose_pixels: u64,
    loose_difference: u64,
    hidden_error: f64,
    hidden_ratio: f64,
}

struct Annotated {
    world: RigidWorld,
    spinner: BodyHandle,
    hidden: u32,
    engine: Engine,
    scene: SensorScene,
    state: State,
    camera: TiledCamera,
    labels: Vec<ShapeLabel>,
    previous: Option<(Vec<Transform>, Vec<Transform>)>,
    boxes: Vec<ShapeBoxes>,
    time: f64,
    panels: Vec<Panel>,
    stats: Stats,
}

fn orbit_eye(t: f64) -> Vec3 {
    let (centre, radius, height, start, rate) = ORBIT;
    let a = start + rate * t;
    centre + Vec3::new(radius * a.sin(), height, radius * a.cos())
}

fn spinner_at(t: f64) -> (Transform, SpatialVector) {
    (
        Transform::new(PIVOT, Quat::from_rotation_y(SPIN * t)),
        SpatialVector::new(Vec3::ZERO, Vec3::Y * SPIN),
    )
}

fn config() -> TiledCameraConfig {
    let mut sun = CameraLight::directional(Vec3::new(-0.4, -0.85, -0.35), Vec3::splat(0.85));
    sun.cast_shadows = true;
    TiledCameraConfig {
        width: IMAGE.0,
        height: IMAGE.1,
        fov_y_radians: 40f32.to_radians(),
        channels: CameraChannels(
            CameraChannels::COLOR.0
                | CameraChannels::DEPTH.0
                | CameraChannels::SHAPE_INDEX.0
                | CameraChannels::MOTION.0
                | CameraChannels::BODY_INDEX.0,
        ),
        max_distance: RANGE,
        ambient: Vec3::splat(0.2),
        lights: CameraLights::new(&[sun]).expect("one light fits"),
        ..Default::default()
    }
}

fn shape_of(world: &RigidWorld, body: BodyHandle) -> Option<u32> {
    world
        .scene
        .colliders()
        .find(|(_, desc)| desc.parent == Some(body))
        .and_then(|(handle, _)| world.scene.collider_index(handle))
        .map(|s| s.index() as u32)
}

/// Colour of a body in the 3D view and in the pictures; none for the ground.
fn body_colour(world: &RigidWorld, body: BodyHandle) -> Option<Color32> {
    let index = world.scene.body_index(body)?.index();
    match world.scene.body(body)?.kind {
        BodyKind::Kinematic => Some(palette::AMBER),
        _ if index == 0 => None,
        _ => Some(palette::cycle(index)),
    }
}

/// Albedo of each model shape.
fn colours(world: &RigidWorld) -> Vec<Vec3> {
    let mut colours = vec![GROUND; world.scene.model().shape_geometry.len()];
    for (handle, desc) in world.scene.colliders() {
        let colour = desc.parent.and_then(|body| body_colour(world, body));
        if let (Some(c), Some(shape)) = (colour, world.scene.collider_index(handle)) {
            let [r, g, b, _] = c.to_array().map(f64::from);
            colours[shape.index()] = Vec3::new(r, g, b) / 255.0;
        }
    }
    colours
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.8)?;
    let post = rigid::fixed(&mut world, Transform::from_translation(Vec3::Y * 0.18))?;
    rigid::collider(
        &mut world,
        post,
        ColliderGeometry::Cylinder {
            half_height: 0.18,
            radius: 0.08,
        },
        0.5,
        0.0,
    )?;
    let (pose, velocity) = spinner_at(0.0);
    let spinner = world.scene.insert_body(BodyDesc {
        kind: BodyKind::Kinematic,
        params: molla_sim::BodyParams::new().with_pose(pose),
        ..Default::default()
    })?;
    rigid::collider(
        &mut world,
        spinner,
        ColliderGeometry::Cuboid {
            half_extents: PADDLE,
        },
        0.6,
        0.1,
    )?;
    world.scene.set_body_velocity(spinner, velocity)?;
    let cuboid = |h: Vec3| ColliderGeometry::Cuboid { half_extents: h };
    let crate_ = rigid::fixed(&mut world, Transform::from_translation(HIDDEN))?;
    rigid::collider(
        &mut world,
        crate_,
        cuboid(Vec3::splat(HIDDEN_HALF)),
        0.8,
        0.0,
    )?;
    let wall_at = Vec3::new(HIDDEN.x - WALL_HALF.x, WALL_HALF.y, WALL_Z);
    let wall = rigid::fixed(&mut world, Transform::from_translation(wall_at))?;
    rigid::collider(&mut world, wall, cuboid(WALL_HALF), 0.8, 0.0)?;
    let ball = |radius: f64| ColliderGeometry::Ball { radius };
    for (k, (at, geometry, mass)) in [
        (Vec3::new(-0.5, 1.6, 0.6), ball(0.22), 1.0),
        (Vec3::new(0.4, 2.3, -0.4), cuboid(Vec3::splat(0.2)), 1.5),
        (
            Vec3::new(-1.2, 2.0, -0.3),
            cuboid(Vec3::new(0.25, 0.15, 0.2)),
            1.2,
        ),
        (Vec3::new(0.2, 3.0, 0.9), ball(0.18), 0.8),
        (Vec3::new(-0.8, 3.6, 0.1), cuboid(Vec3::splat(0.16)), 0.9),
        (Vec3::new(0.6, 4.2, 0.3), ball(0.2), 0.9),
    ]
    .into_iter()
    .enumerate()
    {
        let inertia = match geometry {
            ColliderGeometry::Ball { radius } => rigid::ball_inertia(mass, radius),
            ColliderGeometry::Cuboid { half_extents } => rigid::box_inertia(mass, half_extents),
            _ => Vec3::splat(0.05 * mass),
        };
        let pose = Transform::new(at, Quat::from_rotation_y(0.7 * k as f64));
        let body = rigid::body(&mut world, pose, mass, inertia)?;
        rigid::collider(&mut world, body, geometry, 0.6, 0.2)?;
    }
    let engine = crate::harness::gpu::cached(Engine::new_gpu()?)?;
    let model = world.scene.model();
    let mut scene = SensorScene::from_model(&engine, model, Default::default())?;
    scene.set_shape_colors(&engine, &colours(&world))?;
    let ground = model
        .shape_geometry
        .iter()
        .position(|g| matches!(g, ShapeGeometry::Box { half_extents } if half_extents.x > 10.0));
    let labels = (0..model.shape_count as u32)
        .filter(|&s| Some(s as usize) != ground)
        .map(|shape_id| ShapeLabel {
            shape_id,
            class_id: shape_id,
        })
        .collect();
    let state = model.state()?;
    let mut camera = TiledCamera::new(&engine, config(), 2)?;
    camera.set_camera_look_at(FIXED as usize, FIXED_EYE, FIXED_TARGET, Vec3::Y)?;
    let hidden = shape_of(&world, crate_).expect("crate shape");
    let mut scene = Annotated {
        world,
        spinner,
        hidden,
        engine,
        scene,
        state,
        camera,
        labels,
        previous: None,
        boxes: Vec::new(),
        time: -1.0 / 30.0,
        panels: Vec::new(),
        stats: Stats::default(),
    };
    // The picture before the first one gives the first one its motion.
    scene.sense()?;
    scene.time = 0.0;
    scene.sense()?;
    Ok(Box::new(scene))
}

/// Whether the unit ray `o + t d`, `0 <= t <= max`, meets a box or sphere at `pose`.
fn meets(geometry: &ShapeGeometry, pose: &Transform, o: Vec3, d: Vec3, max: f64) -> Option<bool> {
    let (o, d) = (pose.inverse_transform_point(o), pose.rotation.inverse() * d);
    match *geometry {
        ShapeGeometry::Sphere { radius } => {
            let b = o.dot(d);
            let disc = b * b - (o.length_squared() - radius * radius);
            Some(disc >= 0.0 && -b + disc.sqrt() >= 0.0 && -b - disc.sqrt() <= max)
        }
        ShapeGeometry::Box { half_extents: h } => {
            let (mut lo, mut hi) = (0.0, max);
            for k in 0..3 {
                if d[k].abs() < 1e-12 {
                    if o[k].abs() > h[k] {
                        return Some(false);
                    }
                    continue;
                }
                let (a, b) = ((-h[k] - o[k]) / d[k], (h[k] - o[k]) / d[k]);
                lo = f64::max(lo, a.min(b));
                hi = f64::min(hi, a.max(b));
            }
            Some(lo <= hi)
        }
        _ => None,
    }
}

/// Inclusive bounds and count of the pixels of one camera where `inside` holds.
fn footprint(inside: impl Fn(u32, u32) -> bool) -> Option<PixelBox> {
    let mut found: Option<PixelBox> = None;
    for y in 0..IMAGE.1 {
        for x in 0..IMAGE.0 {
            if !inside(x, y) {
                continue;
            }
            let b = found.get_or_insert(PixelBox {
                x_min: x,
                y_min: y,
                x_max: x,
                y_max: y,
                pixels: 0,
            });
            b.x_min = b.x_min.min(x);
            b.y_min = b.y_min.min(y);
            b.x_max = b.x_max.max(x);
            b.y_max = b.y_max.max(y);
            b.pixels += 1;
        }
    }
    found
}

/// Middlebury-style flow colour: hue from the direction, saturation from the length.
fn flow(m: MotionVector) -> Color32 {
    if !m.is_defined() {
        return panel::EMPTY;
    }
    let s = (m.x.hypot(m.y) / FLOW_SCALE).min(1.0);
    let h = (m.y.atan2(m.x) / TAU).rem_euclid(1.0) * 6.0;
    let f = h - h.floor();
    let rgb = match h as u32 {
        0 => [1.0, f, 0.0],
        1 => [1.0 - f, 1.0, 0.0],
        2 => [0.0, 1.0, f],
        3 => [0.0, 1.0 - f, 1.0],
        4 => [f, 0.0, 1.0],
        _ => [1.0, 0.0, 1.0 - f],
    };
    let c = |v: f64| ((1.0 - s + s * v) * 255.0).round() as u8;
    Color32::from_rgb(c(rgb[0]), c(rgb[1]), c(rgb[2]))
}

/// Box outline over an image, solid or dashed.
fn outline(pixels: &mut [Color32], b: PixelBox, colour: Color32, dashed: bool) {
    let w = IMAGE.0 as usize;
    let mut put = |x: u32, y: u32| {
        if !dashed || ((x + y) / 4).is_multiple_of(2) {
            pixels[y as usize * w + x as usize] = colour;
        }
    };
    for x in b.x_min..=b.x_max {
        put(x, b.y_min);
        put(x, b.y_max);
    }
    for y in b.y_min..=b.y_max {
        put(b.x_min, y);
        put(b.x_max, y);
    }
}

impl Annotated {
    fn world_shape_pose(&self, shape: usize) -> Result<Transform> {
        let model = self.world.scene.model();
        let parent = model.shape_body.host()?[shape];
        let local = model.shape_transform.host()?[shape];
        Ok(match parent {
            b if b >= 0 => self.world.scene.state().body_q.host()?[b as usize].compose(&local),
            _ => local,
        })
    }

    /// Render both cameras and their boxes at the current state, then score them.
    fn sense(&mut self) -> Result<()> {
        let (device, queue) = (
            self.engine.device().expect("gpu engine"),
            self.engine.queue().expect("gpu engine"),
        );
        let bodies = self.world.scene.state().body_q.host()?.to_vec();
        self.state.body_q.host_mut()?.copy_from_slice(&bodies);
        self.state.upload_to_device(device, queue)?;
        self.camera.set_camera_look_at(
            ORBITING as usize,
            orbit_eye(self.time),
            ORBIT.0,
            Vec3::Y,
        )?;
        let poses = self.camera.poses_host()?.to_vec();
        let c = &mut self.camera;
        c.dispatch_scene(&self.engine, &self.scene, &self.state)?;
        let colour = c.download_color(&self.engine)?.to_vec();
        let depth = c.download_depth(&self.engine)?.to_vec();
        let shape = c.download_shape_index(&self.engine)?.to_vec();
        let motion = c.download_motion(&self.engine)?.to_vec();
        let body = c.download_body_index(&self.engine)?.to_vec();
        self.boxes = c.annotate_boxes(&self.engine, &self.scene, &self.state, &self.labels)?;
        self.score(&poses, &bodies, &depth, &shape, &motion, &body)?;
        self.previous = Some((poses, bodies));
        self.panels = self.draw_panels(&colour, &motion);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn score(
        &mut self,
        poses: &[Transform],
        bodies: &[Transform],
        depth: &[Real],
        shape: &[u32],
        motion: &[MotionVector],
        body: &[u32],
    ) -> Result<()> {
        let model = self.world.scene.model();
        let parents = model.shape_body.host()?.to_vec();
        let projection = self.camera.config().camera_model();
        let max = Real::from(RANGE);
        self.stats.frames += 1;
        for cam in [ORBITING, FIXED] {
            let pose = poses[cam as usize];
            for y in 0..IMAGE.1 {
                for x in 0..IMAGE.0 {
                    let i = self.camera.pixel_index(cam, x, y);
                    let s = shape[i];
                    if (s as usize) < model.shape_count {
                        let expected = match parents[s as usize] {
                            b if b >= 0 => b as u32,
                            _ => WORLD_BODY_ID,
                        };
                        self.stats.body_mismatches += usize::from(body[i] != expected);
                    }
                    let Some((cameras_then, bodies_then)) = &self.previous else {
                        continue;
                    };
                    if !motion[i].is_defined() || depth[i] <= 0.0 {
                        continue;
                    }
                    let (o, d) = projection.pixel_ray(x, y);
                    let p = pose.transform_point(o) + pose.rotation * d * depth[i];
                    let then = match body[i] {
                        WORLD_BODY_ID => p,
                        b => bodies_then[b as usize]
                            .transform_point(bodies[b as usize].inverse_transform_point(p)),
                    };
                    let (Some(now), Some(was)) = (
                        projection.project(pose.inverse_transform_point(p)),
                        projection
                            .project(cameras_then[cam as usize].inverse_transform_point(then)),
                    ) else {
                        continue;
                    };
                    let (ex, ey) = (was[0] - now[0], was[1] - now[1]);
                    let error = (motion[i].x - ex).hypot(motion[i].y - ey);
                    self.stats.motion_error = self.stats.motion_error.max(error);
                    self.stats.motion_pixels += 1;
                    let still = body[i] == WORLD_BODY_ID
                        || bodies_then[body[i] as usize] == bodies[body[i] as usize];
                    if cam == FIXED && still {
                        let m = motion[i].x.hypot(motion[i].y);
                        self.stats.still_motion = self.stats.still_motion.max(m);
                    }
                }
            }
            for label in &self.labels {
                let Some(found) = self
                    .boxes
                    .iter()
                    .find(|b| b.camera == cam && b.shape_id == label.shape_id)
                else {
                    self.stats.tight_mismatches += 1;
                    continue;
                };
                let tight =
                    footprint(|x, y| shape[self.camera.pixel_index(cam, x, y)] == label.shape_id);
                self.stats.tight_mismatches += usize::from(tight != found.tight);
                let s = label.shape_id as usize;
                let geometry = &model.shape_geometry[s];
                if !matches!(
                    geometry,
                    ShapeGeometry::Box { .. } | ShapeGeometry::Sphere { .. }
                ) {
                    continue;
                }
                let shape_pose = self.world_shape_pose(s)?;
                let ray = |x, y| {
                    let (o, d) = projection.pixel_ray(x, y);
                    (pose.transform_point(o), pose.rotation * d)
                };
                let loose = footprint(|x, y| {
                    let (o, d) = ray(x, y);
                    meets(geometry, &shape_pose, o, d, max) == Some(true)
                });
                let count = |b: Option<PixelBox>| u64::from(b.map_or(0, |b| b.pixels));
                self.stats.loose_pixels += count(loose);
                self.stats.loose_difference += count(loose).abs_diff(count(found.loose));
            }
        }
        if let Some(ratio) = self
            .boxes
            .iter()
            .find(|b| b.camera == FIXED && b.shape_id == self.hidden)
            .and_then(ShapeBoxes::occlusion_ratio)
        {
            self.stats.hidden_ratio = ratio;
            self.stats.hidden_error = self.stats.hidden_error.max((ratio - 0.5).abs());
        } else {
            self.stats.hidden_error = 1.0;
        }
        Ok(())
    }

    /// Picture of the orbiting camera with its boxes, and the motion in it.
    fn draw_panels(&self, colour: &[u32], motion: &[MotionVector]) -> Vec<Panel> {
        let (w, h) = (IMAGE.0 as usize, IMAGE.1 as usize);
        let start = ORBITING as usize * w * h;
        let range = start..start + w * h;
        let mut rgb: Vec<Color32> = colour[range.clone()]
            .iter()
            .map(|&c| Color32::from_rgb(c as u8, (c >> 8) as u8, (c >> 16) as u8))
            .collect();
        for b in self.boxes.iter().filter(|b| b.camera == ORBITING) {
            if let Some(loose) = b.loose {
                outline(&mut rgb, loose, palette::GRAPHITE, true);
            }
            if let Some(tight) = b.tight {
                outline(&mut rgb, tight, panel::label(b.shape_id), false);
            }
        }
        vec![
            Panel::new("what the orbiting camera sees, with boxes", w, h, rgb),
            Panel::new(
                "motion in its picture: the colour gives the direction",
                w,
                h,
                motion[range].iter().map(|&m| flow(m)).collect(),
            ),
        ]
    }
}

impl Scene for Annotated {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.time += h;
            let (pose, velocity) = spinner_at(self.time);
            self.world.scene.set_body_pose(self.spinner, pose)?;
            self.world.scene.set_body_velocity(self.spinner, velocity)?;
            self.world.step(h)?;
        }
        self.sense()
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        rigid::draw_colliders(&self.world, canvas, |body| body_colour(&self.world, body));
        canvas.focus = Some(Vec3::new(0.8, 2.2 - 1.6 * passing(self.time / 2.5), -0.6));
        for b in self.boxes.iter().filter(|b| b.camera == ORBITING) {
            let Some(box3d) = b.box3d else { continue };
            let c = box3d.corners();
            for i in 0..8 {
                for bit in [1, 2, 4] {
                    if i & bit == 0 {
                        canvas.polyline(&[c[i], c[i | bit]], 0.008, panel::label(b.shape_id));
                    }
                }
            }
        }
        canvas.ball(orbit_eye(self.time), 0.12, palette::AMBER);
        canvas.ball(FIXED_EYE, 0.12, palette::TEAL);
        for p in &self.panels {
            canvas.panel(p.clone());
        }
        let s = &self.stats;
        canvas.text("solid box: what shows, dashed box: the whole object");
        canvas.text(format!(
            "for a second, fixed camera the wall hides {:.1} % of the crate",
            100.0 * s.hidden_ratio
        ));
        canvas.text("lower picture: moving things stand out from the yard");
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
        let s = &self.stats;
        vec![
            Check::at_most(
                "motion vector error against the reprojected hit point",
                s.motion_error,
                1e-2,
                "px",
            ),
            Check::at_least("motion vectors checked", s.motion_pixels as f64, 1e5, ""),
            Check::at_most(
                "motion of unmoved surfaces in the fixed camera",
                s.still_motion,
                1e-4,
                "px",
            ),
            Check::at_most(
                "body ids that differ from the hit shape's body",
                s.body_mismatches as f64,
                0.0,
                "",
            ),
            Check::at_most(
                "tight boxes that differ from the segmentation channel",
                s.tight_mismatches as f64,
                0.0,
                "",
            ),
            Check::at_most(
                "loose box pixels that differ from a host ray test",
                s.loose_difference as f64 / s.loose_pixels.max(1) as f64,
                2e-3,
                "",
            ),
            Check::at_most(
                "hidden crate occlusion off one half",
                s.hidden_error,
                5e-3,
                "",
            ),
        ]
    }
}
