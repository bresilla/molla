use super::backdrop;
use super::sensor_rover::loop_pose;
use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand};
use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_granular::{Emitter, GranularConfig, GranularMaterial, GranularWorld};
use molla_sensors::{
    Lidar, LidarScan, ParticleCloud, ScanMetadata, ScanMotion, SensorScene, SensorSceneOptions,
    TiledCamera, TiledCameraConfig,
};
use molla_sim::{
    Contacts, Control, INVALID_VERT, Model, ModelBuilder, SoftSurface, SoftSurfaceKind, State,
    TetMaterial,
};
use molla_solvers::{Solver, VbdSolver};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "sensor_field",
    about: "A rover's camera and laser scanner watch jelly, cloth and pouring sand move.",
    look_for: "the three camera pictures show the jelly wobbling, the cloth settling over the crate and the sand heap growing; the rings of the laser scanner bend over all three, and in the third picture each object keeps one colour of its own.",
    view: View::Orbit {
        start: camera([0.0, 0.2, 0.0], 8.5, 0.6, 0.5),
        rate: 0.03,
    },
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const LOOP: (f64, f64) = (2.9, 2.2);
const LAP: f64 = 16.0;
const ROVER_HALF: Vec3 = Vec3::new(0.4, 0.14, 0.26);
const WHEEL: f64 = 0.11;
const MAST: f64 = 0.4;
const IMAGE: (u32, u32) = (160, 160);
/// Side of the picture of laser hits (pixels).
const PLAN: usize = 240;
const COLUMNS: u32 = 450;
/// Field of view of the camera, both ways (rad).
const FOV: f64 = 56.0 * std::f64::consts::PI / 180.0;
const RANGE: f64 = 12.0;
const PLOT: f64 = 6.0;
const DT: f64 = 1.0 / 240.0;

const NODES: u32 = 5;
const SIDE: f64 = 0.4;
const JELLY_AT: Vec3 = Vec3::new(-1.0, 0.85, -0.3);
const CRATE_AT: Vec3 = Vec3::new(1.0, 0.25, -0.5);
const CRATE_HALF: Vec3 = Vec3::new(0.3, 0.25, 0.25);
const CLOTH_NODES: u32 = 20;
/// Distance (m) at which the cloth nodes touch; with the short edges between them it keeps the
/// flat triangles off the sharp crate edge.
const CLOTH_RADIUS: f64 = 0.03;
const CLOTH_MASS: f64 = 9.8;
const CLOTH_SIZE: f64 = 1.2;
const TARGET: Vec3 = Vec3::new(0.0, 0.3, -0.1);
const CHANNELS: u32 = 32;
const SAND_AT: Vec3 = Vec3::new(0.2, 0.0, 0.8);
const SAND_CELL: f32 = 0.016;
const STATICS: [(Vec3, Vec3); 3] = [
    (CRATE_AT, CRATE_HALF),
    (Vec3::new(0.0, 0.12, -1.55), Vec3::new(0.9, 0.12, 0.08)),
    (Vec3::new(-2.0, 0.55, 1.0), Vec3::new(0.12, 0.55, 0.12)),
];
/// Colours of the statics, in the drawn scene and in the simulated camera.
const STATIC_COLOURS: [Color32; 3] = [palette::VIOLET, palette::SKY, palette::ROSE];

/// One VBD model stepped in isolation; its particles are a contiguous range of the
/// sensor model's particles.
struct Soft {
    model: Model,
    state: State,
    next: State,
    control: Control,
    solver: VbdSolver,
}

impl Soft {
    fn new(model: Model, solver: VbdSolver) -> Result<Self> {
        Ok(Self {
            state: model.state()?,
            next: model.state()?,
            control: model.control(),
            model,
            solver,
        })
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let contacts = Contacts::with_capacity(0);
        for _ in 0..(dt / DT).round() as usize {
            Solver::step(
                &mut self.solver,
                &self.model,
                &self.state,
                &self.control,
                &contacts,
                DT,
                &mut self.next,
            )?;
            std::mem::swap(&mut self.state, &mut self.next);
        }
        Ok(())
    }

    fn points(&self) -> Result<&[Vec3]> {
        Ok(self.state.particle_q.host()?)
    }
}

/// Shape ids of the deformable layer and the sand cloud.
#[derive(Clone, Copy)]
struct Ids {
    jelly: u32,
    cloth: u32,
    sand: u32,
}

struct Sensors {
    engine: Engine,
    scene: SensorScene,
    state: State,
    camera: TiledCamera,
    lidar: Lidar,
    ids: Ids,
    surfaces: Vec<(u32, Vec<[usize; 3]>)>,
}

/// Return counts and worst residuals of one LiDAR frame or of the whole run.
#[derive(Default, Clone, Copy)]
struct Returns {
    jelly: usize,
    cloth: usize,
    sand: usize,
    ground: usize,
}

struct Field {
    jelly: Soft,
    cloth: Soft,
    sand: Sand,
    sensors: Sensors,
    time: f64,
    panels: Vec<Panel>,
    points: Vec<(Vec3, f64)>,
    frame: Returns,
    total: Returns,
    pixels: Returns,
    ground_error: f64,
    surface_error: f64,
    /// Jelly and cloth returns outside every triangle prism, on a shared edge or corner, and
    /// their largest distance from the surface.
    edge_returns: [usize; 2],
    edge_error: [f64; 2],
    grain_error: f64,
    cloth_penetration: f64,
    /// Deepest point of a cloth triangle inside the crate, negative while all stay outside.
    cloth_cut: f64,
    cloth_drift: f64,
}

fn index(i: u32, j: u32, k: u32) -> u32 {
    (k * NODES + j) * NODES + i
}

/// Neo-Hookean jelly cube of `NODES`^3 particles, tilted and dropped at `JELLY_AT`.
fn add_jelly(b: &mut ModelBuilder) -> Result<()> {
    let dx = SIDE / f64::from(NODES - 1);
    let mass = 1000.0 * SIDE.powi(3) / f64::from(NODES.pow(3));
    let tilt = Quat::from_rotation_z(0.3) * Quat::from_rotation_x(0.2);
    let first = (0..NODES.pow(3))
        .map(|n| {
            let (i, j, k) = (n % NODES, (n / NODES) % NODES, n / (NODES * NODES));
            let local =
                Vec3::new(f64::from(i), f64::from(j), f64::from(k)) * dx - Vec3::splat(SIDE * 0.5);
            b.add_particle(JELLY_AT + tilt * local, mass, 0.01, WorldId(0))
        })
        .min()
        .expect("jelly nodes");
    let mut tets = Vec::new();
    for k in 0..NODES - 1 {
        for j in 0..NODES - 1 {
            for i in 0..NODES - 1 {
                let c = [
                    index(i, j, k),
                    index(i + 1, j, k),
                    index(i, j + 1, k),
                    index(i + 1, j + 1, k),
                    index(i, j, k + 1),
                    index(i + 1, j, k + 1),
                    index(i, j + 1, k + 1),
                    index(i + 1, j + 1, k + 1),
                ]
                .map(|v| v + first);
                for t in [
                    [0, 1, 3, 7],
                    [0, 3, 2, 7],
                    [0, 2, 6, 7],
                    [0, 6, 4, 7],
                    [0, 4, 5, 7],
                    [0, 5, 1, 7],
                ] {
                    tets.push(t.map(|v| c[v]));
                }
            }
        }
    }
    let materials = [TetMaterial::neo_hookean(3.0e4, 0.49)?];
    b.add_tet_mesh_per_material(&tets, &materials, &vec![0; tets.len()], None)?;
    Ok(())
}

/// Square cloth just above the crate top, held on it by contact friction.
fn add_cloth(b: &mut ModelBuilder) {
    let corner = Vec3::new(
        CRATE_AT.x - CLOTH_SIZE * 0.5,
        CRATE_AT.y + CRATE_HALF.y + 0.05,
        CRATE_AT.z - CLOTH_SIZE * 0.5,
    );
    b.add_cloth_grid(
        corner,
        Vec3::X * CLOTH_SIZE,
        Vec3::Z * CLOTH_SIZE,
        CLOTH_NODES,
        CLOTH_NODES,
        CLOTH_MASS / f64::from(CLOTH_NODES * CLOTH_NODES),
        CLOTH_RADIUS,
        5.0e-6,
        0.1,
        WorldId(0),
    );
}

fn add_ground(b: &mut ModelBuilder, statics: &[(Vec3, Vec3)]) -> Result<()> {
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)?;
    for &(at, half) in statics {
        b.add_shape_box(BodyId::NONE, half, Transform::from_translation(at))?;
    }
    Ok(())
}

/// The cloth above the crate and the ground, with its solver.
fn cloth() -> Result<Soft> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.45);
    add_cloth(&mut b);
    add_ground(&mut b, &STATICS[..1])?;
    Soft::new(
        b.build()?,
        VbdSolver::new_cpu()
            .with_iterations(12)
            .with_contact_stiffness(6.0e4),
    )
}

fn sand(engine: &Engine) -> Result<Sand> {
    let s = SAND_AT.as_vec3().to_array();
    let mut config = GranularConfig::new(
        [s[0] - 0.4, 0.0, s[2] - 0.4],
        [s[0] + 0.4, 0.55, s[2] + 0.4],
    );
    config.cell_size = SAND_CELL;
    config.wall_friction = 2.0;
    config.floor_friction = 2.0;
    config.max_particles = 1 << 16;
    let mut world = GranularWorld::new(engine, config, GranularMaterial::dry_sand())?;
    world.add_emitter(Emitter {
        jitter: 1.0,
        ..Emitter::new([s[0], 0.5, s[2]], [0.0, -1.0, 0.0], 0.035, 0.6)
    });
    Ok(Sand {
        world,
        grains: Vec::new(),
    })
}

fn linear(c: Color32) -> Vec3 {
    Vec3::new(f64::from(c.r()), f64::from(c.g()), f64::from(c.b())) / 255.0
}

fn jelly_colour() -> Color32 {
    palette::mix(palette::LIME, palette::TEAL, 0.35)
}

/// Corner indices of the triangles of one soft surface.
fn triangles(model: &Model, surface: &SoftSurface) -> Vec<[usize; 3]> {
    model.soft_surface_tris[surface.tri_offset as usize..][..surface.tri_count as usize]
        .iter()
        .filter(|t| !t.contains(&INVALID_VERT))
        .map(|t| t.map(|v| v as usize))
        .collect()
}

fn sensors(engine: Engine) -> Result<Sensors> {
    let mut b = ModelBuilder::new();
    add_jelly(&mut b)?;
    add_cloth(&mut b);
    add_ground(&mut b, &STATICS)?;
    let model = b.build()?;
    let options = SensorSceneOptions {
        particle_clouds: 1,
        ..Default::default()
    };
    let mut scene = SensorScene::from_model(&engine, &model, options)?;
    let shapes = scene
        .deformable_shapes()
        .ok_or("sensor field: no deformable layer")?;
    let surface = |kind| {
        model
            .soft_surfaces
            .iter()
            .position(|s| s.kind == kind)
            .map(|k| shapes.first_surface + k as u32)
            .ok_or("sensor field: missing soft surface")
    };
    let ids = Ids {
        jelly: surface(SoftSurfaceKind::TetMesh)?,
        cloth: surface(SoftSurfaceKind::Cloth)?,
        sand: scene
            .particle_cloud_shape(0)
            .ok_or("sensor field: no cloud slot")?,
    };
    let mut colours = vec![linear(palette::STEEL); scene.shape_id_count()];
    colours[0] = linear(backdrop::FLOOR);
    for (slot, colour) in colours[1..].iter_mut().zip(STATIC_COLOURS) {
        *slot = linear(colour);
    }
    colours[ids.jelly as usize] = linear(jelly_colour());
    colours[ids.cloth as usize] = linear(palette::CORAL);
    colours[ids.sand as usize] = linear(LAYERS[0]);
    scene.set_shape_colors(&engine, &colours)?;
    let surfaces = model
        .soft_surfaces
        .iter()
        .enumerate()
        .map(|(k, s)| (shapes.first_surface + k as u32, triangles(&model, s)))
        .collect();
    let state = model.state()?;
    let config = TiledCameraConfig {
        width: IMAGE.0,
        height: IMAGE.1,
        fov_y_radians: FOV as f32,
        max_distance: 40.0,
        ambient: backdrop::AMBIENT,
        lights: backdrop::sun(Vec3::new(-0.4, -0.8, -0.45)),
        ..Default::default()
    };
    let camera = TiledCamera::new(&engine, config, 1)?;
    let lidar = Lidar::new(&engine, CHANNELS * COLUMNS)?;
    Ok(Sensors {
        engine,
        scene,
        state,
        camera,
        lidar,
        ids,
        surfaces,
    })
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.1);
    add_jelly(&mut b)?;
    add_ground(&mut b, &[])?;
    let jelly = Soft::new(
        b.build()?,
        VbdSolver::new_cpu()
            .with_iterations(12)
            .with_contact_stiffness(1.0e6),
    )?;
    let cloth = cloth()?;
    let engine = crate::harness::gpu::cached(molla_granular::engine()?)?;
    let sand = sand(&engine)?;
    let sensors = sensors(engine)?;
    let mut field = Field {
        jelly,
        cloth,
        sand,
        sensors,
        time: 0.0,
        panels: Vec::new(),
        points: Vec::new(),
        frame: Returns::default(),
        total: Returns::default(),
        pixels: Returns::default(),
        ground_error: 0.0,
        surface_error: 0.0,
        edge_returns: [0; 2],
        edge_error: [0.0; 2],
        grain_error: 0.0,
        cloth_penetration: 0.0,
        cloth_cut: f64::NEG_INFINITY,
        cloth_drift: 0.0,
    };
    field.sense()?;
    Ok(Box::new(field))
}

/// Distance from `p` to the closest point of triangle `abc`.
fn off_triangle(p: Vec3, [a, b, c]: [Vec3; 3]) -> f64 {
    molla_geometry::closest_point_on_triangle(p, a, b, c)
        .0
        .sqrt()
}

/// Whether `p` projects inside triangle `abc` along its normal.
fn in_prism(p: Vec3, [a, b, c]: [Vec3; 3]) -> bool {
    let n = (b - a).cross(c - a);
    let area = n.length_squared();
    let q = p - n * ((p - a).dot(n) / area);
    area > 0.0
        && [(a, b), (b, c), (c, a)]
            .iter()
            .all(|&(u, v)| (v - u).cross(q - u).dot(n) >= -1e-9 * area)
}

/// Signed distance from `p` to the crate box.
fn crate_distance(p: Vec3) -> f64 {
    let local = p - CRATE_AT;
    let q = Vec3::new(local.x.abs(), local.y.abs(), local.z.abs()) - CRATE_HALF;
    let outside = Vec3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0));
    outside.length() + q.x.max(q.y.max(q.z)).min(0.0)
}

/// Deepest point (m) of triangle `abc` inside the crate, negative when it stays outside. The depth
/// is concave over the triangle, so a nested ternary search finds its maximum.
fn cut_depth([a, b, c]: [Vec3; 3]) -> f64 {
    let centre = (a + b + c) / 3.0;
    let reach = [a, b, c].map(|p| (p - centre).length());
    let depth = -crate_distance(centre);
    if depth + reach.into_iter().fold(0.0, f64::max) < 0.0 {
        return depth;
    }
    let peak = |f: &dyn Fn(f64) -> f64| {
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..32 {
            let (u, v) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
            if f(u) < f(v) { lo = u } else { hi = v }
        }
        f(0.5 * (lo + hi)).max(f(0.0)).max(f(1.0))
    };
    peak(&|s| {
        let (p, q) = (a.lerp(b, s), a.lerp(c, s));
        peak(&|t| -crate_distance(p.lerp(q, t)))
    })
}

impl Field {
    fn pose(&self) -> Transform {
        loop_pose(self.time, LOOP, LAP, WHEEL + ROVER_HALF.y).0
    }

    /// Sensor particles: jelly nodes, then cloth nodes, in sensor-model order.
    fn particles(&self) -> Result<Vec<Vec3>> {
        let mut q = self.jelly.points()?.to_vec();
        q.extend_from_slice(self.cloth.points()?);
        Ok(q)
    }

    /// Render the camera and cast the LiDAR against the live jelly, cloth and sand.
    fn sense(&mut self) -> Result<()> {
        let (pose, velocity) = loop_pose(self.time, LOOP, LAP, WHEEL + ROVER_HALF.y);
        let particles = self.particles()?;
        let radius = 0.5 * self.sand.world.config().particle_spacing();
        let s = &mut self.sensors;
        let (device, queue) = (
            s.engine.device().expect("gpu engine"),
            s.engine.queue().expect("gpu engine"),
        );
        s.state.particle_q.host_mut()?.copy_from_slice(&particles);
        s.state.upload_to_device(device, queue)?;
        s.scene.set_particle_cloud(
            0,
            Some(ParticleCloud {
                positions: self.sand.world.position_buffer().clone(),
                count: self.sand.world.particle_count(),
                radius,
                world: -1,
            }),
        )?;
        let forward = pose.rotation * Vec3::X;
        let eye = pose.position + forward * (ROVER_HALF.x + 0.05) + Vec3::Y * 0.3;
        s.camera.set_camera_look_at(0, eye, TARGET, Vec3::Y)?;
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
        let count = |id: u32| ids.iter().filter(|&&i| i == id).count();
        let i = s.ids;
        self.pixels.jelly = self.pixels.jelly.max(count(i.jelly));
        self.pixels.cloth = self.pixels.cloth.max(count(i.cloth));
        self.pixels.sand = self.pixels.sand.max(count(i.sand));

        let lidar_origin = pose.position + Vec3::Y * (ROVER_HALF.y + MAST);
        let mut meta = ScanMetadata::spinning(
            lidar_origin,
            forward,
            Vec3::Y,
            CHANNELS,
            COLUMNS,
            (-25f64.to_radians(), 10f64.to_radians()),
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
        self.frame = Returns::default();
        let mut grains_checked = 0;
        for pulse in 0..out.pulse_count() {
            let Some(hit) = out.first_hit(pulse) else {
                continue;
            };
            self.points.push((hit.point, hit.t));
            let Some(id) = hit.shape_id else { continue };
            if id == 0 {
                self.frame.ground += 1;
                self.ground_error = self.ground_error.max(hit.point.y.abs());
            } else if id == i.sand {
                self.frame.sand += 1;
                if grains_checked < 24 {
                    grains_checked += 1;
                    let p = hit.point;
                    let nearest = self
                        .sand
                        .grains
                        .iter()
                        .map(|g| {
                            let g = Vec3::new(
                                f64::from(g.position[0]),
                                f64::from(g.position[1]),
                                f64::from(g.position[2]),
                            );
                            (p - g).length()
                        })
                        .fold(f64::INFINITY, f64::min);
                    self.grain_error = self.grain_error.max((nearest - f64::from(radius)).abs());
                }
            } else if let Some((_, tris)) = s.surfaces.iter().find(|(k, _)| *k == id) {
                if id == i.jelly {
                    self.frame.jelly += 1;
                } else {
                    self.frame.cloth += 1;
                }
                let corners = |t: &[usize; 3]| t.map(|v| particles[v]);
                let off = tris
                    .iter()
                    .map(|t| off_triangle(hit.point, corners(t)))
                    .fold(f64::INFINITY, f64::min);
                self.surface_error = self.surface_error.max(off);
                if !tris.iter().any(|t| in_prism(hit.point, corners(t))) {
                    let k = usize::from(id != i.jelly);
                    self.edge_returns[k] += 1;
                    self.edge_error[k] = self.edge_error[k].max(off);
                }
            }
        }
        self.total.jelly += self.frame.jelly;
        self.total.cloth += self.frame.cloth;
        self.total.sand += self.frame.sand;
        self.total.ground += self.frame.ground;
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
                (0.0, 8.0),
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

impl Scene for Field {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.jelly.step(dt)?;
        self.cloth.step(dt)?;
        self.sand.step(dt)?;
        self.time += dt;
        let points = self.cloth.points()?;
        for p in points {
            self.cloth_penetration = self.cloth_penetration.max(-crate_distance(*p));
        }
        for t in triangles(&self.cloth.model, &self.cloth.model.soft_surfaces[0]) {
            self.cloth_cut = self.cloth_cut.max(cut_depth(t.map(|v| points[v])));
        }
        let centre = points.iter().copied().sum::<Vec3>() / points.len().max(1) as f64;
        let offset = Vec3::new(centre.x - CRATE_AT.x, 0.0, centre.z - CRATE_AT.z);
        self.cloth_drift = self.cloth_drift.max(offset.length());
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
        for (&(at, half), colour) in STATICS.iter().zip(STATIC_COLOURS) {
            canvas.cuboid(Transform::from_translation(at), half, colour);
        }
        if let Ok(points) = self.particles() {
            for (id, tris) in &self.sensors.surfaces {
                let colour = if *id == self.sensors.ids.jelly {
                    jelly_colour()
                } else {
                    palette::CORAL
                };
                canvas.surface(&points, tris, colour);
            }
        }
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &LAYERS,
                hidden: &[[1, 0]],
                ..Default::default()
            },
        );
        let pose = self.pose();
        canvas.cuboid(pose, ROVER_HALF, palette::AMBER);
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
        let stride = self.points.len().div_ceil(1000).max(1);
        for (p, t) in self.points.iter().step_by(stride) {
            canvas.dot(*p, 0.02, panel::nearness(t / RANGE));
        }
        for p in &self.panels {
            canvas.panel(p.clone());
        }
        let f = self.frame;
        for (name, points) in [
            ("jelly", f.jelly),
            ("cloth", f.cloth),
            ("sand", f.sand),
            ("floor", f.ground),
        ] {
            canvas.text(format!("points on {name:5}  {points:5}"));
        }
    }

    fn sample(&self) -> Result<Sample> {
        let points = self.particles()?;
        let finite = points.iter().all(|p| p.is_finite()) && self.sand.finite();
        let lowest = points
            .iter()
            .map(|p| p.y)
            .chain(self.sand.lowest())
            .fold(f64::INFINITY, f64::min);
        Ok(Sample {
            finite,
            energy: None,
            clearance: Some(lowest),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let t = self.total;
        let p = self.pixels;
        vec![
            Check::at_least("lidar returns on the jelly", t.jelly as f64, 500.0, ""),
            Check::at_least("lidar returns on the cloth", t.cloth as f64, 500.0, ""),
            Check::at_least("lidar returns on the sand", t.sand as f64, 500.0, ""),
            Check::at_least(
                "camera pixels on jelly, cloth and sand (least)",
                p.jelly.min(p.cloth).min(p.sand) as f64,
                300.0,
                "",
            ),
            Check::at_most(
                "lidar jelly and cloth returns off their surface",
                self.surface_error,
                1e-4,
                "m",
            ),
            Check::at_most(
                format!(
                    "lidar jelly returns on triangle edges ({}) off their surface",
                    self.edge_returns[0]
                ),
                self.edge_error[0],
                1e-4,
                "m",
            ),
            Check::at_most(
                format!(
                    "lidar cloth returns on triangle edges ({}) off their surface",
                    self.edge_returns[1]
                ),
                self.edge_error[1],
                1e-4,
                "m",
            ),
            Check::at_most(
                "lidar sand returns off a grain surface",
                self.grain_error,
                1e-4,
                "m",
            ),
            Check::at_most(
                "lidar ground returns off the plane",
                self.ground_error,
                1e-3,
                "m",
            ),
            Check::at_most(
                "cloth penetration into the crate",
                self.cloth_penetration,
                0.02,
                "m",
            ),
            Check::at_most(
                "deepest point of the crate inside the cloth",
                self.cloth_cut,
                0.0,
                "m",
            ),
            Check::at_most(
                "cloth centre drift off the crate",
                self.cloth_drift,
                0.05,
                "m",
            ),
            Check::at_least(
                "sand grains poured",
                self.sand.grains.len() as f64,
                10000.0,
                "",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_triangle_bent_over_the_crate_edge_is_cut_between_its_corners() {
        let edge = CRATE_AT + Vec3::new(0.0, CRATE_HALF.y, CRATE_HALF.z);
        let gap = 0.01;
        let on_top = edge + Vec3::new(0.0, gap, -0.05);
        let beside = edge + Vec3::new(0.0, -0.05, gap);
        let depth = cut_depth([on_top, beside, beside + Vec3::X * 0.05]);
        assert!((depth - 0.5 * (0.05 - gap)).abs() < 1e-6, "{depth}");
        assert!([on_top, beside].iter().all(|p| crate_distance(*p) > 0.0));
        let above = [on_top, on_top + Vec3::X * 0.05, on_top - Vec3::Z * 0.05];
        assert!((cut_depth(above) + gap).abs() < 1e-6);
    }

    #[test]
    fn the_falling_cloth_stays_outside_the_crate() {
        let mut cloth = cloth().unwrap();
        let tris = triangles(&cloth.model, &cloth.model.soft_surfaces[0]);
        for _ in 0..45 {
            cloth.step(1.0 / 30.0).unwrap();
            let q = cloth.points().unwrap();
            let depth = tris.iter().map(|t| cut_depth(t.map(|v| q[v])));
            assert!(depth.fold(f64::MIN, f64::max) <= 0.0);
        }
    }
}
