use crate::harness::prelude::*;
use molla_compute::Engine;
use molla_sensors::{
    Lidar, LidarBatchLimits, LidarReflectivity, LidarScan, OusterModel, Scan, ScanMetadata,
    SensorScene,
};
use molla_sim::State;
use molla_sim::runtime::BodyKind;
use std::collections::{HashSet, VecDeque};

pub const SPEC: Spec = Spec {
    name: "lidar_presets",
    about: "Six datasheet LiDAR presets scan one closed hall from the same mast: Ouster OS0, OS1 and OS2, Velodyne HDL-64E and VLS-128, and a Livox Mid-40 rosette.",
    look_for: "each spinning panel is that sensor's range image over azimuth and elevation, so its beam rows show the layout: even Ouster rows over 90, 45 and 22.5 degrees, the HDL-64E's tight upper block above its wider lower block, the VLS-128's dense band near the horizon; the Mid-40 traces a new rosette every frame and its one-second panel fills in; the 3D cloud cycles through the presets coloured by return intensity, so walls of different reflectivity read brighter or darker.",
    view: View::Orbit {
        start: camera([0.0, 1.2, 0.0], 18.0, 0.5, 0.65),
        rate: 0.03,
    },
    seconds: 12.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const SUBSTEPS: usize = 8;
/// Half length, height and half width of the hall's inside (m).
const HALL: Vec3 = Vec3::new(7.0, 4.0, 5.0);
const WALL: f64 = 0.1;
const MOUNT: Vec3 = Vec3::new(0.0, 1.5, 0.0);
const RATE: f64 = 10.0;
const FRAME: f64 = 1.0 / RATE;
/// Reflectivity of the floor, the +x, -x, +z and -z walls and the ceiling.
const REFLECTIVITY: [f32; 6] = [0.15, 0.85, 0.45, 0.3, 0.6, 0.25];
const ATTENUATION: f64 = 0.004;
const PANEL: (usize, usize) = (360, 110);
const ROSETTE_PANEL: usize = 150;
const ROSETTE_FOV: f64 = 38.4;
/// Angular rounding of a unit direction read back as f32, eight f32 epsilons (deg).
const CONE_TOLERANCE: f64 = 8.0 * f32::EPSILON as f64 * (180.0 / std::f64::consts::PI);
const ACCUMULATE: usize = 10;
/// Cell of the rosette coverage grid (deg).
const CELL: f64 = 0.25;
const COLOUR_RANGE: f64 = 10.0;
const CYCLE: f64 = 2.0;
const POINTS_DRAWN: usize = 5000;

/// Name, channels, columns per turn and top and bottom beam elevation (deg) of a datasheet.
struct Sheet {
    name: &'static str,
    channels: u32,
    columns: u32,
    elevation: (f64, f64),
}

const SPINNING: [Sheet; 5] = [
    Sheet {
        name: "Ouster OS0-32, 1024 x 10 Hz",
        channels: 32,
        columns: 1024,
        elevation: (45.0, -45.0),
    },
    Sheet {
        name: "Ouster OS1-64, 1024 x 10 Hz",
        channels: 64,
        columns: 1024,
        elevation: (22.5, -22.5),
    },
    Sheet {
        name: "Ouster OS2-32, 2048 x 10 Hz",
        channels: 32,
        columns: 2048,
        elevation: (11.25, -11.25),
    },
    Sheet {
        name: "Velodyne HDL-64E S2, 10 Hz",
        channels: 64,
        columns: 2083,
        elevation: (2.0, -24.8),
    },
    Sheet {
        name: "Velodyne VLS-128, 10 Hz",
        channels: 128,
        columns: 1876,
        elevation: (15.0, -25.0),
    },
];

fn spinning(k: usize) -> Result<ScanMetadata> {
    let ouster = |model, channels, columns| {
        ScanMetadata::ouster(model, channels, columns, RATE, MOUNT, Vec3::X, Vec3::Y)
    };
    Ok(match k {
        0 => ouster(OusterModel::Os0, 32, 1024)?,
        1 => ouster(OusterModel::Os1, 64, 1024)?,
        2 => ouster(OusterModel::Os2, 32, 2048)?,
        3 => ScanMetadata::hdl64e(MOUNT, Vec3::X, Vec3::Y, RATE)?,
        _ => ScanMetadata::vls128(MOUNT, Vec3::X, Vec3::Y, RATE)?,
    })
}

/// Azimuth clockwise from forward seen from up, and elevation, of a sensor direction (deg).
fn bearing(d: Vec3) -> (f64, f64) {
    let d = d.normalize();
    (
        d.z.atan2(d.x).to_degrees(),
        d.y.clamp(-1.0, 1.0).asin().to_degrees(),
    )
}

#[derive(Default)]
struct Stats {
    scans: usize,
    wall_returns: usize,
    wall_error: f64,
    intensity_error: f64,
    misses: usize,
    layout_mismatches: usize,
    cone_angle: f64,
    coverage: Option<f64>,
}

struct Presets {
    world: RigidWorld,
    room: Vec<BodyHandle>,
    engine: Engine,
    scene: SensorScene,
    state: State,
    lidar: Lidar,
    /// Axis, inner-face coordinate and reflectivity of each room shape id.
    planes: Vec<Option<(usize, f64, f64)>>,
    time: f64,
    next_scan: f64,
    returns: Vec<usize>,
    clouds: Vec<Vec<(Vec3, f64)>>,
    rosettes: VecDeque<Vec<(f64, f64)>>,
    panels: Vec<Panel>,
    stats: Stats,
}

fn shape_of(world: &RigidWorld, body: BodyHandle) -> Option<usize> {
    world
        .scene
        .colliders()
        .find(|(_, desc)| desc.parent == Some(body))
        .and_then(|(handle, _)| world.scene.collider_index(handle))
        .map(|s| s.index())
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.8)?;
    let cuboid = |h: Vec3| ColliderGeometry::Cuboid { half_extents: h };
    let (x, y, z) = (HALL.x + WALL, 0.5 * HALL.y, HALL.z + WALL);
    let span = |a: f64| a + 2.0 * WALL;
    let mut room = Vec::new();
    let mut faces = Vec::new();
    for (centre, half, face) in [
        (
            Vec3::new(x, y, 0.0),
            Vec3::new(WALL, span(y), span(HALL.z)),
            (0, HALL.x),
        ),
        (
            Vec3::new(-x, y, 0.0),
            Vec3::new(WALL, span(y), span(HALL.z)),
            (0, -HALL.x),
        ),
        (
            Vec3::new(0.0, y, z),
            Vec3::new(span(HALL.x), span(y), WALL),
            (2, HALL.z),
        ),
        (
            Vec3::new(0.0, y, -z),
            Vec3::new(span(HALL.x), span(y), WALL),
            (2, -HALL.z),
        ),
        (
            Vec3::new(0.0, HALL.y + WALL, 0.0),
            Vec3::new(span(HALL.x), WALL, span(HALL.z)),
            (1, HALL.y),
        ),
    ] {
        let body = rigid::fixed(&mut world, Transform::from_translation(centre))?;
        rigid::collider(&mut world, body, cuboid(half), 0.8, 0.0)?;
        room.push(body);
        faces.push(face);
    }
    let pillar = |r: f64, h: f64| ColliderGeometry::Cylinder {
        half_height: h,
        radius: r,
    };
    for (at, geometry) in [
        (Vec3::new(3.0, 1.2, 2.0), pillar(0.35, 1.2)),
        (Vec3::new(-3.5, 1.0, -2.2), pillar(0.3, 1.0)),
        (Vec3::new(2.5, 0.5, -2.5), cuboid(Vec3::splat(0.5))),
        (Vec3::new(-4.0, 0.4, 2.5), cuboid(Vec3::new(1.2, 0.4, 0.6))),
    ] {
        let body = rigid::fixed(&mut world, Transform::from_translation(at))?;
        rigid::collider(&mut world, body, geometry, 0.8, 0.0)?;
    }
    let ball = |radius: f64| ColliderGeometry::Ball { radius };
    for (k, (at, geometry, mass)) in [
        (Vec3::new(2.2, 2.5, 0.8), ball(0.3), 1.0),
        (Vec3::new(-1.8, 3.0, 1.5), cuboid(Vec3::splat(0.3)), 1.5),
        (Vec3::new(0.5, 3.4, -2.6), ball(0.25), 0.8),
        (
            Vec3::new(-2.6, 2.2, -0.6),
            cuboid(Vec3::new(0.4, 0.2, 0.3)),
            1.2,
        ),
        (Vec3::new(1.2, 3.6, 2.8), cuboid(Vec3::splat(0.25)), 1.0),
        (Vec3::new(4.5, 2.8, -1.0), ball(0.35), 1.4),
    ]
    .into_iter()
    .enumerate()
    {
        let inertia = match geometry {
            ColliderGeometry::Ball { radius } => rigid::ball_inertia(mass, radius),
            ColliderGeometry::Cuboid { half_extents } => rigid::box_inertia(mass, half_extents),
            _ => Vec3::splat(0.05 * mass),
        };
        let pose = Transform::new(at, Quat::from_rotation_y(0.9 * k as f64));
        let body = rigid::body(&mut world, pose, mass, inertia)?;
        rigid::collider(&mut world, body, geometry, 0.6, 0.2)?;
    }
    let engine = crate::harness::gpu::cached(Engine::new_gpu()?)?;
    let model = world.scene.model();
    let mut scene = SensorScene::from_model(&engine, model, Default::default())?;
    let mut planes = vec![None; model.shape_count];
    let floor = model
        .shape_geometry
        .iter()
        .position(|g| {
            matches!(g, molla_sim::ShapeGeometry::Box { half_extents } if half_extents.x > 10.0)
        })
        .expect("ground shape");
    let mut shapes = vec![(floor, (1, 0.0))];
    for (body, face) in room.iter().zip(faces) {
        shapes.push((shape_of(&world, *body).expect("room shape"), face));
    }
    for ((shape, (axis, at)), rho) in shapes.into_iter().zip(REFLECTIVITY) {
        scene.set_shape_reflectivity(&engine, shape as u32, Some(LidarReflectivity::new(rho)))?;
        planes[shape] = Some((axis, at, f64::from(rho)));
    }
    let mut rays = ScanMetadata::livox_mid40(MOUNT, Vec3::X, Vec3::Y, 0.0, FRAME)?.ray_count();
    for k in 0..SPINNING.len() {
        rays = rays.max(spinning(k)?.ray_count());
    }
    let limits = LidarBatchLimits {
        max_beams: 16_384,
        ..Default::default()
    };
    let lidar = Lidar::new_with_limits(&engine, rays, limits)?;
    let state = model.state()?;
    let mut presets = Presets {
        world,
        room,
        engine,
        scene,
        state,
        lidar,
        planes,
        time: 0.0,
        next_scan: FRAME,
        returns: vec![0; SPINNING.len() + 1],
        clouds: vec![Vec::new(); SPINNING.len() + 1],
        rosettes: VecDeque::new(),
        panels: Vec::new(),
        stats: Stats::default(),
    };
    presets.sense()?;
    Ok(Box::new(presets))
}

impl Presets {
    fn cast(&mut self, k: usize, meta: ScanMetadata) -> Result<Scan> {
        let scan = LidarScan::grid(k as u64, meta);
        let out = self
            .lidar
            .cast_scene(&self.engine, &self.scene, &self.state, &scan)?;
        let mut cloud = Vec::new();
        for pulse in 0..out.pulse_count() {
            let Some(i) = out.first[pulse as usize] else {
                self.stats.misses += 1;
                continue;
            };
            let hit = out.hits[i as usize];
            let intensity = out.intensity[i as usize];
            cloud.push((hit.point, intensity));
            let Some((axis, at, rho)) = hit.shape_id.and_then(|s| self.planes[s as usize]) else {
                continue;
            };
            let (o, d) = (out.origins[i as usize], out.directions[i as usize]);
            let t = (at - o[axis]) / d[axis];
            let expected = rho * d.dot(hit.normal).abs() * (-ATTENUATION * t).exp();
            self.stats.wall_returns += 1;
            self.stats.wall_error = self.stats.wall_error.max((hit.t - t).abs());
            self.stats.intensity_error = self
                .stats
                .intensity_error
                .max((intensity - expected).abs() / expected);
        }
        self.returns[k] = cloud.len();
        self.clouds[k] = cloud;
        Ok(out)
    }

    /// Scan with every preset at the current state and score the returns.
    fn sense(&mut self) -> Result<()> {
        let (device, queue) = (
            self.engine.device().expect("gpu engine"),
            self.engine.queue().expect("gpu engine"),
        );
        let bodies = self.world.scene.state().body_q.host()?;
        self.state.body_q.host_mut()?.copy_from_slice(bodies);
        self.state.upload_to_device(device, queue)?;
        self.stats.scans += 1;
        self.panels.clear();
        for (k, sheet) in SPINNING.iter().enumerate() {
            let out = self.cast(k, spinning(k)?)?;
            let rows: Vec<f64> = (0..sheet.channels.min(out.pulse_count()))
                .map(|row| bearing(out.pulse_direction(out.pulse(row, 0))).1)
                .collect();
            let mut sorted = rows.clone();
            sorted.sort_by(f64::total_cmp);
            let distinct = 1 + sorted.windows(2).filter(|w| w[1] - w[0] > 1e-3).count();
            let top = sorted.last().copied().unwrap_or(f64::NAN);
            let bottom = sorted.first().copied().unwrap_or(f64::NAN);
            let layout = distinct as u32 == sheet.channels
                && out.pulse_count() == sheet.channels * sheet.columns
                && (top - sheet.elevation.0).abs() < 1e-3
                && (bottom - sheet.elevation.1).abs() < 1e-3;
            self.stats.layout_mismatches += usize::from(!layout);
            let dots: Vec<(f64, f64, Color32)> = (0..out.pulse_count())
                .filter_map(|pulse| {
                    let hit = out.first_hit(pulse)?;
                    let (az, el) = bearing(out.pulse_direction(pulse));
                    Some((az, el, panel::turbo(hit.t / COLOUR_RANGE)))
                })
                .collect();
            let (hi, lo) = sheet.elevation;
            self.panels.push(Panel::scatter(
                format!("{}: {} x {}", sheet.name, sheet.channels, sheet.columns),
                PANEL.0,
                PANEL.1,
                &dots,
                (-180.0, 180.0),
                (lo - 1.0, hi + 1.0),
                0,
            ));
        }
        let start = (self.stats.scans - 1) as f64 * FRAME;
        let meta = ScanMetadata::livox_mid40(MOUNT, Vec3::X, Vec3::Y, start, FRAME)?;
        let out = self.cast(SPINNING.len(), meta)?;
        let n = out.pulse_count();
        let mut frame = Vec::with_capacity(n as usize);
        let mut dots = Vec::with_capacity(n as usize);
        for pulse in 0..n {
            let d = out.pulse_direction(pulse);
            let off = d.angle_between(Vec3::X).to_degrees();
            self.stats.cone_angle = self.stats.cone_angle.max(off);
            let (az, el) = bearing(d);
            frame.push((az, el));
            dots.push((az, el, panel::turbo(f64::from(pulse) / f64::from(n))));
        }
        self.rosettes.push_back(frame);
        if self.rosettes.len() > ACCUMULATE {
            self.rosettes.pop_front();
        }
        let cells = |frame: &Vec<(f64, f64)>| {
            frame
                .iter()
                .map(|&(az, el)| ((az / CELL).floor() as i32, (el / CELL).floor() as i32))
                .collect::<HashSet<_>>()
        };
        if self.rosettes.len() == ACCUMULATE {
            let mut union = HashSet::new();
            for frame in &self.rosettes {
                union.extend(cells(frame));
            }
            let last = cells(self.rosettes.back().expect("frames")).len().max(1);
            let ratio = union.len() as f64 / last as f64;
            self.stats.coverage = Some(self.stats.coverage.map_or(ratio, |c: f64| c.min(ratio)));
        }
        let half = 0.5 * ROSETTE_FOV + 1.0;
        self.panels.push(Panel::scatter(
            "Livox Mid-40: one 0.1 s frame, colour = firing time",
            ROSETTE_PANEL,
            ROSETTE_PANEL,
            &dots,
            (-half, half),
            (-half, half),
            0,
        ));
        let age = self.rosettes.len();
        let history: Vec<(f64, f64, Color32)> = self
            .rosettes
            .iter()
            .enumerate()
            .flat_map(|(k, frame)| {
                let c = panel::turbo((k + 1) as f64 / age as f64);
                frame.iter().map(move |&(az, el)| (az, el, c))
            })
            .collect();
        self.panels.push(Panel::scatter(
            format!("Livox Mid-40: last {age} frames, colour = frame"),
            ROSETTE_PANEL,
            ROSETTE_PANEL,
            &history,
            (-half, half),
            (-half, half),
            0,
        ));
        Ok(())
    }

    fn shown(&self) -> usize {
        (self.time / CYCLE) as usize % self.clouds.len()
    }
}

impl Scene for Presets {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.time += h;
            self.world.step(h)?;
        }
        if self.time + 1e-9 >= self.next_scan {
            self.next_scan += FRAME;
            self.sense()?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        rigid::draw_colliders(&self.world, canvas, |body| {
            let index = self.world.scene.body_index(body)?.index();
            match self.world.scene.body(body)?.kind {
                _ if index == 0 || self.room.contains(&body) => None,
                BodyKind::Dynamic => Some(palette::cycle(index)),
                _ => Some(palette::STEEL),
            }
        });
        canvas.cylinder(Vec3::ZERO, MOUNT - Vec3::Y * 0.08, 0.03, palette::GRAPHITE);
        canvas.cylinder(
            MOUNT - Vec3::Y * 0.08,
            MOUNT + Vec3::Y * 0.08,
            0.09,
            palette::IVORY,
        );
        let shown = self.shown();
        let cloud = &self.clouds[shown];
        for (p, intensity) in cloud
            .iter()
            .step_by(cloud.len().div_ceil(POINTS_DRAWN).max(1))
        {
            let pose = Transform::from_translation(*p);
            canvas.cuboid(pose, Vec3::splat(0.025), panel::turbo(*intensity));
        }
        for p in &self.panels {
            canvas.panel(p.clone());
        }
        let name = SPINNING
            .get(shown)
            .map_or("Livox Mid-40, 0.1 s frame", |s| s.name);
        canvas.text(format!("t {:5.2} s   3D cloud: {name}", self.time));
        canvas.text(format!(
            "returns per scan: {}",
            self.returns
                .iter()
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
        let s = &self.stats;
        canvas.text(format!(
            "wall range error {:.1e} m, intensity error {:.1e} over {} wall returns",
            s.wall_error, s.intensity_error, s.wall_returns
        ));
        canvas.text(format!(
            "Mid-40 coverage of the last {ACCUMULATE} frames over one: {:.1}x",
            s.coverage.unwrap_or(f64::NAN)
        ));
        canvas.text("cloud colour = intensity: walls reflect 0.15 to 0.85");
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
                "room returns off the closed-form wall distance",
                s.wall_error,
                1e-3,
                "m",
            ),
            Check::at_most(
                "relative intensity error against reflectivity x cos x exp(-a t)",
                s.intensity_error,
                1e-3,
                "",
            ),
            Check::at_least("wall returns checked", s.wall_returns as f64, 1e6, ""),
            Check::at_most(
                "pulses without a return in the closed hall",
                s.misses as f64,
                0.0,
                "",
            ),
            Check::at_most(
                "spinning scans whose rows, columns or field of view differ from the datasheet",
                s.layout_mismatches as f64,
                0.0,
                "",
            ),
            Check::at_most(
                "Mid-40 largest pulse angle off its axis",
                s.cone_angle,
                0.5 * ROSETTE_FOV + CONE_TOLERANCE,
                "deg",
            ),
            Check::at_least(
                "Mid-40 cells covered by 10 frames over one frame",
                s.coverage.unwrap_or(0.0),
                3.0,
                "",
            ),
        ]
    }
}
