use super::marks::{Marks, Recent};
use super::props::{car_trim, lanes};
use super::solids::{nearest, solids};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Sheet};
use crate::harness::tone;
use molla_core::BodyId;
use molla_sensors::echo::{Echo, EchoSurfaces, MaterialClass, Wave};
use molla_sensors::radar::{Radar, RadarDetection, RadarSpec};
use molla_sensors::{CpuRaycaster, LidarScan, RangeNoise, RigidRays, ScanMetadata, cast_host};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc};
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "radar_vs_lidar",
    about: "One mast carries a laser scanner and a radar: each misses what the other sees.",
    look_for: "the laser scanner draws sharp outlines but no speed, and its beams pass above and below the steel cable; the radar gives the speed of the car and the walker and catches the cable, but smears angles and loses the steel sheet that leans back and mirrors its waves into the sky; most diamonds that stand on no object are echoes of the rough ground alone, some appear only while the walker and the ground echo at the same distance and speed, and a few only with the noise of the receiver; a diamond grows over five sweeps and shrinks again once its echo is gone, and the table shows a thing as seen while it was found in at least 3 of the last 5 sweeps.",
    view: View::Orbit {
        start: camera([8.0, 0.6, 4.0], 29.0, -1.25, 0.5),
        rate: 0.015,
    },
    seconds: 14.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const LIDAR_AT: Vec3 = Vec3::new(0.0, 1.9, 0.0);
const RADAR_AT: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const REACH: f64 = 36.0;
/// Half opening of both sensors in azimuth (rad).
const HALF_FOV: f64 = 0.8;
const BEAMS: u32 = 16;
const COLUMNS: u32 = 460;
const NOISE: f64 = 0.02;
const CAR: Vec3 = Vec3::new(2.1, 0.7, 0.9);
const SPEED_SPAN: f64 = 6.0;

/// One object of the scene with its score for each sensor.
struct Target {
    name: &'static str,
    body: BodyHandle,
    shape: u32,
    colour: Color32,
    half: Vec3,
    lidar: usize,
    radar: usize,
    /// Memory of laser and radar for the table, and the radar's newest speed.
    recent: [Recent; 2],
    speed: f64,
}

struct Duel {
    world: RigidWorld,
    surfaces: EchoSurfaces,
    caster: CpuRaycaster,
    radar: Radar,
    /// The same radar without receiver noise, fed the echoes of one object at a time.
    solo: Radar,
    targets: Vec<Target>,
    time: f64,
    frames: u32,
    points: Vec<(Vec3, Option<usize>)>,
    detections: Vec<RadarDetection>,
    /// The radar points as drawn.
    marks: Marks,
    range_error: f64,
    speed_error: (f64, usize),
    walker_error: (f64, usize),
}

/// Car distance along the road and its speed.
fn car(t: f64) -> (f64, f64) {
    let w = 2.0 * PI / 11.0;
    (21.0 + 8.0 * (w * t).cos(), -8.0 * w * (w * t).sin())
}

/// Walker position across the road and speed.
fn walker(t: f64) -> (f64, f64) {
    let w = 2.0 * PI / 13.0;
    (5.2 + 2.6 * (w * t).sin(), 2.6 * w * (w * t).cos())
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.5)?;
    let radio = |class: MaterialClass| class.material(Wave::Radio, 77e9);
    let mut surfaces = EchoSurfaces::of_class(MaterialClass::Concrete, Wave::Radio, 77e9);
    let mut targets = Vec::new();
    let cuboid = |half: Vec3| ColliderGeometry::Cuboid { half_extents: half };
    let upright = |x: f64, y: f64, z: f64| Transform::from_translation(Vec3::new(x, y, z));
    let sheet = Vec3::new(0.03, 1.1, 1.4);
    let lean = 0.6_f64;
    let lifted = sheet.y * lean.cos() + 0.03;
    let sheet_pose = Transform::new(
        Vec3::new(7.5, lifted, -4.2),
        Quat::from_rotation_y((4.2_f64 / 7.5).atan()) * Quat::from_rotation_z(-lean),
    );
    let across = Quat::from_rotation_x(0.5 * PI);
    let items = [
        (
            "car",
            true,
            upright(car(0.0).0, 0.75, -1.2),
            cuboid(CAR),
            MaterialClass::Metal,
            palette::CORAL,
        ),
        (
            "walker",
            true,
            upright(12.5, 0.87, walker(0.0).0),
            ColliderGeometry::Cylinder {
                half_height: 0.85,
                radius: 0.24,
            },
            MaterialClass::Flesh,
            palette::AMBER,
        ),
        (
            "steel cable",
            false,
            Transform::new(Vec3::new(5.5, 1.32, 0.0), across),
            ColliderGeometry::Cylinder {
                half_height: 2.0,
                radius: 0.012,
            },
            MaterialClass::Metal,
            palette::ROSE,
        ),
        (
            "leaning steel sheet",
            false,
            sheet_pose,
            cuboid(sheet),
            MaterialClass::Metal,
            palette::SKY,
        ),
        (
            "concrete block",
            false,
            upright(20.0, 0.8, 8.5),
            cuboid(Vec3::new(0.8, 0.8, 1.6)),
            MaterialClass::Concrete,
            palette::VIOLET,
        ),
    ];
    for (name, moves, pose, geometry, class, colour) in items {
        let body = world.scene.insert_body(BodyDesc {
            kind: if moves {
                BodyKind::Kinematic
            } else {
                BodyKind::Fixed
            },
            params: molla_sim::BodyParams::new().with_pose(pose),
            ..Default::default()
        })?;
        let half = match geometry {
            ColliderGeometry::Cuboid { half_extents } => half_extents,
            ColliderGeometry::Cylinder {
                half_height,
                radius,
            } => Vec3::new(radius, half_height, radius),
            _ => Vec3::ZERO,
        };
        let mut desc = ColliderDesc::new(geometry);
        desc.parent = Some(body);
        let handle = world.scene.insert_collider(desc)?;
        let shape = world
            .scene
            .collider_index(handle)
            .ok_or("collider index")?
            .0;
        surfaces.set(shape, radio(class));
        targets.push(Target {
            name,
            body,
            shape,
            colour,
            half,
            lidar: 0,
            radar: 0,
            recent: Default::default(),
            speed: 0.0,
        });
    }
    let spec = RadarSpec {
        fov: [2.0 * HALF_FOV, 0.4],
        rays: [256, 384],
        ..RadarSpec::default()
    };
    let quiet = RadarSpec {
        thermal_noise: false,
        ..spec.clone()
    };
    let radar = Radar::new(spec, 17)?;
    let solo = Radar::new(quiet, 17)?;
    let mut duel = Duel {
        world,
        surfaces,
        caster: CpuRaycaster::default(),
        radar,
        solo,
        targets,
        time: 0.0,
        frames: 0,
        points: Vec::new(),
        detections: Vec::new(),
        marks: Marks::default(),
        range_error: 0.0,
        speed_error: (0.0, 0),
        walker_error: (0.0, 0),
    };
    duel.sense()?;
    Ok(Box::new(duel))
}

/// Radar pose: boresight +X, sensor left along world -Z, sensor up along world +Y.
fn radar_pose() -> Transform {
    Transform::new(RADAR_AT, Quat::from_rotation_x(-0.5 * PI))
}

/// Blue approaching, grey still, red receding.
fn speed_colour(v: f64) -> Color32 {
    let t = (v / SPEED_SPAN).clamp(-1.0, 1.0);
    if t < 0.0 {
        palette::mix(palette::STEEL, palette::SKY, (-t * 2.0).min(1.0))
    } else {
        palette::mix(palette::STEEL, palette::CORAL, (t * 2.0).min(1.0))
    }
}

fn on_chart(colour: Color32) -> Color32 {
    tone::readable(colour, tone::GROUND, tone::LINE)
}

impl Duel {
    fn pose(&self, i: usize) -> Transform {
        let pose = self.world.scene.body_pose(self.targets[i].body);
        pose.unwrap_or(Transform::IDENTITY)
    }

    /// One frame of each sensor, scored against the known scene.
    fn sense(&mut self) -> Result<()> {
        let meta = ScanMetadata {
            phi_range: (-HALF_FOV, HALF_FOV),
            max_distance: REACH,
            min_distance: 0.3,
            ..ScanMetadata::spinning(
                LIDAR_AT,
                Vec3::X,
                Vec3::Y,
                BEAMS,
                COLUMNS,
                (-15f64.to_radians(), 3f64.to_radians()),
                10.0,
            )
        };
        let noise = RangeNoise::new(NOISE, 4001 + self.frames);
        let scan = LidarScan::grid(0, meta).with_noise(noise);
        let mut rays = RigidRays {
            scene: &self.world.scene,
            caster: &mut self.caster,
        };
        let out = cast_host(&scan, &mut rays)?;
        let truth = solids(&self.world)?;
        self.points.clear();
        let mut hits = vec![0_usize; self.targets.len()];
        for (i, hit) in out.hits.iter().enumerate() {
            let (o, d) = (out.layout.origins[i], out.layout.directions[i]);
            let Some((t, k)) = nearest(&truth, o, d).filter(|(t, _)| *t < REACH) else {
                continue;
            };
            if hit.t.is_finite() && hit.t > 0.0 {
                let added = noise.std() * noise.sample(i as u32);
                self.range_error = self.range_error.max((hit.t - added - t).abs());
                let target = self
                    .targets
                    .iter()
                    .position(|g| g.shape == truth[k].shape_id);
                if let Some(g) = target {
                    hits[g] += 1;
                }
                self.points.push((o + d * hit.t, target));
            }
        }

        let frame = self
            .radar
            .scan(&mut rays, radar_pose(), BodyId::NONE, &self.surfaces)?;
        self.detections = frame.detections;
        let pose = radar_pose();
        let points = self.detections.iter();
        self.marks
            .sweep(points.map(|d| (pose.transform_point(d.position), d.radial_velocity)));
        self.frames += 1;
        for i in 0..self.targets.len() {
            let seen = self
                .strongest(i)
                .filter(|d| self.echoed(i, d, &frame.echoes));
            let speed = seen.map(|d| d.radial_velocity);
            if let Some(d) = seen {
                self.compare_speed(i, &d);
            }
            let target = &mut self.targets[i];
            for (recent, found) in target
                .recent
                .iter_mut()
                .zip([hits[i] >= 3, speed.is_some()])
            {
                recent.push(found);
            }
            target.speed = speed.unwrap_or(target.speed);
            target.lidar += usize::from(hits[i] >= 3);
            target.radar += usize::from(speed.is_some());
        }
        Ok(())
    }

    /// Whether the echoes of target `i` alone give a detection at the range and bearing of `d`.
    fn echoed(&mut self, i: usize, d: &RadarDetection, echoes: &[Echo]) -> bool {
        let shape = Some(self.targets[i].shape);
        let own = echoes
            .iter()
            .filter(|e| e.shape == shape)
            .cloned()
            .collect();
        let alone = self.solo.process(own);
        alone
            .detections
            .iter()
            .any(|a| (a.range - d.range).abs() < 0.35 && (a.azimuth - d.azimuth).abs() < 0.1)
    }

    /// Strongest radar detection inside the outline of target `i`, grown by the radar's
    /// range and angle resolution.
    fn strongest(&self, i: usize) -> Option<RadarDetection> {
        let (pose, half) = (self.pose(i), self.targets[i].half);
        let to_world = radar_pose();
        self.detections
            .iter()
            .filter(|d| {
                let p = to_world.transform_point(d.position);
                let blur = Vec3::new(0.35, 0.0, 0.35 + 0.06 * d.range);
                let extent = Mat3::from_quat(pose.rotation);
                let reach = |axis: Vec3| {
                    (extent.x_axis * half.x).dot(axis).abs()
                        + (extent.y_axis * half.y).dot(axis).abs()
                        + (extent.z_axis * half.z).dot(axis).abs()
                };
                let off = p - pose.position;
                off.x.abs() < reach(Vec3::X) + blur.x && off.z.abs() < reach(Vec3::Z) + blur.z
            })
            .max_by(|a, b| a.snr_db.total_cmp(&b.snr_db))
            .copied()
    }

    /// Doppler speed of a mover against its known velocity along the line of sight.
    fn compare_speed(&mut self, i: usize, d: &RadarDetection) {
        let Ok(velocity) = self.world.scene.body_velocity(self.targets[i].body) else {
            return;
        };
        let sight = (radar_pose().transform_point(d.position) - RADAR_AT).normalize();
        let error = (d.radial_velocity - velocity.linear.dot(sight)).powi(2);
        let sum = match i {
            0 => &mut self.speed_error,
            1 => &mut self.walker_error,
            _ => return,
        };
        sum.0 += error;
        sum.1 += 1;
    }

    fn share(&self, count: usize) -> f64 {
        100.0 * count as f64 / f64::from(self.frames.max(1))
    }

    /// The two maps from above and the table of what each sensor sees.
    fn sheet(&self) -> Panel {
        let ink = Color32::from_rgb(196, 206, 222);
        let dim = Color32::from_rgb(128, 140, 160);
        let mut sheet = Sheet::default();
        let (w, h) = (452, 600);
        let scale = h as f64 / 27.5;
        for side in 0..2 {
            let area = Area(side * (w + 12), 0, w, h);
            let at = |p: Vec3| {
                (
                    area.0 as f64 + 0.5 * w as f64 + p.z * scale,
                    h as f64 - (p.x + 0.5) * scale - 4.0,
                )
            };
            sheet.fill(area, tone::GROUND);
            for ring in 1..5 {
                let r = 6.0 * f64::from(ring);
                let arc: Vec<Vec3> = (0..=40)
                    .map(|i| HALF_FOV * (f64::from(i) / 20.0 - 1.0))
                    .map(|a| Vec3::new(a.cos(), 0.0, a.sin()) * r)
                    .collect();
                for pair in arc.windows(2) {
                    sheet.line(area, at(pair[0]), at(pair[1]), 1.0, tone::GRID);
                }
            }

            // True outlines
            for (i, target) in self.targets.iter().enumerate() {
                let (pose, half) = (self.pose(i), target.half);
                let round = target.name == "walker";
                let corners: Vec<Vec3> = if round {
                    (0..=16)
                        .map(|k| 2.0 * PI * f64::from(k) / 16.0)
                        .map(|a| pose.position + Vec3::new(a.cos(), 0.0, a.sin()) * half.x)
                        .collect()
                } else if target.name == "steel cable" {
                    let axis = pose.rotation * Vec3::Y * half.y;
                    vec![pose.position - axis, pose.position + axis]
                } else {
                    [
                        (-1.0, -1.0),
                        (1.0, -1.0),
                        (1.0, 1.0),
                        (-1.0, 1.0),
                        (-1.0, -1.0),
                    ]
                    .map(|(x, z)| {
                        pose.transform_point(Vec3::new(x * half.x, x * half.y, z * half.z))
                    })
                    .to_vec()
                };
                for pair in corners.windows(2) {
                    sheet.line(
                        area,
                        at(pair[0]),
                        at(pair[1]),
                        1.5,
                        Color32::from_rgb(104, 118, 142),
                    );
                }
            }

            // Measurements
            if side == 0 {
                for (p, target) in &self.points {
                    let colour = target.map_or(tone::FRAME, |i| on_chart(self.targets[i].colour));
                    let (x, y) = at(*p);
                    let size = if target.is_some() { 3.0 } else { 1.5 };
                    sheet.line(area, (x - 0.5 * size, y), (x + 0.5 * size, y), size, colour);
                }
            } else {
                for mark in self.marks.iter() {
                    let (p, half) = (mark.at, 4.0 * mark.size());
                    let colour = on_chart(speed_colour(mark.speed));
                    let (x, y) = at(p);
                    sheet.line(area, (x - half, y), (x + half, y), 2.0 * half, colour);
                    let ahead = (p - RADAR_AT).with_y(0.0).normalize() * (0.6 * mark.speed);
                    sheet.line(area, (x, y), at(p + ahead), 2.0, colour);
                }
            }
            let title = [
                "laser scanner, coloured by object",
                "radar, coloured by speed",
            ][side];
            sheet.fill(Area(area.0, 0, w, 36), tone::GROUND);
            sheet.text(area.0 + 12, 10, title, ink);
        }

        // Score table
        let top = 624;
        for (x, name) in [
            (12, "object"),
            (300, "laser sees"),
            (520, "radar sees"),
            (740, "radar speed"),
        ] {
            sheet.text(x, top, name, dim);
        }
        for (i, target) in self.targets.iter().enumerate() {
            let y = top + 44 + 54 * i;
            sheet.text(12, y, target.name, target.colour);
            for (x, count, now) in [
                (300, target.lidar, target.recent[0].held()),
                (520, target.radar, target.recent[1].held()),
            ] {
                let share = self.share(count);
                let never = share < 0.5;
                let (colour, digits) = match (never, now) {
                    (true, _) => (palette::BRICK, palette::BRICK),
                    (false, true) => (palette::LIME, ink),
                    (false, false) => (palette::LIME, dim),
                };
                sheet.text(x, y, format!("{share:3.0} %"), digits);
                sheet.fill(Area(x + 68, y + 4, 110, 16), tone::GRID);
                sheet.fill(
                    Area(x + 68, y + 4, ((1.1 * share) as usize).max(4), 16),
                    colour,
                );
            }
            let speed = if target.recent[1].held() {
                format!("{:+5.2} m/s", (100.0 * target.speed).round() / 100.0 + 0.0)
            } else {
                "-".into()
            };
            sheet.text(740, y, speed, ink);
        }
        sheet.into_panel("the same instant through both sensors")
    }
}

impl Scene for Duel {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        let ((x, vx), (z, vz)) = (car(self.time), walker(self.time));
        let moves = [
            (Vec3::new(x, 0.75, -1.2), Vec3::X * vx),
            (Vec3::new(12.5, 0.87, z), Vec3::Z * vz),
        ];
        for (target, (at, velocity)) in self.targets.iter().zip(moves) {
            let scene = &mut self.world.scene;
            scene.set_body_pose(target.body, Transform::from_translation(at))?;
            scene.set_body_velocity(target.body, SpatialVector::new(velocity, Vec3::ZERO))?;
        }
        self.sense()
    }

    fn draw(&self, canvas: &mut Canvas) {
        lanes(canvas, (-1.0, 35.0), (-3.4, 1.0), None);
        for (i, target) in self.targets.iter().enumerate() {
            let pose = self.pose(i);
            match target.name {
                "car" => {
                    canvas.cuboid(pose, target.half, target.colour);
                    car_trim(canvas, pose, target.half);
                }
                "walker" => {
                    let axis = Vec3::Y * target.half.y;
                    canvas.cylinder(
                        pose.position - axis,
                        pose.position + axis,
                        target.half.x,
                        target.colour,
                    );
                }
                "steel cable" => {
                    let axis = pose.rotation * Vec3::Y * target.half.y;
                    let ends = [pose.position - axis, pose.position + axis];
                    canvas.cylinder(ends[0], ends[1], 0.03, target.colour);
                    for end in ends {
                        canvas.cylinder(end.with_y(0.0), end + Vec3::Y * 0.1, 0.05, palette::STEEL);
                    }
                }
                _ => canvas.cuboid(pose, target.half, target.colour),
            }
        }

        // Mast with both sensors
        canvas.cylinder(Vec3::ZERO, LIDAR_AT - Vec3::Y * 0.12, 0.05, palette::STEEL);
        canvas.cylinder(
            LIDAR_AT - Vec3::Y * 0.12,
            LIDAR_AT + Vec3::Y * 0.12,
            0.14,
            palette::TEAL,
        );
        let face = Transform::from_translation(RADAR_AT);
        canvas.cuboid(face, Vec3::new(0.07, 0.14, 0.22), palette::IVORY);

        for (p, target) in &self.points {
            if target.is_some() {
                canvas.spark(*p, 0.05, palette::LIME);
            }
        }
        let still = Color32::from_rgb(70, 110, 90);
        for (p, _) in self.points.iter().filter(|p| p.1.is_none()).step_by(3) {
            canvas.spark(*p, 0.03, still);
        }
        for mark in self.marks.iter() {
            let p = mark.at.with_y(RADAR_AT.y);
            canvas.spark(p, 0.24 * mark.size(), speed_colour(mark.speed));
        }
        canvas.text(format!("laser  {:5} points (green)", self.points.len()));
        canvas.text(format!(
            "radar  {:5} points (diamonds)",
            self.detections.len()
        ));
        canvas.text("diamond on no object: mostly ground echo");
        canvas.text(format!(
            "car speed, typical error  {:.1} mm/s",
            1000.0 * rms(self.speed_error)
        ));
        canvas.panel(self.sheet());
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.range_error.is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let [car, walker, cable, sheet, block] = &self.targets[..] else {
            return Vec::new();
        };
        let share = |count: usize| self.share(count);
        vec![
            Check::at_most(
                "noise-free LiDAR range off the closed form",
                1000.0 * self.range_error,
                0.1,
                "mm",
            ),
            Check::at_most(
                "car speed from the radar, rms error",
                rms(self.speed_error),
                0.15,
                "m/s",
            ),
            Check::at_most(
                "walker speed from the radar, rms error",
                rms(self.walker_error),
                0.3,
                "m/s",
            ),
            Check::at_least("car seen by LiDAR", share(car.lidar), 99.0, "% frames"),
            Check::at_least("car seen by radar", share(car.radar), 95.0, "% frames"),
            Check::at_least(
                "walker seen by radar",
                share(walker.radar),
                70.0,
                "% frames",
            ),
            Check::at_least("block seen by LiDAR", share(block.lidar), 99.0, "% frames"),
            Check::at_most("cable seen by LiDAR", share(cable.lidar), 5.0, "% frames"),
            Check::at_least("cable seen by radar", share(cable.radar), 95.0, "% frames"),
            Check::at_least(
                "leaning sheet seen by LiDAR",
                share(sheet.lidar),
                99.0,
                "% frames",
            ),
            Check::at_most(
                "leaning sheet seen by radar",
                share(sheet.radar),
                5.0,
                "% frames",
            ),
        ]
    }
}

fn rms((sum, count): (f64, usize)) -> f64 {
    (sum / count.max(1) as f64).sqrt()
}
