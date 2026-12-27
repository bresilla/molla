use super::fading::{self, Post};
use super::marks::{Marks, Recent};
use super::solids::{Solid, nearest, solids};
use crate::harness::look::Fog;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, FULL, Sheet};
use crate::harness::tone;
use molla_core::BodyId;
use molla_math::SpatialVector;
use molla_sensors::echo::{EchoSurfaces, MaterialClass, Wave};
use molla_sensors::radar::{Radar, RadarDetection, RadarSpec};
use molla_sensors::{
    CpuRaycaster, LaserOptics, LaserReturn, LidarScan, Polarization, RigidRays, ScanMetadata,
    SensorRng, Weather, WeatherLaser, cast_host,
};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "rain_fog_drive",
    about: "A field robot drives on while rain starts and fog thickens: the laser goes blind first.",
    look_for: "in clear air the laser scanner outlines every post, trunk and crate; the rain adds red points close to the robot, where single drops send the light back, and the thickening fog swallows the far points until only the nearest things are left; the diamonds of the radar stay on the posts all the time, because its waves are far longer than the fog drops are wide; things fade in the picture as they do for the eye at the scanner; of 100 laser beams the upper graph on the right shows how many find something and how many bring back a false point, only the strongest echo of each beam counts, and the beams that go to the open sky find nothing; the lower graph shows how far away each of the two still finds a post as large as a person; drops and fog within the first metres may count too much here, because no measured curve was found for how weakly a scanner sees right in front of itself; echoes of the rain itself in the radar are not modelled.",
    view: View::Orbit {
        start: camera([10.0, 0.6, 0.0], 30.0, -0.95, 0.5),
        rate: 0.01,
    },
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const CARRIER: f64 = 77e9;
const SPEED: f64 = 1.5;
const BODY: Vec3 = Vec3::new(0.7, 0.28, 0.45);
const RIDE: f64 = 0.62;
/// Laser scanner and radar on the robot.
const LASER_AT: Vec3 = Vec3::new(0.1, 0.95, 0.0);
const RADAR_AT: Vec3 = Vec3::new(0.78, 0.1, 0.0);
const REACH: f64 = 60.0;
const HALF_FOV: f64 = 0.8;
const BEAMS: u32 = 16;
const COLUMNS: u32 = 460;
const DOWN: f64 = -15.0;
const UP: f64 = 5.0;
/// Radius and height of a post as large as a person (m).
const PERSON: (f64, f64) = (0.22, 1.75);
/// Laser points on a post that count as finding it.
const ENOUGH: usize = 3;
/// Share of the laser light that dry ground and the things on it send back.
const GROUND: f64 = 0.25;
const THINGS: f64 = 0.5;

/// Rain (mm/h) and visibility in the fog (m) at time `t`.
fn weather(t: f64) -> Weather {
    let ramp = |from: f64, to: f64| {
        let u = ((t - from) / (to - from)).clamp(0.0, 1.0);
        u * u * (3.0 - 2.0 * u)
    };
    let fog = ramp(6.0, 14.0);
    Weather {
        rain_mm_per_h: 40.0 * ramp(2.0, 6.0),
        visibility: match fog > 0.0 {
            true => 5000.0 * (40.0_f64 / 5000.0).powf(fog),
            false => f64::INFINITY,
        },
        temperature_c: 10.0,
    }
}

struct Thing {
    body: BodyHandle,
    shape: ColliderGeometry,
    colour: Color32,
    person: bool,
}

/// One sweep of the radar over a post within its distance.
struct Look {
    post: usize,
    frame: u64,
    radar: Vec3,
    /// Calculated chance to find the post in this sweep, and whether it was found.
    chance: f64,
    found: bool,
}

/// One frame of both sensors in numbers.
struct Moment {
    time: f64,
    /// Laser points left out of those in clear air.
    left: f64,
    /// Beams that find a thing or the ground, and beams with a false point, out of all beams.
    found: f64,
    false_hits: f64,
    /// Farthest person-sized post that the laser and the radar still find (m).
    sees: [f64; 2],
}

struct Drive {
    world: RigidWorld,
    surfaces: EchoSurfaces,
    caster: CpuRaycaster,
    radar: Radar,
    robot: BodyHandle,
    things: Vec<Thing>,
    time: f64,
    frames: u64,
    points: Vec<Vec3>,
    false_points: Vec<Vec3>,
    detections: Vec<RadarDetection>,
    marks: Marks,
    /// Last sweeps in which the radar had each thing: its echo fades now and then for a moment.
    recent: Vec<Recent>,
    /// Distance and clear-air signal over noise (dB) of the radar on a lone post.
    lone_post: Vec<(f64, f64)>,
    history: Vec<Moment>,
    range_error: f64,
    looks: Vec<Look>,
    /// Person-sized posts within the distance that the graph gives: seen and all, per sensor.
    promised: [(usize, usize); 2],
}

fn robot_pose(t: f64) -> Transform {
    Transform::from_translation(Vec3::new(SPEED * t, RIDE, 0.0))
}

/// Pose of the radar on the robot: boresight +X, up along world +Y.
fn radar_pose(robot: Transform) -> Transform {
    Transform::new(
        robot.transform_point(RADAR_AT),
        Quat::from_rotation_x(-0.25 * TAU),
    )
}

fn radar_spec(weather: Weather) -> RadarSpec {
    RadarSpec {
        samples: 256,
        fov: [2.0 * HALF_FOV, 0.4],
        rays: [320, 160],
        medium: weather.radio_medium(CARRIER, Polarization::Vertical),
        ..RadarSpec::default()
    }
}

fn fixed(
    world: &mut RigidWorld,
    at: Vec3,
    turn: f64,
    shape: ColliderGeometry,
) -> Result<(BodyHandle, u32)> {
    let pose = Transform::new(at, Quat::from_rotation_y(turn));
    let body = rigid::fixed(world, pose)?;
    let mut desc = ColliderDesc::new(shape);
    desc.parent = Some(body);
    let handle = world.scene.insert_collider(desc)?;
    let index = world.scene.collider_index(handle).ok_or("collider index")?;
    Ok((body, index.0))
}

fn person() -> ColliderGeometry {
    ColliderGeometry::Cylinder {
        half_height: 0.5 * PERSON.1,
        radius: PERSON.0,
    }
}

/// Post at `middle` for the calculation of its echo.
fn post_at(middle: Vec3) -> Post {
    Post {
        foot: middle.with_y(0.0),
        radius: PERSON.0,
        height: PERSON.1,
        diffuse: radio(MaterialClass::Flesh).diffuse,
    }
}

fn radio(class: MaterialClass) -> molla_sensors::echo::EchoMaterial {
    class.material(Wave::Radio, CARRIER)
}

/// Signal over noise of the radar on one post alone at rising distances in clear air. The echoes
/// of its parts fade against each other from place to place, so each value is the mean over 4 m.
fn lone_post() -> Result<Vec<(f64, f64)>> {
    let spec = RadarSpec {
        thermal_noise: false,
        ..radar_spec(Weather::CLEAR)
    };
    let mut radar = Radar::new(spec, 3)?;
    let mut out = Vec::new();
    for k in 0..142 {
        let distance = 4.0 + 0.5 * f64::from(k);
        let mut world = RigidWorld::new()?;
        let surfaces = EchoSurfaces::uniform(radio(MaterialClass::Flesh));
        fixed(
            &mut world,
            Vec3::new(distance + PERSON.0, 0.5 * PERSON.1, 0.0),
            0.0,
            person(),
        )?;
        let mut caster = CpuRaycaster::default();
        let mut rays = RigidRays {
            scene: &world.scene,
            caster: &mut caster,
        };
        let pose = Transform::new(
            Vec3::new(0.0, RIDE + RADAR_AT.y, 0.0),
            Quat::from_rotation_x(-0.25 * TAU),
        );
        let frame = radar.scan(&mut rays, pose, BodyId::NONE, &surfaces)?;
        let peak = frame.map.power.iter().copied().fold(0.0, f64::max);
        let noise = frame.noise_power * radar.spec().channels() as f64;
        out.push((distance, peak / noise));
    }
    Ok(out
        .windows(9)
        .map(|near| {
            let mean = near.iter().map(|p| p.1).sum::<f64>() / near.len() as f64;
            (near[4].0, 10.0 * mean.max(1e-12).log10())
        })
        .collect())
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.8)?;
    let mut surfaces = EchoSurfaces::uniform(radio(MaterialClass::DrySoil));
    let cuboid = |x: f64, y: f64, z: f64| ColliderGeometry::Cuboid {
        half_extents: Vec3::new(x, y, z),
    };
    let trunk = || ColliderGeometry::Cylinder {
        half_height: 1.3,
        radius: 0.16,
    };
    let mut things = Vec::new();
    let half = 0.5 * PERSON.1;
    for (x, z, turn, shape, class, colour, is_person) in [
        (
            9.0,
            2.6,
            0.0,
            person(),
            MaterialClass::Flesh,
            palette::CORAL,
            true,
        ),
        (
            17.0,
            -2.4,
            0.0,
            person(),
            MaterialClass::Flesh,
            palette::CORAL,
            true,
        ),
        (
            27.0,
            2.2,
            0.0,
            person(),
            MaterialClass::Flesh,
            palette::CORAL,
            true,
        ),
        (
            36.0,
            -2.8,
            0.0,
            person(),
            MaterialClass::Flesh,
            palette::CORAL,
            true,
        ),
        (
            46.0,
            1.8,
            0.0,
            person(),
            MaterialClass::Flesh,
            palette::CORAL,
            true,
        ),
        (
            12.0,
            -7.0,
            0.3,
            cuboid(1.1, 0.6, 0.6),
            MaterialClass::Wood,
            palette::AMBER,
            false,
        ),
        (
            22.0,
            7.5,
            -0.4,
            cuboid(1.1, 0.6, 0.6),
            MaterialClass::Wood,
            palette::AMBER,
            false,
        ),
        (
            31.0,
            -8.0,
            0.2,
            cuboid(2.0, 1.1, 1.0),
            MaterialClass::Metal,
            palette::SKY,
            false,
        ),
        (
            14.0,
            7.0,
            0.0,
            trunk(),
            MaterialClass::Wood,
            palette::VIOLET,
            false,
        ),
        (
            24.0,
            -6.5,
            0.0,
            trunk(),
            MaterialClass::Wood,
            palette::VIOLET,
            false,
        ),
        (
            34.0,
            7.0,
            0.0,
            trunk(),
            MaterialClass::Wood,
            palette::VIOLET,
            false,
        ),
        (
            42.0,
            -7.0,
            0.0,
            trunk(),
            MaterialClass::Wood,
            palette::VIOLET,
            false,
        ),
    ] {
        let up = match shape {
            ColliderGeometry::Cuboid { half_extents } => half_extents.y,
            _ if is_person => half,
            _ => 1.3,
        };
        let (body, index) = fixed(&mut world, Vec3::new(x, up, z), turn, shape.clone())?;
        surfaces.set(index, radio(class));
        things.push(Thing {
            body,
            shape,
            colour,
            person: is_person,
        });
    }
    let robot = world.scene.insert_body(BodyDesc {
        kind: BodyKind::Kinematic,
        params: molla_sim::BodyParams::new().with_pose(robot_pose(0.0)),
        ..Default::default()
    })?;
    rigid::collider(&mut world, robot, cuboid(BODY.x, BODY.y, BODY.z), 0.8, 0.0)?;
    let mut drive = Drive {
        world,
        recent: vec![Recent::default(); things.len()],
        surfaces,
        caster: CpuRaycaster::default(),
        radar: Radar::new(radar_spec(weather(0.0)), 11)?,
        robot,
        things,
        time: 0.0,
        frames: 0,
        points: Vec::new(),
        false_points: Vec::new(),
        detections: Vec::new(),
        marks: Marks::default(),
        lone_post: lone_post()?,
        history: Vec::new(),
        range_error: 0.0,
        looks: Vec::new(),
        promised: [(0, 0); 2],
    };
    drive.sense()?;
    Ok(Box::new(drive))
}

/// Cosine between the ray `d` and the surface of `solid` at the point `p` on it.
fn incidence(solid: &Solid, p: Vec3, d: Vec3) -> f64 {
    solid.normal(p, 0.0).map_or(1.0, |n| n.dot(d).abs())
}

fn scan(origin: Vec3) -> LidarScan {
    LidarScan::grid(
        0,
        ScanMetadata {
            phi_range: (-HALF_FOV, HALF_FOV),
            max_distance: REACH,
            min_distance: 1.0,
            ..ScanMetadata::spinning(
                origin,
                Vec3::X,
                Vec3::Y,
                BEAMS,
                COLUMNS,
                (DOWN.to_radians(), UP.to_radians()),
                10.0,
            )
        },
    )
}

/// Farthest distance at which `laser` still gets [`ENOUGH`] points from a post ahead of it.
fn laser_finds(laser: &WeatherLaser) -> f64 {
    let height = RIDE + LASER_AT.y;
    let limit = LaserOptics::default().threshold();
    let step = |from: f64, to: f64, n: u32| (to - from) / f64::from(n - 1);
    let (dphi, dtheta) = (
        step(-HALF_FOV, HALF_FOV, COLUMNS),
        step(DOWN.to_radians(), UP.to_radians(), BEAMS),
    );
    let mut far = 0.0;
    let mut distance = 2.0;
    while distance < REACH {
        let fog = laser.fog_return(distance).0;
        let mut found = 0;
        for row in 0..BEAMS {
            let y = height + distance * (DOWN.to_radians() + dtheta * f64::from(row)).tan();
            if !(0.0..=PERSON.1).contains(&y) {
                continue;
            }
            let half = (PERSON.0 / (distance + PERSON.0)).asin();
            let columns = (half / dphi).floor() as i32;
            for column in -columns..=columns {
                let aside = (distance + PERSON.0) * (f64::from(column) * dphi).sin() / PERSON.0;
                let facing = (1.0 - aside * aside).max(0.0).sqrt();
                let power = laser.target_power(distance, THINGS * facing);
                found += usize::from(power >= limit && power > fog);
            }
        }
        if found >= ENOUGH {
            far = distance;
        }
        distance += 0.25;
    }
    far
}

impl Drive {
    /// Whether nothing else stands at the same distance from `eye` as thing `g`: its echo would
    /// fall into the same range cells.
    fn alone(&self, g: usize, eye: Vec3) -> bool {
        let span = |thing: &Thing| {
            let at = self.world.scene.body_pose(thing.body).ok()?.position;
            let half = match thing.shape {
                ColliderGeometry::Cuboid { half_extents: h } => h.x.hypot(h.z),
                _ => PERSON.0,
            };
            Some(((at - eye).with_y(0.0).length(), half))
        };
        let Some((own, _)) = span(&self.things[g]) else {
            return false;
        };
        let others = self.things.iter().enumerate().filter(|(k, _)| *k != g);
        others
            .filter_map(|(_, thing)| span(thing))
            .all(|(distance, half)| (distance - own).abs() > half + 1.2)
    }

    /// Share of sweeps that found a post, the calculated share, three standard deviations of
    /// their difference, and the number of sweeps. A fade lasts several sweeps, so these do not
    /// count as independent.
    fn found_and_expected(&self) -> [f64; 4] {
        let n = self.looks.len().max(1) as f64;
        let share = |f: fn(&Look) -> f64| self.looks.iter().map(f).sum::<f64>() / n;
        let wavelength = self.radar.spec().wavelength();
        let spread = |l: &Look| (l.chance * (1.0 - l.chance)).max(0.0).sqrt();
        let mut variance = 0.0;
        for (i, a) in self.looks.iter().enumerate() {
            let Ok(at) = self.world.scene.body_pose(self.things[a.post].body) else {
                continue;
            };
            let post = post_at(at.position);
            variance += spread(a).powi(2);
            let later = self.looks[i + 1..].iter().filter(|b| b.post == a.post);
            for b in later.take_while(|b| b.frame < a.frame + 90) {
                let alike = fading::likeness(&post, wavelength, a.radar, b.radar);
                variance += 2.0 * spread(a) * spread(b) * alike;
            }
        }
        [
            share(|l| f64::from(u8::from(l.found))),
            share(|l| l.chance),
            3.0 * variance.sqrt() / n,
            n,
        ]
    }

    fn robot(&self) -> Transform {
        self.world
            .scene
            .body_pose(self.robot)
            .unwrap_or(Transform::IDENTITY)
    }

    /// One frame of each sensor in the weather of this moment.
    fn sense(&mut self) -> Result<()> {
        let weather = weather(self.time);
        let pose = self.robot();
        let scan = scan(pose.transform_point(LASER_AT));
        let laser = WeatherLaser::new(weather, LaserOptics::default(), 100 + self.frames)?;
        let clear = WeatherLaser::new(Weather::CLEAR, LaserOptics::default(), 100 + self.frames)?;
        let mut rays = RigidRays {
            scene: &self.world.scene,
            caster: &mut self.caster,
        };
        let out = cast_host(&scan, &mut rays)?;
        let truth = solids(&self.world)?;
        let robot = Some(self.robot);
        self.points.clear();
        self.false_points.clear();
        let mut in_clear_air = 0;
        let mut on_person = vec![0; self.things.len()];
        for (i, hit) in out.hits.iter().enumerate() {
            let (o, d) = (out.layout.origins[i], out.layout.directions[i]);
            let target = nearest(&truth, o, d).filter(|(t, k)| {
                *t < REACH && *t > 1.0 && truth[*k].body != robot && hit.t.is_finite()
            });
            let target = target.map(|(t, k)| {
                self.range_error = self.range_error.max((hit.t - t).abs());
                let thing = self
                    .things
                    .iter()
                    .position(|g| Some(g.body) == truth[k].body);
                let shine = if thing.is_some() { THINGS } else { GROUND };
                (t, shine * incidence(&truth[k], o + d * t, d), thing)
            });
            let beam = target.map(|(t, shine, _)| (t, shine));
            in_clear_air += usize::from(matches!(
                clear.receive(i as u64, beam),
                LaserReturn::Target { .. }
            ));
            match (laser.receive(i as u64, beam), target) {
                (LaserReturn::Target { .. }, Some((t, _, thing))) => {
                    self.points.push(o + d * t);
                    if let Some(g) = thing {
                        on_person[g] += 1;
                    }
                }
                (LaserReturn::Drop { range, .. } | LaserReturn::Fog { range, .. }, _) => {
                    self.false_points.push(o + d * range);
                }
                _ => {}
            }
        }

        self.radar
            .set_medium(weather.radio_medium(CARRIER, Polarization::Vertical));
        let mount = self
            .world
            .scene
            .body_index(self.robot)
            .ok_or("robot index")?;
        let radar_at = radar_pose(pose);
        let frame = self
            .radar
            .scan(&mut rays, radar_at, mount, &self.surfaces)?;
        self.detections = frame.detections.clone();
        let found: Vec<Vec3> = self
            .detections
            .iter()
            .map(|d| radar_at.transform_point(d.position))
            .collect();
        self.marks.sweep(found.iter().map(|&p| (p, 0.0)));

        let loss = 2e-3 * weather.radio_attenuation(CARRIER, Polarization::Vertical);
        let needed = 10.0
            * molla_sensors::radar::ca_threshold(CFAR_CELLS, self.radar.spec().cfar.false_alarm)
                .log10();
        let radar_sees = self
            .lone_post
            .iter()
            .take_while(|(distance, snr)| snr - loss * distance > needed)
            .last()
            .map_or(0.0, |p| p.0);
        let sees = [laser_finds(&laser), radar_sees];
        for (g, thing) in self.things.iter().enumerate().filter(|(_, g)| g.person) {
            let Ok(at) = self.world.scene.body_pose(thing.body) else {
                continue;
            };
            let off = (at.position - radar_at.position).with_y(0.0);
            let distance = off.length();
            let angle = off.z.atan2(off.x).abs();
            if angle > 0.7 || distance < 3.0 {
                continue;
            }
            let by_radar = found.iter().any(|p| {
                let q = (*p - at.position).with_y(0.0);
                q.x.abs() < 0.8 && q.z.abs() < 0.6 + 0.08 * distance
            });
            if self.frames > 0 && distance < 0.8 * sees[1] && self.alone(g, radar_at.position) {
                let post = post_at(at.position);
                let (spec, eye) = (self.radar.spec(), radar_at.position);
                self.looks.push(Look {
                    post: g,
                    frame: self.frames,
                    radar: eye,
                    chance: fading::chance(&post, spec, &frame, eye, Vec3::X * SPEED),
                    found: by_radar,
                });
            }
            self.recent[g].push(by_radar);
            let by_radar = self.recent[g].held();
            // The echo falls with the square of the gain and the fourth power of the distance.
            let aside = self.radar.spec().beam.power(angle, 0.0).sqrt();
            let reach = [sees[0], sees[1] * aside];
            for (k, seen) in [on_person[g] >= ENOUGH, by_radar].into_iter().enumerate() {
                if distance < 0.8 * reach[k] {
                    self.promised[k].0 += usize::from(seen);
                    self.promised[k].1 += 1;
                }
            }
        }
        let all = in_clear_air.max(1) as f64;
        let beams = f64::from(BEAMS * COLUMNS);
        self.history.push(Moment {
            time: self.time,
            left: self.points.len() as f64 / all,
            found: self.points.len() as f64 / beams,
            false_hits: self.false_points.len() as f64 / beams,
            sees,
        });
        self.frames += 1;
        Ok(())
    }

    fn sheet(&self) -> Panel {
        let ink = Color32::from_rgb(196, 206, 222);
        let mut sheet = Sheet::default().with_letters(20.0);
        let map = Area(0, 34, FULL.0, 436);
        let scale = FULL.0 as f64 / 64.0;
        let centre = self.robot().position;
        let at = |p: Vec3| {
            (
                (p.x - centre.x + 4.0) * scale,
                map.1 as f64 + 0.5 * map.3 as f64 + p.z * scale,
            )
        };
        for thing in &self.things {
            let Ok(pose) = self.world.scene.body_pose(thing.body) else {
                continue;
            };
            let corners: Vec<Vec3> = match thing.shape {
                ColliderGeometry::Cuboid { half_extents: h } => [
                    (-1.0, -1.0),
                    (1.0, -1.0),
                    (1.0, 1.0),
                    (-1.0, 1.0),
                    (-1.0, -1.0),
                ]
                .map(|(x, z)| pose.transform_point(Vec3::new(x * h.x, 0.0, z * h.z)))
                .to_vec(),
                ColliderGeometry::Cylinder { radius, .. } => (0..=16)
                    .map(|k| TAU * f64::from(k) / 16.0)
                    .map(|a| pose.position + Vec3::new(a.cos(), 0.0, a.sin()) * radius.max(0.35))
                    .collect(),
                _ => Vec::new(),
            };
            for pair in corners.windows(2) {
                sheet.line(map, at(pair[0]), at(pair[1]), 2.0, thing.colour);
            }
        }
        let on_chart = |c: Color32| tone::readable(c, tone::GROUND, tone::LINE);
        let mut dot = |p: Vec3, size: f64, colour: Color32| {
            let (x, y) = at(p);
            sheet.line(map, (x - 0.5, y), (x + 0.5, y), size, colour);
        };
        for p in &self.points {
            dot(*p, 2.0, on_chart(palette::TEAL));
        }
        for p in &self.false_points {
            dot(*p, 3.0, palette::CORAL);
        }
        for mark in self.marks.iter() {
            dot(mark.at, 12.0 * mark.size(), on_chart(palette::VIOLET));
        }
        let half = Vec3::new(BODY.x, 0.0, BODY.z);
        sheet.line(
            map,
            at(centre - half.with_z(0.0)),
            at(centre + half.with_z(0.0)),
            2.0 * half.z * scale,
            palette::GRAPHITE,
        );
        sheet.outline(map, tone::FRAME);
        sheet.text(8, 6, "laser points", palette::TEAL);
        sheet.text(210, 6, "false laser points", palette::CORAL);
        sheet.text(480, 6, "radar points", palette::VIOLET);

        let plots: [(usize, f64, &[f64], [(&str, Color32); 2]); 2] = [
            (
                530,
                100.0,
                &[0.0, 50.0, 100.0],
                [
                    ("laser beams on target (%)", palette::TEAL),
                    ("beams with a false point (%)", palette::CORAL),
                ],
            ),
            (
                758,
                80.0,
                &[0.0, 20.0, 40.0, 60.0, 80.0],
                [
                    ("post found by laser up to (m)", palette::TEAL),
                    ("by radar up to (m)", palette::VIOLET),
                ],
            ),
        ];
        for (k, (top, high, ticks, names)) in plots.into_iter().enumerate() {
            let area = Area(56, top, 844, 154);
            let axes = Axes {
                x: (0.0, SPEC.seconds),
                y: (0.0, high),
                x_ticks: &[0.0, 4.0, 8.0, 12.0, 16.0],
                y_ticks: ticks,
            };
            let to = sheet.axes(area, &axes);
            for (side, (name, colour)) in names.into_iter().enumerate() {
                let value = |m: &Moment| match (k, side) {
                    (0, 0) => 100.0 * m.found,
                    (0, _) => 100.0 * m.false_hits,
                    (_, side) => m.sees[side],
                };
                let line = self.history.iter().map(|m| (m.time, value(m)));
                sheet.curve(area, &to, line, 3.0, colour);
                sheet.text(56 + 420 * side, top - 32, name, colour);
            }
        }
        sheet.text(700, 6, "seen from above", ink);
        sheet.into_panel("what laser and radar find ahead of the robot")
    }

    /// Falling drops as short lines, more of them in heavier rain.
    fn draw_rain(&self, canvas: &mut Canvas, rate: f64) {
        const BOX: Vec3 = Vec3::new(30.0, 8.0, 22.0);
        const FALL: f64 = 6.5;
        let count = (14.0 * rate) as u64;
        for i in 0..count {
            let mut rng = SensorRng::stream(77, i);
            let (x, y, z) = (rng.uniform(), rng.uniform(), rng.uniform());
            let height = (y * BOX.y - FALL * self.time).rem_euclid(BOX.y);
            let at = Vec3::new(
                self.robot().position.x - 6.0 + x * BOX.x,
                height,
                (z - 0.5) * BOX.z,
            );
            canvas.rod(at, at + Vec3::Y * 0.28, 0.012, 4, palette::SKY);
        }
    }
}

/// Reference cells of the radar's detector.
const CFAR_CELLS: usize = 200;

impl Scene for Drive {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        let pose = robot_pose(self.time);
        self.world.scene.set_body_pose(self.robot, pose)?;
        self.world
            .scene
            .set_body_velocity(self.robot, SpatialVector::new(Vec3::X * SPEED, Vec3::ZERO))?;
        self.sense()
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        let weather = weather(self.time);
        let pose = self.robot();
        canvas.focus = Some(Vec3::new(pose.position.x + 9.0, 0.6, 0.0));
        canvas.fog = weather.visibility.is_finite().then_some(Fog {
            centre: pose.transform_point(LASER_AT),
            visibility: weather.visibility,
        });
        for thing in &self.things {
            let Ok(at) = self.world.scene.body_pose(thing.body) else {
                continue;
            };
            let colour = thing.colour;
            match thing.shape {
                ColliderGeometry::Cuboid { half_extents } => {
                    canvas.cuboid(at, half_extents, colour);
                }
                ColliderGeometry::Cylinder {
                    half_height,
                    radius,
                } => {
                    let up = Vec3::Y * half_height;
                    canvas.cylinder(at.position - up, at.position + up, radius, colour);
                }
                _ => {}
            }
        }
        canvas.cuboid(pose, BODY, palette::LIME);
        for (x, z) in [(-0.45, -1.0), (0.45, -1.0), (-0.45, 1.0), (0.45, 1.0)] {
            let hub = pose.position + Vec3::new(x, -0.3, z * (BODY.z + 0.12));
            let half = Vec3::Z * 0.1;
            canvas.cylinder(hub - half, hub + half, 0.32, palette::GRAPHITE);
        }
        let head = pose.transform_point(LASER_AT);
        canvas.cylinder(head - Vec3::Y * 0.7, head, 0.04, palette::STEEL);
        canvas.cylinder(
            head - Vec3::Y * 0.1,
            head + Vec3::Y * 0.1,
            0.12,
            palette::TEAL,
        );
        let face = Transform::from_translation(pose.transform_point(RADAR_AT));
        canvas.cuboid(face, Vec3::new(0.05, 0.1, 0.16), palette::VIOLET);

        for p in &self.points {
            canvas.spark(*p, 0.045, palette::TEAL);
        }
        for p in &self.false_points {
            canvas.spark(*p, 0.06, palette::CORAL);
        }
        for mark in self.marks.iter() {
            canvas.spark(mark.at.with_y(0.9), 0.3 * mark.size(), palette::VIOLET);
        }
        self.draw_rain(canvas, weather.rain_mm_per_h);
        canvas.text(format!(
            "rain            {:4.0} mm/h",
            weather.rain_mm_per_h
        ));
        canvas.text(match weather.visibility < 2000.0 {
            true => format!("sight in fog    {:4.0} m", weather.visibility),
            false => "sight in fog    over 2 km".to_string(),
        });
        canvas.text("radar: echoes of the rain itself left out");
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
        let share = |(seen, all): (usize, usize)| 100.0 * seen as f64 / all.max(1) as f64;
        let [found, expected, band, sweeps] = self.found_and_expected();
        let (Some(first), Some(last)) = (self.history.first(), self.history.last()) else {
            return Vec::new();
        };
        vec![
            Check::at_most(
                "laser range off the closed form",
                1000.0 * self.range_error,
                0.1,
                "mm",
            ),
            Check::at_least(
                "laser points left before the rain",
                100.0 * first.left,
                100.0,
                "%",
            ),
            Check::at_most(
                "laser points left in the thick fog",
                100.0 * last.left,
                60.0,
                "%",
            ),
            Check::at_most(
                "radar reach lost to rain and fog",
                first.sees[1] - last.sees[1],
                6.0,
                "m",
            ),
            Check::at_least(
                "posts within the laser's distance that it finds",
                share(self.promised[0]),
                90.0,
                "%",
            ),
            Check::at_least(
                "radar sweeps over a post alone in its range",
                sweeps,
                500.0,
                "",
            ),
            Check::at_most(
                format!(
                    "found {:.1} % of them, calculated {:.1} %, apart",
                    100.0 * found,
                    100.0 * expected
                ),
                100.0 * (found - expected).abs(),
                100.0 * band,
                "points",
            ),
            Check::at_least(
                "posts within the radar's distance that it finds in 3 of 5 sweeps",
                share(self.promised[1]),
                90.0,
                "%",
            ),
        ]
    }
}
