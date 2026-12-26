use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Sheet};
use molla_core::BodyId;
use molla_sensors::echo::{EchoSurfaces, MaterialClass, Medium};
use molla_sensors::sonar::{ImagingSonarSpec, SideScan, SideScanLines};
use molla_sensors::{CpuRaycaster, RigidRays};
use molla_sim::runtime::ColliderDesc;
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "sonar_seabed",
    about: "A survey vehicle sweeps a seabed in three lanes and stitches its side-scan into a map.",
    look_for: "each pass adds a strip to the map on the right and fills the blind band under the previous one; the wreck, the pipe, the rocks and the posts stand out bright with black shadows pointing away from the vehicle, and the measured shadow lengths give the height of each post.",
    view: View::Orbit {
        start: camera([0.0, -2.0, 0.0], 32.0, 0.45, 0.72),
        rate: 0.03,
    },
    seconds: 15.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const ALTITUDE: f64 = 3.5;
const SPEED: f64 = 2.0;
/// Pings per video frame, each one video frame of vehicle time apart.
const PINGS: usize = 4;
const LANE: f64 = 7.0;
/// Half length of a lane (m).
const RUN: f64 = 14.0;
const DEPRESSION: f64 = 0.6;
const REACH: f64 = 18.0;
/// Seabed mapped: half size along the lanes and across them (m), and the cell size.
const MAP: (f64, f64) = (14.0, 13.5);
const CELL: f64 = 0.06;
/// Echo contrast against bare sand that counts as shadow (dB).
const SHADOW: f64 = -9.0;
const BAND: f64 = 1.0 / 8.0;
/// Posts: position, radius, height.
const POSTS: [(f64, f64, f64, f64); 4] = [
    (-8.0, -3.2, 0.22, 1.0),
    (3.0, 3.6, 0.22, 1.4),
    (9.5, -3.6, 0.22, 0.8),
    (-3.5, 10.2, 0.22, 1.2),
];

/// Echo profile across one post, gathered from the pings that cross it in one lane.
struct Profile {
    post: usize,
    lane: usize,
    near: f64,
    power: Vec<f64>,
    pings: usize,
}

struct Survey {
    world: RigidWorld,
    surfaces: EchoSurfaces,
    caster: CpuRaycaster,
    sonar: SideScan,
    time: f64,
    pose: Transform,
    lane: Option<usize>,
    /// Bare-sand level at each range bin (dB).
    sand: Vec<f64>,
    start: f64,
    step: f64,
    /// Contrast and the ground range it was seen at, per map cell.
    map: Vec<(f32, f32)>,
    size: (usize, usize),
    last: Option<SideScanLines>,
    strips: Vec<Vec<f32>>,
    profiles: Vec<Profile>,
    colours: Vec<(BodyHandle, Color32)>,
    pings: usize,
}

/// Vehicle position, heading and lane at survey time `t`; no lane while turning.
fn route(t: f64) -> (Vec3, f64, Option<usize>) {
    let line = 2.0 * RUN / SPEED;
    let radius = 0.5 * LANE;
    let turn = PI * radius / SPEED;
    let lane = ((t / (line + turn)) as usize).min(2);
    let s = t - lane as f64 * (line + turn);
    let z = (lane as f64 - 1.0) * LANE;
    let side = if lane % 2 == 0 { 1.0 } else { -1.0 };
    let heading = if lane % 2 == 0 { 0.0 } else { PI };
    if s <= line || lane == 2 {
        let x = side * (s * SPEED - RUN);
        return (
            Vec3::new(x, ALTITUDE, z),
            heading,
            (s <= line).then_some(lane),
        );
    }
    let a = (s - line) * SPEED / radius;
    let at = Vec3::new(
        side * (RUN + radius * a.sin()),
        ALTITUDE,
        z + radius * (1.0 - a.cos()),
    );
    (at, heading - side * a, None)
}

/// Sensor frame (ahead +X, left +Y, up +Z) of a Z-up vehicle mapped into the Y-up world.
fn mounted(at: Vec3, heading: f64) -> Transform {
    Transform::new(
        at,
        Quat::from_rotation_y(heading) * Quat::from_rotation_x(-0.5 * PI),
    )
}

fn build() -> Result<Box<dyn Scene>> {
    let sonar_spec = ImagingSonarSpec {
        fov: [0.8f64.to_radians(), 50f64.to_radians()],
        rays_per_beam: [3, 1100],
        bins: 400,
        max_range: REACH,
        ..ImagingSonarSpec::side_scan()
    };
    let wave = Medium::SEA.wave();
    let sand = EchoSurfaces::of_class(MaterialClass::Sand, wave, sonar_spec.frequency);
    let mut surfaces = sand.clone();
    let mut caster = CpuRaycaster::default();

    // Mean level of bare sand per range bin
    let mut bare = RigidWorld::new()?;
    rigid::ground(&mut bare, 0.0)?;
    let mut sonar = SideScan::new(sonar_spec.clone(), DEPRESSION, 90)?;
    let mut power = vec![0.0; sonar_spec.bins as usize];
    let trials = 60;
    for i in 0..trials {
        let mut query = RigidRays {
            scene: &bare.scene,
            caster: &mut caster,
        };
        let pose = mounted(Vec3::new(0.37 * f64::from(i), ALTITUDE, 0.0), 0.0);
        let lines = sonar.ping(&mut query, pose, BodyId::NONE, &sand)?;
        for (k, sum) in power.iter_mut().enumerate() {
            *sum += 10f64.powf(0.1 * lines.port[k]) + 10f64.powf(0.1 * lines.starboard[k]);
        }
    }
    let level = power
        .iter()
        .map(|p| 10.0 * (p / f64::from(2 * trials)).log10())
        .collect();

    // Wreck, pipe, rocks and posts
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.0)?;
    let mut colours = Vec::new();
    let mut place =
        |pose: Transform, geometry: ColliderGeometry, class: MaterialClass, colour| -> Result<()> {
            let body = rigid::fixed(&mut world, pose)?;
            let mut desc = ColliderDesc::new(geometry);
            desc.parent = Some(body);
            let handle = world.scene.insert_collider(desc)?;
            let id = world
                .scene
                .collider_index(handle)
                .ok_or("collider index")?
                .0;
            surfaces.set(id, class.material(wave, sonar_spec.frequency));
            colours.push((body, colour));
            Ok(())
        };
    let metal = MaterialClass::Metal;
    let wreck = Transform::new(Vec3::new(3.5, 0.0, 9.0), Quat::from_rotation_y(0.35));
    let hull = [
        (Vec3::new(0.0, 0.45, 0.0), Vec3::new(3.0, 0.45, 0.9), 0.0),
        (
            Vec3::new(3.0, 0.4, 0.0),
            Vec3::new(0.64, 0.4, 0.64),
            0.25 * PI,
        ),
        (Vec3::new(-1.7, 1.2, 0.0), Vec3::new(0.7, 0.32, 0.6), 0.0),
        (Vec3::new(0.9, 1.5, 0.0), Vec3::new(0.06, 0.62, 0.06), 0.0),
    ];
    for (at, half, turn) in hull {
        let pose = wreck.compose(&Transform::new(at, Quat::from_rotation_y(turn)));
        place(
            pose,
            ColliderGeometry::Cuboid { half_extents: half },
            metal,
            palette::BRICK,
        )?;
    }
    let pipe = Transform::new(
        Vec3::new(-10.6, 0.25, 4.6),
        Quat::from_rotation_y(0.5) * Quat::from_rotation_x(0.5 * PI),
    );
    let geometry = ColliderGeometry::Cylinder {
        half_height: 5.5,
        radius: 0.25,
    };
    place(pipe, geometry, metal, palette::AMBER)?;
    for (x, z, r) in [
        (-1.5, -10.4, 0.9),
        (0.2, -11.2, 0.6),
        (-2.9, -11.4, 0.5),
        (10.5, 4.2, 0.6),
        (-10.5, -9.8, 0.55),
        (7.0, -10.0, 0.45),
    ] {
        let at = Transform::from_translation(Vec3::new(x, 0.25 * r, z));
        place(
            at,
            ColliderGeometry::Ball { radius: r },
            MaterialClass::Rock,
            palette::STEEL,
        )?;
    }
    for (x, z, radius, height) in POSTS {
        let geometry = ColliderGeometry::Cylinder {
            half_height: 0.5 * height,
            radius,
        };
        let at = Transform::from_translation(Vec3::new(x, 0.5 * height, z));
        place(at, geometry, MaterialClass::Concrete, palette::IVORY)?;
    }
    let size = ((2.0 * MAP.0 / CELL) as usize, (2.0 * MAP.1 / CELL) as usize);
    let bins = sonar_spec.bins as usize;
    let mut survey = Survey {
        world,
        surfaces,
        caster,
        sonar: SideScan::new(sonar_spec.clone(), DEPRESSION, 91)?,
        time: 0.0,
        pose: Transform::IDENTITY,
        lane: Some(0),
        sand: level,
        start: sonar_spec.min_range,
        step: sonar_spec.bin_width(),
        map: vec![(f32::NAN, f32::INFINITY); size.0 * size.1],
        size,
        last: None,
        strips: Vec::new(),
        profiles: profiles(bins),
        colours,
        pings: 0,
    };
    survey.ping()?;
    Ok(Box::new(survey))
}

/// Post crossings whose whole shadow falls inside the swath.
fn profiles(bins: usize) -> Vec<Profile> {
    let mut all = Vec::new();
    for (post, &(_, z, radius, height)) in POSTS.iter().enumerate() {
        for lane in 0..3 {
            let near = (z - (lane as f64 - 1.0) * LANE).abs() - radius;
            if near > blind() + 0.3 && shadow_end(near + 2.0 * radius, height) < 15.0 {
                all.push(Profile {
                    post,
                    lane,
                    near,
                    power: vec![0.0; bins],
                    pings: 0,
                });
            }
        }
    }
    all
}

/// Ground range where the swath begins.
fn blind() -> f64 {
    ALTITUDE / (DEPRESSION + 25f64.to_radians()).tan()
}

/// Ground range where the shadow of an edge at `range` and `height` ends.
fn shadow_end(range: f64, height: f64) -> f64 {
    range * ALTITUDE / (ALTITUDE - height)
}

impl Survey {
    fn slant(&self, bin: usize) -> f64 {
        self.start + bin as f64 * self.step
    }

    /// Flat-seabed ground range of a bin.
    fn ground(&self, bin: usize) -> Option<f64> {
        let square = self.slant(bin).powi(2) - ALTITUDE * ALTITUDE;
        (square > 0.0).then(|| square.sqrt())
    }

    /// One ping at the current time, laid onto the map while on a lane.
    fn ping(&mut self) -> Result<()> {
        let (at, heading, lane) = route(self.time);
        self.pose = Transform::new(at, Quat::from_rotation_y(heading));
        self.lane = lane;
        let Some(lane) = lane else {
            self.last = None;
            return Ok(());
        };
        let mut query = RigidRays {
            scene: &self.world.scene,
            caster: &mut self.caster,
        };
        let lines = self.sonar.ping(
            &mut query,
            mounted(at, heading),
            BodyId::NONE,
            &self.surfaces,
        )?;
        self.sonar.waterfall.clear();
        self.pings += 1;
        let left = self.pose.rotation * -Vec3::Z;
        for (line, side) in [(&lines.port, 1.0), (&lines.starboard, -1.0)] {
            self.lay(line, at, left * side);
            self.gather(line, at, left.z * side, lane);
        }
        let contrast = |line: &[f64]| -> Vec<f32> {
            line.iter()
                .zip(&self.sand)
                .map(|(l, s)| (l - s) as f32)
                .collect()
        };
        let mut strip = contrast(&lines.port);
        strip.reverse();
        strip.extend(contrast(&lines.starboard));
        self.strips.push(strip);
        self.last = Some(lines);
        Ok(())
    }

    /// Write one line into the map cells it is the closest look at.
    fn lay(&mut self, line: &[f64], at: Vec3, out: Vec3) {
        let first = blind();
        let cells = ((REACH * REACH - ALTITUDE * ALTITUDE).sqrt() / CELL) as usize;
        for k in 0..cells {
            let g = (k as f64 + 0.5) * CELL;
            let bin = ((g.hypot(ALTITUDE) - self.start) / self.step).round() as usize;
            if g < first || bin >= line.len() {
                continue;
            }
            let p = at + out * g;
            let row = (p.z + MAP.1) / CELL;
            let along = (p.x + MAP.0) / CELL;
            let reach = 0.5 * SPEED / 30.0 / CELL;
            let columns = (along - reach).floor() as i64..=(along + reach).floor() as i64;
            for column in columns {
                if row < 0.0
                    || row >= self.size.1 as f64
                    || !(0..self.size.0 as i64).contains(&column)
                {
                    continue;
                }
                let cell = &mut self.map[row as usize * self.size.0 + column as usize];
                if g as f32 <= cell.1 {
                    *cell = ((line[bin] - self.sand[bin]) as f32, g as f32);
                }
            }
        }
    }

    /// Add a line to the profile of every post it crosses near the post's axis.
    fn gather(&mut self, line: &[f64], at: Vec3, out_z: f64, lane: usize) {
        for profile in self.profiles.iter_mut().filter(|p| p.lane == lane) {
            let (x, z, radius, _) = POSTS[profile.post];
            if (at.x - x).abs() < 0.45 * radius && (z - at.z) * out_z > 0.0 {
                for (sum, (level, sand)) in
                    profile.power.iter_mut().zip(line.iter().zip(&self.sand))
                {
                    *sum += 10f64.powf(0.1 * (level - sand));
                }
                profile.pings += 1;
            }
        }
    }

    /// Ground ranges where the shadow behind a post begins and ends in its profile.
    fn measure(&self, profile: &Profile) -> Option<f64> {
        let from = (0..profile.power.len())
            .find(|&k| self.ground(k).is_some_and(|g| g > profile.near + 0.1))?;
        let count = profile.pings.max(1) as f64;
        let dark = |k: usize| 10.0 * (profile.power[k] / count).max(1e-30).log10() < SHADOW;
        let begin = (from..profile.power.len()).find(|&k| dark(k) && dark(k + 1) && dark(k + 2))?;
        let end = (begin..profile.power.len()).find(|&k| !dark(k))?;
        self.ground(end)
    }

    /// Post, true height and height from the shadow, for every finished crossing.
    fn heights(&self) -> Vec<(usize, f64, f64)> {
        self.profiles
            .iter()
            .filter(|p| p.pings > 0 && self.lane != Some(p.lane))
            .map(|p| {
                let (_, _, radius, height) = POSTS[p.post];
                let far = p.near + 2.0 * radius;
                let found = self
                    .measure(p)
                    .map_or(f64::INFINITY, |end| ALTITUDE * (1.0 - far / end));
                (p.post, height, found)
            })
            .collect()
    }

    /// Slant range where the bare-sand level first comes within 10 dB of its peak.
    fn first_echo(&self) -> f64 {
        let peak = self.sand.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let first = self.sand.iter().position(|&l| l > peak - 10.0);
        first.map_or(f64::NAN, |bin| self.slant(bin))
    }

    /// Share of the mapped seabed with an echo.
    fn covered(&self) -> f64 {
        self.map.iter().filter(|c| c.1.is_finite()).count() as f64 / self.map.len() as f64
    }

    /// Contrast of the map near a point against bare sand, mean power in dB.
    fn contrast(&self, x: f64, z: f64, half: f64) -> f64 {
        let (mut sum, mut count) = (0.0, 0.0);
        for (k, cell) in self.map.iter().enumerate() {
            let px = (k % self.size.0) as f64 * CELL - MAP.0;
            let pz = (k / self.size.0) as f64 * CELL - MAP.1;
            if (px - x).abs() < half && (pz - z).abs() < half && cell.1.is_finite() {
                sum += 10f64.powf(0.1 * f64::from(cell.0));
                count += 1.0;
            }
        }
        10.0 * (sum / f64::max(count, 1.0)).max(1e-30).log10()
    }

    fn sheet(&self) -> Panel {
        let ink = Color32::from_rgb(214, 220, 230);
        let mut sheet = Sheet::default();
        let (w, h) = (916, 884 - 184);
        let colour = |c: f32| {
            if c.is_nan() {
                panel::EMPTY
            } else {
                copper((f64::from(c) + 16.0) / 32.0)
            }
        };
        let pixels: Vec<Color32> = (0..w * h)
            .map(|k| {
                let i = (k % w) * self.size.0 / w;
                let j = (k / w) * self.size.1 / h;
                colour(self.map[j * self.size.0 + i].0)
            })
            .collect();
        let area = Area(0, 0, w, h);
        sheet.image(area, (w, h), &pixels);
        let at = |p: Vec3| {
            (
                (p.x + MAP.0) / (2.0 * MAP.0) * w as f64,
                (p.z + MAP.1) / (2.0 * MAP.1) * h as f64,
            )
        };
        let p = self.pose.position;
        let ahead = self.pose.rotation * Vec3::X;
        let across = self.pose.rotation * Vec3::Z;
        sheet.line(
            area,
            at(p - ahead * 0.5),
            at(p + ahead * 0.5),
            9.0,
            palette::TEAL,
        );
        if self.lane.is_some() {
            sheet.line(
                area,
                at(p - across * 16.0),
                at(p + across * 16.0),
                1.0,
                palette::TEAL,
            );
        }
        for (post, truth, found) in self.heights() {
            let (x, z, ..) = POSTS[post];
            let (px, py) = at(Vec3::new(x, 0.0, z));
            let line = format!("{found:.2} m ({truth:.1})");
            sheet.note(
                (px as usize + 14).min(w - 150),
                (py as usize).saturating_sub(30),
                line,
                palette::LIME,
            );
        }
        sheet.note(
            12,
            10,
            "stitched map, 28 x 27 m; green = post height from its shadow (true)",
            ink,
        );

        // Raw waterfall, newest ping on the right
        let (top, tall) = (744, 210);
        let area = Area(0, top, w, tall);
        let empty = Vec::new();
        let pixels: Vec<Color32> = (0..w * tall)
            .map(|k| {
                let back = (w - 1 - k % w) / 2;
                let strip = self
                    .strips
                    .len()
                    .checked_sub(back + 1)
                    .map_or(&empty, |i| &self.strips[i]);
                let j = (k / w) * strip.len() / tall;
                strip.get(j).map_or(panel::EMPTY, |&c| colour(c))
            })
            .collect();
        sheet.image(area, (w, tall), &pixels);
        sheet.text(12, 712, "raw side-scan, newest ping on the right", ink);
        sheet.into_panel("what the side-scan sonar builds")
    }
}

/// Black through copper to pale yellow.
fn copper(t: f64) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    if t < 0.6 {
        palette::mix(Color32::BLACK, palette::BRICK, t / 0.6)
    } else {
        palette::mix(palette::BRICK, palette::IVORY, (t - 0.6) / 0.4)
    }
}

impl Scene for Survey {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..PINGS {
            self.time += dt;
            self.ping()?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let sand = Color32::from_rgb(150, 128, 92);
        let bed = Transform::from_translation(Vec3::Y * 0.004);
        canvas.cuboid(bed, Vec3::new(MAP.0 + 3.0, 0.004, MAP.1 + 1.0), sand);
        rigid::draw_colliders(&self.world, canvas, |body| {
            self.colours.iter().find(|c| c.0 == body).map(|c| c.1)
        });

        // Vehicle: hull, nose, tail fins and transducers
        let frame = self.pose;
        let at = |x: f64, y: f64, z: f64| frame.transform_point(Vec3::new(x, y, z));
        canvas.capsule(at(-0.9, 0.0, 0.0), at(0.9, 0.0, 0.0), 0.26, palette::TEAL);
        canvas.cylinder(
            at(-1.35, 0.0, 0.0),
            at(-1.2, 0.0, 0.0),
            0.2,
            palette::GRAPHITE,
        );
        let fin = |y: f64, z: f64| Transform::new(at(-1.05, y, z), frame.rotation);
        for s in [-1.0, 1.0] {
            canvas.cuboid(
                fin(0.0, 0.36 * s),
                Vec3::new(0.14, 0.02, 0.18),
                palette::AMBER,
            );
            canvas.cuboid(
                fin(0.36 * s, 0.0),
                Vec3::new(0.14, 0.18, 0.02),
                palette::AMBER,
            );
            let strip = Transform::new(at(0.2, -0.12, 0.22 * s), frame.rotation);
            canvas.cuboid(strip, Vec3::new(0.45, 0.05, 0.03), palette::GRAPHITE);
        }

        // Fans and the stripe of seabed they hear, coloured by echo
        if let Some(lines) = &self.last {
            let head = self.pose.position;
            let left = self.pose.rotation * -Vec3::Z;
            for (line, side) in [(&lines.port, 1.0), (&lines.starboard, -1.0)] {
                let foot = |g: f64| (head + left * (side * g)).with_y(0.03);
                for g in [blind(), 14.0] {
                    canvas.beam(head, foot(g), 0.02, palette::TEAL);
                }
                let mut g = blind();
                while g < 14.0 {
                    let bin = ((g.hypot(ALTITUDE) - self.start) / self.step) as usize;
                    let level = (line[bin] - self.sand[bin] + 16.0) / 32.0;
                    canvas.beam(foot(g), foot(g + BAND), 0.05, copper(level));
                    g += BAND;
                }
            }
        }
        canvas.text(format!(
            "survey time {:5.1} s, shown {PINGS}x faster",
            self.time
        ));
        canvas.text(format!("pings       {:5}", self.pings));
        canvas.text(format!("mapped      {:5.1} %", 100.0 * self.covered()));
        canvas.panel(self.sheet());
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.iter().all(|l| l.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let heights = self.heights();
        let worst = heights
            .iter()
            .map(|(_, truth, found)| (truth - found).abs())
            .fold(0.0, f64::max);
        let bare = self.contrast(12.0, -6.0, 0.8);
        let (x, z, radius, _) = POSTS[3];
        let shadow = self.contrast(x, z + radius + 0.8, 0.12);
        vec![
            Check::at_most(
                "worst post height from its shadow",
                100.0 * worst,
                8.0,
                "cm error",
            ),
            Check::at_least(
                "posts measured from a shadow",
                heights.len() as f64,
                6.0,
                "crossings",
            ),
            Check::at_most(
                "first seabed echo off the swath edge",
                100.0 * (self.first_echo() - ALTITUDE.hypot(blind())).abs(),
                15.0,
                "cm",
            ),
            Check::at_most("bare sand off its calibrated level", bare.abs(), 1.0, "dB"),
            Check::at_most(
                "level inside a post's shadow",
                shadow,
                -12.0,
                "dB over sand",
            ),
            Check::at_least("seabed mapped", 100.0 * self.covered(), 97.0, "%"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_is_continuous_and_covers_three_lanes() {
        let mut last = route(0.0).0;
        let mut lanes = [false; 3];
        for i in 1..5600 {
            let (p, _, lane) = route(f64::from(i) * 0.01);
            assert!((p - last).length() < 1.01 * SPEED * 0.01);
            last = p;
            if let Some(k) = lane {
                lanes[k] = true;
            }
        }
        assert_eq!(lanes, [true; 3]);
    }

    #[test]
    fn heading_follows_the_route() {
        for i in 0..550 {
            let t = f64::from(i) * 0.1;
            let step = (route(t + 1e-4).0 - route(t).0).normalize();
            let ahead = Quat::from_rotation_y(route(t).1) * Vec3::X;
            assert!(step.dot(ahead) > 0.99, "at {t}");
        }
    }
}
