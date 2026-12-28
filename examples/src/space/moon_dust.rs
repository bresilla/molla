//! One wheel with bars dips into a bed of dust and throws it, once under Moon and once under
//! Earth gravity. Wheel, bed and motion are the same in both lanes, and neither has air. The dust
//! is a `molla-granular` medium, the wheel a collider on a set path.

use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, Sand, draw_tray};
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::robots::kit;
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId, SdfGrid, SdfId,
};
use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "moon_dust",
    about: "The same wheel throws the same dust on the Moon and on Earth. No air in either lane.",
    look_for: "each dip of the wheel throws a fan of dust in the colours of the layers it comes from; a grain that leaves at the same speed climbs six times as high on the Moon and hangs there, while on Earth it is down at once; without air every free grain follows its own arc.",
    view: View::Fixed(camera([3.3, 0.55, 0.1], 7.6, 0.0, 0.40)),
    seconds: 17.0,
    limits: Limits {
        budget: 1200.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

/// The film runs this many times slower than it happens.
const SLOWER: f64 = 2.0;
/// Times in one frame at which the grains are read, and moves of the wheel between two of them.
const READS: usize = 2;
const MOVES: usize = 2;
const CELL: f32 = 0.015;
/// Room for the dust along the way, its height and its width (m).
const ROOM: Vec3 = Vec3::new(6.4, 2.6, 0.6);
/// Height of the board at the end of the room that the farthest dust hits (m).
const BOARD: f64 = 0.6;
/// Start and end of the bed along the way (m).
const BED: (f64, f64) = (0.9, 6.1);
/// Thickness of one coloured layer (m), and the layers from the bottom up.
const LAYER: f64 = 0.0375;
const LAYERS: [Color32; 6] = [
    palette::BRICK,
    palette::SKY,
    palette::ROSE,
    palette::LIME,
    palette::TEAL,
    palette::AMBER,
];
const DEPTH: f64 = LAYER * LAYERS.len() as f64;
/// Lowest layers that also cover the tray in front of the bed, where the far dust lands.
const CARPET: usize = 2;
/// Middle of the lanes across the way (m).
const LANES: [f64; 2] = [-1.15, 1.15];
const NAMES: [&str; 2] = ["Moon", "Earth"];
const GRAVITY: [f64; 2] = [1.62, 9.81];
/// Colours of the lanes: trays, wheels, names and lines.
const TINTS: [Color32; 2] = [palette::VIOLET, palette::CORAL];
/// Bulk density (kg/m^3), friction angle (deg) and cohesion (Pa) of the dust.
const DENSITY: f32 = 1500.0;
const FRICTION: f32 = 40.0;
const COHESION: f32 = 300.0;

/// Radius of the wheel drum, height and half thickness of the bars on it, and the width (m).
const DRUM: f64 = 0.25;
const BAR: f64 = 0.05;
const THICK: f64 = 0.02;
const WIDTH: f64 = 0.2;
const BARS: usize = 9;
const TIP: f64 = DRUM + BAR;
/// Speed of the bar tips (m/s) and the time in which it is reached (s).
const SPEED: f64 = 4.0;
const RISE: f64 = 0.4;
/// Place of the first dip, way to the next (m), time from one to the next (s) and their number.
const FIRST: f64 = 4.0;
const NEXT: f64 = 0.45;
const EVERY: f64 = 1.8;
const DIPS: f64 = 4.0;
/// Depth of the bar tips at the bottom of a dip and their height above the bed between dips (m).
const DEEP: f64 = 0.13;
const CLEAR: f64 = 0.01;
/// Times within a dip at which the wheel starts down, is down, starts up, is up, and moves on (s).
const PATH: [f64; 5] = [0.1, 0.55, 0.75, 1.05, 1.8];

/// Height above the bed at which a grain counts as thrown, and at which it can count as free (m).
const THROWN: f64 = 1.5 * CELL as f64;
const FREE: f64 = 4.0 * CELL as f64;
/// Cells along each axis within which a free grain has no other.
const APART: i32 = 3;
/// Distance of a free grain from the wheel and from the ends of the room (m).
const MARGIN: f64 = 4.0 * CELL as f64;
/// Readings a grain has been alone for before its flight counts.
const CALM: u32 = 3;
/// Shortest free flight (s) and slowest climb (m/s) that are compared.
const FLIGHT: f64 = 0.1;
const CLIMB: f64 = 0.2;
/// Grains that fly higher than the height the dust is said to reach.
const CREST: usize = 20;
/// Fewest free flights and tops that are compared in each lane.
const ARCS: [f64; 2] = [220.0, 15.0];
const TOPS: [f64; 2] = [37.0, 8.0];
/// Edge of the cubes in which the density of landed dust is counted, and where the ground that the
/// wheel itself moves begins (m).
const CUBE: f64 = 2.0 * CELL as f64;
const STIRRED: f64 = FIRST - 2.0 * TIP;

/// A grain since no other is near it.
struct Loner {
    time: f64,
    at: Vec3,
    velocity: Vec3,
    last: Vec3,
    /// Largest distance from the parabola, and the way flown (m).
    miss: f64,
    way: f64,
    top: f64,
    span: f64,
    falling: bool,
    /// Way over the ground when it is back at the height it started from (m).
    range: Option<f64>,
}

/// What the free grains of one lane showed.
#[derive(Clone, Default)]
struct Flights {
    /// Distance from the parabola as a share of the way.
    misses: Vec<f64>,
    /// Climbing speed when free (m/s) and height gained from there (m).
    tops: Vec<(f64, f64)>,
    /// Range as a share of the theory.
    ranges: Vec<f64>,
}

struct Lane {
    gravity: f64,
    middle: f64,
    sand: Sand,
    wheel: SdfId,
    hub: Vec3,
    turn: f64,
    /// Height of the bed before the start (m).
    surface: f64,
    /// Readings that grains without company have been so.
    calm: HashMap<u32, u32>,
    free: HashMap<u32, Loner>,
    flights: Flights,
    /// Grains that have been thrown.
    flown: HashSet<u32>,
    /// Time and height that the dust reaches over the bed then (m).
    crest: Vec<(f64, f64)>,
    /// Impulse of the dust on ground and wheel, and upward momentum of the dust at the start.
    push: f64,
    start: f64,
}

struct Bench {
    lanes: [Lane; 2],
    time: f64,
}

fn vec3(v: [f32; 3]) -> Vec3 {
    Vec3::from(v.map(f64::from))
}

/// Signed distance to the wheel, its axle along z.
fn wheel_sdf(p: Vec3) -> f64 {
    let r = p.x.hypot(p.y);
    let (a, b) = (r - DRUM, p.z.abs() - 0.5 * WIDTH);
    let drum = a.max(0.0).hypot(b.max(0.0)) + a.max(b).min(0.0);
    let part = TAU / BARS as f64;
    let angle = p.y.atan2(p.x);
    let off = angle - (angle / part).round() * part;
    let near = Vec3::new(r * off.cos() - DRUM, r * off.sin(), p.z);
    let d = near.abs() - Vec3::new(BAR, THICK, 0.5 * WIDTH);
    drum.min(d.max(Vec3::ZERO).length() + d.max_element().min(0.0))
}

/// Place of the hub along the way, and height of the bar tips above the bed at `time` (m).
fn path(time: f64) -> (f64, f64) {
    let dip = (time / EVERY).floor().min(DIPS - 1.0);
    let t = time - dip * EVERY;
    let part = |a: f64, b: f64| ((t - a) / (b - a)).clamp(0.0, 1.0);
    let down = part(PATH[0], PATH[1]) - part(PATH[2], PATH[3]);
    let last = dip + 1.0 >= DIPS;
    let on = if last { 0.0 } else { part(PATH[3], PATH[4]) };
    (FIRST + NEXT * (dip + on), CLEAR - (DEEP + CLEAR) * down)
}

fn build() -> Result<Box<dyn Scene>> {
    let [moon, earth] = [0, 1].map(|i| Lane::new(GRAVITY[i], LANES[i]));
    Ok(Box::new(Bench {
        lanes: [moon?, earth?],
        time: 0.0,
    }))
}

impl Lane {
    fn new(gravity: f64, middle: f64) -> Result<Self> {
        let side = 0.5 * ROOM.z;
        let mut cfg = GranularConfig::new(
            [0.0, -3.0 * CELL, (middle - side) as f32],
            [ROOM.x as f32, ROOM.y as f32, (middle + side) as f32],
        );
        cfg.cell_size = CELL;
        cfg.gravity = [0.0, -gravity as f32, 0.0];
        cfg.wall_friction = 0.0;
        let bed = ((BED.1 - BED.0) * DEPTH + BED.0 * LAYER * CARPET as f64) * ROOM.z;
        cfg.max_particles = (1.1 * bed / f64::from(cfg.particle_volume())) as u32;
        let dust = GranularMaterial {
            density: DENSITY,
            friction_angle: FRICTION,
            cohesion: COHESION,
            tensile_strength: 0.0,
            ..GranularMaterial::dry_sand()
        };
        let mut sand = Sand::new(cfg, dust)?;
        sand.world.set_colliders(&[floor()])?;
        for i in 0..LAYERS.len() {
            let from = if i < CARPET { 0.0 } else { BED.0 };
            sand.world.spawn_box(
                [from as f32, (LAYER * i as f64) as f32, cfg.domain_min[2]],
                [
                    BED.1 as f32,
                    (LAYER * (i + 1) as f64) as f32,
                    cfg.domain_max[2],
                ],
                MaterialId(0),
                i as u32,
                [0.0; 3],
            )?;
        }
        for _ in 0..60 {
            sand.world.step(1.0 / 60.0)?;
        }
        sand.read()?;
        let heights: Vec<f64> = sand
            .grains
            .iter()
            .map(|g| f64::from(g.position[1]))
            .collect();
        let surface = share(&heights, 0.99) + 0.5 * f64::from(cfg.particle_spacing());
        let reach = (TIP + 0.03) as f32;
        let half = (0.5 * WIDTH + 0.03) as f32;
        let wheel = sand.world.add_sdf(SdfGrid::from_fn(
            [-reach, -reach, -half],
            [reach, reach, half],
            0.006,
            |p| wheel_sdf(Vec3::new(p.x.into(), p.y.into(), p.z.into())) as f32,
        ))?;
        let mut lane = Self {
            gravity,
            middle,
            sand,
            wheel,
            hub: Vec3::ZERO,
            turn: 0.0,
            surface,
            calm: HashMap::new(),
            free: HashMap::new(),
            flights: Flights::default(),
            flown: HashSet::new(),
            crest: Vec::new(),
            push: 0.0,
            start: 0.0,
        };
        lane.hub = lane.hub_at(0.0);
        lane.start = lane.rising();
        Ok(lane)
    }

    fn hub_at(&self, time: f64) -> Vec3 {
        let (x, tips) = path(time);
        Vec3::new(x, self.surface + tips + TIP, self.middle)
    }

    /// Upward momentum of the dust (kg m/s).
    fn rising(&self) -> f64 {
        let speeds = self.sand.grains.iter().map(|g| f64::from(g.velocity[1]));
        speeds.sum::<f64>() * self.sand.grain_mass()
    }

    fn step(&mut self, dt: f64, time: f64) -> Result<()> {
        let h = dt / (READS * MOVES) as f64;
        for i in 0..READS * MOVES {
            let now = time + i as f64 * h;
            let speed = (self.hub_at(now + h) - self.hub_at(now)) / h;
            let spin = SPEED / TIP * ((now + 0.5 * h) / RISE).min(1.0);
            let (sin, cos) = (0.5 * self.turn).sin_cos();
            let shape = ColliderShape::Grid { sdf: self.wheel };
            let wheel = Collider::new(shape, self.hub_at(now).to_array().map(|v| v as f32))
                .with_rotation([0.0, 0.0, sin as f32, cos as f32])
                .with_velocity(speed.to_array().map(|v| v as f32), [0.0, 0.0, -spin as f32])
                .with_friction(0.6);
            self.sand.world.set_colliders(&[floor(), wheel])?;
            self.sand.world.step(h as f32)?;
            let loads = self.sand.world.read_wrenches()?;
            self.push += h * loads.iter().map(|w| f64::from(w.force[1])).sum::<f64>();
            self.hub = self.hub_at(now + h);
            self.turn -= spin * h;
            if (i + 1).is_multiple_of(MOVES) {
                self.sand.read_after(h * MOVES as f64)?;
                self.follow(now + h);
            }
        }
        Ok(())
    }

    /// Whether `at` is well off the bed, the wheel and the ends of the room.
    fn open(&self, at: Vec3) -> bool {
        let across = 0.5 * ROOM.z - (at.z - self.middle).abs();
        let ends = at.x.min(ROOM.x - at.x).min(ROOM.y - at.y).min(across);
        ends > MARGIN && at.y > self.surface + FREE && self.beside_wheel(at) > MARGIN
    }

    /// Distance of `at` from the round the wheel sweeps (m).
    fn beside_wheel(&self, at: Vec3) -> f64 {
        let off = at - self.hub;
        let beside = off.z.abs() - 0.5 * WIDTH;
        (off.x.hypot(off.y) - TIP).max(beside)
    }

    /// Note the thrown grains and compare the free ones with their parabolas.
    fn follow(&mut self, time: f64) {
        let cell = f64::from(CELL);
        let key = |x: Vec3| [x.x, x.y, x.z].map(|c| (c / cell).floor() as i32);
        let mut room: HashMap<[i32; 3], u32> = HashMap::new();
        let mut flying = Vec::new();
        for g in &self.sand.grains {
            let at = vec3(g.position);
            if at.y <= self.surface + THROWN {
                continue;
            }
            *room.entry(key(at)).or_default() += 1;
            if self.beside_wheel(at) > FREE {
                self.flown.insert(g.id);
            }
            flying.push(*g);
        }
        let mut heights: Vec<f64> = flying
            .iter()
            .map(|g| vec3(g.position))
            .filter(|at| self.beside_wheel(*at) > FREE)
            .map(|at| at.y - self.surface)
            .collect();
        heights.sort_by(|a, b| b.total_cmp(a));
        self.crest
            .push((time, heights.get(CREST).copied().unwrap_or(0.0)));
        let near: Vec<[i32; 3]> = (-APART..=APART)
            .flat_map(|a| (-APART..=APART).map(move |b| (a, b)))
            .flat_map(|(a, b)| (-APART..=APART).map(move |c| [a, b, c]))
            .filter(|&c| c != [0; 3])
            .collect();
        let alone = |at: Vec3| {
            let c = key(at);
            room.get(&c) == Some(&1)
                && !near
                    .iter()
                    .any(|n| room.contains_key(&[c[0] + n[0], c[1] + n[1], c[2] + n[2]]))
        };
        let mut free = HashMap::new();
        let mut calm = HashMap::new();
        for g in flying {
            let (at, velocity) = (vec3(g.position), vec3(g.velocity));
            if !self.open(at) || !alone(at) {
                continue;
            }
            if let Some(l) = self.free.remove(&g.id) {
                free.insert(g.id, l.advance(time, at, velocity, self.gravity));
                continue;
            }
            let readings = self.calm.get(&g.id).map_or(1, |n| n + 1);
            if readings > CALM {
                free.insert(g.id, Loner::new(time, at, velocity));
            } else {
                calm.insert(g.id, readings);
            }
        }
        for l in self.free.values() {
            self.flights.add(l, self.gravity);
        }
        self.free = free;
        self.calm = calm;
    }

    /// Density of the dust that was thrown and lies again, as a share of that of the bed, and the
    /// thickest layer of it (m). Only cubes with dust above them count, so a thin layer has none.
    fn landed(&self) -> (f64, f64) {
        let volume = f64::from(self.sand.world.config().particle_volume());
        let mut cubes: HashMap<[i32; 3], (f64, f64)> = HashMap::new();
        let mut layers: HashMap<[i32; 2], f64> = HashMap::new();
        for g in &self.sand.grains {
            let at = vec3(g.position);
            if at.x > STIRRED || at.y < 0.0 || vec3(g.velocity).length() > 0.1 {
                continue;
            }
            let [x, y, z] = [at.x, at.y, at.z].map(|c| (c / CUBE).floor() as i32);
            let thrown = f64::from(u8::from(self.flown.contains(&g.id)));
            let cube = cubes.entry([x, y, z]).or_default();
            cube.0 += 1.0;
            cube.1 += thrown;
            *layers.entry([x, z]).or_default() += thrown * volume / (CUBE * CUBE);
        }
        let full = CUBE.powi(3) / volume;
        let (mut thrown, mut still) = (Vec::new(), Vec::new());
        for ([x, y, z], (all, flown)) in &cubes {
            if cubes.get(&[*x, y + 1, *z]).is_none_or(|c| c.0 < 0.5 * full) {
                continue;
            }
            if *flown > 0.8 * all {
                thrown.push(*all);
            } else if *flown == 0.0 {
                still.push(*all);
            }
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let thickest = layers.values().copied().fold(0.0, f64::max);
        (mean(&thrown) / mean(&still), thickest)
    }

    /// Results of the free flights, those still going on included.
    fn results(&self) -> Flights {
        let mut all = self.flights.clone();
        self.free.values().for_each(|l| all.add(l, self.gravity));
        all
    }

    fn draw(&self, canvas: &mut Canvas, tint: Color32) {
        let side = 0.5 * ROOM.z;
        let slab = Vec3::new(0.5 * ROOM.x, 0.05, side);
        let under = Transform::from_translation(Vec3::new(slab.x, -slab.y, self.middle));
        let across = (self.middle - side, self.middle + side);
        draw_tray(canvas, (0.0, ROOM.x), across, 0.05, true, tint);
        let board = Vec3::new(0.02, 0.5 * BOARD, side);
        let end = Transform::from_translation(Vec3::new(-board.x, board.y, self.middle));
        canvas.cuboid(end, board, tint);
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &LAYERS,
                solid: &[(under, slab)],
                ..Default::default()
            },
        );
        draw_stand(canvas, self.hub, self.turn, tint);
    }
}

impl Loner {
    fn new(time: f64, at: Vec3, velocity: Vec3) -> Self {
        Self {
            time,
            at,
            velocity,
            last: at,
            miss: 0.0,
            way: 0.0,
            top: 0.0,
            span: 0.0,
            falling: false,
            range: None,
        }
    }

    fn advance(mut self, time: f64, at: Vec3, velocity: Vec3, gravity: f64) -> Self {
        let t = time - self.time;
        let there = self.at + self.velocity * t + Vec3::NEG_Y * (0.5 * gravity * t * t);
        self.span = t;
        self.miss = self.miss.max(at.distance(there));
        self.way = self.way.max(at.distance(self.at));
        self.top = self.top.max(at.y - self.at.y);
        if velocity.y < 0.0 && !self.falling {
            // The top lies between two readings: the fall so far tells how far above this one.
            self.falling = true;
            let fallen = 0.5 * velocity.y * velocity.y / gravity;
            self.top = self.top.max(at.y - self.at.y + fallen);
        }
        if self.range.is_none() && self.last.y > self.at.y && at.y <= self.at.y {
            let s = (self.last.y - self.at.y) / (self.last.y - at.y);
            let back = self.last.lerp(at, s) - self.at;
            self.range = Some(back.with_y(0.0).length());
        }
        self.last = at;
        self
    }
}

impl Flights {
    fn add(&mut self, l: &Loner, gravity: f64) {
        if l.span < FLIGHT {
            return;
        }
        self.misses.push(l.miss / l.way);
        let climb = l.velocity.y;
        if climb < CLIMB {
            return;
        }
        if l.falling {
            self.tops.push((climb, l.top));
        }
        if let Some(range) = l.range {
            let flat = l.velocity.with_y(0.0).length();
            self.ranges.push(range / (2.0 * flat * climb / gravity));
        }
    }

    /// Height gained over the square of the climbing speed, by grain (s^2/m).
    fn lifts(&self) -> Vec<f64> {
        self.tops.iter().map(|(v, top)| top / (v * v)).collect()
    }
}

/// Value below which the share `part` of `values` lies.
fn share(values: &[f64], part: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let last = sorted.len().saturating_sub(1) as f64;
    sorted
        .get((part * last).round() as usize)
        .copied()
        .unwrap_or(f64::NAN)
}

/// Distance from one within which 95 of 100 `values` lie, in per cent.
fn spread(values: impl Iterator<Item = f64>) -> f64 {
    let off: Vec<f64> = values.map(|v| (v - 1.0).abs()).collect();
    100.0 * share(&off, 0.95)
}

fn floor() -> Collider {
    Collider::new(ColliderShape::HalfSpace, [0.0; 3])
}

/// Wheel in its fork, on a boom that slides on a post past the end of the bed.
fn draw_stand(canvas: &mut Canvas, hub: Vec3, turn: f64, tint: Color32) {
    let pose = Transform::new(hub, Quat::from_rotation_z(turn));
    let ends = |half: f64| (hub - Vec3::Z * half, hub + Vec3::Z * half);
    let (a, b) = ends(0.5 * WIDTH);
    canvas.rod(a, b, DRUM, 48, palette::IVORY);
    let (a, b) = ends(0.5 * WIDTH + 0.006);
    canvas.rod(a, b, 0.75 * DRUM, 36, tint);
    for i in 0..BARS {
        let turn = Quat::from_rotation_z(TAU * i as f64 / BARS as f64);
        let at = turn * Vec3::X * (DRUM + 0.5 * BAR);
        let bar = pose.compose(&Transform::new(at, turn));
        let half = Vec3::new(0.5 * BAR, THICK, 0.5 * WIDTH);
        canvas.cuboid(bar, half, palette::GRAPHITE);
    }
    let reach = 0.5 * WIDTH + 0.045;
    let (a, b) = ends(reach + 0.02);
    canvas.rod(a, b, 0.03, 20, palette::GRAPHITE);
    let part = |canvas: &mut Canvas, at: Vec3, half: Vec3| {
        let pose = Transform::from_translation(at);
        kit::rounded_box(canvas, pose, half, 0.012, kit::PAINT, tint);
    };
    let head = hub + Vec3::Y * (TIP + 0.08);
    for side in [-1.0, 1.0] {
        let middle = hub.lerp(head, 0.5) + Vec3::Z * side * reach;
        part(
            canvas,
            middle,
            Vec3::new(0.035, 0.5 * (TIP + 0.08) + 0.04, 0.014),
        );
    }
    part(canvas, head, Vec3::new(0.09, 0.045, reach + 0.014));
    let post = Vec3::new(ROOM.x + 0.2, 0.0, hub.z);
    let clamp = post.with_y(head.y);
    canvas.rod(head, clamp, 0.03, 20, palette::STEEL);
    canvas.rod(post, post.with_y(1.15), 0.045, 24, palette::GRAPHITE);
    part(canvas, clamp, Vec3::splat(0.08));
}

impl Bench {
    /// How high the dust flies over time, one line for each lane.
    fn sheet(&self) -> Panel {
        let mut sheet = Sheet::new(700, 954).with_letters(24.0);
        let area = Area(70, 120, 606, 740);
        let axes = Axes {
            x: (0.0, SPEC.seconds / SLOWER),
            y: (0.0, 2.0),
            x_ticks: &[0.0, 2.0, 4.0, 6.0, 8.0],
            y_ticks: &[0.0, 0.5, 1.0, 1.5, 2.0],
        };
        let map = sheet.axes(area, &axes);
        for (i, (lane, colour)) in self.lanes.iter().zip(TINTS).enumerate() {
            sheet.curve(area, &map, lane.crest.iter().copied(), 4.0, colour);
            let highest = lane.crest.iter().map(|c| c.1).fold(0.0, f64::max);
            let name = format!("{}: up to {highest:.1} m", NAMES[i]);
            sheet.text(70 + 310 * i, 60, name, colour);
        }
        sheet.text(20, 14, "height over the bed (m)", tone::INK);
        sheet.text(310, 910, "time (s)", tone::INK);
        sheet.into_panel("how high the dust flies")
    }
}

/// Name of a lane, painted on the floor in front of its tray.
fn draw_name(canvas: &mut Canvas, name: &str, front: f64, color: Color32) {
    const HIGH: f64 = 0.34;
    const WIDE: f64 = 0.17;
    let mut x = 1.0;
    for letter in name.chars() {
        let strokes: &[&[(f64, f64)]] = match letter {
            'M' => &[&[(0.0, 0.0), (0.0, 1.0), (0.5, 0.4), (1.0, 1.0), (1.0, 0.0)]],
            'O' => &[&[
                (0.3, 0.0),
                (0.0, 0.3),
                (0.0, 0.7),
                (0.3, 1.0),
                (0.7, 1.0),
                (1.0, 0.7),
                (1.0, 0.3),
                (0.7, 0.0),
                (0.3, 0.0),
            ]],
            'N' => &[&[(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]],
            'E' => &[
                &[(1.0, 0.0), (0.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
                &[(0.0, 0.5), (0.8, 0.5)],
            ],
            'A' => &[
                &[(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)],
                &[(0.2, 0.4), (0.8, 0.4)],
            ],
            'R' => &[&[
                (0.0, 0.0),
                (0.0, 1.0),
                (0.8, 1.0),
                (1.0, 0.75),
                (0.8, 0.5),
                (0.0, 0.5),
                (1.0, 0.0),
            ]],
            'T' => &[&[(0.0, 1.0), (1.0, 1.0)], &[(0.5, 1.0), (0.5, 0.0)]],
            'H' => &[
                &[(0.0, 0.0), (0.0, 1.0)],
                &[(1.0, 0.0), (1.0, 1.0)],
                &[(0.0, 0.5), (1.0, 0.5)],
            ],
            _ => &[],
        };
        for stroke in strokes {
            let line: Vec<Vec3> = stroke
                .iter()
                .map(|(a, b)| Vec3::new(x + WIDE * a, 0.0, front + 0.08 + HIGH * (1.0 - b)))
                .collect();
            canvas.polyline(&line, 0.016, color);
        }
        x += 1.55 * WIDE;
    }
}

impl Scene for Bench {
    fn step(&mut self, dt: f64) -> Result<()> {
        for lane in &mut self.lanes {
            lane.step(dt, self.time)?;
        }
        self.time += dt;
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        SLOWER
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        canvas.hero(|canvas| {
            for (lane, tint) in self.lanes.iter().zip(TINTS) {
                lane.draw(canvas, tint);
            }
        });
        canvas.ground(|canvas| {
            for ((name, middle), tint) in NAMES.into_iter().zip(LANES).zip(TINTS) {
                draw_name(canvas, &name.to_uppercase(), middle + 0.5 * ROOM.z, tint);
            }
        });
        let mut row = |name: &str, of: &dyn Fn(&Lane) -> String| {
            let [moon, earth] = [0, 1].map(|i| of(&self.lanes[i]));
            canvas.text(format!("{name:<16}{moon:>12}{earth:>14}"));
        };
        row(&format!("slow motion x{SLOWER}"), &|l| {
            let back = l.middle < 0.0;
            (if back { "Moon" } else { "Earth" }).to_owned()
        });
        row("gravity", &|l| format!("{:.2} m/s2", l.gravity));
        row("climbs at 1 m/s", &|l| {
            let lifts = l.results().lifts();
            let lift = (!lifts.is_empty()).then(|| share(&lifts, 0.5));
            format!("{} m", reading(lift, 5, 2))
        });
        canvas.side = Some(0.36);
        canvas.panel(self.sheet());
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.lanes.iter().all(|l| l.sand.finite()),
            energy: None,
            clearance: self
                .lanes
                .iter()
                .filter_map(|l| l.sand.lowest())
                .reduce(f64::min),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut checks = Vec::new();
        let found = [0, 1].map(|i| self.lanes[i].results());
        for (i, (lane, flights)) in self.lanes.iter().zip(&found).enumerate() {
            let name = NAMES[i];
            let theory = 0.5 / lane.gravity;
            let count = |n: usize, least: f64, what: &str| {
                Check::at_least(format!("{name}: free grains, {what}"), n as f64, least, "")
            };
            checks.push(count(flights.misses.len(), ARCS[i], "arcs"));
            checks.push(count(flights.tops.len(), TOPS[i], "tops"));
            checks.push(Check::at_most(
                format!("{name}: 95 % of the arcs off the parabola"),
                100.0 * share(&flights.misses, 0.95),
                0.5,
                "%",
            ));
            checks.push(Check::at_most(
                format!("{name}: 95 % of the tops off v^2/2g"),
                spread(flights.lifts().into_iter().map(|l| l / theory)),
                1.0,
                "%",
            ));
            checks.push(Check::at_most(
                format!("{name}: 95 % of the ranges off v^2 sin(2a)/g"),
                spread(flights.ranges.iter().copied()),
                2.0,
                "%",
            ));
            let weight = lane.sand.grains.len() as f64 * lane.sand.grain_mass() * lane.gravity;
            let carried = -lane.push - (lane.rising() - lane.start);
            checks.push(Check::within(
                format!("{name}: force on ground and wheel off the weight"),
                100.0 * (carried / (weight * self.time) - 1.0),
                1.0,
                "%",
            ));
            let (density, thickest) = lane.landed();
            checks.push(Check::note(
                format!("{name}: density of landed dust, share of the bed"),
                100.0 * density,
                "%",
            ));
            checks.push(Check::note(
                format!("{name}: thickest layer of landed dust"),
                1e3 * thickest,
                "mm",
            ));
        }
        let up = self.lanes.iter().filter_map(|l| l.crest.last());
        checks.push(Check::at_most(
            "highest dust at the end",
            up.map(|c| c.1).fold(0.0, f64::max),
            0.25,
            "m",
        ));
        let [moon, earth] = found.map(|f| share(&f.lifts(), 0.5));
        checks.push(Check::within(
            "height at one speed, Moon over Earth, off 6.06",
            100.0 * (moon / earth / (GRAVITY[1] / GRAVITY[0]) - 1.0),
            1.0,
            "%",
        ));
        checks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_free_grain_reaches_the_height_and_range_of_theory() {
        let (gravity, velocity) = (1.62, Vec3::new(-1.0, 1.5, 0.4));
        let fall = Vec3::NEG_Y * gravity;
        let at = |t: f64| velocity * t + fall * (0.5 * t * t);
        let mut grain = Loner::new(0.0, Vec3::ZERO, velocity);
        for i in 1..=240 {
            let t = f64::from(i) / 120.0;
            grain = grain.advance(t, at(t), velocity + fall * t, gravity);
        }
        let mut flights = Flights::default();
        flights.add(&grain, gravity);
        assert!(flights.misses[0] < 1e-12);
        assert!((flights.lifts()[0] - 0.5 / gravity).abs() < 1e-12);
        assert!((flights.ranges[0] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn the_wheel_is_a_drum_with_bars() {
        assert!((wheel_sdf(Vec3::ZERO) + 0.5 * WIDTH).abs() < 1e-12);
        assert!((wheel_sdf(Vec3::X * 0.5) - (0.5 - TIP)).abs() < 1e-12);
        let between = Quat::from_rotation_z(0.5 * TAU / BARS as f64) * Vec3::X;
        assert!(wheel_sdf(between * (DRUM + 0.02)) > 0.0);
        assert!(wheel_sdf(between * (DRUM - 0.02)) < 0.0);
    }

    #[test]
    fn the_wheel_dips_at_each_place_and_stays_up_on_the_way() {
        for dip in 0..DIPS as usize {
            let start = EVERY * dip as f64;
            let (x, tips) = path(start + 0.5 * (PATH[1] + PATH[2]));
            assert!((x - FIRST - NEXT * dip as f64).abs() < 1e-9);
            assert!((tips + DEEP).abs() < 1e-9);
            let (_, tips) = path(start + 0.5 * (PATH[3] + PATH[4]));
            assert!((tips - CLEAR).abs() < 1e-9);
        }
        let step = 1e-3;
        for i in 0..8400 {
            let (a, b) = (path(step * f64::from(i)), path(step * f64::from(i + 1)));
            assert!((a.0 - b.0).abs() < step && (a.1 - b.1).abs() < step);
        }
    }
}
