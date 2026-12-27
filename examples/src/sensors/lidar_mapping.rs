use super::grouped;
use super::sensor_rover::loop_pose;
use super::solids::{Solid, nearest, solids};
use crate::harness::cloud::CloudImage;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, FULL, Sheet};
use molla_sensors::{
    CpuRaycaster, Firing, LidarScan, RangeNoise, RigidRays, ScanMetadata, ScanMotion, cast_host,
};
use molla_sim::runtime::{BodyDesc, BodyKind};
use std::collections::{HashMap, VecDeque};
use std::f64::consts::{FRAC_PI_2, TAU};

pub const SPEC: Spec = Spec {
    name: "lidar_mapping",
    about: "A rover on a set path builds a map of a yard from the hits of its laser scanner.",
    look_for: "the sweep of laser hits runs around the yard on the left while the point cloud on the right fills in; walls, tanks and trees appear as the rover first sees them, and the holes behind them close as it drives past; the strip below is drawn a third of a turn at a time, so a thin trunk can be missing for one frame while it crosses from one third to the next.",
    view: View::Orbit {
        start: camera([0.0, 0.8, 0.0], 33.0, 0.55, 0.62),
        rate: 0.03,
    },
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const LOOP: (f64, f64) = (6.2, 4.3);
const LAP: f64 = 15.0;
const ROVER_HALF: Vec3 = Vec3::new(0.55, 0.16, 0.34);
const WHEEL: f64 = 0.17;
const MAST: f64 = 0.95;
const BEAMS: u32 = 32;
const ELEVATION: (f64, f64) = (-28.0, 22.0);
/// Columns per turn, and video frames per turn at 10 Hz.
const COLUMNS: u32 = 720;
const SECTORS: u32 = 3;
const RANGE: f64 = 40.0;
/// Colour of beams without a hit in the distance picture.
const SKY: Color32 = Color32::from_rgb(214, 214, 212);
const NOISE: f64 = 0.02;
/// Edge of a map cell (m).
const CELL: f64 = 0.06;
/// Half size of the mapped area (m) and its height.
const AREA: (f64, f64, f64) = (12.0, 9.5, 6.0);
/// Edge of a floor-coverage cell (m).
const TILE: f64 = 0.25;
const MAP_ROWS: usize = 770;
const IMAGE_ROWS: usize = 5;

/// Sum and count of the returns that fell into one map cell.
#[derive(Clone, Copy, Default)]
struct Cell {
    sum: Vec3,
    count: u32,
}

/// Running count, mean and mean square of range residuals.
#[derive(Default)]
struct Residuals {
    count: f64,
    sum: f64,
    square: f64,
}

struct Mapping {
    world: RigidWorld,
    caster: CpuRaycaster,
    truth: Vec<Solid>,
    colours: HashMap<BodyHandle, Color32>,
    rover: BodyHandle,
    time: f64,
    frame: u32,
    index: HashMap<[i16; 3], usize>,
    cells: Vec<Cell>,
    sweep: VecDeque<Vec<Vec3>>,
    image: Vec<f64>,
    trail: Vec<Vec3>,
    head: Vec3,
    returns: usize,
    lost: usize,
    range_error: f64,
    /// Worst pulse start (m) and direction (rad) off the rover's path at its firing time.
    aim_error: (f64, f64),
    residuals: Residuals,
    off_surface: f64,
}

fn rover_pose(t: f64) -> (Transform, SpatialVector) {
    loop_pose(t, LOOP, LAP, WHEEL + ROVER_HALF.y)
}

struct Yard {
    world: RigidWorld,
    colours: HashMap<BodyHandle, Color32>,
}

impl Yard {
    fn put(&mut self, pose: Transform, shape: ColliderGeometry, colour: Color32) -> Result<()> {
        let body = rigid::fixed(&mut self.world, pose)?;
        rigid::collider(&mut self.world, body, shape, 0.8, 0.0)?;
        self.colours.insert(body, colour);
        Ok(())
    }

    fn block(&mut self, at: [f64; 3], half: [f64; 3], turn: Quat, colour: Color32) -> Result<()> {
        self.put(
            Transform::new(Vec3::from_array(at), turn),
            ColliderGeometry::Cuboid {
                half_extents: Vec3::from_array(half),
            },
            colour,
        )
    }

    fn pole(&mut self, at: [f64; 3], size: (f64, f64), turn: Quat, colour: Color32) -> Result<()> {
        self.put(
            Transform::new(Vec3::from_array(at), turn),
            ColliderGeometry::Cylinder {
                radius: size.0,
                half_height: size.1,
            },
            colour,
        )
    }

    fn ball(&mut self, at: [f64; 3], radius: f64, colour: Color32) -> Result<()> {
        self.put(
            Transform::from_translation(Vec3::from_array(at)),
            ColliderGeometry::Ball { radius },
            colour,
        )
    }

    fn tree(&mut self, x: f64, z: f64, size: f64) -> Result<()> {
        let still = Quat::IDENTITY;
        let leaf = Color32::from_rgb(92, 158, 84);
        self.pole(
            [x, 0.9 * size, z],
            (0.13 * size, 0.9 * size),
            still,
            palette::BRICK,
        )?;
        for (dx, y, dz, r) in [
            (0.0, 2.6, 0.0, 0.85),
            (0.55, 2.15, 0.25, 0.6),
            (-0.45, 2.2, -0.35, 0.65),
            (-0.1, 2.1, 0.6, 0.5),
        ] {
            self.ball([x + dx * size, y * size, z + dz * size], r * size, leaf)?;
        }
        Ok(())
    }
}

/// A closed yard of boxes, cylinders and balls around the rover's loop.
fn yard() -> Result<Yard> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.9)?;
    let mut yard = Yard {
        world,
        colours: HashMap::new(),
    };
    let still = Quat::IDENTITY;
    let turn = Quat::from_rotation_y;
    let wood = Color32::from_rgb(176, 128, 82);

    // Shed with a gable roof
    yard.block([-2.0, 1.0, 0.0], [1.3, 1.0, 1.1], still, palette::VIOLET)?;
    for side in [-1.0, 1.0] {
        yard.block(
            [-2.0, 2.33, 0.62 * side],
            [1.5, 0.05, 0.82],
            Quat::from_rotation_x(0.56 * side),
            palette::BRICK,
        )?;
    }

    // Domed tank with an outlet pipe, crates and barrels
    yard.pole([1.5, 1.35, 0.2], (0.95, 1.35), still, palette::LIME)?;
    yard.ball([1.5, 2.7, 0.2], 0.95, palette::LIME)?;
    yard.pole(
        [0.0, 1.55, 0.2],
        (0.09, 0.75),
        Quat::from_rotation_z(FRAC_PI_2),
        palette::TEAL,
    )?;
    yard.block([0.1, 0.35, -1.55], [0.4, 0.35, 0.35], turn(0.3), wood)?;
    yard.block([0.95, 0.3, -1.7], [0.3, 0.3, 0.3], turn(-0.4), wood)?;
    yard.block(
        [0.45, 0.95, -1.6],
        [0.28, 0.25, 0.25],
        turn(0.8),
        palette::AMBER,
    )?;
    for (x, z, colour) in [
        (3.3, 0.5, palette::SKY),
        (3.45, -0.25, palette::CORAL),
        (2.95, 1.2, palette::SKY),
    ] {
        yard.pole([x, 0.45, z], (0.3, 0.45), still, colour)?;
    }

    // Containers, one stacked across the other
    yard.block([-0.8, 1.25, -7.2], [3.0, 1.25, 1.2], still, palette::TEAL)?;
    yard.block(
        [0.1, 3.7, -7.2],
        [2.6, 1.2, 1.1],
        turn(0.16),
        palette::AMBER,
    )?;
    yard.block(
        [5.6, 0.9, -7.3],
        [1.6, 0.9, 1.0],
        turn(-0.25),
        palette::VIOLET,
    )?;

    // Pile of pipes
    for (row, count) in [3, 2, 1].into_iter().enumerate() {
        for i in 0..count {
            let x = -9.6 + 0.8 * (f64::from(i) - 0.5 * f64::from(count - 1));
            let y = 0.4 + 0.693 * row as f64;
            yard.pole(
                [x, y, 0.6],
                (0.4, 1.9),
                Quat::from_rotation_x(FRAC_PI_2),
                palette::STEEL,
            )?;
        }
    }

    // Fence
    for i in 0..9 {
        let x = -7.2 + 1.8 * f64::from(i);
        yard.pole([x, 0.6, 7.2], (0.07, 0.6), still, wood)?;
    }
    for y in [0.45, 0.95] {
        yard.block([0.0, y, 7.2], [7.2, 0.05, 0.03], still, wood)?;
    }

    yard.tree(9.2, -3.2, 1.15)?;
    yard.tree(9.6, 2.6, 0.95)?;
    yard.tree(-8.2, -5.8, 1.2)?;
    Ok(yard)
}

fn build() -> Result<Box<dyn Scene>> {
    let Yard {
        mut world,
        mut colours,
    } = yard()?;
    let truth = solids(&world)?;
    let (pose, velocity) = rover_pose(0.0);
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
    colours.insert(rover, palette::AMBER);
    let mut scene = Mapping {
        world,
        caster: CpuRaycaster::default(),
        truth,
        colours,
        rover,
        time: 0.0,
        frame: 0,
        index: HashMap::new(),
        cells: Vec::new(),
        sweep: VecDeque::new(),
        image: vec![f64::NAN; (BEAMS * COLUMNS) as usize],
        trail: Vec::new(),
        head: Vec3::ZERO,
        returns: 0,
        lost: 0,
        range_error: 0.0,
        aim_error: (0.0, 0.0),
        residuals: Residuals::default(),
        off_surface: 0.0,
    };
    scene.scan()?;
    Ok(Box::new(scene))
}

/// Height ramp from the floor through walls to roofs.
fn height_colour(y: f64) -> Color32 {
    if y < 0.12 {
        return Color32::from_rgb(74, 88, 118);
    }
    panel::turbo(0.16 + 0.78 * (y / 4.4).clamp(0.0, 1.0))
}

impl Mapping {
    /// One third of a turn, fired column by column over the coming video frame.
    fn scan(&mut self) -> Result<()> {
        let (pose, velocity) = rover_pose(self.time);
        let lift = Vec3::Y * (ROVER_HALF.y + MAST);
        self.head = pose.position + lift;
        let columns = COLUMNS / SECTORS;
        let sector = self.frame % SECTORS;
        let step = TAU / f64::from(COLUMNS);
        let first = f64::from(sector * columns) * step;
        let meta = ScanMetadata {
            forward: pose.rotation * Vec3::X,
            up: Vec3::Y,
            theta_range: (
                FRAC_PI_2 - ELEVATION.1.to_radians(),
                FRAC_PI_2 - ELEVATION.0.to_radians(),
            ),
            phi_range: (first, first + f64::from(columns - 1) * step),
            firing: Firing::Columns,
            scan_time: 1.0 / 30.0,
            min_distance: 0.5,
            max_distance: RANGE,
            ..ScanMetadata::new(self.head, BEAMS, columns)
        };
        let still = LidarScan::grid(0, meta.clone()).layout()?;
        let noise = RangeNoise::new(NOISE, 7919 + self.frame);
        let body = self
            .world
            .scene
            .body_index(self.rover)
            .ok_or("rover index")?;
        let scan = LidarScan::grid(0, meta)
            .with_noise(noise)
            .with_exclude(body)
            .with_motion(ScanMotion {
                linear: velocity.linear,
                angular: velocity.angular,
            });
        let mut rays = RigidRays {
            scene: &self.world.scene,
            caster: &mut self.caster,
        };
        let out = cast_host(&scan, &mut rays)?;
        let mut hits = Vec::new();
        for (i, hit) in out.hits.iter().enumerate() {
            let (o, d) = (out.layout.origins[i], out.layout.directions[i]);
            let delay = f64::from(i as u32 % columns) / f64::from(columns) / 30.0;
            let then = rover_pose(self.time + delay).0;
            let aim = then.rotation * (pose.rotation.inverse() * still.directions[i]);
            let start = o.distance(then.position + lift);
            self.aim_error.0 = self.aim_error.0.max(start);
            self.aim_error.1 = self.aim_error.1.max(aim.distance(d));
            let truth = nearest(&self.truth, o, d).filter(|(t, _)| *t < RANGE);
            let row = i / columns as usize;
            let column = (sector * columns) as usize + i % columns as usize;
            self.image[row * COLUMNS as usize + column] = hit.t;
            let (Some(p), Some((t, solid))) = (out.point(i), truth) else {
                self.lost += usize::from(truth.is_some() != hit.t.is_finite());
                continue;
            };
            let added = noise.std() * noise.sample(i as u32);
            self.range_error = self.range_error.max((hit.t - added - t).abs());
            let r = &mut self.residuals;
            r.count += 1.0;
            r.sum += hit.t - t;
            r.square += (hit.t - t).powi(2);
            self.off_surface += self.truth[solid].distance(p).powi(2);
            self.returns += 1;
            hits.push(p);
            self.store(p);
        }
        self.sweep.push_back(hits);
        if self.sweep.len() > SECTORS as usize {
            self.sweep.pop_front();
        }
        self.trail.push(Vec3::new(self.head.x, 0.03, self.head.z));
        self.frame += 1;
        Ok(())
    }

    fn store(&mut self, p: Vec3) {
        if p.x.abs() > AREA.0 || p.z.abs() > AREA.1 || p.y > AREA.2 {
            return;
        }
        let key = [p.x, p.y, p.z].map(|v| (v / CELL).floor() as i16);
        let next = self.cells.len();
        let slot = *self.index.entry(key).or_insert(next);
        if slot == next {
            self.cells.push(Cell::default());
        }
        let cell = &mut self.cells[slot];
        cell.sum += p;
        cell.count += 1;
    }

    /// Share of the open yard floor whose tiles hold a map cell.
    fn floor_covered(&self) -> f64 {
        let (nx, nz) = ((2.0 * AREA.0 / TILE) as i32, (2.0 * AREA.1 / TILE) as i32);
        let mut seen = vec![false; (nx * nz) as usize];
        for cell in &self.cells {
            let p = cell.sum / f64::from(cell.count);
            let (i, k) = (
                ((p.x + AREA.0) / TILE) as i32,
                ((p.z + AREA.1) / TILE) as i32,
            );
            if p.y.abs() < 0.1 && (0..nx).contains(&i) && (0..nz).contains(&k) {
                seen[(k * nx + i) as usize] = true;
            }
        }
        let (mut open, mut covered) = (0, 0);
        for k in 0..nz {
            for i in 0..nx {
                let p = Vec3::new(
                    (f64::from(i) + 0.5) * TILE - AREA.0,
                    0.02,
                    (f64::from(k) + 0.5) * TILE - AREA.1,
                );
                let free = self.truth[1..].iter().all(|s| s.distance(p) > TILE);
                let inside = (p.x / (AREA.0 - 1.5)).abs() < 1.0 && (p.z / 6.8).abs() < 1.0;
                if free && inside && p.z > -5.6 {
                    open += 1;
                    covered += usize::from(seen[(k * nx + i) as usize]);
                }
            }
        }
        covered as f64 / f64::from(open.max(1))
    }

    fn noise_std(&self) -> f64 {
        let r = &self.residuals;
        (r.square / r.count - (r.sum / r.count).powi(2)).sqrt()
    }

    fn surface_rms(&self) -> f64 {
        (self.off_surface / self.returns.max(1) as f64).sqrt()
    }

    fn sheet(&self) -> Panel {
        let yaw = 0.55 + 0.03 * self.time;
        let view = camera([0.0, 0.6, 0.0], 23.0, yaw, 0.72);
        let mut map = CloudImage::new(FULL.0, MAP_ROWS, &view, 1.0);
        for cell in &self.cells {
            let p = cell.sum / f64::from(cell.count);
            map.dot(p, CELL, 1, height_colour(p.y));
        }
        for p in self.sweep.iter().flatten() {
            map.dot(*p, 0.05, 2, Color32::from_rgb(255, 250, 240));
        }
        map.polyline(&self.trail, 3, palette::AMBER);
        map.dot(self.head, 0.3, 6, palette::AMBER);
        let mut sheet = Sheet::default().with_letters(20.0);
        sheet.image(
            Area(0, 0, FULL.0, MAP_ROWS),
            (FULL.0, MAP_ROWS),
            &map.finish(30.0),
        );
        let ranges: Vec<Color32> = self
            .image
            .iter()
            .map(|&t| match t.is_finite() {
                true => panel::turbo(0.95 - 0.85 * (t / 16.0).clamp(0.0, 1.0).sqrt()),
                false => SKY,
            })
            .collect();
        let rows = BEAMS as usize * IMAGE_ROWS;
        let top = FULL.1 - rows;
        sheet.image(
            Area(0, top, FULL.0, rows),
            (COLUMNS as usize, BEAMS as usize),
            &ranges,
        );
        let ink = Color32::from_rgb(196, 206, 222);
        sheet.text(
            0,
            top - 27,
            "distance all around the rover, red = near",
            ink,
        );
        sheet.into_panel("map of the yard, colour = height")
    }
}

impl Scene for Mapping {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        let (pose, velocity) = rover_pose(self.time);
        self.world.scene.set_body_pose(self.rover, pose)?;
        self.world.scene.set_body_velocity(self.rover, velocity)?;
        self.scan()
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        rigid::draw_colliders(&self.world, canvas, |body| self.colours.get(&body).copied());
        let pose = rover_pose(self.time).0;
        for (side, axle) in [(-1.0, -0.7), (-1.0, 0.7), (1.0, -0.7), (1.0, 0.7)] {
            let centre = pose.transform_point(Vec3::new(
                axle * ROVER_HALF.x,
                -ROVER_HALF.y,
                side * (ROVER_HALF.z + 0.06),
            ));
            let half = pose.rotation * Vec3::Z * 0.06;
            canvas.cylinder(centre - half, centre + half, WHEEL, palette::GRAPHITE);
        }
        canvas.cylinder(
            pose.position,
            self.head - Vec3::Y * 0.09,
            0.035,
            palette::STEEL,
        );
        canvas.cylinder(
            self.head - Vec3::Y * 0.09,
            self.head + Vec3::Y * 0.09,
            0.12,
            palette::IVORY,
        );
        for (age, hits) in self.sweep.iter().rev().enumerate() {
            let colour = palette::mix(palette::CORAL, palette::GRAPHITE, 0.3 * age as f64);
            for p in hits {
                canvas.spark(*p, 0.035, colour);
            }
        }
        if let Some(hits) = self.sweep.back() {
            for p in hits.iter().rev().take(BEAMS as usize * 6).step_by(6) {
                canvas.beam(self.head, *p, 0.006, palette::CORAL);
            }
        }
        canvas.panel(self.sheet());
        canvas.text(format!("laser hits so far  {:>9}", grouped(self.returns)));
        canvas.text(format!(
            "points in the map  {:>9}",
            grouped(self.cells.len())
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.range_error.is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let r = &self.residuals;
        vec![
            Check::at_least("LiDAR returns", self.returns as f64, 1.0e6, ""),
            Check::at_most(
                "noise-free range off the closed-form hit",
                self.range_error,
                1e-6,
                "m",
            ),
            Check::at_most(
                "pulse start off the rover's path when it fires",
                1000.0 * self.aim_error.0,
                1.0,
                "mm",
            ),
            Check::at_most(
                "pulse direction off the rover's heading when it fires",
                1000.0 * self.aim_error.1,
                1.0,
                "mrad",
            ),
            Check::at_most(
                "pulses that hit or miss unlike the closed form",
                self.lost as f64,
                0.0,
                "",
            ),
            Check::at_most(
                "range noise std off the 20 mm spec",
                100.0 * (self.noise_std() / NOISE - 1.0).abs(),
                1.0,
                "%",
            ),
            Check::at_most(
                "mean range bias",
                1000.0 * (r.sum / r.count).abs(),
                5.0 * 1000.0 * NOISE / r.count.sqrt(),
                "mm",
            ),
            Check::at_most(
                "rms distance of returns to the true surfaces",
                1000.0 * self.surface_rms(),
                1000.0 * NOISE,
                "mm",
            ),
            Check::at_least(
                "open yard floor in the map",
                100.0 * self.floor_covered(),
                98.0,
                "%",
            ),
        ]
    }
}
