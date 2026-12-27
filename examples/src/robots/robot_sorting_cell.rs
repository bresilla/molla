use super::arm::{Arm, Grip, Key, PAD, SCENE, WORK, sweep_through};
use super::kit;
use crate::harness::prelude::*;
use molla_sim::runtime::{BodyDesc, ColliderDesc};
use molla_sim::{BodyParams, ColliderMass};

pub const SPEC: Spec = Spec {
    name: "robot_sorting_cell",
    about: "An arm picks boxes off a running belt and sorts them by colour; belt, grip and carry are all friction.",
    look_for: "the tool matches the belt speed before it closes, so each box leaves the belt without \
               a jerk, swings round and lands in the bin of its own colour.",
    view: View::Orbit {
        start: camera([-0.04, 0.20, 0.04], 1.95, 0.60, 0.44),
        rate: 0.014,
    },
    seconds: 24.5,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 480.0;
const MU: f64 = 0.7;
const BELT_TOP: f64 = 0.16;
const BELT_Z: f64 = 0.42;
const BELT_ENDS: (f64, f64) = (-3.4, 0.55);
const BELT_HALF: f64 = 0.085;
const BELT_SPEED: f64 = 0.15;
const HALF: Vec3 = Vec3::new(0.034, 0.026, 0.027);
const MASS: f64 = 0.35;
const SQUEEZE: f64 = 12.0;
const OPEN: f64 = 0.046;
const LIFT: f64 = 0.17;
/// Tool moves of one pick (s): above the box, down, close, up, over the bin, down, open, up.
const TIMES: [f64; 8] = [1.60, 0.42, 0.20, 0.38, 1.50, 0.30, 0.16, 0.28];
const FIRST: f64 = 0.15;
/// Where along the belt the pads close (m).
const PICK_X: f64 = 0.0;
/// Colour of each box in arrival order, as a bin index, and its yaw on the belt.
const BOXES: [(usize, f64); 5] = [(1, 0.20), (0, -0.25), (2, 0.10), (0, 0.30), (1, -0.15)];
const BINS: [f64; 3] = [-0.34, 0.0, 0.34];
const BIN_Z: f64 = -0.44;
const BIN_HALF: Vec3 = Vec3::new(0.135, 0.055, 0.105);
const WALL: f64 = 0.006;
const TINTS: [Color32; 3] = [palette::CORAL, palette::TEAL, palette::AMBER];
const HOME: Vec3 = Vec3::new(0.34, 0.44, 0.0);

struct Cell {
    world: RigidWorld,
    arm: Arm,
    boxes: Vec<BodyHandle>,
    keys: Vec<Key>,
    begun: f64,
    current: usize,
    time: f64,
    ride: f64,
    rides: usize,
    aim: f64,
    slide: f64,
    held: Option<Vec3>,
    carrying: bool,
}

fn cycle() -> f64 {
    TIMES.iter().sum()
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 10;
    rigid::ground(&mut world, MU)?;
    let frame = rigid::fixed(
        &mut world,
        Transform::from_translation(Vec3::new(
            0.5 * (BELT_ENDS.0 + BELT_ENDS.1),
            BELT_TOP - 0.03,
            BELT_Z,
        )),
    )?;
    let mut belt = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(0.5 * (BELT_ENDS.1 - BELT_ENDS.0), 0.03, BELT_HALF),
    });
    belt.parent = Some(frame);
    belt.friction = MU;
    belt.surface_velocity = Vec3::X * BELT_SPEED;
    (belt.memberships, belt.filter) = (SCENE, WORK);
    world.scene.insert_collider(belt)?;
    for x in BINS {
        let bin = rigid::fixed(
            &mut world,
            Transform::from_translation(Vec3::new(x, 0.0, BIN_Z)),
        )?;
        for (at, half) in walls() {
            kit::part(
                &mut world,
                Some(bin),
                Transform::from_translation(at),
                ColliderGeometry::Cuboid { half_extents: half },
                MU,
                (SCENE, WORK),
            )?;
        }
    }
    let mut arm = Arm::new(&mut world, Transform::IDENTITY, MU)?;
    let mut boxes = Vec::new();
    for (i, (_, yaw)) in BOXES.into_iter().enumerate() {
        let closes = FIRST + i as f64 * cycle() + TIMES[..2].iter().sum::<f64>();
        let at = Vec3::new(
            PICK_X - BELT_SPEED * closes,
            BELT_TOP + HALF.y,
            BELT_Z + 0.012 * (i as f64 * 2.1).sin(),
        );
        let body = world.scene.insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::new(at, Quat::from_rotation_y(yaw))),
            velocity: SpatialVector::new(Vec3::X * BELT_SPEED, Vec3::ZERO),
            ..Default::default()
        })?;
        let collider = kit::part(
            &mut world,
            Some(body),
            Transform::IDENTITY,
            ColliderGeometry::Cuboid { half_extents: HALF },
            MU,
            (WORK, SCENE | PAD | WORK),
        )?;
        world
            .scene
            .set_collider_mass(collider, ColliderMass::Mass(MASS))?;
        world.recompute_body_mass(body)?;
        boxes.push(body);
    }
    arm.refresh(&world)?;
    let home = Key {
        at: HOME,
        velocity: Vec3::ZERO,
        yaw: 0.0,
        time: 0.0,
        grip: Grip::Open(OPEN),
    };
    Ok(Box::new(Cell {
        world,
        arm,
        boxes,
        keys: vec![home, home],
        begun: 0.0,
        current: 0,
        time: 0.0,
        ride: 0.0,
        rides: 0,
        aim: 0.0,
        slide: 0.0,
        held: None,
        carrying: false,
    }))
}

/// Floor and four walls of a bin: centre and half extents in the bin frame.
fn walls() -> [(Vec3, Vec3); 5] {
    let h = BIN_HALF;
    [
        (Vec3::Y * WALL, Vec3::new(h.x, WALL, h.z)),
        (Vec3::new(h.x, h.y, 0.0), Vec3::new(WALL, h.y, h.z + WALL)),
        (Vec3::new(-h.x, h.y, 0.0), Vec3::new(WALL, h.y, h.z + WALL)),
        (Vec3::new(0.0, h.y, h.z), Vec3::new(h.x + WALL, h.y, WALL)),
        (Vec3::new(0.0, h.y, -h.z), Vec3::new(h.x + WALL, h.y, WALL)),
    ]
}

impl Cell {
    fn pose(&self, i: usize) -> Transform {
        self.world
            .scene
            .body_pose(self.boxes[i])
            .unwrap_or(Transform::from_translation(Vec3::NAN))
    }

    /// Plan one pick from the box's measured pose and the belt speed.
    fn plan(&mut self, i: usize) {
        let pose = self.pose(i);
        let ahead = pose.rotation * Vec3::X;
        let yaw = (-ahead.z).atan2(ahead.x);
        let bin = BOXES[i].0;
        let before = BOXES[..i].iter().filter(|b| b.0 == bin).count();
        let slot = Vec3::new(
            BINS[bin] + if before == 0 { -0.062 } else { 0.062 },
            2.0 * WALL + HALF.y + 0.012,
            BIN_Z,
        );
        let ride = Vec3::X * BELT_SPEED;
        let box_at = pose.position;
        let up = Vec3::Y * LIFT;
        let (open, grab) = (Grip::Open(OPEN), Grip::Squeeze(SQUEEZE));
        let still = Vec3::ZERO;
        let route = [
            (box_at + up * 0.6, ride, yaw, open),
            (box_at, ride, yaw, open),
            (box_at, ride, yaw, grab),
            (box_at + up, ride, yaw, grab),
            (slot + up * 1.3, still, 0.0, grab),
            (slot, still, 0.0, grab),
            (slot, still, 0.0, open),
            (slot + up * 1.3, still, 0.0, open),
        ];
        let last = self.keys[self.keys.len() - 1];
        self.keys = std::iter::once(Key {
            velocity: still,
            ..last
        })
        .chain(
            route
                .into_iter()
                .zip(TIMES)
                .map(|((at, velocity, yaw, grip), time)| Key {
                    at,
                    velocity,
                    yaw,
                    time,
                    grip,
                }),
        )
        .collect();
        self.begun = self.time;
        self.current = i;
    }

    /// Bin that holds box `i`, if any.
    fn bin_of(&self, i: usize) -> Option<usize> {
        let p = self.pose(i).position;
        BINS.iter().position(|&x| {
            (p.x - x).abs() < BIN_HALF.x
                && (p.z - BIN_Z).abs() < BIN_HALF.z
                && p.y < 2.0 * BIN_HALF.y
        })
    }

    fn sorted(&self) -> usize {
        (0..BOXES.len())
            .filter(|&i| self.bin_of(i) == Some(BOXES[i].0))
            .count()
    }
}

impl Scene for Cell {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let next = ((self.time - FIRST) / cycle()).floor();
            if next >= 0.0
                && (next as usize) < BOXES.len()
                && (self.keys.len() == 2 || next as usize > self.current)
            {
                self.plan(next as usize);
            }
            let since = self.time - self.begun;
            let (goal, stage) = if self.keys.len() == 2 {
                (super::arm::Goal::hold(HOME, Quat::IDENTITY), 0)
            } else {
                sweep_through(&self.keys, since)
            };
            self.arm.grip = self.keys[stage].grip;
            self.carrying = (4..=6).contains(&stage);
            self.arm.payload = if self.carrying { MASS } else { 0.0 };
            self.arm.drive(&mut self.world, &goal)?;
            self.world.step(DT)?;
            self.time += DT;

            let tool = self.arm.tool(&self.world)?;
            let pose = self.pose(self.current);
            let offset = tool.inverse().compose(&pose).position;
            let [left, right] = self.arm.openings(&self.world)?;
            let grasp = offset - Vec3::Z * (0.5 * (right - left));
            if stage == 2 && since + DT >= TIMES[0] + TIMES[1] {
                self.aim = self.aim.max(offset.length());
            }
            if self.carrying {
                let held = *self.held.get_or_insert(grasp);
                self.slide = self.slide.max((grasp - held).length());
            } else {
                self.held = None;
            }
            for i in 0..self.boxes.len() {
                let waiting = i > self.current || (i == self.current && (1..3).contains(&stage));
                if waiting && self.time > 0.3 {
                    let speed = self.world.scene.body_velocity(self.boxes[i])?.linear.x;
                    self.ride = self.ride.max((speed / BELT_SPEED - 1.0).abs());
                    self.rides += 1;
                }
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        draw_belt(canvas, self.time);
        for (x, tint) in BINS.into_iter().zip(TINTS) {
            let bin = Transform::from_translation(Vec3::new(x, 0.0, BIN_Z));
            for (k, (at, half)) in walls().into_iter().enumerate() {
                let color = if k == 0 {
                    palette::mix(tint, palette::GRAPHITE, 0.6)
                } else {
                    palette::mix(tint, palette::GRAPHITE, 0.25)
                };
                canvas.cuboid(bin.compose(&Transform::from_translation(at)), half, color);
            }
            for s in [-1.0, 1.0] {
                kit::rounded_box(
                    canvas,
                    bin.compose(&Transform::from_translation(Vec3::new(
                        0.0,
                        2.0 * BIN_HALF.y,
                        s * BIN_HALF.z,
                    ))),
                    Vec3::new(BIN_HALF.x + 0.012, 0.005, 0.011),
                    0.004,
                    kit::PAINT,
                    tint,
                );
                kit::rounded_box(
                    canvas,
                    bin.compose(&Transform::from_translation(Vec3::new(
                        s * BIN_HALF.x,
                        2.0 * BIN_HALF.y,
                        0.0,
                    ))),
                    Vec3::new(0.011, 0.005, BIN_HALF.z + 0.012),
                    0.004,
                    kit::PAINT,
                    tint,
                );
            }
        }
        for (i, (bin, _)) in BOXES.into_iter().enumerate() {
            let pose = self.pose(i);
            kit::rounded_box(canvas, pose, HALF, 0.003, kit::PAINT, TINTS[bin]);
            let band = palette::mix(TINTS[bin], palette::IVORY, 0.65);
            kit::rounded_box(
                canvas,
                pose,
                Vec3::new(0.007, HALF.y + 0.0006, HALF.z + 0.0006),
                0.002,
                kit::PAINT,
                band,
            );
        }
        self.arm.draw(canvas, &self.world, palette::SKY);
        let [a, b] = self.arm.openings(&self.world).unwrap_or([f64::NAN; 2]);
        canvas.text(format!(
            "belt speed      {BELT_SPEED:5.2} m/s   boxes ride within {:4.2} %",
            100.0 * self.ride
        ));
        canvas.text(format!(
            "sorted          {:5} of {}",
            self.sorted(),
            BOXES.len()
        ));
        canvas.text(format!(
            "gripper         {:5.1} mm    {}",
            1e3 * (a + b),
            if self.carrying { "carrying" } else { "open" }
        ));
        canvas.text(format!(
            "aim error       {:5.2} mm at worst",
            1e3 * self.aim
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let ridden = if self.rides > 0 { self.ride } else { f64::NAN };
        vec![
            Check::at_least(
                "boxes in the bin of their colour",
                self.sorted() as f64,
                BOXES.len() as f64,
                "",
            ),
            Check::at_most("box speed against belt speed", 100.0 * ridden, 2.0, "%"),
            Check::at_most(
                "tool to box offset when the pads close",
                1e3 * self.aim,
                3.0,
                "mm",
            ),
            Check::at_most(
                "creep of the box between the pads",
                1e3 * self.slide,
                1.0,
                "mm",
            ),
            Check::at_most(
                "peak demanded torque / motor limit",
                self.arm.demand,
                1.0,
                "",
            ),
        ]
    }
}

/// Belt with moving cleats, drive rollers, side rails and legs.
fn draw_belt(canvas: &mut Canvas, time: f64) {
    let (from, to) = BELT_ENDS;
    let radius = 0.030;
    let middle = Vec3::new(0.5 * (from + to), BELT_TOP - radius, BELT_Z);
    let half = Vec3::new(0.5 * (to - from), radius, BELT_HALF);
    canvas.cuboid(
        Transform::from_translation(middle),
        half,
        Color32::from_rgb(40, 46, 54),
    );
    for x in [from, to] {
        kit::hub(
            canvas,
            Vec3::new(x, middle.y, BELT_Z),
            Vec3::Z,
            BELT_HALF,
            radius,
            kit::PAINT,
            Color32::from_rgb(40, 46, 54),
        );
    }
    let pitch = 0.09;
    let shift = (BELT_SPEED * time).rem_euclid(pitch);
    let count = ((to - from) / pitch) as usize;
    for i in 0..count {
        let x = from + shift + i as f64 * pitch;
        canvas.cuboid(
            Transform::from_translation(Vec3::new(x, BELT_TOP, BELT_Z)),
            Vec3::new(0.0035, 0.0006, BELT_HALF - 0.006),
            Color32::from_rgb(84, 94, 108),
        );
    }
    for side in [-1.0, 1.0] {
        let z = BELT_Z + side * (BELT_HALF + 0.012);
        kit::rounded_box(
            canvas,
            Transform::from_translation(Vec3::new(middle.x, middle.y + 0.004, z)),
            Vec3::new(half.x + 0.03, 0.036, 0.009),
            0.004,
            kit::METAL,
            kit::ALLOY,
        );
        let mut x = to - 0.12;
        while x > from {
            kit::rounded_box(
                canvas,
                Transform::from_translation(Vec3::new(x, 0.05, z)),
                Vec3::new(0.014, 0.050, 0.012),
                0.003,
                kit::PAINT,
                kit::CARBON,
            );
            x -= 0.80;
        }
        for x in [from, to] {
            kit::hub(
                canvas,
                Vec3::new(x, middle.y, z + side * 0.010),
                Vec3::Z,
                0.004,
                0.016,
                kit::METAL,
                kit::CARBON,
            );
        }
    }
}
