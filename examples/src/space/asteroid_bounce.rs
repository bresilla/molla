use super::craft;
use crate::harness::follow::Follow;
use crate::harness::prelude::*;
use crate::robots::kit;
use molla_sim::ColliderMass;
use molla_sim::Heightfield;
use molla_sim::runtime::{BodyDesc, ColliderDesc};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "asteroid_bounce",
    about: "A small lander touches an asteroid, bounces for minutes and rests far from where it hit.",
    look_for: "in this weak gravity a touch at walking-snail speed throws the lander metres high; it tumbles from hop to hop, each one lower, until it lies still.",
    view: View::Orbit {
        start: camera([0.0, 1.5, 0.0], 5.0, 0.35, 0.24),
        rate: 0.0,
    },
    seconds: 28.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Seconds in one unit of time of the solver, which keeps speeds and forces near one.
const UNIT: f64 = 100.0;
/// Seconds shown in one second of film.
const LAPSE: f64 = 40.0;
const STEPS: usize = 16;
/// Gravity of a rubble asteroid 0.9 km across (m/s²).
const GRAVITY: f64 = 1.5e-4;
/// Lander: mass, half sizes and radius of the rubber balls at its corners.
const MASS: f64 = 10.0;
const HALF: Vec3 = Vec3::new(0.20, 0.13, 0.17);
const BALL: f64 = 0.045;
const BOUNCE: f64 = 0.6;
const FRICTION: f64 = 0.6;
/// Speed of the lander at the start (m/s), its spin (rad/s) and its height over the ground.
const ARRIVAL: Vec3 = Vec3::new(0.0352, -0.0365, -0.0091);
const SPIN: Vec3 = Vec3::new(0.0018, -0.0003, -0.0012);
const DROP: f64 = 2.0;
/// Ground: first corner, cell size and samples along X and Z.
const CORNER: [f64; 2] = [-7.0, -11.0];
const CELL: f64 = 0.4;
const GRID: [usize; 2] = [121, 56];
const ROCKS: usize = 120;

/// Height of the bare ground.
fn ground(x: f64, z: f64) -> f64 {
    let wave = |kx: f64, kz: f64, p: f64| (kx * x + kz * z + p).sin();
    1.3 + 0.34 * wave(0.23, 0.11, 0.4)
        + 0.22 * wave(-0.16, 0.47, 1.9)
        + 0.10 * wave(0.83, -0.62, 3.1)
        + 0.06 * wave(1.37, 1.05, 0.7)
}

/// Repeatable number in 0..1.
fn chance(seed: usize) -> f64 {
    let x = (seed as f64 * 12.9898 + 4.1414).sin() * 43758.5453;
    x - x.floor()
}

/// Corners of an icosahedron and its faces.
fn icosahedron() -> ([Vec3; 12], [[usize; 3]; 20]) {
    let g = 0.5 * (1.0 + 5.0_f64.sqrt());
    let corner = |x: f64, y: f64, z: f64| Vec3::new(x, y, z).normalize();
    let points = [
        corner(-1.0, g, 0.0),
        corner(1.0, g, 0.0),
        corner(-1.0, -g, 0.0),
        corner(1.0, -g, 0.0),
        corner(0.0, -1.0, g),
        corner(0.0, 1.0, g),
        corner(0.0, -1.0, -g),
        corner(0.0, 1.0, -g),
        corner(g, 0.0, -1.0),
        corner(g, 0.0, 1.0),
        corner(-g, 0.0, -1.0),
        corner(-g, 0.0, 1.0),
    ];
    let faces = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    (points, faces)
}

/// World corners of boulder `k`, half sunk in the ground.
fn rock(k: usize) -> [Vec3; 12] {
    let pick = |i: usize| chance(31 * k + i + 1);
    let size = 0.10 + 0.75 * pick(0).powi(4);
    let width = [(GRID[0] - 1) as f64 * CELL, (GRID[1] - 1) as f64 * CELL];
    let x = CORNER[0] + 1.2 + (width[0] - 2.4) * pick(1);
    let z = CORNER[1] + 1.2 + (width[1] - 2.4) * pick(2);
    let at = Vec3::new(x, ground(x, z) + 0.15 * size, z);
    let turn = Quat::from_rotation_y(TAU * pick(3)) * Quat::from_rotation_x(TAU * pick(4));
    let stretch = Vec3::new(1.0, 0.65 + 0.2 * pick(5), 0.75 + 0.3 * pick(6));
    let (points, _) = icosahedron();
    std::array::from_fn(|i| {
        at + (turn * points[i]) * stretch * (size * (0.92 + 0.16 * pick(7 + i)))
    })
}

/// State of the lander when it left the ground.
#[derive(Clone, Copy)]
struct Flight {
    time: f64,
    at: Vec3,
    velocity: Vec3,
    spin: Vec3,
}

struct Bounce {
    world: RigidWorld,
    lander: BodyHandle,
    rocks: Vec<[Vec3; 12]>,
    time: f64,
    flight: Option<Flight>,
    first: Option<Vec3>,
    /// Contacts with the ground that came after a flight.
    touches: usize,
    restitution: Option<f64>,
    /// Largest distance from the parabola and largest relative change of the angular momentum in flight.
    stray: f64,
    twist: f64,
    highest: f64,
    path: Vec<Vec3>,
    height: Follow,
    seen: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world
        .scene
        .set_gravity(Vec3::NEG_Y * (GRAVITY * UNIT * UNIT))?;
    world.solver.substeps = 1;
    let asteroid = rigid::fixed(&mut world, Transform::IDENTITY)?;
    let heights = (0..GRID[1])
        .flat_map(|j| (0..GRID[0]).map(move |i| node(i, j).y))
        .collect();
    let field = Heightfield {
        nx: GRID[0] as u32,
        nz: GRID[1] as u32,
        cell_size: CELL,
        cell_size_z: CELL,
        origin: Vec3::new(CORNER[0], 0.0, CORNER[1]),
        heights,
    };
    let rough = |world: &mut RigidWorld, geometry: ColliderGeometry| {
        rigid::collider(world, asteroid, geometry, FRICTION, BOUNCE)
    };
    rough(&mut world, ColliderGeometry::Heightfield(field))?;
    let rocks: Vec<_> = (0..ROCKS).map(rock).collect();
    for rock in &rocks {
        rough(&mut world, ColliderGeometry::ConvexHull(rock.to_vec()))?;
    }
    let start = Vec3::new(-3.5, ground(-3.5, 0.0) + DROP, 0.0);
    let pose = Transform::new(
        start,
        Quat::from_rotation_z(0.5) * Quat::from_rotation_x(0.35),
    );
    let inertia = rigid::box_inertia(MASS, HALF);
    let lander = world.scene.insert_body(BodyDesc {
        params: molla_sim::BodyParams::new().with_pose(pose),
        additional_mass: Some(molla_sim::MassProperties {
            mass: MASS,
            local_com: Vec3::ZERO,
            inertia: Mat3::from_diagonal(inertia),
        }),
        velocity: SpatialVector::new(ARRIVAL * UNIT, SPIN * UNIT),
        ..Default::default()
    })?;
    let mut skin = |geometry: ColliderGeometry, at: Vec3| -> Result<()> {
        let mut desc = ColliderDesc::new(geometry);
        desc.parent = Some(lander);
        desc.pose = Transform::from_translation(at);
        desc.mass = ColliderMass::Mass(0.0);
        desc.friction = FRICTION;
        desc.restitution = BOUNCE;
        world.scene.insert_collider(desc)?;
        Ok(())
    };
    skin(ColliderGeometry::Cuboid { half_extents: HALF }, Vec3::ZERO)?;
    for corner in corners() {
        skin(ColliderGeometry::Ball { radius: BALL }, corner)?;
    }
    Ok(Box::new(Bounce {
        world,
        lander,
        rocks,
        time: 0.0,
        flight: Some(Flight {
            time: 0.0,
            at: start,
            velocity: ARRIVAL * UNIT,
            spin: pose.rotation
                * (Mat3::from_diagonal(inertia) * (pose.rotation.inverse() * (SPIN * UNIT))),
        }),
        first: None,
        touches: 0,
        restitution: None,
        stray: 0.0,
        twist: 0.0,
        highest: 0.0,
        path: vec![start],
        height: Follow::default(),
        seen: DROP,
    }))
}

fn node(i: usize, j: usize) -> Vec3 {
    let (x, z) = (CORNER[0] + CELL * i as f64, CORNER[1] + CELL * j as f64);
    Vec3::new(x, ground(x, z), z)
}

/// Centres of the rubber balls.
fn corners() -> impl Iterator<Item = Vec3> {
    (0..8).map(|i| {
        let side = |bit: usize| if i & bit == 0 { -1.0 } else { 1.0 };
        Vec3::new(side(1), side(2), side(4)) * (HALF - Vec3::splat(0.3 * BALL))
    })
}

impl Bounce {
    fn pose(&self) -> Transform {
        self.world
            .scene
            .body_pose(self.lander)
            .unwrap_or(Transform::IDENTITY)
    }

    fn velocity(&self) -> SpatialVector {
        self.world
            .scene
            .body_velocity(self.lander)
            .unwrap_or(SpatialVector::ZERO)
    }

    /// Angular momentum about the lander's own centre.
    fn spin(&self) -> Vec3 {
        let turn = self.pose().rotation;
        let inertia = Mat3::from_diagonal(rigid::box_inertia(MASS, HALF));
        turn * (inertia * (turn.inverse() * self.velocity().angular))
    }

    /// Points that push on the lander now: place and normal away from the ground.
    fn touching(&self) -> Vec<(Vec3, Vec3)> {
        self.world
            .contact_pairs()
            .iter()
            .flat_map(|pair| {
                let side = if pair.bodies[1] == Some(self.lander) {
                    1.0
                } else {
                    -1.0
                };
                pair.points
                    .iter()
                    .filter(|p| p.normal_impulse > 0.0)
                    .map(move |p| (p.point, p.normal * side))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Distance of the lander now from the parabola of the flight, and the change of its spin.
    fn compare(&mut self, flight: Flight) {
        let t = self.time - flight.time;
        let fall = Vec3::NEG_Y * (0.5 * GRAVITY * UNIT * UNIT * t * t);
        let there = flight.at + flight.velocity * t + fall;
        self.stray = self.stray.max(self.pose().position.distance(there));
        let turned = (self.spin() - flight.spin).length() / flight.spin.length().max(1e-9);
        self.twist = self.twist.max(turned);
    }
}

impl Scene for Bounce {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / UNIT / STEPS as f64;
        for _ in 0..STEPS {
            let (pose, before) = (self.pose(), self.velocity());
            if let Some(flight) = self.flight {
                self.compare(flight);
            }
            self.world.step(h)?;
            self.time += h;
            let touching = self.touching();
            let now = self.pose().position;
            if touching.is_empty() {
                if self.flight.is_none() {
                    self.flight = Some(Flight {
                        time: self.time,
                        at: now,
                        velocity: self.velocity().linear,
                        spin: self.spin(),
                    });
                }
            } else {
                if let Some(flight) = self.flight.take()
                    && self.time - flight.time > 0.1
                {
                    self.touches += 1;
                }
                if self.first.is_none() {
                    self.first = Some(now);
                    let (point, normal) = touching[0];
                    let after = self.velocity();
                    let arm = point - pose.position;
                    let speed = |v: SpatialVector| normal.dot(v.linear + v.angular.cross(arm));
                    self.restitution = Some(-speed(after) / speed(before));
                }
            }
            if self.first.is_some() {
                self.highest = self.highest.max(now.y - ground(now.x, now.z));
            }
        }
        let at = self.pose().position;
        self.path.push(at);
        let height = (at.y - ground(at.x, at.z)).max(0.3);
        self.seen = self.height.step(0, Vec3::Y * height, 0.9, dt / LAPSE).y;
        Ok(())
    }

    fn slowdown(&self) -> f64 {
        1.0 / LAPSE
    }

    fn draw(&self, canvas: &mut Canvas) {
        let plain = palette::mix(palette::IVORY, palette::SKY, 0.22);
        let points: Vec<Vec3> = (0..GRID[1])
            .flat_map(|j| (0..GRID[0]).map(move |i| node(i, j)))
            .collect();
        let mut cells = Vec::new();
        for j in 0..GRID[1] - 1 {
            for i in 0..GRID[0] - 1 {
                let a = j * GRID[0] + i;
                let c = a + GRID[0];
                cells.extend([[a, c, a + 1], [a + 1, c, c + 1]]);
            }
        }
        canvas.ground(|canvas| {
            canvas.surface(&points, &cells, plain);
            // Lines every two cells follow the slopes.
            let line = palette::mix(plain, palette::GRAPHITE, 0.35);
            for j in (0..GRID[1]).step_by(2) {
                let row: Vec<Vec3> = (0..GRID[0]).map(|i| node(i, j)).collect();
                canvas.polyline(&row, 0.006, line);
            }
            for i in (0..GRID[0]).step_by(2) {
                let row: Vec<Vec3> = (0..GRID[1]).map(|j| node(i, j)).collect();
                canvas.polyline(&row, 0.006, line);
            }
            draw_sides(canvas, palette::mix(plain, palette::GRAPHITE, 0.3));
            let (_, faces) = icosahedron();
            for rock in &self.rocks {
                let inside = rock.iter().copied().sum::<Vec3>() / 12.0;
                for [a, b, c] in faces {
                    canvas.quad(
                        [rock[a], rock[b], rock[c], rock[c]],
                        inside,
                        palette::VIOLET,
                    );
                }
            }
        });
        canvas.polyline(&self.path, 0.012, palette::AMBER);
        let pose = self.pose();
        canvas.hero(|canvas| draw_lander(canvas, pose));
        let floor = ground(pose.position.x, pose.position.z);
        let mut view = SPEC.view.at(0.0);
        view.distance = 2.9 + 1.55 * self.seen;
        canvas.camera = Some(view);
        canvas.focus = Some(pose.position.with_y(floor + 0.15 + 0.5 * self.seen));
        let speed = self.velocity().linear.length() / UNIT;
        let far = self.first.map(|p| (pose.position - p).with_y(0.0).length());
        canvas.text(format!("shown {LAPSE:.0} times faster than it happens"));
        canvas.text(format!("speed              {:5.1} cm/s", 100.0 * speed));
        canvas.text(format!(
            "height             {:5.1} m",
            (pose.position.y - floor).max(0.0)
        ));
        canvas.text(format!("from first touch   {} m", reading(far, 5, 1)));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        let energy = rigid::energy(&self.world, &[self.lander])?;
        let sunk = self
            .world
            .contact_pairs()
            .iter()
            .flat_map(|p| p.points.iter().map(|c| c.penetration))
            .fold(0.0, f64::max);
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: energy,
                scale: MASS * GRAVITY * UNIT * UNIT * DROP,
            }),
            clearance: Some(-sunk),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let end = self.pose().position;
        let far = self.first.map_or(0.0, |p| (end - p).with_y(0.0).length());
        let v = self.velocity();
        let speed = (v.linear.length() + v.angular.length() * HALF.length()) / UNIT;
        vec![
            Check::at_most(
                "flights off the parabola of free fall",
                1e3 * self.stray,
                10.0,
                "mm",
            ),
            Check::at_most(
                "change of the spin in flight",
                100.0 * self.twist,
                1e-6,
                "%",
            ),
            Check::within(
                "first bounce off the restitution of the material",
                100.0 * (self.restitution.unwrap_or(f64::NAN) / BOUNCE - 1.0),
                1.0,
                "%",
            ),
            Check::at_least("hops", self.touches as f64, 4.0, ""),
            Check::at_least("highest hop", self.highest, 1.0, "m"),
            Check::at_least("rest from the first touch", far, 8.0, "m"),
            Check::at_most("speed at the end", 1e3 * speed, 0.1, "mm/s"),
        ]
    }
}

/// Cut sides of the piece of ground, down to the floor.
fn draw_sides(canvas: &mut Canvas, color: Color32) {
    let inside = (node(0, 0) + node(GRID[0] - 1, GRID[1] - 1)) * 0.5;
    let mut wall = |a: Vec3, b: Vec3| {
        canvas.quad([a, b, b.with_y(0.0), a.with_y(0.0)], inside, color);
    };
    for i in 1..GRID[0] {
        for j in [0, GRID[1] - 1] {
            wall(node(i - 1, j), node(i, j));
        }
    }
    for j in 1..GRID[1] {
        for i in [0, GRID[0] - 1] {
            wall(node(i, j - 1), node(i, j));
        }
    }
}

fn draw_lander(canvas: &mut Canvas, pose: Transform) {
    kit::rounded_box(
        canvas,
        pose,
        HALF - Vec3::splat(0.006),
        0.02,
        kit::PAINT,
        palette::TEAL,
    );
    let place =
        |at: Vec3, turn: Quat| Transform::new(pose.transform_point(at), pose.rotation * turn);
    let flat = Quat::from_rotation_x(-std::f64::consts::FRAC_PI_2);
    for (y, turn) in [(1.0, flat), (-1.0, flat.inverse())] {
        craft::solar_panel(
            canvas,
            place(Vec3::Y * y * HALF.y, turn),
            Vec3::new(0.72 * HALF.x, 0.7 * HALF.z, 0.004),
            palette::IVORY,
        );
    }
    for z in [-1.0, 1.0] {
        kit::rounded_box(
            canvas,
            place(Vec3::Z * z * HALF.z, Quat::IDENTITY),
            Vec3::new(0.66 * HALF.x, 0.6 * HALF.y, 0.005),
            0.004,
            kit::METAL,
            craft::FOIL,
        );
    }
    for x in [-1.0, 1.0] {
        let at = pose.transform_point(Vec3::X * x * HALF.x);
        kit::hub(
            canvas,
            at,
            pose.rotation * Vec3::X,
            0.006,
            0.06,
            kit::METAL,
            palette::GRAPHITE,
        );
    }
    for corner in corners() {
        canvas.ball(pose.transform_point(corner), BALL, palette::CORAL);
    }
}
