use crate::harness::car::{self, Machine, MachineSpec};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_sim::runtime::BodyDesc;
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::devices::{AIR_DENSITY, DragSpec};
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{BrushTire, TireModel};
use molla_wind::Wind;
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "wind_race",
    about: "The green car sails past the balloons that the same wind carries.",
    look_for: "a row of balloons drifts with the air at 10 m/s. All cross the line at that speed. The red cars sail straight with the wind, slow down and fall behind the balloons. The green one sails 30 degrees off the wind, first falls a little behind, then passes through the row and leaves it behind: it travels faster with the wind than the wind itself. The lines on the ground are their tracks: the green one crosses the wind, the red ones follow it. The arrow at its mast is the wind the car feels; it comes from ahead and from the side, and still pushes the sail forwards. The sail is stiff and is pushed only square to its surface. The red cars are one simulated car drawn in several lanes.",
    view: View::Fixed(VIEW),
    seconds: 20.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const VIEW: crate::render::draw::Camera = camera([0.0, 1.5, 0.0], 17.0, 2.4, 0.26);
/// Speed of the wind, of the balloons and of the cars on the line (m/s).
const WIND: f64 = 10.0;
/// Course of the green car off the wind, and its sail off the car (deg).
const COURSE: f64 = 30.0;
const SAIL: f64 = 14.0;
const SAIL_AREA: f64 = 6.0;
/// Force square to a plate over dynamic pressure and area.
const PLATE: f64 = 1.2;
/// Height of the middle of the sail (m), and drag area of the hull (m²).
const SAIL_HEIGHT: f64 = 1.6;
const HULL: f64 = 0.15;
const ROLLING: f64 = 0.015;
const LOOKAHEAD: f64 = 6.0;
const STEPS: usize = 8;
const BALLOON: f64 = 0.45;
const SPACING: f64 = 6.0;
/// Distance of the red lanes, and the room (m) every car keeps along and across the wind.
const LANES: f64 = 10.0;
const ROOM: [f64; 2] = [3.2, 3.3];
/// Height of the balloons over the masts, and length of their strings (m).
const BALLOON_HEIGHT: f64 = 4.8;
const STRING: f64 = 1.3;
const POST: [f64; 2] = [0.06, 0.9];

fn spec() -> MachineSpec {
    MachineSpec {
        chassis_mass: 28.0,
        body_half: Vec3::new(1.2, 0.2, 0.3),
        cabin: false,
        wheel_mass: 3.0,
        wheel_inertia: 0.04,
        radius: 0.25,
        front_radius: None,
        width: 0.07,
        wheelbase: 2.0,
        com_ahead: 1.0,
        com_height: 0.4,
        track: 2.4,
        tyre: |radius, load| -> Arc<dyn TireModel> {
            let mut tyre = BrushTire::from_slip_stiffness(radius, load, 0.05, 12.0, 10.0, 0.9);
            tyre.rolling_resistance = ROLLING;
            Arc::new(tyre)
        },
        brake_torque: 0.0,
    }
}

/// A sail car in a world of its own, heading along X there.
struct Sailer {
    world: RigidWorld,
    car: Machine,
    /// Angle of its course off the wind and of the sail off the car (rad).
    course: f64,
    sail: f64,
    start: Vec3,
    /// Speed along the wind (m/s) and lead over the air (m), every frame.
    speeds: Vec<f64>,
    leads: Vec<f64>,
    /// Way over the ground from the start (m), every frame.
    way: Vec<Vec3>,
    lightest: f64,
}

/// A car with point mass that keeps its course: speed, way along and across the wind every step.
fn calculated(course: f64, sail: f64) -> Vec<[f64; 3]> {
    let spec = spec();
    let mass = spec.total_mass();
    let turning = mass + 4.0 * spec.wheel_inertia / (spec.radius * spec.radius);
    let (mut v, mut along, mut across) = (WIND, 0.0, 0.0);
    let h = 1e-3;
    let steps = (SPEC.seconds / h) as usize;
    let mut out = Vec::with_capacity(steps);
    for _ in 0..steps {
        // Air speed ahead and aside in the frame of the car.
        let air = [WIND * course.cos() - v, -WIND * course.sin()];
        let square = air[0] * sail.sin() - air[1] * sail.cos();
        let push = 0.5 * AIR_DENSITY * PLATE * SAIL_AREA * square * square.abs() * sail.sin();
        let hull = 0.5 * AIR_DENSITY * HULL * air[0].hypot(air[1]) * air[0];
        v += (push + hull - ROLLING * mass * car::G) / turning * h;
        along += v * course.cos() * h;
        across += v * course.sin() * h;
        out.push([v, along, across]);
    }
    out
}

impl Sailer {
    fn new(course: f64, sail: f64) -> Result<Self> {
        let mut world = RigidWorld::new()?;
        car::wheel_ground(&mut world, Vec3::new(500.0, 0.0, 50.0), 1.0, None)?;
        let mut car = car::build(&mut world, spec(), Vec3::ZERO)?;
        car.settle(&mut world, 1.0)?;
        let lift = Vec3::Y * (SAIL_HEIGHT - spec().com_height);
        let square = Quat::from_rotation_y(std::f64::consts::FRAC_PI_2 - sail);
        let sail_drag = DragSpec {
            body: car.chassis,
            frame: Transform::new(lift, square),
            area: Vec3::X * (PLATE * SAIL_AREA),
            density: AIR_DENSITY,
        };
        let hull_drag = DragSpec {
            body: car.chassis,
            frame: Transform::IDENTITY,
            area: Vec3::splat(HULL),
            density: AIR_DENSITY,
        };
        let aero = &mut world.devices.aero;
        aero.insert(&world.scene, sail_drag)?;
        aero.insert(&world.scene, hull_drag)?;
        aero.set_wind(Self::to_car(course) * (Vec3::X * WIND))?;
        car.launch(&mut world, WIND)?;
        let start = car.pose(&world).position.with_y(0.0);
        Ok(Self {
            world,
            car,
            course,
            sail,
            start,
            speeds: Vec::new(),
            leads: Vec::new(),
            way: vec![Vec3::ZERO],
            lightest: f64::INFINITY,
        })
    }

    /// Turn from the ground, where the wind blows along X, into the frame of the car's course.
    fn to_car(course: f64) -> Quat {
        Quat::from_rotation_y(course)
    }

    fn step(&mut self, dt: f64, time: f64) -> Result<()> {
        let h = dt / STEPS as f64;
        for _ in 0..STEPS {
            let pose = self.car.pose(&self.world);
            let heading = self.car.heading(&self.world).with_y(0.0).normalize();
            let rear = pose.position - heading * self.car.spec.com_ahead;
            let to = Vec3::new(LOOKAHEAD, 0.0, self.start.z - rear.z).normalize();
            let off = heading.cross(to).y.atan2(heading.dot(to));
            let steer = (2.0 * self.car.spec.wheelbase * off.sin() / LOOKAHEAD).atan();
            let input = VehicleInput {
                steer,
                ..Default::default()
            };
            self.car.vehicle.step(&mut self.world, input, h)?;
            for sample in self.world.wheels.samples(&self.world.scene) {
                if sample.dt > 0.0 {
                    let load = sample.output.force.dot(Vec3::Y);
                    self.lightest = self.lightest.min(load);
                }
            }
        }
        let velocity = self.velocity();
        self.speeds.push(velocity.x);
        self.leads.push(self.place().x - WIND * time);
        self.way.push(self.place());
        Ok(())
    }

    /// Way from the start, and velocity, over the ground.
    fn place(&self) -> Vec3 {
        let way = self.car.pose(&self.world).position.with_y(0.0) - self.start;
        Self::to_car(self.course).conjugate() * way
    }

    fn velocity(&self) -> Vec3 {
        Self::to_car(self.course).conjugate() * self.car.velocity(&self.world).linear
    }

    /// Line on the ground along the way the car has come, started from `lane` across the wind.
    fn draw_track(&self, canvas: &mut Canvas, colour: Color32, lane: f64) {
        let shift = Vec3::new(0.0, 0.02, lane);
        let last = self.way.len() - 1;
        let mut from = self.way[0];
        for i in (10..=last).step_by(10).chain([last]) {
            let to = self.way[i];
            let side = (to - from).cross(Vec3::Y).normalize_or_zero() * 0.07;
            let corners = [from - side, to - side, to + side, from + side];
            let below = from + shift - Vec3::Y * 2.0;
            canvas.quad(corners.map(|p| p + shift), below, colour);
            from = to;
        }
    }

    /// Outline of the car as drawn in `lane`: hull, axles with their wheels, mast and sail.
    fn outline(&self, lane: f64) -> Vec<Part> {
        let pose = self.car.pose(&self.world);
        let turn = Self::to_car(self.course).conjugate();
        let part = |a: [f64; 2], b: [f64; 2], radius: f64, span: [f64; 2]| {
            let place = |p: [f64; 2]| {
                let at = pose.transform_point(Vec3::new(p[0], 0.0, p[1]));
                turn * (at - self.start) + Vec3::Z * lane
            };
            Part {
                ends: [place(a), place(b)],
                radius,
                span,
            }
        };
        let track = 0.5 * self.car.spec.track;
        let mut parts = vec![
            part([-1.45, 0.0], [1.45, 0.0], 0.3, [0.0, 1.05]),
            part([-1.0, -track], [-1.0, track], 0.25, [0.0, 0.5]),
            part([1.0, -track], [1.0, track], 0.25, [0.0, 0.5]),
            part([0.0; 2], [0.0; 2], 0.05, [0.0, 3.35]),
        ];
        for row in 0..5 {
            let low = 0.55 + 0.54 * f64::from(row);
            let half = 1.45 * (1.0 - 0.45 * ((low - 0.55) / 2.7));
            let end = [half * self.sail.cos(), half * self.sail.sin()];
            parts.push(part(end.map(|v| -v), end, 0.02, [low, low + 0.54]));
        }
        parts
    }

    /// The car with its sail, started from `lane` across the wind.
    fn draw(&self, canvas: &mut Canvas, colour: Color32, lane: f64) {
        let first = canvas.triangles.len();
        let pose = self.car.pose(&self.world);
        let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y - 0.4, z));
        let track = 0.5 * self.car.spec.track;
        for x in [-1.0, 1.0] {
            let axle = [-track, track].map(|z| at(x, 0.25, z));
            canvas.cylinder(axle[0], axle[1], 0.035, palette::GRAPHITE);
        }
        let hull = pose.compose(&Transform::from_translation(Vec3::new(0.0, -0.2, 0.0)));
        car::taper(canvas, hull, [1.45, 0.24], [1.25, 0.3], 0.32, colour);
        canvas.ball(at(-0.75, 0.86, 0.0), 0.17, palette::IVORY);
        self.car.draw_wheels(&self.world, canvas);

        canvas.cylinder(at(0.0, 0.4, 0.0), at(0.0, 3.35, 0.0), 0.05, palette::IVORY);
        let along = Vec3::new(self.sail.cos(), 0.0, self.sail.sin());
        let normal = pose.rotation * Vec3::Y.cross(along);
        let corner = |x: f64, y: f64| at(x * along.x, y, x * along.z);
        let edge = |y: f64| 1.0 - 0.45 * ((y - 0.55) / 2.7);
        let rows = 5;
        for i in 0..rows {
            let y = |i: usize| 0.55 + 2.7 * i as f64 / rows as f64;
            let (low, high) = (y(i), y(i + 1));
            let shade = if i % 2 == 0 { colour } else { palette::IVORY };
            let q = [
                corner(-1.45 * edge(low), low),
                corner(1.45 * edge(low), low),
                corner(1.45 * edge(high), high),
                corner(-1.45 * edge(high), high),
            ];
            let middle = 0.5 * (q[0] + q[2]);
            canvas.quad(q.map(|p| p + normal * 0.02), middle, shade);
            canvas.quad(q.map(|p| p - normal * 0.02), middle, shade);
        }

        let turn = Self::to_car(self.course).conjugate();
        let shift = Vec3::Z * lane - turn * self.start;
        for triangle in &mut canvas.triangles[first..] {
            triangle.p = triangle.p.map(|p| turn * p + shift);
            if let Some(surface) = &mut triangle.surface {
                surface.normals = surface.normals.map(|n| turn * n);
            }
        }
    }
}

struct Race {
    green: Sailer,
    red: Sailer,
    air: RigidWorld,
    balloons: Vec<BodyHandle>,
    /// A balloon let go at rest, not drawn, and its drag over twice its mass (1/m).
    late: BodyHandle,
    catch_up: f64,
    /// Lanes of the red cars across the wind (m).
    lanes: Vec<f64>,
    posts: Vec<Vec3>,
    /// Lead (m) and speed along the wind (m/s) of the green and the red car at the end, and the
    /// time at which the green one passes the balloons (s), calculated beforehand.
    expected: [[f64; 2]; 2],
    passing: f64,
    time: f64,
    /// Smallest distance so far (m): green to red cars, balloons and posts, red cars to balloons
    /// and posts.
    closest: [f64; 5],
}

fn build() -> Result<Box<dyn Scene>> {
    let (course, sail) = (COURSE.to_radians(), SAIL.to_radians());
    let ahead = std::f64::consts::FRAC_PI_2;
    let paths = [calculated(course, sail), calculated(0.0, ahead)];
    let time = |i: usize| (i + 1) as f64 * 1e-3;
    let end = |path: &[[f64; 3]], course: f64| {
        let [v, along, _] = path[path.len() - 1];
        [along - WIND * SPEC.seconds, v * course.cos()]
    };
    let expected = [end(&paths[0], course), end(&paths[1], 0.0)];
    let passing = (0..paths[0].len())
        .find(|&i| time(i) > 1.0 && paths[0][i][1] > WIND * time(i))
        .ok_or("the green car does not pass the balloons")?;

    // The green car goes through the middle of a gap between two balloons.
    let mut air = RigidWorld::new()?;
    air.scene.set_gravity(Vec3::ZERO)?;
    air.devices.aero.set_wind(Wind::uniform(Vec3::X * WIND))?;
    let gap = (paths[0][passing][2] + 0.5 * SPACING).rem_euclid(SPACING);
    let mut balloons = Vec::new();
    // Mass of the skin, the gas and the air that moves along.
    let mass = 0.05 + 1.5 * AIR_DENSITY * 4.189 * BALLOON.powi(3);
    let drag_area = 0.47 * std::f64::consts::PI * BALLOON * BALLOON;
    for i in -5..27 {
        let place = Vec3::new(0.0, BALLOON_HEIGHT, gap + SPACING * f64::from(i));
        let body = air.scene.insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(place)),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(rigid::ball_inertia(mass, BALLOON)),
            }),
            ..Default::default()
        })?;
        let drag = DragSpec {
            body,
            frame: Transform::IDENTITY,
            area: Vec3::splat(drag_area),
            density: AIR_DENSITY,
        };
        air.devices.aero.insert(&air.scene, drag)?;
        let speed = if i < 26 { WIND } else { 0.0 };
        let start = SpatialVector::new(Vec3::X * speed, Vec3::ZERO);
        air.scene.set_body_velocity(body, start)?;
        balloons.push(body);
    }
    let late = balloons.pop().ok_or("no balloons")?;
    // Lanes in which no red car is in the way of the green one.
    let free = |lane: &f64| {
        let mut pairs = paths[0].iter().zip(&paths[1]);
        pairs.all(|(green, red)| apart([green[1] - red[1], green[2] - lane]))
    };
    let lanes: Vec<f64> = (-2..19)
        .map(|i| LANES * f64::from(i) - 4.0)
        .filter(free)
        .collect();
    let posts = (0..34)
        .map(|i| {
            let way = 10.0 * f64::from(i);
            Vec3::new(way * course.cos(), 0.0, way * course.sin()) + Vec3::new(2.0, 0.0, -3.5)
        })
        .filter(|p| lanes.iter().all(|lane| (p.z - lane).abs() > 1.8))
        .collect();
    Ok(Box::new(Race {
        green: Sailer::new(course, sail)?,
        red: Sailer::new(0.0, ahead)?,
        air,
        balloons,
        late,
        catch_up: 0.5 * AIR_DENSITY * drag_area / mass,
        lanes,
        posts,
        expected,
        passing: time(passing),
        time: 0.0,
        closest: [f64::INFINITY; 5],
    }))
}

/// Whether two cars `off` each other along and across the wind (m) are clear of each other.
fn apart(off: [f64; 2]) -> bool {
    off[0].abs() > ROOM[0] || off[1].abs() > ROOM[1]
}

/// Upright piece of an outline: the line between `ends` seen from above, thickened by `radius`,
/// from the height `span[0]` to `span[1]` (m).
struct Part {
    ends: [Vec3; 2],
    radius: f64,
    span: [f64; 2],
}

impl Part {
    /// Distance between two parts, negative where they overlap (m).
    fn gap(&self, other: &Self) -> f64 {
        let flat = |ends: [Vec3; 2]| ends.map(|p| p.with_y(0.0));
        let ([a, b], [c, d]) = (flat(self.ends), flat(other.ends));
        let side = |p: Vec3, q: Vec3, r: Vec3| (q - p).cross(r - p).y;
        let crossing = side(a, b, c) * side(a, b, d) < 0.0 && side(c, d, a) * side(c, d, b) < 0.0;
        let to_line = |p: Vec3, a: Vec3, b: Vec3| {
            let line = b - a;
            let part = ((p - a).dot(line) / line.length_squared().max(1e-12)).clamp(0.0, 1.0);
            (p - a - line * part).length()
        };
        let lines = to_line(a, c, d)
            .min(to_line(b, c, d))
            .min(to_line(c, a, b))
            .min(to_line(d, a, b));
        let lines = if crossing { 0.0 } else { lines };
        let aside = lines - self.radius - other.radius;
        let above = (self.span[0] - other.span[1]).max(other.span[0] - self.span[1]);
        if aside > 0.0 && above > 0.0 {
            aside.hypot(above)
        } else {
            aside.max(above)
        }
    }

    fn upright(at: Vec3, radius: f64, span: [f64; 2]) -> Self {
        Self {
            ends: [at; 2],
            radius,
            span,
        }
    }
}

/// Smallest distance between two outlines (m).
fn clearance(one: &[Part], other: &[Part]) -> f64 {
    let gaps = one.iter().flat_map(|a| other.iter().map(|b| a.gap(b)));
    gaps.fold(f64::INFINITY, f64::min)
}

/// Arrow along `way` with its tip at `tip`.
fn arrow(canvas: &mut Canvas, tip: Vec3, way: Vec3, colour: Color32) {
    let along = way.normalize_or_zero();
    let neck = tip - along * 0.45;
    canvas.cylinder(tip - way, neck, 0.05, colour);
    let pieces = 24;
    for i in 0..pieces {
        let part = |i: usize| i as f64 / pieces as f64;
        let (a, b) = (
            neck + along * (0.45 * part(i)),
            neck + along * (0.45 * part(i + 1)),
        );
        canvas.cylinder(a, b, 0.17 * (1.0 - part(i)), colour);
    }
}

impl Race {
    /// Keeps the smallest distances between cars, balloons and posts.
    fn measure(&mut self) {
        let balloons: Vec<Part> = self
            .balloons
            .iter()
            .filter_map(|b| self.air.scene.body_pose(*b).ok())
            .flat_map(|pose| {
                let (at, y) = (pose.position, pose.position.y);
                [
                    Part::upright(at, BALLOON, [y - BALLOON, y + BALLOON]),
                    Part::upright(at, 0.012, [y - STRING, y]),
                ]
            })
            .collect();
        let posts = self.posts.iter();
        let posts: Vec<Part> = posts
            .map(|p| Part::upright(*p, POST[0], [0.0, POST[1]]))
            .collect();
        let reds = self.lanes.iter().flat_map(|lane| self.red.outline(*lane));
        let reds: Vec<Part> = reds.collect();
        let green = self.green.outline(0.0);
        let now = [
            clearance(&green, &reds),
            clearance(&green, &balloons),
            clearance(&green, &posts),
            clearance(&reds, &balloons),
            clearance(&reds, &posts),
        ];
        for (closest, now) in self.closest.iter_mut().zip(now) {
            *closest = closest.min(now);
        }
    }

    /// Place of the row of balloons along the wind (m).
    fn front(&self) -> f64 {
        let places = self
            .balloons
            .iter()
            .filter_map(|b| self.air.scene.body_pose(*b).ok());
        places.map(|p| p.position.x).sum::<f64>() / self.balloons.len() as f64
    }

    fn graphs(&self) -> Panel {
        let mut sheet = Sheet::new(600, 800);
        let cars = [(&self.red, palette::CORAL), (&self.green, GREEN)];
        let steady = |value: f64| [(0.0, value), (SPEC.seconds, value)];
        let frame = |i: usize| (i + 1) as f64 / 30.0;
        for (row, (title, y, ticks, air)) in [
            (
                "Speed along the wind, m/s",
                (8.0, 13.0),
                &[8.0, 10.0, 12.0][..],
                WIND,
            ),
            (
                "Ahead of the balloons, m",
                (-20.0, 20.0),
                &[-20.0, -10.0, 0.0, 10.0, 20.0],
                0.0,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let top = 14 + 392 * row;
            sheet.text(20, top, title, tone::INK);
            sheet.text(400, top, "blue: balloons", tone::INK);
            let area = Area(60, top + 34, 520, 300);
            let axes = Axes {
                x: (0.0, SPEC.seconds),
                y,
                x_ticks: &[0.0, 5.0, 10.0, 15.0, 20.0],
                y_ticks: ticks,
            };
            let map = sheet.axes(area, &axes);
            sheet.curve(area, &map, steady(air).into_iter(), 4.0, palette::SKY);
            for (car, colour) in cars {
                let list = if row == 0 { &car.speeds } else { &car.leads };
                let points = list.iter().enumerate().map(|(i, v)| (frame(i), *v));
                sheet.curve(area, &map, points, 3.0, colour);
            }
        }
        sheet.into_panel("Same wind, same sail")
    }
}

const GREEN: Color32 = Color32::from_rgb(46, 184, 92);

impl Scene for Race {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        for _ in 0..2 {
            self.air.step(0.5 * dt)?;
        }
        self.green.step(dt, self.time)?;
        self.red.step(dt, self.time)?;
        self.measure();
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let green = self.green.place();
        let front = self.front();
        let near = |p: Vec3| (p - green.with_x(front)).length() < 75.0;
        car::paint_strip(
            canvas,
            Vec3::new(-0.15, 0.0, -40.0),
            Vec3::new(0.15, 0.0, 60.0),
            palette::GRAPHITE,
        );
        for &post in self.posts.iter().filter(|p| near(**p)) {
            canvas.cylinder(post, post + Vec3::Y * POST[1], POST[0], palette::AMBER);
        }
        for pose in self
            .balloons
            .iter()
            .filter_map(|b| self.air.scene.body_pose(*b).ok())
        {
            let at = pose.position;
            if near(at) {
                canvas.ball(at, BALLOON, palette::SKY);
                canvas.rod(at - Vec3::Y * STRING, at, 0.012, 6, palette::GRAPHITE);
            }
        }
        for &lane in &self.lanes {
            if near(self.red.place() + Vec3::Z * lane) {
                self.red.draw_track(canvas, palette::CORAL, lane);
                self.red.draw(canvas, palette::CORAL, lane);
            }
        }
        self.green.draw_track(canvas, GREEN, 0.0);
        canvas.hero(|canvas| self.green.draw(canvas, GREEN, 0.0));
        let felt = Vec3::X * WIND - self.green.velocity().with_y(0.0);
        arrow(canvas, green + Vec3::Y * 3.7, felt * 0.35, palette::VIOLET);
        let along = |car: &Sailer| reading(car.speeds.last().copied(), 5, 1);
        canvas.text(format!(
            "balloons  {} m/s with the wind",
            reading(Some(WIND), 5, 1)
        ));
        canvas.text(format!(
            "green car {} m/s with the wind",
            along(&self.green)
        ));
        canvas.text(format!("red cars  {} m/s with the wind", along(&self.red)));
        canvas.text(format!(
            "arrow: the wind the green car feels, {:.1} m/s",
            felt.length()
        ));
        let lead = green.x - front;
        canvas.camera = Some(crate::render::draw::Camera {
            target: Vec3::new(front + 0.68 * lead, 1.5, green.z),
            distance: VIEW.distance + 0.015 * lead * lead,
            ..VIEW
        });
        canvas.side = Some(1.0 / 3.0);
        canvas.panel_with(|| self.graphs());
    }

    fn sample(&self) -> Result<Sample> {
        let finite = self.green.place().is_finite()
            && self.red.place().is_finite()
            && self.front().is_finite();
        Ok(Sample {
            finite,
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let last = |list: &[f64]| list.last().copied().unwrap_or(f64::NAN);
        let leads = self.green.leads.iter().enumerate();
        let passed = leads.filter(|(_, lead)| **lead <= 0.0).last();
        let passed = passed.map_or(f64::NAN, |(i, _)| (i + 2) as f64 / 30.0);
        let off = |car: &Sailer, i: usize| {
            let expected = self.expected[i][1];
            100.0 * (last(&car.speeds) / expected - 1.0).abs()
        };
        let [green, red] = self.expected;
        let late = self.air.scene.body_pose(self.late);
        let late = late.map_or(f64::NAN, |p| p.position.x);
        let behind = (1.0 + self.catch_up * WIND * self.time).ln() / self.catch_up;
        let mut checks = vec![
            Check::at_most(
                format!(
                    "green car passes the balloons at {passed:.1} s, calculated {:.1} s, off 10.5 s",
                    self.passing
                ),
                (passed - 10.5).abs(),
                2.5,
                "s",
            ),
            Check::at_least(
                format!(
                    "green car ahead of the balloons at the end, calculated {:.1} m",
                    green[0]
                ),
                last(&self.green.leads),
                5.0,
                "m",
            ),
            Check::at_most(
                format!(
                    "speed of the green car off the calculated {:.2} m/s",
                    green[1]
                ),
                off(&self.green, 0),
                10.0,
                "%",
            ),
            Check::at_most(
                format!("speed of the red cars off the calculated {:.2} m/s", red[1]),
                off(&self.red, 1),
                10.0,
                "%",
            ),
            Check::at_least(
                "lightest load on a wheel of either car",
                self.green.lightest.min(self.red.lightest),
                1.0,
                "N",
            ),
            Check::at_most(
                "balloons off the way of the air",
                (self.front() - WIND * self.time).abs(),
                0.1,
                "m",
            ),
            Check::at_most(
                format!("balloon let go at rest, off the calculated {behind:.1} m behind the air"),
                (late - WIND * self.time + behind).abs(),
                0.5,
                "m",
            ),
        ];
        let pairs = [
            "green car and a red car",
            "green car and a balloon with its string",
            "green car and a post",
            "red cars and a balloon with its string",
            "red cars and a post",
        ];
        for (pair, closest) in pairs.into_iter().zip(self.closest) {
            let name = format!("smallest distance between {pair}");
            checks.push(Check::at_least(name, closest, 0.1, "m"));
        }
        checks
    }
}
