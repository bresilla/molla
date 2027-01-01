use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::sprung_buggy::{self as buggy, Rear};
use crate::harness::{outdoor, tone};
use molla_sim::Heightfield;
use molla_solvers::suspension::{BumpRubber, Linkage};
use molla_solvers::vehicle::{Ride, Vehicle, VehicleInput};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "suspension_course",
    about: "An open buggy on double wishbones takes bumps, a washboard and a jump.",
    look_for: "arms swing and springs work while the body stays nearly level; one-sided bumps lift one wheel and drop the other, and the springs go deep at the landing.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], CLOSE[0], CLOSE[1], CLOSE[2])),
    seconds: 17.5,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const STEP: f64 = 1.0 / 240.0;
const SPEED: f64 = 8.0;
const WHEELBASE: f64 = buggy::FRONT - buggy::REAR;
/// Undamped bounce frequency of the body on its springs alone.
const RIDE_HZ: f64 = 1.5;
const RIDE_DAMPING: f64 = 0.35;
/// Wheel travel down and up from rest before a stop touches (m).
const TRAVEL: [f64; 2] = [-0.17, 0.15];
/// Free height of the bump rubber on each damper rod (m), and two points of its measured
/// curve: relative squeeze and force (N), the last one fully squeezed. Example E1 of
/// US 10,737,543 B2.
const RUBBER: f64 = 0.0294;
const RUBBER_CURVE: [[f64; 2]; 2] = [[0.5, 603.0], [0.769, 10_000.0]];
/// Downward speed the body starts with.
const PUSH: f64 = 0.45;
/// Time the buggy stands before the film, to find its height at rest (s).
const SETTLE: f64 = 2.5;

const COURSE: f64 = 190.0;
const START: f64 = -66.0;
const CELL: f64 = 0.08;
const LANE: f64 = 9.0;
const BUMPS: [f64; 2] = [-45.0, -40.0];
const BUMP: (f64, f64) = (0.09, 1.0);
const WASHBOARD: f64 = -31.0;
/// One washboard wave per wheelbase, so all wheels ride it in phase.
const WAVE: f64 = WHEELBASE;
const WAVES: f64 = 11.0;
const RIPPLE: f64 = 0.03;
const TWIST: f64 = 5.0;
const TWISTS: usize = 6;
const TWIST_HEIGHT: f64 = 0.16;
const JUMP: f64 = 37.0;
/// Speed over the ramp, and where the car starts to build it.
const DASH: f64 = 11.0;
const DASH_FROM: f64 = 25.5;
/// Lengths of the take-off and landing ramps and the height between them.
const KICKER: f64 = 8.0;
const LANDING: f64 = 9.0;
const CREST: f64 = 0.8;
/// Distance, yaw and pitch of the camera at the front axle, at one spring and at the jump.
const CLOSE: [f64; 3] = [3.7, 1.27, 0.19];
const SPRING: [f64; 3] = [1.75, 1.36, 0.12];
const FAR: [f64; 3] = [5.0, 0.77, 0.13];
/// Stretch of the washboard (x, m) over which the camera is at the near front spring.
const LOOK: [f64; 4] = [-48.0, -29.0, -14.0, 3.0];
/// Stretches (x, m) over which the camera draws back for the jump and comes close again.
const DRAW_BACK: [f64; 2] = [11.0, 41.0];
const COME_CLOSE: [f64; 2] = [55.0, 88.0];

/// Paint of the raised ground in each part of the course: speed bumps, washboard, one-sided
/// bumps and the jump.
fn section(x: f64) -> Color32 {
    if x < WASHBOARD - 1.0 {
        palette::CORAL
    } else if x < TWIST - 1.0 {
        palette::VIOLET
    } else if x < JUMP - 1.0 {
        palette::TEAL
    } else {
        palette::SKY
    }
}

fn hump(s: f64) -> f64 {
    if (0.0..1.0).contains(&s) {
        0.5 - 0.5 * (TAU * s).cos()
    } else {
        0.0
    }
}

/// Whether a place lies on the footprint of an obstacle.
fn raised(x: f64, z: f64) -> bool {
    let twist = (0..TWISTS).any(|k| {
        let side = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        (0.0..2.0).contains(&(x - TWIST - k as f64 * 3.4)) && z * side > 0.0
    });
    twist
        || BUMPS.iter().any(|b| (0.0..BUMP.1).contains(&(x - b)))
        || (0.0..WAVES * WAVE).contains(&(x - WASHBOARD)) && terrain(x, 0.0) > 0.2 * RIPPLE
        || (0.0..KICKER + LANDING).contains(&(x - JUMP))
}

fn terrain(x: f64, z: f64) -> f64 {
    let mut h = 0.0;
    for b in BUMPS {
        h += BUMP.0 * hump((x - b) / BUMP.1);
    }
    let s = (x - WASHBOARD) / WAVE;
    if (0.0..WAVES).contains(&s) {
        h += RIPPLE * (1.0 - (TAU * s).cos());
    }
    for k in 0..TWISTS {
        let side = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        let across = ((z * side - 0.15) / 0.4).clamp(0.0, 1.0);
        h += TWIST_HEIGHT * hump((x - TWIST - k as f64 * 3.4) / 2.0) * across;
    }
    let j = x - JUMP;
    h + if (0.0..KICKER).contains(&j) {
        CREST * (j / KICKER).powi(2)
    } else if (KICKER..KICKER + LANDING).contains(&j) {
        CREST * (1.0 - (j - KICKER) / LANDING)
    } else {
        0.0
    }
}

/// Linear two-mass model of a quarter of the car on its strut and tyre.
struct QuarterCar {
    sprung: f64,
    unsprung: f64,
    spring: f64,
    damper: f64,
}

type Complex = [f64; 2];

fn mul(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn add(a: Complex, b: Complex) -> Complex {
    [a[0] + b[0], a[1] + b[1]]
}

fn div(a: Complex, b: Complex) -> Complex {
    let n = b[0] * b[0] + b[1] * b[1];
    let c = mul(a, [b[0], -b[1]]);
    [c[0] / n, c[1] / n]
}

impl QuarterCar {
    /// Masses at a wheel, and its spring and damper through the lever of the arms.
    fn new() -> Self {
        let sprung = buggy::MASS / 4.0;
        let bones = buggy::wishbones();
        let arms = bones.lower.mass + bones.upper.mass;
        let unsprung = bones.wheel.mass + bones.upright_mass;
        let bones = bones
            .with_wheel_rates(ride().rates(sprung * 9.81))
            .expect("wishbones that reach their travel");
        let ratio = bones.motion_ratio(0.0).expect("motion ratio at rest");
        let spring = bones
            .wheel_rate(&bones.coil, 0.0)
            .expect("wheel rate at rest");
        // An arm carries a third of its mass at either end.
        Self {
            sprung: sprung + arms / 3.0,
            unsprung: unsprung + arms / 3.0,
            spring,
            damper: bones.coil.bump * ratio * ratio,
        }
    }

    fn natural(&self) -> f64 {
        (self.spring / self.sprung).sqrt()
    }

    fn stiffness(&self, s: Complex) -> [Complex; 3] {
        let s2 = mul(s, s);
        let strut = [self.spring + self.damper * s[0], self.damper * s[1]];
        let tyre = [
            buggy::TYRE_RATE + buggy::TYRE_DAMPING * s[0],
            buggy::TYRE_DAMPING * s[1],
        ];
        let body = add([self.sprung * s2[0], self.sprung * s2[1]], strut);
        let wheel = add([self.unsprung * s2[0], self.unsprung * s2[1]], strut);
        [body, strut, add(wheel, tyre)]
    }

    fn characteristic(&self, s: Complex) -> Complex {
        let [body, strut, wheel] = self.stiffness(s);
        let c = mul(strut, strut);
        add(mul(body, wheel), [-c[0], -c[1]])
    }

    /// Damped bounce frequency from the characteristic root nearest the body mode (Hz).
    fn ride_frequency(&self) -> f64 {
        let w = self.natural();
        let mut s = [-RIDE_DAMPING * w, w];
        for _ in 0..50 {
            let f = self.characteristic(s);
            let d = 1e-6;
            let g = self.characteristic([s[0] + d, s[1]]);
            let slope = [(g[0] - f[0]) / d, (g[1] - f[1]) / d];
            let step = div(f, slope);
            s = [s[0] - step[0], s[1] - step[1]];
        }
        s[1] / TAU
    }

    /// Body motion and strut travel per unit of road amplitude at `hz`.
    fn gains(&self, hz: f64) -> (f64, f64) {
        let s = [0.0, TAU * hz];
        let [body, strut, _] = self.stiffness(s);
        let tyre = [buggy::TYRE_RATE, buggy::TYRE_DAMPING * s[1]];
        let denominator = self.characteristic(s);
        let zs = div(mul(tyre, strut), denominator);
        let zu = div(mul(tyre, body), denominator);
        (zs[0].hypot(zs[1]), (zs[0] - zu[0]).hypot(zs[1] - zu[1]))
    }
}

/// Fourier sums of one signal over the washboard phase.
#[derive(Default)]
struct Harmonic {
    sums: [f64; 2],
    count: usize,
}

impl Harmonic {
    fn add(&mut self, phase: f64, value: f64) {
        self.sums[0] += value * phase.cos();
        self.sums[1] += value * phase.sin();
        self.count += 1;
    }

    fn amplitude(&self) -> f64 {
        2.0 * self.sums[0].hypot(self.sums[1]) / self.count.max(1) as f64
    }
}

struct Course {
    world: RigidWorld,
    field: Heightfield,
    car: Vehicle,
    time: f64,
    ride_height: f64,
    heave: f64,
    /// Travel of the wheels at rest and in the last step, right before left, front first.
    rest: [f64; 4],
    squeeze: [f64; 4],
    /// Time and travel of every wheel for every frame.
    trace: Vec<(f64, [f64; 4])>,
    /// Times the body crossed its ride height during the opening bounce.
    crossings: Vec<f64>,
    body_wave: Harmonic,
    travel_wave: Harmonic,
    wave_speed: (f64, usize),
    travel: [f64; 2],
    lowest_up: f64,
    airborne: f64,
    widest_twist: f64,
    drift: f64,
    gap: f64,
    /// Time a hard stop was touched before the ramp's crest (s).
    early_stops: f64,
    /// Wheel travel at which a rubber is first touched (m).
    touch: f64,
}

fn ride() -> Ride {
    Ride {
        frequency: RIDE_HZ,
        damping_ratio: RIDE_DAMPING,
        travel: [-TRAVEL[0], TRAVEL[1]],
    }
}

/// From 0 to 1 over the stretch `ends`, without a jerk.
fn ease(x: f64, ends: [f64; 2]) -> f64 {
    let s = ((x - ends[0]) / (ends[1] - ends[0])).clamp(0.0, 1.0);
    s.powi(3) * (10.0 + s * (6.0 * s - 15.0))
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(course()?))
}

fn course() -> Result<Course> {
    let mut world = RigidWorld::new()?;
    let (nx, nz) = ((COURSE / CELL) as usize + 1, 37);
    let mut heights = Vec::with_capacity(nx * nz);
    for j in 0..nz {
        for i in 0..nx {
            let x = COURSE * (i as f64 / (nx - 1) as f64 - 0.5);
            let z = LANE * (j as f64 / (nz - 1) as f64 - 0.5);
            heights.push(terrain(x, z));
        }
    }
    let field = Heightfield::from_scaled(nz, nx, heights, Vec3::new(COURSE, 1.0, LANE))?;
    let mut ground =
        molla_sim::runtime::ColliderDesc::new(ColliderGeometry::Heightfield(field.clone()));
    ground.friction = 1.0;
    let ground = world.scene.insert_collider(ground)?;
    world.wheels.register_ground(&world.scene, ground, None)?;

    let spec = buggy::spec(ride(), Rear::Wishbones, None);
    let mut car = buggy::insert(&mut world, &spec, Vec3::X * START)?;
    let rubber = BumpRubber::through(RUBBER, RUBBER_CURVE)?;
    for corner in car.axles().iter().flat_map(|a| &a.corners) {
        corner.set_rubber(&mut world, Some(rubber))?;
    }
    let touch = touching_travel(&rubber)?;
    for _ in 0..(SETTLE / STEP) as usize {
        car.step(&mut world, VehicleInput::default(), STEP)?;
    }
    let ride_height = buggy::pose(&world, &car).position.y;
    let rest = travels(&world, &car)?;
    buggy::launch(&mut world, &car, SPEED)?;
    if let Some(chassis) = car.chassis() {
        let down = SpatialVector::new(Vec3::new(SPEED, -PUSH, 0.0), Vec3::ZERO);
        world.scene.set_body_velocity(chassis, down)?;
    }
    Ok(Course {
        world,
        field,
        car,
        time: 0.0,
        ride_height,
        heave: 0.0,
        rest,
        squeeze: [0.0; 4],
        trace: Vec::new(),
        crossings: Vec::new(),
        body_wave: Harmonic::default(),
        travel_wave: Harmonic::default(),
        wave_speed: (0.0, 0),
        travel: [0.0; 2],
        lowest_up: 1.0,
        airborne: 0.0,
        widest_twist: 0.0,
        drift: 0.0,
        gap: 0.0,
        early_stops: 0.0,
        touch,
    })
}

/// Wheel travel at which a rubber is first touched (m).
fn touching_travel(rubber: &BumpRubber) -> Result<f64> {
    let bones = buggy::wishbones();
    let length = bones.at(TRAVEL[1])?.spring_length + rubber.travel();
    let [mut low, mut high] = [0.0, TRAVEL[1]];
    for _ in 0..50 {
        let middle = 0.5 * (low + high);
        if bones.at(middle)?.spring_length > length {
            low = middle;
        } else {
            high = middle;
        }
    }
    Ok(low)
}

/// Travel of the wheels, right before left, front first.
fn travels(world: &RigidWorld, car: &Vehicle) -> Result<[f64; 4]> {
    let mut out = [0.0; 4];
    let corners = car.axles().iter().flat_map(|a| &a.corners);
    for (travel, corner) in out.iter_mut().zip(corners) {
        *travel = corner.reading(world)?.travel;
    }
    Ok(out)
}

impl Course {
    fn pose(&self) -> Transform {
        buggy::pose(&self.world, &self.car)
    }

    /// Share of the far view beside the jump, from 0 to 1.
    fn far(&self) -> f64 {
        let x = self.pose().position.x;
        ease(x, DRAW_BACK) - ease(x, COME_CLOSE)
    }

    /// Share of the view of one spring, from 0 to 1.
    fn near(&self) -> f64 {
        let x = self.pose().position.x;
        let [a, b, c, d] = LOOK;
        ease(x, [a, b]) - ease(x, [c, d])
    }

    /// Point the camera follows: the front axle with a little of the body's heave, or the
    /// near front spring.
    fn aim(&self) -> Vec3 {
        let pose = self.pose();
        let at = pose.position;
        let axle = Vec3::new(at.x + 0.75, 0.26 + 0.25 * at.y, 0.1);
        let spring = Vec3::new(at.x + buggy::FRONT, 0.12 + 0.6 * at.y, 0.52);
        let far = Vec3::new(at.x + 0.6, 0.4 + 0.5 * at.y, 0.0);
        axle.lerp(spring, self.near()).lerp(far, self.far())
    }

    fn driver(&self) -> Result<VehicleInput> {
        let pose = self.pose();
        let twist = match self.car.chassis() {
            Some(body) => self.world.scene.body_velocity(body)?,
            None => SpatialVector::ZERO,
        };
        let heading = pose.rotation * Vec3::X;
        let yaw = (-heading.z).atan2(heading.x);
        let wanted = if pose.position.x < DASH_FROM {
            SPEED
        } else {
            DASH
        };
        let miss = wanted - twist.linear.x;
        Ok(VehicleInput {
            throttle: (0.12 + 0.6 * miss).clamp(0.0, 1.0),
            brake: (-0.3 * (miss + 0.5)).clamp(0.0, 0.5),
            steer: (0.12 * pose.position.z - 0.9 * yaw - 0.12 * twist.angular.y).clamp(-0.3, 0.3),
            ..Default::default()
        })
    }

    fn measure(&mut self, h: f64) -> Result<()> {
        let pose = self.pose();
        let x = pose.position.x;
        let mut stopped = false;
        let corners = self.car.axles().iter().flat_map(|a| &a.corners);
        for (i, corner) in corners.enumerate() {
            let r = corner.reading(&self.world)?;
            self.squeeze[i] = r.travel - self.rest[i];
            self.travel = [self.travel[0].min(r.travel), self.travel[1].max(r.travel)];
            self.gap = self.gap.max(r.gap);
            stopped |= r.stop_force != 0.0;
        }
        if stopped && x + buggy::FRONT < JUMP + KICKER {
            self.early_stops += h;
        }
        let squeeze = self.squeeze;
        let heave = pose.position.y - self.ride_height;
        if x + 0.5 * WHEELBASE < BUMPS[0] - 0.5 {
            if (self.heave < 0.0) != (heave < 0.0) && self.time > 0.05 {
                let s = self.heave / (self.heave - heave);
                self.crossings.push(self.time - h * (1.0 - s));
            }
            self.heave = heave;
        }
        let phase = (x + buggy::REAR - WASHBOARD) / WAVE;
        if (4.0..WAVES - 2.0).contains(&phase) {
            let mean = squeeze.iter().sum::<f64>() / 4.0;
            self.body_wave.add(TAU * phase, heave - RIPPLE);
            self.travel_wave.add(TAU * phase, mean);
            let speed = match self.car.chassis() {
                Some(body) => self.world.scene.body_velocity(body)?.linear.x,
                None => f64::NAN,
            };
            self.wave_speed.0 += speed;
            self.wave_speed.1 += 1;
        }
        let twist = 0.5 * ((squeeze[0] - squeeze[1]) - (squeeze[2] - squeeze[3])).abs();
        self.widest_twist = self.widest_twist.max(twist);
        let touching = self
            .world
            .wheels
            .samples(&self.world.scene)
            .iter()
            .any(|s| s.dt > 0.0 && s.output.in_contact);
        if !touching {
            self.airborne += h;
        }
        self.lowest_up = self.lowest_up.min((pose.rotation * Vec3::Y).y);
        self.drift = self.drift.max(pose.position.z.abs());
        Ok(())
    }

    fn wave_hz(&self) -> f64 {
        self.wave_speed.0 / self.wave_speed.1.max(1) as f64 / WAVE
    }

    /// Bounce frequency from the zero crossings half a period apart.
    fn bounce_hz(&self) -> f64 {
        match self.crossings.as_slice() {
            [first, second, ..] => 0.5 / (second - first),
            _ => f64::NAN,
        }
    }

    fn draw_track(&self, canvas: &mut Canvas) {
        let at = self.aim();
        let field = &self.field;
        let first = |x: f64| ((x + 0.5 * COURSE) / CELL).clamp(0.0, (field.nx - 1) as f64) as u32;
        for i in first(at.x - 26.0)..first(at.x + 26.0) {
            for j in 0..field.nz - 1 {
                let Some(cells) = field.cell_triangles(i, j) else {
                    continue;
                };
                let corner = cells[0][0];
                let (x, z) = cells
                    .iter()
                    .flatten()
                    .fold((corner.x, corner.z), |(x, z), p| (x.min(p.x), z.min(p.z)));
                // One colour for both triangles of a cell keeps the edges straight.
                let painted = raised(x + 0.5 * CELL, z + 0.125);
                for t in cells {
                    let colour = if painted {
                        section(x + 0.5 * CELL)
                    } else {
                        outdoor::TILE
                    };
                    outdoor::slab(canvas, t, colour);
                }
            }
        }
        let edge = |x: f64, z: f64| Vec3::new(x, terrain(x, z), z);
        outdoor::tiled(canvas, |canvas| {
            for i in first(at.x - 26.0)..first(at.x + 26.0) {
                let x = -0.5 * COURSE + f64::from(i) * CELL;
                for z in [-0.5 * LANE, 0.5 * LANE] {
                    let (p, q) = (edge(x, z), edge(x + CELL, z));
                    if p.y.max(q.y) > 1e-4 {
                        let bank = [p, q, q.with_y(0.0), p.with_y(0.0)];
                        canvas.quad(bank, Vec3::new(x, 0.0, 0.0), section(x));
                    }
                }
            }
        });
        for k in 0..48_usize {
            let x = -0.5 * COURSE + 4.0 * k as f64;
            if (x - at.x).abs() > 30.0 {
                continue;
            }
            let colour = if k.is_multiple_of(2) {
                palette::LIME
            } else {
                palette::ROSE
            };
            let foot = Vec3::new(x, 0.0, -0.5 * LANE - 0.4);
            canvas.cylinder(foot, foot + Vec3::Y * 0.8, 0.06, colour);
        }
    }

    /// Travel of every spring over the last seconds, between its stops.
    fn sheet(&self) -> Panel {
        const SPAN: f64 = 6.0;
        let (width, height) = (560, 960);
        let mut sheet = Sheet::new(width, height).with_letters(22.0);
        let from = (self.time - SPAN).max(0.0);
        let first = self.trace.partition_point(|s| s.0 < from);
        let rows = [
            ("front, near side", palette::CORAL),
            ("front, far side", palette::SKY),
            ("rear, near side", palette::CORAL),
            ("rear, far side", palette::SKY),
        ];
        for (i, (name, colour)) in rows.into_iter().enumerate() {
            let area = Area(70, 44 + 226 * i, width - 92, 160);
            sheet.text(70, area.1 - 34, name, tone::INK);
            let value = format!("{:+4.0} mm", 1e3 * self.squeeze[i]);
            sheet.text(width - 140, area.1 - 34, value, tone::INK);
            let axes = Axes {
                x: (from, from + SPAN),
                y: (-190.0, 190.0),
                x_ticks: &[],
                y_ticks: &[-100.0, 0.0, 100.0],
            };
            let map = sheet.axes(area, &axes);
            for stop in TRAVEL {
                let stop = 1e3 * (stop - self.rest[i]);
                let ends = [(from, stop), (from + SPAN, stop)];
                sheet.curve(area, &map, ends, 3.0, palette::GRAPHITE);
            }
            let rubber = 1e3 * (self.touch - self.rest[i]);
            let ends = [(from, rubber), (from + SPAN, rubber)];
            sheet.curve(area, &map, ends, 3.0, palette::ROSE);
            let points = self.trace[first..].iter().map(|s| (s.0, 1e3 * s.1[i]));
            sheet.curve(area, &map, points, 4.0, colour);
        }
        sheet.text(70, 922, "dark: hard end, pink: rubber", tone::INK);
        sheet.into_panel("How far each spring gives way")
    }
}

impl Scene for Course {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / STEP).round().max(1.0) as usize;
        let h = dt / steps as f64;
        for _ in 0..steps {
            let input = self.driver()?;
            self.car.step(&mut self.world, input, h)?;
            self.time += h;
            self.measure(h)?;
        }
        self.trace.push((self.time, self.squeeze));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        canvas.side = Some(0.3);
        self.draw_track(canvas);
        canvas.hero(|canvas| buggy::draw(canvas, &self.world, &self.car, palette::LIME));
        canvas.panel_with(|| self.sheet());
        let x = self.pose().position.x;
        let part = if x < WASHBOARD - 3.0 {
            "speed bumps"
        } else if x < TWIST - 3.0 {
            "washboard"
        } else if x < JUMP - 3.0 {
            "one-sided bumps"
        } else {
            "jump"
        };
        canvas.reserve(["one-sided bumps"]);
        canvas.text(part);
        canvas.focus = Some(self.aim());
        let View::Fixed(view) = SPEC.view else { return };
        let (near, far) = (self.near(), self.far());
        let [distance, yaw, pitch] =
            [0, 1, 2].map(|i| CLOSE[i] + (SPRING[i] - CLOSE[i]) * near + (FAR[i] - CLOSE[i]) * far);
        canvas.camera = Some(crate::render::draw::Camera {
            distance,
            yaw,
            pitch,
            ..view
        });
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
        let quarter = QuarterCar::new();
        let (body, travel) = quarter.gains(self.wave_hz());
        let off = |measured: f64, wanted: f64| 100.0 * (measured / wanted - 1.0).abs();
        vec![
            Check::at_most(
                "ride frequency off the quarter car",
                off(self.bounce_hz(), quarter.ride_frequency()),
                3.0,
                "%",
            ),
            Check::at_most(
                "washboard body motion off the quarter car",
                off(self.body_wave.amplitude(), body * RIPPLE),
                6.0,
                "%",
            ),
            Check::at_most(
                "washboard strut travel off the quarter car",
                off(self.travel_wave.amplitude(), travel * RIPPLE),
                6.0,
                "%",
            ),
            Check::at_least(
                "deepest strut compression",
                self.travel[1] * 1e3,
                60.0,
                "mm",
            ),
            Check::at_most(
                "strut past its stops",
                (self.travel[1] - TRAVEL[1]).max(TRAVEL[0] - self.travel[0]) * 1e3,
                2.0,
                "mm",
            ),
            Check::at_least(
                "axle twist on the one-sided bumps",
                self.widest_twist * 1e3,
                40.0,
                "mm",
            ),
            Check::at_least(
                "time with all wheels off the ground",
                self.airborne,
                0.1,
                "s",
            ),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.95, ""),
            Check::at_most("drift off the course line", self.drift, 0.4, "m"),
            Check::at_most("closing gap of the linkages", 1e3 * self.gap, 0.05, "mm"),
            Check::at_most(
                "hard stops touched before the jump",
                self.early_stops,
                0.0,
                "s",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::run::rehearse;
    use eframe::egui::{Pos2, Rect, pos2};

    #[test]
    fn quarter_car_gains_have_their_static_and_resonant_limits() {
        let quarter = QuarterCar::new();
        let (body, travel) = quarter.gains(1e-3);
        assert!((body - 1.0).abs() < 1e-4 && travel < 1e-4);
        assert!(quarter.gains(1.4).0 > 1.5);
        assert!(quarter.gains(6.0).0 < 0.2);
        let hz = quarter.ride_frequency();
        assert!(hz > 1.2 && hz < RIDE_HZ);
    }

    /// Rims and arms of the near front wheel and the ends of its spring.
    fn near_corner(scene: &Course) -> Vec<Vec3> {
        let corner = &scene.car.axles()[0].corners[0];
        let parts = corner.points(&scene.world).unwrap();
        let hub = scene.world.scene.body_pose(corner.wheel).unwrap();
        let rims = (0..48).map(|i| {
            let turn = TAU * f64::from(i / 2) / 24.0;
            let side = if i % 2 == 0 { 0.5 } else { -0.5 };
            let arm = Vec3::new(turn.cos(), turn.sin(), 0.0) * buggy::RADIUS;
            hub.transform_point(arm + Vec3::Z * (side * buggy::WIDTH))
        });
        let arms = parts.arms.into_iter().flatten();
        rims.chain(arms).chain(parts.spring).collect()
    }

    #[test]
    fn the_camera_glides_and_keeps_the_near_corner_in_the_picture() {
        let picture = Rect::from_min_max(Pos2::ZERO, pos2(0.7 * 1920.0, 1080.0));
        let mut scene = course().unwrap();
        let mut margin = (f32::INFINITY, 0.0);
        let path = rehearse(&SPEC, &mut scene, |scene, _, camera, time| {
            let x = scene.pose().position.x;
            if x > LOOK[0] && x < LOOK[3] {
                for p in near_corner(scene) {
                    let at = camera.project(p, picture).0;
                    let low = at.x.min(at.y);
                    let high = (picture.max.x - at.x).min(picture.max.y - at.y);
                    if low.min(high) < margin.0 {
                        margin = (low.min(high), time);
                    }
                }
            }
        });
        println!("{}", path.report());
        println!("least margin {:.0} px at {:.2} s", margin.0, margin.1);
        assert!(!path.report().contains("WARNING"), "{}", path.report());
        assert!(margin.0 > 0.0, "{margin:?}");
    }
}
