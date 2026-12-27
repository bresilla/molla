use super::gears::{along, drive, ease, effort, lathe, spokes};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::render::draw::Camera;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;
use std::f64::consts::{FRAC_PI_2, TAU};

pub const SPEC: Spec = Spec {
    name: "cone_variator",
    about: "Two cones and a roller: friction alone turns the upper cone.",
    look_for: "the roller moves along the cones and the upper one turns faster and faster without a step, under load; then the load grows past what the friction holds, and the upper cone slips until the load is eased.",
    view: View::Fixed(WIDE),
    seconds: 21.0,
    limits: Limits {
        budget: 600.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

/// View of the whole machine, distance of the near view of the roller (m), and the times in which
/// the camera goes near and back (s).
const WIDE: Camera = camera([0.0, 0.47, 0.0], 2.1, 0.3, 0.2);
const NEAR: f64 = 1.4;
const LOOKS: [[[f64; 2]; 2]; 2] = [[[3.0, 5.0], [11.0, 12.5]], [[13.5, 15.0], [18.5, 20.0]]];

/// Mean radius of a cone, its half length and how fast its radius falls along it.
const MEAN: f64 = 0.1;
const HALF: f64 = 0.28;
const TAPER: f64 = 0.2;
/// Height of the lower cone's axis (m).
const LOW: f64 = 0.3;
/// Radius of the roller (m).
const ROLLER: f64 = 0.06;
/// Friction, and stiffness (N/m) and damping (N s/m) of the contacts.
const RUB: f64 = 0.4;
const STIFFNESS: f64 = 2.0e7;
const DAMPING: f64 = 5.0e3;
/// Force that presses the upper cone down (N).
const PRESS: f64 = 560.0;
/// Speed of the motor (rad/s) and its gain (N m s/rad).
const SPEED: f64 = 2.0 * TAU;
const GAIN: f64 = 2000.0;
/// Inertia of the upper cone with its flywheel (kg m^2).
const WHEEL: f64 = 0.3;
/// Where the roller touches the lower cone before and after the shift (m), and its times (s).
const PLACES: [f64; 2] = [0.19, -0.2];
const SHIFT: [f64; 2] = [4.0, 11.0];
/// Load on the upper shaft (N m): normal, too much and eased, with the times of the changes (s).
const LOADS: [f64; 3] = [12.0, 24.0, 8.0];
const RISE: [f64; 2] = [1.5, 2.5];
const OVER: [f64; 2] = [13.0, 16.5];
const EASED: [f64; 2] = [17.0, 17.2];
/// Stretches in which the roller stays and the load is held (s).
const HELD: [[f64; 2]; 3] = [[3.0, 4.0], [11.5, 13.0], [19.5, 21.0]];
/// Offset of the carriage and its rail from the roller (m).
const GUIDE: f64 = -0.13;
const STEP: f64 = 1.0 / 960.0;
const FRAME: f64 = 1.0 / 30.0;

/// Direction from the lower contact of the roller to the upper one, and along both cones.
fn across() -> Vec3 {
    Vec3::new(TAPER, 1.0, 0.0).normalize()
}

fn length() -> Vec3 {
    Vec3::new(1.0, -TAPER, 0.0).normalize()
}

/// Radii at which the roller touches both cones when it touches the lower one at `x`.
fn radii(x: f64) -> [f64; 2] {
    let above = x + 2.0 * ROLLER * across().x;
    [MEAN - TAPER * x, MEAN + TAPER * above]
}

fn ratio(x: f64) -> f64 {
    let [low, high] = radii(x);
    low / high
}

/// Height of the upper cone's axis (m).
fn high() -> f64 {
    LOW + 2.0 * MEAN + 2.0 * ROLLER / across().y
}

/// Middle of the roller when it touches the lower cone at `x`.
fn middle(x: f64) -> Vec3 {
    Vec3::new(x, LOW + radii(x)[0], 0.0) + across() * ROLLER
}

fn load(time: f64) -> f64 {
    let grown = (LOADS[1] - LOADS[0]) * ((time - OVER[0]) / (OVER[1] - OVER[0])).clamp(0.0, 1.0);
    let full = LOADS[0] * ease(time, RISE) + grown;
    full + (LOADS[2] - full) * ease(time, EASED)
}

/// Speed at which a contact slides along the turning direction when it carries `force` and is
/// dragged sideways at `drag` (m/s): the friction points against the whole sliding speed.
fn creep(force: f64, hold: f64, drag: f64) -> f64 {
    drag.abs() * force / (hold * hold - force * force).max(1e-12).sqrt()
}

/// Sums over a stretch of time.
#[derive(Clone, Copy, Default)]
struct Seen {
    time: f64,
    /// Largest departure of the speed ratio from the radii.
    off: f64,
    /// Impulses of the motor and of the set load (N m s).
    pushed: [f64; 2],
}

struct ConeVariator {
    world: RigidWorld,
    motor: JointHandle,
    brake: JointHandle,
    press: JointHandle,
    shift: JointHandle,
    lower: BodyHandle,
    upper: BodyHandle,
    bracket: BodyHandle,
    carriage: BodyHandle,
    fork: BodyHandle,
    roller: BodyHandle,
    time: f64,
    held: [Seen; 3],
    /// Distances slid at both contacts together while the roller moves: measured and expected (m).
    slid: [f64; 2],
    /// Load and grip at the moment the upper cone begins to slip (N m).
    slips: Option<[f64; 2]>,
    /// Force with which the roller presses the upper cone (N).
    normal: f64,
    start: f64,
    put: f64,
    lost: f64,
    rubbed: f64,
    /// Time, speed ratio, ratio of the radii, load and grip in every video frame.
    trace: Vec<[f64; 5]>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let hinge = JointType::Revolute;
    let slide = JointType::Prismatic;
    let at = |x: f64, y: f64| Transform::from_translation(Vec3::new(x, y, 0.0));
    let lower = rigid::body(&mut world, at(0.0, LOW), 12.0, Vec3::new(0.06, 0.3, 0.3))?;
    let bracket = rigid::body(&mut world, at(0.0, high()), 4.0, Vec3::splat(0.2))?;
    let upper = rigid::body(
        &mut world,
        at(0.0, high()),
        16.0,
        Vec3::new(WHEEL, 0.5, 0.5),
    )?;
    let middle = Transform::from_translation(middle(PLACES[0]));
    let carriage = rigid::body(&mut world, middle, 3.0, Vec3::splat(0.01))?;
    let fork = rigid::body(&mut world, middle, 0.5, Vec3::splat(1.0e-3))?;
    let turned = Transform::new(middle.position, along(length()));
    let roller = rigid::body(&mut world, turned, 1.2, Vec3::new(1.2e-3, 1.2e-3, 2.2e-3))?;
    // Full cones; the drawn ones end before the tip.
    for (body, side) in [(lower, 1.0), (upper, -1.0)] {
        let tip = MEAN / TAPER;
        let base = MEAN + TAPER * HALF;
        let geometry = ColliderGeometry::Cone {
            half_height: 0.5 * (tip + HALF),
            radius: base,
        };
        let pose = Transform::new(
            Vec3::X * (side * 0.5 * (tip - HALF)),
            Quat::from_rotation_z(-side * FRAC_PI_2),
        );
        contact(&mut world, body, geometry, pose, [1, 2])?;
    }
    let ball = ColliderGeometry::Ball { radius: ROLLER };
    contact(&mut world, roller, ball, Transform::IDENTITY, [2, 1])?;
    let mut join = |parent, child, kind, at: Vec3, axis| {
        rigid::joint(&mut world, parent, child, kind, at, axis)
    };
    let top = Vec3::Y * high();
    let motor = join(None, lower, hinge, Vec3::Y * LOW, Vec3::X)?;
    let press = join(None, bracket, slide, top, Vec3::NEG_Y)?;
    let brake = join(Some(bracket), upper, hinge, top, Vec3::X)?;
    let shift = join(None, carriage, slide, middle.position, length())?;
    join(Some(carriage), fork, slide, middle.position, across())?;
    join(Some(fork), roller, hinge, middle.position, length())?;
    let mut scene = ConeVariator {
        world,
        motor,
        brake,
        press,
        shift,
        lower,
        upper,
        bracket,
        carriage,
        fork,
        roller,
        time: 0.0,
        held: [Seen::default(); 3],
        slid: [0.0; 2],
        slips: None,
        normal: PRESS,
        start: 0.0,
        put: 0.0,
        lost: 0.0,
        rubbed: 0.0,
        trace: Vec::new(),
    };
    scene.start = scene.energy()?;
    Ok(Box::new(scene))
}

fn contact(
    world: &mut RigidWorld,
    body: BodyHandle,
    geometry: ColliderGeometry,
    pose: Transform,
    [own, other]: [u32; 2],
) -> Result<()> {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(body);
    desc.pose = pose;
    desc.friction = RUB;
    desc.memberships = own;
    desc.filter = other;
    desc.contact_material.stiffness = STIFFNESS;
    desc.contact_material.damping = DAMPING;
    world.scene.insert_collider(desc)?;
    Ok(())
}

impl ConeVariator {
    fn energy(&self) -> Result<f64> {
        let bodies = [
            self.lower,
            self.upper,
            self.bracket,
            self.carriage,
            self.fork,
            self.roller,
        ];
        rigid::energy(&self.world, &bodies)
    }

    fn pose(&self, body: BodyHandle) -> Transform {
        self.world
            .scene
            .body_pose(body)
            .unwrap_or(Transform::IDENTITY)
    }

    /// Speeds of both cones (rad/s), of the carriage along them and of the bracket down (m/s).
    fn speeds(&self) -> Result<[f64; 4]> {
        let of = |body| self.world.scene.body_velocity(body);
        Ok([
            of(self.lower)?.angular.x,
            of(self.upper)?.angular.x,
            of(self.carriage)?.linear.dot(length()),
            -of(self.bracket)?.linear.y,
        ])
    }

    /// Where the roller touches the lower cone.
    fn place(&self) -> f64 {
        self.pose(self.roller).position.x - ROLLER * across().x
    }

    /// Mean normal forces of the roller on the lower and the upper cone over the last step (N),
    /// and the heat made by sliding in it (J).
    fn contacts(&self, h: f64) -> Result<([f64; 2], f64)> {
        let mut normal = [0.0; 2];
        let mut heat = 0.0;
        for pair in self.world.contact_pairs() {
            let [Some(a), Some(b)] = pair.bodies else {
                continue;
            };
            let upper = usize::from(a == self.upper || b == self.upper);
            for point in &pair.points {
                normal[upper] += point.normal_impulse / h;
                let speed = |body| self.world.scene.body_velocity_at_point(body, point.point);
                let slide = speed(b)? - speed(a)?;
                heat += slide.dot(point.tangent_impulse).abs();
            }
        }
        Ok((normal, heat))
    }

    /// Torque up to which friction carries the upper cone (N m).
    fn grip(&self) -> f64 {
        RUB * self.normal * radii(self.place())[1]
    }

    fn control(&mut self, time: f64, h: f64) -> Result<()> {
        let speed = SPEED * ease(time, [0.0, 1.5]);
        drive(&mut self.world, self.motor, speed, [GAIN, f64::INFINITY])?;
        drive(&mut self.world, self.brake, 0.0, [GAIN, load(time)])?;
        let press = JointMotor {
            mode: JointTargetMode::Effort,
            target_position: PRESS,
            ..Default::default()
        };
        let travel = (PLACES[1] - PLACES[0]) / length().x;
        let along = |time: f64| travel * ease(time, SHIFT);
        let shift = JointMotor {
            mode: JointTargetMode::Position,
            target_position: along(time),
            target_velocity: (along(time) - along(time - h)) / h,
            stiffness: 1.0e6,
            damping: 1.0e4,
            ..Default::default()
        };
        let scene = &mut self.world.scene;
        scene.set_joint_motor(self.press, JointAxis::LinX, press)?;
        scene.set_joint_motor(self.shift, JointAxis::LinX, shift)?;
        Ok(())
    }
}

impl Scene for ConeVariator {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / STEP - 1e-6).ceil().max(1.0);
        let h = dt / steps;
        for _ in 0..steps as usize {
            let time = self.time + h;
            self.control(time, h)?;
            let before = self.speeds()?;
            self.world.step(h)?;
            self.time = time;
            let after = self.speeds()?;
            let mean = |i: usize| 0.5 * (before[i] + after[i]);
            let motor = effort(&self.world, self.motor)?;
            let brake = effort(&self.world, self.brake)?;
            let shift = effort(&self.world, self.shift)?;
            let (normal, heat) = self.contacts(h)?;
            self.put += (motor * mean(0) + shift * mean(2) + PRESS * mean(3)) * h;
            self.lost -= brake * mean(1) * h;
            self.rubbed += heat;
            self.normal = normal[1];
            let place = self.place();
            let [low, high] = radii(place);
            let turning = after[1] / after[0];
            for (seen, [from, to]) in self.held.iter_mut().zip(HELD) {
                if (from..to).contains(&time) {
                    seen.time += h;
                    seen.off = seen.off.max((turning / ratio(place) - 1.0).abs());
                    seen.pushed[0] += motor * h;
                    seen.pushed[1] += load(time) * h;
                }
            }
            let slide = after[0] * low - after[1] * high;
            if (SHIFT[0]..SHIFT[1]).contains(&time) {
                let force = motor / low;
                self.slid[0] += slide * h;
                let expected = normal.map(|n| creep(force, RUB * n, after[2]));
                self.slid[1] += (expected[0] + expected[1]) * h;
            }
            if time > OVER[0] && self.slips.is_none() && slide > SLIPPING * after[0] * low {
                self.slips = Some([load(time), self.grip()]);
            }
        }
        let [lower, upper, ..] = self.speeds()?;
        if self
            .trace
            .last()
            .is_none_or(|at| self.time > at[0] + 0.99 * FRAME)
        {
            let turning = if lower > 1.0 { upper / lower } else { f64::NAN };
            let expected = ratio(self.place());
            let entry = [self.time, turning, expected, load(self.time), self.grip()];
            self.trace.push(entry);
        }
        Ok(())
    }

    fn moments(&self) -> usize {
        // The fast flywheel turns by about a tenth of a radian between two moments.
        let turn = self.speeds().map_or(0.0, |s| s[0].max(s[1])) * FRAME;
        if turn > 0.45 {
            (10.0 * turn).ceil() as usize
        } else {
            1
        }
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.camera = Some(self.camera());
        self.draw_cones(canvas);
        self.draw_roller(canvas);
        let rpm = |speed: f64| speed * 60.0 / TAU;
        let [lower, upper, ..] = self.speeds().unwrap_or([0.0; 4]);
        canvas.text(format!(
            "motor {:3.0} rpm, upper cone {:3.0} rpm",
            rpm(lower),
            rpm(upper)
        ));
        let turning = if lower > 1.0 {
            format!("{:4.2}", upper / lower)
        } else {
            "   -".into()
        };
        canvas.text(format!(
            "gear {turning}, from the radii {:4.2}",
            ratio(self.place())
        ));
        canvas.text(format!(
            "load {:4.1} N m, friction holds {:4.1} N m",
            load(self.time),
            self.grip()
        ));
        canvas.panel(self.plots());
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut checks = Vec::new();
        // Contacts give way by the pressing force over their stiffness.
        let sunk = 2.0 * PRESS / STIFFNESS;
        for (seen, name) in self
            .held
            .iter()
            .zip(["low gear", "high gear", "after the slip"])
        {
            let last = seen.time > 0.0;
            let place = if name == "low gear" {
                PLACES[0]
            } else {
                PLACES[1]
            };
            let [low, high] = radii(place);
            let slack = 100.0 * sunk * (1.0 / low + 1.0 / high);
            checks.push(Check::at_most(
                format!("{name}: speed ratio off the radii {:.3}", ratio(place)),
                if last { 100.0 * seen.off } else { f64::NAN },
                slack,
                "%",
            ));
            let torque = seen.pushed[0] / seen.pushed[1] / ratio(place) - 1.0;
            checks.push(Check::within(
                format!("{name}: motor torque over the set load off the radii"),
                100.0 * torque,
                slack,
                "%",
            ));
        }
        checks.push(Check::within(
            format!("shift: slid {:.1} mm, off the formula", 1e3 * self.slid[0]),
            100.0 * (self.slid[0] / self.slid[1] - 1.0),
            5.0,
            "%",
        ));
        let [load, grip] = self.slips.unwrap_or([f64::NAN; 2]);
        checks.push(Check::within(
            format!("slip begins at {load:.1} N m, off friction times force and radius"),
            100.0 * (load / grip - 1.0),
            100.0 * late() / grip,
            "%",
        ));
        let stored = self.energy().unwrap_or(f64::NAN) - self.start;
        checks.push(Check::within(
            format!("work in {:.0} J off load, heat and gain", self.put),
            100.0 * (self.put - self.lost - self.rubbed - stored) / self.put,
            1.0,
            "%",
        ));
        checks
    }
}

/// Slip taken as the begin, as a share of the speed of the surfaces.
const SLIPPING: f64 = 0.01;

/// How much the load grows past the grip until the flywheel has lost that share (N m).
fn late() -> f64 {
    let growth = (LOADS[1] - LOADS[0]) / (OVER[1] - OVER[0]);
    let lost = SLIPPING * SPEED * ratio(PLACES[1]);
    2.0 * (2.0 * WHEEL * lost * growth).sqrt()
}

impl ConeVariator {
    /// Share of the surface speed that is lost by sliding at the roller.
    fn slipping(&self) -> f64 {
        let [lower, upper, ..] = self.speeds().unwrap_or([0.0; 4]);
        let [low, high] = radii(self.place());
        if lower > 1.0 {
            1.0 - upper * high / (lower * low)
        } else {
            0.0
        }
    }

    /// Yellow while the roller rolls, violet when a sixth of the speed is lost.
    fn slip_color(&self) -> Color32 {
        let share = (6.0 * self.slipping()).clamp(0.0, 1.0);
        palette::mix(palette::AMBER, palette::VIOLET, share)
    }

    /// The whole machine, or near the roller while it moves and while it slips.
    fn camera(&self) -> Camera {
        let near = LOOKS
            .iter()
            .map(|&[there, back]| ease(self.time, there) * (1.0 - ease(self.time, back)));
        let near: f64 = near.sum();
        let at = self.pose(self.roller).position;
        Camera {
            target: WIDE.target.lerp(at, 0.8 * near) + Vec3::Y * (0.035 * near),
            distance: WIDE.distance + (NEAR - WIDE.distance) * near,
            ..WIDE
        }
    }

    fn draw_cones(&self, canvas: &mut Canvas) {
        let ends = [-HALF, HALF];
        for (body, side, color) in [
            (self.lower, 1.0, palette::TEAL),
            (self.upper, -1.0, palette::CORAL),
        ] {
            let pose = self.pose(body);
            let axle = pose.compose(&Transform::from_rotation(along(Vec3::X)));
            let radius = |x: f64| MEAN - side * TAPER * x;
            let section = [
                [0.012, ends[0]],
                [radius(ends[0]), ends[0]],
                [radius(ends[1]), ends[1]],
                [0.012, ends[1]],
            ];
            lathe(canvas, axle, &section, color);
            for i in 0..4 {
                let turn = Quat::from_rotation_x(FRAC_PI_2 * f64::from(i));
                let on = |x: f64| pose.transform_point(turn * Vec3::new(x, radius(x), 0.0));
                let stripe = match i {
                    0 if side < 0.0 => self.slip_color(),
                    0 => palette::AMBER,
                    _ => palette::IVORY,
                };
                canvas.cylinder(on(ends[0] + 0.004), on(ends[1] - 0.004), 0.004, stripe);
            }
            let reach = |x: f64| pose.transform_point(Vec3::X * x);
            canvas.cylinder(reach(-0.4), reach(0.4), 0.016, palette::IVORY);
        }
        // Motor of the lower cone and the stand with the guides of the upper one.
        let low = Vec3::Y * LOW;
        canvas.cylinder(
            low - Vec3::X * 0.52,
            low - Vec3::X * 0.39,
            0.075,
            palette::GRAPHITE,
        );
        canvas.cuboid(
            Transform::from_translation(Vec3::new(0.0, 0.015, 0.0)),
            Vec3::new(0.55, 0.015, 0.2),
            palette::STEEL,
        );
        for x in [-0.35, 0.35] {
            let foot = Vec3::new(x, 0.0, -0.05);
            canvas.cylinder(foot, foot.with_y(high() + 0.2), 0.018, palette::STEEL);
            let bearings = [low, self.pose(self.bracket).position];
            for (bearing, color) in bearings.into_iter().zip([palette::STEEL, palette::ROSE]) {
                let pose = Transform::from_translation(bearing + Vec3::X * x);
                canvas.cuboid(pose, Vec3::new(0.022, 0.035, 0.075), color);
            }
        }
        let wheel = self.pose(self.upper);
        let wheel = wheel.compose(&Transform::new(Vec3::X * 0.42, along(Vec3::X)));
        super::gears::band(canvas, wheel, [0.13, 0.165], [0.0, 0.02], palette::CORAL);
        let colours = [palette::IVORY, palette::AMBER];
        spokes(canvas, wheel, 4, [0.0, 0.135], [0.0, 0.014, 0.01], colours);
        // Brake: a shoe on the flywheel under a lever, whose weight shows the load that is set.
        let shoe = wheel.position + Vec3::Y * 0.18;
        canvas.cuboid(
            Transform::from_translation(shoe),
            Vec3::new(0.022, 0.015, 0.045),
            palette::GRAPHITE,
        );
        let lever = shoe + Vec3::new(0.0, 0.026, 0.0);
        let half = Vec3::new(0.24, 0.009, 0.012);
        let beam = Transform::from_translation(lever - Vec3::X * 0.16);
        canvas.cuboid(beam, half, palette::STEEL);
        let pivot = lever + Vec3::X * 0.07;
        canvas.cylinder(pivot.with_y(0.0), pivot, 0.014, palette::STEEL);
        let out = 0.34 * load(self.time) / LOADS[1];
        let weight = lever + Vec3::new(-0.03 - out, 0.043, 0.0);
        canvas.cuboid(
            Transform::from_translation(weight),
            Vec3::splat(0.034),
            palette::LIME,
        );
    }

    fn draw_roller(&self, canvas: &mut Canvas) {
        let pose = self.pose(self.roller);
        let half = 0.028;
        let rim = (ROLLER * ROLLER - half * half).sqrt();
        let section = [
            [0.008, -half],
            [rim, -half],
            [ROLLER, 0.0],
            [rim, half],
            [0.008, half],
        ];
        lathe(canvas, pose, &section, self.slip_color());
        // A white mark across the rim.
        for side in [-1.0, 1.0] {
            let edge = Vec3::new(rim + 0.001, 0.0, half * side);
            let end = pose.transform_point(edge);
            let top = pose.transform_point(Vec3::X * (ROLLER + 0.001));
            canvas.cylinder(end, top, 0.004, palette::IVORY);
            let hub = pose.transform_point(Vec3::new(0.014, 0.0, half * side));
            canvas.cylinder(hub, end, 0.005, palette::IVORY);
        }
        let axis = length();
        let at = pose.position;
        canvas.cylinder(at - axis * 0.06, at + axis * 0.06, 0.01, palette::GRAPHITE);
        for side in [-1.0, 1.0] {
            let end = at + axis * (0.048 * side);
            canvas.cylinder(end, end + Vec3::Z * GUIDE, 0.009, palette::SKY);
        }
        // Rail that guides the carriage along the cones.
        let rail = |x: f64| middle(x) + Vec3::Z * GUIDE;
        canvas.cylinder(rail(-0.36), rail(0.34), 0.008, palette::STEEL);
        let block = Transform::new(at + Vec3::Z * GUIDE, along(axis));
        canvas.cuboid(block, Vec3::new(0.02, 0.02, 0.06), palette::SKY);
    }

    /// Speed ratio and load over time.
    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        let ticks = [0.0, 5.0, 10.0, 15.0, 20.0];
        let gear = (
            Area(70, 60, 820, 400),
            (0.0, 2.5),
            "upper cone's speed over the motor's",
        );
        let load = (
            Area(70, 540, 820, 250),
            (0.0, 60.0),
            "torque on the upper cone, N m",
        );
        let marks: [&[f64]; 2] = [&[0.0, 0.5, 1.0, 1.5, 2.0, 2.5], &[0.0, 20.0, 40.0, 60.0]];
        for (k, (area, y, title)) in [gear, load].into_iter().enumerate() {
            let axes = Axes {
                x: (0.0, SPEC.seconds),
                y,
                x_ticks: &ticks,
                y_ticks: marks[k],
            };
            let map = sheet.axes(area, &axes);
            let columns = [[2, 1], [4, 3]][k];
            for (column, color) in columns.into_iter().zip([palette::TEAL, palette::CORAL]) {
                let points = self.trace.iter().map(|at| (at[0], at[column]));
                let points = points.filter(|at| at.1.is_finite());
                sheet.curve(area, &map, points, 4.0, color);
            }
            sheet.text(area.0, area.1 - 30, title, tone::INK);
        }
        sheet.text(90, 80, "measured", palette::CORAL);
        sheet.text(90, 106, "from the radii at the roller", palette::TEAL);
        sheet.text(560, 560, "load", palette::CORAL);
        sheet.text(560, 586, "most that friction holds", palette::TEAL);
        sheet.text(810, 812, "time, s", tone::INK);
        let notes = [
            "the roller turns violet when it slips; while it moves it slips a little",
            "blue: carriage of the roller; pink: bearings, pressed down with 560 N",
            "green weight: the brake is set, it only shows how hard it pulls",
        ];
        for (i, note) in notes.into_iter().enumerate() {
            sheet.text(70, 850 + 32 * i, note, tone::INK);
        }
        sheet.into_panel("Gear and load")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roller_touches_both_cones_at_every_place() {
        for x in [-0.2, -0.05, 0.1, 0.19] {
            let at = middle(x);
            // Distance from a cone's axis and along it give the distance from its surface.
            let gap = |axis: f64, side: f64| {
                let radius = MEAN - side * TAPER * at.x;
                ((at.y - axis).abs() - radius) * across().y
            };
            assert!((gap(LOW, 1.0) - ROLLER).abs() < 1e-12);
            assert!((gap(high(), -1.0) - ROLLER).abs() < 1e-12);
        }
    }

    #[test]
    fn gears_at_both_ends_are_inverse() {
        let shift = 2.0 * ROLLER * across().x;
        for x in [0.0, 0.1, 0.19] {
            assert!((ratio(x) * ratio(-x - shift) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn creep_points_the_friction_against_the_sliding() {
        let (hold, drag) = (300.0, 0.05);
        for force in [0.0, 100.0, 250.0] {
            let slide = creep(force, hold, drag);
            let share = slide / slide.hypot(drag);
            assert!((hold * share - force).abs() < 1e-9);
        }
    }
}
