use super::gears::{band, drive, ease, effort};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;
use molla_sim::{CoefficientCombineRule, FrictionCoefficients, JointTargetMode};
use std::f64::consts::{FRAC_PI_2, TAU};

pub const SPEC: Spec = Spec {
    name: "flyball_governor",
    about: "The same load on both. Only on the left do the flying balls work the throttle.",
    look_for: "the balls rise as the shafts speed up; on the left they lift the drive roller off the disc and the speed stays near 140 rpm, on the right it runs away to 238 and falls by a third under the load; without oil in the sleeve the left one starts to hunt.",
    view: View::Orbit {
        start: camera([0.0, 0.68, -0.1], 3.35, -0.06, 0.2),
        rate: 0.005,
    },
    seconds: 25.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const GRAVITY: f64 = 9.81;
/// Porter governor of a textbook: arms hinged on the axis (m), mass of a ball and of the
/// central load (kg), and distance of the balls from the axis when they begin to lift (m).
const ARM: f64 = 0.25;
const BALL: f64 = 5.0;
const CENTRE: f64 = 15.0;
const REST: f64 = 0.15;
/// Mass of one of the four arms and of the collar in the sleeve's groove (kg).
const ROD: f64 = 0.3;
const COLLAR: f64 = 0.5;
const BALL_RADIUS: f64 = 0.053;
/// Damping of the sleeve in its oil (N s/m).
const OIL: f64 = 150.0;

/// Heights of the top of the disc and of the sleeve's hinges at rest (m).
const DISC: f64 = 0.36;
const SLEEVE: f64 = 0.7;
/// Inertia of the shaft with its disc (kg m^2).
const SHAFT: f64 = 0.15;
/// Load that grows with the speed, a fan (N m s/rad).
const FAN: f64 = 0.6;

/// Place of the lever's hinge, of the pin on the collar and of the hinge under it (m).
const HINGE: Vec3 = Vec3::new(0.62, 0.41, 0.0);
const PIN: Vec3 = Vec3::new(0.1, 0.56, 0.0);
const LEVER: f64 = HINGE.x - PIN.x;
const LINK: f64 = PIN.y - HINGE.y;
const LEVER_MASS: f64 = 1.0;
const LINK_MASS: f64 = 0.1;
/// Drive roller: radius (m), distance from the shaft (m), mass (kg), friction, speed of its rim
/// (m/s), and mass of the bar that carries it (kg).
const ROLLER: f64 = 0.05;
const TRACK: f64 = 0.28;
const ROLLER_MASS: f64 = 0.5;
const BAR_MASS: f64 = 0.3;
const GRIP: f64 = 1.0;
const RIM: f64 = 8.4;
/// Torque on the shaft with the throttle open (N m), and lift of the lever that takes the spring
/// off the roller (rad).
const FULL: f64 = 15.0;
const OPEN: f64 = 0.2;

/// Brake shoe: distance from the shaft (m), friction, radius (m), torque on the shaft (N m) and
/// length of its arm (m).
const SHOE_TRACK: f64 = 0.24;
const SHOE_GRIP: f64 = 0.4;
const SHOE: f64 = 0.03;
const BRAKE: f64 = 5.4;
const SHOE_REACH: f64 = 0.38;
/// Direction of the shoe's arm from its tip to its hinge, to the back and the left.
const SHOE_WAY: Vec3 = Vec3::new(-0.6, 0.0, -0.8);
/// Angle the arm is lifted to (rad), time it takes to come down, and the part of it in which
/// the shoe already touches (s).
const LIFTED: f64 = 0.12;
const LOWER: f64 = 0.4;
const TOUCH: f64 = 0.05;

/// Time in which the motors come up to speed (s).
const RAMP: f64 = 5.5;
/// Times between which the shoe is down (s), and the time the oil is let out (s).
const LOADED: [[f64; 2]; 2] = [[8.0, 13.0], [16.0, 20.0]];
const DRAINED: f64 = 16.0;
/// Measured stretches: light, loaded and light again, all with oil (s).
const STEADY: [[f64; 2]; 3] = [[7.0, 7.9], [12.0, 12.9], [15.0, 15.9]];
/// Stretch in which the speed is watched without oil (s).
const HUNT: [f64; 2] = [20.5, 25.0];
/// Stretch before the shown moment in which the panel looks for swings (s).
const LOOK_BACK: f64 = 3.0;
const SUBSTEPS: usize = 16;
const PLACES: [f64; 2] = [-0.69, 0.41];
const COLOURS: [Color32; 2] = [palette::TEAL, palette::CORAL];

/// Hinge of the shoe's arm on a machine at the origin.
fn shoe_hinge() -> Vec3 {
    SHOE_WAY * (SHOE_TRACK + SHOE_REACH) + Vec3::Y * (DISC + SHOE)
}

fn rpm(rate: f64) -> f64 {
    rate * 60.0 / TAU
}

/// Closed form of the machine at rest in the turning frame.
mod statics {
    use super::*;

    /// Mass of the arms to count with; the other parts are fixed.
    #[derive(Clone, Copy)]
    pub struct Machine {
        pub rod: f64,
        pub linked: bool,
    }

    fn slope(f: impl Fn(f64) -> f64, x: f64) -> f64 {
        let h = 1.0e-5;
        (f(x + h) - f(x - h)) / (2.0 * h)
    }

    fn halve(mut low: f64, mut high: f64, below: impl Fn(f64) -> bool) -> f64 {
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if below(middle) {
                low = middle;
            } else {
                high = middle;
            }
        }
        0.5 * (low + high)
    }

    /// Angle of the arms from the shaft at rest.
    pub fn rest() -> f64 {
        (REST / ARM).asin()
    }

    /// Lift of the sleeve with the arms at `angle` (m).
    pub fn lift(angle: f64) -> f64 {
        2.0 * ARM * (rest().cos() - angle.cos())
    }

    /// Angle of the lever that brings its link to the pin of a sleeve lifted by `lift`.
    pub fn lever(lift: f64) -> f64 {
        halve(-0.2, 0.9, |turn| {
            let end = HINGE + Vec3::new(-turn.cos(), turn.sin(), 0.0) * LEVER;
            (PIN + Vec3::Y * lift - end).length() > LINK
        })
    }

    /// Push of the roller on the disc from the weight of itself and its bar (N).
    pub fn own_push() -> f64 {
        let arm = HINGE.x - TRACK;
        GRAVITY * (ROLLER_MASS + 0.5 * BAR_MASS * LEVER / arm)
    }

    /// Stiffness of the spring between lever and bar (N m/rad).
    pub fn spring() -> f64 {
        (FULL / (GRIP * TRACK) - own_push()) * (HINGE.x - TRACK) / OPEN
    }

    impl Machine {
        pub fn new(linked: bool) -> Self {
            Self { rod: ROD, linked }
        }

        /// Force of the lever, its link and the spring on the sleeve, upwards (N).
        fn pull(self, lift: f64) -> f64 {
            if !self.linked {
                return 0.0;
            }
            let stored = |lift: f64| {
                let turn = lever(lift);
                let end = LEVER * turn.sin();
                0.5 * spring() * (OPEN - turn).powi(2)
                    + GRAVITY * (0.5 * LEVER_MASS * end + 0.5 * LINK_MASS * (end + lift))
            };
            -slope(stored, lift)
        }

        /// Speed that holds the arms at `angle` with `push` on the sleeve besides (rad/s):
        /// cos a = g (m + 2 r + M) / (w^2 l (m + 2 r / 3)) for balls m, arms r, and a sleeve
        /// that weighs M with all that hangs on it.
        pub fn speed(self, angle: f64, push: f64) -> f64 {
            let sleeve = CENTRE + COLLAR - (self.pull(lift(angle)) + push) / GRAVITY;
            let weight = GRAVITY * (BALL + 2.0 * self.rod + sleeve);
            (weight / (ARM * angle.cos() * (BALL + 2.0 * self.rod / 3.0))).sqrt()
        }

        /// Angle of the arms at `speed`.
        pub fn angle(self, speed: f64, push: f64) -> f64 {
            halve(rest(), FRAC_PI_2 - 1.0e-3, |a| self.speed(a, push) < speed)
        }

        /// Torque of the roller on the shaft (N m).
        pub fn drive(self, angle: f64) -> f64 {
            let turn = if self.linked { lever(lift(angle)) } else { 0.0 };
            GRIP * TRACK * (own_push() + spring() * (OPEN - turn).max(0.0) / (HINGE.x - TRACK))
        }

        /// Steady speed under `load`.
        pub fn steady(self, load: f64) -> f64 {
            let angle = halve(rest(), FRAC_PI_2 - 1.0e-3, |a| {
                self.drive(a) - FAN * self.speed(a, 0.0) > load
            });
            self.speed(angle, 0.0)
        }

        /// Moment of inertia about the shaft (kg m^2).
        pub fn inertia(self, angle: f64) -> f64 {
            let spin = 0.8 * BALL * BALL_RADIUS * BALL_RADIUS;
            let arms = 2.0 * BALL + 4.0 * self.rod / 3.0;
            SHAFT + spin + arms * (ARM * angle.sin()).powi(2)
        }

        /// Force of the balls and arms on the sleeve over the square of the speed (kg m).
        fn swing(self, angle: f64) -> f64 {
            (BALL + 2.0 * self.rod / 3.0) * ARM * angle.cos()
        }

        /// Speed `seconds` after `speed` under `load`: the balls follow against the oil, and
        /// what they carry about the shaft goes into its angular momentum.
        pub fn later(self, speed: f64, load: f64, seconds: f64) -> f64 {
            let mut angle = self.angle(speed, 0.0);
            let mut momentum = self.inertia(angle) * speed;
            let steps = 4000;
            let h = seconds / f64::from(steps);
            for _ in 0..steps {
                let speed = momentum / self.inertia(angle);
                momentum += (self.drive(angle) - FAN * speed - load) * h;
                let held = self.speed(angle, 0.0);
                let rise = (speed * speed - held * held) * self.swing(angle) / OIL;
                angle = (angle + rise / (2.0 * ARM * angle.sin()) * h).max(rest());
            }
            momentum / self.inertia(angle)
        }

        /// Damping of the sleeve under which the machine hunts (N s/m), from the condition of
        /// Vyshnegradskii for the cubic of small swings about the steady state.
        #[cfg(test)]
        pub fn least_oil(self, load: f64) -> f64 {
            let speed = self.steady(load);
            let angle = self.angle(speed, 0.0);
            let reach = 2.0 * ARM * angle.sin();
            let lever_mass = LEVER_MASS / 3.0 + LINK_MASS;
            let mass = (2.0 * BALL + 4.0 * self.rod) * (ARM / reach).powi(2)
                + CENTRE
                + COLLAR
                + lever_mass;
            let swing = self.swing(angle);
            let excess = |a: f64| {
                let held = self.speed(a, 0.0);
                (held * held - speed * speed) * swing
            };
            let stiffness = slope(excess, angle) / reach;
            let gain = 2.0 * speed * swing;
            let throttle = -slope(|a| self.drive(a), angle) / reach;
            let inertia = self.inertia(angle);
            halve(0.0, 1.0e4, |oil| {
                let a3 = mass * inertia;
                let a2 = mass * FAN + oil * inertia;
                let a1 = oil * FAN + stiffness * inertia + gain * gain;
                let a0 = stiffness * FAN + gain * throttle;
                a2 * a1 < a3 * a0
            })
        }
    }
}

/// Balls, arms and sleeve on a shaft, with the collar that rides in the sleeve's groove.
pub struct Governor {
    /// Upper arms with their balls, and lower arms.
    pub upper: [BodyHandle; 2],
    pub lower: [BodyHandle; 2],
    pub sleeve: BodyHandle,
    /// Slide of the sleeve on the shaft.
    pub slide: JointHandle,
    /// Part of the sleeve that does not turn; the throttle hangs on it.
    pub collar: BodyHandle,
}

/// Slender bar along its X axis from `from` to `to`, with a ball of mass `ball` on its end.
fn bar(
    world: &mut RigidWorld,
    [from, to]: [Vec3; 2],
    [mass, ball]: [f64; 2],
) -> Result<BodyHandle> {
    let (along, length) = ((to - from).normalize(), (to - from).length());
    let total = mass + ball;
    let middle = length * (0.5 * mass + ball) / total;
    let round = 0.4 * ball * BALL_RADIUS * BALL_RADIUS;
    let across = round
        + mass * (length * length / 12.0 + (0.5 * length - middle).powi(2))
        + ball * (length - middle).powi(2);
    let pose = Transform::new(
        from + along * middle,
        Quat::from_rotation_arc(Vec3::X, along),
    );
    let thin = 1.0e-4 * mass * length * length;
    rigid::body(world, pose, total, Vec3::new(round + thin, across, across))
}

/// Flyball governor on the vertical `shaft`, its arms hinged at `top`. The sleeve rests with the
/// balls at [`REST`]; see [`throttle`] for what it moves.
pub fn governor(world: &mut RigidWorld, shaft: BodyHandle, top: Vec3) -> Result<Governor> {
    let hinge = JointType::Revolute;
    let rest = statics::rest();
    let low = top - Vec3::Y * (2.0 * ARM * rest.cos());
    let sleeve = rigid::body(
        world,
        Transform::from_translation(low),
        CENTRE,
        Vec3::new(0.05, 0.045, 0.05),
    )?;
    let slide = rigid::joint(
        world,
        Some(shaft),
        sleeve,
        JointType::Prismatic,
        low,
        Vec3::Y,
    )?;
    let room = 2.0 * ARM * rest.cos() - 0.05;
    world
        .scene
        .set_joint_limits(slide, JointAxis::LinX, Some([0.0, room]))?;
    let mut arms = Vec::new();
    for side in [1.0, -1.0] {
        let out = Vec3::new(side * rest.sin(), -rest.cos(), 0.0) * ARM;
        let upper = bar(world, [top, top + out], [ROD, BALL])?;
        let lower = bar(world, [top + out, low], [ROD, 0.0])?;
        rigid::joint(world, Some(shaft), upper, hinge, top, Vec3::Z)?;
        rigid::joint(world, Some(upper), lower, hinge, top + out, Vec3::Z)?;
        let end = rigid::joint_desc(world, Some(sleeve), lower, JointType::Ball, low, Vec3::Z)?;
        world.scene.insert_rigid_loop_joint(end)?;
        arms.push([upper, lower]);
    }
    let collar = rigid::body(
        world,
        Transform::from_translation(low.with_y(low.y + PIN.y - SLEEVE)),
        COLLAR,
        Vec3::new(1.0e-3, 2.0e-3, 1.0e-3),
    )?;
    rigid::joint(world, Some(sleeve), collar, hinge, low, Vec3::Y)?;
    Ok(Governor {
        upper: [arms[0][0], arms[1][0]],
        lower: [arms[0][1], arms[1][1]],
        sleeve,
        slide,
        collar,
    })
}

/// Motor roller that drives a disc by friction, pressed on it by a spring under a lever.
pub struct Throttle {
    pub lever: BodyHandle,
    pub link: Option<BodyHandle>,
    pub bar: BodyHandle,
    pub roller: BodyHandle,
    pub motor: JointHandle,
}

/// Throttle beside the shaft at `foot`. Lifting the lever takes the spring, and with it the
/// friction, off the roller. The lever hangs on `collar`, or is held where it rests.
pub fn throttle(
    world: &mut RigidWorld,
    foot: Vec3,
    collar: Option<BodyHandle>,
    group: u32,
) -> Result<Throttle> {
    let hinge = JointType::Revolute;
    let at = foot + HINGE;
    let end = at - Vec3::X * LEVER;
    let lever = bar(world, [at, end], [LEVER_MASS, 0.0])?;
    let turn = rigid::joint(world, None, lever, hinge, at, Vec3::NEG_Z)?;
    let link = if let Some(collar) = collar {
        let pin = foot + PIN;
        let link = bar(world, [end, pin], [LINK_MASS, 0.0])?;
        rigid::joint(world, Some(lever), link, hinge, end, Vec3::Z)?;
        let desc = rigid::joint_desc(world, Some(collar), link, JointType::Ball, pin, Vec3::Z)?;
        world.scene.insert_rigid_loop_joint(desc)?;
        Some(link)
    } else {
        drive(world, turn, 0.0, [1.0e6, f64::INFINITY])?;
        None
    };
    let bar = bar(world, [at, end], [BAR_MASS, 0.0])?;
    let spring = rigid::joint(world, Some(lever), bar, hinge, at, Vec3::NEG_Z)?;
    let pressed = JointMotor {
        mode: JointTargetMode::Position,
        target_position: -OPEN,
        stiffness: statics::spring(),
        ..Default::default()
    };
    world
        .scene
        .set_joint_motor(spring, JointAxis::AngX, pressed)?;
    let centre = foot + Vec3::new(TRACK, DISC + ROLLER, 0.0);
    let round = 0.5 * ROLLER_MASS * ROLLER * ROLLER;
    let roller = rigid::body(
        world,
        Transform::from_translation(centre),
        ROLLER_MASS,
        Vec3::new(round, 0.6 * round, 0.6 * round),
    )?;
    let motor = rigid::joint(world, Some(bar), roller, hinge, centre, Vec3::X)?;
    rub(
        world,
        roller,
        ColliderGeometry::Ball { radius: ROLLER },
        GRIP,
        group,
    )?;
    Ok(Throttle {
        lever,
        link,
        bar,
        roller,
        motor,
    })
}

/// Collider that touches only its own `group`; of two surfaces the larger friction counts.
fn rub(
    world: &mut RigidWorld,
    body: BodyHandle,
    geometry: ColliderGeometry,
    friction: f64,
    group: u32,
) -> Result<()> {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(body);
    desc.memberships = group;
    desc.filter = group;
    desc.contact_material.stiffness = 5.0e5;
    desc.contact_material.damping = 1.0e3;
    desc.contact_material.friction = Some(FrictionCoefficients::uniform(friction));
    desc.contact_material.friction_combine = CoefficientCombineRule::Max;
    world.scene.insert_collider(desc)?;
    Ok(())
}

/// Sums over a stretch of time.
#[derive(Clone, Copy, Default)]
struct Mean {
    time: f64,
    speed: f64,
    angle: f64,
    low: f64,
    high: f64,
    ends: [f64; 2],
}

struct Machine {
    foot: Vec3,
    linked: bool,
    shaft: BodyHandle,
    bearing: JointHandle,
    governor: Governor,
    throttle: Throttle,
    shoe: BodyHandle,
    lifter: JointHandle,
    /// Everything that moves.
    bodies: Vec<BodyHandle>,
    steady: [Mean; 3],
    hunt: Mean,
    /// Speed when the shoe is down.
    before: f64,
    /// Energy at the start, work put in and work lost (J).
    start: f64,
    put: f64,
    lost: f64,
    /// Angular impulse of the roller on the shaft since the last video frame (N m s).
    driven: f64,
    /// Speed of the shaft (rpm) and torque of the roller (N m) at every video frame.
    trace: Vec<[f64; 2]>,
}

struct FlyballGovernor {
    world: RigidWorld,
    machines: Vec<Machine>,
    time: f64,
}

/// Hinge axis of the shoe's arm; a turn about it lifts the shoe.
fn shoe_axis() -> Vec3 {
    Vec3::Y.cross(SHOE_WAY)
}

/// Weight of the shoe's block at its end of the arm (kg).
fn block() -> f64 {
    let push = BRAKE / (SHOE_GRIP * SHOE_TRACK);
    push / GRAVITY - 0.5 * BAR_MASS
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let hinge = JointType::Revolute;
    let mut machines = Vec::new();
    for (k, x) in PLACES.into_iter().enumerate() {
        let (foot, group, linked) = (Vec3::X * x, 1 << k, k == 0);
        let shaft = rigid::body(
            &mut world,
            Transform::from_translation(foot.with_y(DISC - 0.01)),
            3.0,
            Vec3::new(0.1, SHAFT, 0.1),
        )?;
        let bearing = rigid::joint(&mut world, None, shaft, hinge, foot, Vec3::Y)?;
        drive(&mut world, bearing, 0.0, [FAN, f64::INFINITY])?;
        let disc = ColliderGeometry::Cuboid {
            half_extents: Vec3::new(0.33, 0.01, 0.33),
        };
        rub(&mut world, shaft, disc, 0.0, group)?;
        let top = foot.with_y(SLEEVE + 2.0 * ARM * statics::rest().cos());
        let governor = governor(&mut world, shaft, top)?;
        let hung = linked.then_some(governor.collar);
        let throttle = throttle(&mut world, foot, hung, group)?;
        // Arm of the shoe, its block over the shoe.
        let at = foot + shoe_hinge();
        let tip = at - SHOE_WAY * SHOE_REACH;
        let shoe = bar(&mut world, [at, tip], [BAR_MASS, block()])?;
        let centre = world.scene.body_pose(shoe)?.position;
        let mut desc = ColliderDesc::new(ColliderGeometry::Ball { radius: SHOE });
        desc.parent = Some(shoe);
        desc.pose = Transform::from_translation(Vec3::X * (SHOE_REACH - (at - centre).length()));
        desc.memberships = group;
        desc.filter = group;
        desc.contact_material.stiffness = 5.0e5;
        desc.contact_material.damping = 1.0e3;
        desc.contact_material.friction = Some(FrictionCoefficients::uniform(SHOE_GRIP));
        desc.contact_material.friction_combine = CoefficientCombineRule::Max;
        world.scene.insert_collider(desc)?;
        let lifter = rigid::joint(&mut world, None, shoe, hinge, at, shoe_axis())?;
        let mut bodies = vec![shaft, governor.sleeve, governor.collar, shoe];
        bodies.extend(governor.upper.iter().chain(&governor.lower));
        bodies.extend([throttle.lever, throttle.bar, throttle.roller]);
        bodies.extend(throttle.link);
        machines.push(Machine {
            foot,
            linked,
            shaft,
            bearing,
            governor,
            throttle,
            shoe,
            lifter,
            bodies,
            steady: [Mean::default(); 3],
            hunt: Mean::default(),
            before: 0.0,
            start: 0.0,
            put: 0.0,
            lost: 0.0,
            driven: 0.0,
            trace: Vec::new(),
        });
    }
    for machine in &mut machines {
        machine.start = machine.energy(&world)?;
    }
    Ok(Box::new(FlyballGovernor {
        world,
        machines,
        time: 0.0,
    }))
}

/// How far the shoe is down at `time`, from 0 to 1.
fn down(time: f64) -> f64 {
    let first = 1.0 - ease(time, [0.0, LOWER]);
    let loads =
        LOADED.map(|[from, to]| ease(time, [from, from + LOWER]) - ease(time, [to, to + LOWER]));
    first + loads.iter().sum::<f64>()
}

impl Mean {
    fn add(&mut self, h: f64, speed: f64, angle: f64) {
        if self.time == 0.0 {
            *self = Self {
                low: speed,
                high: speed,
                ends: [angle; 2],
                ..Self::default()
            };
        }
        self.time += h;
        self.speed += speed * h;
        self.angle += angle * h;
        self.low = self.low.min(speed);
        self.high = self.high.max(speed);
        self.ends[1] = angle;
    }

    fn speed(&self) -> f64 {
        self.speed / self.time
    }

    fn angle(&self) -> f64 {
        self.angle / self.time
    }

    /// Mean push of the oil on the sleeve, upwards (N).
    fn oil(&self) -> f64 {
        let [first, last] = self.ends.map(statics::lift);
        OIL * (first - last) / self.time
    }
}

impl Machine {
    fn turn(&self, world: &RigidWorld, body: BodyHandle, axis: Vec3) -> f64 {
        let velocity = world.scene.body_velocity(body);
        velocity.map_or(f64::NAN, |v| v.angular.dot(axis))
    }

    fn speed(&self, world: &RigidWorld) -> f64 {
        self.turn(world, self.shaft, Vec3::Y)
    }

    /// Mean angle of the upper arms from the shaft (rad).
    fn angle(&self, world: &RigidWorld) -> f64 {
        let of = |arm: BodyHandle| {
            let pose = world.scene.body_pose(arm);
            pose.map_or(f64::NAN, |p| (-(p.rotation * Vec3::X).y).acos())
        };
        0.5 * self.governor.upper.map(of).iter().sum::<f64>()
    }

    /// Rates of the roller on its bar, the shaft, the sleeve on the shaft and the shoe's arm.
    fn rates(&self, world: &RigidWorld) -> [f64; 4] {
        let sleeve = world.scene.body_velocity(self.governor.sleeve);
        let roller = self.turn(world, self.throttle.roller, Vec3::X);
        [
            roller - self.turn(world, self.throttle.bar, Vec3::X),
            self.speed(world),
            sleeve.map_or(f64::NAN, |v| v.linear.y),
            self.turn(world, self.shoe, shoe_axis()),
        ]
    }

    /// Energy lost by surfaces that slip on each other in the last world step (J).
    fn slip(&self, world: &RigidWorld) -> f64 {
        let at = |body: BodyHandle, point: Vec3| {
            let velocity = world.scene.body_velocity_at_point(body, point);
            velocity.unwrap_or(Vec3::NAN)
        };
        let mut lost = 0.0;
        for pair in world.contact_pairs() {
            let [Some(a), Some(b)] = pair.bodies else {
                continue;
            };
            if a == self.shaft || b == self.shaft {
                for contact in &pair.points {
                    let slip = at(b, contact.point) - at(a, contact.point);
                    lost -= contact.tangent_impulse.dot(slip);
                }
            }
        }
        lost
    }

    /// Highest less lowest speed of the last [`LOOK_BACK`] seconds (rpm).
    fn swing(&self) -> f64 {
        let frames = (30.0 * LOOK_BACK) as usize;
        let speeds = self.trace.iter().rev().take(frames).map(|at| at[0]);
        let ends = speeds.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], speed| {
            [low.min(speed), high.max(speed)]
        });
        ends[1] - ends[0]
    }

    /// Angular impulse of the roller on the shaft in the last world step (N m s).
    fn driven(&self, world: &RigidWorld) -> f64 {
        let mut twist = 0.0;
        for pair in world.contact_pairs() {
            let sign = match pair.bodies {
                [Some(a), Some(b)] if a == self.throttle.roller && b == self.shaft => 1.0,
                [Some(a), Some(b)] if b == self.throttle.roller && a == self.shaft => -1.0,
                _ => continue,
            };
            for contact in &pair.points {
                let arm = contact.point - self.foot;
                twist += sign * arm.cross(contact.tangent_impulse).y;
            }
        }
        twist
    }

    /// Kinetic energy, weight and spring (J).
    fn energy(&self, world: &RigidWorld) -> Result<f64> {
        let turn = |body: BodyHandle| -> Result<f64> {
            let along = world.scene.body_pose(body)?.rotation * Vec3::X;
            Ok(along.y.atan2(-along.x))
        };
        let bent = OPEN + turn(self.throttle.bar)? - turn(self.throttle.lever)?;
        Ok(rigid::energy(world, &self.bodies)? + 0.5 * statics::spring() * bent * bent)
    }
}

impl Scene for FlyballGovernor {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            let time = self.time + h;
            let shoe = if down(time) > 0.9999 {
                JointMotor::default()
            } else {
                JointMotor {
                    mode: JointTargetMode::Position,
                    target_position: LIFTED * (1.0 - down(time)),
                    stiffness: 4000.0,
                    damping: 120.0,
                    ..Default::default()
                }
            };
            for machine in &self.machines {
                let world = &mut self.world;
                let rim = RIM / ROLLER * (time / RAMP).min(1.0);
                drive(world, machine.throttle.motor, rim, [5.0, f64::INFINITY])?;
                world
                    .scene
                    .set_joint_motor(machine.lifter, JointAxis::AngX, shoe)?;
                let oil = JointMotor {
                    mode: JointTargetMode::Velocity,
                    damping: if time < DRAINED { OIL } else { 0.0 },
                    ..Default::default()
                };
                world
                    .scene
                    .set_joint_motor(machine.governor.slide, JointAxis::LinX, oil)?;
            }
            let before: Vec<_> = self.machines.iter().map(|m| m.rates(&self.world)).collect();
            self.world.step(h)?;
            self.time = time;
            for (machine, before) in self.machines.iter_mut().zip(before) {
                let after = machine.rates(&self.world);
                let work = |i: usize, joint: JointHandle| -> Result<f64> {
                    Ok(effort(&self.world, joint)? * 0.5 * (before[i] + after[i]) * h)
                };
                machine.put += work(0, machine.throttle.motor)? + work(3, machine.lifter)?;
                machine.lost -= work(1, machine.bearing)? + work(2, machine.governor.slide)?;
                machine.lost += machine.slip(&self.world);
                machine.driven += machine.driven(&self.world);
                let (speed, angle) = (after[1], machine.angle(&self.world));
                if time < LOADED[0][0] + LOWER {
                    machine.before = speed;
                }
                for (mean, [from, to]) in machine.steady.iter_mut().zip(STEADY) {
                    if (from..=to).contains(&time) {
                        mean.add(h, speed, angle);
                    }
                }
                if (HUNT[0]..=HUNT[1]).contains(&time) {
                    machine.hunt.add(h, speed, angle);
                }
            }
        }
        for machine in &mut self.machines {
            let speed = machine.speed(&self.world);
            machine.trace.push([rpm(speed), machine.driven / dt]);
            machine.driven = 0.0;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (machine, color) in self.machines.iter().zip(COLOURS) {
            self.draw_machine(canvas, machine, color);
        }
        let [with, without] = [0, 1].map(|i| rpm(self.machines[i].speed(&self.world)));
        let governed = &self.machines[0];
        let speed = governed.speed(&self.world);
        canvas.text(format!("with governor  {with:4.0} rpm"));
        canvas.text(format!("without        {without:4.0} rpm"));
        canvas.text(if self.time < DRAINED + LOOK_BACK {
            format!(
                "arms {:4.1} deg, formula {:4.1} deg",
                governed.angle(&self.world).to_degrees(),
                statics::Machine::new(true).angle(speed, 0.0).to_degrees(),
            )
        } else {
            format!("no oil: speed swings by {:3.0} rpm", governed.swing())
        });
        canvas.panel(self.plots());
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
        let mut checks = Vec::new();
        for (machine, name) in self.machines.iter().zip(["governor", "without"]) {
            let model = statics::Machine::new(machine.linked);
            let light = statics::Machine { rod: 0.0, ..model };
            for (mean, load) in machine.steady.iter().zip(["light", "loaded"]) {
                let (speed, oil) = (mean.speed(), mean.oil());
                let wanted = model.angle(speed, oil);
                checks.push(Check::within(
                    format!(
                        "{name}, {load}: arms at {:.0} rpm off {:.2} deg",
                        rpm(speed),
                        wanted.to_degrees()
                    ),
                    (mean.angle() - wanted).to_degrees(),
                    (wanted - light.angle(speed, oil)).abs().to_degrees() / 3.0,
                    "deg",
                ));
            }
            let [first, second, third] = machine.steady.map(|m| m.speed());
            let spread = |load: f64| (model.steady(load) - light.steady(load)).abs() / 3.0;
            if machine.linked {
                let drop = model.steady(0.0) - model.steady(BRAKE);
                checks.push(Check::within(
                    format!("{name}: light speed off {:.1} rpm", rpm(model.steady(0.0))),
                    rpm(first - model.steady(0.0)),
                    rpm(spread(0.0)),
                    "rpm",
                ));
                checks.push(Check::within(
                    format!("{name}: drop under load off {:.1} rpm", rpm(drop)),
                    rpm(first - second - drop),
                    rpm(spread(0.0) + spread(BRAKE)),
                    "rpm",
                ));
                checks.push(Check::within(
                    format!("{name}: speed after the load off the one before"),
                    rpm(third - first),
                    rpm(spread(0.0)),
                    "rpm",
                ));
                checks.push(Check::at_least(
                    format!("{name}: hunts without oil, speed swings by"),
                    rpm(machine.hunt.high - machine.hunt.low),
                    rpm(drop),
                    "rpm",
                ));
            } else {
                // The free machine still slows down when it is measured.
                let time = 0.5 * (STEADY[1][0] + STEADY[1][1]) - LOADED[0][0] - LOWER;
                let wanted = model.later(machine.before, BRAKE, time);
                let doubt = (model.later(machine.before, BRAKE, time + TOUCH) - wanted).abs();
                let arms = (light.later(machine.before, BRAKE, time) - wanted).abs() / 3.0;
                checks.push(Check::within(
                    format!(
                        "{name}: drop by {time:.1} s off {:.1} rpm, {:.1} in the end",
                        rpm(machine.before - wanted),
                        rpm(machine.before - model.steady(BRAKE))
                    ),
                    rpm(wanted - second),
                    rpm(doubt + arms),
                    "rpm",
                ));
            }
            let stored = machine.energy(&self.world).unwrap_or(f64::NAN) - machine.start;
            checks.push(Check::within(
                format!("{name}: work in {:.0} J off losses and gain", machine.put),
                100.0 * (machine.put - machine.lost - stored) / machine.put,
                1.0,
                "%",
            ));
        }
        checks
    }
}

/// Turn that lays the X axis along the shoe's arm.
fn arm_turn() -> Quat {
    Quat::from_rotation_arc(Vec3::X, -SHOE_WAY)
}

/// Turn that lays the Z axis of drawn rings along the shaft.
fn upright() -> Transform {
    Transform::new(Vec3::ZERO, Quat::from_rotation_arc(Vec3::Z, Vec3::Y))
}

impl FlyballGovernor {
    fn pose(&self, body: BodyHandle) -> Transform {
        let pose = self.world.scene.body_pose(body);
        pose.unwrap_or(Transform::IDENTITY)
    }

    fn draw_machine(&self, canvas: &mut Canvas, machine: &Machine, color: Color32) {
        let foot = machine.foot;
        let governor = &machine.governor;
        let shaft = self.pose(machine.shaft);
        let top = foot.with_y(SLEEVE + 2.0 * ARM * statics::rest().cos());
        // Base, bearing with the fan's housing, shaft and disc.
        canvas.cuboid(
            Transform::from_translation(foot + Vec3::new(0.14, 0.02, -0.19)),
            Vec3::new(0.51, 0.02, 0.39),
            palette::STEEL,
        );
        canvas.cylinder(
            foot.with_y(0.04),
            foot.with_y(0.24),
            0.13,
            palette::GRAPHITE,
        );
        canvas.cylinder(
            foot.with_y(0.24),
            top.with_y(top.y + 0.05),
            0.014,
            palette::IVORY,
        );
        let ring = shaft.compose(&upright());
        band(canvas, ring, [0.014, 0.33], [0.0, 0.01], palette::SKY);
        canvas.cuboid(
            shaft.compose(&Transform::from_translation(Vec3::new(0.0, 0.0, 0.165))),
            Vec3::new(0.012, 0.0108, 0.165),
            palette::IVORY,
        );
        // Arms and balls.
        for (i, (&upper, &lower)) in governor.upper.iter().zip(&governor.lower).enumerate() {
            let turn = self.pose(upper).rotation;
            let ball = top + turn * Vec3::X * ARM;
            let low = ball + self.pose(lower).rotation * Vec3::X * ARM;
            let side = turn * Vec3::Z * 0.018;
            canvas.cylinder(top + side, ball + side, 0.009, palette::GRAPHITE);
            canvas.cylinder(ball + side, low + side, 0.009, palette::GRAPHITE);
            canvas.ball(ball, BALL_RADIUS, [color, palette::IVORY][i]);
        }
        canvas.ball(top, 0.024, palette::GRAPHITE);
        // Sleeve with the central load, and its groove with the collar.
        let sleeve = self.pose(governor.sleeve);
        let low = sleeve.position;
        canvas.ball(low, 0.022, palette::GRAPHITE);
        let at = |y: f64| low + Vec3::Y * y;
        canvas.cylinder(at(-0.11), at(-0.015), 0.078, color);
        let mark = sleeve.rotation * Vec3::X * 0.078;
        canvas.cylinder(at(-0.105) + mark, at(-0.02) + mark, 0.006, palette::IVORY);
        canvas.cylinder(at(-0.17), at(-0.11), 0.03, palette::STEEL);
        let pin = low + Vec3::new(PIN.x, PIN.y - SLEEVE, 0.0);
        canvas.cylinder(
            pin - Vec3::Y * 0.012 - Vec3::X * PIN.x,
            pin + Vec3::Y * 0.012 - Vec3::X * PIN.x,
            0.05,
            palette::AMBER,
        );
        // Lever, link, spring and roller.
        let throttle = &machine.throttle;
        let hinge = foot + HINGE;
        let along = self.pose(throttle.lever).rotation * Vec3::X;
        let end = hinge + along * LEVER;
        let front = Vec3::Z * 0.045;
        if throttle.link.is_some() {
            canvas.cylinder(pin - Vec3::X * 0.05, pin + front, 0.009, palette::AMBER);
            canvas.cylinder(end + front, pin + front, 0.009, palette::AMBER);
        }
        canvas.cylinder(hinge + front, end + front, 0.013, palette::AMBER);
        canvas.ball(end + front, 0.017, palette::GRAPHITE);
        let beam = self.pose(throttle.bar).rotation * Vec3::X;
        let roller = self.pose(throttle.roller).position;
        canvas.cylinder(
            hinge,
            hinge + beam * (HINGE.x - TRACK - 0.09),
            0.012,
            palette::STEEL,
        );
        let motor = roller + Vec3::X * 0.03;
        canvas.cylinder(motor, motor + Vec3::X * 0.12, 0.036, palette::GRAPHITE);
        canvas.cylinder(
            roller - Vec3::X * 0.014,
            roller + Vec3::X * 0.014,
            ROLLER,
            palette::LIME,
        );
        for z in [-0.06, 0.06] {
            canvas.cuboid(
                Transform::from_translation(hinge.with_y(0.24) + Vec3::Z * z),
                Vec3::new(0.018, 0.2, 0.01),
                palette::STEEL,
            );
        }
        canvas.cylinder(
            hinge - Vec3::Z * 0.075,
            hinge + Vec3::Z * 0.075,
            0.012,
            palette::IVORY,
        );
        // Brake shoe under its block.
        let hinge = foot + shoe_hinge();
        let arm = self.pose(machine.shoe).rotation;
        let tip = hinge + arm * Vec3::X * SHOE_REACH;
        canvas.cylinder(hinge, tip, 0.012, palette::STEEL);
        canvas.cuboid(
            Transform::new(tip + arm * Vec3::Y * 0.06, arm),
            Vec3::splat(0.045),
            palette::ROSE,
        );
        canvas.ball(tip, SHOE, palette::GRAPHITE);
        let across = shoe_axis();
        for side in [-0.04, 0.04] {
            canvas.cuboid(
                Transform::new(hinge.with_y(0.23) + across * side, arm_turn()),
                Vec3::new(0.018, 0.19, 0.01),
                palette::STEEL,
            );
        }
        let pin = across * 0.055;
        canvas.cylinder(hinge - pin, hinge + pin, 0.012, palette::IVORY);
    }

    /// Speed of both shafts and torque of both rollers over the time.
    fn plots(&self) -> Panel {
        let mut sheet = Sheet::default();
        let ticks = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0];
        let speed = (Area(70, 60, 820, 440), (0.0, 250.0), "speed, rpm", 0);
        let torque = (Area(70, 580, 820, 190), (0.0, 18.0), "drive torque, N m", 1);
        for (area, y, title, k) in [speed, torque] {
            let axes = Axes {
                x: (0.0, SPEC.seconds),
                y,
                x_ticks: &ticks,
                y_ticks: if k == 0 {
                    &[0.0, 50.0, 100.0, 150.0, 200.0, 250.0]
                } else {
                    &[0.0, 5.0, 10.0, 15.0]
                },
            };
            let x = |time: f64| (area.2 as f64 * time / SPEC.seconds) as usize;
            for [from, to] in LOADED {
                let to = to.min(self.time);
                if to - from < 0.1 {
                    continue;
                }
                let band = Area(area.0 + x(from), area.1, x(to - from), area.3);
                sheet.fill(band, palette::mix(palette::ROSE, tone::GROUND, 0.75));
            }
            let map = sheet.axes(area, &axes);
            for (machine, color) in self.machines.iter().zip(COLOURS).rev() {
                let points = machine.trace.iter().enumerate();
                let points = points.map(|(i, at)| ((i + 1) as f64 / 30.0, at[k]));
                sheet.curve(area, &map, points, 4.0, color);
            }
            sheet.text(area.0, area.1 - 30, title, tone::INK);
        }
        // Notes inside the bands, as soon as they fit.
        for ([from, _], oil) in LOADED.into_iter().zip(["oiled", "no oil"]) {
            if self.time > from + 2.2 {
                let left = 70 + (820.0 * from / SPEC.seconds) as usize + 6;
                sheet.text(left, 440, "brake", tone::INK);
                sheet.text(left, 464, oil, tone::INK);
            }
        }
        sheet.text(810, 792, "time, s", tone::INK);
        sheet.text(560, 30, "with governor", COLOURS[0]);
        sheet.text(730, 30, "without", COLOURS[1]);
        let notes = [
            "pink blocks: weights that press a brake shoe on the disc",
            "green roller: motor, drives the disc by friction",
            "yellow lever: rising balls ease the roller off the disc",
        ];
        for (i, note) in notes.into_iter().enumerate() {
            sheet.text(70, 830 + 34 * i, note, tone::INK);
        }
        sheet.into_panel("Speed and drive")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bare() -> f64 {
        // The textbook's formula, without arms, collar and lever.
        let height = (ARM * ARM - REST * REST).sqrt();
        rpm((GRAVITY * (BALL + CENTRE) / (BALL * height)).sqrt())
    }

    /// Worked example: 133.8 rpm when the sleeve lifts, for massless arms.
    #[test]
    fn textbook_governor_lifts_at_its_speed() {
        assert!((bare() - 133.8).abs() < 0.1, "{}", bare());
        let model = statics::Machine {
            rod: 0.0,
            linked: false,
        };
        let sleeve = (BALL + CENTRE + COLLAR) / (BALL + CENTRE);
        let lifts = rpm(model.speed(statics::rest(), 0.0));
        assert!((lifts / sleeve.sqrt() - bare()).abs() < 1e-9, "{lifts}");
    }

    #[test]
    fn arm_angle_and_speed_are_inverse() {
        for linked in [true, false] {
            let model = statics::Machine::new(linked);
            for angle in [0.7, 0.9, 1.1] {
                let back = model.angle(model.speed(angle, 3.0), 3.0);
                assert!((back - angle).abs() < 1e-9, "{back} {angle}");
            }
        }
    }

    #[test]
    fn the_roller_drives_with_the_torque_it_is_set_for() {
        let model = statics::Machine::new(true);
        assert!((model.drive(statics::rest()) - FULL).abs() < 1e-6);
        for load in [0.0, BRAKE] {
            let speed = model.steady(load);
            let torque = model.drive(model.angle(speed, 0.0));
            assert!((torque - FAN * speed - load).abs() < 1e-6);
        }
        let free = statics::Machine::new(false);
        assert!((free.steady(0.0) - FULL / FAN).abs() < 1e-6);
        const { assert!(RIM / TRACK > 1.1 * FULL / FAN) };
        let late = free.later(free.steady(0.0), BRAKE, 60.0);
        assert!((late - free.steady(BRAKE)).abs() < 1e-3);
    }

    /// The oil lies above the damping at which hunting starts, and none lies below it.
    #[test]
    fn oil_keeps_the_governor_from_hunting() {
        let model = statics::Machine::new(true);
        for load in [0.0, BRAKE] {
            let least = model.least_oil(load);
            assert!(least > 1.0 && least < OIL / 1.5, "{load}: {least}");
        }
    }

    #[test]
    fn the_shoe_weighs_what_its_torque_needs() {
        assert!(block() > 1.0 && block() < 10.0, "{}", block());
        assert_eq!(down(LOADED[0][0] + 1.0), 1.0);
        assert_eq!(down(LOADED[0][1] + 1.0), 0.0);
        assert!(STEADY[1][1] < LOADED[0][1] && STEADY[2][1] < DRAINED);
    }
}
