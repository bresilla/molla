//! A crane as one stage of a chain reaction: a car breaks a light beam, a relay starts the motor, a
//! hook lifts a weight, and a fixed stop tips the hook at the top so that the weight falls.

use crate::harness::prelude::*;
use crate::harness::rigid::{Part, Solid};
use crate::render::draw::Camera;
use molla_core::{Pack, Unpack};
use molla_electric::{
    Battery, Cell, DriveState, ElectricDrive, FluxMap, Inverter, Iron, Motor, MotorHeat,
};
use molla_geometry::raycast_cpu::CpuRaycaster;
use molla_sensors::{LightEnvironment, LightSensors, LightSource, LightSpec, RigidRays};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{ColliderDesc, ColliderHandle};
use molla_solvers::coupling::{add_wrench, body_state};

pub const SPEC: Spec = Spec {
    name: "chain_crane",
    about: "A car breaks a light beam. The crane lifts the weight and lets it go at the top.",
    look_for: "the relay closes when the car covers the light sensor; at the top the tail of the hook runs against the fixed stop, the hook tips and the weight falls back onto the beam; the empty hook then opens the switch and the motor stops.",
    view: View::Fixed(WIDE),
    seconds: 9.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Views of the whole stage, of the hook at the top, and of the fall.
const WIDE: Camera = camera([-0.85, 0.80, 0.0], 3.3, 0.32, 0.10);
const HOOK: Camera = camera([-0.02, 1.36, 0.0], 1.35, 0.32, 0.06);
const DROP: Camera = camera([-0.10, 0.80, 0.0], 2.5, 0.32, 0.10);

const DT: f64 = 1.0 / 300.0;
const G: f64 = 9.81;

/// The weight: a steel cube, and the bar over it that the hook takes.
pub const WEIGHT_MASS: f64 = 6.0;
pub const WEIGHT_HALF: f64 = 0.0457;
/// Height the weight has to fall from (m).
pub const FALL: f64 = 0.9;
const BAR_RADIUS: f64 = 0.006;
const BAR_OVER: f64 = WEIGHT_HALF + 0.055;
const CHEEK: f64 = 0.028;

/// The hook, seen from the end of the rope: the bar when it hangs, and the ends of the tail that
/// meets the stop.
const SEAT_UNDER: f64 = 0.05;
/// The seat reaches this far behind the middle of the bar, and then to the shank.
const BACK: f64 = 0.012;
const TAIL: [f64; 2] = [0.005, 0.17];
const TAIL_THIN: f64 = 0.004;
const THIN: f64 = 0.01;
/// Densities (kg/m^3).
const STEEL: f64 = 7850.0;
const ALUMINIUM: f64 = 2700.0;
/// The counterweight of the tail is this far under the end of the rope.
const BALANCE_UNDER: f64 = 0.03;
/// Rails that guide the weight, two at each of its corners: radius, place along the face, and how high over the place it stands on they begin and end.
const RAIL: f64 = 0.004;
const RAIL_AT: f64 = 0.034;
const RAILS: [f64; 2] = [0.065, 1.02];
/// How far the hook rises until its tail meets the stop.
const LIFT: f64 = 0.88;

/// Height of the rope's wheel over the end of the lift (m).
const HEAD: f64 = 0.34;
const DRUM_RADIUS: f64 = 0.04;
/// Place of the drum from under the hook along the row, and its height over the ground.
const DRUM: [f64; 2] = [-0.44, 0.62];
const GEARBOX: f64 = 10.0;
/// Steps of motor, drum and rope within one step of the bodies.
const PARTS: usize = 24;

/// Half the way from lamp to sensor (m).
const ACROSS: f64 = 0.2;
/// Radiant intensity of the lamp (W/sr).
const LAMP: f64 = 0.5;

/// Values that nothing outside the crane fixes.
#[derive(Clone, Copy, Debug)]
pub struct Free {
    /// Friction of hook, bar, stop and switch, and of the rails.
    friction: f64,
    sliding: f64,
    /// Slope of the seat, and radius of the counterweight, a steel ball.
    slope: f64,
    balance: f64,
    /// The seat reaches this far beyond the middle of the bar, and room between bar and shank (m).
    lip: f64,
    room: f64,
    /// Room between seat and bar while the weight stands, and between weight and rails (m).
    loose: f64,
    play: f64,
    /// Place of the stop out from the rope, and how far the hook rises from there until it opens
    /// the switch (m).
    stop_at: f64,
    overrun: f64,
    /// Spring and damper of the rope (N/m, N s/m).
    rope: f64,
    damper: f64,
    /// Dry friction of drum and gearbox (N m), and inertia of the drum alone (kg m^2).
    hold: f64,
    drum: f64,
    /// Most current of the motor (A), and charge of the battery at the start.
    current: f64,
    charge: f64,
    /// Share of the light under which the relay pulls in, and how long that has to last (s);
    /// 10 ms are assumed for a small relay.
    dark: f64,
    pull_in: f64,
}

const FREE: Free = Free {
    friction: 0.15,
    sliding: 0.05,
    slope: 0.15,
    balance: 0.018,
    lip: 0.012,
    room: 0.004,
    loose: 0.004,
    play: 0.002,
    stop_at: 0.09,
    overrun: 0.12,
    rope: 3000.0,
    damper: 40.0,
    hold: 0.3,
    drum: 1.0e-3,
    current: 4.0,
    charge: 0.8,
    dark: 0.5,
    pull_in: 0.01,
};

/// Times at which the steps of the crane happened (s).
#[derive(Clone, Copy, Debug, Default)]
pub struct Events {
    pub closed: Option<f64>,
    pub lifted: Option<f64>,
    pub tail: Option<f64>,
    pub dropped: Option<f64>,
    pub landed: Option<f64>,
    pub stopped: Option<f64>,
}

impl Events {
    fn list(&mut self) -> [&mut Option<f64>; 6] {
        [
            &mut self.closed,
            &mut self.lifted,
            &mut self.tail,
            &mut self.dropped,
            &mut self.landed,
            &mut self.stopped,
        ]
    }
}

pub struct Crane {
    pub free: Free,
    /// Middle of the top of what the weight stands on, and of the light beam.
    at: Vec3,
    eye: Vec3,
    pub weight: BodyHandle,
    hook: BodyHandle,
    lever: BodyHandle,
    /// Colliders that close the circuit where they touch.
    switch: [ColliderHandle; 2],
    tail: ColliderHandle,
    stop: ColliderHandle,
    grip: [ColliderHandle; 2],
    bar: ColliderHandle,
    battery_on: bool,
    pub relay: bool,
    light: LightSensors,
    caster: CpuRaycaster,
    /// Light on the sensor over that of the lamp in the clear.
    pub seen: f64,
    /// How long the sensor has been dark without a break, and the longest such time (s).
    pub dark: [f64; 2],
    drive: ElectricDrive,
    pub power: DriveState,
    /// Angle of the drum and its rate; it winds the rope up when it turns forwards.
    drum: [f64; 2],
    /// Weight of the hook (N).
    empty: f64,
    /// Pull of the rope (N).
    pub pull: f64,
    /// Least pull the motor could give over the pull it needed, for all of the lift; and the same
    /// for what the tail at the stop needs on top of the weight.
    pub reserve: [f64; 2],
    time: f64,
    pub events: Events,
    /// When the hook last held the weight.
    held: f64,
    /// Speed of the weight just before it lands (m/s).
    pub impact: f64,
    loads: Vec<(BodyHandle, Vec3, Vec3)>,
}

/// Motor for about 15 V: 4 pole pairs, 30 mVs of magnet flux and at most 4 A.
fn motor(most: f64) -> Motor {
    Motor {
        pairs: 4,
        flux: FluxMap {
            magnets: 0.03,
            inductance: [1.0e-3, 1.0e-3],
            scale: 0.06,
            saturation: 0.0,
            cross: 0.0,
        },
        resistance: 0.4,
        reference: 293.15,
        iron: Iron {
            hysteresis: 1.0,
            eddy: 0.005,
        },
        drag: 0.005,
        inertia: 2.0e-5,
        heat: MotorHeat {
            capacity: [40.0, 120.0],
            flow: [0.5, 0.3],
        },
        most,
        fastest: 150.0,
    }
}

fn inverter() -> Inverter {
    Inverter {
        carrier: 20_000.0,
        threshold: 0.05,
        resistance: 0.02,
        switching: 1.0e-7,
        standby: 0.2,
        capacitor: 1.0e-3,
    }
}

fn block(
    world: &mut RigidWorld,
    body: Option<BodyHandle>,
    pose: Transform,
    half_extents: Vec3,
    friction: f64,
) -> Result<ColliderHandle> {
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents });
    desc.parent = body;
    desc.pose = pose;
    desc.friction = friction;
    Ok(world.scene.insert_collider(desc)?)
}

fn put(at: Vec3) -> Transform {
    Transform::from_translation(at)
}

/// Parts of the hook seen from the end of the rope: shank, seat, tail and the boss that meets the
/// switch.
fn hook_parts(free: &Free) -> [(Transform, Vec3); 4] {
    let turn = Quat::from_rotation_z(free.slope);
    let behind = BACK + free.room;
    let under = turn * Vec3::new(0.5 * (free.lip - behind), -(BAR_RADIUS + 0.004), 0.0);
    let half = 0.5 * SEAT_UNDER;
    [
        (
            put(Vec3::new(
                -BAR_RADIUS - free.room - 0.005,
                -half - 0.004,
                0.0,
            )),
            Vec3::new(0.005, half + 0.008, THIN),
        ),
        (
            Transform::new(under - Vec3::Y * SEAT_UNDER, turn),
            Vec3::new(0.5 * (free.lip + behind), 0.004, THIN),
        ),
        (
            put(Vec3::X * (0.5 * (TAIL[0] + TAIL[1]))),
            Vec3::new(0.5 * (TAIL[1] - TAIL[0]), TAIL_THIN, 0.006),
        ),
        (put(Vec3::ZERO), Vec3::new(0.012, 0.012, 0.02)),
    ]
}

/// Everything the hook weighs. The counterweight is the last part and sits where the empty hook
/// hangs upright.
fn hook_solids(free: &Free) -> Vec<Part> {
    let part = |pose: Transform, solid: Solid| Part {
        pose,
        solid,
        mass: STEEL * solid.volume(),
    };
    let mut parts: Vec<Part> = hook_parts(free)
        .into_iter()
        .map(|(pose, half)| part(pose, Solid::Box(half)))
        .collect();
    let turning: f64 = parts.iter().map(|p| p.mass * p.pose.position.x).sum();
    let ball = Solid::Ball(free.balance);
    let beside = -turning / (STEEL * ball.volume());
    parts.push(part(put(Vec3::new(beside, -BALANCE_UNDER, 0.0)), ball));
    parts
}

/// Middle of the counterweight from the end of the rope.
fn balance(free: &Free) -> Vec3 {
    hook_solids(free)
        .last()
        .map_or(Vec3::ZERO, |p| p.pose.position)
}

/// Lower and upper ends of the rails around the weight that stands on `at`: of each corner the one
/// at the side of the weight, then the one before or behind it.
fn rails(at: Vec3, free: &Free) -> [[[Vec3; 2]; 2]; 4] {
    let beside = WEIGHT_HALF + free.play + RAIL;
    [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].map(|(x, z)| {
        [(beside, RAIL_AT), (RAIL_AT, beside)]
            .map(|(a, b)| RAILS.map(|up| at + Vec3::new(x * a, up, z * b)))
    })
}

const STOP: Vec3 = Vec3::new(0.012, 0.02, 0.03);
const LEVER: Vec3 = Vec3::new(0.10, 0.005, 0.008);
const CONTACT: Vec3 = Vec3::new(0.012, 0.01, 0.012);

/// End of the rope when the tail meets the stop, over the place the weight stands on.
fn top_of_lift(at: Vec3, free: &Free) -> Vec3 {
    at + Vec3::Y * (WEIGHT_HALF + BAR_OVER + SEAT_UNDER - free.loose + LIFT)
}

/// Middle of the stop, hinge of the switch lever, and middle of the contact it rests on.
fn fittings(at: Vec3, free: &Free) -> [Vec3; 3] {
    let top = top_of_lift(at, free);
    let hinge = top + Vec3::new(-0.20, free.overrun + 0.018, 0.02);
    [
        top + Vec3::new(free.stop_at, TAIL_THIN + STOP.y, 0.0),
        hinge,
        hinge + Vec3::new(0.06, -LEVER.y - CONTACT.y, 0.0),
    ]
}

impl Crane {
    /// Crane whose weight stands on `at`, with its light beam across the row at `eye`. Without
    /// `battery_on` the battery is not connected.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn add(world: &mut RigidWorld, at: Vec3, eye: Vec3, battery_on: bool) -> Result<Self> {
        Self::with(world, [at, eye], battery_on, FREE)
    }

    fn with(
        world: &mut RigidWorld,
        [at, eye]: [Vec3; 2],
        battery_on: bool,
        free: Free,
    ) -> Result<Self> {
        let free = &free;
        let middle = at + Vec3::Y * WEIGHT_HALF;
        let cube = Vec3::splat(WEIGHT_HALF);
        let inertia = rigid::box_inertia(WEIGHT_MASS, cube);
        let weight = rigid::body(world, put(middle), WEIGHT_MASS, inertia)?;
        block(
            world,
            Some(weight),
            Transform::IDENTITY,
            cube,
            free.friction,
        )?;
        let mut desc = ColliderDesc::new(ColliderGeometry::Capsule {
            radius: BAR_RADIUS,
            half_height: CHEEK,
        });
        desc.parent = Some(weight);
        let lying = Quat::from_rotation_arc(Vec3::Y, Vec3::Z);
        desc.pose = Transform::new(Vec3::Y * BAR_OVER, lying);
        desc.friction = free.friction;
        let bar = world.scene.insert_collider(desc)?;

        let end = top_of_lift(at, free) - Vec3::Y * LIFT;
        let solids = hook_solids(free);
        let hook = rigid::body_of(world, put(end), &solids)?;

        let mut parts = Vec::new();
        for (pose, half) in hook_parts(free) {
            parts.push(block(world, Some(hook), pose, half, free.friction)?);
        }
        let mut desc = ColliderDesc::new(ColliderGeometry::Ball {
            radius: free.balance,
        });
        desc.parent = Some(hook);
        desc.pose = put(balance(free));
        desc.friction = free.friction;
        world.scene.insert_collider(desc)?;
        for [low, high] in rails(at, free).into_iter().flatten() {
            let mut desc = ColliderDesc::new(ColliderGeometry::Capsule {
                radius: RAIL,
                half_height: 0.5 * (high - low).length(),
            });
            desc.pose = put(low.lerp(high, 0.5));
            desc.friction = free.sliding;
            world.scene.insert_collider(desc)?;
        }

        let [stop, hinge, contact] = fittings(at, free);
        let stop = block(world, None, put(stop), STOP, free.friction)?;
        let mass = ALUMINIUM * Solid::Box(LEVER).volume();
        let lever = rigid::body(
            world,
            put(hinge + Vec3::X * LEVER.x),
            mass,
            rigid::box_inertia(mass, LEVER),
        )?;
        let joint = rigid::joint(world, None, lever, JointType::Revolute, hinge, Vec3::Z)?;
        world
            .scene
            .set_joint_limits(joint, JointAxis::AngX, Some([-0.1, 1.2]))?;
        let arm = block(
            world,
            Some(lever),
            Transform::IDENTITY,
            LEVER,
            free.friction,
        )?;
        let contact = block(world, None, put(contact), CONTACT, free.friction)?;

        let battery = Battery::new(Cell::energy_21700(), 4, 1);
        let drive = ElectricDrive::new(battery, inverter(), motor(free.current))?;
        let power = drive.resting(free.charge, 293.15);
        Ok(Self {
            free: *free,
            at,
            eye,
            weight,
            hook,
            lever,
            switch: [arm, contact],
            tail: parts[2],
            stop,
            grip: [parts[0], parts[1]],
            bar,
            battery_on,
            relay: false,
            light: LightSensors::host(vec![LightSpec::default()])?,
            caster: CpuRaycaster::default(),
            seen: 1.0,
            dark: [0.0; 2],
            drive,
            power,
            drum: [0.0; 2],
            empty: rigid::weigh(&solids).mass * G,
            pull: 0.0,
            reserve: [f64::INFINITY; 2],
            time: 0.0,
            events: Events::default(),
            held: 0.0,
            impact: 0.0,
            loads: Vec::new(),
        })
    }

    /// Places of the lamp and of the sensor that faces it.
    fn barrier(&self) -> [Vec3; 2] {
        [-ACROSS, ACROSS].map(|z| self.eye + Vec3::Z * z)
    }

    /// Light of the lamp that reaches the sensor, over what it gets in the clear.
    fn look(&mut self, world: &RigidWorld) -> Result<f64> {
        let [lamp, sensor] = self.barrier();
        let environment = LightEnvironment {
            sources: vec![LightSource::Point {
                position: lamp,
                intensity: LAMP,
            }],
            sky: 0.0,
            up: Vec3::Y,
        };
        let mut rays = RigidRays {
            scene: &world.scene,
            caster: &mut self.caster,
        };
        let pose = Transform::new(sensor, Quat::from_rotation_arc(Vec3::X, -Vec3::Z));
        let reading = self.light.update_with(&mut rays, &[pose], &environment)?[0];
        Ok(reading.irradiance * (2.0 * ACROSS).powi(2) / LAMP)
    }

    fn touching(world: &RigidWorld, a: ColliderHandle, b: ColliderHandle) -> bool {
        world.contact_pairs().iter().any(|p| {
            (p.colliders == [a, b] || p.colliders == [b, a])
                && p.points.iter().any(|p| p.normal_force > 0.0)
        })
    }

    /// Where the rope leaves its wheel towards the hook.
    fn head(&self) -> Vec3 {
        top_of_lift(self.at, &self.free) + Vec3::Y * HEAD
    }

    /// Reads the circuit, then puts the loads of rope and motor for a step of `h` on the bodies.
    pub fn load(&mut self, world: &mut RigidWorld, h: f64) -> Result<()> {
        self.seen = self.look(world)?;
        let [arm, contact] = self.switch;
        let whole = Self::touching(world, arm, contact);
        self.dark[0] = if self.seen < self.free.dark {
            self.dark[0] + h
        } else {
            0.0
        };
        self.dark[1] = self.dark[1].max(self.dark[0]);
        self.relay = self.battery_on && whole && (self.relay || self.dark[0] >= self.free.pull_in);

        let hook = body_state(world, self.hook)?;
        let arm = -(hook.pose.rotation * hook.local_com);
        let line = self.head() - hook.pose.position;
        let way = line.normalize();
        let nearer = (hook.linear_velocity + hook.angular_velocity.cross(arm)).dot(way);
        self.pull = self.wind([line.length(), nearer], h);
        let force = way * self.pull;
        self.loads = vec![(self.hook, force, arm.cross(force))];
        for &(body, force, torque) in &self.loads {
            add_wrench(world, body, force, torque)?;
        }
        Ok(())
    }

    /// Turns motor and drum over `h` while the end of the rope is `line[0]` from its wheel and
    /// nears it at `line[1]`; gives the mean pull of the rope.
    fn wind(&mut self, line: [f64; 2], h: f64) -> f64 {
        let h = h / PARTS as f64;
        let inertia = self.free.drum + GEARBOX * GEARBOX * self.drive.motor.inertia;
        let mut sum = 0.0;
        for part in 0..PARTS {
            let [turned, speed] = self.drum;
            let long = line[0] - line[1] * h * part as f64;
            let slack = LIFT + HEAD - self.empty / self.free.rope - DRUM_RADIUS * turned;
            let rate = DRUM_RADIUS * speed - line[1];
            let pull = (self.free.rope * (long - slack) + self.free.damper * rate).max(0.0);
            let mut torque = -DRUM_RADIUS * pull;
            if self.relay {
                self.compare(pull);
                let step = self.drive.advance(&mut self.power, 1.0, GEARBOX * speed, h);
                torque += GEARBOX * step.torque;
            }
            let pushed = speed + torque * h / inertia;
            let held = self.free.hold * h / inertia;
            let speed = pushed - pushed.clamp(-held, held);
            self.drum = [turned + speed * h, speed];
            sum += pull;
        }
        sum / PARTS as f64
    }

    /// Compares the most the motor could pull if the load slowed it to a halt with the pull it
    /// needs.
    fn compare(&mut self, pull: f64) {
        let most = self.drive.range(&self.power, 0.0)[1] * GEARBOX;
        let most = (most - self.free.hold) / DRUM_RADIUS;
        let hanging = WEIGHT_MASS * G + self.empty;
        if self.events.dropped.is_none() {
            self.reserve[0] = self.reserve[0].min(most / pull.max(1.0));
            if self.events.tail.is_some() && pull > hanging {
                let extra = (most - hanging) / (pull - hanging);
                self.reserve[1] = self.reserve[1].min(extra);
            }
        }
    }

    /// Takes the loads of [`Crane::load`] off again and notes what has happened.
    pub fn unload(&mut self, world: &mut RigidWorld, h: f64) -> Result<()> {
        for (body, force, torque) in self.loads.drain(..) {
            add_wrench(world, body, -force, -torque)?;
        }
        self.time += h;
        let now = Some(self.time);
        let risen = self.risen(world);
        let down = -body_state(world, self.weight)?.linear_velocity.y;
        let (relay, off) = (self.relay, self.set_off(world));
        if self.holds(world) {
            self.held = self.time;
        }
        let meets = Self::touching(world, self.tail, self.stop);
        let e = &mut self.events;
        for (event, happens) in [
            (&mut e.closed, relay),
            (&mut e.lifted, risen > 0.01),
            (&mut e.tail, meets),
        ] {
            if happens {
                *event = event.or(now);
            }
        }
        if off {
            e.dropped = e.dropped.or(Some(self.held));
        }
        if e.dropped.is_some() && e.landed.is_none() {
            if risen < 0.02 && down < self.impact {
                e.landed = now;
            } else {
                self.impact = self.impact.max(down);
            }
        }
        if e.closed.is_some() && !relay {
            e.stopped = e.stopped.or(now);
        }
        Ok(())
    }

    /// What the crane carries from step to step beside its bodies, for [`Crane::restore`].
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        pack.flag(self.relay);
        pack.reals(&self.dark);
        pack.reals(&self.drum);
        pack.reals(&self.reserve);
        pack.reals(&[self.seen, self.pull, self.time, self.held, self.impact]);
        let mut events = self.events;
        for event in events.list() {
            pack.flag(event.is_some());
            pack.reals(&[event.unwrap_or(0.0)]);
        }
        pack.bytes(&self.power.save());
        pack.finish()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut unpack = Unpack::new(saved);
        self.relay = unpack.flag()?;
        self.dark = unpack.reals()?;
        self.drum = unpack.reals()?;
        self.reserve = unpack.reals()?;
        [self.seen, self.pull, self.time, self.held, self.impact] = unpack.reals()?;
        for event in self.events.list() {
            let happened = unpack.flag()?;
            let [at] = unpack.reals()?;
            *event = happened.then_some(at);
        }
        self.power = self.drive.restore(unpack.bytes()?)?;
        unpack.end()?;
        Ok(())
    }

    pub fn name_parts(&self, seen: &mut Touches) {
        seen.name(self.weight, "block");
        seen.name(self.hook, "hook");
        seen.name(self.lever, "switch lever");
    }

    /// Notes the states of the crane after a step.
    pub fn watch(&self, world: &RigidWorld, seen: &mut Touches) {
        let holds = self.holds(world);
        let tips = Self::touching(world, self.tail, self.stop) && self.events.dropped.is_none();
        for (name, on) in [
            ("light beam broken", self.seen < self.free.dark),
            ("relay", self.relay),
            ("block on the hook", holds),
            ("tail at the stop", tips),
        ] {
            seen.state(name, on, self.time);
        }
    }

    /// What sets off what, each once. The light comes back at a time of its own.
    pub fn links() -> [Vec<Link>; 2] {
        let light = vec![
            Link::turns("light beam broken", true),
            Link::after("light beam broken", "relay"),
            Link::turns("light beam broken", false),
        ];
        let lift = vec![
            Link::turns("relay", true),
            Link::after("relay", "hook"),
            Link::hits("hook", "block"),
            Link::turns("block on the hook", true),
            Link::turns("tail at the stop", true),
            Link::turns("block on the hook", false),
            Link::hits("hook", "switch lever"),
            Link::turns("relay", false),
        ];
        [light, lift]
    }

    /// How far the weight is over the place it stood on (m).
    pub fn risen(&self, world: &RigidWorld) -> f64 {
        let pose = world.scene.body_pose(self.weight);
        pose.map_or(f64::NAN, |p| p.position.y - self.at.y - WEIGHT_HALF)
    }

    /// The weight falls freely, off the hook.
    pub fn set_off(&self, world: &RigidWorld) -> bool {
        let falls =
            body_state(world, self.weight).is_ok_and(|weight| weight.linear_velocity.y < -0.5);
        falls && !self.holds(world)
    }

    fn holds(&self, world: &RigidWorld) -> bool {
        let mut grip = self.grip.iter();
        grip.any(|&g| Self::touching(world, g, self.bar))
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let live = if self.relay {
            palette::LIME
        } else {
            palette::GRAPHITE
        };
        let mast = Vec3::new(self.at.x + DRUM[0] - 0.03, 0.0, self.at.z - 0.13);
        self.draw_frame(canvas, mast, live);
        self.draw_winch(world, canvas, mast);
        self.draw_circuit(world, canvas, mast, live);
        let at = |body: BodyHandle| world.scene.body_pose(body).unwrap_or(Transform::IDENTITY);
        canvas.cuboid(at(self.lever), LEVER, palette::ROSE);
        canvas.hero(|canvas| {
            let hook = at(self.hook);
            for (pose, half) in hook_parts(&self.free) {
                canvas.cuboid(hook.compose(&pose), half, palette::SKY);
            }
            let middle = hook.transform_point(balance(&self.free));
            canvas.capsule(hook.position, middle, 0.005, palette::SKY);
            canvas.ball(middle, self.free.balance, palette::VIOLET);
            let weight = at(self.weight);
            canvas.cuboid(weight, Vec3::splat(WEIGHT_HALF), palette::CORAL);
            let ends = [-CHEEK, CHEEK].map(|z| Vec3::new(0.0, BAR_OVER, z));
            for end in ends {
                let foot = weight.transform_point(end.with_y(WEIGHT_HALF));
                let over = weight.transform_point(end);
                canvas.capsule(foot, over, BAR_RADIUS, palette::GRAPHITE);
            }
            let [a, b] = ends.map(|p| weight.transform_point(p));
            canvas.capsule(a, b, BAR_RADIUS, palette::GRAPHITE);
        });
    }

    /// Column, jib, stop and contact with what carries them.
    fn draw_frame(&self, canvas: &mut Canvas, mast: Vec3, live: Color32) {
        let jib = self.head().y + 0.03;
        let foot = Vec3::new(0.14, 0.02, 0.12);
        canvas.cuboid(put(mast.with_y(foot.y)), foot, palette::GRAPHITE);
        let post = Vec3::new(0.03, 0.5 * jib, 0.03);
        canvas.cuboid(put(mast.with_y(post.y)), post, palette::AMBER);
        let reach = 0.5 * (self.at.x + 0.14 - mast.x);
        canvas.cuboid(
            put(Vec3::new(mast.x + reach, jib, mast.z)),
            Vec3::new(reach + 0.03, 0.03, 0.03),
            palette::AMBER,
        );
        let brace = [mast.with_y(jib - 0.28), mast.with_y(jib) + Vec3::X * 0.28];
        canvas.capsule(brace[0], brace[1], 0.014, palette::AMBER);
        for [side, face] in rails(self.at, &self.free) {
            for [low, high] in [side, face] {
                canvas.capsule(low, high, RAIL, palette::TEAL);
            }
            for (end, other) in side.into_iter().zip(face) {
                let back = end.with_z(mast.z);
                canvas.cylinder(other, end, 0.004, palette::TEAL);
                canvas.cylinder(end, back, 0.004, palette::TEAL);
                canvas.cylinder(back, back.with_x(mast.x), 0.006, palette::TEAL);
            }
        }
        let [stop, hinge, contact] = fittings(self.at, &self.free);
        canvas.cuboid(put(stop), STOP, palette::CORAL);
        canvas.cuboid(put(contact), CONTACT, live);
        for at in [stop, hinge] {
            let back = at.with_z(mast.z);
            canvas.cylinder(at, back, 0.007, palette::STEEL);
            canvas.cylinder(back, back.with_y(jib), 0.007, palette::STEEL);
        }
    }

    /// Drum with its motor, and the rope over two wheels to the hook.
    fn draw_winch(&self, world: &RigidWorld, canvas: &mut Canvas, mast: Vec3) {
        const WHEEL: f64 = 0.03;
        let at = |body: BodyHandle| world.scene.body_pose(body).unwrap_or(Transform::IDENTITY);
        let place = Vec3::new(self.at.x + DRUM[0], DRUM[1], self.at.z);
        let drum = Transform::new(place, Quat::from_rotation_z(self.drum[0]));
        let head = self.head();
        let left = drum.position.with_y(head.y) - Vec3::X * DRUM_RADIUS;
        let wheels = [left + Vec3::X * WHEEL, head - Vec3::X * WHEEL];
        let wide = Vec3::Z * 0.008;
        for wheel in wheels {
            canvas.cylinder(wheel - wide, wheel + wide, WHEEL, palette::SKY);
            canvas.cylinder(wheel, wheel.with_z(mast.z), 0.007, palette::STEEL);
        }
        let mut rope = vec![left.with_y(drum.position.y)];
        for (wheel, from) in [(wheels[0], 2.0), (wheels[1], 1.0)] {
            for k in 0..=6 {
                let turn = (from - f64::from(k) / 6.0) * std::f64::consts::FRAC_PI_2;
                rope.push(wheel + Vec3::new(turn.cos(), turn.sin(), 0.0) * WHEEL);
            }
        }
        rope.push(at(self.hook).position);
        canvas.polyline(&rope, 0.004, palette::GRAPHITE);
        let wide = Vec3::Z * 0.035;
        let ends = [-wide, wide].map(|p| drum.transform_point(p));
        canvas.cylinder(ends[0], ends[1], DRUM_RADIUS, palette::TEAL);
        let mark = drum.transform_point(Vec3::X * 0.026);
        canvas.cylinder(mark, mark + wide * 1.08, 0.008, palette::IVORY);
        let back = ends[0] - Vec3::Z * 0.10;
        canvas.cylinder(ends[0], back, 0.055, palette::VIOLET);
    }

    /// Lamp, light and sensor, the battery, and the cables that are bright while current flows.
    fn draw_circuit(&self, world: &RigidWorld, canvas: &mut Canvas, mast: Vec3, live: Color32) {
        const CABLE: f64 = 0.007;
        let [lamp, sensor] = self.barrier();
        let mut shone = sensor;
        if self.seen < self.free.dark {
            let ray =
                molla_geometry::raycast_cpu::cast_ray(&world.scene, lamp, Vec3::Z, 2.0 * ACROSS);
            shone = lamp + Vec3::Z * ray.ok().flatten().map_or(0.0, |hit| hit.distance);
        }
        canvas.beam(lamp, shone, 0.005, palette::CORAL);
        for (end, out, color) in [(lamp, -1.0, palette::AMBER), (sensor, 1.0, palette::VIOLET)] {
            canvas.cylinder(end.with_y(0.0), end, 0.012, palette::STEEL);
            let half = Vec3::new(0.022, 0.026, 0.018);
            canvas.cuboid(put(end + Vec3::Z * out * half.z), half, color);
        }

        let battery = mast + Vec3::new(-0.22, 0.06, 0.0);
        let half = Vec3::new(0.055, 0.06, 0.05);
        canvas.cuboid(put(battery), half, palette::LIME);
        let belt = Vec3::new(half.x + 0.001, 0.02, half.z + 0.001);
        canvas.cuboid(put(battery), belt, palette::GRAPHITE);
        let floor = sensor.with_y(CABLE) + Vec3::Z * 0.04;
        let along = [
            floor,
            floor.with_x(battery.x),
            battery.with_y(CABLE) + Vec3::Z * half.z,
        ];
        canvas.polyline(&along, CABLE, live);
        let motor = Vec3::new(self.at.x + DRUM[0], DRUM[1], self.at.z - 0.10);
        if self.battery_on {
            let plus = battery + Vec3::Y * half.y;
            let up = plus.with_y(motor.y);
            canvas.polyline(&[plus, up, motor - Vec3::X * 0.05], CABLE, live);
        }
        let [_, _, contact] = fittings(self.at, &self.free);
        let riser = mast.x + 0.045;
        let front = mast.z + 0.035;
        let to_switch = [
            motor + Vec3::Y * 0.05,
            Vec3::new(riser, motor.y + 0.10, front),
            Vec3::new(riser, contact.y - 0.02, front),
            contact - Vec3::Y * CONTACT.y,
        ];
        canvas.polyline(&to_switch, CABLE, live);
    }
}

/// Top of the stand-in for the wooden beam, its half extents, and the light beam before it.
const STAND: Vec3 = Vec3::new(0.0, 0.30, 0.0);
const PLANK: Vec3 = Vec3::new(0.26, 0.02, 0.03);
const EYE: Vec3 = Vec3::new(-1.84, 0.10, 0.0);
/// Stand-in for the car: its body, and the plate at its side that covers the light.
const CAR: Vec3 = Vec3::new(0.11, 0.02, 0.05);
const PLATE: Vec3 = Vec3::new(0.075, 0.06, 0.004);
const CAR_FROM: f64 = -2.45;
const CAR_SPEED: f64 = 1.07;

/// The crane alone, with a rolling car before it and a fixed beam under its weight.
struct Alone {
    world: RigidWorld,
    crane: Crane,
    car: BodyHandle,
    /// How far the weight lands beside the place it stood on.
    beside: Option<f64>,
    seen: Touches,
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(Alone::new(true, true)?))
}

fn plate() -> Vec3 {
    Vec3::Z * 0.12
}

impl Alone {
    fn new(battery_on: bool, car_rolls: bool) -> Result<Self> {
        let speed = if car_rolls { CAR_SPEED } else { 0.0 };
        Self::with(battery_on, speed, FREE, [Vec3::ZERO; 2])
    }

    /// Scene whose car starts at `speed`; `shift` moves the car's start and the weight on the beam.
    fn with(battery_on: bool, speed: f64, free: Free, shift: [Vec3; 2]) -> Result<Self> {
        let mut world = RigidWorld::new()?;
        world.solver.substeps = 4;
        rigid::ground(&mut world, 0.5)?;
        block(
            &mut world,
            None,
            put(STAND - Vec3::Y * PLANK.y),
            PLANK,
            FREE.friction,
        )?;
        let start = EYE.with_x(CAR_FROM) + shift[0];
        let mass = 0.5;
        let inertia = rigid::box_inertia(mass, CAR);
        let car = rigid::body(&mut world, put(start), mass, inertia)?;
        let rail = rigid::joint(&mut world, None, car, JointType::Prismatic, start, Vec3::X)?;
        world
            .scene
            .set_joint_limits(rail, JointAxis::LinX, Some([0.0, 1.45]))?;
        block(
            &mut world,
            Some(car),
            Transform::IDENTITY,
            CAR,
            FREE.friction,
        )?;
        block(&mut world, Some(car), put(plate()), PLATE, FREE.friction)?;
        let roll = SpatialVector::new(Vec3::X * speed, Vec3::ZERO);
        world.scene.set_body_velocity(car, roll)?;
        let crane = Crane::with(&mut world, [STAND, EYE], battery_on, free)?;
        let mut stands = world.scene.body_pose(crane.weight)?;
        stands.position += shift[1];
        world.scene.set_body_pose(crane.weight, stands)?;
        let mut seen = Touches::default();
        seen.name(car, "car");
        crane.name_parts(&mut seen);
        Ok(Self {
            world,
            crane,
            car,
            beside: None,
            seen,
        })
    }

    fn advance(&mut self) -> Result<()> {
        self.crane.load(&mut self.world, DT)?;
        self.world.step(DT)?;
        self.crane.unload(&mut self.world, DT)?;
        self.seen.watch(&self.world, self.crane.time)?;
        self.crane.watch(&self.world, &mut self.seen);
        if self.crane.events.landed.is_some() && self.beside.is_none() {
            let off = self.world.scene.body_pose(self.crane.weight)?.position - STAND;
            self.beside = Some(off.x.hypot(off.z));
        }
        Ok(())
    }

    /// Where the run went another way than planned.
    fn faults(&self) -> Vec<String> {
        let lists = Crane::links();
        lists.iter().flat_map(|l| self.seen.faults(l)).collect()
    }

    /// Energy with which the weight lands (J).
    fn blow(&self) -> f64 {
        0.5 * WEIGHT_MASS * self.crane.impact.powi(2)
    }
}

/// Camera `a` moved towards `b` by the eased share `s`.
fn blend(a: Camera, b: Camera, s: f64) -> Camera {
    let s = s.clamp(0.0, 1.0);
    let s = s * s * (3.0 - 2.0 * s);
    let mix = |x: f64, y: f64| x + (y - x) * s;
    Camera {
        yaw: mix(a.yaw, b.yaw),
        pitch: mix(a.pitch, b.pitch),
        distance: mix(a.distance, b.distance),
        target: a.target.lerp(b.target, s),
    }
}

impl Scene for Alone {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.advance()?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        let crane = &self.crane;
        canvas.camera = Some(match crane.events.dropped {
            Some(at) => blend(HOOK, DROP, (crane.time - at - 0.1) / 0.5),
            None => blend(WIDE, HOOK, crane.risen(&self.world) / (0.95 * LIFT)),
        });
        self.crane.draw(&self.world, canvas);
        canvas.cuboid(put(STAND - Vec3::Y * PLANK.y), PLANK, palette::BRICK);
        for x in [-0.22, 0.22] {
            let top = STAND + Vec3::new(x, -2.0 * PLANK.y, 0.0);
            canvas.cylinder(top.with_y(0.0), top, 0.018, palette::STEEL);
        }
        let car = self.world.scene.body_pose(self.car);
        let car = car.unwrap_or(Transform::IDENTITY);
        canvas.cuboid(car, CAR, palette::TEAL);
        canvas.cuboid(car.compose(&put(plate())), PLATE, palette::ROSE);
        for (x, z) in [(-0.08, -0.04), (-0.08, 0.04), (0.08, -0.04), (0.08, 0.04)] {
            let hub = car.position + Vec3::new(x, 0.04 - EYE.y, z);
            let wide = Vec3::Z * 0.01;
            canvas.cylinder(hub - wide, hub + wide, 0.04, palette::GRAPHITE);
            canvas.cylinder(hub, hub.with_y(EYE.y), 0.008, palette::STEEL);
        }
        let e = &self.crane.events;
        let doing = [
            (e.landed, "the weight has fallen on the beam"),
            (e.dropped, "the hook lets go"),
            (e.tail, "the stop tips the hook"),
            (e.closed, "the motor lifts the weight"),
        ];
        let doing = doing.iter().find(|(at, _)| at.is_some());
        let doing = doing.map_or("the car rolls to the light beam", |d| d.1);
        canvas.text(format!("21 of 28   {doing:<34}"));
        canvas.text(format!(
            "light on the sensor {:4.0} %   rope pull {:4.0} N",
            100.0 * self.crane.seen,
            self.crane.pull
        ));
        if e.landed.is_some() {
            canvas.text(format!("energy of the fall {:.1} J", self.blow()));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let e = &self.crane.events;
        let order = [e.closed, e.lifted, e.tail, e.dropped, e.landed];
        let sorted = order.windows(2).all(|w| w[0] < w[1]);
        let known = order.iter().flatten().count();
        let done = |yes: bool| if yes { 1.0 } else { 0.0 };
        let [lift, tip] = self.crane.reserve;
        let reserve = |value: f64| if e.dropped.is_some() { value } else { 0.0 };
        let fall = WEIGHT_MASS * G * FALL;
        let steps = done(sorted) * known as f64;
        vec![
            Check::at_least("steps of the crane in their order", steps, 5.0, ""),
            Check::at_most(
                "steps that went another way",
                self.faults().len() as f64,
                0.0,
                "",
            ),
            Check::at_least(
                "time in the dark over that needed",
                self.crane.dark[1] / self.crane.free.pull_in,
                1.5,
                "",
            ),
            Check::at_least("motor pull over the pull needed", reserve(lift), 1.5, ""),
            Check::at_least(
                "pull to tip the hook over that needed",
                reserve(tip),
                1.5,
                "",
            ),
            Check::at_least("energy of the fall", self.blow(), 0.95 * fall, "J"),
            Check::at_most(
                "weight beside its place as it lands",
                1000.0 * self.beside.unwrap_or(f64::NAN),
                10.0,
                "mm",
            ),
            Check::at_least(
                "motor stopped by its own switch",
                done(e.stopped > e.dropped && e.dropped.is_some()),
                1.0,
                "",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::{fan, sail_car};
    use super::*;

    fn run(battery_on: bool, car_rolls: bool, seconds: f64) -> Alone {
        let mut alone = Alone::new(battery_on, car_rolls).unwrap();
        for i in 0..(seconds / DT) as usize {
            alone.advance().unwrap();
            if i % 30 == 0 {
                let crane = &alone.crane;
                let hook = alone.world.scene.body_pose(crane.hook).unwrap();
                println!(
                    "t {:.2} seen {:.2} relay {} risen {:.3} pull {:.1} hook {:.3} {:.3} tilt {:.2}",
                    crane.time,
                    crane.seen,
                    crane.relay,
                    crane.risen(&alone.world),
                    crane.pull,
                    hook.position.x,
                    hook.position.y,
                    2.0 * hook.rotation.z.atan2(hook.rotation.w)
                );
            }
        }
        println!("{:?}", alone.crane.events);
        for check in alone.checks() {
            println!("{} {:.3} ({})", check.name, check.value, check.limit);
        }
        alone
    }

    fn still(alone: &Alone) -> bool {
        let crane = &alone.crane;
        crane.risen(&alone.world).abs() < 0.001 && crane.events.lifted.is_none() && !crane.relay
    }

    #[test]
    fn the_car_makes_the_crane_drop_its_weight() {
        assert!(run(true, true, 9.0).checks().iter().all(Check::pass));
    }

    /// Pushed and turned as it leaves the hook, the weight still slides down between its rails.
    #[test]
    fn a_push_at_the_top_does_not_jam_the_weight() {
        for (push, spin) in [
            (Vec3::new(0.2, 0.0, 0.1), Vec3::new(0.5, 0.0, -2.0)),
            (Vec3::new(-0.2, 0.0, -0.1), Vec3::new(-0.5, 1.0, 2.0)),
        ] {
            let mut alone = Alone::new(true, true).unwrap();
            while alone.crane.events.dropped.is_none() {
                assert!(alone.crane.time < 9.0);
                alone.advance().unwrap();
            }
            let weight = alone.crane.weight;
            let now = alone.world.scene.body_velocity(weight).unwrap();
            let pushed = SpatialVector::new(now.linear + push, now.angular + spin);
            alone.world.scene.set_body_velocity(weight, pushed).unwrap();
            for _ in 0..(1.5 / DT) as usize {
                alone.advance().unwrap();
            }
            let (blow, beside) = (alone.blow(), alone.beside.unwrap());
            println!(
                "push {push:?}: {blow:.1} J, {:.1} mm beside",
                1000.0 * beside
            );
            assert!(blow > 0.95 * WEIGHT_MASS * G * FALL && beside < 0.01);
        }
    }

    /// The fan, started by a falling ball, blows the sail car through the light beam of the crane.
    #[test]
    fn the_sail_car_starts_the_crane() {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        rigid::ground(&mut world, 0.8).unwrap();
        let mut fan = fan::add(&mut world, Vec3::ZERO, 0.8).unwrap();
        let mut car = sail_car::add(&mut world, Vec3::ZERO).unwrap();
        let start = Vec3::new(0.0, 0.738, 0.55);
        let ball = rigid::body(&mut world, put(start), 0.3, rigid::ball_inertia(0.3, 0.03));
        let shape = ColliderGeometry::Ball { radius: 0.03 };
        rigid::collider(&mut world, ball.unwrap(), shape, 0.4, 0.0).unwrap();
        let row = sail_car::START.z;
        let stand = Vec3::new(4.3, STAND.y, row);
        block(
            &mut world,
            None,
            put(stand - Vec3::Y * PLANK.y),
            PLANK,
            FREE.friction,
        )
        .unwrap();
        let [x, y] = sail_car::BEAM;
        let mut crane = Crane::add(&mut world, stand, Vec3::new(x, y, row), true).unwrap();
        let mut seen = Touches::default();
        crane.name_parts(&mut seen);
        seen.name(car.car, "sail car");
        let mut beside = None;
        while beside.is_none() && crane.time < 15.0 {
            fan.load(&mut world, DT).unwrap();
            car.load(&mut world, &mut fan, DT).unwrap();
            crane.load(&mut world, DT).unwrap();
            world.step(DT).unwrap();
            crane.unload(&mut world, DT).unwrap();
            car.unload(&mut world).unwrap();
            fan.unload(&mut world, DT).unwrap();
            seen.watch(&world, crane.time).unwrap();
            crane.watch(&world, &mut seen);
            if crane.events.landed.is_some() {
                let off = world.scene.body_pose(crane.weight).unwrap().position - stand;
                beside = Some(off.x.hypot(off.z));
            }
        }
        for list in Crane::links() {
            assert_eq!(seen.faults(&list), Vec::<String>::new());
            println!("ties {:?}", seen.ties(&list));
        }
        let reserve = crane.dark[1] / FREE.pull_in;
        let blow = 0.5 * WEIGHT_MASS * crane.impact.powi(2);
        println!(
            "{:?} dark {:.3} s, {reserve:.1} times the need, {beside:?} m, {blow:.1} J, {:?}",
            crane.events, crane.dark[1], crane.reserve
        );
        assert!(reserve > 1.5 && crane.reserve[0] > 1.5 && crane.reserve[1] > 1.5);
        assert!(blow > 0.95 * WEIGHT_MASS * G * FALL && beside.unwrap() < 0.01);
    }

    /// Saved at rest, in the dark, while lifting, as the hook tips and in the fall, and carried on
    /// in a new scene, the crane goes on as the one that never stopped.
    #[test]
    fn a_saved_crane_goes_on_as_the_one_that_never_stopped() {
        let mut whole = Alone::new(true, true).unwrap();
        for until in [0.2, 0.475, 2.0, 3.6, 3.9] {
            while whole.crane.time < until {
                whole.advance().unwrap();
            }
            let dark = whole.crane.dark[0] > 0.0 && !whole.crane.relay;
            assert_eq!(dark, until == 0.475, "from {until}");
            let mut again = Alone::new(true, true).unwrap();
            again.world.restore(&whole.world.save().unwrap()).unwrap();
            again.crane.restore(&whole.crane.save()).unwrap();
            for _ in 0..60 {
                whole.advance().unwrap();
                again.advance().unwrap();
                assert!(whole.crane.save() == again.crane.save(), "from {until}");
                for body in [whole.crane.weight, whole.crane.hook, whole.crane.lever] {
                    let [a, b] = [&whole, &again].map(|s| s.world.scene.body_pose(body).unwrap());
                    assert_eq!(a, b, "from {until}");
                }
            }
        }
        assert!(whole.crane.events.landed.is_none() && whole.crane.events.dropped.is_some());
        let saved = whole.crane.save();
        assert!(whole.crane.restore(&saved[..saved.len() - 1]).is_err());
    }

    /// The car a tenth slower or faster, 11 mm (10 ms) later or sooner, 3 mm up or down and to a side, and the
    /// weight 1 mm off its place along and across the beam. This scatter is assumed. Then the
    /// weight as far along the beam as its rails allow.
    #[test]
    fn shifted_starts_work_as_well() {
        let mm = 1.0e-3;
        for (speed, car, weight) in [
            (1.0, Vec3::ZERO, Vec3::ZERO),
            (0.9, Vec3::new(-11.0, 3.0, 3.0), Vec3::new(1.0, 0.0, -1.0)),
            (1.1, Vec3::new(11.0, -3.0, -3.0), Vec3::new(-1.0, 0.0, 1.0)),
            (1.0, Vec3::ZERO, Vec3::new(-1.9, 0.0, 0.0)),
            (1.0, Vec3::ZERO, Vec3::new(1.9, 0.0, 0.0)),
        ] {
            let shift = [car * mm, weight * mm];
            let mut alone = Alone::with(true, speed * CAR_SPEED, FREE, shift).unwrap();
            while alone.crane.time < 9.0 {
                alone.advance().unwrap();
            }
            println!(
                "SHIFT {speed}: {:?}\n{:?}",
                alone.crane.events,
                alone.faults()
            );
            println!("{}", alone.seen.story());
            for check in alone.checks() {
                println!("  {} {:.3} ({})", check.name, check.value, check.limit);
            }
            assert!(alone.checks().iter().all(Check::pass));
        }
    }

    /// One free value at a time 0.8 and 1.25 times as large: the crane still does its work.
    #[test]
    #[ignore = "takes minutes; every free value a fifth lower and a quarter higher"]
    fn no_free_value_sits_on_an_edge() {
        type Pick = fn(&mut Free) -> &mut f64;
        let values: [(&str, Pick); 18] = [
            ("friction", |f| &mut f.friction),
            ("sliding", |f| &mut f.sliding),
            ("slope", |f| &mut f.slope),
            ("balance", |f| &mut f.balance),
            ("lip", |f| &mut f.lip),
            ("room", |f| &mut f.room),
            ("loose", |f| &mut f.loose),
            ("play", |f| &mut f.play),
            ("stop_at", |f| &mut f.stop_at),
            ("overrun", |f| &mut f.overrun),
            ("rope", |f| &mut f.rope),
            ("damper", |f| &mut f.damper),
            ("hold", |f| &mut f.hold),
            ("drum", |f| &mut f.drum),
            ("current", |f| &mut f.current),
            ("charge", |f| &mut f.charge),
            ("dark", |f| &mut f.dark),
            ("pull_in", |f| &mut f.pull_in),
        ];
        let mut tries = vec![("none", 1.0, CAR_SPEED, FREE)];
        for factor in [0.8, 1.25] {
            tries.push(("car speed", factor, factor * CAR_SPEED, FREE));
            for (name, pick) in values {
                let mut free = FREE;
                *pick(&mut free) *= factor;
                tries.push((name, factor, CAR_SPEED, free));
            }
        }
        let work = |&(name, factor, speed, free): &(&str, f64, f64, Free)| {
            let mut alone = Alone::with(true, speed, free, [Vec3::ZERO; 2]).unwrap();
            while alone.crane.time < 9.0 {
                alone.advance().unwrap();
            }
            let e = &alone.crane.events;
            let order = [e.closed, e.lifted, e.tail, e.dropped, e.landed];
            let steps = order.iter().flatten().count();
            let sorted = order.windows(2).all(|w| w[0] < w[1]);
            let beside = 1000.0 * alone.beside.unwrap_or(f64::NAN);
            let [lift, tip] = alone.crane.reserve;
            let stopped = e.stopped > e.dropped;
            println!("FAULTS {name} {factor}: {:?}", alone.faults());
            println!(
                "TRY {name} {factor}: steps {steps} beside {beside:.1} mm, {:.1} J, stopped {stopped}, dark {:.1} lift {lift:.2} tip {tip:.2}",
                alone.blow(),
                alone.crane.dark[1] / free.pull_in
            );
            let right =
                alone.faults().is_empty() && steps == 5 && sorted && stopped && beside < 10.0;
            right && alone.blow() > 0.95 * WEIGHT_MASS * G * FALL
        };
        let failed: usize = std::thread::scope(|scope| {
            let lanes: Vec<_> = (0..4)
                .map(|lane| {
                    let own = tries.iter().skip(lane).step_by(4);
                    scope.spawn(move || own.filter(|t| !work(t)).count())
                })
                .collect();
            lanes.into_iter().map(|lane| lane.join().unwrap()).sum()
        });
        assert_eq!(failed, 0);
    }

    #[test]
    fn without_the_current_everything_stays_still() {
        let mut alone = Alone::new(false, true).unwrap();
        let mut darkest = 1.0_f64;
        for _ in 0..(9.0 / DT) as usize {
            alone.advance().unwrap();
            darkest = darkest.min(alone.crane.seen);
        }
        assert!(darkest < FREE.dark && still(&alone));
        assert!(!alone.faults().is_empty());
    }

    #[test]
    fn with_a_free_light_beam_everything_stays_still() {
        assert!(still(&run(true, false, 5.0)));
    }
}
