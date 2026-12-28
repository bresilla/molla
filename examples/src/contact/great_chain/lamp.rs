//! Stage 26: a generator on the engine's shaft lights a lamp, a light sensor sees it, and the
//! current that it lets through pulls a bolt.

use super::{Loads, tried};
use crate::harness::outdoor;
use crate::harness::prelude::*;
use molla_core::{Pack, Unpack};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_solvers::coupling::body_state;
use std::f64::consts::{FRAC_2_PI, PI, TAU};

/// Magnet generator with a bridge of diodes: pole pairs, flux of the magnets (V s), inductance (H)
/// and resistance (ohm) of a phase, and the drop of two diodes (V).
const PAIRS: f64 = 7.0;
const FLUX: f64 = 0.0213;
const INDUCTANCE: f64 = 6.27e-3;
const RESISTANCE: f64 = 0.15;
const DIODES: f64 = 1.6;

/// Lamp of 12 V and 30 W: temperature (K), power (W) and resistance (ohm) of the filament at
/// that, its heat capacity (J/K), and the room (K).
const HOT: f64 = 2800.0;
const POWER: f64 = 30.0;
const FILAMENT: f64 = 4.8;
const HEAT: f64 = 2.0e-3;
const ROOM: f64 = 300.0;

/// Silicon cell: area (m^2), current for light (A/W), light of the room (W/m^2), and the current
/// from which it switches the coil on (A).
const CELL: f64 = 7.0e-6;
const YIELD: f64 = 0.5;
const DAYLIGHT: f64 = 1.0;
pub const THRESHOLD: f64 = 20.0e-6;
/// Current under which it lets the coil go again (A): lower, because the lamp gets dimmer as soon
/// as the coil takes its part.
pub const RELEASE: f64 = 10.0e-6;

/// Coil, 90 mm wide and 100 mm high: resistance (ohm), pull with the bolt all the way in for one
/// ampere (N), and the gap at which it is a quarter of that (m).
const COIL: f64 = 12.0;
const PULL: f64 = 54.0;
const REACH: f64 = 0.01;
/// Way of the bolt (m), its mass with an iron core of 28 mm (kg), and the spring that holds it out:
/// force beyond its weight (N), stiffness (N/m).
pub const STROKE: f64 = 0.016;
const BOLT_MASS: f64 = 0.25;
pub(super) const SPRING: [f64; 2] = [0.7, 10.0];
/// Friction of the bolt in its guide of bronze, and what the two ends of the guide bear together
/// for a push of one from the side: it acts 45 mm above a guide of 90 mm.
pub(super) const GUIDE: [f64; 2] = [0.1, 2.0];

/// Generator, lamp, sensor and bolt in the machine.
const GENERATOR: Vec3 = Vec3::new(8.56, 0.30, 1.0);
const LAMP: Vec3 = Vec3::new(8.84, 0.42, 1.0);
const SENSOR: Vec3 = Vec3::new(8.99, 0.42, 1.0);
const BOLT: Vec3 = Vec3::new(9.30, 0.39, 1.0);
/// Free end of the engine's shaft, and the bulb's radius.
const SHAFT: f64 = 8.2;
const GLASS: f64 = 0.045;
/// The bulb without and with current, and the light on its way to the sensor.
const DARK: Color32 = Color32::from_rgb(92, 98, 110);
const BULB: Color32 = Color32::from_rgb(255, 224, 40);
const LIGHT: Color32 = Color32::from_rgb(255, 240, 150);
const BOLT_HALF: Vec3 = Vec3::new(0.006, 0.03, 0.006);
/// Room around the bolt in the slot of the ramp, m.
const PLAY: f64 = 0.003;

/// Slot for the upright bolt in a plank `thick` m thick that falls by `slope` rad along +X: its
/// lower and upper end along the plank and its half width, seen from where the bolt's middle
/// passes the top face. The play is the same through the whole thickness.
pub fn slot(slope: f64, thick: f64) -> ([f64; 2], f64) {
    let half = BOLT_HALF.x + PLAY;
    let (sin, cos) = slope.sin_cos();
    (
        [-(half + thick * sin) / cos, half / cos],
        BOLT_HALF.z + PLAY,
    )
}

pub struct Lamp {
    at: Vec3,
    shaft: BodyHandle,
    pub bolt: BodyHandle,
    slide: JointHandle,
    pub temperature: f64,
    /// Voltage at the lamp (V), its power (W), current of the sensor and of the coil (A).
    pub voltage: f64,
    pub power: f64,
    pub seen: f64,
    pub coil: f64,
    /// Torque that the generator takes (N m), and pull on the bolt (N).
    pub torque: f64,
    pub pull: f64,
    /// Push on the bolt from the side in the last step, N.
    pub side: f64,
    /// Share of the lamp's light that reaches the sensor; less than one tries the reserve.
    pub part: f64,
    /// Share of the coil's pull; less than one tries the reserve.
    pub strength: f64,
    loads: Loads,
}

/// Direct current of the generator into a resistance, A: the phase current is a sine in step with
/// the voltage of the bridge, as for car alternators.
fn current(speed: f64, load: f64) -> f64 {
    let turning = PAIRS * speed.abs();
    let (diodes, resistance) = (tried("diodes", DIODES), tried("phase", RESISTANCE));
    let source = tried("magnets", FLUX) * turning;
    let reactance = turning * tried("inductance", INDUCTANCE);
    if source <= FRAC_2_PI * diodes {
        return 0.0;
    }
    let (mut low, mut high) = (0.0, 1.01 * source / reactance);
    for _ in 0..50 {
        let i = 0.5 * (low + high);
        let along = FRAC_2_PI * (3.0 / PI * i * load + diodes) + resistance * i;
        let across = reactance * i;
        if along.hypot(across) > source {
            high = i;
        } else {
            low = i;
        }
    }
    3.0 / PI * low
}

/// Resistance of the filament, ohm.
fn filament(temperature: f64) -> f64 {
    tried("filament", FILAMENT) * (temperature / HOT).powf(1.2)
}

/// Share of the light of a glowing body between 400 and 1000 nm, which silicon sees.
fn seen(temperature: f64) -> f64 {
    let below = |length: f64| {
        let x = 0.014388 / (length * temperature);
        let term = |n: f64| {
            (-n * x).exp()
                * (x.powi(3) / n + 3.0 * x * x / n.powi(2) + 6.0 * x / n.powi(3) + 6.0 / n.powi(4))
        };
        15.0 / PI.powi(4) * (1..12).map(|n| term(f64::from(n))).sum::<f64>()
    };
    below(1.0e-6) - below(4.0e-7)
}

/// The stage of the machine whose third row starts at `at`, on the engine's `shaft` along X.
pub fn add(world: &mut RigidWorld, at: Vec3, shaft: BodyHandle) -> Result<Lamp> {
    let pose = Transform::from_translation(at + BOLT);
    let mass = tried("bolt mass", BOLT_MASS);
    let inertia = rigid::box_inertia(mass, BOLT_HALF);
    let bolt = rigid::body(world, pose, mass, inertia)?;
    let shape = ColliderGeometry::Cuboid {
        half_extents: BOLT_HALF,
    };
    rigid::collider(world, bolt, shape, tried("bolt friction", 0.3), 0.0)?;
    let slide = rigid::joint(world, None, bolt, JointType::Prismatic, at + BOLT, Vec3::Y)?;
    world
        .scene
        .set_joint_limits(slide, JointAxis::LinX, Some([-STROKE, 0.0]))?;
    Ok(Lamp {
        at,
        shaft,
        bolt,
        slide,
        temperature: ROOM,
        voltage: 0.0,
        power: 0.0,
        seen: 0.0,
        coil: 0.0,
        torque: 0.0,
        pull: 0.0,
        side: 0.0,
        part: 1.0,
        strength: 1.0,
        loads: Loads::default(),
    })
}

impl Lamp {
    /// How far the bolt is pulled in, m.
    pub fn pulled(&self, world: &RigidWorld) -> Result<f64> {
        Ok(self.at.y + BOLT.y - world.scene.body_pose(self.bolt)?.position.y)
    }

    /// Current of the sensor, A. A body between it and the lamp keeps the light off.
    fn look(&self, world: &RigidWorld) -> Result<f64> {
        let (from, to) = (self.at + SENSOR, self.at + LAMP);
        let way = to - from;
        let far = way.length();
        let clear = world.cast_ray(from, way / far, far)?.is_none();
        let light = if clear {
            self.part * self.power * seen(self.temperature) / (4.0 * PI * far * far)
        } else {
            0.0
        };
        let around = tried("daylight", DAYLIGHT);
        Ok(tried("cell", CELL) * YIELD * (light + around))
    }

    pub fn load(&mut self, world: &mut RigidWorld, h: f64) -> Result<()> {
        const PARTS: usize = 8;
        let speed = body_state(world, self.shaft)?.angular_velocity.x;
        self.seen = self.look(world)?;
        let limit = if self.coil > 0.0 {
            tried("release", RELEASE)
        } else {
            tried("threshold", THRESHOLD)
        };
        let on = self.seen > limit;
        let (coil, rated) = (tried("coil", COIL), tried("lamp power", POWER));
        let (diodes, resistance) = (tried("diodes", DIODES), tried("phase", RESISTANCE));
        let part = h / PARTS as f64;
        let (mut taken, mut lit) = (0.0, 0.0);
        for _ in 0..PARTS {
            let lamp = filament(self.temperature);
            let load = if on {
                lamp * coil / (lamp + coil)
            } else {
                lamp
            };
            let direct = current(speed, load);
            self.voltage = direct * load;
            let heat = self.voltage * self.voltage / lamp;
            let glow = |t: f64| rated * (t / HOT).powi(4);
            let gain = heat - glow(self.temperature) + glow(ROOM);
            let heated = part * gain / tried("filament heat", HEAT);
            self.temperature = (self.temperature + heated).max(ROOM);
            let phase = PI / 3.0 * direct;
            let turned = direct * (self.voltage + diodes) + 1.5 * resistance * phase * phase;
            taken += turned / PARTS as f64;
            lit += glow(self.temperature) / PARTS as f64;
        }
        self.power = lit;
        self.coil = if on { self.voltage / coil } else { 0.0 };
        self.torque = if speed.abs() > 1.0 {
            taken / speed
        } else {
            0.0
        };
        self.loads
            .put(world, self.shaft, Vec3::ZERO, -Vec3::X * self.torque)?;

        let way = self.pulled(world)?;
        let gap = (STROKE - way).max(0.0);
        let most = self.strength * tried("pull", PULL);
        self.pull = most * (self.coil * REACH / (REACH + gap)).powi(2);
        let back = tried("bolt spring", SPRING[0] + SPRING[1] * way);
        // The guide holds back with its friction, whichever way the bolt goes.
        let motor = JointMotor {
            mode: JointTargetMode::Velocity,
            damping: 2000.0,
            max_force: tried("guide friction", GUIDE[0]) * GUIDE[1] * self.side,
            ..Default::default()
        };
        world
            .scene
            .set_joint_motor(self.slide, JointAxis::LinX, motor)?;
        let own = tried("bolt mass", BOLT_MASS) * 9.81;
        self.loads.put(
            world,
            self.bolt,
            Vec3::Y * (back + own - self.pull),
            Vec3::ZERO,
        )
    }

    pub fn unload(&mut self, world: &mut RigidWorld) -> Result<()> {
        let pairs = world.contact_pairs();
        let on_bolt = pairs.iter().filter(|p| p.bodies.contains(&Some(self.bolt)));
        self.side = on_bolt
            .flat_map(|p| &p.points)
            .map(|p| p.normal_force)
            .sum();
        self.loads.take_off(world)
    }

    /// Everything the steps have changed apart from the bodies, between two steps.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        pack.reals(&[self.temperature, self.voltage, self.power, self.seen]);
        pack.reals(&[self.coil, self.torque, self.pull, self.side]);
        pack.finish()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut from = Unpack::new(saved);
        [self.temperature, self.voltage, self.power, self.seen] = from.reals()?;
        [self.coil, self.torque, self.pull, self.side] = from.reals()?;
        Ok(from.end()?)
    }

    /// The bolt no longer holds the car.
    pub fn set_off(&self, world: &RigidWorld) -> bool {
        self.pulled(world).is_ok_and(|way| way > 0.015)
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let at = self.at;
        let post = |canvas: &mut Canvas, top: Vec3| {
            canvas.cylinder((at + top).with_y(at.y), at + top, 0.008, palette::STEEL);
        };
        let wire = |canvas: &mut Canvas, points: &[Vec3], thick: f64, live: Option<Color32>| {
            for w in points.windows(2) {
                let colour = live.unwrap_or(palette::GRAPHITE);
                canvas.capsule(at + w[0], at + w[1], thick, colour);
            }
        };
        let turn = world.scene.body_pose(self.shaft);
        self.draw_generator(canvas, turn.map_or(Quat::IDENTITY, |p| p.rotation));
        post(canvas, GENERATOR - Vec3::Y * 0.09);

        let socket = LAMP - Vec3::Y * (GLASS + 0.015);
        post(canvas, socket);
        let neck = Vec3::Y * 0.022;
        canvas.cylinder(at + socket, at + socket + neck, 0.022, palette::GRAPHITE);
        self.draw_light(world, canvas);
        post(canvas, SENSOR - Vec3::Y * 0.025);
        let eye = Transform::from_translation(at + SENSOR + Vec3::X * 0.012);
        canvas.cuboid(eye, Vec3::new(0.01, 0.028, 0.028), palette::TEAL);

        // The supply runs behind lamp and sensor to the coil's switch; the sensor works that
        // switch over a thin wire of its own.
        let low = 0.006;
        let coil = BOLT - Vec3::Y * 0.09;
        let powered = (self.voltage > 1.0).then_some(palette::LIME);
        let on = self.coil > 0.0;
        let from = GENERATOR - Vec3::Y * 0.09;
        let foot = [from, socket, coil].map(|p| p.with_y(low));
        let back = Vec3::Z * -0.12;
        wire(canvas, &[from, foot[0], foot[1], socket], 0.005, powered);
        let behind = [foot[1], foot[1] + back, foot[2] + back, foot[2]];
        wire(canvas, &behind, 0.005, powered);
        let seen = on.then_some(palette::TEAL);
        let eye = SENSOR + Vec3::X * 0.012;
        // Past the post that carries the upper end of the ramp.
        let front = Vec3::Z * 0.04;
        let ends = [eye.with_y(low), foot[2]];
        let path = [eye, ends[0], ends[0] + front, ends[1] + front, ends[1]];
        wire(canvas, &path, 0.0025, seen);
        wire(canvas, &[foot[2], coil], 0.005, on.then_some(palette::LIME));
        let switch = Transform::from_translation(at + coil.with_y(0.015));
        canvas.cuboid(switch, Vec3::new(0.022, 0.015, 0.022), palette::GRAPHITE);

        let half = Vec3::Y * 0.05;
        canvas.cylinder(at + coil - half, at + coil + half, 0.045, palette::VIOLET);
        let bolt = world.scene.body_pose(self.bolt);
        canvas.cuboid(
            bolt.unwrap_or(Transform::IDENTITY),
            BOLT_HALF,
            palette::CORAL,
        );
    }

    /// Open generator: twelve coils stand around the wheel of magnets on the engine's shaft.
    fn draw_generator(&self, canvas: &mut Canvas, turn: Quat) {
        const COILS: usize = 12;
        let middle = self.at + GENERATOR;
        let end = Vec3::X * (SHAFT - GENERATOR.x);
        canvas.cylinder(middle + end, middle + Vec3::X * 0.05, 0.014, palette::STEEL);
        let key = Transform::new(middle + 0.6 * end + turn * (Vec3::Y * 0.015), turn);
        canvas.cuboid(key, Vec3::new(0.08, 0.006, 0.006), palette::CORAL);
        let rim = |k: f64, r: f64| Vec3::new(0.0, r * k.cos(), r * k.sin());
        for side in [-1.0, 1.0] {
            let plate = [0.045, 0.057].map(|x| middle + Vec3::X * (side * x));
            canvas.cylinder(plate[0], plate[1], 0.092, palette::VIOLET);
        }
        for k in 0..COILS {
            let angle = TAU * k as f64 / COILS as f64;
            let place = middle + rim(angle, 0.075);
            let pose = Transform::new(place, Quat::from_rotation_x(angle));
            canvas.cuboid(pose, Vec3::new(0.03, 0.012, 0.012), palette::AMBER);
        }
        let magnets = 2 * PAIRS as usize;
        for k in 0..magnets {
            let angle = TAU * k as f64 / magnets as f64;
            let pose = Transform::new(
                middle + turn * rim(angle, 0.048),
                turn * Quat::from_rotation_x(angle),
            );
            let colour = [palette::CORAL, palette::IVORY][k % 2];
            canvas.cuboid(pose, Vec3::new(0.03, 0.007, 0.009), colour);
        }
    }

    /// Bulb, its light on the floor and the light that reaches the sensor.
    fn draw_light(&self, world: &RigidWorld, canvas: &mut Canvas) {
        const RINGS: usize = 60;
        const SIDES: usize = 40;
        const WIDE: f64 = 0.7;
        const WARM: Color32 = Color32::from_rgb(255, 230, 186);
        let lamp = self.at + LAMP;
        let glow = ((self.temperature - 800.0) / 1400.0).clamp(0.0, 1.0);
        canvas.dot(lamp, GLASS, palette::mix(DARK, BULB, glow));
        if glow < 0.05 {
            return;
        }
        canvas.glow(128);

        // Light of a small lamp on a level floor, less what is left at the edge of the picture.
        let light = |r: f64| (1.0 + (r / LAMP.y).powi(2)).powf(-1.5);
        let shown = |r: f64| 0.6 * glow * (light(r) - light(WIDE)) / (1.0 - light(WIDE));
        let floor = |r: f64, k: usize| {
            let angle = TAU * k as f64 / SIDES as f64;
            Vec3::new(
                lamp.x + r * angle.cos(),
                self.at.y + 0.001,
                lamp.z + r * angle.sin(),
            )
        };
        for i in 0..RINGS {
            let [near, far] = [i, i + 1].map(|i| WIDE * i as f64 / RINGS as f64);
            let colour = palette::mix(outdoor::TILE, WARM, shown(0.5 * (near + far)));
            for k in 0..SIDES {
                let [a, b] = [floor(near, k), floor(far, k)];
                let [c, d] = [floor(far, k + 1), floor(near, k + 1)];
                outdoor::slab(canvas, [a, b, c], colour);
                if i > 0 {
                    outdoor::slab(canvas, [a, c, d], colour);
                }
            }
        }

        // Rays from the bulb to the sensor, each as far as nothing stands in its way.
        let eye = self.at + SENSOR;
        for (share, count) in [(0.0, 1), (0.5, 6), (1.0, 12)] {
            for k in 0..count {
                let angle = TAU * k as f64 / count as f64;
                let round = Vec3::new(0.0, angle.cos(), angle.sin()) * share;
                let from = lamp + round * (0.9 * GLASS) + Vec3::X * (0.5 * GLASS);
                let way = eye + round * 0.02 - from;
                let far = way.length();
                let hit = world.cast_ray(from, way / far, far).ok().flatten();
                let long = hit.map_or(far, |hit| hit.distance);
                canvas.beam(from, from + way / far * long, 0.0012, LIGHT);
            }
        }
        // Short rays all around show that the bulb shines.
        for k in 0..12 {
            let angle = TAU * (f64::from(k) + 0.5) / 12.0;
            let way = Vec3::new(angle.cos(), angle.sin(), 0.0);
            let ends = [1.25, 1.25 + 0.6 * glow].map(|r| lamp + way * (r * GLASS));
            canvas.beam(ends[0], ends[1], 0.003, BULB);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::vary;
    use super::*;
    use molla_solvers::coupling::add_wrench;

    const H: f64 = 1.0 / 300.0;
    /// Friction of car and guide on the bolt: 2.29 N from the side, 0.69 N from the car, 0.46 N from
    /// the guide.
    const CAR: f64 = 1.15;

    struct Run {
        lamp: Lamp,
        pulled: f64,
        speed: f64,
        /// How often the coil was switched, and least pull over what holds the bolt at its start.
        switched: usize,
        reserve: f64,
        most: f64,
    }

    /// Torque that the idling engine of stage 25 has to spare, N m, from its own runs.
    fn spare(speed: f64) -> f64 {
        const RUNS: [[f64; 2]; 6] = [
            [60.0, 10.96],
            [70.0, 6.94],
            [80.0, 3.70],
            [89.0, 1.42],
            [100.0, -0.77],
            [120.0, -3.55],
        ];
        let below = RUNS.windows(2).find(|w| speed < w[1][0]);
        below.map_or(-3.55, |w| {
            let along = ((speed - w[0][0]) / (w[1][0] - w[0][0])).max(0.0);
            w[0][1] + along * (w[1][1] - w[0][1])
        })
    }

    /// How the engine comes up: seconds at 25 rad/s on its starter, torque of the race, N m, its
    /// top speed, rad/s, and the speed it idles at over the planned one.
    type Start = [f64; 4];
    const PLAN: Start = [0.0, 11.0, 210.0, 1.0];

    fn run(turns: bool, covered: bool, part: f64, against: f64) -> Run {
        run_from(PLAN, turns, covered, part, against)
    }

    /// A shaft with the inertia of the engine, which races to 210 rad/s at its start and then
    /// idles. `against` holds the bolt back until it has moved 15 mm, as the car on the ramp does.
    fn run_from(start: Start, turns: bool, covered: bool, part: f64, against: f64) -> Run {
        let [crank, torque, top, idle] = start;
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let at = Vec3::new(8.2, 0.3, 1.0);
        let pose = Transform::from_translation(at);
        let shaft = rigid::body(&mut world, pose, 5.0, Vec3::splat(0.026)).unwrap();
        rigid::joint(&mut world, None, shaft, JointType::Revolute, at, Vec3::X).unwrap();
        let mut lamp = add(&mut world, Vec3::ZERO, shaft).unwrap();
        lamp.part = part;
        if covered {
            let middle = LAMP.midpoint(SENSOR);
            let plate = rigid::fixed(&mut world, Transform::from_translation(middle)).unwrap();
            let half_extents = Vec3::new(0.003, 0.05, 0.05);
            let shape = ColliderGeometry::Cuboid { half_extents };
            rigid::collider(&mut world, plate, shape, 0.3, 0.0).unwrap();
        }
        let (mut switched, mut on, mut raced) = (0, false, false);
        let (mut reserve, mut most): (f64, f64) = (f64::INFINITY, 0.0);
        for i in 0..2400 {
            let speed = body_state(&world, shaft).unwrap().angular_velocity.x;
            raced |= speed > top;
            let starter = f64::from(i) * H < crank;
            let drive = match (turns, raced) {
                (false, _) => 0.0,
                (true, false) if starter => (25.0 - speed).clamp(0.0, 10.0),
                (true, false) => torque,
                (true, true) => spare(speed / (idle * tried("engine speed", 1.0))),
            };
            lamp.load(&mut world, H).unwrap();
            let way = lamp.pulled(&world).unwrap();
            let car = if lamp.coil > 0.0 && way < 0.015 {
                against
            } else {
                0.0
            };
            if (lamp.coil > 0.0) != on {
                on = !on;
                switched += 1;
            }
            if on && way < 1e-3 {
                let spring = tried("bolt spring", SPRING[0]);
                reserve = reserve.min(lamp.pull / (spring + against));
            }
            most = most.max(lamp.torque);
            add_wrench(&mut world, shaft, Vec3::ZERO, Vec3::X * drive).unwrap();
            add_wrench(&mut world, lamp.bolt, Vec3::Y * car, Vec3::ZERO).unwrap();
            world.step(H).unwrap();
            add_wrench(&mut world, lamp.bolt, -Vec3::Y * car, Vec3::ZERO).unwrap();
            add_wrench(&mut world, shaft, Vec3::ZERO, -Vec3::X * drive).unwrap();
            lamp.unload(&mut world).unwrap();
            if i % 60 == 0 {
                println!(
                    "t {:.1} shaft {speed:5.1} rad/s {:.2} N m, lamp {:.1} V {:.1} W {:.0} K, sensor {:.0} uA, pull {:.2} N, bolt {:.1} mm",
                    f64::from(i) * H,
                    lamp.torque,
                    lamp.voltage,
                    lamp.power,
                    lamp.temperature,
                    1e6 * lamp.seen,
                    lamp.pull,
                    1e3 * way
                );
            }
        }
        Run {
            pulled: lamp.pulled(&world).unwrap(),
            speed: body_state(&world, shaft).unwrap().angular_velocity.x,
            lamp,
            switched,
            reserve,
            most,
        }
    }

    /// Current of the sensor at the end if the coil stayed off, A. A hundredth of the light never
    /// switches it; the light of the room is not divided.
    fn without_coil(start: Start) -> f64 {
        const LITTLE: f64 = 0.01;
        let faint = run_from(start, true, false, LITTLE, CAR);
        let room = run_from(start, true, true, 1.0, CAR).lamp.seen;
        assert_eq!(faint.switched, 0);
        room + (faint.lamp.seen - room) / LITTLE
    }

    #[test]
    fn the_shaft_lights_the_lamp_and_the_light_pulls_the_bolt() {
        // Then with two thirds of the light and one and a half times the load.
        for (part, against) in [(1.0, CAR), (1.0 / 1.5, 1.5 * CAR)] {
            let found = run(true, false, part, against);
            // What is left with the coil on, over what lets it go.
            let light = found.lamp.seen / RELEASE;
            println!(
                "{part:.2} of the light: {:.1} rad/s, light {light:.2} and pull {:.2} times what is needed, switched {} times, at most {:.2} N m",
                found.speed, found.reserve, found.switched, found.most
            );
            assert!(found.pulled > 0.015, "{}", found.pulled);
            assert_eq!(found.switched, 1);
            // An own number: under 1 N m was promised, and the engine has 1.42 to spare at 89 rad/s.
            assert!(found.most < 0.6);
            assert!(found.speed > 80.0, "{}", found.speed);
            if part == 1.0 {
                let first = without_coil(PLAN) / THRESHOLD;
                println!("light before switching {first:.2} times the threshold");
                assert!(first > 1.5, "{first}");
                assert!(light > 1.5 && found.reserve > 1.5);
            }
        }
    }

    #[test]
    fn three_starts_all_pull_the_bolt() {
        // Scatter of the engine assumed, not measured: 10 % of torque, top and idle speed, and a
        // third of a second or a whole one on the starter.
        let weak = [1.0, 9.9, 189.0, 0.9];
        let strong = [0.33, 12.1, 231.0, 1.1];
        let mut worked = 0;
        for (name, start) in [("plan", PLAN), ("weak", weak), ("strong", strong)] {
            let r = run_from(start, true, false, 1.0, CAR);
            let light = r.lamp.seen / RELEASE;
            let first = without_coil(start) / THRESHOLD;
            println!(
                "START {name}: pulled {:.1} mm, light {first:.2} before and {light:.2} after switching, pull {:.2}, switched {}, {:.2} N m, {:.1} rad/s",
                1e3 * r.pulled,
                r.reserve,
                r.switched,
                r.most,
                r.speed
            );
            let kept = first > 1.5 && light > 1.5 && r.reserve > 1.5 && r.most < 0.6;
            worked += usize::from(r.pulled > 0.015 && r.switched == 1 && kept);
        }
        assert_eq!(worked, 3);
    }

    #[test]
    #[ignore = "takes a while; every free value 0.8 and 1.25 times as large"]
    fn free_values_of_lamp_and_bolt() {
        let names = [
            "magnets",
            "inductance",
            "phase",
            "diodes",
            "engine speed",
            "lamp power",
            "filament",
            "filament heat",
            "cell",
            "daylight",
            "threshold",
            "release",
            "coil",
            "pull",
            "bolt spring",
            "bolt mass",
            "car push",
        ];
        let found = vary(&names, || {
            let load = tried("car push", CAR);
            let lit = run(true, false, 1.0, load);
            let light = lit.lamp.seen / tried("release", RELEASE);
            // Without light the sensor has to stay below what lets the coil go.
            let dark = run(true, true, 1.0, load);
            let quiet = tried("release", RELEASE) / dark.lamp.seen;
            // And with the light divided by 1.25 all of it has to work as well.
            let dim = run(true, false, 1.0 / 1.25, load);
            let dim = dim.pulled > 0.015 && dim.switched == 1;
            let first = without_coil(PLAN) / tried("threshold", THRESHOLD);
            (lit, [first, light], dark, quiet, dim)
        });
        let mut failed = Vec::new();
        for (name, times, (lit, [first, light], dark, quiet, dim)) in &found {
            println!(
                "TABLE {name} x{times}: pulled {:.1} mm, light {first:.2} before and {light:.2} after switching, pull {:.2}, {:.2} N m, switched {}, {:.1} rad/s; covered: bolt {:.1} mm, {quiet:.1}; less light: {dim}",
                1e3 * lit.pulled,
                lit.reserve,
                lit.most,
                lit.switched,
                lit.speed,
                1e3 * dark.pulled
            );
            let once = lit.switched == 1 && dark.switched == 0;
            let works = lit.pulled > 0.015 && once && dark.pulled.abs() < 1e-4;
            // A quarter has to be left on top of the change.
            let kept = *dim
                && *first > 1.25
                && *light > 1.25
                && lit.reserve > 1.25
                && lit.most < 0.6
                && *quiet > 1.25;
            if !(works && kept) {
                println!("TABLE   below the reserve, still works: {works}");
                failed.push((name, times));
            }
        }
        assert!(failed.is_empty(), "{failed:?}");
    }

    #[test]
    fn the_coil_lets_go_when_the_light_goes_out() {
        // Also with more and with less light in the room.
        let found = vary(&["daylight"], || {
            let mut world = RigidWorld::new().unwrap();
            world.solver.substeps = 4;
            let at = Vec3::new(8.2, 0.3, 1.0);
            let pose = Transform::from_translation(at);
            let shaft = rigid::body(&mut world, pose, 5.0, Vec3::splat(0.026)).unwrap();
            rigid::joint(&mut world, None, shaft, JointType::Revolute, at, Vec3::X).unwrap();
            let mut lamp = add(&mut world, Vec3::ZERO, shaft).unwrap();
            let mut pulled = [0.0; 2];
            let mut switched = [0; 2];
            for i in 0..900 {
                // The shaft turns on, but from two seconds on no light of the lamp arrives.
                lamp.part = if i < 600 { 1.0 } else { 0.0 };
                let speed = body_state(&world, shaft).unwrap().angular_velocity.x;
                let drive = Vec3::X * (95.0 - speed).clamp(0.0, 10.0);
                let on = lamp.coil > 0.0;
                lamp.load(&mut world, H).unwrap();
                switched[usize::from(i >= 600)] += usize::from((lamp.coil > 0.0) != on);
                add_wrench(&mut world, shaft, Vec3::ZERO, drive).unwrap();
                world.step(H).unwrap();
                add_wrench(&mut world, shaft, Vec3::ZERO, -drive).unwrap();
                lamp.unload(&mut world).unwrap();
                let out = usize::from(i >= 600);
                pulled[out] = lamp.pulled(&world).unwrap();
            }
            (pulled, switched, lamp.seen, lamp.coil)
        });
        for (name, times, (pulled, switched, seen, coil)) in found {
            println!(
                "TABLE light out, {name} x{times}: bolt {:.1} then {:.2} mm, sensor {:.1} uA",
                1e3 * pulled[0],
                1e3 * pulled[1],
                1e6 * seen
            );
            assert!(pulled[0] > 0.015 && pulled[1] < 1e-3 && coil == 0.0);
            assert_eq!(switched, [1, 1]);
            assert!(seen < RELEASE / 1.5);
        }
    }

    #[test]
    fn a_covered_lamp_or_a_shaft_at_rest_leaves_the_bolt() {
        for (turns, covered) in [(true, true), (false, false)] {
            let found = run(turns, covered, 1.0, CAR);
            assert!(found.pulled.abs() < 1e-4, "{}", found.pulled);
            assert!(found.lamp.seen < THRESHOLD && found.lamp.coil == 0.0);
            assert_eq!(found.switched, 0);
            assert_eq!(found.lamp.power > 25.0, turns);
        }
    }

    #[test]
    fn lamp_and_generator_are_those_of_a_second_program() {
        // chain/lamp.py: speed, voltage and power of the lamp.
        for [speed, voltage, power] in [[80.0, 10.7, 25.2], [95.0, 12.0, 29.9], [220.0, 16.9, 50.9]]
        {
            let mut hot = HOT;
            for _ in 0..200_000 {
                let lamp = filament(hot);
                let volts = current(speed, lamp) * lamp;
                hot += 1e-5 * (volts * volts / lamp - POWER * (hot / HOT).powi(4)) / HEAT;
            }
            let volts = current(speed, filament(hot)) * filament(hot);
            let watts = volts * volts / filament(hot);
            println!("{speed} rad/s: {volts:.2} V, {watts:.1} W");
            assert!((volts / voltage - 1.0).abs() < 0.05 && (watts / power - 1.0).abs() < 0.05);
        }
    }
}
