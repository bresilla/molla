//! End of the chain: the water wheel turns a gear whose finger throws a switch; battery and motor
//! then hoist the flag until it lifts the arm of a second switch.

use super::banner::{self, Solid};
use super::scenery;
use crate::harness::prelude::*;
use crate::joints::gears::{self, Spur};
use molla_electric::{
    Battery, Cell, DriveState, ElectricDrive, FluxMap, Inverter, Iron, Motor, MotorHeat,
};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{ColliderDesc, ColliderHandle};
use molla_solvers::coupling::{add_wrench, body_state};
use std::f64::consts::{FRAC_PI_2, PI};

const CUT: Spur = Spur {
    module: 0.01,
    pressure: 20.0 * PI / 180.0,
    slack: 0.0003,
    face: 0.012,
    steps: [7, 3],
};
const TEETH: [usize; 2] = [14, 42];
/// Collision group of the teeth.
const MESH: u32 = 1 << 4;
/// Middle of gears and switch across the machine: behind the pane of the basin.
const BEHIND: f64 = -0.17;
/// Reach of the finger from the gear's axis, where it starts around it, and its radius.
const FINGER: f64 = 0.28;
const FINGER_AT: f64 = 3.4;
const FINGER_RADIUS: f64 = 0.01;

/// Finger and first switch lie this far behind the gears and pass the end of the wheel's shaft.
const PAST: f64 = 0.032;

/// First switch: hinge seen from the gear, length of its arm and how far it leans left at the start.
const HINGE: [f64; 2] = [0.03, -0.47];
const ARM: f64 = 0.235;
const LEAN: f64 = 0.25;
const ARM_THIN: f64 = 0.008;
const ARM_MASS: f64 = 0.06;
/// Angle from the vertical at which the arm lies on its contact.
const CLOSED: f64 = 1.25;

/// Drum on top of the pole.
const DRUM: Vec3 = Vec3::new(1.95, 2.05, 0.0);
const DRUM_RADIUS: f64 = 0.05;
const POLE: f64 = 0.018;
/// Half extents of the bar the banner hangs on and of its counterweight, how far the bar lies in
/// front of the pole so that the banner can swing without touching it, and the heights of the two
/// at the start.
const BAR: Vec3 = Vec3::new(0.23, 0.012, 0.012);
const COUNTER: Vec3 = Vec3::new(0.015, 0.09, 0.015);
const FRONT: f64 = 0.24;
const LOW: f64 = banner::folded_height();
const HIGH: f64 = 1.80;
/// Mass of bar and banner together, and of the counterweight.
const LOAD: f64 = 0.17 + banner::MASS;
/// Spring and damper of a rope (N/m, N s/m).
const ROPE: [f64; 2] = [2500.0, 6.0];
/// Dry friction of drum and gearbox (N m).
const FRICTION: f64 = 0.08;
/// Turns of the motor for one of the drum, and the share of its torque it is asked for.
const GEARBOX: f64 = 20.0;
const PEDAL: f64 = 0.5;

/// Second switch: hinge right of the pole, and length of its arm towards the flag.
const STOP_HINGE: Vec3 = Vec3::new(2.34, 1.74, FRONT);
const STOP_ARM: f64 = 0.27;

pub struct Finish {
    pub gear: BodyHandle,
    pub arm: BodyHandle,
    pub stop: BodyHandle,
    pub drum: BodyHandle,
    pub batten: BodyHandle,
    pub counter: BodyHandle,
    /// Colliders that close the circuit where they touch: arm and contact of both switches.
    switches: [[ColliderHandle; 2]; 2],
    pub closed: [bool; 2],
    drive: ElectricDrive,
    pub power: DriveState,
    drum_turn: f64,
    axle: Vec3,
    /// Loads on the bodies during the running step.
    loads: Vec<(BodyHandle, Vec3, Vec3)>,
}

/// Small motor for about 15 V: 4 pole pairs, 10 mVs of magnet flux and at most 2 A.
fn motor() -> Motor {
    Motor {
        pairs: 4,
        flux: FluxMap {
            magnets: 0.01,
            inductance: [1.0e-3, 1.0e-3],
            scale: 0.02,
            saturation: 0.0,
            cross: 0.0,
        },
        resistance: 0.4,
        reference: 293.15,
        iron: Iron {
            hysteresis: 1.0,
            eddy: 0.005,
        },
        drag: 0.002,
        inertia: 2.0e-6,
        heat: MotorHeat {
            capacity: [20.0, 60.0],
            flow: [0.5, 0.3],
        },
        most: 2.0,
        fastest: 130.0,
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

/// Hinge about Z that turns through `range`. The range reaches past the contact of a switch, so
/// that its arm rests on the contact and not on the hinge.
fn hinge(world: &mut RigidWorld, body: BodyHandle, at: Vec3, range: [f64; 2]) -> Result<()> {
    let joint = rigid::joint(world, None, body, JointType::Revolute, at, Vec3::Z)?;
    world
        .scene
        .set_joint_limits(joint, JointAxis::AngX, Some(range))?;
    Ok(())
}

fn block(
    world: &mut RigidWorld,
    body: BodyHandle,
    at: Vec3,
    half_extents: Vec3,
) -> Result<ColliderHandle> {
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents });
    desc.parent = Some(body);
    desc.pose = Transform::from_translation(at);
    desc.friction = 0.2;
    Ok(world.scene.insert_collider(desc)?)
}

fn gear_middle(axle: Vec3) -> Vec3 {
    let apart = CUT.pitch(TEETH[0]) + CUT.pitch(TEETH[1]);
    Vec3::new(axle.x + apart, axle.y, BEHIND)
}

fn arm_foot(axle: Vec3) -> Vec3 {
    gear_middle(axle) + Vec3::new(HINGE[0], HINGE[1], -PAST)
}

/// Contact the arm of the first switch falls on: pose and half extents.
fn contact(axle: Vec3) -> (Transform, Vec3) {
    let turn = Quat::from_rotation_z(-CLOSED);
    let half = Vec3::new(0.012, 0.02, 0.02);
    let at = arm_foot(axle) + turn * Vec3::new(ARM_THIN + half.x, 0.8 * ARM, 0.0);
    (Transform::new(at, turn), half)
}

/// Contact under the arm of the second switch.
fn rest() -> (Transform, Vec3) {
    let half = Vec3::new(0.015, 0.015, 0.02);
    let at = STOP_HINGE + Vec3::new(-0.25 * STOP_ARM, -ARM_THIN - half.y, 0.0);
    (Transform::from_translation(at), half)
}

/// Pole, drum, the second switch's holder, battery, motor and wires: what stands near the banner.
pub fn standing_solids(axle: Vec3) -> Vec<Solid> {
    let rod = |a, b, radius| Solid::Rod {
        ends: [a, b],
        radius,
    };
    let (pose, half) = rest();
    let hinge = STOP_HINGE.with_z(-0.03);
    let mut solids = vec![
        rod(DRUM.with_y(0.0), DRUM.with_z(-0.03), POLE),
        rod(STOP_HINGE, hinge, 0.008),
        rod(hinge, hinge.with_x(DRUM.x), 0.008),
        rod(DRUM, DRUM.with_z(FRONT), DRUM_RADIUS),
        Solid::Block { pose, half },
    ];
    let contacts = [contact(axle).0.position, pose.position];
    solids.extend(scenery::circuit_solids(contacts, DRUM));
    solids
}

/// Middle of the bar at the start.
pub fn bar_start() -> Vec3 {
    Vec3::new(DRUM.x + DRUM_RADIUS, LOW, DRUM.z + FRONT)
}

/// Teeth of the pinion on the wheel's own body, seen from its middle.
fn pinion(axle: Vec3) -> Vec<Vec<Vec3>> {
    let phase = gears::phase(TEETH[0], Vec3::Z, Vec3::X, false);
    CUT.prisms(TEETH[0], phase, BEHIND - axle.z, false)
}

fn wheel_teeth() -> Vec<Vec<Vec3>> {
    let phase = gears::phase(TEETH[1], Vec3::Z, -Vec3::X, true);
    CUT.prisms(TEETH[1], phase, 0.0, false)
}

fn finger() -> [Vec3; 2] {
    let way = Vec3::new(FINGER_AT.cos(), FINGER_AT.sin(), 0.0);
    [0.15, FINGER - FINGER_RADIUS].map(|r| way * r - Vec3::Z * PAST)
}

/// The end of the chain behind the water `wheel` on `axle`; without `reach` its gear has no finger.
pub fn add(world: &mut RigidWorld, wheel: BodyHandle, axle: Vec3, reach: bool) -> Result<Finish> {
    gears::teeth(world, wheel, &pinion(axle), MESH)?;
    let middle = gear_middle(axle);
    let (mass, inertia) = gears::disc(CUT.pitch(TEETH[1]), 2.0 * CUT.face);
    let gear = rigid::body(world, Transform::from_translation(middle), mass, inertia)?;
    rigid::joint(world, None, gear, JointType::Revolute, middle, Vec3::Z)?;
    gears::teeth(world, gear, &wheel_teeth(), MESH)?;
    if reach {
        let [a, b] = finger();
        let mut desc = ColliderDesc::new(ColliderGeometry::Capsule {
            radius: FINGER_RADIUS,
            half_height: 0.5 * (b - a).length(),
        });
        desc.parent = Some(gear);
        desc.memberships = !MESH;
        desc.pose = Transform::new(0.5 * (a + b), Quat::from_rotation_z(FINGER_AT - FRAC_PI_2));
        desc.friction = 0.2;
        world.scene.insert_collider(desc)?;
    }

    let foot = arm_foot(axle);
    let lean = Quat::from_rotation_z(LEAN);
    let half = Vec3::new(ARM_THIN, 0.5 * ARM, 0.012);
    let pose = Transform::new(foot + lean * (Vec3::Y * half.y), lean);
    let arm = rigid::body(world, pose, ARM_MASS, rigid::box_inertia(ARM_MASS, half))?;
    hinge(world, arm, foot, [-(LEAN + CLOSED + 0.1), 0.0])?;
    let arm_side = block(world, arm, Vec3::ZERO, half)?;
    let (pose, size) = contact(axle);
    let post = rigid::fixed(world, pose)?;
    let contact_side = block(world, post, Vec3::ZERO, size)?;

    let half = Vec3::new(0.5 * STOP_ARM, ARM_THIN, 0.012);
    let at = STOP_HINGE - Vec3::X * half.x;
    let mass = 0.03;
    let stop = rigid::body(
        world,
        Transform::from_translation(at),
        mass,
        rigid::box_inertia(mass, half),
    )?;
    hinge(world, stop, STOP_HINGE, [-0.8, 0.1])?;
    let stop_side = block(world, stop, Vec3::ZERO, half)?;
    let (pose, size) = rest();
    let post = rigid::fixed(world, pose)?;
    let rest_side = block(world, post, Vec3::ZERO, size)?;

    let motor = motor();
    let turning = 2.0e-4 + GEARBOX * GEARBOX * motor.inertia;
    let drum = rigid::body(
        world,
        Transform::from_translation(DRUM),
        0.2,
        Vec3::new(turning, turning, turning),
    )?;
    let axis = rigid::joint(world, None, drum, JointType::Revolute, DRUM, Vec3::Z)?;
    let friction = JointMotor {
        mode: JointTargetMode::Velocity,
        damping: 20.0,
        max_force: FRICTION,
        ..Default::default()
    };
    world
        .scene
        .set_joint_motor(axis, JointAxis::AngX, friction)?;
    let mut lift = |at: Vec3, half: Vec3, range: [f64; 2]| -> Result<BodyHandle> {
        let inertia = rigid::box_inertia(LOAD, half);
        let body = rigid::body(world, Transform::from_translation(at), LOAD, inertia)?;
        let slide = rigid::joint(world, None, body, JointType::Prismatic, at, Vec3::Y)?;
        world
            .scene
            .set_joint_limits(slide, JointAxis::LinX, Some(range))?;
        block(world, body, Vec3::ZERO, half)?;
        Ok(body)
    };
    let batten = lift(bar_start(), BAR, [0.0, HIGH - LOW])?;
    let at = Vec3::new(DRUM.x - DRUM_RADIUS, HIGH, DRUM.z);
    let counter = lift(at, COUNTER, [LOW - HIGH, 0.0])?;
    let battery = Battery::new(Cell::energy_21700(), 4, 1);
    let drive = ElectricDrive::new(battery, inverter(), motor)?;
    let power = drive.resting(0.8, 293.15);
    Ok(Finish {
        gear,
        arm,
        stop,
        drum,
        batten,
        counter,
        switches: [[arm_side, contact_side], [stop_side, rest_side]],
        closed: [false; 2],
        drive,
        power,
        drum_turn: 0.0,
        axle,
        loads: Vec::new(),
    })
}

impl Finish {
    pub fn running(&self) -> bool {
        self.closed == [true; 2]
    }

    /// Pull of the rope that `turned` times the drum's radius holds `body` at its height `from`.
    fn pull(
        &self,
        world: &RigidWorld,
        body: BodyHandle,
        from: f64,
        turned: [f64; 2],
    ) -> Result<f64> {
        let state = body_state(world, body)?;
        let hang = LOAD * gears::GRAVITY / ROPE[0];
        let stretch = from + DRUM_RADIUS * turned[0] - state.pose.position.y + hang;
        let rate = DRUM_RADIUS * turned[1] - state.linear_velocity.y;
        Ok((ROPE[0] * stretch + ROPE[1] * rate).max(0.0))
    }

    /// Puts the loads of ropes and motor for a step of `h` on the bodies.
    pub fn load(&mut self, world: &mut RigidWorld, h: f64) -> Result<()> {
        let pairs = world.contact_pairs();
        for (closed, [a, b]) in self.closed.iter_mut().zip(self.switches) {
            *closed = pairs.iter().any(|p| {
                (p.colliders == [a, b] || p.colliders == [b, a])
                    && p.points.iter().any(|p| p.normal_force > 0.0)
            });
        }
        let speed = body_state(world, self.drum)?.angular_velocity.z;
        self.drum_turn += speed * h;
        let torque = if self.running() {
            GEARBOX
                * self
                    .drive
                    .advance(&mut self.power, PEDAL, GEARBOX * speed, h)
                    .torque
        } else {
            0.0
        };
        let turn = self.drum_turn;
        let up = self.pull(world, self.batten, LOW, [turn, speed])?;
        let down = self.pull(world, self.counter, HIGH, [-turn, -speed])?;
        self.loads = vec![
            (self.batten, Vec3::Y * up, Vec3::ZERO),
            (self.counter, Vec3::Y * down, Vec3::ZERO),
            (
                self.drum,
                Vec3::ZERO,
                Vec3::Z * (torque + DRUM_RADIUS * (down - up)),
            ),
        ];
        for &(body, force, torque) in &self.loads {
            add_wrench(world, body, force, torque)?;
        }
        Ok(())
    }

    /// Takes the loads of [`Finish::load`] off again.
    pub fn unload(&mut self, world: &mut RigidWorld) -> Result<()> {
        for (body, force, torque) in self.loads.drain(..) {
            add_wrench(world, body, -force, -torque)?;
        }
        Ok(())
    }

    /// Height and speed of the bar.
    pub fn bar(&self, world: &RigidWorld) -> Result<[f64; 2]> {
        let state = body_state(world, self.batten)?;
        Ok([state.pose.position.y, state.linear_velocity.y])
    }

    /// How far the flag has risen (m).
    pub fn risen(&self, world: &RigidWorld) -> f64 {
        world
            .scene
            .body_pose(self.batten)
            .map_or(f64::NAN, |p| p.position.y - LOW)
    }

    /// Energy the battery has given the motor (J).
    pub fn supplied(&self) -> f64 {
        self.power.tally.supplied
    }

    /// The counterweight and the second switch's arm, which move.
    pub fn moving_solids(&self, world: &RigidWorld) -> Result<Vec<Solid>> {
        Ok(vec![
            Solid::Block {
                pose: world.scene.body_pose(self.counter)?,
                half: COUNTER,
            },
            Solid::Block {
                pose: world.scene.body_pose(self.stop)?,
                half: Vec3::new(0.5 * STOP_ARM, ARM_THIN, 0.012),
            },
        ])
    }

    pub fn draw(&self, world: &RigidWorld, wheel: BodyHandle, canvas: &mut Canvas) {
        let at = |body: BodyHandle| world.scene.body_pose(body).unwrap_or(Transform::IDENTITY);
        for part in pinion(self.axle) {
            gears::prism(canvas, at(wheel), &part, palette::VIOLET);
        }
        let gear = at(self.gear);
        for part in wheel_teeth() {
            gears::prism(canvas, gear, &part, palette::VIOLET);
        }
        let root = CUT.pitch(TEETH[1]) - 1.2 * CUT.module;
        let thick = Vec3::Z * CUT.face;
        canvas.cylinder(
            gear.transform_point(-thick),
            gear.transform_point(thick),
            root,
            palette::VIOLET,
        );
        let [a, b] = finger().map(|p| gear.transform_point(p));
        canvas.capsule(a, b, FINGER_RADIUS, palette::CORAL);

        let live = |on: bool| {
            if on { palette::LIME } else { palette::GRAPHITE }
        };
        let arm = Vec3::new(ARM_THIN, 0.5 * ARM, 0.012);
        canvas.cuboid(at(self.arm), arm, palette::BRICK);
        let (pose, half) = contact(self.axle);
        canvas.cuboid(pose, half, live(self.closed[0]));
        let stop = Vec3::new(0.5 * STOP_ARM, ARM_THIN, 0.012);
        canvas.cuboid(at(self.stop), stop, palette::BRICK);
        let (pose, half) = rest();
        canvas.cuboid(pose, half, live(self.running()));

        canvas.cylinder(DRUM.with_y(0.0), DRUM.with_z(-0.03), POLE, palette::STEEL);
        let hinge = STOP_HINGE.with_z(-0.03);
        canvas.cylinder(STOP_HINGE, hinge, 0.008, palette::STEEL);
        canvas.cylinder(hinge, hinge.with_x(DRUM.x), 0.008, palette::STEEL);
        let foot = arm_foot(self.axle);
        canvas.cylinder(foot.with_y(0.0), foot, 0.012, palette::STEEL);
        let contacts = [contact(self.axle).0.position, rest().0.position];
        scenery::draw_circuit(canvas, contacts, DRUM, self.running());
        let drum = at(self.drum);
        canvas.cylinder(
            drum.transform_point(Vec3::Z * -0.04),
            drum.transform_point(Vec3::Z * (FRONT + 0.02)),
            DRUM_RADIUS,
            palette::TEAL,
        );
        for (body, half, side, color) in [
            (self.batten, BAR, 1.0, palette::TEAL),
            (self.counter, COUNTER, -1.0, palette::GRAPHITE),
        ] {
            let pose = at(body);
            canvas.cuboid(pose, half, color);
            let top = Vec3::new(DRUM.x + side * DRUM_RADIUS, DRUM.y, pose.position.z);
            canvas.capsule(pose.position, top, 0.004, palette::GRAPHITE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::banner::Banner;
    use super::*;

    const AXLE: Vec3 = Vec3::new(0.92, 0.60, 0.0);

    /// Turns a bare wheel with a steady torque for ten seconds, in place of the water, and prints
    /// the state: how far the flag has risen after it, and the motor's energy.
    fn run(torque: f64, reach: bool) -> (f64, Finish) {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let pose = Transform::from_translation(AXLE);
        let wheel = rigid::body(&mut world, pose, 4.0, Vec3::splat(0.2)).unwrap();
        rigid::joint(&mut world, None, wheel, JointType::Revolute, AXLE, Vec3::Z).unwrap();
        let mut end = add(&mut world, wheel, AXLE, reach).unwrap();
        let h = 1.0 / 300.0;
        for i in 0..3000 {
            let spin = body_state(&world, wheel).unwrap().angular_velocity.z;
            let push = Vec3::NEG_Z * (torque + 0.4 * spin);
            add_wrench(&mut world, wheel, Vec3::ZERO, push).unwrap();
            end.load(&mut world, h).unwrap();
            world.step(h).unwrap();
            end.unload(&mut world).unwrap();
            add_wrench(&mut world, wheel, Vec3::ZERO, -push).unwrap();
            if i % 100 == 0 {
                let lean = |body| {
                    let up = world.scene.body_pose(body).unwrap().rotation * Vec3::Y;
                    up.x.atan2(up.y)
                };
                println!(
                    "t {:.2} wheel {spin:6.2} rad/s arm {:6.3} closed {:?} rise {:6.1} mm stop {:6.3} supplied {:.3} J",
                    f64::from(i) * h,
                    lean(end.arm),
                    end.closed,
                    1e3 * end.risen(&world),
                    lean(end.stop),
                    end.supplied(),
                );
            }
        }
        (end.risen(&world), end)
    }

    #[test]
    fn the_wheel_throws_the_switch_and_the_flag_stops_its_own_motor() {
        let (risen, end) = run(1.0, true);
        assert!((1.5..HIGH - LOW - 0.02).contains(&risen), "{risen}");
        assert!(end.closed[0] && !end.closed[1], "{:?}", end.closed);
    }

    /// The banner hangs clear of every part from the start until it swings at the top; prints how
    /// near it comes to each.
    #[test]
    fn the_banner_stays_clear_of_every_part() {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let pose = Transform::from_translation(AXLE);
        let wheel = rigid::body(&mut world, pose, 4.0, Vec3::splat(0.2)).unwrap();
        rigid::joint(&mut world, None, wheel, JointType::Revolute, AXLE, Vec3::Z).unwrap();
        let mut end = add(&mut world, wheel, AXLE, true).unwrap();
        let standing = standing_solids(AXLE);
        let mut banner = Banner::new(bar_start(), &standing).unwrap();
        let h = 1.0 / 300.0;
        let mut near: Vec<(f64, f64, Solid)> = Vec::new();
        for i in 0..2700 {
            let spin = body_state(&world, wheel).unwrap().angular_velocity.z;
            let push = Vec3::NEG_Z * (1.0 + 0.4 * spin);
            add_wrench(&mut world, wheel, Vec3::ZERO, push).unwrap();
            end.load(&mut world, h).unwrap();
            world.step(h).unwrap();
            end.unload(&mut world).unwrap();
            add_wrench(&mut world, wheel, Vec3::ZERO, -push).unwrap();
            if i % 2 == 0 {
                continue;
            }
            let [top, speed] = end.bar(&world).unwrap();
            banner.step(top, speed, 2.0 * h).unwrap();
            if i % 30 != 1 {
                continue;
            }
            let mut solids = standing.clone();
            solids.extend(end.moving_solids(&world).unwrap());
            let weight = world.scene.body_pose(end.counter).unwrap().position;
            solids.push(Solid::Rod {
                ends: [weight, Vec3::new(DRUM.x - DRUM_RADIUS, DRUM.y, weight.z)],
                radius: 0.004,
            });
            near.resize(solids.len(), (f64::INFINITY, 0.0, solids[0]));
            for (solid, best) in solids.iter().zip(&mut near) {
                banner.clearance = f64::INFINITY;
                banner.look(&[*solid]).unwrap();
                if banner.clearance < best.0 {
                    *best = (banner.clearance, f64::from(i) * h, *solid);
                }
            }
        }
        for (index, (distance, time, solid)) in near.iter().enumerate() {
            println!(
                "part {index}: {:.1} mm at {time:.2} s, {solid:?}",
                1e3 * distance
            );
        }
        assert!(end.risen(&world) > 1.5 && banner.crossed == 0);
        assert!(near.iter().all(|part| part.0 > 0.0));
    }

    #[test]
    fn a_wheel_at_rest_leaves_the_flag_down() {
        let (risen, end) = run(0.0, true);
        assert!(risen.abs() < 2e-3 && end.supplied() == 0.0, "{risen}");
    }

    #[test]
    fn a_gear_without_its_finger_leaves_the_flag_down() {
        let (risen, end) = run(1.0, false);
        assert!(risen.abs() < 2e-3 && !end.closed[0], "{risen}");
    }
}
