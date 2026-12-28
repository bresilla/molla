//! Stage 18: a falling weight presses a switch; battery and motor turn a fan, whose jet is air on a
//! grid.

use super::ribbon::Ribbon;
use super::{Loads, strip, tried};
use crate::harness::prelude::*;
use molla_core::{Pack, Unpack};
use molla_electric::{
    Battery, Cell, DriveState, ElectricDrive, FluxMap, Inverter, Iron, Motor, MotorHeat, Table,
};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::{ColliderDesc, ColliderHandle};
use molla_solvers::airflow::{AirConfig, AirForces, AirState, Grid, RotorDisk};
use molla_solvers::coupling::body_state;
use molla_wind::propeller::{Coefficients, Propeller};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Hinge of the switch's arm, which points along -X. The weight falls on it 0.08 m from there.
const HINGE: Vec3 = Vec3::new(0.08, 0.5, 0.55);
const ARM: Vec3 = Vec3::new(0.06, 0.006, 0.04);
const ARM_MASS: f64 = 0.03;
/// Angle of the arm above the level when open and below it when closed.
const TILT: f64 = 0.15;
/// The spring that pulls the arm away from the level: its place on the arm and behind the hinge,
/// its length without load, m, and its stiffness, N/m.
const SPRING: [f64; 4] = [0.04, 0.03, 0.04, 1250.0];
const CONTACT: Vec3 = Vec3::new(0.012, 0.01, 0.02);

/// Middle and radius of the fan, which blows along +X, and its inertia about the shaft.
pub const FAN: Vec3 = Vec3::new(0.45, 0.35, 1.0);
pub const RADIUS: f64 = 0.25;
const INERTIA: f64 = 2.0e-3;
/// Share of the motor's torque that is asked for.
const PEDAL: f64 = 0.75;
const AIR: f64 = 1.225;
/// The guard stands this far before and behind the blades.
const GUARD: f64 = 0.045;
const COLOURS: [Color32; 4] = [palette::ROSE, palette::LIME, palette::AMBER, palette::SKY];
/// Blades, as on the propeller whose thrust and torque were measured.
const BLADES: usize = 2;
const CELL: f64 = 0.05;
/// Steps of the bodies for one of the air.
const EVERY: usize = 4;

/// Four cells of a power tool.
const BATTERY: Vec3 = Vec3::new(0.12, 0.05, 1.0);

/// Motor of a large model aircraft fan: 7 pole pairs, 6 mVs of magnet flux and at most 4 A.
fn motor() -> Motor {
    Motor {
        pairs: 7,
        flux: FluxMap {
            magnets: tried("motor magnets", 0.006),
            inductance: [2.0e-4, 2.0e-4],
            scale: 0.02,
            saturation: 0.0,
            cross: 0.0,
        },
        resistance: tried("motor winding", 0.3),
        reference: 293.15,
        iron: Iron {
            hysteresis: 1.0,
            eddy: 0.005,
        },
        drag: tried("motor bearings", 0.003),
        inertia: 2.0e-5,
        heat: MotorHeat {
            capacity: [30.0, 90.0],
            flow: [0.8, 0.5],
        },
        most: 4.0,
        fastest: 320.0,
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

pub struct Fan {
    at: Vec3,
    pub arm: BodyHandle,
    pub rotor: BodyHandle,
    sides: [ColliderHandle; 2],
    pub closed: bool,
    pub drive: ElectricDrive,
    pub power: DriveState,
    law: Propeller,
    pub thrust: f64,
    pub air: AirState,
    /// Forces on the air, summed over the steps of the bodies since its last step.
    pub forces: AirForces,
    /// Ribbons on the guard, which the jet moves.
    pub ribbons: Vec<Ribbon>,
    waited: usize,
    /// The air stays at rest until the fan first turns.
    awake: bool,
    loads: Loads,
}

fn air(at: Vec3) -> Result<AirState> {
    let origin = at + Vec3::new(-0.15, 0.0, FAN.z - 13.0 * CELL);
    let grid = Grid::new([76, 24, 26], CELL, origin)?;
    let mut config = AirConfig::new(grid);
    config.density = AIR;
    config.pressure_sweeps = 60;
    Ok(AirState::new(config)?)
}

/// Places on the guard, in front of the blades, where the ribbons are tied.
fn ties(at: Vec3) -> [Vec3; 4] {
    [0.3, 1.2, 1.95, 2.85]
        .map(|a: f64| at + FAN + Vec3::new(GUARD, 0.8 * RADIUS * a.sin(), 0.8 * RADIUS * a.cos()))
}

/// Pose of the contact under the arm.
fn contact(at: Vec3) -> Transform {
    let turn = Quat::from_rotation_z(TILT);
    let below = Vec3::new(-0.1, -ARM.y - CONTACT.y, 0.0);
    Transform::new(at + HINGE + turn * below, turn)
}

/// Switch, battery, motor and fan of the machine whose third row starts at `at`.
pub fn add(world: &mut RigidWorld, at: Vec3, charge: f64) -> Result<Fan> {
    let lean = Quat::from_rotation_z(-TILT);
    let pose = Transform::new(at + HINGE - lean * (Vec3::X * ARM.x), lean);
    let arm = rigid::body(world, pose, ARM_MASS, rigid::box_inertia(ARM_MASS, ARM))?;
    let hinge = rigid::joint(world, None, arm, JointType::Revolute, at + HINGE, Vec3::Z)?;
    world
        .scene
        .set_joint_limits(hinge, JointAxis::AngX, Some([0.0, 2.0 * TILT + 0.1]))?;
    let post = rigid::fixed(world, contact(at))?;
    let mut side = |body, half_extents| {
        let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents });
        desc.parent = Some(body);
        desc.friction = tried("switch friction", 0.4);
        world.scene.insert_collider(desc)
    };
    let sides = [side(arm, ARM)?, side(post, CONTACT)?];

    let motor = motor();
    let turning = tried("fan inertia", INERTIA) + motor.inertia;
    let pose = Transform::from_translation(at + FAN);
    let rotor = rigid::body(world, pose, 0.1, Vec3::splat(turning))?;
    rigid::joint(world, None, rotor, JointType::Revolute, at + FAN, Vec3::X)?;
    let mut cell = Cell::energy_21700();
    let high = tried("battery voltage", 1.0);
    if high != 1.0 {
        cell.voltage = Table::new(
            cell.voltage
                .points()
                .iter()
                .map(|p| [p[0], high * p[1]])
                .collect(),
        )?;
        cell.window = cell.window.map(|v| high * v);
    }
    let battery = Battery::new(cell, 4, 1);
    let drive = ElectricDrive::new(battery, inverter(), motor)?;
    let air = air(at)?;
    Ok(Fan {
        at,
        arm,
        rotor,
        sides,
        closed: false,
        power: drive.resting(charge, 293.15),
        drive,
        law: Propeller::new(Coefficients::PITCH_12_OF_19, 2.0 * RADIUS, AIR),
        thrust: 0.0,
        forces: AirForces::new(air.config().grid),
        air,
        ribbons: (ties(at).into_iter().zip(COLOURS))
            .map(|(tie, colour)| Ribbon::new(tie, 0.32, colour))
            .collect(),
        waited: 0,
        awake: false,
        loads: Loads::default(),
    })
}

impl Fan {
    pub(super) fn touches(&self, world: &RigidWorld) -> bool {
        let [a, b] = self.sides;
        world.contact_pairs().iter().any(|p| {
            (p.colliders == [a, b] || p.colliders == [b, a])
                && p.points.iter().any(|p| p.normal_force > 0.0)
        })
    }

    /// Puts the loads of spring, motor and air for a step of `h` on the bodies.
    pub fn load(&mut self, world: &mut RigidWorld, h: f64) -> Result<()> {
        self.closed = self.touches(world);
        let arm = body_state(world, self.arm)?;
        let [along, behind, free, own] = SPRING;
        let stiffness = tried("switch spring", own);
        let pin = arm.pose.transform_point(Vec3::X * (ARM.x - along));
        let line = self.at + HINGE + Vec3::X * behind - pin;
        let pull = line.normalize() * (stiffness * (line.length() - free));
        let twist = (pin - arm.com()).cross(pull);
        self.loads.put(world, self.arm, pull, twist)?;

        let speed = body_state(world, self.rotor)?.angular_velocity.x;
        let driven = if self.closed {
            let pedal = tried("motor torque", PEDAL);
            self.drive.advance(&mut self.power, pedal, speed, h).torque
        } else {
            0.0
        };
        let loads = self.law.loads(speed, 0.0);
        let (thrust, drag) = (tried("thrust", loads[0]), tried("blade drag", loads[1]));
        self.thrust = thrust;
        self.loads
            .put(world, self.rotor, Vec3::ZERO, Vec3::X * (driven - drag))?;
        self.awake |= speed.abs() > 1e-3;
        if self.awake {
            let share = 1.0 / EVERY as f64;
            self.forces.add_rotor(RotorDisk {
                center: self.at + FAN,
                axis: -Vec3::X,
                radius: RADIUS,
                thrust: thrust * share,
                air_torque: -drag * share,
            })?;
        }
        Ok(())
    }

    /// Weight of one step of the bodies in the forces on the air.
    pub fn share(&self) -> f64 {
        1.0 / EVERY as f64
    }

    /// Takes the loads off and moves the air on when its turn has come.
    pub fn unload(&mut self, world: &mut RigidWorld, h: f64) -> Result<()> {
        self.loads.take_off(world)?;
        for (ribbon, tie) in self.ribbons.iter_mut().zip(ties(self.at)) {
            ribbon.step(tie, &self.air, h)?;
        }
        self.waited += 1;
        if self.waited == EVERY {
            self.waited = 0;
            if self.awake {
                self.air.step(h * EVERY as f64, &self.forces)?;
                self.forces.clear();
            }
        }
        Ok(())
    }

    /// Everything the steps have changed apart from the bodies, between two steps.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        pack.flag(self.closed);
        pack.flag(self.awake);
        pack.whole(self.waited as u64);
        pack.reals(&[self.thrust]);
        pack.bytes(&self.power.save());
        pack.bytes(&self.air.save());
        pack.bytes(&self.forces.save());
        for ribbon in &self.ribbons {
            ribbon.save(&mut pack);
        }
        pack.finish()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut from = Unpack::new(saved);
        self.closed = from.flag()?;
        self.awake = from.flag()?;
        self.waited = from.whole()? as usize;
        [self.thrust] = from.reals()?;
        self.power = self.drive.restore(from.bytes()?)?;
        self.air.restore(from.bytes()?)?;
        self.forces.restore(from.bytes()?)?;
        for ribbon in &mut self.ribbons {
            ribbon.restore(&mut from)?;
        }
        Ok(from.end()?)
    }

    /// The jet blows.
    pub fn set_off(&self) -> bool {
        self.thrust > 1.0
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let pose = |body| world.scene.body_pose(body).unwrap_or(Transform::IDENTITY);
        let at = self.at;
        canvas.cuboid(pose(self.arm), ARM, palette::CORAL);
        let live = if self.closed {
            palette::LIME
        } else {
            palette::GRAPHITE
        };
        canvas.cuboid(contact(at), CONTACT, live);
        let hinge = at + HINGE;
        for z in [-0.05, 0.05] {
            let side = Vec3::Z * z;
            canvas.cylinder(
                (hinge + side).with_y(at.y),
                hinge + side,
                0.008,
                palette::STEEL,
            );
        }
        canvas.cylinder(
            hinge - Vec3::Z * 0.05,
            hinge + Vec3::Z * 0.05,
            0.006,
            palette::STEEL,
        );
        let foot = contact(at).position;
        canvas.cylinder(foot.with_y(at.y), foot, 0.007, palette::STEEL);

        for i in 0..4 {
            let z = 0.024 * (f64::from(i) - 1.5);
            let cell = at + BATTERY + Vec3::Z * z;
            canvas.cylinder(
                cell - Vec3::Y * 0.035,
                cell + Vec3::Y * 0.035,
                0.0105,
                palette::AMBER,
            );
        }
        let tray = Transform::from_translation(at + BATTERY.with_y(0.008));
        canvas.cuboid(tray, Vec3::new(0.02, 0.008, 0.055), palette::GRAPHITE);
        let wire = |canvas: &mut Canvas, points: &[Vec3]| {
            for w in points.windows(2) {
                canvas.capsule(at + w[0], at + w[1], 0.006, live);
            }
        };
        let low = 0.006;
        let from = foot - at;
        wire(
            canvas,
            &[
                from,
                from.with_y(low),
                Vec3::new(from.x, low, 1.0),
                BATTERY.with_y(low),
            ],
        );
        let back = FAN - Vec3::X * 0.12;
        wire(canvas, &[BATTERY.with_y(low), back.with_y(low), back]);

        let shaft = at + FAN;
        let motor = shaft - Vec3::X * 0.11;
        canvas.cylinder(motor, shaft - Vec3::X * 0.04, 0.035, palette::VIOLET);
        canvas.cylinder(motor.with_y(at.y), motor, 0.012, palette::STEEL);
        let rotor = pose(self.rotor);
        canvas.cylinder(
            shaft - Vec3::X * 0.04,
            shaft + Vec3::X * 0.03,
            0.02,
            palette::GRAPHITE,
        );
        for k in 0..BLADES {
            blade(canvas, rotor, TAU * k as f64 / BLADES as f64);
        }
        guard(canvas, shaft);
        for ribbon in &self.ribbons {
            ribbon.draw(canvas);
        }
    }
}

/// Round cage before and behind the blades.
fn guard(canvas: &mut Canvas, middle: Vec3) {
    const PARTS: usize = 40;
    let on = |x: f64, r: f64, a: f64| middle + Vec3::new(x, r * a.sin(), r * a.cos());
    let mut ring = |x: f64, r: f64, thick: f64| {
        for i in 0..PARTS {
            let [a, b] = [i, i + 1].map(|i| on(x, r, TAU * i as f64 / PARTS as f64));
            canvas.capsule(a, b, thick, palette::STEEL);
        }
    };
    for x in [-GUARD, GUARD] {
        ring(x, 1.12 * RADIUS, 0.007);
        ring(x, 0.8 * RADIUS, 0.003);
        ring(x, 0.4 * RADIUS, 0.003);
    }
    for i in 0..12 {
        let a = TAU * f64::from(i) / 12.0;
        let outer = [-GUARD, GUARD].map(|x| on(x, 1.12 * RADIUS, a));
        canvas.capsule(outer[0], outer[1], 0.004, palette::STEEL);
        for (x, outer) in [-GUARD, GUARD].into_iter().zip(outer) {
            canvas.capsule(on(x, 0.03, a), outer, 0.003, palette::STEEL);
        }
    }
}

/// Twisted blade that stands at `turn` around the shaft.
fn blade(canvas: &mut Canvas, rotor: Transform, turn: f64) {
    const ROWS: usize = 8;
    let around = Quat::from_rotation_x(turn);
    let mut points = Vec::new();
    for i in 0..=ROWS {
        let r = 0.02 + (RADIUS - 0.02) * i as f64 / ROWS as f64;
        // Pitch of 12 inches over 19 inches of diameter.
        let rise = (2.0 * RADIUS * 12.0 / 19.0 / (TAU * r)).atan();
        let half = 0.05 * (0.55 + 0.45 * (PI * r / RADIUS).sin());
        let chord = Quat::from_rotation_y(FRAC_PI_2 - rise) * Vec3::X * half;
        for side in [-1.0, 1.0] {
            let place = Vec3::Y * r + Vec3::new(chord.x, 0.0, chord.z) * side;
            points.push(rotor.transform_point(around * place));
        }
    }
    canvas.surface(&points, &strip(points.len()), palette::TEAL);
}
