//! A 250 g robot bird: a hull, two wings on a crank drive and two tail halves on servos.

use molla_core::{Error, Result};
use molla_math::{Mat3, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{BodyDesc, BodyHandle, JointDesc, JointHandle};
use molla_sim::{
    BodyParams, EllipsoidFluid, JointTargetMode, JointType, MassProperties, ShapeFluid,
};
use molla_solvers::devices::{
    FlapDriveId, FlapDriveReading, FlapDriveSpec, HullId, HullSpec, MotorCommand, MotorLimits,
    MotorSpec, StripId, StripSpec, WingLaw,
};
use molla_solvers::rigid_world::RigidWorld;

/// Flap hinge to wing tip, chord at the root and height of the leading edge before the body's
/// origin (m).
pub const REACH: f64 = 0.37;
pub const ROOT_CHORD: f64 = 0.20;
pub const LEADING_EDGE: f64 = 0.08;
pub const SHOULDER: f64 = 0.03;
/// Half axes of the hull (m).
pub const HULL: Vec3 = Vec3::new(0.11, 0.022, 0.0212);
/// Drag coefficients of a smooth body five times as long as thick, along and across (Hoerner).
const HULL_DRAG: Vec3 = Vec3::new(0.11, 1.1, 1.1);
pub const TAIL_HINGE: Vec3 = Vec3::new(-0.13, 0.0, 0.0);
pub const TAIL_CHORD: f64 = 0.12;
pub const TAIL_SPAN: f64 = 0.24;
/// Spring that holds the cloth flat against twisting (N m/rad).
pub const TWIST_SPRING: f64 = 0.72;
const STRIPS: usize = 6;
const TAIL_LIMIT: f64 = 0.7;

/// Chord of a wing at a share of its reach.
pub fn chord(share: f64) -> f64 {
    ROOT_CHORD * (1.0 - 0.85 * share * share).sqrt()
}

pub struct Wing {
    pub arm: BodyHandle,
    pub panel: BodyHandle,
    pub flap: JointHandle,
    pub twist: JointHandle,
    pub strips: Vec<StripId>,
    /// 1 on the right, -1 on the left.
    pub side: f64,
}

/// One half of the tail on its servo.
pub struct Fin {
    pub plate: BodyHandle,
    pub hinge: JointHandle,
    pub strips: Vec<StripId>,
    pub side: f64,
}

pub struct Bird {
    pub body: BodyHandle,
    pub hull: HullId,
    pub wings: [Wing; 2],
    pub tail: [Fin; 2],
    pub drive: FlapDriveId,
    pub motor: FlapDriveSpec,
}

/// What the pilot asks of the bird.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Command {
    /// Share of the battery voltage on the flap motor; `None` shorts the motor.
    pub throttle: Option<f64>,
    /// Tail angle (rad); positive lifts the trailing edge, which lifts the nose.
    pub tail: f64,
    /// Half the angle between the two tail halves (rad); positive lifts the right wing.
    pub roll: f64,
}

/// Velocity of a `point` of `body`, given in the frame of the body.
pub fn speed_of(world: &RigidWorld, body: BodyHandle, point: Vec3) -> Result<Vec3> {
    let model = world.scene.model();
    let index = world
        .scene
        .body_index(body)
        .ok_or_else(|| Error::Solver("the bird has lost a part".into()))?;
    let center = model.body_com.host()?[index.index()];
    let arm = world.scene.body_pose(body)?.rotation * (point - center);
    let twist = world.scene.body_velocity(body)?;
    Ok(twist.linear + twist.angular.cross(arm))
}

/// A thin box with its mass spread evenly.
fn slab(mass: f64, size: Vec3, center: Vec3) -> MassProperties {
    let s = size * size;
    MassProperties {
        mass,
        local_com: center,
        inertia: Mat3::from_diagonal(Vec3::new(s.y + s.z, s.z + s.x, s.x + s.y) * (mass / 12.0)),
    }
}

fn part(world: &mut RigidWorld, pose: Transform, mass: MassProperties) -> Result<BodyHandle> {
    world.scene.insert_body(BodyDesc {
        params: BodyParams::new().with_pose(pose),
        additional_mass: Some(mass),
        ..Default::default()
    })
}

fn hinge(
    world: &mut RigidWorld,
    parent: BodyHandle,
    child: BodyHandle,
    at: Vec3,
    axis: Vec3,
) -> Result<JointHandle> {
    world.scene.insert_joint(JointDesc {
        parent: Some(parent),
        child,
        kind: JointType::Revolute,
        frame_parent: Transform::from_translation(at),
        frame_child: Transform::IDENTITY,
        axis,
    })
}

impl Bird {
    /// Builds the bird with its body frame at `pose`: X ahead, Y up, Z to the right.
    pub fn new(world: &mut RigidWorld, pose: Transform) -> Result<Self> {
        let heavy = slab(
            0.203,
            Vec3::new(0.16, 0.035, 0.035),
            Vec3::new(0.017, -0.004, 0.0),
        );
        let body = part(world, pose, heavy)?;
        let blunt = EllipsoidFluid {
            interaction: 1.0,
            blunt_drag: 0.0,
            slender_drag: 0.0,
            angular_drag: 1.5,
            kutta_lift: 1.0,
            magnus_lift: 1.0,
        };
        let spec = HullSpec {
            body,
            pose: Transform::from_translation(Vec3::X * 0.021),
            shape: ShapeFluid::new(blunt, HULL),
            drag: HULL_DRAG,
        };
        let hull = world.devices.immersed.insert_hull(&world.scene, spec)?;
        let wings = [1.0, -1.0].map(|side| Self::wing(world, body, pose, side));
        let [right, left] = wings;
        let wings = [right?, left?];

        let [right, left] = [1.0, -1.0].map(|side| Self::fin(world, body, pose, side));
        let tail = [right?, left?];

        let spec = FlapDriveSpec {
            hinges: wings.iter().map(|w| w.flap).collect(),
            amplitude: 0.56,
            offset: 0.0,
            stiffness: 17.0,
            damping: 0.01,
            voltage: 11.1,
            resistance: 0.12,
            max_current: 20.0,
            torque_constant: 0.0048,
            idle_current: 0.6,
            rotor_inertia: 1.2e-6,
            gear: 34.0,
            gear_efficiency: 0.8,
        };
        let drive = world
            .devices
            .flap_drives
            .insert(&world.scene, spec.clone())?;
        Ok(Self {
            body,
            hull,
            wings,
            tail,
            drive,
            motor: spec,
        })
    }

    fn wing(world: &mut RigidWorld, body: BodyHandle, pose: Transform, side: f64) -> Result<Wing> {
        let root = Vec3::new(LEADING_EDGE, 0.01, SHOULDER * side);
        let at = pose.compose(&Transform::from_translation(root));
        let spar = slab(
            0.006,
            Vec3::new(0.006, 0.006, REACH),
            Vec3::Z * 0.4 * REACH * side,
        );
        let arm = part(world, at, spar)?;
        let flap = hinge(world, body, arm, root, Vec3::NEG_X * side)?;
        let sheet = slab(
            0.010,
            Vec3::new(0.16, 0.001, 0.9 * REACH),
            Vec3::new(-0.06, 0.0, 0.42 * REACH * side),
        );
        let panel = part(world, at, sheet)?;
        let twist = hinge(world, arm, panel, Vec3::ZERO, Vec3::Z)?;
        world.scene.set_joint_motor(
            twist,
            JointAxis::AngX,
            JointMotor {
                mode: JointTargetMode::Position,
                target_position: 0.0,
                stiffness: TWIST_SPRING,
                damping: 0.002,
                ..Default::default()
            },
        )?;
        let law = WingLaw::flapping(5.0);
        let strips = (0..STRIPS)
            .map(|k| {
                let share = (k as f64 + 0.5) / STRIPS as f64;
                let chord = chord(share);
                let spec = StripSpec {
                    body: panel,
                    frame: Transform::from_translation(Vec3::new(
                        -0.5 * chord,
                        0.0,
                        side * share * REACH,
                    )),
                    chord,
                    span: REACH / STRIPS as f64,
                    thickness: 3e-4,
                    law,
                };
                world.devices.immersed.insert_strip(&world.scene, spec)
            })
            .collect::<Result<_>>()?;
        Ok(Wing {
            arm,
            panel,
            flap,
            twist,
            strips,
            side,
        })
    }

    fn fin(world: &mut RigidWorld, body: BodyHandle, pose: Transform, side: f64) -> Result<Fin> {
        let half = 0.5 * TAIL_SPAN;
        let root = TAIL_HINGE + Vec3::Z * 0.5 * half * side;
        let at = pose.compose(&Transform::from_translation(root));
        let sheet = slab(
            0.0075,
            Vec3::new(TAIL_CHORD, 0.002, half),
            Vec3::X * -0.5 * TAIL_CHORD,
        );
        let plate = part(world, at, sheet)?;
        let hinge = hinge(world, body, plate, root, Vec3::Z)?;
        world.devices.motors.insert(
            &world.scene,
            hinge,
            MotorSpec {
                limits: MotorLimits {
                    max_velocity: 8.0,
                    pid: [20.0, 0.0, 0.0],
                    position_limits: Some([-TAIL_LIMIT, TAIL_LIMIT]),
                    ..Default::default()
                },
                max_force: 0.18,
            },
        )?;
        let mut strips = Vec::new();
        for z in [-0.25, 0.25] {
            let spec = StripSpec {
                body: plate,
                frame: Transform::from_translation(Vec3::new(-0.5 * TAIL_CHORD, 0.0, z * half)),
                chord: TAIL_CHORD,
                span: 0.5 * half,
                thickness: 5e-4,
                law: WingLaw::plate(TAIL_SPAN / TAIL_CHORD),
            };
            strips.push(world.devices.immersed.insert_strip(&world.scene, spec)?);
        }
        Ok(Fin {
            plate,
            hinge,
            strips,
            side,
        })
    }

    /// Every wing and tail strip.
    pub fn strips(&self) -> Vec<StripId> {
        let wings = self.wings.iter().flat_map(|w| w.strips.iter());
        wings
            .chain(self.tail.iter().flat_map(|f| f.strips.iter()))
            .copied()
            .collect()
    }

    pub fn bodies(&self) -> [BodyHandle; 7] {
        let [a, b] = &self.wings;
        let [c, d] = &self.tail;
        [self.body, a.arm, a.panel, b.arm, b.panel, c.plate, d.plate]
    }

    /// Throws the bird with `velocity`.
    pub fn launch(&self, world: &mut RigidWorld, velocity: Vec3) -> Result<()> {
        for body in self.bodies() {
            let twist = molla_math::SpatialVector::linear(velocity);
            world.scene.set_body_velocity(body, twist)?;
        }
        Ok(())
    }

    pub fn command(&self, world: &mut RigidWorld, command: Command) -> Result<()> {
        match command.throttle {
            Some(throttle) => world
                .devices
                .flap_drives
                .set_throttle(self.drive, throttle)?,
            None => world.devices.flap_drives.brake(self.drive)?,
        }
        // A raised trailing edge turns the plate nose down about its hinge. To lift the right
        // wing, the right half lowers its trailing edge.
        for fin in &self.tail {
            let angle = fin.side * command.roll - command.tail;
            let angle = MotorCommand::Position(angle.clamp(-TAIL_LIMIT, TAIL_LIMIT));
            world.devices.motors.command(fin.hinge, angle)?;
        }
        Ok(())
    }

    pub fn pose(&self, world: &RigidWorld) -> Result<Transform> {
        world.scene.body_pose(self.body)
    }

    pub fn velocity(&self, world: &RigidWorld) -> Result<molla_math::SpatialVector> {
        world.scene.body_velocity(self.body)
    }

    /// Angle of one of the bird's hinges (rad).
    pub fn angle(&self, world: &RigidWorld, hinge: JointHandle) -> Result<f64> {
        let scene = &world.scene;
        let index = scene
            .joint_index(hinge)
            .ok_or_else(|| Error::Solver("the bird has lost a hinge".into()))?;
        let coord = scene.model().joint_coord_offset.host()?[index.index()] as usize;
        Ok(scene.state().joint_q.host()?[coord])
    }

    pub fn drive(&self, world: &RigidWorld) -> FlapDriveReading {
        world
            .devices
            .flap_drives
            .reading(self.drive)
            .unwrap_or_default()
    }
}
