//! Wheeled machine on [`RigidWorld`]: driveline torque as joint feedforward on
//! the wheel spin joints, brakes as torque-capped velocity motors with ABS, and
//! Ackermann steering through position motors on the steer joints.

use crate::rigid_world::RigidWorld;
use crate::wheel_forces::wheel_axle;
use molla_core::{Error, Result};
use molla_math::{Real, Vec3};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{BodyHandle, JointHandle};
use molla_vehicle::{Abs, Driveline, DrivelineState, Gear, WheelShaft, ackermann};

/// Wheel spin speed at which a brake reaches its full torque (rad/s).
const BRAKE_SLIP_SPEED: Real = 0.02;

/// Ground speed below which the slip ratio is not formed (m/s).
const SLIP_SPEED_FLOOR: Real = 0.5;

/// Steering joint that turns one wheel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SteerJoint {
    pub joint: JointHandle,
    /// Joint angle per road-wheel steer angle: +1 or -1.
    pub sign: Real,
    /// Wheel position ahead of the unsteered axle (m).
    pub along: Real,
    /// Wheel offset toward the side positive steering turns to (m).
    pub lateral: Real,
}

/// One wheel of a vehicle, already registered with [`RigidWorld::wheels`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleWheel {
    pub body: BodyHandle,
    pub steer: Option<SteerJoint>,
    /// Service-brake torque at full pedal (N·m).
    pub brake_torque: Real,
    pub handbrake_torque: Real,
}

/// Position servo on every steer joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SteeringMotor {
    pub stiffness: Real,
    pub damping: Real,
    pub max_torque: Real,
    /// Largest bicycle-model steer angle (rad).
    pub max_angle: Real,
}

/// Driver commands for one step; pedals in [0, 1], steer in rad.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VehicleInput {
    pub throttle: Real,
    pub brake: Real,
    pub handbrake: Real,
    pub steer: Real,
}

/// Per-wheel state after the last [`Vehicle::apply`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelReadout {
    /// Joint spin rate, positive rolling forward (rad/s).
    pub spin: Real,
    /// Hub speed along the wheel heading (m/s).
    pub ground_speed: Real,
    pub slip_ratio: Real,
    pub drive_torque: Real,
    pub brake_torque: Real,
    pub abs_pressure: Real,
    pub steer_angle: Real,
}

/// Driveline with its running state.
#[derive(Clone, Debug, PartialEq)]
pub struct Powertrain {
    pub driveline: Driveline,
    pub state: DrivelineState,
}

/// Wheels, steering, brakes and an optional powertrain acting on a [`RigidWorld`].
#[derive(Clone, Debug)]
pub struct Vehicle {
    pub wheels: Vec<VehicleWheel>,
    pub wheelbase: Real,
    pub steering: SteeringMotor,
    pub powertrain: Option<Powertrain>,
    pub abs: Option<Abs>,
    pressure: Vec<Real>,
    readout: Vec<WheelReadout>,
}

struct Kinematics {
    spin: Real,
    ground_speed: Real,
    slip_ratio: Real,
    shaft: WheelShaft,
}

impl Vehicle {
    pub fn new(wheels: Vec<VehicleWheel>, wheelbase: Real, steering: SteeringMotor) -> Self {
        let n = wheels.len();
        Self {
            wheels,
            wheelbase,
            steering,
            powertrain: None,
            abs: None,
            pressure: vec![1.0; n],
            readout: vec![WheelReadout::default(); n],
        }
    }

    /// Adds a driveline whose differential tree indexes [`Vehicle::wheels`].
    pub fn with_driveline(
        mut self,
        driveline: Driveline,
        gear: Gear,
        automatic: bool,
    ) -> Result<Self> {
        driveline
            .validate(self.wheels.len())
            .map_err(|e| Error::Build(e.into()))?;
        let state = DrivelineState::idling(&driveline.engine, gear, automatic);
        self.powertrain = Some(Powertrain { driveline, state });
        Ok(self)
    }

    pub fn with_abs(mut self, abs: Abs) -> Self {
        self.abs = Some(abs);
        self
    }

    pub fn readout(&self) -> &[WheelReadout] {
        &self.readout
    }

    /// Writes this step's drive, brake and steer commands into the world.
    pub fn apply(&mut self, world: &mut RigidWorld, input: VehicleInput, dt: Real) -> Result<()> {
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(Error::Solver("vehicle step needs a positive dt".into()));
        }
        let kinematics = self
            .wheels
            .iter()
            .map(|w| wheel_kinematics(world, w.body))
            .collect::<Result<Vec<_>>>()?;
        let mut drive = vec![0.0; self.wheels.len()];
        if let Some(power) = &mut self.powertrain {
            let shafts: Vec<_> = kinematics.iter().map(|k| k.shaft).collect();
            power
                .driveline
                .step(&mut power.state, input.throttle, &shafts, dt, &mut drive);
        }
        let steer = input
            .steer
            .clamp(-self.steering.max_angle, self.steering.max_angle);
        let pedal = input.brake.clamp(0.0, 1.0);
        for (i, (wheel, k)) in self.wheels.iter().zip(&kinematics).enumerate() {
            let desc = world
                .wheels
                .descriptor(wheel.body)
                .ok_or_else(|| Error::Build("vehicle wheel is not a registered wheel".into()))?;
            let (spin_joint, spin_sign) = (desc.spin_joint, desc.spin_sign);
            let pressure = match self.abs {
                Some(abs) if pedal > 0.0 => {
                    abs.modulate(&mut self.pressure[i], k.slip_ratio, k.ground_speed, dt)
                }
                _ => {
                    self.pressure[i] = 1.0;
                    1.0
                }
            };
            let brake = pressure * pedal * wheel.brake_torque
                + input.handbrake.clamp(0.0, 1.0) * wheel.handbrake_torque;
            world
                .scene
                .set_joint_feedforward(spin_joint, JointAxis::AngX, spin_sign * drive[i])?;
            let motor = if brake > 0.0 {
                JointMotor {
                    mode: JointTargetMode::Velocity,
                    damping: brake / BRAKE_SLIP_SPEED,
                    max_force: brake,
                    ..Default::default()
                }
            } else {
                JointMotor::default()
            };
            world
                .scene
                .set_joint_motor(spin_joint, JointAxis::AngX, motor)?;
            let mut steer_angle = 0.0;
            if let Some(s) = wheel.steer {
                steer_angle = ackermann(steer, self.wheelbase, s.along, s.lateral);
                world.scene.set_joint_motor(
                    s.joint,
                    JointAxis::AngX,
                    JointMotor {
                        mode: JointTargetMode::Position,
                        target_position: s.sign * steer_angle,
                        stiffness: self.steering.stiffness,
                        damping: self.steering.damping,
                        max_force: self.steering.max_torque,
                        ..Default::default()
                    },
                )?;
            }
            self.readout[i] = WheelReadout {
                spin: k.spin,
                ground_speed: k.ground_speed,
                slip_ratio: k.slip_ratio,
                drive_torque: drive[i],
                brake_torque: brake,
                abs_pressure: pressure,
                steer_angle,
            };
        }
        Ok(())
    }
}

/// Spin, ground speed, slip and the shaft state of one wheel.
fn wheel_kinematics(world: &RigidWorld, body: BodyHandle) -> Result<Kinematics> {
    let scene = &world.scene;
    let missing = || Error::Build("vehicle wheel is not a registered wheel".into());
    let desc = world.wheels.descriptor(body).ok_or_else(missing)?;
    let model = scene.model();
    let joint = scene
        .joint_index(desc.spin_joint)
        .ok_or_else(missing)?
        .index();
    let index = scene.body_index(body).ok_or_else(missing)?.index();
    let pose = scene.body_pose(body)?;
    let axle = wheel_axle(model, joint, pose.rotation)? * desc.spin_sign;
    let velocity = scene.body_velocity(body)?;
    let parent = scene.joint(desc.spin_joint).and_then(|j| j.parent);
    let parent_rate = match parent {
        Some(p) => scene.body_velocity(p)?.angular,
        None => Vec3::ZERO,
    };
    let hub = pose.transform_point(desc.local_hub);
    let heading = scene.body_pose(desc.heading_body)?.rotation * desc.local_heading.normalize();
    let ground_speed = scene.body_velocity_at_point(body, hub)?.dot(heading);
    let rolling = velocity.angular.dot(axle) * desc.radius;
    let slip_ratio = if ground_speed.abs() > SLIP_SPEED_FLOOR {
        (rolling - ground_speed) / ground_speed.abs()
    } else {
        0.0
    };
    let local_axle = pose.rotation.inverse() * axle;
    let inertia = local_axle.dot(model.body_inertia.host()?[index] * local_axle);
    let (mut torque, mut time) = (0.0, 0.0);
    for sample in world.wheels.samples(scene) {
        if sample.wheel == body && sample.dt > 0.0 && sample.output.in_contact {
            torque += sample.output.torque_about(hub).dot(axle) * sample.dt;
            time += sample.dt;
        }
    }
    Ok(Kinematics {
        spin: (velocity.angular - parent_rate).dot(axle),
        ground_speed,
        slip_ratio,
        shaft: WheelShaft {
            speed: (velocity.angular - parent_rate).dot(axle),
            inertia,
            load: if time > 0.0 { torque / time } else { 0.0 },
        },
    })
}
