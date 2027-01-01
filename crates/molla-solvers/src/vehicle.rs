//! Wheeled machine on [`RigidWorld`]: the driveline is solved on every world
//! substep against the tyre torque of that substep and drives each wheel through
//! an axle couple with its carrier, brakes are torque-capped velocity motors with
//! ABS, Ackermann steering runs through position motors on the steer joints,
//! and an optional PTO shaft is stepped with the crank like a wheel.

use crate::rigid_world::RigidWorld;
use crate::wheel_forces::wheel_axle;
use molla_core::{Error, Result};
use molla_math::{Real, SpatialVector, Vec3};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{BodyHandle, JointHandle};
use molla_vehicle::{
    Abs, Driveline, DrivelineState, Gear, PtoDrive, ShaftLine, StageState, WheelShaft, ackermann,
};

mod spec;

pub use spec::{Axle, AxleHandle, AxleKind, AxleSteer, DriveSide, Ride, Tyre, VehicleSpec};

/// Wheel spin speed at which a brake reaches its full torque (rad/s).
pub const BRAKE_SLIP_SPEED: Real = 0.02;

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
    /// PTO clutch engagement in [0, 1].
    pub pto: Real,
    /// Hydrostatic pump stroke in [-1, 1].
    pub stroke: Real,
}

/// Per-wheel state of the last step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelReadout {
    /// Joint spin rate, positive rolling forward (rad/s).
    pub spin: Real,
    /// Hub speed along the wheel heading (m/s).
    pub ground_speed: Real,
    pub slip_ratio: Real,
    /// Mean driveline torque over the substeps of the step (N·m).
    pub drive_torque: Real,
    pub brake_torque: Real,
    pub abs_pressure: Real,
    /// Commanded angle; on a rack that of the bicycle model.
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
    /// Revolute joint whose child the driveline PTO drives.
    pub pto_joint: Option<JointHandle>,
    pressure: Vec<Real>,
    readout: Vec<WheelReadout>,
    shafts: Vec<Shaft>,
    throttle: Real,
    drive_impulse: Vec<Real>,
    drive_time: Real,
    pto_shaft: Option<Shaft>,
    pto_engagement: Real,
    pto_impulse: Real,
    /// Shafts between the PTO and the driven body, and what they did last.
    pto_line: Option<(ShaftLine, Vec<StageState>)>,
    chassis: Option<BodyHandle>,
    axles: Vec<AxleHandle>,
    racks: Vec<spec::RackSteer>,
    /// Body that takes the drive reaction of each wheel in place of its carrier.
    reactions: Vec<Option<BodyHandle>>,
}

/// Spin shaft of one wheel resolved to model body indices.
#[derive(Clone, Copy, Debug)]
struct Shaft {
    body: usize,
    parent: Option<usize>,
    /// Body that holds the driveline in place of the parent.
    reaction: Option<usize>,
    /// Spin axle in the wheel frame, positive rolling forward.
    local_axle: Vec3,
    inertia: Real,
}

struct Kinematics {
    spin: Real,
    ground_speed: Real,
    slip_ratio: Real,
    shaft: Shaft,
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
            pto_joint: None,
            pressure: vec![1.0; n],
            readout: vec![WheelReadout::default(); n],
            shafts: Vec::new(),
            throttle: 0.0,
            drive_impulse: vec![0.0; n],
            drive_time: 0.0,
            pto_shaft: None,
            pto_engagement: 0.0,
            pto_impulse: 0.0,
            pto_line: None,
            chassis: None,
            axles: Vec::new(),
            racks: Vec::new(),
            reactions: Vec::new(),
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

    /// Drives the child of `joint` from the PTO of the driveline added before,
    /// with the reaction on the joint parent.
    pub fn with_pto(mut self, joint: JointHandle) -> Result<Self> {
        if self
            .powertrain
            .as_ref()
            .is_none_or(|p| p.driveline.pto.is_none())
        {
            return Err(Error::Build(
                "vehicle PTO needs a driveline with a PTO".into(),
            ));
        }
        self.pto_joint = Some(joint);
        Ok(self)
    }

    /// [`Vehicle::with_pto`] through a line of shafts, gears and chains, which starts at rest.
    ///
    /// The joint parent takes the reaction to the torque on the driven body. What gears that turn
    /// the axis of the line put on their housing is left out.
    pub fn with_pto_line(mut self, joint: JointHandle, line: ShaftLine) -> Result<Self> {
        self = self.with_pto(joint)?;
        let state = line.turning(0.0);
        self.pto_line = Some((line, state));
        Ok(self)
    }

    /// Stages of the shaft line behind the PTO after the last step.
    pub fn pto_line(&self) -> Option<&[StageState]> {
        self.pto_line.as_ref().map(|(_, state)| state.as_slice())
    }

    /// Body on the suspensions of a vehicle made by [`Vehicle::build`].
    pub fn chassis(&self) -> Option<BodyHandle> {
        self.chassis
    }

    /// Axles of a vehicle made by [`Vehicle::build`].
    pub fn axles(&self) -> &[AxleHandle] {
        &self.axles
    }

    pub fn readout(&self) -> &[WheelReadout] {
        &self.readout
    }

    /// Mean torque the PTO gave its own shaft over the last step (N·m).
    pub fn pto_torque(&self) -> Real {
        if self.drive_time > 0.0 {
            self.pto_impulse / self.drive_time
        } else {
            0.0
        }
    }

    /// Applies `input` and advances `world` by `dt`, solving the powertrain on every substep.
    pub fn step(&mut self, world: &mut RigidWorld, input: VehicleInput, dt: Real) -> Result<()> {
        self.apply(world, input, dt)?;
        if self.powertrain.is_none() {
            return world.step(dt);
        }
        world.step_with_forces(
            dt,
            |_, _| false,
            |_, state, h, wrenches| self.drive(state, h, wrenches),
        )
    }

    /// Writes this step's brake and steer commands into the world and latches
    /// the throttle and wheel shafts for [`Vehicle::drive`].
    pub fn apply(&mut self, world: &mut RigidWorld, input: VehicleInput, dt: Real) -> Result<()> {
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(Error::Solver("vehicle step needs a positive dt".into()));
        }
        let kinematics = self
            .wheels
            .iter()
            .map(|w| wheel_kinematics(world, w.body))
            .collect::<Result<Vec<_>>>()?;
        self.shafts = kinematics.iter().map(|k| k.shaft).collect();
        for (shaft, body) in self.shafts.iter_mut().zip(&self.reactions) {
            shaft.reaction = match *body {
                Some(body) => Some(
                    world
                        .scene
                        .body_index(body)
                        .ok_or_else(|| Error::Build("vehicle body is not in the scene".into()))?
                        .index(),
                ),
                None => None,
            };
        }
        self.throttle = input.throttle;
        self.drive_impulse.fill(0.0);
        self.drive_time = 0.0;
        self.pto_shaft = match self.pto_joint {
            Some(joint) => Some(joint_shaft(world, joint, 1.0)?),
            None => None,
        };
        self.pto_engagement = input.pto.clamp(0.0, 1.0);
        if let Some(power) = &mut self.powertrain {
            power.state.stroke = input.stroke;
        }
        self.pto_impulse = 0.0;
        let steer = input
            .steer
            .clamp(-self.steering.max_angle, self.steering.max_angle);
        for steer_rack in &self.racks {
            let travel = steer_rack.travel(steer);
            steer_rack.rack.set_position(world, travel)?;
        }
        let pedal = input.brake.clamp(0.0, 1.0);
        for (i, (wheel, k)) in self.wheels.iter().zip(&kinematics).enumerate() {
            let desc = world
                .wheels
                .descriptor(wheel.body)
                .ok_or_else(|| Error::Build("vehicle wheel is not a registered wheel".into()))?;
            let spin_joint = desc.spin_joint;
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
            if self.racks.iter().any(|r| r.wheel == i || r.wheel + 1 == i) {
                steer_angle = steer;
            }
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
                drive_torque: 0.0,
                brake_torque: brake,
                abs_pressure: pressure,
                steer_angle,
            };
        }
        Ok(())
    }

    /// Advances the powertrain over one world substep of length `dt` and adds the
    /// drive couple of each wheel and its carrier to `wrenches`.
    ///
    /// Call from the force callback of [`RigidWorld::step_with_forces`] after
    /// [`Vehicle::apply`]; the shaft load is the axle torque already in `wrenches`,
    /// so the coupling is solved against the tyre forces of the same substep. Each
    /// brake enters as its velocity motor: an implicit damper while it holds the
    /// wheel, its full torque once the wheel slips through it.
    pub fn drive(
        &mut self,
        state: &molla_sim::State,
        dt: Real,
        wrenches: &mut [SpatialVector],
    ) -> Result<()> {
        let Some(power) = &mut self.powertrain else {
            return Ok(());
        };
        if self.shafts.len() != self.wheels.len() {
            return Err(Error::Solver("vehicle drive needs apply first".into()));
        }
        let poses = state.body_q.host()?;
        let twists = state.body_qd.host()?;
        let bodies = poses.len().min(twists.len()).min(wrenches.len());
        if self.shafts.iter().chain(&self.pto_shaft).any(|s| {
            s.body >= bodies
                || [s.parent, s.reaction]
                    .iter()
                    .flatten()
                    .any(|&p| p >= bodies)
        }) {
            return Err(Error::Solver(
                "vehicle shaft outside the world state".into(),
            ));
        }
        let axles: Vec<Vec3> = self
            .shafts
            .iter()
            .map(|s| poses[s.body].rotation * s.local_axle)
            .collect();
        let shafts: Vec<WheelShaft> = self
            .shafts
            .iter()
            .zip(&axles)
            .zip(&self.readout)
            .map(|((s, &axle), readout)| {
                let carrier = s.parent.map_or(Vec3::ZERO, |p| twists[p].angular);
                let speed = (twists[s.body].angular - carrier).dot(axle);
                let load = wrenches[s.body].angular.dot(axle);
                let mut shaft = braked_shaft(speed, s.inertia, load, readout.brake_torque, dt);
                if let Some(r) = s.reaction {
                    shaft.speed = (twists[s.body].angular - twists[r].angular).dot(axle);
                }
                shaft
            })
            .collect();
        let pto_axle = self
            .pto_shaft
            .map(|s| (s, poses[s.body].rotation * s.local_axle));
        let tool = pto_axle.map(|(s, axle)| {
            let carrier = s.parent.map_or(Vec3::ZERO, |p| twists[p].angular);
            WheelShaft {
                speed: (twists[s.body].angular - carrier).dot(axle),
                inertia: s.inertia,
                load: wrenches[s.body].angular.dot(axle),
            }
        });
        let pto = tool.map(|tool| PtoDrive {
            engagement: self.pto_engagement,
            shaft: match &self.pto_line {
                Some((line, state)) => line.as_shaft(state, &tool, dt),
                None => tool,
            },
        });
        let mut torques = vec![0.0; shafts.len()];
        power.driveline.step(
            &mut power.state,
            self.throttle,
            &shafts,
            pto,
            dt,
            &mut torques,
        );
        self.drive_time += dt;
        if let (Some((s, axle)), Some(tool)) = (pto_axle, tool) {
            let given = power.state.pto_torque;
            self.pto_impulse += given * dt;
            let torque = match &mut self.pto_line {
                Some((line, state)) => line.step(state, given, &tool, dt),
                None => given,
            };
            wrenches[s.body].angular += axle * torque;
            if let Some(p) = s.parent {
                wrenches[p].angular -= axle * torque;
            }
        }
        for (i, (s, &axle)) in self.shafts.iter().zip(&axles).enumerate() {
            wrenches[s.body].angular += axle * torques[i];
            if let Some(p) = s.reaction.or(s.parent) {
                wrenches[p].angular -= axle * torques[i];
            }
            self.drive_impulse[i] += torques[i] * dt;
            self.readout[i].drive_torque = self.drive_impulse[i] / self.drive_time;
        }
        Ok(())
    }
}

/// Spin, ground speed, slip and the shaft of one wheel.
fn wheel_kinematics(world: &RigidWorld, body: BodyHandle) -> Result<Kinematics> {
    let scene = &world.scene;
    let missing = || Error::Build("vehicle wheel is not a registered wheel".into());
    let desc = world.wheels.descriptor(body).ok_or_else(missing)?;
    let shaft = joint_shaft(world, desc.spin_joint, desc.spin_sign)?;
    let pose = scene.body_pose(body)?;
    let axle = pose.rotation * shaft.local_axle;
    let velocity = scene.body_velocity(body)?;
    let parent_rate = match scene.joint(desc.spin_joint).and_then(|j| j.parent) {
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
    Ok(Kinematics {
        spin: (velocity.angular - parent_rate).dot(axle),
        ground_speed,
        slip_ratio,
        shaft,
    })
}

/// Shaft of the child body of a revolute or D6 joint about the joint axis
/// times `sign`.
fn joint_shaft(world: &RigidWorld, joint: JointHandle, sign: Real) -> Result<Shaft> {
    let scene = &world.scene;
    let missing = || Error::Build("shaft joint or its bodies are not in the scene".into());
    let desc = scene.joint(joint).ok_or_else(missing)?;
    let model = scene.model();
    let index = scene.joint_index(joint).ok_or_else(missing)?.index();
    let body = scene.body_index(desc.child).ok_or_else(missing)?.index();
    let pose = scene.body_pose(desc.child)?;
    let axle = wheel_axle(model, index, pose.rotation)? * sign;
    let local_axle = pose.rotation.inverse() * axle;
    let parent = match desc.parent {
        Some(p) => Some(scene.body_index(p).ok_or_else(missing)?.index()),
        None => None,
    };
    Ok(Shaft {
        body,
        parent,
        reaction: None,
        local_axle,
        inertia: local_axle.dot(model.body_inertia.host()?[body] * local_axle),
    })
}

/// Wheel shaft with its brake, a velocity motor capped at `brake`: while it
/// holds the wheel it is the implicit damper `brake / BRAKE_SLIP_SPEED`, and
/// once the wheel slips through it the full brake torque against the spin.
fn braked_shaft(speed: Real, inertia: Real, load: Real, brake: Real, dt: Real) -> WheelShaft {
    if speed.abs() < BRAKE_SLIP_SPEED {
        let damping = brake / BRAKE_SLIP_SPEED;
        WheelShaft {
            speed,
            inertia: inertia + dt * damping,
            load: load - damping * speed,
        }
    } else {
        WheelShaft {
            speed,
            inertia,
            load: load - brake * speed.signum(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn free_step(s: WheelShaft, dt: Real) -> Real {
        s.speed + dt * s.load / s.inertia
    }

    #[test]
    fn braked_shaft_steps_as_the_brake_motor() {
        let (inertia, load, brake, dt) = (1.2, 300.0, 8000.0, 1.0 / 480.0);
        let damping = brake / BRAKE_SLIP_SPEED;
        for speed in [0.0, 0.012, -0.019] {
            let held = free_step(braked_shaft(speed, inertia, load, brake, dt), dt);
            let implicit = (inertia * speed + dt * load) / (inertia + dt * damping);
            assert!((held - implicit).abs() < 1e-15, "held {held} vs {implicit}");
        }
        for speed in [0.5, -3.0] {
            let slipping = free_step(braked_shaft(speed, inertia, load, brake, dt), dt);
            let capped = speed + dt * (load - brake * speed.signum()) / inertia;
            assert!((slipping - capped).abs() < 1e-12, "{slipping} vs {capped}");
        }
        let free = free_step(braked_shaft(0.01, inertia, load, 0.0, dt), dt);
        assert_eq!(free, 0.01 + dt * load / inertia);
    }
}
