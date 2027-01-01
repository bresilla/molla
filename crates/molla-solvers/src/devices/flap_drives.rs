//! A direct-current motor that beats wings up and down through a gear, a crank and springs.
//!
//! The crank asks every flap hinge for `offset + amplitude sin(crank angle)`. A spring stands
//! between the crank and each hinge, the give of rods and spars, so wings in water beat with a
//! smaller stroke than in air. The reaction of the springs turns back on the crank.

use std::collections::BTreeMap;

use molla_core::{Error, Result};
use molla_math::{Real, SpatialVector, Vec3};
use molla_sim::runtime::{JointHandle, RigidScene};
use molla_sim::{JointType, State};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FlapDriveId(pub u64);

/// Motor, gear, crank and springs.
#[derive(Clone, Debug, PartialEq)]
pub struct FlapDriveSpec {
    /// Revolute flap hinges; a positive angle lifts the wing.
    pub hinges: Vec<JointHandle>,
    /// Stroke to each side and its middle (rad).
    pub amplitude: Real,
    pub offset: Real,
    /// Spring (N m/rad) and damper (N m s/rad) between the crank and each hinge.
    pub stiffness: Real,
    pub damping: Real,
    /// Battery voltage (V), resistance of battery, controller and winding (ohm), and largest
    /// current (A).
    pub voltage: Real,
    pub resistance: Real,
    pub max_current: Real,
    /// Torque constant (N m/A), the same as the voltage per speed (V s/rad), and the current
    /// that friction takes (A).
    pub torque_constant: Real,
    pub idle_current: Real,
    /// Inertia of the rotor (kg m^2), turns of the motor per turn of the crank, and share of the
    /// torque that passes the gear.
    pub rotor_inertia: Real,
    pub gear: Real,
    pub gear_efficiency: Real,
}

/// A drive over the last step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlapDriveReading {
    /// Crank angle (rad) and speed (rad/s) at the end of the step.
    pub angle: Real,
    pub speed: Real,
    /// Mean motor current (A) and mean power taken from the battery (W).
    pub current: Real,
    pub electric_power: Real,
    /// Mean power given to the wings (W).
    pub wing_power: Real,
}

#[derive(Clone)]
struct Drive {
    spec: FlapDriveSpec,
    throttle: Real,
    brake: bool,
    reading: FlapDriveReading,
}

/// Flap drives of a rigid world.
#[derive(Clone, Default)]
pub struct FlapDrives {
    next: u64,
    drives: BTreeMap<FlapDriveId, Drive>,
}

impl FlapDrives {
    pub fn insert(&mut self, scene: &RigidScene, spec: FlapDriveSpec) -> Result<FlapDriveId> {
        for hinge in &spec.hinges {
            if scene.joint(*hinge).map(|j| j.kind) != Some(JointType::Revolute) {
                return Err(Error::Build("a flap drive needs revolute hinges".into()));
            }
        }
        let positive = [
            spec.voltage,
            spec.resistance,
            spec.max_current,
            spec.torque_constant,
            spec.rotor_inertia,
            spec.gear,
            spec.gear_efficiency,
        ];
        let others = [
            spec.amplitude,
            spec.stiffness,
            spec.damping,
            spec.idle_current,
        ];
        if positive.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || others.iter().any(|v| !v.is_finite() || *v < 0.0)
            || !spec.offset.is_finite()
            || spec.gear_efficiency > 1.0
        {
            return Err(Error::Build("flap drive values are out of range".into()));
        }
        self.next += 1;
        let id = FlapDriveId(self.next);
        self.drives.insert(
            id,
            Drive {
                spec,
                throttle: 0.0,
                brake: true,
                reading: FlapDriveReading::default(),
            },
        );
        Ok(id)
    }

    pub fn remove(&mut self, id: FlapDriveId) -> bool {
        self.drives.remove(&id).is_some()
    }

    /// Runs the motor at a share of the battery voltage, from 0 to 1.
    pub fn set_throttle(&mut self, id: FlapDriveId, throttle: Real) -> Result<()> {
        if !throttle.is_finite() {
            return Err(Error::Build("flap throttle must be finite".into()));
        }
        let drive = self.drive(id)?;
        drive.throttle = throttle.clamp(0.0, 1.0);
        drive.brake = false;
        Ok(())
    }

    /// Shorts the motor, which then resists turning.
    pub fn brake(&mut self, id: FlapDriveId) -> Result<()> {
        self.drive(id)?.brake = true;
        Ok(())
    }

    fn drive(&mut self, id: FlapDriveId) -> Result<&mut Drive> {
        self.drives
            .get_mut(&id)
            .ok_or_else(|| Error::Build("no such flap drive".into()))
    }

    pub fn reading(&self, id: FlapDriveId) -> Option<FlapDriveReading> {
        self.drives.get(&id).map(|d| d.reading)
    }

    pub fn is_empty(&self) -> bool {
        self.drives.is_empty()
    }

    pub(crate) fn before_step(&mut self) {
        for drive in self.drives.values_mut() {
            drive.reading = FlapDriveReading {
                angle: drive.reading.angle,
                speed: drive.reading.speed,
                ..Default::default()
            };
        }
    }

    /// Turns every crank over `sub_dt` and adds the torques of its springs.
    pub(crate) fn apply(
        &mut self,
        scene: &RigidScene,
        state: &State,
        wrenches: &mut [SpatialVector],
        sub_dt: Real,
        weight: Real,
    ) -> Result<()> {
        for drive in self.drives.values_mut() {
            let (spec, reading) = (&drive.spec, &mut drive.reading);
            let (sin, cos) = reading.angle.sin_cos();
            let lever = spec.amplitude * cos;
            let mut back = 0.0;
            for hinge in &spec.hinges {
                let Some(hinge) = Hinge::at(scene, state, *hinge)? else {
                    continue;
                };
                let torque = spec.stiffness * (spec.offset + spec.amplitude * sin - hinge.angle)
                    + spec.damping * (lever * reading.speed - hinge.rate);
                wrenches[hinge.child].angular += hinge.axis * torque;
                if let Some(parent) = hinge.parent {
                    wrenches[parent].angular -= hinge.axis * torque;
                }
                back += torque * lever;
                reading.wing_power += torque * hinge.rate * weight;
            }
            // Motor torque with the back voltage at the end of the substep.
            let turn = spec.torque_constant * spec.gear;
            let volts = if drive.brake {
                0.0
            } else {
                spec.voltage * drive.throttle
            };
            let inertia = spec.rotor_inertia * spec.gear * spec.gear;
            let drag = turn * turn * spec.gear_efficiency / spec.resistance;
            let push = turn * spec.gear_efficiency * volts / spec.resistance - back;
            let free = (reading.speed + sub_dt * push / inertia) / (1.0 + sub_dt * drag / inertia);
            // Only a shorted motor passes current against the battery.
            let least = if drive.brake { -spec.max_current } else { 0.0 };
            let current = ((volts - turn * free) / spec.resistance).clamp(least, spec.max_current);
            let speed =
                reading.speed + sub_dt * (turn * spec.gear_efficiency * current - back) / inertia;
            let friction = sub_dt * turn * spec.idle_current / inertia;
            reading.speed = speed - speed.clamp(-friction, friction);
            reading.angle += sub_dt * reading.speed;
            reading.current += current * weight;
            reading.electric_power += volts * current * weight;
        }
        Ok(())
    }
}

/// A revolute tree joint in the world: axis, bodies, angle and rate.
struct Hinge {
    axis: Vec3,
    parent: Option<usize>,
    child: usize,
    angle: Real,
    rate: Real,
}

impl Hinge {
    fn at(scene: &RigidScene, state: &State, joint: JointHandle) -> Result<Option<Self>> {
        let (Some(desc), Some(index)) = (scene.joint(joint), scene.joint_index(joint)) else {
            return Ok(None);
        };
        let Some(child) = scene.body_index(desc.child) else {
            return Ok(None);
        };
        let model = scene.model();
        let coord = model.joint_coord_offset.host()?[index.index()] as usize;
        let dof = model.joint_dof_offset.host()?[index.index()] as usize;
        let pose = state.body_q.host()?[child.index()];
        let parent = desc.parent.and_then(|p| scene.body_index(p));
        Ok(Some(Self {
            axis: pose.rotation * (desc.frame_child.rotation * desc.axis.normalize()),
            parent: parent.map(|p| p.index()),
            child: child.index(),
            angle: state.joint_q.host()?[coord],
            rate: state.joint_qd.host()?[dof],
        }))
    }
}
