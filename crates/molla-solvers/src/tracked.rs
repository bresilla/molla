//! Skid-steer tracked machine on [`RigidWorld`]: a driveline drives both
//! sprockets through its differential, and a steering drive adds an equal and
//! opposite sprocket couple that holds the commanded speed difference between
//! the tracks. Both are solved on every world substep against the track
//! reaction torque of that substep.

use crate::rigid_world::RigidWorld;
use crate::vehicle::Powertrain;
use molla_core::{Error, Result};
use molla_math::{Real, SpatialVector, Vec3};
use molla_sim::runtime::BodyHandle;
use molla_vehicle::{Driveline, DrivelineState, Gear, WheelShaft};

/// Driver commands for one step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrackedInput {
    /// Throttle in [0, 1].
    pub throttle: Real,
    /// Right minus left sprocket speed the steering drive holds (rad/s).
    pub turn: Real,
}

/// Steering drive between the two sprockets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SteeringDrive {
    /// Largest couple on each sprocket (N·m).
    pub max_torque: Real,
}

/// Per-track state of the last step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrackReadout {
    /// Sprocket speed relative to the carrier (rad/s).
    pub spin: Real,
    /// Mean sprocket torque from driveline and steering over the substeps (N·m).
    pub torque: Real,
    /// Mean steering couple on this sprocket over the substeps (N·m).
    pub steering: Real,
}

#[derive(Clone, Copy, Debug)]
struct Shaft {
    rotor: usize,
    carrier: usize,
    /// Sprocket axle in the carrier frame.
    local_axle: Vec3,
    inertia: Real,
}

/// Left and right tracks registered with [`RigidWorld::tracks`], driven together.
#[derive(Clone, Debug)]
pub struct TrackedVehicle {
    /// Left and right sprocket bodies.
    pub sprockets: [BodyHandle; 2],
    pub steering: SteeringDrive,
    pub powertrain: Option<Powertrain>,
    shafts: Vec<Shaft>,
    input: TrackedInput,
    impulse: [[Real; 2]; 2],
    time: Real,
    readout: [TrackReadout; 2],
    /// Sprocket torques of the last substep.
    last: [Real; 2],
}

impl TrackedVehicle {
    pub fn new(sprockets: [BodyHandle; 2], steering: SteeringDrive) -> Self {
        Self {
            sprockets,
            steering,
            powertrain: None,
            shafts: Vec::new(),
            input: TrackedInput::default(),
            impulse: [[0.0; 2]; 2],
            time: 0.0,
            readout: [TrackReadout::default(); 2],
            last: [0.0; 2],
        }
    }

    /// Adds a driveline whose differential outputs 0 and 1 are the left and right sprockets.
    pub fn with_driveline(
        mut self,
        driveline: Driveline,
        gear: Gear,
        automatic: bool,
    ) -> Result<Self> {
        driveline.validate(2).map_err(|e| Error::Build(e.into()))?;
        let state = DrivelineState::idling(&driveline.engine, gear, automatic);
        self.powertrain = Some(Powertrain { driveline, state });
        Ok(self)
    }

    pub fn readout(&self) -> &[TrackReadout; 2] {
        &self.readout
    }

    /// Applies `input` and advances `world` by `dt` with drive and steering solved on every substep.
    pub fn step(&mut self, world: &mut RigidWorld, input: TrackedInput, dt: Real) -> Result<()> {
        self.apply(world, input, dt)?;
        world.step_with_forces(
            dt,
            |_, _| false,
            |_, state, h, wrenches| self.drive(state, h, wrenches),
        )
    }

    /// Latches the input and both sprocket shafts for [`TrackedVehicle::drive`]
    /// and gives the tracks the sprocket torques of the last substep as their
    /// expected drive.
    pub fn apply(&mut self, world: &mut RigidWorld, input: TrackedInput, dt: Real) -> Result<()> {
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(Error::Solver("tracked step needs a positive dt".into()));
        }
        let scene = &world.scene;
        let missing = || Error::Build("tracked sprocket is not a registered track".into());
        let model = scene.model();
        let inertias = model.body_inertia.host()?;
        let mut shafts = Vec::with_capacity(2);
        for (side, &sprocket) in self.sprockets.iter().enumerate() {
            let desc = world.tracks.descriptor(sprocket).ok_or_else(missing)?;
            if self.powertrain.is_some() && desc.motor.max_torque > 0.0 {
                return Err(Error::Build(
                    "a driveline track needs a TrackMotor with zero max_torque".into(),
                ));
            }
            let rotor = scene.body_index(sprocket).ok_or_else(missing)?.index();
            let carrier = scene.body_index(desc.carrier).ok_or_else(missing)?.index();
            let axle = desc.local_axle.normalize_or_zero();
            let rotor_pose = scene.body_pose(sprocket)?;
            let carrier_pose = scene.body_pose(desc.carrier)?;
            let local = rotor_pose.rotation.inverse() * (carrier_pose.rotation * axle);
            let spin = (scene.body_velocity(sprocket)?.angular
                - scene.body_velocity(desc.carrier)?.angular)
                .dot(carrier_pose.rotation * axle);
            self.readout[side].spin = spin;
            shafts.push(Shaft {
                rotor,
                carrier,
                local_axle: axle,
                inertia: local.dot(inertias[rotor] * local),
            });
        }
        for (side, &sprocket) in self.sprockets.iter().enumerate() {
            world.tracks.set_drive_torque(sprocket, self.last[side])?;
        }
        self.shafts = shafts;
        self.input = input;
        self.impulse = [[0.0; 2]; 2];
        self.time = 0.0;
        Ok(())
    }

    /// Advances driveline and steering over one world substep of length `dt` and
    /// adds each sprocket couple with its carrier to `wrenches`.
    ///
    /// Call from the force callback of [`RigidWorld::step_with_forces`] after
    /// [`TrackedVehicle::apply`]; the sprocket load is the track reaction torque
    /// already in `wrenches` for the same substep.
    pub fn drive(
        &mut self,
        state: &molla_sim::State,
        dt: Real,
        wrenches: &mut [SpatialVector],
    ) -> Result<()> {
        if self.shafts.len() != 2 {
            return Err(Error::Solver("tracked drive needs apply first".into()));
        }
        let poses = state.body_q.host()?;
        let twists = state.body_qd.host()?;
        let bodies = poses.len().min(twists.len()).min(wrenches.len());
        if self
            .shafts
            .iter()
            .any(|s| s.rotor >= bodies || s.carrier >= bodies)
        {
            return Err(Error::Solver(
                "tracked shaft outside the world state".into(),
            ));
        }
        let axles =
            [0, 1].map(|i| poses[self.shafts[i].carrier].rotation * self.shafts[i].local_axle);
        let shafts = [0, 1].map(|i| {
            let s = self.shafts[i];
            WheelShaft {
                speed: (twists[s.rotor].angular - twists[s.carrier].angular).dot(axles[i]),
                inertia: s.inertia,
                load: wrenches[s.rotor].angular.dot(axles[i]),
            }
        });
        let mut torques = [0.0; 2];
        if let Some(power) = &mut self.powertrain {
            power.driveline.step(
                &mut power.state,
                self.input.throttle,
                &shafts,
                None,
                dt,
                &mut torques,
            );
        }
        let [l, r] = shafts;
        let gap = self.input.turn
            - (r.speed - l.speed)
            - dt * ((torques[1] + r.load) / r.inertia - (torques[0] + l.load) / l.inertia);
        let cap = self.steering.max_torque.max(0.0);
        let steer = (gap / (dt * (1.0 / l.inertia + 1.0 / r.inertia))).clamp(-cap, cap);
        let couple = [-steer, steer];
        self.time += dt;
        for i in 0..2 {
            let torque = torques[i] + couple[i];
            let s = self.shafts[i];
            wrenches[s.rotor].angular += axles[i] * torque;
            wrenches[s.carrier].angular -= axles[i] * torque;
            self.last[i] = torque;
            self.impulse[i][0] += torque * dt;
            self.impulse[i][1] += couple[i] * dt;
            self.readout[i].torque = self.impulse[i][0] / self.time;
            self.readout[i].steering = self.impulse[i][1] / self.time;
        }
        Ok(())
    }
}
