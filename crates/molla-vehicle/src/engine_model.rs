//! Engines that turn the crank of a driveline: a torque curve, cylinders
//! resolved over the crank angle, or an electric motor with its battery.

use crate::driveline::Engine;
#[cfg(feature = "combustion")]
use molla_combustion::{CombustionEngine, Controls, EngineState};
#[cfg(feature = "electric")]
use molla_electric::{DriveState, ElectricDrive, Machine, MachineState, Supply};
use molla_math::Real;

/// Engine of a driveline.
#[derive(Clone, Debug, PartialEq)]
pub enum EngineModel {
    /// Steady torque from a table.
    Curve(Engine),
    /// Torque from the gas pressure in every cylinder.
    #[cfg(feature = "combustion")]
    Cylinders(Box<CombustionEngine>),
    /// Torque from the currents of a motor; a negative throttle brakes with it.
    #[cfg(feature = "electric")]
    Electric(Box<ElectricDrive>),
    /// A motor on a line that it shares with others. Whoever steps the line sets the supply
    /// before each step.
    #[cfg(feature = "electric")]
    Machine(Box<Machine>),
}

/// Running state of an [`EngineModel`] beside its speed.
#[derive(Clone, Debug, PartialEq)]
pub enum EngineRun {
    Curve,
    #[cfg(feature = "combustion")]
    Cylinders(Box<EngineState>),
    #[cfg(feature = "electric")]
    Electric(Box<DriveState>),
    #[cfg(feature = "electric")]
    Machine(Box<Supplied>),
}

/// Motor on a shared line, with what the line offers it now.
#[cfg(feature = "electric")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Supplied {
    pub machine: MachineState,
    pub supply: Supply,
}

#[cfg(feature = "electric")]
impl EngineRun {
    /// State of an electric drive, if it is one.
    pub fn electric(&self) -> Option<&DriveState> {
        match self {
            Self::Electric(state) => Some(state),
            _ => None,
        }
    }

    /// State of a motor on a shared line, if it is one.
    pub fn machine(&self) -> Option<&Supplied> {
        match self {
            Self::Machine(state) => Some(state),
            _ => None,
        }
    }

    pub fn machine_mut(&mut self) -> Option<&mut Supplied> {
        match self {
            Self::Machine(state) => Some(state),
            _ => None,
        }
    }
}

/// Charge fraction and temperature in K of a battery that starts without being told.
#[cfg(feature = "electric")]
const CHARGE: Real = 0.8;
#[cfg(feature = "electric")]
const TEMPERATURE: Real = 298.15;

/// Mean crank torque over a step and the inertia it turns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrankDrive {
    pub torque: Real,
    pub inertia: Real,
}

impl From<Engine> for EngineModel {
    fn from(engine: Engine) -> Self {
        Self::Curve(engine)
    }
}

#[cfg(feature = "combustion")]
impl From<CombustionEngine> for EngineModel {
    fn from(engine: CombustionEngine) -> Self {
        Self::Cylinders(Box::new(engine))
    }
}

#[cfg(feature = "electric")]
impl From<ElectricDrive> for EngineModel {
    fn from(drive: ElectricDrive) -> Self {
        Self::Electric(Box::new(drive))
    }
}

#[cfg(feature = "electric")]
impl From<Machine> for EngineModel {
    fn from(machine: Machine) -> Self {
        Self::Machine(Box::new(machine))
    }
}

impl EngineModel {
    /// The torque curve engine, if it is one.
    pub fn curve(&self) -> Option<&Engine> {
        match self {
            Self::Curve(engine) => Some(engine),
            #[cfg(feature = "combustion")]
            Self::Cylinders(_) => None,
            #[cfg(feature = "electric")]
            Self::Electric(_) | Self::Machine(_) => None,
        }
    }

    /// The electric drive, if it is one.
    #[cfg(feature = "electric")]
    pub fn electric(&self) -> Option<&ElectricDrive> {
        match self {
            Self::Electric(drive) => Some(drive),
            _ => None,
        }
    }

    /// The motor on a shared line, if it is one.
    #[cfg(feature = "electric")]
    pub fn machine(&self) -> Option<&Machine> {
        match self {
            Self::Machine(machine) => Some(machine),
            _ => None,
        }
    }

    /// Idle speed, rad/s.
    pub fn idle(&self) -> Real {
        match self {
            Self::Curve(engine) => engine.idle,
            #[cfg(feature = "combustion")]
            Self::Cylinders(engine) => engine.idle,
            #[cfg(feature = "electric")]
            Self::Electric(_) | Self::Machine(_) => 0.0,
        }
    }

    /// Highest speed, rad/s.
    pub fn redline(&self) -> Real {
        match self {
            Self::Curve(engine) => engine.redline,
            #[cfg(feature = "combustion")]
            Self::Cylinders(engine) => engine.redline,
            #[cfg(feature = "electric")]
            Self::Electric(drive) => drive.motor.fastest,
            #[cfg(feature = "electric")]
            Self::Machine(machine) => machine.motor.fastest,
        }
    }

    /// Lowest speed, rad/s: pistons do not run backwards, a motor does.
    pub(crate) fn lowest(&self) -> Real {
        match self {
            #[cfg(feature = "electric")]
            Self::Electric(drive) => -drive.motor.fastest,
            #[cfg(feature = "electric")]
            Self::Machine(machine) => -machine.motor.fastest,
            _ => 0.0,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        match self {
            Self::Curve(engine) => engine.validate(),
            #[cfg(feature = "combustion")]
            Self::Cylinders(engine) => engine.validate(),
            #[cfg(feature = "electric")]
            Self::Electric(drive) => drive.validate(),
            #[cfg(feature = "electric")]
            Self::Machine(machine) => {
                machine.inverter.validate()?;
                machine.motor.validate()
            }
        }
    }

    /// State of the engine before its first step.
    pub fn start(&self) -> EngineRun {
        match self {
            Self::Curve(_) => EngineRun::Curve,
            #[cfg(feature = "combustion")]
            Self::Cylinders(engine) => EngineRun::Cylinders(Box::new(EngineState::resting(engine))),
            #[cfg(feature = "electric")]
            Self::Electric(drive) => {
                EngineRun::Electric(Box::new(drive.resting(CHARGE, TEMPERATURE)))
            }
            // Without a supply the motor gives no torque.
            #[cfg(feature = "electric")]
            Self::Machine(machine) => EngineRun::Machine(Box::new(Supplied {
                machine: machine.resting(TEMPERATURE),
                supply: Supply {
                    voltage: 1.0,
                    power: [0.0; 2],
                },
            })),
        }
    }

    /// Runs the engine over `dt` at crank speed `speed` and a throttle in [0, 1].
    pub fn advance(
        &self,
        run: &mut EngineRun,
        speed: Real,
        throttle: Real,
        dt: Real,
    ) -> CrankDrive {
        #[cfg(not(any(feature = "combustion", feature = "electric")))]
        let _ = (run, dt);
        match self {
            Self::Curve(engine) => CrankDrive {
                torque: engine.torque(speed, throttle),
                inertia: engine.inertia,
            },
            #[cfg(feature = "combustion")]
            Self::Cylinders(engine) => {
                if !matches!(run, EngineRun::Cylinders(_)) {
                    *run = self.start();
                }
                let EngineRun::Cylinders(state) = run else {
                    unreachable!("the run was started above");
                };
                let step = engine.advance(state, Controls::throttle(throttle), speed, dt);
                CrankDrive {
                    torque: step.torque,
                    inertia: step.inertia,
                }
            }
            #[cfg(feature = "electric")]
            Self::Electric(drive) => {
                if !matches!(run, EngineRun::Electric(_)) {
                    *run = self.start();
                }
                let EngineRun::Electric(state) = run else {
                    unreachable!("the run was started above");
                };
                let step = drive.advance(state, throttle, speed, dt);
                CrankDrive {
                    torque: step.torque,
                    inertia: step.inertia,
                }
            }
            #[cfg(feature = "electric")]
            Self::Machine(machine) => {
                if !matches!(run, EngineRun::Machine(_)) {
                    *run = self.start();
                }
                let EngineRun::Machine(state) = run else {
                    unreachable!("the run was started above");
                };
                let supply = state.supply;
                let step = machine.advance(&mut state.machine, supply, throttle, speed, dt);
                CrankDrive {
                    torque: step.torque,
                    inertia: machine.motor.inertia,
                }
            }
        }
    }
}
