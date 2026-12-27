//! Engines that turn the crank of a driveline: a torque curve, or cylinders
//! resolved over the crank angle.

use crate::driveline::Engine;
#[cfg(feature = "combustion")]
use molla_combustion::{CombustionEngine, Controls, EngineState};
use molla_math::Real;

/// Engine of a driveline.
#[derive(Clone, Debug, PartialEq)]
pub enum EngineModel {
    /// Steady torque from a table.
    Curve(Engine),
    /// Torque from the gas pressure in every cylinder.
    #[cfg(feature = "combustion")]
    Cylinders(Box<CombustionEngine>),
}

/// Running state of an [`EngineModel`] beside its speed.
#[derive(Clone, Debug, PartialEq)]
pub enum EngineRun {
    Curve,
    #[cfg(feature = "combustion")]
    Cylinders(Box<EngineState>),
}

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

impl EngineModel {
    /// The torque curve engine, if it is one.
    pub fn curve(&self) -> Option<&Engine> {
        match self {
            Self::Curve(engine) => Some(engine),
            #[cfg(feature = "combustion")]
            Self::Cylinders(_) => None,
        }
    }

    /// Idle speed, rad/s.
    pub fn idle(&self) -> Real {
        match self {
            Self::Curve(engine) => engine.idle,
            #[cfg(feature = "combustion")]
            Self::Cylinders(engine) => engine.idle,
        }
    }

    /// Highest speed, rad/s.
    pub fn redline(&self) -> Real {
        match self {
            Self::Curve(engine) => engine.redline,
            #[cfg(feature = "combustion")]
            Self::Cylinders(engine) => engine.redline,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        match self {
            Self::Curve(engine) => engine.validate(),
            #[cfg(feature = "combustion")]
            Self::Cylinders(engine) => engine.validate(),
        }
    }

    /// State of the engine before its first step.
    pub fn start(&self) -> EngineRun {
        match self {
            Self::Curve(_) => EngineRun::Curve,
            #[cfg(feature = "combustion")]
            Self::Cylinders(engine) => EngineRun::Cylinders(Box::new(EngineState::resting(engine))),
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
        #[cfg(not(feature = "combustion"))]
        let _ = (run, dt);
        match self {
            Self::Curve(engine) => CrankDrive {
                torque: engine.torque(speed, throttle),
                inertia: engine.inertia,
            },
            #[cfg(feature = "combustion")]
            Self::Cylinders(engine) => {
                if matches!(run, EngineRun::Curve) {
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
        }
    }
}
