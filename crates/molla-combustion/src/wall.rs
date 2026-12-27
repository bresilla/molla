//! Heat transfer from the gas to the cylinder walls, and engine friction.

use molla_math::Real;

/// Heat transfer coefficient of the gas in a cylinder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HeatTransfer {
    Adiabatic,
    /// Gas speed from the piston and from the pressure rise of combustion.
    Woschni,
    /// Fitted to direct-injection diesel engines.
    Hohenberg,
}

/// Gas state and surroundings a heat transfer coefficient depends on.
#[derive(Clone, Copy, Debug)]
pub struct Exchange {
    pub pressure: Real,
    pub temperature: Real,
    pub volume: Real,
    pub bore: Real,
    pub piston_speed: Real,
    /// A valve is open.
    pub open: bool,
    /// `V_s T / (p V)` when the intake valve closed, m³·K/J.
    pub trapped: Real,
    /// Pressure above the motored pressure since ignition.
    pub excess: Real,
}

impl HeatTransfer {
    /// Coefficient in W/(m²·K).
    pub fn coefficient(&self, x: &Exchange) -> Real {
        match self {
            Self::Adiabatic => 0.0,
            Self::Woschni => {
                let swept = if x.open { 6.18 } else { 2.28 } * x.piston_speed;
                let speed = swept + 3.24e-3 * x.trapped * x.excess.max(0.0);
                3.26 * x.bore.powf(-0.2)
                    * (x.pressure * 1e-3 * speed).powf(0.8)
                    * x.temperature.powf(-0.55)
            }
            Self::Hohenberg => {
                130.0
                    * x.volume.powf(-0.06)
                    * (x.pressure * 1e-5 * (x.piston_speed + 1.4)).powf(0.8)
                    * x.temperature.powf(-0.4)
            }
        }
    }
}

/// Cylinder walls at one temperature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wall {
    pub law: HeatTransfer,
    pub temperature: Real,
    /// Factor on the coefficient, one for the published law.
    pub scale: Real,
}

/// Chen-Flynn friction: mean effective pressure
/// `constant + peak p_max + linear v + square v²` at mean piston speed `v`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Friction {
    pub constant: Real,
    pub peak: Real,
    pub linear: Real,
    pub square: Real,
}

impl Friction {
    pub const NONE: Self = Self {
        constant: 0.0,
        peak: 0.0,
        linear: 0.0,
        square: 0.0,
    };

    /// Friction mean effective pressure, Pa.
    pub fn pressure(&self, peak: Real, piston_speed: Real) -> Real {
        self.constant + self.peak * peak + piston_speed * (self.linear + piston_speed * self.square)
    }
}
