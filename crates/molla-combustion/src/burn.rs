//! Burnt fraction of a charge over the crank angle.

use crate::gas::{Gas, MOLAR};
use molla_math::Real;
use std::f64::consts::PI;

/// Wiebe burning: `x = 1 - exp(-a s^(m+1))` over `s` in [0, 1], scaled to end at one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wiebe {
    pub a: Real,
    pub m: Real,
}

impl Wiebe {
    /// Burnt fraction at the share `s` of the burning duration.
    pub fn burnt(&self, s: Real) -> Real {
        let s = s.clamp(0.0, 1.0);
        (-self.a * s.powf(self.m + 1.0)).exp_m1() / (-self.a).exp_m1()
    }

    /// Share of the duration at which half the charge is burnt.
    pub fn half(&self) -> Real {
        let y = -(0.5 * (-self.a).exp_m1()).ln_1p() / self.a;
        y.powf(1.0 / (self.m + 1.0))
    }
}

/// When burning starts in a spark-ignition engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SparkTiming {
    /// Burning starts at this cylinder angle.
    Start(Real),
    /// Half the charge is burnt at this cylinder angle.
    Half(Real),
}

/// Spark ignition of a premixed charge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spark {
    pub timing: SparkTiming,
    pub wiebe: Wiebe,
    /// Crank angle of burning at the crank speed `reference`.
    pub duration: Real,
    pub reference: Real,
    /// Growth of the duration with a power of the crank speed.
    pub exponent: Real,
    /// Air over stoichiometric air of the mixture.
    pub excess_air: Real,
    /// Share of the burnable fuel that burns.
    pub completeness: Real,
}

impl Spark {
    /// Start and length of burning at a crank speed.
    pub fn window(&self, speed: Real) -> [Real; 2] {
        let ratio = (speed / self.reference).max(0.1);
        let duration = self.duration * ratio.powf(self.exponent);
        let start = match self.timing {
            SparkTiming::Start(angle) => angle,
            SparkTiming::Half(angle) => angle - self.wiebe.half() * duration,
        };
        [start, duration]
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        let positive = [
            self.wiebe.a,
            self.duration,
            self.reference,
            self.excess_air,
            self.completeness,
        ];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) || self.completeness > 1.0 {
            return Err("spark burning needs positive settings and completeness up to one");
        }
        Ok(())
    }
}

/// Compression ignition of an injected spray, with a droop governor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Diesel {
    /// Cylinder angle where injection starts.
    pub injection: Real,
    /// Largest fuel mass per cylinder and cycle, kg, and the angle it takes.
    pub full: Real,
    pub duration: Real,
    /// Largest fuel to air ratio over the stoichiometric one.
    pub smoke_limit: Real,
    /// Crank speed held at full lever, rad/s.
    pub rated: Real,
    /// Rise of the crank speed from full fuel to none, over the held speed.
    pub droop: Real,
    pub completeness: Real,
}

impl Diesel {
    /// Fuel mass of one injection at a lever position, crank speed and trapped air.
    pub fn charge(&self, gas: &Gas, idle: Real, lever: Real, speed: Real, air: Real) -> Real {
        let held = idle + lever.clamp(0.0, 1.0) * (self.rated - idle);
        let rack = (1.0 + (held - speed) / (self.droop * held)).clamp(0.0, 1.0);
        (rack * self.full).min(self.smoke_limit * air / gas.air_fuel)
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        let positive = [
            self.full,
            self.duration,
            self.smoke_limit,
            self.rated,
            self.droop,
            self.completeness,
        ];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) || self.completeness > 1.0 {
            return Err("diesel injection needs positive settings and completeness up to one");
        }
        Ok(())
    }
}

/// Ignition delay of a diesel spray in crank angle at pressure `p`, temperature
/// `t`, mean piston speed and cetane number (Hardenberg and Hase).
pub fn ignition_delay(p: Real, t: Real, piston_speed: Real, cetane: Real) -> Real {
    let activation = 618_840.0 / (cetane + 25.0);
    let bar = (p * 1e-5 - 12.4).max(0.1);
    let heat = activation * (1.0 / (MOLAR * t) - 1.0 / 17_190.0);
    let degrees =
        (0.36 + 0.22 * piston_speed) * (heat * (21.2 / bar).powf(0.63)).clamp(-50.0, 50.0).exp();
    degrees.to_radians()
}

/// Burnt fraction of a diesel spray: a premixed and a mixing-controlled part,
/// after Watson, Pilley and Marzouk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DieselBurn {
    premixed: Real,
    k: [Real; 3],
}

impl DieselBurn {
    /// Crank angle over which the shape functions run.
    pub const DURATION: Real = 125.0 * PI / 180.0;
    const SPIKE: Real = 5000.0;

    pub(crate) fn numbers(&self) -> [Real; 4] {
        let [a, b, c] = self.k;
        [self.premixed, a, b, c]
    }

    pub(crate) fn of_numbers([premixed, a, b, c]: [Real; 4]) -> Self {
        let k = [a, b, c];
        Self { premixed, k }
    }

    /// Shape for a fuel to air ratio over the stoichiometric one, an ignition
    /// delay in s and a crank speed in rad/s.
    pub fn new(richness: Real, delay: Real, speed: Real) -> Self {
        let (phi, ms) = (richness.max(0.05), (delay * 1e3).max(0.05));
        let rpm = speed * 30.0 / PI;
        let premixed = (1.0 - 0.926 * phi.powf(0.37) / ms.powf(0.26)).clamp(0.0, 1.0);
        let k3 = 14.2 / phi.powf(0.644);
        Self {
            premixed,
            k: [
                2.0 + 1.25e-8 * (ms * rpm).powf(2.4),
                k3,
                0.79 * k3.powf(0.25),
            ],
        }
    }

    /// Share of the fuel that burns premixed.
    pub fn premixed(&self) -> Real {
        self.premixed
    }

    /// Burnt fraction at an angle after ignition.
    pub fn burnt(&self, angle: Real) -> Real {
        let s = (angle / Self::DURATION).clamp(0.0, 1.0);
        let [k1, k3, k4] = self.k;
        let premixed = 1.0 - (1.0 - s.powf(k1)).powf(Self::SPIKE);
        let mixing = (-k3 * s.powf(k4)).exp_m1() / (-k3).exp_m1();
        self.premixed * premixed + (1.0 - self.premixed) * mixing
    }
}
