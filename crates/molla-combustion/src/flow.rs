//! Compressible flow through orifices, poppet valves and ports.

use molla_math::Real;
use std::f64::consts::PI;

/// Relative pressure drop below which orifice flow is linear in the drop.
const LINEAR: Real = 0.01;

/// Mass flow through an orifice of effective area `area` from a gas at rest at
/// pressure `p` and temperature `t` into pressure `back <= p`, kg/s. The flow is
/// isentropic to the throat and sonic there below the critical pressure ratio.
pub fn orifice(area: Real, p: Real, t: Real, r: Real, gamma: Real, back: Real) -> Real {
    let scale = area * p / (r * t).sqrt();
    let critical = (2.0 / (gamma + 1.0)).powf(gamma / (gamma - 1.0));
    let ratio = back / p;
    if ratio <= critical {
        let power = (gamma + 1.0) / (2.0 * (gamma - 1.0));
        return scale * gamma.sqrt() * (2.0 / (gamma + 1.0)).powf(power);
    }
    let subsonic = |x: Real| {
        let y = x.powf(1.0 / gamma);
        y * (2.0 * gamma / (gamma - 1.0) * (1.0 - x / y))
            .max(0.0)
            .sqrt()
    };
    if ratio > 1.0 - LINEAR {
        return scale * subsonic(1.0 - LINEAR) * (1.0 - ratio).max(0.0) / LINEAR;
    }
    scale * subsonic(ratio)
}

/// `angle` moved by whole periods into `[-period/2, period/2)`.
pub fn wrap(angle: Real, period: Real) -> Real {
    (angle + 0.5 * period).rem_euclid(period) - 0.5 * period
}

/// What opens a passage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Opening {
    /// Equal poppet valves that open and close together.
    Poppet {
        lift: Real,
        diameter: Real,
        count: usize,
    },
    /// Port in the wall, uncovered and covered at a steady rate over `ramp` of angle.
    Port { area: Real, ramp: Real },
}

/// Timed passage between a working chamber and a manifold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Passage {
    /// Chamber angles where the passage starts to open and is shut again.
    pub open: Real,
    pub close: Real,
    pub opening: Opening,
    /// Flow over ideal flow through the open area.
    pub discharge: Real,
}

impl Passage {
    /// Opening in [0, 1] at a chamber angle in a cycle of `period`: the share of
    /// the lift of a valve, or of the area of a port.
    pub fn openness(&self, angle: Real, period: Real) -> Real {
        let duration = (self.close - self.open).rem_euclid(period);
        let since = (angle - self.open).rem_euclid(period);
        if since >= duration {
            return 0.0;
        }
        match self.opening {
            Opening::Poppet { .. } => (PI * since / duration).sin().powi(2),
            Opening::Port { ramp, .. } => (since.min(duration - since) / ramp).min(1.0),
        }
    }

    /// Effective flow area at a chamber angle, m².
    pub fn area(&self, angle: Real, period: Real) -> Real {
        let share = self.openness(angle, period);
        let open = match self.opening {
            Opening::Poppet {
                lift,
                diameter,
                count,
            } => count as Real * PI * diameter * (share * lift).min(0.25 * diameter),
            Opening::Port { area, .. } => share * area,
        };
        self.discharge * open
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        let sound = match self.opening {
            Opening::Poppet { lift, diameter, .. } => lift >= 0.0 && diameter > 0.0,
            Opening::Port { area, ramp } => area >= 0.0 && ramp > 0.0,
        };
        let finite = self.open.is_finite() && self.close.is_finite();
        if !(sound && finite && self.discharge > 0.0) {
            return Err("passage timing must be finite and its size and discharge positive");
        }
        Ok(())
    }
}
