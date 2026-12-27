//! Three pairs of switches that turn a steady voltage into three phases: their losses, and the
//! pulse pattern of space-vector modulation.

use molla_math::Real;
use std::f64::consts::PI;

/// Losses of a switch and the diode beside it, taken as equal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inverter {
    /// Switching cycles per second.
    pub carrier: Real,
    /// Voltage drop of a conducting switch without current, V, and its resistance, ohm.
    pub threshold: Real,
    pub resistance: Real,
    /// Energy lost in one cycle of on and off, over blocked voltage and switched current, s.
    pub switching: Real,
    /// Power of the control electronics, W.
    pub standby: Real,
    /// Capacitor across the battery side, F.
    pub capacitor: Real,
}

impl Inverter {
    /// Inverter for the 60 kW motor. The conduction values are typical of switches of this size;
    /// the switching energy is fitted to the measured efficiency at 650 V up to 3000 rpm
    /// (ORNL/TM-2010/253).
    pub fn traction_60kw() -> Self {
        Self {
            carrier: 5000.0,
            threshold: 0.9,
            resistance: 0.003,
            switching: 1.32e-6,
            standby: 30.0,
            capacitor: 1.0e-3,
        }
    }

    /// Largest peak voltage of a phase that the pulses can make without distortion, V.
    pub fn reach(voltage: Real) -> Real {
        voltage / 3.0_f64.sqrt()
    }

    /// Mean loss over a turn of three sine currents with this peak, W: conducting, switching and
    /// standby.
    pub fn losses(&self, voltage: Real, peak: Real) -> [Real; 3] {
        let mean = 2.0 / PI * peak;
        [
            3.0 * (self.threshold * mean + 0.5 * self.resistance * peak * peak),
            3.0 * self.carrier * self.switching * voltage * mean,
            self.standby,
        ]
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if !(self.carrier > 0.0 && self.capacitor > 0.0) {
            return Err("the carrier and the capacitor of an inverter must be positive");
        }
        let losses = [
            self.threshold,
            self.resistance,
            self.switching,
            self.standby,
        ];
        if losses.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
            return Err("the losses of an inverter must not be negative");
        }
        Ok(())
    }
}

/// Shares of a switching cycle in which each phase is on the positive side, for a mean voltage
/// in the frame of the stator. Subtracting the middle of the three phases uses the full reach.
pub fn duties(voltage: [Real; 2], supply: Real) -> [Real; 3] {
    let phases = to_phases(voltage);
    let high = phases.iter().fold(Real::MIN, |m, v| m.max(*v));
    let low = phases.iter().fold(Real::MAX, |m, v| m.min(*v));
    let middle = 0.5 * (high + low);
    phases.map(|v| (0.5 + (v - middle) / supply).clamp(0.0, 1.0))
}

/// Values of three phases from a vector whose length is their peak.
pub fn to_phases(v: [Real; 2]) -> [Real; 3] {
    let half = 0.5 * 3.0_f64.sqrt();
    [v[0], -0.5 * v[0] + half * v[1], -0.5 * v[0] - half * v[1]]
}

/// Vector from three phases.
pub fn from_phases(p: [Real; 3]) -> [Real; 2] {
    [
        (2.0 * p[0] - p[1] - p[2]) / 3.0,
        (p[1] - p[2]) / 3.0_f64.sqrt(),
    ]
}

/// Vector turned by an angle.
pub fn turned(v: [Real; 2], angle: Real) -> [Real; 2] {
    let (s, c) = angle.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pulses_make_the_asked_voltage_up_to_their_reach() {
        let supply = 600.0;
        for k in 0..36 {
            let angle = 2.0 * PI * k as Real / 36.0;
            let asked = turned([0.999 * Inverter::reach(supply), 0.0], angle);
            let shares = duties(asked, supply);
            let made = from_phases(shares.map(|d| d * supply));
            assert!((made[0] - asked[0]).hypot(made[1] - asked[1]) < 1e-9);
            assert!(shares.iter().all(|d| *d > 0.0 && *d < 1.0));
            let back = from_phases(to_phases(asked));
            assert!((back[0] - asked[0]).hypot(back[1] - asked[1]) < 1e-9);
        }
    }

    #[test]
    fn mean_conduction_is_the_mean_over_a_sine() {
        let inverter = Inverter::traction_60kw();
        let peak = 150.0;
        let n = 100_000;
        let sum: Real = (0..n)
            .map(|k| {
                let i = peak * (2.0 * PI * k as Real / n as Real).sin().abs();
                3.0 * (inverter.threshold * i + inverter.resistance * i * i)
            })
            .sum();
        let [conduction, ..] = inverter.losses(600.0, peak);
        assert!((sum / n as Real / conduction - 1.0).abs() < 1e-6);
    }
}
