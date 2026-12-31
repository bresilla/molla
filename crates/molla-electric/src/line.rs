//! A battery that any number of sources and machines share.
//!
//! In every step `sources + battery + missing - refused = loads`: the battery gives or takes what
//! is left over, inside its limits. An empty battery leaves power `missing`, a full one leaves
//! power `refused`, and whoever steers the machines has to act on both.

use crate::battery::{Battery, BatteryState, BatteryStep, Demand};
use crate::machine::Supply;
use molla_math::Real;

/// Means over a step, W.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineStep {
    pub sources: Real,
    pub loads: Real,
    /// Given by the battery, negative when it takes.
    pub battery: BatteryStep,
    /// Asked for, but not to be had.
    pub missing: Real,
    /// Offered, but nobody could take it.
    pub refused: Real,
}

/// Energies since the start, J.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LineTally {
    pub sources: Real,
    pub loads: Real,
    /// Out of the battery less into it.
    pub battery: Real,
    pub missing: Real,
    pub refused: Real,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LineState {
    pub battery: BatteryState,
    pub tally: LineTally,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub battery: Battery,
}

impl Line {
    pub fn new(battery: Battery) -> Result<Self, &'static str> {
        battery.validate()?;
        Ok(Self { battery })
    }

    /// At rest with this charge fraction and temperature, K.
    pub fn resting(&self, fraction: Real, temperature: Real) -> LineState {
        LineState {
            battery: self.battery.resting(fraction, temperature),
            tally: LineTally::default(),
        }
    }

    /// Voltage, and the power that one more machine may draw over the next `dt` seconds while
    /// the others draw `drawn` in all; sources count as negative.
    pub fn supply(&self, state: &LineState, drawn: Real, dt: Real) -> Supply {
        let [into, out] = self.battery.limits(&state.battery, dt).power;
        Supply {
            voltage: state.battery.groups.iter().sum(),
            power: [(into - drawn).min(0.0), (out - drawn).max(0.0)],
        }
    }

    /// Moves the battery on by `dt` seconds. Powers are means over the step, W; a machine that
    /// brakes counts as a negative load.
    pub fn step(
        &self,
        state: &mut LineState,
        sources: &[Real],
        loads: &[Real],
        dt: Real,
    ) -> LineStep {
        let (sources, loads) = (sources.iter().sum::<Real>(), loads.iter().sum::<Real>());
        let asked = loads - sources;
        let battery = self
            .battery
            .step(&mut state.battery, Demand::Power(asked), dt);
        let gap = asked - battery.power;
        let (missing, refused) = (gap.max(0.0), (-gap).max(0.0));
        let t = &mut state.tally;
        t.sources += sources * dt;
        t.loads += loads * dt;
        t.battery += battery.power * dt;
        t.missing += missing * dt;
        t.refused += refused * dt;
        LineStep {
            sources,
            loads,
            battery,
            missing,
            refused,
        }
    }
}
