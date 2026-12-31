//! Power into and out of a gearbox, with the loss it has to have in both directions.

use crate::harness::prelude::*;

/// Energy through a gearbox, J: from the engine, back from the wheels, and measured at the wheels.
#[derive(Clone, Copy, Default)]
pub struct Gears {
    forward: f64,
    back: f64,
    given: f64,
    /// Seconds and the sums at the end of the last frame.
    before: [f64; 3],
    /// Largest gap to the efficiency and lowest loss of a frame, W.
    gap: f64,
    least: Option<f64>,
}

impl Gears {
    /// Adds the torques into the gears over `h`, seen at a carrier turning at `speed`.
    pub fn take(&mut self, geared: &[f64; 2], speed: f64, h: f64) {
        for energy in geared.map(|torque| h * torque * speed) {
            self.forward += energy.max(0.0);
            self.back -= energy.min(0.0);
        }
    }

    /// Adds energy measured at the wheels.
    pub fn give(&mut self, energy: f64) {
        self.given += energy;
    }

    /// Closes a frame of `dt`.
    pub fn frame(&mut self, dt: f64, efficiency: f64) {
        let [forward, back, given] = self.before;
        let (forward, back) = (self.forward - forward, self.back - back);
        let given = self.given - given;
        let due = forward * efficiency - back / efficiency;
        self.gap = self.gap.max((given - due).abs() / dt);
        let loss = (forward - back - given) / dt;
        self.least = Some(self.least.map_or(loss, |least| least.min(loss)));
        self.before = [self.forward, self.back, self.given];
    }

    pub fn checks(&self, efficiency: f64) -> [Check; 4] {
        let due = self.forward * efficiency - self.back / efficiency;
        [
            Check::at_most(
                "power at the wheels / gearbox input less its loss",
                100.0 * (self.given / due - 1.0).abs(),
                0.5,
                "%",
            ),
            Check::at_most("largest gap of the two, any frame", self.gap, 300.0, "W"),
            Check::at_least(
                "smallest gearbox loss, any frame",
                self.least.unwrap_or(f64::NAN),
                0.0,
                "W",
            ),
            Check::at_least("energy from the wheels to the gears", self.back, 0.0, "J"),
        ]
    }
}
