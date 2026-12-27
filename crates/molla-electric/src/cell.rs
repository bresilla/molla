//! One lithium-ion cell as an equivalent circuit: open-circuit voltage over the charge, a series
//! resistance and two lags, each a resistance beside a capacitor.

use crate::table::Table;
use molla_math::Real;

/// A resistance beside a capacitor, whose voltage follows the current with a delay.
#[derive(Clone, Debug, PartialEq)]
pub struct Lag {
    /// Resistance over the charge fraction at the reference temperature, ohm.
    pub resistance: Table,
    /// Time constant, s.
    pub time: Real,
    /// The resistance grows as `exp(activation (1/T - 1/reference))`, K.
    pub activation: Real,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Cell {
    /// Charge between empty and full, C.
    pub capacity: Real,
    /// Open-circuit voltage over the charge fraction, V.
    pub voltage: Table,
    /// Series resistance at the reference temperature, ohm, and its activation, K.
    pub series: Real,
    pub activation: Real,
    pub lags: [Lag; 2],
    /// Reference temperature, K.
    pub reference: Real,
    /// Lowest and highest terminal voltage, V.
    pub window: [Real; 2],
    /// Largest currents out of the cell and into it, A.
    pub currents: [Real; 2],
    /// Heat capacity, J/K, and mass, kg.
    pub heat_capacity: Real,
    pub mass: Real,
}

/// Running state of a cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellState {
    /// Charge left, C.
    pub charge: Real,
    /// Voltage of both lags, V.
    pub lags: [Real; 2],
    /// Temperature, K.
    pub temperature: Real,
}

/// Terminal voltage `open - resistance * current`, averaged over a step of steady current.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Source {
    pub open: Real,
    pub resistance: Real,
}

/// Share of the voltage of each lag that is left after a step, and its mean over the step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Decay {
    left: [Real; 2],
    mean: [Real; 2],
}

impl Decay {
    /// Mean share of a lag's end voltage that a steady current builds up over the step.
    pub(crate) fn waiting(&self, i: usize) -> Real {
        1.0 - self.mean[i]
    }
}

impl Cell {
    /// Cell of the common 21700 size, 5 Ah, made for energy more than for power. Voltage,
    /// resistances, lags and heat are fitted to published discharges of an LG M50 cell at 0.5,
    /// 2.5 and 5 A from about 27 degrees C (Zenodo 4032561). The current limits are those of
    /// that test.
    pub fn energy_21700() -> Self {
        let table = |x: &[Real], y: &[Real]| {
            let points = x.iter().zip(y).map(|(x, y)| [*x, *y]).collect();
            Table::new(points).expect("increasing points")
        };
        let voltage = table(
            &[
                0.0, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
                0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.94, 0.97, 1.0,
            ],
            &[
                2.7, 2.7934, 2.9579, 2.9929, 3.0673, 3.1529, 3.2449, 3.3716, 3.4378, 3.4932,
                3.5452, 3.5870, 3.6209, 3.6509, 3.6878, 3.7353, 3.7895, 3.8451, 3.8929, 3.9387,
                3.9947, 4.0500, 4.0806, 4.0990, 4.1175, 4.1788,
            ],
        );
        let slow = table(
            &[
                0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
            ],
            &[
                1.4071, 0.39695, 0.13064, 0.04613, 0.02031, 0.01601, 0.01961, 0.02746, 0.02092,
                0.01435, 0.01260, 0.01005, 0.00689, 0.00442,
            ],
        );
        Self {
            capacity: 5.05 * 3600.0,
            voltage,
            series: 0.03195,
            activation: 135.0,
            lags: [
                Lag {
                    resistance: Table::constant(0.009694),
                    time: 6.93,
                    activation: 135.0,
                },
                Lag {
                    resistance: slow,
                    time: 174.0,
                    activation: 7325.0,
                },
            ],
            reference: 298.15,
            window: [2.5, 4.2],
            currents: [7.5, 5.0],
            heat_capacity: 100.0,
            mass: 0.068,
        }
    }

    /// Cell at rest with this charge fraction.
    pub fn resting(&self, fraction: Real, temperature: Real) -> CellState {
        CellState {
            charge: fraction * self.capacity,
            lags: [0.0; 2],
            temperature,
        }
    }

    pub fn fraction(&self, state: &CellState) -> Real {
        state.charge / self.capacity
    }

    /// Open-circuit voltage, V.
    pub fn open_voltage(&self, state: &CellState) -> Real {
        self.voltage.value(self.fraction(state))
    }

    /// Resistances of the series part and of both lags now, ohm.
    pub fn resistances(&self, state: &CellState) -> [Real; 3] {
        let z = self.fraction(state);
        let cold = 1.0 / state.temperature - 1.0 / self.reference;
        let [fast, slow] = &self.lags;
        let first = (self.activation * cold).exp();
        let second = if fast.activation == self.activation {
            first
        } else {
            (fast.activation * cold).exp()
        };
        [
            self.series * first,
            fast.resistance.value(z) * second,
            slow.resistance.value(z) * (slow.activation * cold).exp(),
        ]
    }

    /// Energy that the chemistry gives until the cell is empty, J.
    pub fn stored(&self, charge: Real) -> Real {
        self.capacity * self.voltage.area(charge / self.capacity)
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        let positive = [
            self.capacity,
            self.series,
            self.reference,
            self.heat_capacity,
            self.lags[0].time,
            self.lags[1].time,
            self.currents[0],
            self.currents[1],
        ];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err("cell values must be positive");
        }
        let mut lags = self.lags.iter().flat_map(|l| l.resistance.points());
        if lags.any(|p| p[1] <= 0.0) {
            return Err("the resistances of a cell must be positive");
        }
        if self.voltage.points().windows(2).any(|w| w[1][1] < w[0][1]) {
            return Err("the open-circuit voltage must not fall with the charge");
        }
        if self.window[0] >= self.window[1] {
            return Err("the voltage window of a cell must be open");
        }
        Ok(())
    }

    pub(crate) fn decay(&self, dt: Real) -> Decay {
        let rate = [0, 1].map(|i| dt / self.lags[i].time);
        Decay {
            left: rate.map(|r| (-r).exp()),
            mean: rate.map(|r| -(-r).exp_m1() / r),
        }
    }

    /// The cell as a source over the next `dt` seconds, around the current `guess`.
    pub(crate) fn source(
        &self,
        state: &CellState,
        r: [Real; 3],
        decay: &Decay,
        guess: Real,
        dt: Real,
    ) -> Source {
        // Mean open-circuit voltage over the charge used; its slope for a different current.
        let used = guess * dt;
        let slope = self.voltage.at((state.charge - used) / self.capacity)[1];
        let per_ampere = 0.5 * dt * slope / self.capacity;
        let open = if used.abs() > 1e-6 * self.capacity {
            (self.stored(state.charge) - self.stored(state.charge - used)) / used
        } else {
            self.open_voltage(state) - guess * per_ampere
        };
        let lag = |i: usize| state.lags[i] * decay.mean[i];
        Source {
            open: open + guess * per_ampere - lag(0) - lag(1),
            resistance: r[0] + r[1] * decay.waiting(0) + r[2] * decay.waiting(1) + per_ampere,
        }
    }

    /// Moves charge and lags of a cell of this relative size on with a steady current; returns the
    /// energy the chemistry gave, J.
    pub(crate) fn pass(
        &self,
        state: &mut CellState,
        r: [Real; 3],
        decay: &Decay,
        current: Real,
        dt: Real,
        size: Real,
    ) -> Real {
        for i in 0..2 {
            let end = current * r[i + 1];
            state.lags[i] = end + (state.lags[i] - end) * decay.left[i];
        }
        let before = self.stored(state.charge / size);
        state.charge -= current * dt;
        size * (before - self.stored(state.charge / size))
    }
}
