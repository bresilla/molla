//! A pack: groups of cells side by side, one group after the other. Every cell has its own
//! charge, temperature, capacity and resistance, and the cells of a group share one voltage.

use crate::cell::{Cell, CellState, Decay, Source};
use molla_math::Real;

/// Capacity and resistance of one cell over those of the [`Cell`] it is an example of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mark {
    pub capacity: Real,
    pub resistance: Real,
}

impl Mark {
    pub const EQUAL: Self = Self {
        capacity: 1.0,
        resistance: 1.0,
    };
}

/// Ways of the heat out of a cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cooling {
    /// Heat flow from each cell to the coolant, W/K.
    pub coolant: Real,
    /// Heat flow between neighbours, W/K: cells side by side in a group, and cells with the same
    /// place in groups that follow each other.
    pub neighbours: Real,
}

/// A battery of `series` groups with `parallel` cells each.
#[derive(Clone, Debug, PartialEq)]
pub struct Battery {
    pub cell: Cell,
    pub series: usize,
    pub parallel: usize,
    /// One mark for each cell, group after group; empty when all are equal.
    pub marks: Vec<Mark>,
    pub cooling: Cooling,
    /// Cell temperatures where the current limits begin to fall and where they reach zero, K.
    pub derating: [Real; 2],
}

/// What the battery is asked for during a step. Positive values take energy out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Demand {
    /// Power at the terminals, W.
    Power(Real),
    /// Current at the terminals, A.
    Current(Real),
}

/// Range that voltage, current and temperature of every cell allow, from the strongest charging
/// (at most 0) to the strongest discharging (at least 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    pub current: [Real; 2],
    pub power: [Real; 2],
}

/// Means over a step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BatteryStep {
    pub current: Real,
    pub voltage: Real,
    /// Power at the terminals, W.
    pub power: Real,
    /// Heat made inside all cells, W.
    pub heat: Real,
    /// The demand was more than the limits allow.
    pub limited: bool,
}

/// Energies since the start, J. `chemical = given - taken + heat`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BatteryTally {
    /// From the chemistry of the cells; negative after more charging than discharging.
    pub chemical: Real,
    /// Out of the terminals and into them.
    pub given: Real,
    pub taken: Real,
    /// Made inside the cells, and of that carried off by the coolant.
    pub heat: Real,
    pub cooled: Real,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BatteryState {
    /// Group after group.
    pub cells: Vec<CellState>,
    /// Current of each cell in the last step, A.
    pub currents: Vec<Real>,
    /// Mean voltage of each group in the last step, V.
    pub groups: Vec<Real>,
    /// Temperature of the coolant, K.
    pub coolant: Real,
    pub tally: BatteryTally,
}

/// The pack as a source over one step.
struct Circuit {
    decay: Decay,
    resistances: Vec<[Real; 3]>,
    cells: Vec<Source>,
    groups: Vec<Source>,
    whole: Source,
}

impl Battery {
    /// Equal cells with a coolant at the cooling measured for a single cell in still air.
    pub fn new(cell: Cell, series: usize, parallel: usize) -> Self {
        Self {
            cell,
            series,
            parallel,
            marks: Vec::new(),
            cooling: Cooling {
                coolant: 0.07,
                neighbours: 0.0,
            },
            derating: [323.15, 338.15],
        }
    }

    /// The same pack with cells whose capacity and resistance scatter by these relative standard
    /// deviations. The same seed gives the same cells.
    pub fn scattered(mut self, capacity: Real, resistance: Real, seed: u64) -> Self {
        let mut state = seed;
        let mut uniform = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as Real / (1u64 << 53) as Real
        };
        // The sum of twelve uniform numbers less six has mean zero and variance one.
        let mut normal = || (0..12).map(|_| uniform()).sum::<Real>() - 6.0;
        self.marks = (0..self.count())
            .map(|_| Mark {
                capacity: 1.0 + capacity * normal(),
                resistance: 1.0 + resistance * normal(),
            })
            .collect();
        self
    }

    /// Number of cells.
    pub fn count(&self) -> usize {
        self.series * self.parallel
    }

    /// Mass of the cells, kg.
    pub fn mass(&self) -> Real {
        self.count() as Real * self.cell.mass
    }

    pub fn mark(&self, i: usize) -> Mark {
        self.marks.get(i).copied().unwrap_or(Mark::EQUAL)
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        self.cell.validate()?;
        if self.count() == 0 {
            return Err("a battery needs at least one cell");
        }
        if !(self.marks.is_empty() || self.marks.len() == self.count()) {
            return Err("a battery needs one mark for each cell or none");
        }
        if (self.marks.iter()).any(|m| !(m.capacity > 0.0 && m.resistance > 0.0)) {
            return Err("the marks of the cells must be positive");
        }
        if !(self.cooling.coolant >= 0.0 && self.cooling.neighbours >= 0.0) {
            return Err("the cooling of a battery must not be negative");
        }
        if self.derating[0] >= self.derating[1] {
            return Err("the derating temperatures must increase");
        }
        Ok(())
    }

    /// Pack at rest with this charge fraction in every cell, as warm as its coolant.
    pub fn resting(&self, fraction: Real, temperature: Real) -> BatteryState {
        let cells = (0..self.count()).map(|i| {
            let mut cell = self.cell.resting(fraction, temperature);
            cell.charge *= self.mark(i).capacity;
            cell
        });
        let open = self.cell.voltage.value(fraction);
        BatteryState {
            cells: cells.collect(),
            currents: vec![0.0; self.count()],
            groups: vec![open; self.series],
            coolant: temperature,
            tally: BatteryTally::default(),
        }
    }

    /// Charge left over the capacity of all cells.
    pub fn fraction(&self, state: &BatteryState) -> Real {
        let full: Real = (0..self.count()).map(|i| self.mark(i).capacity).sum();
        let left: Real = state.cells.iter().map(|c| c.charge).sum();
        left / (full * self.cell.capacity)
    }

    /// Charge fraction of one cell.
    pub fn cell_fraction(&self, state: &BatteryState, i: usize) -> Real {
        state.cells[i].charge / (self.cell.capacity * self.mark(i).capacity)
    }

    /// Energy that the chemistry of all cells gives until they are empty, J.
    pub fn stored(&self, state: &BatteryState) -> Real {
        let one = |(i, cell): (usize, &CellState)| {
            let size = self.mark(i).capacity;
            size * self.cell.stored(cell.charge / size)
        };
        state.cells.iter().enumerate().map(one).sum()
    }

    /// Lowest, mean and highest temperature of the cells, K.
    pub fn temperatures(&self, state: &BatteryState) -> [Real; 3] {
        let all = state.cells.iter().map(|c| c.temperature);
        let sum: Real = all.clone().sum();
        [
            all.clone().fold(Real::INFINITY, Real::min),
            sum / self.count() as Real,
            all.fold(Real::NEG_INFINITY, Real::max),
        ]
    }

    /// Terminal voltage without current, V.
    pub fn voltage_at_rest(&self, state: &BatteryState) -> Real {
        self.circuit(state, 1e-6, None, None).whole.open
    }

    /// A cell of a different size is the common cell with charge and current divided by the size.
    /// Resistances already `known` for this state are taken over.
    fn circuit(
        &self,
        state: &BatteryState,
        dt: Real,
        guess: Option<&[Real]>,
        known: Option<Vec<[Real; 3]>>,
    ) -> Circuit {
        let decay = self.cell.decay(dt);
        let resistances = known.unwrap_or_else(|| {
            let own = |(i, cell): (usize, &CellState)| {
                let mark = self.mark(i);
                let mut cell = *cell;
                cell.charge /= mark.capacity;
                self.cell.resistances(&cell).map(|r| r * mark.resistance)
            };
            state.cells.iter().enumerate().map(own).collect()
        });
        let mut cells = Vec::with_capacity(self.count());
        let mut groups = Vec::with_capacity(self.series);
        let mut whole = Source {
            open: 0.0,
            resistance: 0.0,
        };
        for group in 0..self.series {
            let (mut conductance, mut flow) = (0.0, 0.0);
            for i in group * self.parallel..(group + 1) * self.parallel {
                let mark = self.mark(i);
                let mut cell = state.cells[i];
                cell.charge /= mark.capacity;
                let r = resistances[i];
                let current = guess.map_or(0.0, |g| g[i]);
                // The charge moves by the current over the size of the cell.
                let scaled = current / mark.capacity;
                let mut source = self.cell.source(&cell, r, &decay, scaled, dt);
                let lags = r[0] + r[1] * decay.waiting(0) + r[2] * decay.waiting(1);
                source.resistance = lags + (source.resistance - lags) / mark.capacity;
                conductance += 1.0 / source.resistance;
                flow += source.open / source.resistance;
                cells.push(source);
            }
            let source = Source {
                open: flow / conductance,
                resistance: 1.0 / conductance,
            };
            whole.open += source.open;
            whole.resistance += source.resistance;
            groups.push(source);
        }
        Circuit {
            decay,
            resistances,
            cells,
            groups,
            whole,
        }
    }

    /// Share of the current limits that a cell of this temperature may use.
    fn allowed(&self, temperature: Real) -> Real {
        let [from, to] = self.derating;
        ((to - temperature) / (to - from)).clamp(0.0, 1.0)
    }

    /// Currents that keep every cell inside its voltage, its current and its charge over `dt`.
    fn range(&self, state: &BatteryState, circuit: &Circuit, dt: Real) -> [Real; 2] {
        let [low, high] = self.cell.window;
        let [out, into] = self.cell.currents;
        let mut range = [Real::NEG_INFINITY, Real::INFINITY];
        for (k, group) in circuit.groups.iter().enumerate() {
            let (mut floor, mut roof) = (low, high);
            for i in k * self.parallel..(k + 1) * self.parallel {
                let source = &circuit.cells[i];
                let CellState {
                    charge,
                    temperature,
                    ..
                } = state.cells[i];
                let share = self.allowed(temperature);
                let room = self.mark(i).capacity * self.cell.capacity - charge;
                let most = (share * out).min(charge.max(0.0) / dt);
                let least = (share * into).min(room.max(0.0) / dt);
                floor = floor.max(source.open - most * source.resistance);
                roof = roof.min(source.open + least * source.resistance);
            }
            range[1] = range[1].min((group.open - floor) / group.resistance);
            range[0] = range[0].max((group.open - roof) / group.resistance);
        }
        [range[0].min(0.0), range[1].max(0.0)]
    }

    /// Mean open voltage and resistance that the terminals show over the next `dt` seconds.
    pub(crate) fn terminals(&self, state: &BatteryState, dt: Real) -> [Real; 2] {
        let whole = self.circuit(state, dt, None, None).whole;
        [whole.open, whole.resistance]
    }

    /// What the pack can give and take over the next `dt` seconds.
    pub fn limits(&self, state: &BatteryState, dt: Real) -> Limits {
        let circuit = self.circuit(state, dt, None, None);
        let current = self.range(state, &circuit, dt);
        let Source { open, resistance } = circuit.whole;
        // Beyond half the short-circuit current the power falls again.
        let most = current[1].min(0.5 * open / resistance);
        Limits {
            current,
            power: [current[0], most].map(|i| i * (open - resistance * i)),
        }
    }

    /// Moves the pack on by `dt` seconds with a steady demand, cut to the limits.
    pub fn step(&self, state: &mut BatteryState, demand: Demand, dt: Real) -> BatteryStep {
        let mut circuit = self.circuit(state, dt, None, None);
        let range = self.range(state, &circuit, dt);
        let mut current = 0.0;
        let mut limited = false;
        // The second pass knows how far the charge moves.
        for pass in 0..3 {
            if pass > 0 {
                let known = Some(circuit.resistances);
                circuit = self.circuit(state, dt, Some(&state.currents), known);
            }
            let Source { open, resistance } = circuit.whole;
            let wanted = match demand {
                Demand::Current(i) => i,
                Demand::Power(p) => {
                    let root = (open * open - 4.0 * resistance * p).max(0.0).sqrt();
                    2.0 * p / (open + root)
                }
            };
            current = wanted.clamp(range[0], range[1]);
            limited = match demand {
                Demand::Power(p) => 4.0 * resistance * p > open * open,
                Demand::Current(_) => false,
            } || current != wanted;
            for (k, group) in circuit.groups.iter().enumerate() {
                let voltage = group.open - group.resistance * current;
                state.groups[k] = voltage;
                for i in k * self.parallel..(k + 1) * self.parallel {
                    let source = &circuit.cells[i];
                    state.currents[i] = (source.open - voltage) / source.resistance;
                }
            }
        }
        let (mut chemical, mut heat) = (0.0, 0.0);
        let mut heats = Vec::with_capacity(self.count());
        for (i, cell) in state.cells.iter_mut().enumerate() {
            let size = self.mark(i).capacity;
            let current = state.currents[i];
            let energy = self.cell.pass(
                cell,
                circuit.resistances[i],
                &circuit.decay,
                current,
                dt,
                size,
            );
            let made = energy - state.groups[i / self.parallel] * current * dt;
            chemical += energy;
            heat += made;
            heats.push(made);
        }
        self.conduct(state, &heats, dt);
        let voltage: Real = state.groups.iter().sum();
        let energy = voltage * current * dt;
        let tally = &mut state.tally;
        tally.chemical += chemical;
        tally.heat += heat;
        tally.given += energy.max(0.0);
        tally.taken -= energy.min(0.0);
        BatteryStep {
            current,
            voltage,
            power: energy / dt,
            heat: heat / dt,
            limited,
        }
    }

    /// Warms the cells and lets heat flow to the coolant and between neighbours.
    fn conduct(&self, state: &mut BatteryState, heats: &[Real], dt: Real) {
        let Cooling {
            coolant,
            neighbours,
        } = self.cooling;
        let capacity = self.cell.heat_capacity;
        let fastest = (coolant + 4.0 * neighbours) / capacity;
        let parts = (dt * fastest / 0.1).ceil().max(1.0);
        let h = dt / parts;
        let mut flows = vec![0.0; self.count()];
        for _ in 0..parts as usize {
            for (i, cell) in state.cells.iter().enumerate() {
                let out = coolant * (cell.temperature - state.coolant);
                state.tally.cooled += h * out;
                flows[i] = heats[i] / dt - out;
            }
            if neighbours > 0.0 {
                for i in 0..self.count() {
                    let beside = (i + 1) % self.parallel != 0;
                    let next = [(beside, i + 1), (true, i + self.parallel)];
                    for (_, j) in next.into_iter().filter(|(on, j)| *on && *j < self.count()) {
                        let gap = state.cells[i].temperature - state.cells[j].temperature;
                        flows[i] -= neighbours * gap;
                        flows[j] += neighbours * gap;
                    }
                }
            }
            for (cell, flow) in state.cells.iter_mut().zip(&flows) {
                cell.temperature += h * flow / capacity;
            }
        }
    }
}
