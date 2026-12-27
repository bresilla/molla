//! Stack of equal cells with everything it needs to run: compressor, hydrogen loop, cooling and
//! voltage converter, all of which live on its power.

use crate::cell::{Cell, CellState, Feed, Load};
use crate::{FARADAY, heating_value, saturation};
use molla_combustion::Ambient;
use molla_combustion::gas::MOLAR;
use molla_combustion::molecule::{H2, H2O};
use molla_math::Real;

const STEP: Real = 1e-3;

/// Air supply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Air {
    /// Oxygen fed over oxygen used, and the lowest value the current may bring about.
    pub ratio: Real,
    pub reserve: Real,
    /// Current at which the supply is at its full flow, and the least flow over that one.
    pub full: Real,
    pub idle: Real,
    /// Pressure over that outside at full flow, Pa; it grows evenly with the flow.
    pub rise: Real,
    /// Humidity outside, and temperature behind the cooler, K.
    pub humidity: Real,
    pub temperature: Real,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Compressor {
    /// Work of a compression without losses over the electric work.
    pub efficiency: Real,
    /// Time in which the flow follows a new demand, s.
    pub lag: Real,
}

/// Hydrogen that was not used goes round again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FuelLoop {
    /// Hydrogen fed over hydrogen used.
    pub ratio: Real,
    /// Share of the returning gas that is let out.
    pub purge: Real,
    /// Pressure over that of the air, and pressure that the pump makes up, Pa.
    pub over: Real,
    pub lift: Real,
    pub efficiency: Real,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cooling {
    /// Heat passed to the air outside per kelvin at full duty, W/K.
    pub conductance: Real,
    /// Power of pump and fan at full duty, and without any, W.
    pub power: Real,
    pub standby: Real,
    /// Temperature at which it starts, and rise to full duty, K.
    pub target: Real,
    pub band: Real,
}

/// Voltage converter behind the stack: a fixed drop and a resistance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Converter {
    pub drop: Real,
    pub resistance: Real,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stack {
    pub cell: Cell,
    pub cells: usize,
    pub air: Air,
    pub compressor: Compressor,
    pub fuel: FuelLoop,
    pub cooling: Cooling,
    pub converter: Converter,
    pub ambient: Ambient,
}

/// Energies in J and amounts in mol since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StackTally {
    pub time: Real,
    /// Hydrogen drawn from the tank and let out unused, and water let out.
    pub hydrogen: Real,
    pub purged: Real,
    pub water: Real,
    /// Lower heating value of the hydrogen drawn.
    pub fuel: Real,
    /// Electric energy of the stack, taken by each helper, and left for use.
    pub gross: Real,
    pub compressor: Real,
    pub pumps: Real,
    pub converter: Real,
    pub net: Real,
    /// Enthalpy of hydrogen and air drawn in, and of all that is let out.
    pub drawn: Real,
    pub exhaust: Real,
    /// Heat given to the outside: cells, air cooler, pumps and converter.
    pub heat: Real,
}

impl std::ops::Sub for StackTally {
    type Output = Self;

    fn sub(self, b: Self) -> Self {
        Self {
            time: self.time - b.time,
            hydrogen: self.hydrogen - b.hydrogen,
            purged: self.purged - b.purged,
            water: self.water - b.water,
            fuel: self.fuel - b.fuel,
            gross: self.gross - b.gross,
            compressor: self.compressor - b.compressor,
            pumps: self.pumps - b.pumps,
            converter: self.converter - b.converter,
            net: self.net - b.net,
            drawn: self.drawn - b.drawn,
            exhaust: self.exhaust - b.exhaust,
            heat: self.heat - b.heat,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StackState {
    /// Every cell runs alike.
    pub cell: CellState,
    /// Oxygen that the compressor delivers to each cell, mol/s.
    pub oxygen: Real,
    /// Hydrogen and vapour on their way back to the inlet of each cell, mol, and their
    /// temperature.
    returning: [Real; 2],
    warm: Real,
    pub feed: Feed,
    pub voltage: Real,
    pub current: Real,
    /// Power of the helpers and what is left for use, W.
    pub helpers: Real,
    pub net: Real,
    pub tally: StackTally,
}

impl Stack {
    pub fn validate(&self) -> Result<(), &'static str> {
        self.cell.validate()?;
        let a = &self.air;
        let positive = [
            a.ratio - 1.0,
            a.reserve - 1.0,
            a.full,
            a.temperature,
            self.compressor.efficiency,
            self.compressor.lag,
            self.fuel.ratio - 1.0,
            self.fuel.efficiency,
            self.cooling.conductance,
            self.cooling.band,
            self.ambient.pressure,
            self.ambient.temperature,
        ];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) || self.cells == 0 {
            return Err("stack settings must be positive and its feeds above the need");
        }
        Ok(())
    }

    /// Oxygen for a cell at full flow, mol/s.
    fn full(&self) -> Real {
        self.air.ratio * self.air.full / (4.0 * FARADAY)
    }

    /// Pressure of the air in the cells at a flow of oxygen to each, Pa.
    pub fn pressure(&self, oxygen: Real) -> Real {
        self.ambient.pressure + self.air.rise * oxygen / self.full()
    }

    /// Air for each cell with the moisture it has outside.
    fn draw(&self, oxygen: Real) -> Feed {
        let steam = self.air.humidity * saturation(self.ambient.temperature);
        let mut feed = Feed::default().air(oxygen);
        feed.moist = (feed.oxygen + feed.nitrogen) * steam / (self.ambient.pressure - steam);
        feed.temperature = [self.ambient.temperature; 2];
        feed
    }

    /// Stack at a temperature, idling.
    pub fn start(&self, temperature: Real) -> StackState {
        let oxygen = self.air.idle * self.full();
        let mut feed = self.draw(oxygen);
        feed.pressure = [
            self.pressure(oxygen) + self.fuel.over,
            self.pressure(oxygen),
        ];
        feed.hydrogen = self.fuel.ratio * self.air.idle * self.air.full / (2.0 * FARADAY);
        let damp = 0.8 * saturation(temperature) / feed.pressure[1];
        let filled = Feed {
            damp: feed.hydrogen * damp,
            moist: (feed.oxygen + feed.nitrogen) * damp,
            ..feed
        };
        let cell = self.cell.start(&filled, temperature);
        StackState {
            voltage: self.cells as Real * cell.voltage,
            cell,
            oxygen,
            returning: [0.0; 2],
            warm: temperature,
            feed,
            current: 0.0,
            helpers: 0.0,
            net: 0.0,
            tally: StackTally::default(),
        }
    }

    /// Current that brings about a net power, judged by the last voltage and helpers, A.
    pub fn demand(&self, state: &StackState, net: Real) -> Real {
        let voltage = (state.voltage - self.converter.drop).max(1.0);
        let wanted = (net + state.helpers).max(0.0);
        let r = self.converter.resistance;
        let root = (voltage * voltage - 4.0 * r * wanted).max(0.0).sqrt();
        2.0 * wanted / (voltage + root)
    }

    /// Runs on by `dt` with a wanted current. The current stays below what the air allows that
    /// has arrived so far. Returns the mean net power, W.
    pub fn advance(&self, state: &mut StackState, wanted: Real, dt: Real) -> Real {
        let count = (dt / STEP).ceil().max(1.0);
        let before = state.tally.net;
        for _ in 0..count as usize {
            self.substep(state, wanted.max(0.0), dt / count);
        }
        (state.tally.net - before) / dt
    }

    fn substep(&self, state: &mut StackState, wanted: Real, h: Real) {
        let n = self.cells as Real;
        let (air, loop_, ambient) = (&self.air, &self.fuel, &self.ambient);
        let aim = (wanted / air.full).clamp(air.idle, 1.0) * self.full();
        state.oxygen += (aim - state.oxygen) * (1.0 - (-h / self.compressor.lag).exp());
        let allowed = 4.0 * FARADAY * state.oxygen / air.reserve;
        let current = wanted.min(allowed);

        let mut feed = self.draw(state.oxygen);
        let outside = feed.enthalpy();
        feed.temperature[1] = air.temperature;
        let cooled = feed.enthalpy();
        let pressure = self.pressure(state.oxygen);
        feed.pressure = [pressure + loop_.over, pressure];
        let gas = feed.oxygen + feed.nitrogen + feed.moist;
        let cp = 3.5 * MOLAR;
        let lift = (pressure / ambient.pressure).powf(MOLAR / cp) - 1.0;
        let compressor = n * gas * cp * ambient.temperature * lift / self.compressor.efficiency;

        let [old, damp] = state.returning.map(|x| x / h);
        let need = loop_.ratio * current.max(air.idle * air.full) / (2.0 * FARADAY);
        let fresh = (need - old).max(0.0);
        feed.hydrogen = fresh + old;
        feed.damp = damp;
        let energy = fresh * H2.enthalpy(ambient.temperature)
            + old * H2.enthalpy(state.warm)
            + damp * H2O.enthalpy(state.warm);
        feed.temperature[0] = mixed(feed.hydrogen, damp, energy, state.warm);
        let round = n * (old + damp) * MOLAR * state.warm / pressure;
        let pump = round * loop_.lift / loop_.efficiency;

        let cooling = &self.cooling;
        let t = state.cell.temperature;
        let duty = ((t - cooling.target) / cooling.band).clamp(0.0, 1.0);
        let given = duty * cooling.conductance * (t - ambient.temperature).max(0.0);
        feed.cooling = given / n;
        let pumps = pump + cooling.standby + cooling.power * duty.powi(3);

        let before = state.cell.tally;
        let step = self
            .cell
            .advance(&mut state.cell, &feed, Load::Current(current), h);
        let after = state.cell.tally;
        let kept = 1.0 - loop_.purge;
        state.returning = [kept * h * step.spent[0], kept * h * step.spent[1]];
        state.warm = t;
        let back = state.returning[0] * H2.enthalpy(t) + state.returning[1] * H2O.enthalpy(t);

        state.feed = feed;
        state.voltage = n * step.voltage;
        state.current = step.current;
        let gross = state.voltage * state.current;
        let c = &self.converter;
        let converter = state.current * (c.drop + c.resistance * state.current);
        state.helpers = compressor + pumps;
        state.net = gross - converter - compressor - pumps;
        let tally = &mut state.tally;
        tally.time += h;
        tally.hydrogen += n * h * fresh;
        tally.fuel += n * h * fresh * heating_value();
        tally.purged += n * h * loop_.purge * step.spent[0];
        tally.water += n * (after.left[3] - before.left[3] - state.returning[1]);
        tally.gross += h * gross;
        tally.compressor += h * compressor;
        tally.pumps += h * pumps;
        tally.converter += h * converter;
        tally.net += h * state.net;
        tally.drawn += n * h * (fresh * H2.enthalpy(ambient.temperature) + outside);
        tally.exhaust += n * (after.enthalpy_out - before.enthalpy_out - back);
        tally.heat += h * (given + converter + pumps + compressor) + n * h * (outside - cooled);
    }

    /// Energy held in the cells and in the returning gas, J.
    pub fn stored(&self, state: &StackState) -> Real {
        let [h, w] = state.returning;
        let back = h * H2.enthalpy(state.warm) + w * H2O.enthalpy(state.warm);
        self.cells as Real * (self.cell.stored(&state.cell) + back)
    }

    /// Hydrogen, oxygen, nitrogen and water in the cells and in the returning gas, mol.
    pub fn held(&self, state: &StackState) -> [Real; 4] {
        let mut held = self.cell.held(&state.cell);
        held[0] += state.returning[0];
        held[3] += state.returning[1];
        held.map(|x| x * self.cells as Real)
    }

    /// Net power after `time` at a steady current, and the tally over the last second.
    pub fn hold(&self, current: Real, temperature: Real, time: Real) -> (StackState, StackTally) {
        let mut state = self.start(temperature);
        self.advance(&mut state, current, time - 1.0);
        let before = state.tally;
        self.advance(&mut state, current, 1.0);
        let last = state.tally - before;
        (state, last)
    }
}

/// Temperature of a mixture of hydrogen and vapour with this enthalpy per second.
fn mixed(hydrogen: Real, vapour: Real, energy: Real, guess: Real) -> Real {
    let at = |t: Real| hydrogen * H2.enthalpy(t) + vapour * H2O.enthalpy(t) - energy;
    let mut t = guess;
    for _ in 0..8 {
        let slope = (at(t + 0.01) - at(t)) / 0.01;
        t -= at(t) / slope.max(1e-12);
    }
    t
}
