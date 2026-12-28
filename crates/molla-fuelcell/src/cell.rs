//! One fuel cell, cut into segments along its gas channels.
//!
//! All segments share one voltage. Hydrogen, oxygen, nitrogen, water and energy are moved as
//! amounts between the segments, so that what comes in is found again.

use crate::membrane::{Face, Membrane, WARM, arrhenius};
use crate::{FARADAY, liquid_enthalpy, saturation};
use molla_combustion::gas::MOLAR;
use molla_combustion::molecule::{H2, H2O, N2, O2};
use molla_math::Real;

const ATMOSPHERE: Real = 101_325.0;
const BAR: Real = 1e5;

/// Longest internal step, s.
const LONGEST: Real = 1e-3;

/// Highest voltage tried, V.
const CEILING: Real = 1.4;

/// Voltage of hydrogen against oxygen without current, V, at pressures in Pa of hydrogen,
/// oxygen and water vapour.
pub fn reversible(t: Real, hydrogen: Real, oxygen: Real, vapour: Real) -> Real {
    let floor = 1e-6;
    let work = H2.gibbs(t) + 0.5 * O2.gibbs(t) - H2O.gibbs(t);
    let ratio = (hydrogen / ATMOSPHERE).max(floor) * (oxygen / ATMOSPHERE).max(floor).sqrt()
        / (vapour / ATMOSPHERE).max(floor);
    (work + MOLAR * t * ratio.ln()) / (2.0 * FARADAY)
}

/// Catalyst layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Electrode {
    /// Surface of platinum over the area of the cell.
    pub roughness: Real,
    /// Exchange current over the platinum surface at 80 °C and one atmosphere, A/m².
    pub exchange: Real,
    /// Power of the gas pressure that the exchange current follows.
    pub order: Real,
    /// Activation energy, J/mol.
    pub activation: Real,
    /// Thickness and share of ionomer, which carries the protons in the layer.
    pub thickness: Real,
    pub ionomer: Real,
    /// Resistance to gas of the ionomer film on the platinum, over the platinum surface, s/m.
    pub film: Real,
}

impl Electrode {
    /// Exchange current over the area of the cell, A/m².
    fn exchange(&self, t: Real, pressure: Real) -> Real {
        let share = (pressure / ATMOSPHERE).max(1e-9).powf(self.order);
        self.roughness * self.exchange * share * arrhenius(self.activation, t)
    }
}

/// Porous layer that spreads the gas between channel and catalyst.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Porous {
    pub thickness: Real,
    /// Diffusion in the layer over that in free gas.
    pub openness: Real,
    /// Diffusion of hydrogen or oxygen, and of vapour, in free gas at 80 °C and one atmosphere,
    /// m²/s.
    pub gas: Real,
    pub vapour: Real,
}

impl Porous {
    /// Resistance to a gas of this free diffusion, s/m.
    fn resistance(&self, free: Real, t: Real, p: Real) -> Real {
        let spread = free * (t / WARM).powf(1.5) * ATMOSPHERE / p;
        self.thickness / (self.openness * spread)
    }
}

/// Membrane cell with its electrodes, gas layers and channels. Pairs hold the hydrogen side
/// first and the air side second.
#[derive(Clone, Debug, PartialEq)]
pub struct Cell {
    /// m².
    pub area: Real,
    pub segments: usize,
    pub membrane: Membrane,
    pub electrodes: [Electrode; 2],
    pub porous: [Porous; 2],
    /// Resistance of wet pores to oxygen that does not depend on the pressure, s/m.
    pub film: Real,
    /// Resistance of plates and contacts to electrons, Ω·m².
    pub contact: Real,
    /// Volume of the channels over the area of the cell, m.
    pub depth: [Real; 2],
    /// Heat capacity over the area of the cell, J/(m²·K).
    pub heat: Real,
    /// Hydrogen flows against the air.
    pub counter: bool,
}

/// Gas fed to the channels, mol/s, in K and Pa.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Feed {
    pub hydrogen: Real,
    /// Water with the hydrogen.
    pub damp: Real,
    pub oxygen: Real,
    pub nitrogen: Real,
    /// Water with the air.
    pub moist: Real,
    pub temperature: [Real; 2],
    /// Pressure in the channels.
    pub pressure: [Real; 2],
    /// Heat taken away by the coolant, W.
    pub cooling: Real,
}

impl Feed {
    /// Dry air with this much oxygen in it.
    pub fn air(mut self, oxygen: Real) -> Self {
        self.oxygen = oxygen;
        self.nitrogen = oxygen * (1.0 - AIR) / AIR;
        self
    }

    /// Enthalpy of all gas per second, W.
    pub fn enthalpy(&self) -> Real {
        let [a, c] = self.temperature;
        self.hydrogen * H2.enthalpy(a)
            + self.damp * H2O.enthalpy(a)
            + self.oxygen * O2.enthalpy(c)
            + self.nitrogen * N2.enthalpy(c)
            + self.moist * H2O.enthalpy(c)
    }
}

/// Share of oxygen in dry air; argon counts as nitrogen.
pub const AIR: Real = 0.2095;

/// What the cell is connected to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load {
    /// A, as far as the cell can give it above zero volts.
    Current(Real),
    /// V.
    Voltage(Real),
    /// A counter-voltage in V behind a resistance in Ω: a motor, a battery, or a plain resistor
    /// at 0 V.
    Against(Real, Real),
}

/// Voltage that is lost on the way from the open voltage at the gas in the channels, V.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Losses {
    /// Without any loss.
    pub open: Real,
    pub activation: Real,
    pub resistance: Real,
    /// Because the gas is thinner at the catalyst than in the channel.
    pub transport: Real,
}

impl Losses {
    pub fn voltage(&self) -> Real {
        self.open - self.activation - self.resistance - self.transport
    }

    fn add(&mut self, other: &Self, share: Real) {
        self.open += share * other.open;
        self.activation += share * other.activation;
        self.resistance += share * other.resistance;
        self.transport += share * other.transport;
    }
}

/// Amounts since the start: mol and J.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CellTally {
    pub time: Real,
    /// Electrons through the wire, C.
    pub charge: Real,
    pub electric: Real,
    /// Hydrogen, oxygen, nitrogen and water that came in and went out.
    pub fed: [Real; 4],
    pub left: [Real; 4],
    /// Hydrogen that seeped through and burnt without current.
    pub seeped: Real,
    /// Water made, and water that went out as liquid.
    pub made: Real,
    pub liquid: Real,
    /// Water that the membrane took from the hydrogen side, less what it gave back.
    pub crossed: Real,
    pub enthalpy_in: Real,
    pub enthalpy_out: Real,
    pub cooling: Real,
    /// Heat of the reaction, of the losses and of the seeping hydrogen.
    pub heat: Real,
}

/// Result of a step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CellStep {
    /// Mean over the step.
    pub voltage: Real,
    pub current: Real,
    /// Mean flow out of the hydrogen side: gas, vapour and liquid, mol/s.
    pub spent: [Real; 3],
    /// Enthalpy of that flow, W.
    pub spent_enthalpy: Real,
}

/// Running state of a cell. Amounts are for the whole cell, mol.
#[derive(Clone, Debug, PartialEq)]
pub struct CellState {
    /// Hydrogen and water in each segment.
    pub fuel: Vec<[Real; 2]>,
    /// Oxygen, nitrogen and water in each segment.
    pub air: Vec<[Real; 3]>,
    /// Water content through the membrane in each segment.
    pub membrane: Vec<Vec<Real>>,
    /// Water activity at both faces of the membrane.
    faces: Vec<[Real; 2]>,
    /// Current density of each segment, A/m².
    pub density: Vec<Real>,
    pub temperature: Real,
    pub voltage: Real,
    /// Losses in the last step, averaged over the cell by the current.
    pub losses: Losses,
    pub tally: CellTally,
    energy: Real,
}

/// What the voltage of a segment depends on beside its current.
#[derive(Clone, Copy, Debug)]
struct Site {
    t: Real,
    /// Pressures of hydrogen and oxygen in the channel.
    hydrogen: Real,
    oxygen: Real,
    /// Fall of the pressures at the catalyst per current density.
    thin: [Real; 2],
    /// Current density of the seeping hydrogen.
    seep: Real,
    ohmic: Real,
    exchange: [Real; 2],
    order: Real,
    limit: Real,
    /// Reversible voltage with the pressures in the channel.
    open: Real,
}

impl Site {
    /// Pressure of oxygen at the catalyst, Pa.
    fn oxygen(&self, i: Real) -> Real {
        (self.oxygen - self.thin[1] * (i + self.seep)).max(1e-6 * BAR)
    }

    fn losses(&self, i: Real) -> Losses {
        let unit = MOLAR * self.t / FARADAY;
        let slip = |drive: Real, i0: Real| unit * (drive / (2.0 * i0)).asinh();
        let there = (self.hydrogen - self.thin[0] * i).max(1e-6 * BAR);
        let near = self.oxygen(i);
        let hampered = self.exchange[1] * (near / ATMOSPHERE).powf(self.order);
        let free = self.exchange[1] * (self.oxygen.max(1e-6 * BAR) / ATMOSPHERE).powf(self.order);
        let anode = slip(i, self.exchange[0]);
        let activation = slip(i + self.seep, free) + anode;
        let total = slip(i + self.seep, hampered) + anode;
        let thinned =
            there / self.hydrogen.max(1e-6 * BAR) * (near / self.oxygen.max(1e-6 * BAR)).sqrt();
        Losses {
            open: self.open,
            activation,
            resistance: self.ohmic * i,
            transport: total - activation - 0.5 * unit * thinned.ln(),
        }
    }

    /// The supply of gas holds the current back.
    fn cut(&self, i: Real) -> bool {
        i >= self.limit - 1e-6 * self.limit.abs()
    }

    /// Change of the voltage with the current density.
    fn slope(&self, i: Real) -> Real {
        let unit = MOLAR * self.t / FARADAY;
        let floor = 1e-6 * BAR;
        // Below the least pressure the gas no longer follows the current.
        let falling = |p: Real, thin: Real| if p > floor { thin / p } else { 0.0 };
        let there = falling(self.hydrogen - self.thin[0] * i, self.thin[0]);
        let near = self.oxygen - self.thin[1] * (i + self.seep);
        let falls = falling(near, self.thin[1]);
        let hampered = self.exchange[1] * (near.max(floor) / ATMOSPHERE).powf(self.order);
        let [a, c] = [
            i / (2.0 * self.exchange[0]),
            (i + self.seep) / (2.0 * hampered),
        ];
        let anode = 0.5 / self.exchange[0] / a.hypot(1.0);
        let cathode = (0.5 / hampered + c * self.order * falls) / c.hypot(1.0);
        -self.ohmic - unit * (anode + cathode + 0.5 * there + 0.25 * falls)
    }

    /// Current density at which the segment has this voltage, found between bounds that
    /// bisection narrows where Newton's step leaves them.
    fn current(&self, voltage: Real, guess: Real) -> (Real, Real) {
        self.solve(voltage, guess, [1e-9, 1e-9])
    }

    /// The same, settled to a share of the current and to a voltage.
    fn solve(&self, voltage: Real, guess: Real, close: [Real; 2]) -> (Real, Real) {
        let (mut low, mut high) = (-2.0e4, self.limit);
        let mut i = guess.clamp(low, high);
        let mut slope = -1.0;
        for _ in 0..100 {
            let gap = self.losses(i).voltage() - voltage;
            if gap > 0.0 {
                low = i;
            } else {
                high = i;
            }
            slope = self.slope(i);
            let next = i - gap / slope;
            let next = if next > low && next < high {
                next
            } else {
                0.5 * (low + high)
            };
            let moved = (next - i).abs();
            i = next;
            // Near the limit the voltage is so steep that both have to settle.
            let settled = moved < close[0] * (i.abs() + 1.0) && gap.abs() < close[1];
            if settled || high - low < 1e-6 * close[0] * (i.abs() + 1.0) {
                break;
            }
        }
        (i, slope)
    }
}

/// Gas and liquid that leave a segment.
#[derive(Clone, Copy, Debug, Default)]
struct Away {
    share: Real,
    vapour: Real,
    liquid: Real,
}

/// Lets out what does not fit: `dry` moles of gas and `water` in a space for `room` moles of gas,
/// where vapour can be at most `damp` times the dry gas.
fn overflow(dry: Real, water: Real, room: Real, damp: Real) -> Away {
    let vapour = water.min(damp * dry);
    let share = (1.0 - room / (dry + vapour).max(1e-300)).max(0.0);
    Away {
        share,
        vapour: share * vapour,
        liquid: share * (water - vapour),
    }
}

impl Cell {
    pub fn validate(&self) -> Result<(), &'static str> {
        self.membrane.validate()?;
        let positive = [
            self.area,
            self.depth[0],
            self.depth[1],
            self.heat,
            self.electrodes[0].roughness,
            self.electrodes[1].roughness,
            self.electrodes[0].exchange,
            self.electrodes[1].exchange,
            self.porous[0].openness,
            self.porous[1].openness,
        ];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) || self.segments == 0 {
            return Err("cell sizes, electrodes and layers must be positive");
        }
        if !(self.film >= 0.0 && self.contact >= 0.0) {
            return Err("film and contact resistance must be nonnegative");
        }
        Ok(())
    }

    /// Cell filled with the gas of `feed` at a temperature, without current.
    pub fn start(&self, feed: &Feed, temperature: Real) -> CellState {
        let n = self.segments;
        let part = |k: usize| {
            feed.pressure[k] * self.depth[k] * self.area / (n as Real * MOLAR * temperature)
        };
        let most = |k: usize| (saturation(temperature) / feed.pressure[k]).min(0.9);
        let damp = |water: Real, dry: Real, k: usize| (water / (water + dry)).min(most(k));
        let wet = [
            damp(feed.damp, feed.hydrogen.max(1e-12), 0),
            damp(feed.moist, (feed.oxygen + feed.nitrogen).max(1e-12), 1),
        ];
        let activity = [0, 1].map(|k| wet[k] * feed.pressure[k] / saturation(temperature));
        let content = crate::membrane::uptake(0.5 * (activity[0] + activity[1]));
        let mut state = CellState {
            fuel: vec![[part(0) * (1.0 - wet[0]), part(0) * wet[0]]; n],
            air: vec![
                [
                    part(1) * (1.0 - wet[1]) * AIR,
                    part(1) * (1.0 - wet[1]) * (1.0 - AIR),
                    part(1) * wet[1],
                ];
                n
            ],
            membrane: vec![vec![content; self.membrane.nodes]; n],
            faces: vec![activity; n],
            density: vec![0.0; n],
            temperature,
            voltage: 1.0,
            losses: Losses::default(),
            tally: CellTally::default(),
            energy: 0.0,
        };
        state.energy = self.energy(&state, temperature)[0];
        state
    }

    /// Water in the membrane, mol.
    pub fn soaked(&self, state: &CellState) -> Real {
        let each = self.area / self.segments as Real;
        state
            .membrane
            .iter()
            .map(|w| each * self.membrane.held(w))
            .sum()
    }

    /// Hydrogen, oxygen, nitrogen and water in the cell, mol.
    pub fn held(&self, state: &CellState) -> [Real; 4] {
        let mut sum = [0.0, 0.0, 0.0, self.soaked(state)];
        for (f, a) in state.fuel.iter().zip(&state.air) {
            for (k, amount) in [(0, f[0]), (3, f[1]), (1, a[0]), (2, a[1]), (3, a[2])] {
                sum[k] += amount;
            }
        }
        sum
    }

    /// Moles of gas that fill a segment of a side.
    fn room(&self, side: usize, pressure: Real, t: Real) -> Real {
        pressure * self.depth[side] * self.area / (self.segments as Real * MOLAR * t)
    }

    /// Water vapour that fits into a segment of a side.
    fn damp(&self, side: usize, t: Real) -> Real {
        self.room(side, saturation(t), t)
    }

    /// Internal energy of the cell at `t` and its slope over the temperature.
    fn energy(&self, state: &CellState, t: Real) -> [Real; 2] {
        let at = |t: Real| {
            let held = self.held(state);
            let steam: Real = (0..self.segments)
                .map(|k| {
                    state.fuel[k][1].min(self.damp(0, t)) + state.air[k][2].min(self.damp(1, t))
                })
                .sum();
            let gas = |m: &molla_combustion::Molecule| m.enthalpy(t) - MOLAR * t;
            self.heat * self.area * t
                + held[0] * gas(&H2)
                + held[1] * gas(&O2)
                + held[2] * gas(&N2)
                + steam * gas(&H2O)
                + (held[3] - steam) * liquid_enthalpy(t)
        };
        let e = at(t);
        [e, (at(t + 0.01) - e) / 0.01]
    }

    /// Energy held, J.
    pub fn stored(&self, state: &CellState) -> Real {
        state.energy
    }

    fn site(&self, state: &CellState, feed: &Feed, k: usize, h: Real) -> Site {
        let t = state.temperature;
        let (fuel, air) = (state.fuel[k], state.air[k]);
        let pressures = |side: usize, dry: Real, water: Real| {
            let steam = water.min(self.damp(side, t));
            let unit =
                feed.pressure[side] / (dry + steam).max(self.room(side, feed.pressure[side], t));
            (unit, steam * unit)
        };
        let (fu, _) = pressures(0, fuel[0], fuel[1]);
        let (au, vapour) = pressures(1, air[0] + air[1], air[2]);
        let (hydrogen, oxygen) = (fu * fuel[0], au * air[0]);
        let water = &state.membrane[k];
        let seep = 2.0 * FARADAY * self.membrane.seepage(water, hydrogen, t);
        let film = [0, 1].map(|s| {
            let e = &self.electrodes[s];
            [0.0, self.film][s] + e.film / e.roughness
        });
        let layer = [0, 1]
            .map(|s| film[s] + self.porous[s].resistance(self.porous[s].gas, t, feed.pressure[s]));
        let thin = [
            layer[0] * MOLAR * t / (2.0 * FARADAY),
            layer[1] * MOLAR * t / (4.0 * FARADAY),
        ];
        let sheet: Real = [(0, water[0]), (1, water[water.len() - 1])]
            .iter()
            .map(|&(s, content)| {
                let e = &self.electrodes[s];
                let carried = self.membrane.conductivity(content, t) * e.ionomer.powf(1.5);
                e.thickness / (3.0 * carried)
            })
            .sum();
        let each = self.area / self.segments as Real;
        let near = [
            2.0 * FARADAY * 0.5 * fuel[0] / (each * h),
            4.0 * FARADAY * 0.5 * air[0] / (each * h),
        ];
        let seep = seep.min(0.5 * near[0]).min(0.5 * near[1]);
        let limit = (hydrogen / thin[0])
            .min(oxygen / thin[1] - seep)
            .min(near[0] - seep)
            .min(near[1] - seep);
        let [a, c] = &self.electrodes;
        let vapour = vapour.max(1e-3 * saturation(t));
        Site {
            t,
            open: reversible(t, hydrogen, oxygen, vapour),
            hydrogen,
            oxygen,
            thin,
            seep,
            ohmic: self.contact + sheet + self.membrane.resistance(water, t),
            exchange: [a.exchange(t, hydrogen), c.exchange(t, ATMOSPHERE)],
            order: c.order,
            limit: limit.max(-1.9e4),
        }
    }

    /// Voltage and current densities under a load.
    fn balance(&self, sites: &[Site], state: &mut CellState, load: Load) -> Real {
        let each = self.area / self.segments as Real;
        let mut sum = |v: Real| {
            let (mut total, mut slope) = (0.0, 0.0);
            for (site, i) in sites.iter().zip(&mut state.density) {
                let (new, s) = site.current(v, *i);
                *i = new;
                total += each * new;
                slope += each / s;
            }
            (total, slope)
        };
        let wanted = |v: Real| match load {
            Load::Current(i) => (i, 0.0),
            Load::Voltage(_) => (0.0, 0.0),
            Load::Against(back, r) => ((v - back) / r, 1.0 / r),
        };
        if let Load::Voltage(v) = load {
            sum(v);
            return v;
        }
        let (mut low, mut high) = (0.0, CEILING);
        if sum(low).0 <= wanted(low).0 {
            return low;
        }
        let mut v = state.voltage.clamp(0.01, CEILING - 0.01);
        for _ in 0..80 {
            let (total, slope) = sum(v);
            let (want, rise) = wanted(v);
            let gap = total - want;
            if gap > 0.0 {
                low = v;
            } else {
                high = v;
            }
            let next = v - gap / (slope - rise);
            let next = if next > low && next < high {
                next
            } else {
                0.5 * (low + high)
            };
            let moved = (next - v).abs();
            v = next;
            if moved < 1e-11 || high - low < 1e-12 {
                break;
            }
        }
        sum(v);
        v
    }

    /// Resistance to protons and electrons without that inside the catalyst layers, Ω·m².
    pub fn resistance(&self, state: &CellState) -> Real {
        let t = state.temperature;
        let paths = state
            .membrane
            .iter()
            .map(|w| 1.0 / (self.contact + self.membrane.resistance(w, t)));
        self.segments as Real / paths.sum::<Real>()
    }

    /// Runs the cell on by `dt` under a load.
    pub fn advance(&self, state: &mut CellState, feed: &Feed, load: Load, dt: Real) -> CellStep {
        let count = (dt / LONGEST).ceil().max(1.0);
        let mut mean = CellStep::default();
        for _ in 0..count as usize {
            let s = self.substep(state, feed, load, dt / count);
            mean.voltage += s.voltage / count;
            mean.current += s.current / count;
            mean.spent_enthalpy += s.spent_enthalpy / count;
            for (sum, x) in mean.spent.iter_mut().zip(s.spent) {
                *sum += x / count;
            }
        }
        mean
    }

    fn substep(&self, state: &mut CellState, feed: &Feed, load: Load, h: Real) -> CellStep {
        let n = self.segments;
        let each = self.area / n as Real;
        let t = state.temperature;
        let sites: Vec<Site> = (0..n).map(|k| self.site(state, feed, k, h)).collect();
        let voltage = self.balance(&sites, state, load);
        state.voltage = voltage;
        let current: Real = state.density.iter().map(|i| each * i).sum();
        let vapour_layer = [0, 1].map(|s| {
            let p = &self.porous[s];
            Membrane::gas_resistance(p.resistance(p.vapour, t, feed.pressure[s]), t)
        });
        let tally = &mut state.tally;
        let mut seeped = 0.0;
        state.losses = Losses::default();
        for k in 0..n {
            let (i, seep) = (state.density[k], sites[k].seep);
            let share = if current > 1e-6 * self.area {
                each * i / current
            } else {
                1.0 / n as Real
            };
            let mut losses = sites[k].losses(i);
            // Where the supply cuts the current, the rest of the voltage is lost to lack of gas.
            if sites[k].cut(i) {
                losses.transport += losses.voltage() - voltage;
            }
            state.losses.add(&losses, share);
            let moles = |charge: Real, electrons: Real| each * h * charge / (electrons * FARADAY);
            let made = (i + seep) / (2.0 * FARADAY);
            let activity = [
                state.fuel[k][1] / self.damp(0, t),
                state.air[k][2] / self.damp(1, t),
            ];
            let faces = [0, 1].map(|s| Face {
                activity: activity[s],
                resistance: vapour_layer[s],
                last: state.faces[k][s],
            });
            let water = &mut state.membrane[k];
            let flow = self.membrane.advance(water, faces, i, made, t, h);
            state.faces[k] = flow.activity;
            state.fuel[k][0] -= moles(i + seep, 2.0);
            state.fuel[k][1] += each * h * flow.out[0];
            state.air[k][0] -= moles(i + seep, 4.0);
            state.air[k][2] += each * h * flow.out[1];
            seeped += moles(seep, 2.0);
            tally.made += each * h * made;
            tally.crossed -= each * h * flow.out[0];
            tally.heat += each * h * (made * self.reaction_heat(t) - i * voltage);
        }
        let [left, spent] = self.sweep(state, feed, h);
        let tally = &mut state.tally;
        tally.time += h;
        tally.charge += h * current;
        tally.electric += h * current * voltage;
        tally.seeped += seeped;
        let fed = [
            feed.hydrogen,
            feed.oxygen,
            feed.nitrogen,
            feed.damp + feed.moist,
        ];
        for (sum, x) in tally.fed.iter_mut().zip(fed) {
            *sum += h * x;
        }
        for (sum, x) in tally
            .left
            .iter_mut()
            .zip([left[0], left[1], left[2], left[3] + left[4]])
        {
            *sum += x;
        }
        tally.liquid += left[4];
        let enthalpy_in = h * feed.enthalpy();
        let out = left[5];
        tally.enthalpy_in += enthalpy_in;
        tally.enthalpy_out += out;
        tally.cooling += h * feed.cooling;
        state.energy += enthalpy_in - out - h * (feed.cooling + current * voltage);
        let mut warm = t;
        for _ in 0..20 {
            let [e, slope] = self.energy(state, warm);
            let step = (state.energy - e) / slope;
            warm += step.clamp(-20.0, 20.0);
            if step.abs() < 1e-11 * warm {
                break;
            }
        }
        state.temperature = warm;
        CellStep {
            voltage,
            current,
            spent: [spent[0] / h, spent[1] / h, spent[2] / h],
            spent_enthalpy: spent[3] / h,
        }
    }

    /// Heat of the reaction to liquid water at `t`, J/mol of hydrogen.
    fn reaction_heat(&self, t: Real) -> Real {
        H2.enthalpy(t) + 0.5 * O2.enthalpy(t) - liquid_enthalpy(t)
    }

    /// Feeds both channels and passes on from segment to segment what does not fit. Returns what
    /// left as hydrogen, oxygen, nitrogen, vapour, liquid and enthalpy, and what
    /// left the hydrogen side as gas, vapour, liquid and enthalpy.
    fn sweep(&self, state: &mut CellState, feed: &Feed, h: Real) -> [[Real; 6]; 2] {
        let (n, t) = (self.segments, state.temperature);
        let mut left = [0.0; 6];
        let mut moving = [h * feed.hydrogen, h * feed.damp];
        let (mut vapour, mut liquid) = (0.0, 0.0);
        for j in 0..n {
            let k = if self.counter { n - 1 - j } else { j };
            let own = &mut state.fuel[k];
            own[0] += moving[0];
            own[1] += moving[1];
            let room = self.room(0, feed.pressure[0], t);
            let damp = saturation(t) / (feed.pressure[0] - saturation(t)).max(1e-3 * BAR);
            let away = overflow(own[0], own[1], room, damp);
            moving = [away.share * own[0], away.vapour + away.liquid];
            (vapour, liquid) = (away.vapour, away.liquid);
            own[0] -= moving[0];
            own[1] -= moving[1];
        }
        let warmth =
            moving[0] * H2.enthalpy(t) + vapour * H2O.enthalpy(t) + liquid * liquid_enthalpy(t);
        let spent = [moving[0], vapour, liquid, warmth, 0.0, 0.0];
        left[0] = moving[0];
        left[3] = vapour;
        left[4] = liquid;
        left[5] = warmth;
        let mut moving = [h * feed.oxygen, h * feed.nitrogen, h * feed.moist];
        for own in &mut state.air {
            for (o, m) in own.iter_mut().zip(moving) {
                *o += m;
            }
            let room = self.room(1, feed.pressure[1], t);
            let damp = saturation(t) / (feed.pressure[1] - saturation(t)).max(1e-3 * BAR);
            let away = overflow(own[0] + own[1], own[2], room, damp);
            moving = [
                away.share * own[0],
                away.share * own[1],
                away.vapour + away.liquid,
            ];
            (vapour, liquid) = (away.vapour, away.liquid);
            for (o, m) in own.iter_mut().zip(moving) {
                *o -= m;
            }
        }
        left[1] = moving[0];
        left[2] = moving[1];
        left[3] += vapour;
        left[4] += liquid;
        left[5] += moving[0] * O2.enthalpy(t)
            + moving[1] * N2.enthalpy(t)
            + vapour * H2O.enthalpy(t)
            + liquid * liquid_enthalpy(t);
        [left, spent]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_slope_is_that_of_the_voltage() {
        let cell = Cell::laboratory(25e-4);
        let mut feed = Feed::default().air(6e-5);
        feed.hydrogen = 1.8e-4;
        feed.temperature = [343.15; 2];
        feed.pressure = [1.5e5; 2];
        let state = cell.start(&feed, 343.15);
        let site = cell.site(&state, &feed, 0, 1e-3);
        for share in [-0.1, 0.0, 0.01, 0.3, 0.8, 0.99] {
            let i = share * site.limit;
            let d = 1e-3;
            let change = site.losses(i + d).voltage() - site.losses(i - d).voltage();
            let gap = site.slope(i) / (change / (2.0 * d)) - 1.0;
            assert!(gap.abs() < 1e-5, "{share}: {gap}");
        }
    }

    #[test]
    fn the_supply_holds_the_current_back_on_either_side_of_zero() {
        let cell = Cell::laboratory(25e-4);
        let feed = Feed::default();
        let state = cell.start(&feed, 343.15);
        let mut site = cell.site(&state, &feed, 0, 1e-3);
        for limit in [-50.0, 0.0, 50.0] {
            site.limit = limit;
            assert!(site.cut(limit) && site.cut(limit + 1.0), "{limit}");
            assert!(!site.cut(limit - 1.0), "{limit}");
        }
    }

    #[test]
    fn the_losses_of_a_starving_cell_add_up() {
        let mut cell = Cell::laboratory(25e-4);
        cell.segments = 10;
        let mut feed = Feed::default().air(23.0 / (4.0 * FARADAY));
        feed.hydrogen = 34.0 / (2.0 * FARADAY);
        feed.temperature = [343.15; 2];
        feed.pressure = [1.5e5; 2];
        let mut state = cell.start(&feed, 343.15);
        let mut worst = (0.0, String::new());
        for k in 0..6000 {
            feed.cooling = 12.0 * (state.temperature - 343.15);
            // Rising current, then a motor that stands still.
            let load = if k < 4000 {
                Load::Current(6e-3 * f64::from(k))
            } else {
                Load::Against(0.0, 5e-3)
            };
            let h = 1e-3;
            let sites: Vec<_> = (0..10).map(|j| cell.site(&state, &feed, j, h)).collect();
            cell.advance(&mut state, &feed, load, h);
            let gap = (state.losses.voltage() - state.voltage).abs();
            if gap > worst.0 {
                let left = |j: usize| {
                    let i = state.density[j];
                    let gap = sites[j].losses(i).voltage() - state.voltage;
                    (j, i, sites[j].limit, gap)
                };
                let one = (0..10).map(left).filter(|l| !sites[l.0].cut(l.1));
                let one = one.max_by(|a, b| a.3.abs().total_cmp(&b.3.abs()));
                worst = (gap, format!("step {k}, {:.3} V: {one:?}", state.voltage));
            }
        }
        println!("largest gap {:.1e} V at {}", worst.0, worst.1);
        assert!(worst.0 < 1e-6);
    }

    #[test]
    fn the_voltage_settles_where_oxygen_runs_out() {
        let cell = Cell::laboratory(25e-4);
        let mut feed = Feed::default().air(6e-5);
        feed.hydrogen = 1.8e-4;
        feed.temperature = [343.15; 2];
        feed.pressure = [1.5e5; 2];
        let state = cell.start(&feed, 343.15);
        let site = cell.site(&state, &feed, 0, 1e-3);
        let worst = |close: [Real; 2]| {
            let gaps = (1..100).map(|k| {
                let v = 0.008 * f64::from(k);
                let (i, _) = site.solve(v, 100.0, close);
                (site.losses(i).voltage() - v).abs()
            });
            gaps.fold(0.0, Real::max)
        };
        // Settled by the current alone, then by both.
        let [a, b] = [1e-6, 1e-9].map(|c| worst([c, Real::INFINITY]));
        let both = worst([1e-9, 1e-9]);
        println!("volts left over: {a:.1e} and {b:.1e} by the current alone, {both:.1e} by both");
        assert!(both < 1e-8);
    }
}
