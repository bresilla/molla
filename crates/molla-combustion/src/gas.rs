//! Ideal gas of three lumped species: air, fuel vapour and burnt gas.
//!
//! Enthalpies are zero at [`REFERENCE`]; the chemical energy of the fuel is
//! part of the energy of its vapour, so burning only moves mass between
//! species. Hot air and burnt gas are in chemical equilibrium.

use crate::dissociation::Dissociation;
use crate::molecule::{AR, CO2, H2, H2O, Molecule, N2, O2};
use molla_math::Real;
use std::sync::Arc;

/// Temperature of zero enthalpy, K.
pub const REFERENCE: Real = 298.15;

/// Universal gas constant, J/(mol·K).
pub const MOLAR: Real = 8.314_462_618;

/// Coefficients of `T^0..T^4` and `T^-2` in a heat capacity, J/(kg·K).
type Polynomial = [Real; 6];

/// One lumped species with its heat capacity at constant pressure in two ranges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Species {
    /// Specific gas constant, J/(kg·K).
    pub r: Real,
    low: Polynomial,
    high: Polynomial,
    split: Real,
    /// Integration constants of the enthalpy in the two ranges.
    enthalpy: [Real; 2],
}

fn capacity(c: &Polynomial, t: Real) -> Real {
    c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * c[4]))) + c[5] / (t * t)
}

fn integral(c: &Polynomial, t: Real) -> Real {
    t * (c[0] + t * (c[1] / 2.0 + t * (c[2] / 3.0 + t * (c[3] / 4.0 + t * c[4] / 5.0)))) - c[5] / t
}

impl Species {
    /// Species from its gas constant and heat capacities below and above `split`.
    pub fn new(r: Real, low: Polynomial, high: Polynomial, split: Real) -> Self {
        let h = -integral(&low, REFERENCE);
        Self {
            r,
            low,
            high,
            split,
            enthalpy: [h, h + integral(&low, split) - integral(&high, split)],
        }
    }

    /// Species of constant heat capacity ratio `gamma`.
    pub fn constant(r: Real, gamma: Real) -> Self {
        let c = [r * gamma / (gamma - 1.0), 0.0, 0.0, 0.0, 0.0, 0.0];
        Self::new(r, c, c, 1000.0)
    }

    /// Mixture of the [`FROZEN`] molecules given in mol/kg.
    fn blend(moles: &[Real; 5]) -> Self {
        let mix = |pick: fn(&Molecule) -> &[Real; 7]| {
            let mut c = [0.0; 6];
            for (n, m) in moles.iter().zip(FROZEN) {
                for (c, a) in c.iter_mut().zip(&pick(m)[..5]) {
                    *c += n * a * MOLAR;
                }
            }
            c
        };
        let r = moles.iter().sum::<Real>() * MOLAR;
        Self::new(r, mix(|m| &m.low), mix(|m| &m.high), 1000.0)
    }

    fn range(&self, t: Real) -> (&Polynomial, usize) {
        if t < self.split {
            (&self.low, 0)
        } else {
            (&self.high, 1)
        }
    }

    /// Heat capacity at constant pressure, J/(kg·K).
    pub fn cp(&self, t: Real) -> Real {
        capacity(self.range(t).0, t)
    }

    /// Enthalpy above [`REFERENCE`], J/kg.
    pub fn h(&self, t: Real) -> Real {
        let (c, i) = self.range(t);
        integral(c, t) + self.enthalpy[i]
    }
}

/// Molecules of cold air and burnt gas.
const FROZEN: [&Molecule; 5] = [&CO2, &H2O, &N2, &AR, &O2];

/// Moles of oxygen, nitrogen and argon in a mole of dry air.
const AIR: [Real; 3] = [0.2095, 0.7812, 0.0093];

/// Working gas of an engine: air, one fuel and its burnt gas.
#[derive(Clone, Debug, PartialEq)]
pub struct Gas {
    /// Air, fuel vapour and burnt gas.
    pub species: [Species; 3],
    /// Mass of air that burns a unit mass of fuel.
    pub air_fuel: Real,
    /// Lower heating value of the liquid fuel, J/kg.
    pub heating: Real,
    /// Heat of evaporation of the fuel, J/kg.
    pub latent: Real,
    /// Cetane number, for the ignition delay of a diesel spray.
    pub cetane: Real,
    /// Least and most fuel that a spark lights, over the fuel that the air can burn.
    pub flammable: [Real; 2],
    /// Carbon dioxide and water in the burnt gas, by mass.
    pub made: [Real; 2],
    /// Equilibrium of the hot gas; the gas stays frozen without it.
    pub dissociation: Option<Arc<Dissociation>>,
}

impl Gas {
    /// Fuel `C_n H_m` with its vapour heat capacity as `a0 + a1 t + a2 t² + a3 t³
    /// + a4 / t²` in cal/(mol·K) for `t = T / 1000 K`.
    pub fn hydrocarbon(
        carbon: Real,
        hydrogen: Real,
        vapour: [Real; 5],
        heating: Real,
        latent: Real,
        cetane: Real,
    ) -> Self {
        let mass = carbon * 12.011e-3 + hydrogen * 1.008e-3;
        let unit = 4.184 / mass;
        let [a, b, c, d, e] = vapour;
        let fuel = [
            a * unit,
            b * unit * 1e-3,
            c * unit * 1e-6,
            d * unit * 1e-9,
            0.0,
            e * unit * 1e6,
        ];
        let fuel = Species::new(MOLAR / mass, fuel, fuel, 1000.0);
        Self {
            latent,
            cetane,
            ..Self::burning(carbon, hydrogen, fuel, heating)
        }
    }

    /// Gaseous fuel `C_n H_m` of this heat capacity and heating value.
    fn burning(carbon: Real, hydrogen: Real, fuel: Species, heating: Real) -> Self {
        let mass = carbon * 12.011e-3 + hydrogen * 1.008e-3;
        let oxygen = carbon + hydrogen / 4.0;
        let [o, n, ar] = AIR.map(|x| x / AIR[0] * oxygen);
        let per_mass = |moles: [Real; 5]| {
            let pairs = moles.iter().zip(FROZEN);
            let mass: Real = pairs.map(|(n, m)| n * m.mass).sum();
            (moles.map(|n| n / mass), mass)
        };
        let (air, needed) = per_mass([0.0, 0.0, n, ar, o]);
        let (burnt, _) = per_mass([carbon, 0.5 * hydrogen, n, ar, 0.0]);
        Self {
            species: [Species::blend(&air), fuel, Species::blend(&burnt)],
            air_fuel: needed / mass,
            heating,
            latent: 0.0,
            cetane: 0.0,
            flammable: [0.5, 2.0],
            made: [burnt[0] * CO2.mass, burnt[1] * H2O.mass],
            dissociation: Some(Arc::new(Dissociation::new(air, burnt))),
        }
    }

    /// Petrol, C8.26 H15.5.
    pub fn petrol() -> Self {
        let vapour = [-24.078, 256.63, -201.68, 64.750, 0.5808];
        Self::hydrocarbon(8.26, 15.5, vapour, 44.0e6, 350e3, 15.0)
    }

    /// Diesel fuel, C10.8 H18.7.
    pub fn diesel() -> Self {
        let vapour = [-9.1063, 246.97, -143.74, 32.329, 0.0518];
        Self::hydrocarbon(10.8, 18.7, vapour, 42.8e6, 270e3, 50.0)
    }

    /// Hydrogen. It burns between 4 and 75 percent by volume in air.
    pub fn hydrogen() -> Self {
        let scale =
            |a: &[Real; 7]| [a[0], a[1], a[2], a[3], a[4], 0.0].map(|a| a * MOLAR / H2.mass);
        let fuel = Species::new(MOLAR / H2.mass, scale(&H2.low), scale(&H2.high), 1000.0);
        let heat = H2.enthalpy(REFERENCE) + 0.5 * O2.enthalpy(REFERENCE) - H2O.enthalpy(REFERENCE);
        let rich = |share: Real| share / (1.0 - share) / (2.0 * AIR[0]);
        Self {
            flammable: [rich(0.04), rich(0.75)],
            ..Self::burning(0.0, 2.0, fuel, heat / H2.mass)
        }
    }

    /// Chemical energy of the fuel vapour at [`REFERENCE`], J/kg.
    pub fn chemical(&self) -> Real {
        self.heating + self.latent
    }
}

/// Temperature, pressure and frozen properties of a filled volume.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Thermo {
    pub temperature: Real,
    pub pressure: Real,
    /// Gas constant and heat capacity ratio.
    pub r: Real,
    pub gamma: Real,
}

/// Mass of air, fuel vapour and burnt gas in a volume and their internal
/// energy, or the flow of the same through an opening with its enthalpy.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Contents {
    pub mass: [Real; 3],
    pub energy: Real,
}

impl Contents {
    /// Species of mass fractions `share` filling `volume` at `pressure` and `t`.
    pub fn fill(gas: &Gas, share: [Real; 3], pressure: Real, volume: Real, t: Real) -> Self {
        let one = Self {
            mass: share,
            energy: 0.0,
        };
        let [h, _, mr] = one.enthalpy(gas, t, pressure);
        let total = pressure * volume / (mr * t);
        Self {
            mass: share.map(|y| y * total),
            energy: total * h - pressure * volume,
        }
    }

    pub fn total(&self) -> Real {
        self.mass.iter().sum()
    }

    /// `self + h * rate`.
    pub fn plus(&self, rate: &Self, h: Real) -> Self {
        let mut out = *self;
        for (m, r) in out.mass.iter_mut().zip(rate.mass) {
            *m += h * r;
        }
        out.energy += h * rate.energy;
        out
    }

    /// Enthalpy with the chemical energy of the fuel in J, its slope over
    /// temperature, and mass times gas constant, at `t` and `p`.
    pub fn enthalpy(&self, gas: &Gas, t: Real, p: Real) -> [Real; 3] {
        let [mut h, mut slope, mut mr] = [self.mass[1] * gas.chemical(), 0.0, 0.0];
        for (m, s) in self.mass.iter().zip(&gas.species) {
            h += m * s.h(t);
            slope += m * s.cp(t);
            mr += m * s.r;
        }
        if let Some(table) = &gas.dissociation {
            let pool = self.mass[0] + self.mass[2];
            let [dh, ds, dr] = table.correction(t, p, self.mass[2] / pool.max(1e-300));
            h += pool * dh;
            slope += pool * ds;
            mr += pool * dr;
        }
        [h, slope, mr]
    }

    /// State that gives the held energy in `volume`, by Newton iteration from
    /// the temperature and pressure of `guess`.
    pub fn state(&self, gas: &Gas, volume: Real, guess: &Thermo) -> Thermo {
        let (mut t, mut p) = (guess.temperature, guess.pressure);
        for _ in 0..50 {
            let [h, slope, mr] = self.enthalpy(gas, t, p);
            let step = (h - mr * t - self.energy) / (slope - mr);
            let old = p;
            t = (t - step).clamp(0.5 * t, 2.0 * t);
            p = mr * t / volume;
            if step.abs() < 1e-9 * t && (p - old).abs() < 1e-7 * p {
                break;
            }
        }
        let [mut cp, mut r] = [0.0; 2];
        for (m, s) in self.mass.iter().zip(&gas.species) {
            cp += m * s.cp(t);
            r += m * s.r;
        }
        Thermo {
            temperature: t,
            pressure: p,
            r: r / self.total(),
            gamma: cp / (cp - r),
        }
    }

    /// [`Self::state`] by one Newton step, for gas that changes little since `last`. What the
    /// step leaves over is caught by the next one, as the energy itself is held.
    pub fn follow(&self, gas: &Gas, volume: Real, last: &Thermo) -> Thermo {
        let t = last.temperature;
        let [h, slope, mr] = self.enthalpy(gas, t, last.pressure);
        let step = (h - mr * t - self.energy) / (slope - mr);
        let t = (t - step).clamp(0.5 * t, 2.0 * t);
        Thermo {
            temperature: t,
            pressure: mr * t / volume,
            r: mr / self.total(),
            gamma: slope / (slope - mr),
        }
    }

    /// Flow at `rate` kg/s out of `volume` holding these contents at `pressure`.
    pub fn outflow(&self, rate: Real, pressure: Real, volume: Real) -> Self {
        let share = rate / self.total();
        Self {
            mass: self.mass.map(|m| share * m),
            energy: share * (self.energy + pressure * volume),
        }
    }
}
