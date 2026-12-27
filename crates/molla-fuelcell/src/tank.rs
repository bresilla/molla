//! Hydrogen under high pressure.

use molla_combustion::Ambient;
use molla_combustion::gas::MOLAR;
use molla_combustion::molecule::H2;
use molla_math::Real;

/// Terms `a (100 K / T)^b (p / 1 MPa)^c` that the compressibility has above one: the density
/// equation of Lemmon, Huber and Leachman, made for 220 to 1000 K and up to 70 MPa.
#[allow(
    clippy::approx_constant,
    reason = "3.14 is one of the published exponents"
)]
const TERMS: [[Real; 3]; 9] = [
    [0.058_884_60, 1.325, 1.0],
    [-0.061_361_11, 1.87, 1.0],
    [-0.002_650_473, 2.5, 2.0],
    [0.002_731_125, 2.8, 2.0],
    [0.001_802_374, 2.938, 2.42],
    [-0.001_150_707, 3.14, 2.63],
    [0.958_852_8e-4, 3.37, 3.0],
    [-0.110_904_0e-6, 3.75, 4.0],
    [0.126_440_3e-9, 4.0, 5.0],
];

/// Volume of the gas over that of an ideal gas at the same temperature and pressure in Pa.
pub fn compressibility(t: Real, p: Real) -> Real {
    let (warm, high) = (100.0 / t, p * 1e-6);
    let terms = TERMS
        .iter()
        .map(|[a, b, c]| a * warm.powf(*b) * high.powf(*c));
    1.0 + terms.sum::<Real>()
}

/// Density, kg/m³.
pub fn density(t: Real, p: Real) -> Real {
    p * H2.mass / (compressibility(t, p) * MOLAR * t)
}

/// Molar enthalpy, J/mol. The part above that of the ideal gas follows from the change of the
/// density with temperature.
pub fn enthalpy(t: Real, p: Real) -> Real {
    let (warm, high) = (100.0 / t, p * 1e-6);
    let terms = TERMS
        .iter()
        .map(|[a, b, c]| a * b / c * warm.powf(*b) * high.powf(*c));
    H2.enthalpy(t) + MOLAR * t * terms.sum::<Real>()
}

/// Molar internal energy, J/mol.
pub fn energy(t: Real, p: Real) -> Real {
    enthalpy(t, p) - compressibility(t, p) * MOLAR * t
}

/// Vessel with a wall at one temperature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tank {
    /// m³.
    pub volume: Real,
    /// Heat capacity of the wall, J/K.
    pub wall: Real,
    /// Heat passed from wall to gas, and from outside to the wall, W/K.
    pub inside: Real,
    pub outside: Real,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TankState {
    /// mol.
    pub amount: Real,
    /// Internal energy of the gas, J.
    pub energy: Real,
    pub temperature: Real,
    pub pressure: Real,
    pub wall: Real,
    /// Hydrogen taken less that filled in, mol, its enthalpy, and heat from outside, J.
    pub taken: Real,
    pub carried: Real,
    pub warmed: Real,
}

impl TankState {
    /// Hydrogen left, kg.
    pub fn mass(&self) -> Real {
        self.amount * H2.mass
    }
}

impl Tank {
    pub fn validate(&self) -> Result<(), &'static str> {
        let sizes = [self.volume, self.wall];
        if sizes.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err("tank volume and wall must be positive");
        }
        if !(self.inside >= 0.0 && self.outside >= 0.0) {
            return Err("tank heat transfer must be nonnegative");
        }
        Ok(())
    }

    /// Tank filled to a pressure at a temperature.
    pub fn filled(&self, pressure: Real, temperature: Real) -> TankState {
        let amount = density(temperature, pressure) * self.volume / H2.mass;
        TankState {
            amount,
            energy: amount * energy(temperature, pressure),
            temperature,
            pressure,
            wall: temperature,
            taken: 0.0,
            carried: 0.0,
            warmed: 0.0,
        }
    }

    /// Pressure at which `amount` fills the tank at `t`.
    fn pressure(&self, amount: Real, t: Real, guess: Real) -> Real {
        let ideal = amount * MOLAR * t / self.volume;
        let mut p = guess.max(1.0);
        for _ in 0..60 {
            let d = 1e-5 * p + 1.0;
            let gap = |p: Real| p - ideal * compressibility(t, p);
            let step = gap(p) * d / (gap(p + d) - gap(p));
            p = (p - step).max(0.2 * p);
            if step.abs() < 1e-11 * p {
                break;
            }
        }
        p
    }

    /// Takes out `rate` mol/s for `dt`, with the air outside at `ambient`. The gas leaves with the
    /// enthalpy it has halfway through the step.
    pub fn draw(&self, state: &mut TankState, rate: Real, ambient: Real, dt: Real) {
        self.run(state, rate, None, ambient, dt);
    }

    /// Fills in `rate` mol/s for `dt` from a station that delivers at this pressure and
    /// temperature. The gas in the tank is pressed together and warms.
    pub fn fill(
        &self,
        state: &mut TankState,
        rate: Real,
        station: Ambient,
        ambient: Real,
        dt: Real,
    ) {
        let brought = enthalpy(station.temperature, station.pressure);
        self.run(state, -rate, Some(brought), ambient, dt);
    }

    /// Moves gas out at `rate`, each mole with the enthalpy `each` or that of the gas inside.
    fn run(&self, state: &mut TankState, rate: Real, each: Option<Real>, ambient: Real, dt: Real) {
        let steps = (dt / 0.5)
            .max(rate.abs() * dt / (0.005 * state.amount).max(1e-9))
            .ceil()
            .max(1.0);
        let h = dt / steps;
        for _ in 0..steps as usize {
            let half = self.step(*state, *state, [rate, 0.5 * h], each, ambient);
            *state = self.step(*state, half, [rate, h], each, ambient);
        }
    }

    fn step(
        &self,
        from: TankState,
        at: TankState,
        [rate, h]: [Real; 2],
        each: Option<Real>,
        ambient: Real,
    ) -> TankState {
        let taken = (h * rate).min(0.999 * from.amount);
        let carried = taken * each.unwrap_or_else(|| enthalpy(at.temperature, at.pressure));
        let inside = h * self.inside * (at.wall - at.temperature);
        let outside = h * self.outside * (ambient - at.wall);
        let mut next = TankState {
            amount: from.amount - taken,
            energy: from.energy - carried + inside,
            wall: from.wall + (outside - inside) / self.wall,
            taken: from.taken + taken,
            carried: from.carried + carried,
            warmed: from.warmed + outside,
            ..at
        };
        for _ in 0..40 {
            let of = |t: Real| {
                let p = self.pressure(next.amount, t, next.pressure);
                (next.amount * energy(t, p) - next.energy, p)
            };
            let (gap, p) = of(next.temperature);
            let slope = (of(next.temperature + 0.01).0 - gap) / 0.01;
            next.pressure = p;
            let step = gap / slope;
            next.temperature -= step.clamp(-20.0, 20.0);
            if step.abs() < 1e-10 * next.temperature {
                break;
            }
        }
        next.pressure = self.pressure(next.amount, next.temperature, next.pressure);
        next
    }

    /// Energy of gas and wall, J.
    pub fn stored(&self, state: &TankState) -> Real {
        state.energy + self.wall * state.wall
    }
}
