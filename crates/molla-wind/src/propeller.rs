//! Thrust and torque of a propeller or fan from its speed and the speed of advance.

use molla_math::Real;
use std::f64::consts::TAU;

/// `T = t1·|ω|·ω − t2·|ω|·V` and `Q = q1·|ω|·ω − q2·|ω|·V` (Fossen), with the speed `ω` in rad/s and
/// the speed of advance `V` in m/s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Propeller {
    pub thrust: [Real; 2],
    pub torque: [Real; 2],
}

/// Thrust and power of a propeller as they are measured: `C = C0 - C1·J`, with `J` the advance
/// over one turn and one diameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coefficients {
    pub thrust: [Real; 2],
    pub power: [Real; 2],
}

impl Coefficients {
    /// Two blades, 19 inches across, 12 inches of pitch, at 3000 turns a minute.
    pub const PITCH_12_OF_19: Self = Self {
        thrust: [0.0972, 0.0617],
        power: [0.0399, -0.0068],
    };
}

impl Propeller {
    /// A propeller of the same shape with this diameter, m, in air of this density, kg/m^3.
    pub fn new(shape: Coefficients, diameter: Real, density: Real) -> Self {
        let [still, along] = shape.thrust;
        let [turning, driven] = shape.power;
        let push = density * diameter.powi(4);
        Self {
            thrust: [push * still / TAU.powi(2), push * along / (diameter * TAU)],
            torque: [
                push * diameter * turning / TAU.powi(3),
                push * driven / TAU.powi(2),
            ],
        }
    }

    /// The same propeller without the terms with `V`: for a rotor whose loads in moving air come from
    /// measurements of their own, so that they do not count twice.
    pub fn standing(self) -> Self {
        let still = |[own, _]: [Real; 2]| [own, 0.0];
        Self {
            thrust: still(self.thrust),
            torque: still(self.torque),
        }
    }

    /// Thrust, N, and the torque that it takes to turn the propeller, N m.
    pub fn loads(&self, speed: Real, advance: Real) -> [Real; 2] {
        let turn = speed.abs();
        [self.thrust, self.torque].map(|[own, along]| own * turn * speed - along * turn * advance)
    }
}
