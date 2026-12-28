//! Water and protons in a membrane of perfluorinated sulfonic acid.

use crate::{FARADAY, saturation};
use molla_combustion::gas::MOLAR;
use molla_math::Real;

/// Temperature that the coefficients refer to, K.
pub(crate) const WARM: Real = 353.15;

/// Molar volume of liquid water, m³/mol.
const WATER: Real = 18.0e-6 / 0.978;

/// Growth of a coefficient from [`WARM`] to `t` with an activation energy in J/mol.
pub(crate) fn arrhenius(energy: Real, t: Real) -> Real {
    (energy / MOLAR * (1.0 / WARM - 1.0 / t)).exp()
}

/// Membrane between the electrodes. Its state is the number of water molecules for each acid
/// group at equally spaced places from the hydrogen side to the air side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Membrane {
    pub thickness: Real,
    /// Dry mass that holds a mole of acid groups, kg/mol, and dry density, kg/m³.
    pub equivalent: Real,
    pub density: Real,
    /// Places through the thickness.
    pub nodes: usize,
}

/// Gas next to one face of the membrane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    /// Water in the channel over that of saturated gas; more than one means liquid.
    pub activity: Real,
    /// Rise of the activity from the channel to the face per flow of water out, m²·s/mol.
    pub resistance: Real,
    /// Activity at the face in the last step.
    pub last: Real,
}

/// What a face lets out for a water content `x` next to it: `gain * x - offset`.
#[derive(Clone, Copy, Debug)]
struct Exchange {
    gain: Real,
    offset: Real,
}

/// Flows of water out of both faces of the membrane, mol/(m²·s), and the activities there.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaterFlow {
    pub out: [Real; 2],
    pub activity: [Real; 2],
}

/// Water content of the membrane in contact with gas of a water activity up to 3.
pub fn uptake(activity: Real) -> Real {
    let a = activity.clamp(0.0, 3.0);
    if a <= 1.0 {
        0.043 + a * (17.81 + a * (-39.85 + a * 36.0))
    } else {
        14.003 + 1.4 * (a - 1.0)
    }
}

fn uptake_slope(activity: Real) -> Real {
    match activity {
        a if a > 3.0 => 0.0,
        a if a > 1.0 => 1.4,
        a => 17.81 + a.max(0.0) * (-79.7 + 108.0 * a.max(0.0)),
    }
}

/// Water molecules that a proton drags along, over the water content.
pub const DRAG: Real = 2.5 / 22.0;

impl Membrane {
    /// Dry volume that holds a mole of acid groups, m³/mol.
    pub fn molar_volume(&self) -> Real {
        self.equivalent / self.density
    }

    /// Share of water in the volume of the wet membrane.
    pub fn wet_share(&self, content: Real) -> Real {
        content * WATER / (content * WATER + self.molar_volume())
    }

    /// Conductivity for protons, S/m.
    pub fn conductivity(&self, content: Real, t: Real) -> Real {
        116.0 * (self.wet_share(content) - 0.06).max(0.004).powf(1.5) * arrhenius(15e3, t)
    }

    /// Diffusion coefficient of water, m²/s.
    pub fn diffusivity(&self, content: Real, t: Real) -> Real {
        let x = content.max(0.5);
        let up = x * (67.74 + x * (-32.03 + x * 3.842));
        let down = 103.37 + x * (-33.013 + x * (-2.115 + x));
        1e-10 * up / down * arrhenius(20e3, t)
    }

    /// Resistance to protons over the whole thickness, Ω·m².
    pub fn resistance(&self, water: &[Real], t: Real) -> Real {
        let step = self.thickness / water.len() as Real;
        water.iter().map(|x| step / self.conductivity(*x, t)).sum()
    }

    /// Hydrogen that seeps through at a pressure `p` of hydrogen, mol/(m²·s).
    pub fn seepage(&self, water: &[Real], p: Real, t: Real) -> Real {
        let mean = water.iter().sum::<Real>() / water.len() as Real;
        let warm = (21.03e3 / MOLAR * (1.0 / 303.15 - 1.0 / t)).exp();
        (0.29 + 2.2 * self.wet_share(mean)) * 1e-14 * warm * p.max(0.0) / self.thickness
    }

    /// Water held, mol/m².
    pub fn held(&self, water: &[Real]) -> Real {
        water.iter().sum::<Real>() * self.thickness / (water.len() as Real * self.molar_volume())
    }

    fn exchange(&self, face: &Face, content: Real, t: Real) -> Exchange {
        let speed = if content > uptake(face.last) {
            1.42e-4
        } else {
            3.53e-5
        };
        let k = speed * self.wet_share(content).max(0.02) * arrhenius(20e3, t);
        let (level, slope) = (uptake(face.last), uptake_slope(face.last).max(0.0));
        let gain = k / (self.molar_volume() + k * slope * face.resistance);
        Exchange {
            gain,
            offset: gain * (level + slope * (face.activity - face.last)),
        }
    }

    /// Moves the water on by `h` under a current density, with `made` mol/(m²·s) of water made at
    /// the air side. One implicit step; the faces let out what the new state asks for.
    pub fn advance(
        &self,
        water: &mut [Real],
        faces: [Face; 2],
        current: Real,
        made: Real,
        t: Real,
        h: Real,
    ) -> WaterFlow {
        let n = water.len();
        let step = self.thickness / n as Real;
        let hold = step / (self.molar_volume() * h);
        let ends = [
            self.exchange(&faces[0], water[0], t),
            self.exchange(&faces[1], water[n - 1], t),
        ];
        let pull = 0.5 * DRAG * current / FARADAY;
        let spread: Vec<Real> = water
            .windows(2)
            .map(|w| self.diffusivity(0.5 * (w[0] + w[1]), t) / (self.molar_volume() * step))
            .collect();
        // Flow from place i to i + 1: (pull + spread) x_i + (pull - spread) x_(i+1).
        let (mut upper, mut right) = (vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            let (mut own, mut lower, mut next) = (hold, 0.0, 0.0);
            right[i] = hold * water[i];
            if i > 0 {
                own -= pull - spread[i - 1];
                lower = -(pull + spread[i - 1]);
            } else {
                own += ends[0].gain;
                right[i] += ends[0].offset;
            }
            if i + 1 < n {
                own += pull + spread[i];
                next = pull - spread[i];
            } else {
                own += ends[1].gain;
                right[i] += ends[1].offset + made;
            }
            if i > 0 {
                own -= lower * upper[i - 1];
                right[i] -= lower * right[i - 1];
            }
            upper[i] = next / own;
            right[i] /= own;
        }
        for i in (0..n).rev() {
            let after = if i + 1 < n { water[i + 1] } else { 0.0 };
            water[i] = right[i] - upper[i] * after;
        }
        let out = [
            ends[0].gain * water[0] - ends[0].offset,
            ends[1].gain * water[n - 1] - ends[1].offset,
        ];
        let activity = [0, 1].map(|k| {
            let f = &faces[k];
            0.5 * (f.last + (f.activity + out[k] * f.resistance).clamp(0.0, 20.0))
        });
        WaterFlow { out, activity }
    }

    /// Rise of the water activity across a gas layer per flow through it, where `layer` is its
    /// resistance to diffusion in s/m.
    pub(crate) fn gas_resistance(layer: Real, t: Real) -> Real {
        layer * MOLAR * t / saturation(t)
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        let sizes = [self.thickness, self.equivalent, self.density];
        if sizes.iter().any(|v| !(v.is_finite() && *v > 0.0)) || self.nodes < 2 {
            return Err("membrane sizes must be positive and its places at least two");
        }
        Ok(())
    }
}
