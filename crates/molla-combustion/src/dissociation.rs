//! Chemical equilibrium of hot air and burnt gas, tabulated as corrections of
//! enthalpy and gas constant over temperature, pressure and burnt fraction.

use crate::gas::MOLAR;
use crate::molecule::{AR, CO, CO2, H, H2, H2O, Molecule, N2, NO, O, O2, OH};
use molla_math::Real;

const ATMOSPHERE: Real = 101_325.0;

/// Moles of atoms C, H, O, N and of argon in a kilogram of gas.
pub(crate) type Atoms = [Real; 5];

const SPECIES: [&Molecule; 11] = [&CO2, &H2O, &N2, &AR, &O2, &CO, &H2, &OH, &H, &O, &NO];

/// Moles per kilogram of each of [`SPECIES`] in equilibrium at `t` and `p`.
///
/// Bisection on the partial pressure of oxygen until the oxygen atoms balance;
/// the other pressures follow from it by their equilibrium constants.
pub(crate) fn equilibrium(atoms: &Atoms, t: Real, p: Real) -> [Real; 11] {
    let [c, h, o, n, ar] = *atoms;
    let p = p / ATMOSPHERE;
    let [
        g_co2,
        g_h2o,
        g_n2,
        _,
        g_o2,
        g_co,
        g_h2,
        g_oh,
        g_h,
        g_o,
        g_no,
    ] = SPECIES.map(|m| m.g(t));
    let k_co = (g_co2 - g_co - 0.5 * g_o2).exp();
    let k_h2 = (g_h2o - g_h2 - 0.5 * g_o2).exp();
    let k_oh = (0.5 * g_h2o + 0.25 * g_o2 - g_oh).exp();
    let k_h = (0.5 * g_h2 - g_h).exp();
    let k_o = (0.5 * g_o2 - g_o).exp();
    let k_no = (0.5 * g_n2 + 0.5 * g_o2 - g_no).exp();
    let mut scale = p / (c + 0.5 * h + 0.5 * n + ar + 1.0);
    let root = |linear: Real, square: Real, sum: Real| {
        2.0 * sum / (linear + (linear * linear + 4.0 * square * sum).sqrt()).max(1e-300)
    };
    let mut solve = |oxygen: Real| {
        let r = oxygen.sqrt();
        let mut parts = [0.0; 11];
        for _ in 0..4 {
            let co2 = c * scale / (1.0 + k_co / r);
            let hydrogen = k_h2 / r;
            let w = root(
                k_oh * r.sqrt() + k_h * hydrogen.sqrt(),
                2.0 + 2.0 * hydrogen,
                h * scale,
            );
            let v = root(k_no * r, 2.0, n * scale);
            let h2 = hydrogen * w * w;
            parts = [
                co2,
                w * w,
                v * v,
                ar * scale,
                oxygen,
                co2 * k_co / r,
                h2,
                k_oh * w * r.sqrt(),
                k_h * h2.sqrt(),
                k_o * r,
                k_no * r * v,
            ];
            let fixed = oxygen + parts[9];
            let factor = (p - fixed).max(1e-3 * p) / (parts.iter().sum::<Real>() - fixed);
            scale *= factor;
        }
        let [co2, h2o, _, _, o2, co, _, oh, _, atom, no] = parts;
        let held = 2.0 * co2 + h2o + 2.0 * o2 + co + oh + atom + no;
        (held, scale, parts)
    };
    let (mut lo, mut hi) = ((1e-14 * p).ln(), (0.9 * p).ln());
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let (held, scale, _) = solve(mid.exp());
        if held < o * scale {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (_, scale, parts) = solve((0.5 * (lo + hi)).exp());
    parts.map(|x| x / scale)
}

/// Enthalpy of `moles` with that of formation, J/kg.
pub(crate) fn enthalpy(moles: &[Real; 11], t: Real) -> Real {
    let pairs = moles.iter().zip(SPECIES);
    pairs.map(|(n, m)| n * m.h(t)).sum::<Real>() * MOLAR
}

/// Start, step and count of the temperatures in K.
const T: (Real, Real, usize) = (1200.0, 50.0, 53);
/// The same of the logarithm of the pressure in Pa.
const P: (Real, Real, usize) = (11.0, 0.6, 12);
/// The same of the burnt fraction.
const Y: (Real, Real, usize) = (0.0, 0.1, 11);

/// Corrections of dissociated over frozen gas for mixtures of air and burnt gas.
#[derive(Clone, Debug, PartialEq)]
pub struct Dissociation {
    /// Added enthalpy in J/kg and added gas constant in J/(kg·K).
    table: Vec<[Real; 2]>,
}

impl Dissociation {
    /// Tabulates mixtures of `air` and `burnt`, given in mol/kg of CO2, H2O,
    /// N2, Ar and O2.
    pub(crate) fn new(air: [Real; 5], burnt: [Real; 5]) -> Self {
        let mut table = Vec::with_capacity(T.2 * P.2 * Y.2);
        for k in 0..Y.2 {
            let y = Y.0 + Y.1 * k as Real;
            let mut frozen = [0.0; 11];
            for i in 0..5 {
                frozen[i] = (1.0 - y) * air[i] + y * burnt[i];
            }
            let [co2, h2o, n2, ar, o2, ..] = frozen;
            let atoms = [co2, 2.0 * h2o, 2.0 * co2 + h2o + 2.0 * o2, 2.0 * n2, ar];
            let moles: Real = frozen.iter().sum();
            for j in 0..P.2 {
                let p = (P.0 + P.1 * j as Real).exp();
                for i in 0..T.2 {
                    let t = T.0 + T.1 * i as Real;
                    let hot = equilibrium(&atoms, t, p);
                    table.push([
                        enthalpy(&hot, t) - enthalpy(&frozen, t),
                        MOLAR * (hot.iter().sum::<Real>() - moles),
                    ]);
                }
            }
        }
        Self { table }
    }

    /// Added enthalpy, its slope over temperature and the added gas constant of
    /// a kilogram of air and burnt gas with burnt fraction `y`.
    pub(crate) fn correction(&self, t: Real, p: Real, y: Real) -> [Real; 3] {
        if t <= T.0 {
            return [0.0; 3];
        }
        let place = |x: Real, (start, step, count): (Real, Real, usize)| {
            let s = ((x - start) / step).clamp(0.0, (count - 1) as Real);
            let i = (s as usize).min(count - 2);
            (i, s - i as Real)
        };
        let ((i, a), (j, b), (k, c)) = (place(t, T), place(p.ln(), P), place(y, Y));
        let mut ends = [[0.0; 2]; 2];
        for (dk, wk) in [(0, 1.0 - c), (1, c)] {
            for (dj, wj) in [(0, 1.0 - b), (1, b)] {
                for (di, end) in ends.iter_mut().enumerate() {
                    let cell = self.table[((k + dk) * P.2 + j + dj) * T.2 + i + di];
                    end[0] += wk * wj * cell[0];
                    end[1] += wk * wj * cell[1];
                }
            }
        }
        let [cold, hot] = ends;
        [
            cold[0] + a * (hot[0] - cold[0]),
            (hot[0] - cold[0]) / T.1,
            cold[1] + a * (hot[1] - cold[1]),
        ]
    }
}
