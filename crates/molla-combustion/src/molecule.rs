//! NASA polynomials of the molecules in hot combustion gas.

use crate::gas::MOLAR;
use molla_math::Real;

/// Molecule with its heat capacity over the gas constant as `a0 + a1 T + ... +
/// a4 T⁴`, then the integration constants of enthalpy and entropy, in two
/// ranges that meet at 1000 K. The enthalpy includes that of formation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Molecule {
    /// kg/mol.
    pub mass: Real,
    pub low: [Real; 7],
    pub high: [Real; 7],
}

impl Molecule {
    fn range(&self, t: Real) -> &[Real; 7] {
        if t < 1000.0 { &self.low } else { &self.high }
    }

    /// Molar enthalpy over the gas constant, K.
    pub fn h(&self, t: Real) -> Real {
        let a = self.range(t);
        t * (a[0] + t * (a[1] / 2.0 + t * (a[2] / 3.0 + t * (a[3] / 4.0 + t * a[4] / 5.0)))) + a[5]
    }

    /// Gibbs energy at one atmosphere over the gas constant and `t`.
    pub fn g(&self, t: Real) -> Real {
        let a = self.range(t);
        let s = a[0] * t.ln()
            + t * (a[1] + t * (a[2] / 2.0 + t * (a[3] / 3.0 + t * a[4] / 4.0)))
            + a[6];
        self.h(t) / t - s
    }

    /// Molar enthalpy with that of formation, J/mol.
    pub fn enthalpy(&self, t: Real) -> Real {
        MOLAR * self.h(t)
    }

    /// Molar Gibbs energy at one atmosphere, J/mol.
    pub fn gibbs(&self, t: Real) -> Real {
        MOLAR * t * self.g(t)
    }
}

#[rustfmt::skip]
pub const O2: Molecule = Molecule {
    mass: 31.998e-3,
    low: [3.78245636, -2.99673416e-3, 9.84730201e-6, -9.68129509e-9, 3.24372837e-12, -1063.94356, 3.65767573],
    high: [3.28253784, 1.48308754e-3, -7.57966669e-7, 2.09470555e-10, -2.16717794e-14, -1088.45772, 5.45323129],
};
#[rustfmt::skip]
pub const N2: Molecule = Molecule {
    mass: 28.014e-3,
    low: [3.298677, 1.4082404e-3, -3.963222e-6, 5.641515e-9, -2.444854e-12, -1020.8999, 3.950372],
    high: [2.92664, 1.4879768e-3, -5.68476e-7, 1.0097038e-10, -6.753351e-15, -922.7977, 5.980528],
};
#[rustfmt::skip]
pub const CO2: Molecule = Molecule {
    mass: 44.009e-3,
    low: [2.35677352, 8.98459677e-3, -7.12356269e-6, 2.45919022e-9, -1.43699548e-13, -4.83719697e4, 9.90105222],
    high: [3.85746029, 4.41437026e-3, -2.21481404e-6, 5.23490188e-10, -4.72084164e-14, -4.8759166e4, 2.27163806],
};
#[rustfmt::skip]
pub const H2O: Molecule = Molecule {
    mass: 18.015e-3,
    low: [4.19864056, -2.0364341e-3, 6.52040211e-6, -5.48797062e-9, 1.77197817e-12, -3.02937267e4, -0.849032208],
    high: [3.03399249, 2.17691804e-3, -1.64072518e-7, -9.7041987e-11, 1.68200992e-14, -3.00042971e4, 4.9667701],
};
#[rustfmt::skip]
pub const AR: Molecule = Molecule {
    mass: 39.95e-3,
    low: [2.5, 0.0, 0.0, 0.0, 0.0, -745.375, 4.366],
    high: [2.5, 0.0, 0.0, 0.0, 0.0, -745.375, 4.366],
};
#[rustfmt::skip]
pub const CO: Molecule = Molecule {
    mass: 28.010e-3,
    low: [3.57953347, -6.1035368e-4, 1.01681433e-6, 9.07005884e-10, -9.04424499e-13, -1.4344086e4, 3.50840928],
    high: [2.71518561, 2.06252743e-3, -9.98825771e-7, 2.30053008e-10, -2.03647716e-14, -1.41518724e4, 7.81868772],
};
#[rustfmt::skip]
pub const H2: Molecule = Molecule {
    mass: 2.016e-3,
    low: [2.34433112, 7.98052075e-3, -1.9478151e-5, 2.01572094e-8, -7.37611761e-12, -917.935173, 0.683010238],
    high: [3.3372792, -4.94024731e-5, 4.99456778e-7, -1.79566394e-10, 2.00255376e-14, -950.158922, -3.20502331],
};
#[rustfmt::skip]
pub const OH: Molecule = Molecule {
    mass: 17.007e-3,
    low: [3.99201543, -2.40131752e-3, 4.61793841e-6, -3.88113333e-9, 1.3641147e-12, 3615.08056, -0.103925458],
    high: [3.09288767, 5.48429716e-4, 1.26505228e-7, -8.79461556e-11, 1.17412376e-14, 3858.657, 4.4766961],
};
#[rustfmt::skip]
pub const H: Molecule = Molecule {
    mass: 1.008e-3,
    low: [2.5, 0.0, 0.0, 0.0, 0.0, 2.54736599e4, -0.446682853],
    high: [2.5, 0.0, 0.0, 0.0, 0.0, 2.54736599e4, -0.446682914],
};
#[rustfmt::skip]
pub const O: Molecule = Molecule {
    mass: 15.999e-3,
    low: [3.1682671, -3.27931884e-3, 6.64306396e-6, -6.12806624e-9, 2.11265971e-12, 2.91222592e4, 2.05193346],
    high: [2.56942078, -8.59741137e-5, 4.19484589e-8, -1.00177799e-11, 1.22833691e-15, 2.92175791e4, 4.78433864],
};
#[rustfmt::skip]
pub const NO: Molecule = Molecule {
    mass: 30.006e-3,
    low: [4.2184763, -4.638976e-3, 1.1041022e-5, -9.3361354e-9, 2.803577e-12, 9844.623, 2.2808464],
    high: [3.2606056, 1.1911043e-3, -4.2917048e-7, 6.9457669e-11, -4.0336099e-15, 9920.9746, 6.3693027],
};
