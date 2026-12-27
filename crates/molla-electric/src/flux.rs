//! Magnetic part of a synchronous motor: the currents that belong to a flux linkage.
//!
//! Flux linkages and currents are vectors in the frame of the rotor. The first axis points along
//! the magnets, the second a quarter of a pole pair ahead. Their length is the peak of a phase.
//! Currents are the gradient of a field energy, so that no path of the flux makes energy.

use molla_math::Real;

/// Field energy of a motor over its flux linkage, with iron that saturates along the second axis
/// and thereby hinders the flux along the first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluxMap {
    /// Flux linkage of the magnets without current, Wb.
    pub magnets: Real,
    /// Inductances of both axes without saturation, H.
    pub inductance: [Real; 2],
    /// Flux linkage to which the two saturation terms refer, Wb.
    pub scale: Real,
    /// Added inverse inductance of the second axis at that flux linkage, 1/H.
    pub saturation: Real,
    /// Added inverse inductance that both axes share, 1/H.
    pub cross: Real,
}

impl FluxMap {
    /// Currents at a flux linkage, A.
    pub fn current(&self, flux: [Real; 2]) -> [Real; 2] {
        let [d, q] = flux;
        let (x, y) = (d / self.scale, (q / self.scale).abs());
        [
            (d - self.magnets) / self.inductance[0] + self.cross / 3.0 * y.powi(3) * d,
            (1.0 / self.inductance[1] + self.saturation * y.powi(4) + 0.5 * self.cross * x * x * y)
                * q,
        ]
    }

    /// Field energy of one phase pair, zero without current, J. The motor holds 3/2 of it.
    pub fn energy(&self, flux: [Real; 2]) -> Real {
        let [d, q] = flux;
        let y = (q / self.scale).abs();
        0.5 * (d - self.magnets).powi(2) / self.inductance[0]
            + 0.5 * q * q / self.inductance[1]
            + self.saturation * self.scale.powi(2) * y.powi(6) / 6.0
            + self.cross * d * d * y.powi(3) / 6.0
    }

    /// Change of the currents with the flux linkage: along both axes and across, 1/H.
    fn slopes(&self, flux: [Real; 2]) -> [Real; 3] {
        let [d, q] = flux;
        let (x, y) = (d / self.scale, (q / self.scale).abs());
        [
            1.0 / self.inductance[0] + self.cross / 3.0 * y.powi(3),
            1.0 / self.inductance[1] + 5.0 * self.saturation * y.powi(4) + self.cross * x * x * y,
            self.cross * x * y * y * q.signum(),
        ]
    }

    /// Flux linkage at which these currents flow, Wb.
    pub fn flux(&self, current: [Real; 2]) -> [Real; 2] {
        let mut flux = [
            self.magnets + 0.7 * self.inductance[0] * current[0],
            0.6 * self.inductance[1] * current[1],
        ];
        for _ in 0..60 {
            let now = self.current(flux);
            let gap = [current[0] - now[0], current[1] - now[1]];
            let [dd, qq, dq] = self.slopes(flux);
            let det = dd * qq - dq * dq;
            let step = [
                (qq * gap[0] - dq * gap[1]) / det,
                (dd * gap[1] - dq * gap[0]) / det,
            ];
            let length = step[0].hypot(step[1]);
            let share = (0.25 * self.scale / length.max(1e-300)).min(1.0);
            flux[0] += share * step[0];
            flux[1] += share * step[1];
            if length < 1e-13 * self.scale {
                break;
            }
        }
        flux
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        let positive = [self.inductance[0], self.inductance[1], self.scale];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err("inductances and the flux scale must be positive");
        }
        if !(self.magnets >= 0.0 && self.saturation >= 0.0 && self.cross >= 0.0) {
            return Err("magnets and saturation must not be negative");
        }
        Ok(())
    }
}

/// Torque of one pole pair without the factor 3/2, N m.
pub(crate) fn cross(flux: [Real; 2], current: [Real; 2]) -> Real {
    flux[0] * current[1] - flux[1] * current[0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motor::Motor;

    #[test]
    fn currents_are_the_gradient_of_the_energy_and_invert_to_the_flux() {
        let map = Motor::traction_60kw().flux;
        assert_eq!(map.energy([map.magnets, 0.0]), 0.0);
        for flux in [[0.12, 0.05], [-0.09, 0.28], [0.03, -0.2], [0.2, 0.0]] {
            let current = map.current(flux);
            let h = 1e-6;
            let along = |d: Real, q: Real| {
                let [a, b] = [1.0, -1.0].map(|s| map.energy([flux[0] + s * d, flux[1] + s * q]));
                (a - b) / (2.0 * h)
            };
            let slope = [along(h, 0.0), along(0.0, h)];
            for i in 0..2 {
                let off = (slope[i] - current[i]).abs();
                assert!(off < 1e-5 * current[0].hypot(current[1]), "{flux:?} {off}");
            }
            let back = map.flux(current);
            assert!(
                (back[0] - flux[0]).hypot(back[1] - flux[1]) < 1e-11,
                "{back:?}"
            );
        }
    }
}
