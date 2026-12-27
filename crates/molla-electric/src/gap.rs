//! Magnetic field in the gap between rotor and stator, made by the current in every slot and by
//! the magnets, and the forces of that field.

use crate::flux::FluxMap;
use crate::inverter::to_phases;
use crate::inverter::{from_phases, turned};
use crate::motor::Motor;
use molla_math::Real;
use std::f64::consts::{PI, TAU};

/// Magnetic constant, T m/A.
const MU: Real = 4e-7 * PI;
/// Points of the field between two slots.
const FINE: usize = 8;
/// Share of the smaller inductance that belongs to flux which never crosses the gap, assumed.
const LEAKAGE: Real = 0.15;
/// Part of a pole that the magnets cover, assumed.
const COVER: Real = 0.72;

/// A winding with two slots for each phase and pole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Winding {
    pub slots: usize,
    /// Conductors in a slot, one after the other.
    pub conductors: Real,
    /// Radius of the gap and length of the iron, m.
    pub radius: Real,
    pub length: Real,
}

impl Winding {
    /// Winding of [`Motor::traction_60kw`] (ORNL/TM-2010/253, table 2.7).
    pub fn traction_60kw() -> Self {
        Self {
            slots: 48,
            conductors: 11.0,
            radius: 0.0806,
            length: 0.0508,
        }
    }

    /// Phase of a slot and the direction of its current.
    pub fn slot(&self, k: usize) -> (usize, Real) {
        let belt = k / 2 % 6;
        let phase = [0, 2, 1][belt % 3];
        (phase, if belt.is_multiple_of(2) { 1.0 } else { -1.0 })
    }

    /// Angle of the middle of a slot, zero on the axis of the first phase.
    pub fn place(&self, k: usize) -> Real {
        (k as Real + 0.5 - 4.0) * TAU / self.slots as Real
    }
}

/// Shares of the field that are the same at every moment.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shapes {
    /// Even permeance of the gap, and how much it differs between the two axes, T/A.
    even: Real,
    uneven: Real,
    /// Field of the magnets, T.
    magnet: Real,
    /// Flux linkage of a sine field of 1 T, Wb.
    sine: Real,
}

/// Field of a motor with a given winding.
#[derive(Clone, Debug, PartialEq)]
pub struct Gap {
    pub winding: Winding,
    pairs: usize,
    map: FluxMap,
    leakage: Real,
    shapes: Shapes,
}

/// Field around the gap at one moment.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    /// Outward flux density at even angles from the first slot on, T.
    pub density: Vec<Real>,
    /// Torque of the field on the currents in the slots, turned round onto the rotor, N m.
    pub torque: Real,
    /// Pull between rotor and stator, mean around the gap, Pa.
    pub pull: Real,
}

/// Magnets over the electrical angle from the middle of a north pole, with soft edges.
fn magnet(angle: Real) -> Real {
    let edge = 0.5 * PI * COVER;
    let from = (angle.sin().atan2(angle.cos())).abs();
    let near = |x: Real| 0.5 * (1.0 + ((edge - x) / 0.06).tanh());
    near(from) - near(PI - from)
}

impl Gap {
    pub fn new(motor: &Motor, winding: Winding) -> Self {
        let mut gap = Self {
            winding,
            pairs: motor.pairs,
            map: motor.flux,
            leakage: LEAKAGE * motor.flux.inductance[0],
            shapes: Shapes {
                even: 0.0,
                uneven: 0.0,
                magnet: 0.0,
                sine: 0.0,
            },
        };
        // Linkages of each part alone, averaged over the ways a rotor can stand between slots.
        let linked = |shapes: Shapes, current: [Real; 2], sine: Real| {
            let mut one = gap.clone();
            one.shapes = shapes;
            let mut mean = [0.0; 2];
            for k in 0..24 {
                let angle = TAU / 12.0 * k as Real / 24.0;
                let density = one.density(current, [sine, 0.0], angle);
                let flux = turned(one.linkage(&density), -angle);
                mean[0] += flux[0] / 24.0;
                mean[1] += flux[1] / 24.0;
            }
            mean
        };
        let none = gap.shapes;
        let even = Shapes { even: 1.0, ..none };
        let uneven = Shapes {
            uneven: 1.0,
            ..none
        };
        let (e, u) = (
            linked(even, [1.0, 0.0], 0.0)[0],
            linked(uneven, [1.0, 0.0], 0.0)[0],
        );
        let v = linked(uneven, [0.0, 1.0], 0.0)[1];
        let [d, q] = motor.flux.inductance.map(|l| l - gap.leakage);
        let uneven = (q - d) / (v - u);
        let shapes = Shapes {
            uneven,
            even: (d - u * uneven) / e,
            magnet: motor.flux.magnets
                / linked(
                    Shapes {
                        magnet: 1.0,
                        ..none
                    },
                    [0.0; 2],
                    0.0,
                )[0],
            sine: linked(none, [0.0; 2], 1.0)[0],
        };
        gap.shapes = shapes;
        gap
    }

    /// Flux density around the gap for currents in the frame of the rotor, with an added sine
    /// field along both axes.
    fn density(&self, current: [Real; 2], added: [Real; 2], angle: Real) -> Vec<Real> {
        let w = &self.winding;
        let phases = to_phases(turned(current, angle));
        let flow = |k: usize| {
            let (phase, way) = w.slot(k);
            way * w.conductors * phases[phase]
        };
        let count = w.slots * FINE;
        // The flow of current passed so far drives the field across the gap.
        let mut drive = Vec::with_capacity(count);
        let mut passed = 0.0;
        for k in 0..w.slots {
            passed += flow(k);
            drive.extend(std::iter::repeat_n(passed, FINE));
        }
        let mean = drive.iter().sum::<Real>() / count as Real;
        let step = TAU / count as Real;
        let first = w.place(0);
        let s = self.shapes;
        (drive.iter().enumerate())
            .map(|(i, passed)| {
                let place = first + (i as Real + 0.5) * step;
                let from = self.pairs as Real * place - angle;
                let (sin, cos) = from.sin_cos();
                (passed - mean) * (s.even - s.uneven * (cos * cos - sin * sin))
                    + s.magnet * magnet(from)
                    + added[0] * cos
                    + added[1] * sin
            })
            .collect()
    }

    /// Flux linkage of the three phases with a field, as a vector in the frame of the stator.
    fn linkage(&self, density: &[Real]) -> [Real; 2] {
        let w = &self.winding;
        let area = w.radius * w.length * TAU / density.len() as Real;
        let mut phases = [0.0; 3];
        let mut passed = 0.0;
        for k in 0..w.slots {
            let (phase, way) = w.slot(k);
            phases[phase] -= way * w.conductors * passed;
            passed += area * density[k * FINE..(k + 1) * FINE].iter().sum::<Real>();
        }
        from_phases(phases)
    }

    /// Field at a flux linkage in the frame of the rotor and an electrical angle.
    pub fn field(&self, flux: [Real; 2], angle: Real) -> Field {
        let current = self.map.current(flux);
        // Saturation takes away from the field of the currents; what is left out is a sine.
        let straight = [
            self.map.magnets + self.map.inductance[0] * current[0],
            self.map.inductance[1] * current[1],
        ];
        let added = [0, 1].map(|i| (flux[i] - straight[i]) / self.shapes.sine);
        let density = self.density(current, added, angle);
        let w = &self.winding;
        let phases = to_phases(turned(current, angle));
        let mut torque = 0.0;
        for k in 0..w.slots {
            let (phase, way) = w.slot(k);
            let before = density[(k * FINE + density.len() - 1) % density.len()];
            let beside = 0.5 * (before + density[k * FINE]);
            torque += way * w.conductors * phases[phase] * beside * w.radius * w.length;
        }
        let square = density.iter().map(|b| b * b).sum::<Real>() / density.len() as Real;
        Field {
            density,
            torque,
            pull: square / (2.0 * MU),
        }
    }

    /// Mean flux density across each tooth, which stands after the slot of the same number, T.
    pub fn teeth(field: &Field) -> Vec<Real> {
        let parts = field.density.chunks(FINE);
        parts
            .map(|p| p.iter().sum::<Real>() / FINE as Real)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_field_links_the_flux_and_gives_the_torque_of_the_motor() {
        let motor = Motor::traction_60kw();
        let gap = Gap::new(&motor, Winding::traction_60kw());
        for current in [
            [0.0, 0.0],
            [0.0, 60.0],
            [-60.0, 60.0],
            [-150.0, 130.0],
            [-90.0, -20.0],
        ] {
            let flux = motor.flux.flux(current);
            let (mut linked, mut torque) = ([0.0; 2], 0.0);
            let n = 48;
            for k in 0..n {
                let angle = TAU / 12.0 * k as Real / n as Real;
                let field = gap.field(flux, angle);
                let own = turned(gap.linkage(&field.density), -angle);
                linked[0] += own[0] / n as Real;
                linked[1] += own[1] / n as Real;
                torque += field.torque / n as Real;
            }
            let want = [0, 1].map(|i| flux[i] - gap.leakage * current[i]);
            println!(
                "{current:?}: torque of the field {torque:.2}, of the motor {:.2} N m",
                motor.torque(flux)
            );
            assert!(
                (linked[0] - want[0]).hypot(linked[1] - want[1]) < 0.002,
                "{linked:?} {want:?}"
            );
            assert!((torque - motor.torque(flux)).abs() < 0.04 * motor.torque(flux).abs() + 0.1);
        }
    }

    #[test]
    fn the_field_of_the_magnets_is_that_of_a_real_motor() {
        let motor = Motor::traction_60kw();
        let gap = Gap::new(&motor, Winding::traction_60kw());
        let field = gap.field([motor.flux.magnets, 0.0], 0.0);
        let most = field.density.iter().fold(0.0, |m: Real, b| m.max(b.abs()));
        println!("{most:.2} T, pull {:.2} bar", 1e-5 * field.pull);
        assert!(most > 0.5 && most < 0.9);
        assert!(field.torque.abs() < 1e-9);
        assert!((field.density.iter().sum::<Real>()).abs() < 1e-9);
    }
}
