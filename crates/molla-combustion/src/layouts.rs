//! Common cylinder layouts as data: bank angle, crank pins and firing turns.

use crate::mechanism::CrankCylinder;
use molla_math::Real;

/// Pairs of cylinders that share crank pins between two banks.
struct Pairs {
    /// Angle between the banks, degrees.
    bank: Real,
    /// Direction of each crank pin at shaft angle zero, degrees.
    pins: &'static [Real],
    /// Firing turn of the two cylinders on each pin.
    turns: &'static [[usize; 2]],
}

impl Pairs {
    fn build(&self, pitch: Real) -> Vec<CrankCylinder> {
        let middle = 0.5 * (self.pins.len() - 1) as Real;
        let mut out = Vec::new();
        for (row, (pin, turns)) in self.pins.iter().zip(self.turns).enumerate() {
            let along = (row as Real - middle) * pitch;
            for (side, turn) in [-0.5, 0.5].into_iter().zip(turns) {
                let bank = (side * self.bank).to_radians();
                out.push(CrankCylinder::on_pin(bank, pin.to_radians(), *turn, along));
            }
        }
        out
    }
}

/// Even four in line, firing 1-3-4-2.
pub fn inline_four(pitch: Real) -> Vec<CrankCylinder> {
    CrankCylinder::inline(&[0, 2, 3, 1], pitch)
}

/// Even six in line, firing 1-5-3-6-2-4.
pub fn inline_six(pitch: Real) -> Vec<CrankCylinder> {
    CrankCylinder::inline(&[0, 4, 2, 5, 1, 3], pitch)
}

/// Four flat cylinders whose opposed pistons move apart and together, each on a
/// crank pin of its own, `pitch` apart on either side.
pub fn flat_four(pitch: Real) -> Vec<CrankCylinder> {
    let mut out = CrankCylinder::vee(std::f64::consts::PI, &[0, 2, 1, 3], pitch);
    for (i, c) in out.iter_mut().enumerate() {
        c.along = 0.5 * (i as Real - 1.5) * pitch;
    }
    out
}

/// 90 degree V6 on three shared pins: fires at uneven intervals of 90 and 150 degrees.
pub fn uneven_v6(pitch: Real) -> Vec<CrankCylinder> {
    Pairs {
        bank: 90.0,
        pins: &[0.0, 120.0, 240.0],
        turns: &[[0, 1], [1, 1], [0, 0]],
    }
    .build(pitch)
}

/// 90 degree V8 with its four pins in two planes.
pub fn cross_plane_v8(pitch: Real) -> Vec<CrankCylinder> {
    Pairs {
        bank: 90.0,
        pins: &[0.0, 90.0, 270.0, 180.0],
        turns: &[[0, 0], [0, 1], [1, 0], [1, 1]],
    }
    .build(pitch)
}

/// 90 degree V8 with all pins in one plane.
pub fn flat_plane_v8(pitch: Real) -> Vec<CrankCylinder> {
    Pairs {
        bank: 90.0,
        pins: &[0.0, 180.0, 180.0, 0.0],
        turns: &[[0, 0], [0, 0], [1, 1], [1, 1]],
    }
    .build(pitch)
}

/// 72 degree V10 on five shared pins.
pub fn v10(pitch: Real) -> Vec<CrankCylinder> {
    Pairs {
        bank: 72.0,
        pins: &[0.0, 144.0, 216.0, 288.0, 72.0],
        turns: &[[0, 0], [0, 0], [0, 1], [1, 1], [1, 1]],
    }
    .build(pitch)
}

/// 60 degree V12 on six shared pins.
pub fn v12(pitch: Real) -> Vec<CrankCylinder> {
    Pairs {
        bank: 60.0,
        pins: &[0.0, 120.0, 240.0, 240.0, 120.0, 0.0],
        turns: &[[0, 0], [0, 0], [0, 0], [1, 1], [1, 1], [1, 1]],
    }
    .build(pitch)
}

/// Nine cylinders around one crank pin, one master rod and eight on knuckle pins.
pub fn radial_nine(rod: Real, knuckle: Real) -> Vec<CrankCylinder> {
    CrankCylinder::radial(9, rod, knuckle)
}
