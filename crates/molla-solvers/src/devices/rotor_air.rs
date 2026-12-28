//! Loads of a rotor in a stream of air that comes from any side.
//!
//! Thrust and torque follow the polynomials Sun fitted to a wind tunnel test of a small rotor
//! (TU Delft, 2020, chapter 3), taken relative to their value in still air, so a rotor keeps
//! its own constants of hover. The force in the plane of the rotor and the moment across the
//! shaft come from his flight tests: both grow with the thrust in still air times the air speed
//! across the shaft over the tip speed.

use molla_math::{Real, Vec3};

/// Largest air speed over tip speed the wind tunnel test covers.
const MAX_ADVANCE: Real = 0.6;

/// Loads of a rotor of `radius` in moving air, relative to those in still air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotorAir {
    /// Radius of the rotor (m).
    pub radius: Real,
    /// Coefficients of thrust and torque over the powers of the advance ratio and the angle of
    /// attack in Sun's equation 3.9; the first is that in still air.
    pub thrust: [Real; 16],
    pub torque: [Real; 16],
    /// Force against the flow and across it, over the thrust in still air.
    pub force: [Real; 2],
    /// Moment that lifts the edge facing the flow, and the one about the flow, over thrust in
    /// still air times radius.
    pub moment: [Real; 2],
}

/// Loads of the air on a rotor (N, N·m), world axes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RotorLoad {
    /// Factors on thrust and torque in still air.
    pub thrust: Real,
    pub torque: Real,
    pub force: Vec3,
    pub moment: Vec3,
}

/// Powers of the advance ratio `j` and the angle of attack `a` in Sun's fit.
fn terms(j: Real, a: Real) -> [Real; 16] {
    let (j2, j3, a2) = (j * j, j * j * j, a * a);
    [
        1.0,
        j,
        j2,
        j3,
        j2 * j2,
        j2 * j3,
        j * a,
        j2 * a,
        j3 * a,
        j2 * j2 * a,
        j * a2,
        j2 * a2,
        j3 * a2,
        j * a2 * a,
        j2 * a2 * a,
        j * a2 * a2,
    ]
}

impl RotorAir {
    /// The rotor Sun tested, 0.15 m across, scaled to `radius`.
    pub const fn sun_2020(radius: Real) -> Self {
        Self {
            radius,
            thrust: [
                0.0156, -0.0552, 0.684, -2.24, 3.05, -1.52, -0.0145, 0.457, -0.525, 0.233, -0.0258,
                0.0401, -0.0116, -0.00223, -0.0225, 0.00336,
            ],
            torque: [
                -0.00227, -0.00113, 0.00368, -0.101, 0.226, -0.146, -0.00305, -0.00748, -0.111,
                0.121, 0.00336, 0.00363, -0.00729, 0.00116, 0.00257, -0.000681,
            ],
            force: [1.5635, 0.9042],
            moment: [2.4427, 0.5085],
        }
    }

    pub(crate) fn is_valid(&self) -> bool {
        let all = [self.thrust, self.torque];
        self.radius > 0.0
            && self.radius.is_finite()
            && all.iter().flatten().all(|c| c.is_finite())
            && self.force.iter().chain(&self.moment).all(|c| c.is_finite())
            && self.thrust[0] != 0.0
            && self.torque[0] != 0.0
    }

    /// Loads of a rotor that turns about the unit vector `turn` at `spin` ≥ 0 (rad/s), pushes
    /// along the unit vector `up` with `still` in still air (N), and moves at `air` relative to
    /// the air.
    pub(crate) fn loads(
        &self,
        turn: Vec3,
        spin: Real,
        up: Vec3,
        still: Real,
        air: Vec3,
    ) -> RotorLoad {
        let tip = spin * self.radius;
        let speed = air.length();
        if tip <= 0.0 || speed == 0.0 {
            return RotorLoad {
                thrust: 1.0,
                torque: 1.0,
                ..RotorLoad::default()
            };
        }
        let attack = (-air.dot(up) / speed).clamp(-1.0, 1.0).asin();
        let terms = terms((speed / tip).min(MAX_ADVANCE), attack);
        let factor = |c: &[Real; 16]| c.iter().zip(terms).map(|(c, t)| c * t).sum::<Real>() / c[0];
        let across = (air - up * air.dot(up)) / tip;
        let arm = still * self.radius;
        RotorLoad {
            thrust: factor(&self.thrust),
            torque: factor(&self.torque),
            force: (across.cross(turn) * self.force[1] - across * self.force[0]) * still,
            moment: (across.cross(up) * self.moment[0] + across * (turn.dot(up) * self.moment[1]))
                * arm,
        }
    }
}
