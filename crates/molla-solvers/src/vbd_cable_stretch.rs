//! Augmented-Lagrangian stretch of cable segments. Each segment spring of stiffness `k*`
//! holds its tension `λ` as a dual variable of the compliant constraint
//! `length - rest - λ / k*`, with a penalty stiffness ramped per iteration up to `k*`.

use crate::Result;
use crate::math::{Real, Vec3};
use crate::sim::Model;
use std::collections::HashSet;

/// Penalty a segment gains per iteration per metre of constraint error (N/m²).
const RAMP: Real = 1.0e8;
/// Share of the penalty carried to the next substep.
const CARRY: Real = 0.99;
/// Slot of a spring outside every cable.
const NONE: u32 = u32::MAX;

/// Dual state of the segment springs of every cable.
#[derive(Debug, Default)]
pub(crate) struct CableStretch {
    /// Slot of each spring, [`NONE`] outside cables.
    slot: Vec<u32>,
    /// Spring of each slot.
    spring: Vec<u32>,
    /// Tension (N).
    tension: Vec<Real>,
    /// Penalty stiffness (N/m).
    penalty: Vec<Real>,
}

impl CableStretch {
    /// Tensions and penalties the next substep starts from.
    pub(crate) fn duals(&self) -> [&[Real]; 2] {
        [&self.tension, &self.penalty]
    }

    /// Take `duals` as those of [`Self::duals`]; false when they do not fit.
    pub(crate) fn set_duals(&mut self, [tension, penalty]: [Vec<Real>; 2]) -> bool {
        let fits = tension.len() == self.tension.len() && penalty.len() == self.penalty.len();
        if fits {
            (self.tension, self.penalty) = (tension, penalty);
        }
        fits
    }

    /// Slots for the springs joining consecutive particles of a cable of `model`.
    pub(crate) fn new(model: &Model) -> Result<Self> {
        let offsets = model.cable_particle_offsets.host()?;
        let particles = model.cable_particles.host()?;
        let mut segments = HashSet::new();
        for range in offsets.windows(2) {
            for pair in particles[range[0] as usize..range[1] as usize].windows(2) {
                segments.insert((pair[0].min(pair[1]), pair[0].max(pair[1])));
            }
        }
        let (a, b) = (model.spring_a.host()?, model.spring_b.host()?);
        let tension_only = model.spring_tension_only.host()?;
        let mut out = Self {
            slot: vec![NONE; a.len()],
            ..Self::default()
        };
        for s in 0..a.len() {
            if tension_only[s] == 0 && segments.contains(&(a[s].min(b[s]), a[s].max(b[s]))) {
                out.slot[s] = out.spring.len() as u32;
                out.spring.push(s as u32);
            }
        }
        let n = out.spring.len();
        (out.tension, out.penalty) = (vec![0.0; n], vec![0.0; n]);
        Ok(out)
    }

    /// Whether the slots were made for `springs` springs.
    pub(crate) fn fits(&self, springs: usize) -> bool {
        self.slot.len() == springs
    }

    /// Warm start of a substep of `dt`: the penalty keeps [`CARRY`] of itself, at least the
    /// segment's mass over dt² and at most its stiffness. The tension is carried whole.
    pub(crate) fn begin(
        &mut self,
        ends: (&[u32], &[u32]),
        inv_mass: &[Real],
        stiffness: &[Real],
        dt: Real,
    ) {
        for (k, &s) in self.spring.iter().enumerate() {
            let s = s as usize;
            let w = inv_mass[ends.0[s] as usize] + inv_mass[ends.1[s] as usize];
            let start = if w > 0.0 {
                1.0 / (w * dt * dt)
            } else {
                stiffness[s]
            };
            self.penalty[k] = (CARRY * self.penalty[k]).max(start).min(stiffness[s]);
        }
    }

    /// Constraint error of slot `k` at `length` from `rest`.
    fn residual(&self, k: usize, length: Real, rest: Real, stiffness: Real) -> Real {
        length - rest - self.tension[k] / stiffness
    }

    /// Tension and penalty stiffness of spring `s` at `length` when it is a cable segment.
    pub(crate) fn force(
        &self,
        s: usize,
        length: Real,
        rest: Real,
        stiffness: Real,
    ) -> Option<(Real, Real)> {
        let k = *self.slot.get(s).filter(|&&k| k != NONE)? as usize;
        let residual = self.residual(k, length, rest, stiffness);
        Some((
            self.tension[k] + self.penalty[k] * residual,
            self.penalty[k],
        ))
    }

    /// Dual update after an iteration at `x`: the tension takes the force the penalty adds,
    /// and the penalty grows by [`RAMP`] times the error, up to the stiffness.
    pub(crate) fn update(
        &mut self,
        x: &[Vec3],
        ends: (&[u32], &[u32]),
        rest: &[Real],
        stiffness: &[Real],
    ) {
        for k in 0..self.spring.len() {
            let s = self.spring[k] as usize;
            let length = (x[ends.0[s] as usize] - x[ends.1[s] as usize]).length();
            let residual = self.residual(k, length, rest[s], stiffness[s]);
            self.tension[k] += self.penalty[k] * residual;
            self.penalty[k] = (self.penalty[k] + RAMP * residual.abs()).min(stiffness[s]);
        }
    }
}
