//! Augmented-Lagrangian stretch caps. Each capped edge holds the inequality
//! `length <= rest (1 + max)` inside the vertex solve with a tension `λ >= 0` and a penalty
//! stiffness ramped per iteration. An overstretch present at the start of a substep is
//! held to [`START_SHARE`] of itself for that substep.

use crate::Result;
use crate::math::{Mat3, Real, Vec3};
use crate::sim::Model;

/// Share of the tension and penalty carried to the next substep.
const CARRY: Real = 0.99;
/// Largest penalty as a multiple of the edge's mass over dt².
const STIFFEST: Real = 300.0;
/// Share of the penalty force the tension takes per iteration.
const DUAL_STEP: Real = 0.1;
/// Share of the overstretch at the start of a substep left to the next.
const START_SHARE: Real = 0.7;

/// Dual state of every stretch cap of a model.
#[derive(Debug, Default)]
pub(crate) struct StretchCap {
    /// End particles of each cap.
    ends: Vec<[u32; 2]>,
    /// Longest allowed length of each cap (m).
    cap: Vec<Real>,
    /// Caps of each particle, CSR.
    offsets: Vec<u32>,
    entries: Vec<u32>,
    /// Tension beyond the membrane (N).
    tension: Vec<Real>,
    /// Penalty stiffness (N/m).
    penalty: Vec<Real>,
    /// Largest penalty of the current substep (N/m).
    stiffest: Vec<Real>,
    /// Length each cap holds this substep (m).
    hold: Vec<Real>,
}

impl StretchCap {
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

    pub(crate) fn new(model: &Model) -> Result<Self> {
        let ids = model.stretch_limit_indices.host()?;
        let rest = model.stretch_limit_rest.host()?;
        let max = model.stretch_limit_max.host()?;
        let count = model.stretch_limit_count;
        let ends: Vec<[u32; 2]> = (0..count).map(|l| [ids[2 * l], ids[2 * l + 1]]).collect();
        let mut offsets = vec![0u32; model.particle_count + 1];
        for e in &ends {
            offsets[e[0] as usize + 1] += 1;
            offsets[e[1] as usize + 1] += 1;
        }
        for p in 0..model.particle_count {
            offsets[p + 1] += offsets[p];
        }
        let mut fill = offsets.clone();
        let mut entries = vec![0u32; 2 * count];
        for (l, e) in ends.iter().enumerate() {
            for &p in e {
                entries[fill[p as usize] as usize] = l as u32;
                fill[p as usize] += 1;
            }
        }
        Ok(Self {
            cap: (0..count).map(|l| rest[l] * (1.0 + max[l])).collect(),
            ends,
            offsets,
            entries,
            tension: vec![0.0; count],
            penalty: vec![0.0; count],
            stiffest: vec![0.0; count],
            hold: vec![0.0; count],
        })
    }

    /// Whether the caps were made for `model`.
    pub(crate) fn fits(&self, model: &Model) -> bool {
        self.ends.len() == model.stretch_limit_count
            && self.offsets.len() == model.particle_count + 1
    }

    /// Warm start of a substep of `dt` from positions `x`: tension and penalty keep
    /// [`CARRY`] of themselves, the penalty between the edge's mass over dt² and
    /// [`STIFFEST`] times that.
    pub(crate) fn begin(&mut self, x: &[Vec3], inv_mass: &[Real], dt: Real) {
        for (l, e) in self.ends.iter().enumerate() {
            let over = (x[e[0] as usize] - x[e[1] as usize]).length() - self.cap[l];
            self.hold[l] = self.cap[l] + START_SHARE * over.max(0.0);
            let w = inv_mass[e[0] as usize] + inv_mass[e[1] as usize];
            let start = if w > 0.0 { 1.0 / (w * dt * dt) } else { 0.0 };
            self.stiffest[l] = STIFFEST * start;
            self.tension[l] *= CARRY;
            self.penalty[l] = (CARRY * self.penalty[l]).clamp(start, self.stiffest[l]);
        }
    }

    /// Force and tangent the caps of particle `v` add at positions `x`.
    pub(crate) fn vertex_block(&self, x: &[Vec3], v: usize) -> (Vec3, Mat3) {
        let (mut f, mut h) = (Vec3::ZERO, Mat3::ZERO);
        let Some(range) = self.offsets.get(v..v + 2) else {
            return (f, h);
        };
        for &l in &self.entries[range[0] as usize..range[1] as usize] {
            let l = l as usize;
            let [a, b] = self.ends[l];
            let other = if a as usize == v { b } else { a } as usize;
            let d = x[v] - x[other];
            let length = d.length();
            let tension = self.tension[l] + self.penalty[l] * (length - self.hold[l]);
            if tension <= 0.0 || length < 1.0e-12 {
                continue;
            }
            let n = d / length;
            let along = Mat3::from_cols(n * n.x, n * n.y, n * n.z);
            f -= n * tension;
            h += along * self.penalty[l] + (Mat3::IDENTITY - along) * (tension / length);
        }
        (f, h)
    }

    /// Largest share of its cap by which a capped edge is longer than the cap at `x`.
    pub(crate) fn excess(&self, x: &[Vec3]) -> Real {
        self.ends
            .iter()
            .zip(&self.cap)
            .map(|(e, cap)| (x[e[0] as usize] - x[e[1] as usize]).length() / cap - 1.0)
            .fold(0.0, Real::max)
    }

    /// Dual update after an iteration at `x`: the tension takes [`DUAL_STEP`] of the force
    /// the penalty adds, floored at zero; the penalty of an overstretched cap doubles and
    /// that of a slack one returns to the edge's mass over dt².
    pub(crate) fn update(&mut self, x: &[Vec3]) {
        for (l, e) in self.ends.iter().enumerate() {
            let over = (x[e[0] as usize] - x[e[1] as usize]).length() - self.hold[l];
            self.tension[l] = (self.tension[l] + DUAL_STEP * self.penalty[l] * over).max(0.0);
            if over > 0.0 {
                self.penalty[l] = (2.0 * self.penalty[l]).min(self.stiffest[l]);
            } else if self.tension[l] == 0.0 {
                self.penalty[l] = self.stiffest[l] / STIFFEST;
            }
        }
    }
}
