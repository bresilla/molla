use std::borrow::Cow;

use super::matrix::outer;
use super::*;
use molla_math::constitutive::dihedral_angle_gradient;

/// Dihedral bending hinges with energy `1/2 sum_ij K_ij (theta_i - rest_i)(theta_j - rest_j)`.
#[derive(Clone, Debug, Default)]
pub struct BarrierHinges {
    /// `[opposite0, opposite1, edge0, edge1]` of every hinge.
    pub indices: Vec<[u32; 4]>,
    /// `K_ii` of every hinge (N m / rad²).
    pub stiffness: Vec<Real>,
    /// Rest dihedral angle of every hinge (rad).
    pub rest: Vec<Real>,
    /// Per-hinge CSR offsets into `coupling_hinges`.
    pub coupling_offsets: Vec<u32>,
    /// Hinges coupled to the row hinge.
    pub coupling_hinges: Vec<u32>,
    /// `K_ij` of each coupling entry (N m / rad²).
    pub coupling_stiffness: Vec<Real>,
}

impl BarrierHinges {
    fn validate(&self, vertices: usize) -> Result<()> {
        let n = self.indices.len();
        let couplings = self.coupling_offsets.last().copied().unwrap_or(0) as usize;
        let shaped = self.stiffness.len() == n
            && self.rest.len() == n
            && (n == 0 && self.coupling_offsets.is_empty() || self.coupling_offsets.len() == n + 1)
            && self.coupling_offsets.windows(2).all(|w| w[0] <= w[1])
            && self.coupling_hinges.len() == couplings
            && self.coupling_stiffness.len() == couplings;
        let valid = shaped
            && self
                .indices
                .iter()
                .flatten()
                .all(|&v| (v as usize) < vertices)
            && self.coupling_hinges.iter().all(|&h| (h as usize) < n)
            && self.stiffness.iter().all(|k| k.is_finite() && *k >= 0.0)
            && self.rest.iter().all(|r| r.is_finite())
            && self.coupling_stiffness.iter().all(|k| k.is_finite());
        if valid {
            Ok(())
        } else {
            Err(Error::Solver(
                "barrier_contact: invalid bending hinges".into(),
            ))
        }
    }

    /// `K d` for angle offsets `d`.
    fn moments(&self, offsets: &[Real]) -> Vec<Real> {
        (0..offsets.len())
            .map(|h| {
                let (lo, hi) = (
                    self.coupling_offsets[h] as usize,
                    self.coupling_offsets[h + 1] as usize,
                );
                self.stiffness[h] * offsets[h]
                    + (lo..hi)
                        .map(|c| {
                            self.coupling_stiffness[c] * offsets[self.coupling_hinges[c] as usize]
                        })
                        .sum::<Real>()
            })
            .collect()
    }
}

/// Angle offset and angle gradient of one hinge; zero for a degenerate hinge.
type HingeState = (Real, [Vec3; 4]);

/// Hinge states and the positions they were taken at.
#[derive(Clone, Debug, Default)]
pub(super) struct HingeFrame {
    at: Vec<Vec3>,
    states: Vec<HingeState>,
}

impl BarrierShell {
    /// Attach dihedral bending hinges.
    pub fn with_hinges(mut self, hinges: BarrierHinges) -> Result<Self> {
        hinges.validate(self.positions.len())?;
        self.hinges = hinges;
        Ok(self)
    }

    /// Takes the hinge states at the Newton iterate `x`.
    pub(super) fn prepare_hinges(&mut self, x: &[Vec3]) {
        if self.hinges.indices.is_empty() {
            return;
        }
        self.hinge_frame = HingeFrame {
            at: x.to_vec(),
            states: self.hinge_states(x),
        };
    }

    /// Hinge states at `x`, from the prepared frame when it was taken there.
    fn hinge_states_at(&self, x: &[Vec3]) -> Cow<'_, [HingeState]> {
        if self.hinge_frame.at.as_slice() == x {
            Cow::Borrowed(&self.hinge_frame.states)
        } else {
            Cow::Owned(self.hinge_states(x))
        }
    }

    fn hinge_states(&self, x: &[Vec3]) -> Vec<HingeState> {
        let hinges = &self.hinges;
        hinges
            .indices
            .iter()
            .zip(&hinges.rest)
            .map(|(ids, rest)| {
                dihedral_angle_gradient(ids.map(|i| x[i as usize]))
                    .map_or((0.0, [Vec3::ZERO; 4]), |(theta, g)| (theta - rest, g))
            })
            .collect()
    }

    /// Bending energy at `x`.
    pub(super) fn hinge_energy(&self, x: &[Vec3]) -> Real {
        if self.hinges.indices.is_empty() {
            return 0.0;
        }
        let offsets: Vec<Real> = self.hinge_states_at(x).iter().map(|s| s.0).collect();
        let moments = self.hinges.moments(&offsets);
        0.5 * offsets
            .iter()
            .zip(&moments)
            .map(|(d, m)| d * m)
            .sum::<Real>()
    }

    /// Adds `scale` times the bending gradient at `x` to `out`.
    pub(super) fn hinge_gradient(&self, x: &[Vec3], scale: Real, out: &mut [Vec3]) {
        if self.hinges.indices.is_empty() {
            return;
        }
        let states = self.hinge_states_at(x);
        let offsets: Vec<Real> = states.iter().map(|s| s.0).collect();
        let moments = self.hinges.moments(&offsets);
        for ((ids, (_, gradient)), moment) in
            self.hinges.indices.iter().zip(states.iter()).zip(moments)
        {
            for (&id, g) in ids.iter().zip(gradient) {
                out[id as usize] += *g * (moment * scale);
            }
        }
    }

    /// Passes the blocks of `scale` times the Gauss-Newton bending Hessian `Jᵀ K J` at `x`, with
    /// `J` the angle gradients, to `give`; columns of pinned vertices are left out.
    pub(super) fn visit_hinges(
        &self,
        x: &[Vec3],
        scale: Real,
        give: &mut impl FnMut(u32, u32, &dyn Fn() -> Mat3),
    ) {
        if self.hinges.indices.is_empty() {
            return;
        }
        let hinges = &self.hinges;
        let states = self.hinge_states_at(x);
        // Row of `K J` for one hinge, by vertex.
        let mut row: Vec<(u32, Vec3)> = Vec::with_capacity(16);
        for (h, ids) in hinges.indices.iter().enumerate() {
            row.clear();
            let coupled =
                hinges.coupling_offsets[h] as usize..hinges.coupling_offsets[h + 1] as usize;
            let couplings = coupled.map(|c| {
                (
                    hinges.coupling_hinges[c] as usize,
                    hinges.coupling_stiffness[c],
                )
            });
            for (other, k) in std::iter::once((h, hinges.stiffness[h])).chain(couplings) {
                for (&id, g) in hinges.indices[other].iter().zip(&states[other].1) {
                    if self.pinned[id as usize] {
                        continue;
                    }
                    match row.iter_mut().find(|(vertex, _)| *vertex == id) {
                        Some((_, sum)) => *sum += *g * k,
                        None => row.push((id, *g * k)),
                    }
                }
            }
            for (&r, g) in ids.iter().zip(&states[h].1) {
                for (c, moment) in &row {
                    give(r, *c, &|| outer(*g, *moment) * scale);
                }
            }
        }
    }
}
