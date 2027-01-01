//! Coupled plate bending over dihedral hinges for the per-vertex VBD blocks.

use molla_core::{Error, Result};
use molla_sim::Model;

use crate::math::constitutive::{
    HingeTerm, VertexBlock, dihedral_angle, dihedral_corner_gradient, hinge_vertex_block,
};
use crate::math::{Real, Vec3};

/// Host copy of the hinge arrays of a model and the angle offset of every hinge.
pub(crate) struct HingeBending {
    offsets: Vec<Real>,
    indices: Vec<u32>,
    stiffness: Vec<Real>,
    rest: Vec<Real>,
    coupling_offsets: Vec<u32>,
    coupling_hinges: Vec<u32>,
    coupling_stiffness: Vec<Real>,
    vertex_offsets: Vec<u32>,
    vertex_hinges: Vec<u32>,
}

impl HingeBending {
    pub(crate) fn new(model: &Model) -> Result<Self> {
        let n = model.hinge_count;
        let bending = Self {
            offsets: vec![0.0; n],
            indices: model.hinge_indices.host()?.to_vec(),
            stiffness: model.hinge_stiffness.host()?.to_vec(),
            rest: model.hinge_rest_angle.host()?.to_vec(),
            coupling_offsets: model.hinge_coupling_offsets.host()?.to_vec(),
            coupling_hinges: model.hinge_coupling_hinges.host()?.to_vec(),
            coupling_stiffness: model.hinge_coupling_stiffness.host()?.to_vec(),
            vertex_offsets: model.vertex_adjacent_hinges_offsets.host()?.to_vec(),
            vertex_hinges: model.vertex_adjacent_hinges.host()?.to_vec(),
        };
        let couplings = bending.coupling_offsets.last().copied().unwrap_or(0) as usize;
        if bending.indices.len() != 4 * n
            || bending.stiffness.len() != n
            || bending.rest.len() != n
            || bending.coupling_offsets.len() != n + 1
            || bending.coupling_hinges.len() != couplings
            || bending.coupling_stiffness.len() != couplings
            || bending.vertex_offsets.len() != model.particle_count + 1
        {
            return Err(Error::Solver(
                "VBD: hinge arrays do not match hinge_count".into(),
            ));
        }
        Ok(bending)
    }

    fn corners(&self, hinge: usize, x: &[Vec3]) -> [Vec3; 4] {
        std::array::from_fn(|i| x[self.indices[4 * hinge + i] as usize])
    }

    fn offset(&self, hinge: usize, x: &[Vec3]) -> Real {
        dihedral_angle(self.corners(hinge, x)).map_or(0.0, |theta| theta - self.rest[hinge])
    }

    fn coupling(&self, a: u32, b: u32) -> Real {
        if a == b {
            return self.stiffness[a as usize];
        }
        let (lo, hi) = (
            self.coupling_offsets[a as usize] as usize,
            self.coupling_offsets[a as usize + 1] as usize,
        );
        (lo..hi)
            .find(|&slot| self.coupling_hinges[slot] == b)
            .map_or(0.0, |slot| self.coupling_stiffness[slot])
    }

    /// Recomputes the angle offset of every hinge at positions `x`.
    pub(crate) fn refresh(&mut self, x: &[Vec3]) {
        for h in 0..self.offsets.len() {
            self.offsets[h] = self.offset(h, x);
        }
    }

    /// Recomputes the angle offsets of the hinges containing particle `v`.
    pub(crate) fn moved(&mut self, x: &[Vec3], v: usize) {
        for slot in
            (self.vertex_offsets[v] as usize..self.vertex_offsets[v + 1] as usize).step_by(2)
        {
            let h = self.vertex_hinges[slot] as usize;
            self.offsets[h] = self.offset(h, x);
        }
    }

    /// Bending force and Gauss-Newton tangent at particle `v`, with the angle offsets of
    /// the last `refresh` and `moved` calls.
    pub(crate) fn vertex_block(
        &self,
        x: &[Vec3],
        v: usize,
        terms: &mut Vec<HingeTerm>,
    ) -> VertexBlock {
        terms.clear();
        for slot in
            (self.vertex_offsets[v] as usize..self.vertex_offsets[v + 1] as usize).step_by(2)
        {
            let hinge = self.vertex_hinges[slot] as usize;
            let corner = self.vertex_hinges[slot + 1] as usize;
            let Some((_, gradient)) = dihedral_corner_gradient(self.corners(hinge, x), corner)
            else {
                continue;
            };
            let mut moment = self.stiffness[hinge] * self.offsets[hinge];
            for c in
                self.coupling_offsets[hinge] as usize..self.coupling_offsets[hinge + 1] as usize
            {
                moment +=
                    self.coupling_stiffness[c] * self.offsets[self.coupling_hinges[c] as usize];
            }
            terms.push(HingeTerm {
                hinge: hinge as u32,
                gradient,
                moment,
            });
        }
        hinge_vertex_block(terms, |a, b| self.coupling(a, b))
    }

    /// Total bending energy.
    #[cfg(test)]
    pub(crate) fn energy(&self, x: &[Vec3]) -> Real {
        let offsets: Vec<Real> = (0..self.stiffness.len())
            .map(|h| self.offset(h, x))
            .collect();
        let mut energy = 0.0;
        for h in 0..offsets.len() {
            energy += 0.5 * self.stiffness[h] * offsets[h] * offsets[h];
            for c in self.coupling_offsets[h] as usize..self.coupling_offsets[h + 1] as usize {
                energy += 0.5
                    * self.coupling_stiffness[c]
                    * offsets[h]
                    * offsets[self.coupling_hinges[c] as usize];
            }
        }
        energy
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use molla_core::WorldId;
    use molla_sim::{ClothMaterial, ModelBuilder};

    #[test]
    fn moved_offsets_match_a_full_refresh() {
        let mut b = ModelBuilder::new();
        let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 1.0e-3, 0.2)
            .unwrap()
            .with_bending(0.02);
        b.add_cloth_sheet(
            Vec3::ZERO,
            Vec3::X * 0.04,
            Vec3::Z * 0.03,
            5,
            4,
            material,
            0.0,
            WorldId(0),
        )
        .unwrap();
        let model = b.build().unwrap();
        let mut moved = HingeBending::new(&model).unwrap();
        let mut fresh = HingeBending::new(&model).unwrap();
        let mut x = model.initial_particle_q.host().unwrap().to_vec();
        moved.refresh(&x);
        for v in [6, 7, 12] {
            x[v] += Vec3::new(0.001, 0.004 * v as Real, -0.002);
            moved.moved(&x, v);
        }
        fresh.refresh(&x);
        assert!(fresh.offsets.iter().any(|d| d.abs() > 1.0e-3));
        for (a, b) in moved.offsets.iter().zip(&fresh.offsets) {
            assert!((a - b).abs() < 1.0e-12, "{a} != {b}");
        }
    }

    #[test]
    fn vertex_forces_match_finite_differences_of_the_energy() {
        let mut b = ModelBuilder::new();
        let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 1.0e-3, 0.2)
            .unwrap()
            .with_bending(0.02);
        b.add_cloth_sheet(
            Vec3::ZERO,
            Vec3::X * 0.04,
            Vec3::Z * 0.03,
            5,
            4,
            material,
            0.0,
            WorldId(0),
        )
        .unwrap();
        let model = b.build().unwrap();
        let mut bending = HingeBending::new(&model).unwrap();
        assert!(!bending.coupling_hinges.is_empty());
        let x: Vec<Vec3> = model
            .initial_particle_q
            .host()
            .unwrap()
            .iter()
            .map(|p| *p + Vec3::Y * (3.0 * p.x * p.x - 2.0 * p.x * p.z + 40.0 * p.z.powi(3)))
            .collect();
        bending.refresh(&x);
        let mut terms = Vec::new();
        let eps = 1.0e-7;
        for v in 0..x.len() {
            let block = bending.vertex_block(&x, v, &mut terms);
            for a in 0..3 {
                let (mut plus, mut minus) = (x.clone(), x.clone());
                plus[v][a] += eps;
                minus[v][a] -= eps;
                let fd = -(bending.energy(&plus) - bending.energy(&minus)) / (2.0 * eps);
                assert!(
                    (fd - block.force[a]).abs() < 1.0e-6,
                    "v={v} a={a}: {fd} != {}",
                    block.force[a]
                );
            }
        }
    }
}
