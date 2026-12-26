//! Fixed scatterers of rough surfaces: a lattice of patches in body
//! coordinates, each with its own random phase, summed over ray footprints.

use super::scatter::Footprint;
use molla_math::{Real, Transform, Vec3};
use rustfft::num_complex::Complex64;
use std::f64::consts::TAU;

/// PCG hash of one 32-bit word.
pub fn pcg_hash(x: u32) -> u32 {
    let state = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Share by which a later axis exceeds an earlier one to count as the dominant one.
const AXIS_MARGIN: Real = 1e-6;
/// Lattice origin in patch widths, off the planes shapes usually sit on.
const OFFSET: Real = 0.381_966_011_250_105;

/// Patch lattice on the tangent plane of a hit, drawn on the coordinate plane its normal faces most.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchLattice {
    /// Hit point and facing normal in body coordinates.
    point: Vec3,
    normal: Vec3,
    /// Footprint edges in body coordinates.
    edges: [Vec3; 2],
    /// Source of the path in body coordinates; its mirror image for a bounce.
    source: Vec3,
    /// Dominant axis of the normal, then the two axes of the lattice.
    axes: [usize; 3],
    width: Real,
    /// Hash of the seed, the shape, the side the surface faces and the level.
    key: u32,
}

impl PatchLattice {
    /// Lattice of `shape` under footprint `foot` centred at world `point` on a body posed
    /// at `body`, for a path from `source`. The patch width is the power of two
    /// nearest to `size`.
    pub fn new(
        seed: u64,
        shape: u32,
        body: Transform,
        point: Vec3,
        foot: &Footprint,
        source: Vec3,
        size: Real,
    ) -> Self {
        let into = body.rotation.inverse();
        let normal = into * foot.normal;
        let n = normal.abs();
        let more = 1.0 + AXIS_MARGIN;
        let axis = if n.z > more * n.x.max(n.y) {
            2
        } else if n.y > more * n.x {
            1
        } else {
            0
        };
        let level = size.log2().round() as i32;
        let side = 2 * axis as u32 + u32::from(normal[axis] < 0.0);
        let words = [(seed >> 32) as u32, shape, side, level as u32];
        Self {
            point: body.inverse_transform_point(point),
            normal,
            edges: foot.edges.map(|e| into * e),
            source: body.inverse_transform_point(source),
            axes: [axis, (axis + 1) % 3, (axis + 2) % 3],
            width: Real::from(level).exp2(),
            key: words
                .iter()
                .fold(pcg_hash(seed as u32), |h, w| pcg_hash(h ^ w)),
        }
    }

    /// Centre of patch `cell` on the tangent plane, in body coordinates.
    fn centre(&self, cell: [i64; 2]) -> Vec3 {
        let [a, u, v] = self.axes;
        let mut c = self.point;
        c[u] = (cell[0] as Real + 0.5 - OFFSET) * self.width;
        c[v] = (cell[1] as Real + 0.5 - OFFSET) * self.width;
        let slope =
            self.normal[u] * (c[u] - self.point[u]) + self.normal[v] * (c[v] - self.point[v]);
        c[a] -= slope / self.normal[a];
        c
    }

    /// Uniform phase in `[0, 2 pi)` of patch `cell`.
    fn phase(&self, cell: [i64; 2]) -> Real {
        let h = pcg_hash(pcg_hash(self.key ^ cell[0] as u32) ^ cell[1] as u32);
        TAU * (h as Real / 4_294_967_296.0)
    }

    /// Sum over the patches centred in the footprint cell of coordinates
    /// `centre` and widths `size` of the root of each patch's share of the
    /// cell's area, with the patch's phase and the two-way path phase past
    /// `range`. The mean square over many places is one.
    pub fn sum(
        &self,
        centre: [Real; 2],
        size: [Real; 2],
        wavenumber: Real,
        range: Real,
    ) -> Complex64 {
        let [a, u, v] = self.axes;
        let mut total = Complex64::new(0.0, 0.0);
        let middle = self.point + self.edges[0] * centre[0] + self.edges[1] * centre[1];
        let edge = |k: usize| [u, v].map(|axis| self.edges[k][axis] * size[k] / self.width);
        let (e1, e2) = (edge(0), edge(1));
        let det = e1[0] * e2[1] - e1[1] * e2[0];
        if det == 0.0 || self.normal[a] == 0.0 {
            return total;
        }
        let at = [u, v].map(|k| middle[k] / self.width + OFFSET - 0.5);
        let reach = 0.5 * (e1[1].abs() + e2[1].abs());
        let (first, last) = ((at[1] - reach).ceil(), (at[1] + reach).ceil());
        for j in first as i64..last as i64 {
            // Columns of row j inside both pairs of edges
            let y = j as Real - at[1];
            let (mut lo, mut hi) = (Real::NEG_INFINITY, Real::INFINITY);
            for (slope, shift) in [(e2[1], -y * e2[0]), (-e1[1], y * e1[0])] {
                let (slope, shift) = (slope / det, shift / det);
                if slope == 0.0 {
                    if !(-0.5..0.5).contains(&shift) {
                        hi = Real::NEG_INFINITY;
                    }
                } else {
                    let (p, q) = ((-0.5 - shift) / slope, (0.5 - shift) / slope);
                    lo = lo.max(p.min(q));
                    hi = hi.min(p.max(q));
                }
            }
            if lo >= hi {
                continue;
            }
            for i in (at[0] + lo).ceil() as i64..(at[0] + hi).ceil() as i64 {
                let path = self.centre([i, j]).distance(self.source) - range;
                total += Complex64::from_polar(1.0, self.phase([i, j]) - 2.0 * wavenumber * path);
            }
        }
        total * (1.0 / det.abs()).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use molla_math::Quat;

    fn foot(normal: Vec3, edges: [Vec3; 2]) -> Footprint {
        Footprint {
            cos: 1.0,
            edges,
            normal,
        }
    }

    #[test]
    fn tiled_cells_count_every_patch_once() {
        let normal = Vec3::new(0.3, -0.4, 0.8).normalize();
        let e1 = normal.cross(Vec3::X).normalize() * 0.78;
        let e2 = normal.cross(e1) * 0.4 + e1 * 0.7;
        let at = Vec3::new(0.2, 5.0, 1.0);
        let foot = foot(normal, [e1, e2]);
        let grid = PatchLattice::new(5, 0, Transform::IDENTITY, at, &foot, Vec3::ZERO, 0.05);
        let whole = grid.sum([0.0; 2], [1.0; 2], 800.0, 5.0);
        let mut tiled = Complex64::new(0.0, 0.0);
        for j in 0..7 {
            for i in 0..5 {
                let (s, t) = ((i as Real + 0.5) / 5.0 - 0.5, (j as Real + 0.5) / 7.0 - 0.5);
                let part = grid.sum([s, t], [1.0 / 5.0, 1.0 / 7.0], 800.0, 5.0);
                tiled += part / 35f64.sqrt();
            }
        }
        assert!(whole.norm() > 0.05);
        assert!((tiled - whole).norm() < 1e-9, "{tiled} vs {whole}");
    }

    #[test]
    fn patches_stay_on_a_moving_body() {
        let normal = Vec3::new(0.0, 0.6, 0.8);
        let edges = [Vec3::X * 0.2, Vec3::new(0.0, -0.8, 0.6) * 0.3];
        let at = Vec3::new(0.7, -0.2, 0.4);
        let source = Vec3::new(3.0, 1.0, 2.0);
        let pose = Transform::new(Vec3::new(4.0, -7.0, 1.0), Quat::from_rotation_y(2.1));
        let sums = [Transform::IDENTITY, pose].map(|q| {
            let foot = foot(q.rotation * normal, edges.map(|e| q.rotation * e));
            let (at, source) = (q.transform_point(at), q.transform_point(source));
            PatchLattice::new(9, 0, q, at, &foot, source, 0.02).sum([0.0; 2], [1.0; 2], 1600.0, 3.0)
        });
        assert!(sums[0].norm() > 0.05);
        assert!((sums[0] - sums[1]).norm() < 1e-6, "{sums:?}");
    }

    #[test]
    fn shapes_and_seeds_have_patches_of_their_own() {
        let foot = foot(Vec3::Z, [Vec3::X * 0.05, Vec3::Y * 0.05]);
        let sums = |seed: u64, shape: u32| -> Vec<Complex64> {
            (0..2000)
                .map(|k| {
                    let at = Vec3::new(Real::from(k % 50), Real::from(k / 50), 0.0) * 0.06;
                    PatchLattice::new(seed, shape, Transform::IDENTITY, at, &foot, Vec3::Z, 0.01)
                        .sum([0.0; 2], [1.0; 2], 0.0, 0.0)
                })
                .collect()
        };
        let power = |x: &[Complex64]| x.iter().map(|v| v.norm_sqr()).sum::<Real>();
        let base = sums(5, 1);
        for (seed, shape) in [(5, 2), (6, 1), (5 | 1 << 40, 1)] {
            let other = sums(seed, shape);
            let cross: Complex64 = base.iter().zip(&other).map(|(a, b)| a.conj() * b).sum();
            let share = cross.norm() / (power(&base) * power(&other)).sqrt();
            assert!(share < 0.1, "seed {seed}, shape {shape}: {share}");
        }
    }

    #[test]
    fn mean_square_is_one_and_power_is_exponential() {
        let normal = Vec3::new(0.2, 0.5, 0.7).normalize();
        let e1 = normal.cross(Vec3::Y).normalize() * 0.4;
        let e2 = normal.cross(e1);
        let foot = foot(normal, [e1, e2]);
        let power: Vec<Real> = (0..4000)
            .map(|k| {
                let at = e1 * (1.3 * Real::from(k % 80)) + e2 * (1.3 * Real::from(k / 80));
                PatchLattice::new(5, 0, Transform::IDENTITY, at, &foot, Vec3::ZERO, 0.05)
                    .sum([0.0; 2], [1.0; 2], 1600.0, 0.0)
                    .norm_sqr()
            })
            .collect();
        let n = power.len() as Real;
        let mean = power.iter().sum::<Real>() / n;
        assert!((mean - 1.0).abs() < 0.06, "mean {mean}");
        for level in [0.5, 1.0, 2.0, 3.0] {
            let share = power.iter().filter(|p| **p > level * mean).count() as Real / n;
            let expected = (-level).exp();
            assert!(
                (share - expected).abs() < 0.03,
                "{level}: {share} vs {expected}"
            );
        }
    }
}
