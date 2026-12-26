//! Barrier Hessian of a contact pair over its four stencil vertices, taken through the
//! closest-point distance with the closest point free to move along the primitives, and
//! projected onto its positive part.

use super::*;

/// h² times the projected 12x12 barrier Hessian of one pair, over its four vertices.
#[derive(Clone, Debug)]
pub(super) struct PairBlock {
    pub(super) ids: [u32; 4],
    pub(super) hessian: [[Real; 12]; 12],
}

impl PairBlock {
    /// Adds this block times `v` into `y`.
    pub(super) fn mul_add(&self, v: &[Vec3], y: &mut [Vec3]) {
        let mut flat = [0.0; 12];
        for (k, &id) in self.ids.iter().enumerate() {
            let vk = v[id as usize];
            flat[3 * k..3 * k + 3].copy_from_slice(&[vk.x, vk.y, vk.z]);
        }
        for (k, &id) in self.ids.iter().enumerate() {
            let mut out = [0.0; 3];
            for (c, o) in out.iter_mut().enumerate() {
                *o = self.hessian[3 * k + c]
                    .iter()
                    .zip(&flat)
                    .map(|(a, b)| a * b)
                    .sum();
            }
            y[id as usize] += Vec3::new(out[0], out[1], out[2]);
        }
    }

    /// 3x3 diagonal block of stencil vertex `k`.
    pub(super) fn diagonal(&self, k: usize) -> Mat3 {
        let at = |r: usize, c: usize| self.hessian[3 * k + r][3 * k + c];
        Mat3::from_cols(
            Vec3::new(at(0, 0), at(1, 0), at(2, 0)),
            Vec3::new(at(0, 1), at(1, 1), at(2, 1)),
            Vec3::new(at(0, 2), at(1, 2), at(2, 2)),
        )
    }
}

/// Difference `r = Σ c_j x_j` of a pair over its stencil, with `c` affine in up to two free
/// closest-point parameters, `∂c/∂β_k = slopes[k]`.
struct Stencil {
    ids: [u32; 4],
    coefficients: [Real; 4],
    slopes: [[Real; 4]; 2],
    free: usize,
}

impl BarrierShell {
    fn stencil(&self, pair: &SelfPair) -> Stencil {
        match *pair {
            SelfPair::VertTri(v, t, w) => {
                let tri = self.triangles[t as usize];
                let held: Vec<usize> = (0..3).filter(|&i| w[i] > 0.0).collect();
                let mut slopes = [[0.0; 4]; 2];
                let free = match held.as_slice() {
                    [_, _, _] => {
                        slopes[0] = [0.0, 1.0, -1.0, 0.0];
                        slopes[1] = [0.0, 1.0, 0.0, -1.0];
                        2
                    }
                    [i, j] => {
                        slopes[0][i + 1] = 1.0;
                        slopes[0][j + 1] = -1.0;
                        1
                    }
                    _ => 0,
                };
                Stencil {
                    ids: [v, tri[0], tri[1], tri[2]],
                    coefficients: [1.0, -w[0], -w[1], -w[2]],
                    slopes,
                    free,
                }
            }
            SelfPair::EdgeEdge(ea, eb, s, t) => {
                let (e1, e2) = (
                    self.collision_edges[ea as usize],
                    self.collision_edges[eb as usize],
                );
                let mut slopes = [[0.0; 4]; 2];
                let mut free = 0;
                if s > 0.0 && s < 1.0 {
                    slopes[free] = [-1.0, 1.0, 0.0, 0.0];
                    free += 1;
                }
                if t > 0.0 && t < 1.0 {
                    slopes[free] = [0.0, 0.0, 1.0, -1.0];
                    free += 1;
                }
                Stencil {
                    ids: [e1[0], e1[1], e2[0], e2[1]],
                    coefficients: [1.0 - s, s, -(1.0 - t), -t],
                    slopes,
                    free,
                }
            }
        }
    }

    /// Unprojected 12x12 Hessian of the barrier `b(d)` of `pair` at `x`, `d` the distance
    /// between the primitives with the closest point free; `None` outside d̂.
    pub(super) fn pair_hessian(
        &self,
        pair: &SelfPair,
        x: &[Vec3],
        kappa: Real,
    ) -> Option<([u32; 4], [[Real; 12]; 12])> {
        let st = self.stencil(pair);
        let p = st.ids.map(|i| x[i as usize]);
        let r: Vec3 = (0..4).map(|j| p[j] * st.coefficients[j]).sum();
        let d = r.length();
        if d < 1.0e-12 {
            return None;
        }
        let (_, db, ddb) = self.barrier(d, kappa);
        if db == 0.0 && ddb == 0.0 {
            return None;
        }
        let along: Vec<Vec3> = (0..st.free)
            .map(|k| (0..4).map(|j| p[j] * st.slopes[k][j]).sum())
            .collect();
        let mut gram = [[0.0; 2]; 2];
        for k in 0..st.free {
            for l in 0..st.free {
                gram[k][l] = along[k].dot(along[l]);
            }
        }
        let inverse = match st.free {
            1 if gram[0][0] > 1.0e-24 => Some([[1.0 / gram[0][0], 0.0], [0.0, 0.0]]),
            2 => {
                let det = gram[0][0] * gram[1][1] - gram[0][1] * gram[1][0];
                (det > 1.0e-10 * gram[0][0] * gram[1][1]).then(|| {
                    [
                        [gram[1][1] / det, -gram[0][1] / det],
                        [-gram[1][0] / det, gram[0][0] / det],
                    ]
                })
            }
            _ => None,
        };
        let free = if inverse.is_some() { st.free } else { 0 };
        let mut half = [[0.0; 12]; 12];
        for i in 0..4 {
            for j in 0..4 {
                let cc = st.coefficients[i] * st.coefficients[j];
                for c in 0..3 {
                    half[3 * i + c][3 * j + c] = cc;
                }
            }
        }
        if let Some(inverse) = inverse {
            let mut mixed = [[0.0; 12]; 2];
            for (k, row) in mixed.iter_mut().enumerate().take(free) {
                for j in 0..4 {
                    let m = along[k] * st.coefficients[j] + r * st.slopes[k][j];
                    row[3 * j..3 * j + 3].copy_from_slice(&[m.x, m.y, m.z]);
                }
            }
            for a in 0..12 {
                for b in 0..12 {
                    let mut s = 0.0;
                    for k in 0..free {
                        for l in 0..free {
                            s += mixed[k][a] * inverse[k][l] * mixed[l][b];
                        }
                    }
                    half[a][b] -= s;
                }
            }
        }
        let mut grad = [0.0; 12];
        for j in 0..4 {
            let g = r * (st.coefficients[j] / d);
            grad[3 * j..3 * j + 3].copy_from_slice(&[g.x, g.y, g.z]);
        }
        let mut out = [[0.0; 12]; 12];
        for a in 0..12 {
            for b in 0..12 {
                out[a][b] = (ddb - db / d) * grad[a] * grad[b] + db / d * half[a][b];
            }
        }
        if let SelfPair::EdgeEdge(ea, eb, _, _) = *pair
            && let Some((m, dm, ddm)) = self.edge_mollifier(ea, eb, x)
        {
            let (b, _, _) = self.barrier(d, kappa);
            for a in 0..12 {
                for c in 0..12 {
                    out[a][c] =
                        m * out[a][c] + db * (dm[a] * grad[c] + grad[a] * dm[c]) + b * ddm[a][c];
                }
            }
        }
        Some((st.ids, out))
    }

    /// Mollifier of `pair`'s barrier: [`Self::edge_mollifier`] for edge-edge pairs, 1 otherwise.
    pub(super) fn pair_mollifier(&self, pair: &SelfPair, x: &[Vec3]) -> Real {
        match *pair {
            SelfPair::EdgeEdge(ea, eb, _, _) => {
                let (c, eps) = self.edge_cross(ea, eb, x);
                if c < eps {
                    (2.0 - c / eps) * c / eps
                } else {
                    1.0
                }
            }
            SelfPair::VertTri(..) => 1.0,
        }
    }

    /// `c = |e₁ × e₂|²` of two collision edges at `x`, and the `ε = 1e-3·|ē₁|²|ē₂|²` of their
    /// rest lengths below which the edge-edge barrier is mollified.
    fn edge_cross(&self, ea: u32, eb: u32, x: &[Vec3]) -> (Real, Real) {
        let (e1, e2) = self.edge_vectors(ea, eb, x);
        let eps = EDGE_MOLLIFIER * self.edge_rest[ea as usize] * self.edge_rest[eb as usize];
        (e1.cross(e2).length_squared(), eps)
    }

    fn edge_vectors(&self, ea: u32, eb: u32, x: &[Vec3]) -> (Vec3, Vec3) {
        let (a, b) = (
            self.collision_edges[ea as usize],
            self.collision_edges[eb as usize],
        );
        (
            x[a[1] as usize] - x[a[0] as usize],
            x[b[1] as usize] - x[b[0] as usize],
        )
    }

    /// IPC's edge-edge mollifier `m = (2 − c/ε)·c/ε` below `ε` (see [`Self::edge_cross`]), with
    /// its gradient and Hessian over the four vertices `[a₀, a₁, b₀, b₁]`; `None` where `m = 1`.
    pub(super) fn edge_mollifier(
        &self,
        ea: u32,
        eb: u32,
        x: &[Vec3],
    ) -> Option<(Real, [Real; 12], [[Real; 12]; 12])> {
        let (c, eps) = self.edge_cross(ea, eb, x);
        if c >= eps {
            return None;
        }
        let (e1, e2) = self.edge_vectors(ea, eb, x);
        let (l1, l2, dot) = (e1.length_squared(), e2.length_squared(), e1.dot(e2));
        let q = c / eps;
        let (m, dm, ddm) = ((2.0 - q) * q, 2.0 * (1.0 - q) / eps, -2.0 / (eps * eps));
        let outer = |a: Vec3, b: Vec3| Mat3::from_cols(a * b.x, a * b.y, a * b.z);
        let gc = [
            e1 * (2.0 * l2) - e2 * (2.0 * dot),
            e2 * (2.0 * l1) - e1 * (2.0 * dot),
        ];
        let h12 =
            outer(e1, e2) * 4.0 - outer(e2, e1) * 2.0 - Mat3::from_diagonal(Vec3::splat(2.0 * dot));
        let hc = [
            [
                Mat3::from_diagonal(Vec3::splat(2.0 * l2)) - outer(e2, e2) * 2.0,
                h12,
            ],
            [
                h12.transpose(),
                Mat3::from_diagonal(Vec3::splat(2.0 * l1)) - outer(e1, e1) * 2.0,
            ],
        ];
        let (sign, edge) = ([-1.0, 1.0, -1.0, 1.0], [0, 0, 1, 1]);
        let mut grad_c = [0.0; 12];
        for k in 0..4 {
            let g = gc[edge[k]] * sign[k];
            grad_c[3 * k..3 * k + 3].copy_from_slice(&[g.x, g.y, g.z]);
        }
        let mut gradient = [0.0; 12];
        let mut hessian = [[0.0; 12]; 12];
        for a in 0..12 {
            gradient[a] = dm * grad_c[a];
            for b in 0..12 {
                let (k, l) = (a / 3, b / 3);
                let block = hc[edge[k]][edge[l]] * (sign[k] * sign[l]);
                hessian[a][b] = ddm * grad_c[a] * grad_c[b] + dm * block.col(b % 3)[a % 3];
            }
        }
        Some((m, gradient, hessian))
    }

    /// Distance between the primitives of `pair` at `x`, closest point taken anew.
    pub(super) fn closest_gap(&self, pair: &SelfPair, x: &[Vec3]) -> Real {
        match *pair {
            SelfPair::VertTri(v, t, _) => {
                let tri = self.triangles[t as usize];
                let (a, b, c) = (x[tri[0] as usize], x[tri[1] as usize], x[tri[2] as usize]);
                let w = Self::tri_closest_weights(x[v as usize], a, b, c);
                (x[v as usize] - (a * w[0] + b * w[1] + c * w[2])).length()
            }
            SelfPair::EdgeEdge(ea, eb, _, _) => {
                let e1 = self.collision_edges[ea as usize];
                let e2 = self.collision_edges[eb as usize];
                let (a0, a1) = (x[e1[0] as usize], x[e1[1] as usize]);
                let (b0, b1) = (x[e2[0] as usize], x[e2[1] as usize]);
                let (s, t) = Self::seg_closest_params(a0, a1, b0, b1);
                ((a0 * (1.0 - s) + a1 * s) - (b0 * (1.0 - t) + b1 * t)).length()
            }
        }
    }

    /// Pair blocks of `pairs` at `x`, scaled by h², projected onto their positive part when
    /// `projected`.
    pub(super) fn pair_blocks(
        &self,
        x: &[Vec3],
        h: Real,
        pairs: &[SelfPair],
        projected: bool,
    ) -> Vec<PairBlock> {
        let h2 = h * h;
        pairs
            .iter()
            .filter_map(|pair| {
                let (ids, mut hessian) = self.pair_hessian(pair, x, self.pair_kappa(pair, h))?;
                if projected {
                    project_positive(&mut hessian);
                }
                for row in hessian.iter_mut() {
                    for value in row.iter_mut() {
                        *value *= h2;
                    }
                }
                Some(PairBlock { ids, hessian })
            })
            .collect()
    }
}

/// Replaces symmetric `a` by its positive part, from cyclic Jacobi rotations.
pub(super) fn project_positive(a: &mut [[Real; 12]; 12]) {
    let mut m = *a;
    let mut v = [[0.0; 12]; 12];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..60 {
        let off: Real = (0..12)
            .flat_map(|p| (p + 1..12).map(move |q| (p, q)))
            .map(|(p, q)| m[p][q] * m[p][q])
            .sum();
        let scale: Real = (0..12).map(|p| m[p][p] * m[p][p]).sum();
        if off <= 1.0e-28 * scale.max(Real::MIN_POSITIVE) {
            break;
        }
        for p in 0..12 {
            for q in p + 1..12 {
                if m[p][q] == 0.0 {
                    continue;
                }
                let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in m.iter_mut() {
                    let (mkp, mkq) = (row[p], row[q]);
                    row[p] = c * mkp - s * mkq;
                    row[q] = s * mkp + c * mkq;
                }
                for k in 0..12 {
                    let (mpk, mqk) = (m[p][k], m[q][k]);
                    m[p][k] = c * mpk - s * mqk;
                    m[q][k] = s * mpk + c * mqk;
                }
                for row in v.iter_mut() {
                    let (vkp, vkq) = (row[p], row[q]);
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    for i in 0..12 {
        for j in 0..12 {
            a[i][j] = (0..12).map(|k| v[i][k] * m[k][k].max(0.0) * v[j][k]).sum();
        }
    }
}
