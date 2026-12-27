//! Hessian of one Newton iterate, assembled into 3x3 blocks.
//!
//! Every term of the incremental potential passes its blocks to one visitor. The conjugate
//! gradients multiply by the assembled rows, and the preconditioner takes the diagonal only.

use super::*;

/// Sparse square matrix of 3x3 blocks in compressed rows.
pub(super) struct BlockMatrix {
    starts: Vec<usize>,
    columns: Vec<u32>,
    blocks: Vec<Mat3>,
}

impl BlockMatrix {
    fn from_rows(rows: &[Vec<(u32, Mat3)>]) -> Self {
        let count = rows.iter().map(Vec::len).sum();
        let mut matrix = Self {
            starts: Vec::with_capacity(rows.len() + 1),
            columns: Vec::with_capacity(count),
            blocks: Vec::with_capacity(count),
        };
        matrix.starts.push(0);
        for row in rows {
            for &(column, block) in row {
                matrix.columns.push(column);
                matrix.blocks.push(block);
            }
            matrix.starts.push(matrix.columns.len());
        }
        matrix
    }

    /// `y = A v`.
    pub(super) fn mul(&self, v: &[Vec3], y: &mut [Vec3]) {
        for (y, range) in y.iter_mut().zip(self.starts.windows(2)) {
            let range = range[0]..range[1];
            *y = self.columns[range.clone()]
                .iter()
                .zip(&self.blocks[range])
                .fold(Vec3::ZERO, |sum, (&c, block)| sum + *block * v[c as usize]);
        }
    }
}

/// `a bᵀ`.
pub(super) fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

impl BarrierShell {
    /// The Hessian at `x`; the row of a pinned vertex holds its mass alone.
    pub(super) fn hessian(&self, x: &[Vec3], h: Real, lin: &Linearization) -> BlockMatrix {
        let mut rows: Vec<Vec<(u32, Mat3)>> = vec![Vec::new(); x.len()];
        for (i, row) in rows.iter_mut().enumerate() {
            if self.pinned[i] {
                row.push((i as u32, Mat3::IDENTITY * self.masses[i]));
            }
        }
        let wanted = |r: u32, _| !self.pinned[r as usize];
        self.visit_hessian(x, h, lin, wanted, |r, c, block| {
            let row = &mut rows[r as usize];
            match row.iter_mut().find(|(column, _)| *column == c) {
                Some((_, sum)) => *sum += block,
                None => row.push((c, block)),
            }
        });
        BlockMatrix::from_rows(&rows)
    }

    /// 3x3 diagonal blocks of the Hessian at `x`, one per vertex, without the masses of
    /// affine-body proxies.
    pub(super) fn vertex_blocks(&self, x: &[Vec3], h: Real, lin: &Linearization) -> Vec<Mat3> {
        let mut d = vec![Mat3::ZERO; x.len()];
        self.visit_hessian(
            x,
            h,
            lin,
            |r, c| r == c,
            |r, _, block| d[r as usize] += block,
        );
        d
    }

    /// Passes the blocks of every Hessian term at `x` as (row, column, block) to `add`, those
    /// that `wanted` accepts by row and column. A block may come in several parts.
    fn visit_hessian(
        &self,
        x: &[Vec3],
        h: Real,
        lin: &Linearization,
        wanted: impl Fn(u32, u32) -> bool,
        mut add: impl FnMut(u32, u32, Mat3),
    ) {
        let mut give = |r: u32, c: u32, block: &dyn Fn() -> Mat3| {
            if wanted(r, c) {
                add(r, c, block());
            }
        };
        let h2 = h * h;
        for i in 0..x.len() {
            if self.proxy_of[i].is_none() {
                give(i as u32, i as u32, &|| Mat3::IDENTITY * self.masses[i]);
            }
        }
        for s in &self.springs {
            let block = self.spring_block(s, x, lin.projected) * h2;
            for (r, c, sign) in [
                (s.a, s.a, 1.0),
                (s.b, s.b, 1.0),
                (s.a, s.b, -1.0),
                (s.b, s.a, -1.0),
            ] {
                give(r, c, &|| block * sign);
            }
        }
        // The positive part of a volume spring: k g gᵀ, without its geometric part.
        for t in &self.tets {
            let g = Self::tet_volume_grads(x, t.ids);
            for (r, gr) in t.ids.iter().zip(&g) {
                for (c, gc) in t.ids.iter().zip(&g) {
                    give(*r, *c, &|| outer(*gr, *gc) * (h2 * t.kv));
                }
            }
        }
        for (element, response) in self.elastic_elements.iter().zip(&lin.tangents) {
            let weights = element.shape_gradients();
            let ids = element.vertices();
            for (j, &c) in ids.iter().enumerate() {
                if self.pinned[c as usize] {
                    continue;
                }
                let stress = [Vec3::X, Vec3::Y, Vec3::Z]
                    .map(|axis| response.hessian_mul(outer(axis, weights[j])) * h2);
                for (i, &r) in ids.iter().enumerate() {
                    give(r, c, &|| {
                        let [a, b, c] = stress.map(|s| s * weights[i]);
                        Mat3::from_cols(a, b, c)
                    });
                }
            }
        }
        self.visit_hinges(x, h2, &mut give);
        self.visit_air(x, h, &mut give);
        // The positive part of a vertex-obstacle barrier: b″ ∇d ∇dᵀ.
        for (i, xi) in x.iter().enumerate().filter(|(i, _)| !self.pinned[*i]) {
            let kappa = self.barrier_kappa(i, h);
            for ob in &self.obstacles {
                let (dist, grad_d) = ob.distance(*xi);
                let (_, _, ddb) = self.barrier(dist, kappa);
                if ddb > 0.0 {
                    give(i as u32, i as u32, &|| outer(grad_d, grad_d) * (h2 * ddb));
                }
            }
        }
        for pair in &lin.pairs {
            for (i, &r) in pair.ids.iter().enumerate() {
                for (j, &c) in pair.ids.iter().enumerate() {
                    give(r, c, &|| pair.block(i, j));
                }
            }
        }
        for fc in &self.lagged_friction {
            let u = x[fc.vertex as usize] - fc.anchor;
            let block = self.slip_block(fc.lambda, fc.n, u - fc.n * fc.n.dot(u), h);
            give(fc.vertex, fc.vertex, &|| block);
        }
        for pf in &self.lagged_pair_friction {
            let block = self.slip_block(pf.lambda, pf.n, self.pair_slip(pf, x), h);
            for (r, wr) in pf.stencil {
                for (c, wc) in pf.stencil {
                    give(r, c, &|| block * (wr * wc));
                }
            }
        }
    }

    /// Second derivative of a spring's energy by the difference of its ends:
    /// `k [t (I − d̂d̂ᵀ) + d̂d̂ᵀ]` with `t = 1 − rest/len`, clamped at 0 when `projected`, plus the
    /// convex part `b″/rest² d̂d̂ᵀ` of its strain barrier.
    fn spring_block(&self, s: &BarrierSpring, x: &[Vec3], projected: bool) -> Mat3 {
        let span = x[s.b as usize] - x[s.a as usize];
        let len = span.length().max(1.0e-12);
        let along = outer(span / len, span / len);
        let mut t = 1.0 - s.rest / len;
        if projected {
            t = t.max(0.0);
        }
        let mut block = (Mat3::IDENTITY - along) * (s.k * t) + along * s.k;
        if self.params.strain_limit.is_some() {
            let (_, _, ddb) = self.strain_barrier_terms(s, len / s.rest);
            if ddb > 0.0 {
                block += along * (ddb / (s.rest * s.rest));
            }
        }
        block
    }

    /// Second derivative of the lagged friction by the slip `ut` on the plane of normal `n`:
    /// `g′ ûûᵀ + (g/s)(T − ûûᵀ)`, and its limit `μ_s λ/e T` without slip.
    fn slip_block(&self, lambda: Real, n: Vec3, ut: Vec3, h: Real) -> Mat3 {
        let ew = self.params.friction_epsv * h;
        let plane = Mat3::IDENTITY - outer(n, n);
        let s = ut.length();
        if s > 1.0e-15 {
            let (g, gp) = self.friction_g(lambda, s, ew);
            let along = outer(ut / s, ut / s);
            along * gp + (plane - along) * (g / s)
        } else {
            plane * (self.params.friction_mu_s_scale.max(1.0) * lambda / ew)
        }
    }
}
