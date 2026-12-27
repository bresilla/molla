//! Hessian of one Newton iterate, assembled into 3x3 blocks.
//!
//! The elastic, bending, volume, inertia and air terms fill the same places in every solve of one
//! mesh; [`HessianLayout`] keeps those places. Contact and friction add rows of their own.

use super::*;

/// Places of the mesh terms' blocks in compressed rows, and the place of every block in the order
/// the terms pass them on.
#[derive(Clone, Debug, Default)]
pub(super) struct HessianLayout {
    starts: Vec<usize>,
    columns: Vec<u32>,
    /// Row, column and index into the blocks of every part.
    parts: Vec<(u32, u32, u32)>,
}

impl HessianLayout {
    /// The layout of `parts` given as (row, column) over `rows` rows, columns in the order of
    /// their first part.
    fn new(rows: usize, parts: &[(u32, u32)]) -> Self {
        let mut columns: Vec<Vec<u32>> = vec![Vec::new(); rows];
        let places: Vec<usize> = parts
            .iter()
            .map(|&(r, c)| {
                let row = &mut columns[r as usize];
                row.iter()
                    .position(|column| *column == c)
                    .unwrap_or_else(|| {
                        row.push(c);
                        row.len() - 1
                    })
            })
            .collect();
        let mut starts = vec![0];
        for row in &columns {
            starts.push(starts[starts.len() - 1] + row.len());
        }
        let parts = parts
            .iter()
            .zip(places)
            .map(|(&(r, c), place)| (r, c, (starts[r as usize] + place) as u32))
            .collect();
        Self {
            starts,
            columns: columns.concat(),
            parts,
        }
    }
}

/// Sparse square matrix of 3x3 blocks: the mesh terms in the rows of a layout, and the rows that
/// contact and friction touch.
pub(super) struct BlockMatrix<'a> {
    layout: &'a HessianLayout,
    blocks: Vec<Mat3>,
    contact: Vec<(u32, Vec<(u32, Mat3)>)>,
}

impl BlockMatrix<'_> {
    /// `y = A v`.
    pub(super) fn mul(&self, v: &[Vec3], y: &mut [Vec3]) {
        for (y, range) in y.iter_mut().zip(self.layout.starts.windows(2)) {
            let range = range[0]..range[1];
            *y = self.layout.columns[range.clone()]
                .iter()
                .zip(&self.blocks[range])
                .fold(Vec3::ZERO, |sum, (&c, block)| sum + *block * v[c as usize]);
        }
        for (r, row) in &self.contact {
            let y = &mut y[*r as usize];
            *y = row
                .iter()
                .fold(*y, |sum, (c, block)| sum + *block * v[*c as usize]);
        }
    }
}

/// `a bᵀ`.
pub(super) fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

impl BarrierShell {
    /// The Hessian of `op` at `x`, where the row of a pinned vertex holds its mass alone, and the
    /// 3x3 diagonal blocks of the Hessian of `pre`, one per vertex, without the masses of
    /// affine-body proxies. `layout` is renewed when the mesh terms do not fit it.
    pub(super) fn hessian<'a>(
        &self,
        x: &[Vec3],
        h: Real,
        op: &Linearization,
        pre: &Linearization,
        layout: &'a mut HessianLayout,
    ) -> (BlockMatrix<'a>, Vec<Mat3>) {
        let mut diagonal = vec![Mat3::ZERO; x.len()];
        let diagonal_only = |r: u32, c: u32| r == c;
        self.visit_projected(x, h, pre, diagonal_only, |r, _, block| {
            diagonal[r as usize] += block;
        });
        self.visit_contact(x, h, pre, diagonal_only, |r, _, block| {
            diagonal[r as usize] += block;
        });
        let (blocks, shared) = match self.fill(x, h, op, layout) {
            Some(filled) => filled,
            None => {
                let mut parts = Vec::new();
                for i in (0..x.len()).filter(|&i| self.pinned[i]) {
                    parts.push((i as u32, i as u32));
                }
                let free = |r: u32, _| !self.pinned[r as usize];
                self.visit_shared(x, h, free, |r, c, _| parts.push((r, c)));
                self.visit_projected(x, h, op, free, |r, c, _| parts.push((r, c)));
                *layout = HessianLayout::new(x.len(), &parts);
                self.fill(x, h, op, layout)
                    .expect("a layout fits the terms it is made from")
            }
        };
        for (d, shared) in diagonal.iter_mut().zip(shared) {
            *d += shared;
        }
        let mut contact: Vec<(u32, Vec<(u32, Mat3)>)> = Vec::new();
        let mut rows = vec![usize::MAX; x.len()];
        let free = |r: u32, _| !self.pinned[r as usize];
        self.visit_contact(x, h, op, free, |r, c, block| {
            let at = &mut rows[r as usize];
            if *at == usize::MAX {
                *at = contact.len();
                contact.push((r, Vec::new()));
            }
            let row = &mut contact[*at].1;
            match row.iter_mut().find(|(column, _)| *column == c) {
                Some((_, sum)) => *sum += block,
                None => row.push((c, block)),
            }
        });
        let matrix = BlockMatrix {
            layout,
            blocks,
            contact,
        };
        (matrix, diagonal)
    }

    /// The blocks of the mesh terms in the places of `layout` and the diagonal blocks of the
    /// shared terms alone, or `None` when the terms do not fit the layout.
    fn fill(
        &self,
        x: &[Vec3],
        h: Real,
        op: &Linearization,
        layout: &HessianLayout,
    ) -> Option<(Vec<Mat3>, Vec<Mat3>)> {
        let mut blocks = vec![Mat3::ZERO; layout.columns.len()];
        let mut parts = layout.parts.iter();
        let mut fits = true;
        let mut put = |r: u32, c: u32, block: Mat3| match parts.next() {
            Some(&(row, column, place)) if (row, column) == (r, c) => {
                blocks[place as usize] += block;
            }
            _ => fits = false,
        };
        for i in (0..x.len()).filter(|&i| self.pinned[i]) {
            put(i as u32, i as u32, Mat3::IDENTITY * self.masses[i]);
        }
        let mut shared = vec![Mat3::ZERO; x.len()];
        let wanted = |r: u32, c: u32| r == c || !self.pinned[r as usize];
        self.visit_shared(x, h, wanted, |r, c, block| {
            if r == c {
                shared[r as usize] += block;
            }
            if !self.pinned[r as usize] {
                put(r, c, block);
            }
        });
        let free = |r: u32, _| !self.pinned[r as usize];
        self.visit_projected(x, h, op, free, &mut put);
        fits &= parts.next().is_none() && layout.starts.len() == x.len() + 1;
        fits.then_some((blocks, shared))
    }

    /// Passes the blocks of the terms no projection changes to `add` as (row, column, block),
    /// those that `wanted` accepts by row and column: inertia, volume springs, bending and air. A
    /// block may come in several parts, in the same order for the same mesh.
    fn visit_shared(
        &self,
        x: &[Vec3],
        h: Real,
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
        // The positive part of a volume spring: k g gᵀ, without its geometric part.
        for t in &self.tets {
            let g = Self::tet_volume_grads(x, t.ids);
            for (r, gr) in t.ids.iter().zip(&g) {
                for (c, gc) in t.ids.iter().zip(&g) {
                    give(*r, *c, &|| outer(*gr, *gc) * (h2 * t.kv));
                }
            }
        }
        self.visit_hinges(x, h2, &mut give);
        self.visit_air(x, h, &mut give);
    }

    /// As [`Self::visit_shared`] for the terms whose blocks differ between a projected and an
    /// unprojected `lin`: springs and elastic elements.
    fn visit_projected(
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
    }

    /// As [`Self::visit_shared`] for contact with obstacles and between parts of the surface, and
    /// for the lagged friction of both.
    fn visit_contact(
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
