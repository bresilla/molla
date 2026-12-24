//! Joint-space matrices with kinematic-tree sparsity and their `L'DL` factor.

use molla_core::{Error, Result};
use molla_math::Real;

/// Symmetric joint-space matrix whose entries couple a dof only with its
/// ancestors in the dof tree.
///
/// Row `k` stores `M(k, root) .. M(k, parent(k)), M(k, k)`. Parents must have
/// smaller indices than their children. The factor `M = L' D L` keeps the same
/// sparsity, so factoring and solving cost is linear in the stored entries.
#[derive(Clone, Debug, Default)]
pub struct TreeMass {
    parent: Vec<i32>,
    depth: Vec<usize>,
    adr: Vec<usize>,
    cols: Vec<u32>,
    m: Vec<Real>,
    ld: Vec<Real>,
    tree: Vec<u32>,
    tree_dofs: Vec<Vec<u32>>,
}

/// Scratch space for sparse solves against a [`TreeMass`].
#[derive(Clone, Debug, Default)]
pub struct TreeWork {
    x: Vec<Real>,
    mark: Vec<bool>,
    list: Vec<u32>,
    trees: Vec<u32>,
}

impl TreeWork {
    fn fit(&mut self, nv: usize) {
        if self.x.len() != nv {
            self.x = vec![0.0; nv];
            self.mark = vec![false; nv];
        }
    }
}

impl TreeMass {
    /// Empty matrix over dofs whose tree parents are `parent` (`-1` = root).
    pub fn new(parent: &[i32]) -> Result<Self> {
        let nv = parent.len();
        let mut depth = vec![0usize; nv];
        let mut adr = vec![0usize; nv + 1];
        let mut tree = vec![0u32; nv];
        let mut tree_dofs: Vec<Vec<u32>> = Vec::new();
        for k in 0..nv {
            let p = parent[k];
            if p >= k as i32 || p < -1 {
                return Err(Error::Solver(format!(
                    "dof {k} has tree parent {p}; parents must precede their children"
                )));
            }
            if p < 0 {
                tree[k] = tree_dofs.len() as u32;
                tree_dofs.push(vec![k as u32]);
            } else {
                let p = p as usize;
                depth[k] = depth[p] + 1;
                tree[k] = tree[p];
                tree_dofs[tree[k] as usize].push(k as u32);
            }
            adr[k + 1] = adr[k] + depth[k] + 1;
        }
        let mut cols = vec![0u32; adr[nv]];
        for k in 0..nv {
            let mut a = k as i32;
            for slot in (adr[k]..=adr[k] + depth[k]).rev() {
                cols[slot] = a as u32;
                a = parent[a as usize];
            }
        }
        let nnz = adr[nv];
        Ok(Self {
            parent: parent.to_vec(),
            depth,
            adr,
            cols,
            m: vec![0.0; nnz],
            ld: vec![0.0; nnz],
            tree,
            tree_dofs,
        })
    }

    #[must_use]
    pub fn nv(&self) -> usize {
        self.parent.len()
    }

    #[must_use]
    pub fn parent(&self) -> &[i32] {
        &self.parent
    }

    /// Tree index of every dof.
    #[must_use]
    pub fn tree_of(&self, dof: usize) -> usize {
        self.tree[dof] as usize
    }

    /// Dofs of one tree, ascending.
    #[must_use]
    pub fn tree_dofs(&self, tree: usize) -> &[u32] {
        &self.tree_dofs[tree]
    }

    #[must_use]
    pub fn tree_count(&self) -> usize {
        self.tree_dofs.len()
    }

    /// Stored columns of row `k`: its ancestors, root first, then `k`.
    #[must_use]
    pub fn row_cols(&self, k: usize) -> &[u32] {
        &self.cols[self.adr[k]..=self.adr[k] + self.depth[k]]
    }

    /// Stored values of row `k`, aligned with [`Self::row_cols`].
    #[must_use]
    pub fn row(&self, k: usize) -> &[Real] {
        &self.m[self.adr[k]..=self.adr[k] + self.depth[k]]
    }

    pub fn clear(&mut self) {
        self.m.fill(0.0);
    }

    fn slot(&self, i: usize, j: usize) -> usize {
        let (r, c) = if i >= j { (i, j) } else { (j, i) };
        let slot = self.adr[r] + self.depth[c];
        assert!(
            self.depth[c] <= self.depth[r] && self.cols[slot] as usize == c,
            "dofs {i} and {j} are not related in the dof tree"
        );
        slot
    }

    /// Add `value` to `M(i, j)` (and `M(j, i)`); one dof must be an ancestor of the other.
    pub fn add(&mut self, i: usize, j: usize, value: Real) {
        let slot = self.slot(i, j);
        self.m[slot] += value;
    }

    #[must_use]
    pub fn get(&self, i: usize, j: usize) -> Real {
        self.m[self.slot(i, j)]
    }

    #[must_use]
    pub fn diagonal(&self, k: usize) -> Real {
        self.m[self.adr[k] + self.depth[k]]
    }

    /// Mean of the diagonal.
    #[must_use]
    pub fn mean_diagonal(&self) -> Real {
        let nv = self.nv();
        if nv == 0 {
            return 1.0;
        }
        (0..nv).map(|k| self.diagonal(k)).sum::<Real>() / nv as Real
    }

    /// Factor `M = L' D L` in place of a copy of the stored matrix.
    pub fn factor(&mut self) -> Result<()> {
        self.ld.clone_from(&self.m);
        for k in (0..self.nv()).rev() {
            let a = self.adr[k];
            let dk = self.depth[k];
            let pivot = self.ld[a + dk];
            if !(pivot > 0.0 && pivot.is_finite()) {
                return Err(Error::Solver(format!(
                    "joint-space inertia is not positive definite at dof {k} (pivot {pivot})"
                )));
            }
            for t in (0..dk).rev() {
                let i = self.cols[a + t] as usize;
                let lki = self.ld[a + t] / pivot;
                let ai = self.adr[i];
                for s in 0..=t {
                    self.ld[ai + s] -= lki * self.ld[a + s];
                }
                self.ld[a + t] = lki;
            }
        }
        Ok(())
    }

    fn factor_diagonal(&self, k: usize) -> Real {
        self.ld[self.adr[k] + self.depth[k]]
    }

    /// `x <- M^{-1} x` using the last factorization.
    pub fn solve(&self, x: &mut [Real]) {
        let nv = self.nv();
        for k in (0..nv).rev() {
            let xk = x[k];
            if xk != 0.0 {
                let a = self.adr[k];
                for t in 0..self.depth[k] {
                    x[self.cols[a + t] as usize] -= self.ld[a + t] * xk;
                }
            }
        }
        for (k, xk) in x.iter_mut().enumerate().take(nv) {
            *xk /= self.factor_diagonal(k);
        }
        for k in 0..nv {
            let a = self.adr[k];
            let mut s = 0.0;
            for t in 0..self.depth[k] {
                s += self.ld[a + t] * x[self.cols[a + t] as usize];
            }
            x[k] -= s;
        }
    }

    /// `out = M x`.
    pub fn mul(&self, x: &[Real], out: &mut [Real]) {
        out.fill(0.0);
        for k in 0..self.nv() {
            let a = self.adr[k];
            let d = self.depth[k];
            out[k] += self.m[a + d] * x[k];
            for t in 0..d {
                let i = self.cols[a + t] as usize;
                out[k] += self.m[a + t] * x[i];
                out[i] += self.m[a + t] * x[k];
            }
        }
    }

    fn backward_sparse(&self, idx: &[u32], val: &[Real], w: &mut TreeWork) {
        w.fit(self.nv());
        w.list.clear();
        for (&i, &v) in idx.iter().zip(val) {
            let mut a = i as i32;
            while a >= 0 && !w.mark[a as usize] {
                w.mark[a as usize] = true;
                w.list.push(a as u32);
                a = self.parent[a as usize];
            }
            w.x[i as usize] += v;
        }
        w.list.sort_unstable_by(|a, b| b.cmp(a));
        for &k in &w.list {
            let k = k as usize;
            let xk = w.x[k];
            if xk != 0.0 {
                let a = self.adr[k];
                for t in 0..self.depth[k] {
                    w.x[self.cols[a + t] as usize] -= self.ld[a + t] * xk;
                }
            }
        }
    }

    /// `j M^{-1} j'` for one sparse row `j`.
    pub fn inv_quadratic(&self, idx: &[u32], val: &[Real], w: &mut TreeWork) -> Real {
        self.backward_sparse(idx, val, w);
        let mut s = 0.0;
        for &k in &w.list {
            let k = k as usize;
            s += w.x[k] * w.x[k] / self.factor_diagonal(k);
            w.x[k] = 0.0;
            w.mark[k] = false;
        }
        s
    }

    /// `M^{-1} j'` for one sparse row `j`, written as sparse `(dof, value)` pairs.
    pub fn inv_apply_sparse(
        &self,
        idx: &[u32],
        val: &[Real],
        w: &mut TreeWork,
        out_idx: &mut Vec<u32>,
        out_val: &mut Vec<Real>,
    ) {
        out_idx.clear();
        out_val.clear();
        self.backward_sparse(idx, val, w);
        w.trees.clear();
        for &k in &w.list {
            let k = k as usize;
            w.x[k] /= self.factor_diagonal(k);
            w.mark[k] = false;
            let tree = self.tree[k];
            if !w.trees.contains(&tree) {
                w.trees.push(tree);
            }
        }
        w.trees.sort_unstable();
        for &tree in &w.trees {
            for &k in &self.tree_dofs[tree as usize] {
                let k = k as usize;
                let a = self.adr[k];
                let mut s = 0.0;
                for t in 0..self.depth[k] {
                    s += self.ld[a + t] * w.x[self.cols[a + t] as usize];
                }
                w.x[k] -= s;
            }
            for &k in &self.tree_dofs[tree as usize] {
                let k = k as usize;
                if w.x[k] != 0.0 {
                    out_idx.push(k as u32);
                    out_val.push(w.x[k]);
                }
                w.x[k] = 0.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn branched() -> TreeMass {
        let parent = [-1, 0, 1, 1, -1, 4, 0];
        let mut m = TreeMass::new(&parent).unwrap();
        let nv = parent.len();
        for k in 0..nv {
            m.add(k, k, 4.0 + k as Real);
            let mut a = parent[k];
            let mut s = 0.3;
            while a >= 0 {
                m.add(k, a as usize, s);
                s *= -0.7;
                a = parent[a as usize];
            }
        }
        m
    }

    fn dense(m: &TreeMass) -> Vec<Vec<Real>> {
        let nv = m.nv();
        let mut out = vec![vec![0.0; nv]; nv];
        for k in 0..nv {
            for (&c, &v) in m.row_cols(k).iter().zip(m.row(k)) {
                out[k][c as usize] = v;
                out[c as usize][k] = v;
            }
        }
        out
    }

    #[test]
    fn solve_inverts_mul() {
        let mut m = branched();
        m.factor().unwrap();
        let b: Vec<Real> = (0..m.nv())
            .map(|k| (k as Real * 0.37).sin() + 0.2)
            .collect();
        let mut x = b.clone();
        m.solve(&mut x);
        let mut back = vec![0.0; m.nv()];
        m.mul(&x, &mut back);
        for (a, b) in back.iter().zip(&b) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
        let d = dense(&m);
        for k in 0..m.nv() {
            let row: Real = (0..m.nv()).map(|j| d[k][j] * x[j]).sum();
            assert!((row - b[k]).abs() < 1e-12);
        }
    }

    #[test]
    fn sparse_inverse_matches_dense_solve() {
        let mut m = branched();
        m.factor().unwrap();
        let idx = [2u32, 5];
        let val = [1.5, -0.25];
        let mut w = TreeWork::default();
        let mut dense_rhs = vec![0.0; m.nv()];
        dense_rhs[2] = 1.5;
        dense_rhs[5] = -0.25;
        let mut x = dense_rhs.clone();
        m.solve(&mut x);
        let quad: Real = dense_rhs.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((m.inv_quadratic(&idx, &val, &mut w) - quad).abs() < 1e-12);
        let (mut oi, mut ov) = (Vec::new(), Vec::new());
        m.inv_apply_sparse(&idx, &val, &mut w, &mut oi, &mut ov);
        let mut got = vec![0.0; m.nv()];
        for (&i, &v) in oi.iter().zip(&ov) {
            got[i as usize] = v;
        }
        for (a, b) in got.iter().zip(&x) {
            assert!((a - b).abs() < 1e-12);
        }
        assert!(w.x.iter().all(|v| *v == 0.0) && w.mark.iter().all(|m| !m));
    }

    #[test]
    fn rejects_children_before_parents() {
        assert!(TreeMass::new(&[1, -1]).is_err());
    }
}
