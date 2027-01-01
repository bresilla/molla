//! Newton Hessian `M + J'DJ` plus elliptic cone terms, stored in dense blocks
//! over dof trees and factored by block Cholesky in minimum-degree order.

use std::collections::HashMap;

use molla_math::Real;

use super::primal::RowState;
use super::rows::{ConstraintKind, ConstraintRows};
use super::tree::TreeMass;

#[derive(Debug, Default)]
pub(crate) struct BlockHessian {
    size: Vec<usize>,
    dofs: Vec<Vec<u32>>,
    tree: Vec<u32>,
    local: Vec<u32>,
    order: Vec<u32>,
    rank: Vec<u32>,
    col_ptr: Vec<usize>,
    col_tree: Vec<u32>,
    col_val: Vec<usize>,
    diag_val: Vec<usize>,
    lookup: HashMap<(u32, u32), usize>,
    values: Vec<Real>,
    edges: Vec<(u32, u32)>,
    scratch_edges: Vec<(u32, u32)>,
    touched: Vec<u32>,
    gather: Vec<Real>,
    other: Vec<Real>,
}

fn cholesky(a: &mut [Real], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if !(d > 0.0 && d.is_finite()) {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    true
}

impl BlockHessian {
    fn trees_of_block(&mut self, mass: &TreeMass, rows: &ConstraintRows, b: usize) {
        self.touched.clear();
        for r in rows.block_rows(b) {
            for &c in rows.jacobian_row(r).0 {
                let t = mass.tree_of(c as usize) as u32;
                if !self.touched.contains(&t) {
                    self.touched.push(t);
                }
            }
        }
    }

    /// Block structure and elimination order for the trees of `mass` coupled by `rows`.
    pub fn analyze(&mut self, mass: &TreeMass, rows: &ConstraintRows) {
        let nt = mass.tree_count();
        let mut edges = std::mem::take(&mut self.scratch_edges);
        edges.clear();
        for b in 0..rows.block_count() {
            self.trees_of_block(mass, rows, b);
            for i in 0..self.touched.len() {
                for j in 0..i {
                    let (x, y) = (self.touched[i], self.touched[j]);
                    edges.push((x.min(y), x.max(y)));
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        if nt == self.size.len() && edges == self.edges && mass.nv() == self.tree.len() {
            self.scratch_edges = edges;
            return;
        }
        self.size = (0..nt).map(|t| mass.tree_dofs(t).len()).collect();
        self.dofs = (0..nt).map(|t| mass.tree_dofs(t).to_vec()).collect();
        self.tree = (0..mass.nv()).map(|k| mass.tree_of(k) as u32).collect();
        self.local = vec![0; mass.nv()];
        for d in &self.dofs {
            for (i, &k) in d.iter().enumerate() {
                self.local[k as usize] = i as u32;
            }
        }
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nt];
        for &(x, y) in &edges {
            adj[x as usize].push(y);
            adj[y as usize].push(x);
        }
        let mut done = vec![false; nt];
        self.order.clear();
        self.rank = vec![0; nt];
        let mut cols: Vec<Vec<u32>> = vec![Vec::new(); nt];
        for p in 0..nt {
            let v = (0..nt)
                .filter(|&t| !done[t])
                .min_by_key(|&t| {
                    (
                        adj[t].iter().map(|&k| self.size[k as usize]).sum::<usize>(),
                        t,
                    )
                })
                .unwrap_or(0);
            done[v] = true;
            self.order.push(v as u32);
            self.rank[v] = p as u32;
            let nbrs = std::mem::take(&mut adj[v]);
            for &a in &nbrs {
                adj[a as usize].retain(|&x| x as usize != v);
            }
            for i in 0..nbrs.len() {
                for j in 0..i {
                    let (a, c) = (nbrs[i] as usize, nbrs[j]);
                    if !adj[a].contains(&c) {
                        adj[a].push(c);
                        adj[c as usize].push(a as u32);
                    }
                }
            }
            cols[v] = nbrs;
        }
        self.col_ptr = vec![0];
        self.col_tree.clear();
        self.col_val.clear();
        self.diag_val = vec![0; nt];
        self.lookup.clear();
        let mut offset = 0;
        for t in 0..nt {
            self.diag_val[t] = offset;
            offset += self.size[t] * self.size[t];
        }
        for p in 0..nt {
            let v = self.order[p] as usize;
            let mut list = std::mem::take(&mut cols[v]);
            list.sort_unstable_by_key(|&k| self.rank[k as usize]);
            for &k in &list {
                self.col_tree.push(k);
                self.col_val.push(offset);
                self.lookup.insert((k, v as u32), offset);
                offset += self.size[k as usize] * self.size[v];
            }
            self.col_ptr.push(self.col_tree.len());
        }
        self.values = vec![0.0; offset];
        self.scratch_edges = std::mem::replace(&mut self.edges, edges);
    }

    fn add(&mut self, p: usize, q: usize, v: Real) {
        let (tp, tq) = (self.tree[p], self.tree[q]);
        let (lp, lq) = (self.local[p] as usize, self.local[q] as usize);
        if tp == tq {
            let n = self.size[tp as usize];
            self.values[self.diag_val[tp as usize] + lp * n + lq] += v;
        } else if self.rank[tp as usize] > self.rank[tq as usize] {
            let n = self.size[tq as usize];
            let base = self.lookup[&(tp, tq)];
            self.values[base + lp * n + lq] += v;
        }
    }

    /// Adds `coef * a b'` for sparse rows `a` and `b`, one block lookup per
    /// run of columns in one tree.
    fn add_outer(&mut self, coef: Real, a: (&[u32], &[Real]), b: (&[u32], &[Real])) {
        let mut i = 0;
        while i < a.0.len() {
            let tp = self.tree[a.0[i] as usize];
            let ie = i + a.0[i..]
                .iter()
                .take_while(|&&p| self.tree[p as usize] == tp)
                .count();
            let mut j = 0;
            while j < b.0.len() {
                let tq = self.tree[b.0[j] as usize];
                let je = j + b.0[j..]
                    .iter()
                    .take_while(|&&q| self.tree[q as usize] == tq)
                    .count();
                let base = if tp == tq {
                    Some(self.diag_val[tp as usize])
                } else if self.rank[tp as usize] > self.rank[tq as usize] {
                    Some(self.lookup[&(tp, tq)])
                } else {
                    None
                };
                if let Some(base) = base {
                    let n = self.size[tq as usize];
                    for (&p, &jp) in a.0[i..ie].iter().zip(&a.1[i..ie]) {
                        let row = base + self.local[p as usize] as usize * n;
                        let s = coef * jp;
                        for (&q, &jq) in b.0[j..je].iter().zip(&b.1[j..je]) {
                            self.values[row + self.local[q as usize] as usize] += s * jq;
                        }
                    }
                }
                j = je;
            }
            i = ie;
        }
    }

    /// Fill with `M` plus the Hessian of the active constraint cost.
    pub fn assemble(
        &mut self,
        mass: &TreeMass,
        rows: &ConstraintRows,
        state: &[RowState],
        cone_h: &[[Real; 36]],
    ) {
        self.values.fill(0.0);
        for k in 0..mass.nv() {
            for (&c, &v) in mass.row_cols(k).iter().zip(mass.row(k)) {
                let c = c as usize;
                self.add(k, c, v);
                if c != k {
                    self.add(c, k, v);
                }
            }
        }
        for (b, blk) in rows.blocks.iter().enumerate() {
            if matches!(
                blk.kind,
                ConstraintKind::ContactElliptic | ConstraintKind::Disk
            ) {
                if state[blk.row] == RowState::Satisfied {
                    continue;
                }
                let h = &cone_h[b];
                for r in 0..blk.dim {
                    for c in 0..blk.dim {
                        let coef = h[r * blk.dim + c];
                        if coef != 0.0 {
                            let (ri, ci) = (blk.row + r, blk.row + c);
                            self.add_outer(coef, rows.jacobian_row(ri), rows.jacobian_row(ci));
                        }
                    }
                }
                continue;
            }
            for i in blk.row..blk.row + blk.len {
                if state[i] == RowState::Quadratic {
                    let row = rows.jacobian_row(i);
                    self.add_outer(rows.d[i], row, row);
                }
            }
        }
    }

    /// Factor in place; `false` when a pivot is not positive.
    pub fn factor(&mut self) -> bool {
        let mut l = std::mem::take(&mut self.gather);
        let mut ok = true;
        for p in 0..self.order.len() {
            let v = self.order[p] as usize;
            let n = self.size[v];
            let dv = self.diag_val[v];
            if !cholesky(&mut self.values[dv..dv + n * n], n) {
                ok = false;
                break;
            }
            l.clear();
            l.extend_from_slice(&self.values[dv..dv + n * n]);
            for c in self.col_ptr[p]..self.col_ptr[p + 1] {
                let m = self.size[self.col_tree[c] as usize];
                let off = self.col_val[c];
                for r in 0..m {
                    let row = &mut self.values[off + r * n..off + (r + 1) * n];
                    for j in 0..n {
                        let mut s = row[j];
                        for i in 0..j {
                            s -= row[i] * l[j * n + i];
                        }
                        row[j] = s / l[j * n + j];
                    }
                }
            }
            self.schur(p, n);
        }
        self.gather = l;
        ok
    }

    fn schur(&mut self, p: usize, n: usize) {
        for a in self.col_ptr[p]..self.col_ptr[p + 1] {
            let ka = self.col_tree[a] as usize;
            let ma = self.size[ka];
            let oa = self.col_val[a];
            for b in a..self.col_ptr[p + 1] {
                let kb = self.col_tree[b] as usize;
                let mb = self.size[kb];
                let ob = self.col_val[b];
                let target = if a == b {
                    self.diag_val[ka]
                } else {
                    self.lookup[&(kb as u32, ka as u32)]
                };
                for r in 0..mb {
                    for c in 0..ma {
                        let mut s = 0.0;
                        for i in 0..n {
                            s += self.values[ob + r * n + i] * self.values[oa + c * n + i];
                        }
                        self.values[target + r * ma + c] -= s;
                    }
                }
            }
        }
    }

    /// `x <- H^{-1} x` with the last factorization.
    pub fn solve(&mut self, x: &mut [Real]) {
        let mut y = std::mem::take(&mut self.gather);
        let mut z = std::mem::take(&mut self.other);
        for p in 0..self.order.len() {
            let v = self.order[p] as usize;
            let n = self.size[v];
            let dv = self.diag_val[v];
            y.clear();
            y.extend(self.dofs[v].iter().map(|&k| x[k as usize]));
            for j in 0..n {
                let mut s = y[j];
                for i in 0..j {
                    s -= self.values[dv + j * n + i] * y[i];
                }
                y[j] = s / self.values[dv + j * n + j];
            }
            for (i, &k) in self.dofs[v].iter().enumerate() {
                x[k as usize] = y[i];
            }
            for c in self.col_ptr[p]..self.col_ptr[p + 1] {
                let kt = self.col_tree[c] as usize;
                let off = self.col_val[c];
                for (r, &k) in self.dofs[kt].iter().enumerate() {
                    let row = &self.values[off + r * n..off + (r + 1) * n];
                    x[k as usize] -= row.iter().zip(&y).map(|(a, b)| a * b).sum::<Real>();
                }
            }
        }
        for p in (0..self.order.len()).rev() {
            let v = self.order[p] as usize;
            let n = self.size[v];
            let dv = self.diag_val[v];
            z.clear();
            z.extend(self.dofs[v].iter().map(|&k| x[k as usize]));
            for c in self.col_ptr[p]..self.col_ptr[p + 1] {
                let kt = self.col_tree[c] as usize;
                let off = self.col_val[c];
                for (r, &k) in self.dofs[kt].iter().enumerate() {
                    let xk = x[k as usize];
                    for i in 0..n {
                        z[i] -= self.values[off + r * n + i] * xk;
                    }
                }
            }
            for j in (0..n).rev() {
                let mut s = z[j];
                for i in j + 1..n {
                    s -= self.values[dv + i * n + j] * z[i];
                }
                z[j] = s / self.values[dv + j * n + j];
            }
            for (i, &k) in self.dofs[v].iter().enumerate() {
                x[k as usize] = z[i];
            }
        }
        self.gather = y;
        self.other = z;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convex_constraints::FrictionCone;
    use crate::convex_constraints::tree::TreeWork;
    use molla_sim::{SolImp, SolRef};

    #[test]
    fn block_solve_matches_dense_hessian() {
        let parent = [-1, 0, 1, -1, 3, -1, 5, 6, -1];
        let nv = parent.len();
        let mut mass = TreeMass::new(&parent).unwrap();
        for k in 0..nv {
            mass.add(k, k, 3.0 + k as Real * 0.5);
            let mut a = parent[k];
            while a >= 0 {
                mass.add(k, a as usize, 0.2);
                a = parent[a as usize];
            }
        }
        mass.factor().unwrap();
        let mut rows = ConstraintRows::new(nv, FrictionCone::Pyramidal);
        let couplings: [&[(usize, Real)]; 4] = [
            &[(2, 1.0), (4, -0.5)],
            &[(1, 0.3), (7, 1.0), (8, 0.4)],
            &[(4, 1.0), (6, 0.7)],
            &[(0, 1.0), (8, -1.0)],
        ];
        for row in couplings {
            rows.add_limit(
                row,
                -0.01,
                0.0,
                0.0,
                SolRef::default(),
                SolImp::default(),
                0,
            )
            .unwrap();
        }
        rows.prepare(&mass, &vec![0.0; nv], 0.01, 1.0, &mut TreeWork::default())
            .unwrap();
        let state = vec![RowState::Quadratic; rows.nefc()];
        let mut h = BlockHessian::default();
        h.analyze(&mass, &rows);
        h.assemble(&mass, &rows, &state, &[]);
        assert!(h.factor());
        let mut dense = vec![vec![0.0; nv]; nv];
        for k in 0..nv {
            for (&c, &v) in mass.row_cols(k).iter().zip(mass.row(k)) {
                dense[k][c as usize] = v;
                dense[c as usize][k] = v;
            }
        }
        for i in 0..rows.nefc() {
            let (idx, val) = rows.jacobian_row(i);
            for (&p, &jp) in idx.iter().zip(val) {
                for (&q, &jq) in idx.iter().zip(val) {
                    dense[p as usize][q as usize] += rows.d[i] * jp * jq;
                }
            }
        }
        let b: Vec<Real> = (0..nv).map(|k| (k as Real * 0.7).cos()).collect();
        let mut x = b.clone();
        h.solve(&mut x);
        for k in 0..nv {
            let row: Real = (0..nv).map(|j| dense[k][j] * x[j]).sum();
            assert!((row - b[k]).abs() < 1e-9, "row {k}: {row} vs {}", b[k]);
        }
    }
}
