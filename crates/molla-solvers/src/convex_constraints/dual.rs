//! Projected Gauss-Seidel on the dual problem and the noslip post-solve.

use molla_math::Real;

use super::ConvexSolverConfig;
use super::primal::{ConvexSolveStats, Problem, Scratch, jac_mul};
use super::rows::{ConstraintKind, MINVAL};
use super::tree::TreeWork;

/// `M^{-1} J_i'` per row and the dense `J_b M^{-1} J_b'` of every block.
struct Dual {
    mi_ptr: Vec<usize>,
    mi_idx: Vec<u32>,
    mi_val: Vec<Real>,
    a_ptr: Vec<usize>,
    a: Vec<Real>,
}

impl Dual {
    fn build(p: &Problem<'_>) -> Self {
        let rows = p.rows;
        let nv = p.mass.nv();
        let mut work = TreeWork::default();
        let mut mi_ptr = vec![0];
        let mut mi_idx = Vec::new();
        let mut mi_val = Vec::new();
        let (mut ti, mut tv) = (Vec::new(), Vec::new());
        for i in 0..rows.nefc() {
            let (idx, val) = rows.jacobian_row(i);
            p.mass
                .inv_apply_sparse(idx, val, &mut work, &mut ti, &mut tv);
            mi_idx.extend_from_slice(&ti);
            mi_val.extend_from_slice(&tv);
            mi_ptr.push(mi_idx.len());
        }
        let mut dense = vec![0.0; nv];
        let mut a_ptr = vec![0];
        let mut a = Vec::new();
        for blk in &rows.blocks {
            let n = blk.len;
            let base = a.len();
            a.resize(base + n * n, 0.0);
            for c in 0..n {
                let col = blk.row + c;
                for k in mi_ptr[col]..mi_ptr[col + 1] {
                    dense[mi_idx[k] as usize] = mi_val[k];
                }
                for r in 0..n {
                    let (idx, val) = rows.jacobian_row(blk.row + r);
                    a[base + r * n + c] = idx
                        .iter()
                        .zip(val)
                        .map(|(&i, &v)| v * dense[i as usize])
                        .sum();
                }
                for k in mi_ptr[col]..mi_ptr[col + 1] {
                    dense[mi_idx[k] as usize] = 0.0;
                }
            }
            a_ptr.push(a.len());
        }
        Self {
            mi_ptr,
            mi_idx,
            mi_val,
            a_ptr,
            a,
        }
    }

    fn apply(&self, row: usize, delta: Real, acc: &mut [Real]) {
        if delta != 0.0 {
            for k in self.mi_ptr[row]..self.mi_ptr[row + 1] {
                acc[self.mi_idx[k] as usize] += self.mi_val[k] * delta;
            }
        }
    }

    fn block(&self, b: usize) -> &[Real] {
        &self.a[self.a_ptr[b]..self.a_ptr[b + 1]]
    }
}

fn row_dot(p: &Problem<'_>, row: usize, x: &[Real]) -> Real {
    let (idx, val) = p.rows.jacobian_row(row);
    idx.iter().zip(val).map(|(&c, &v)| v * x[c as usize]).sum()
}

fn small_cholesky(m: &mut [Real], n: usize) -> bool {
    for j in 0..n {
        let mut d = m[j * n + j];
        for k in 0..j {
            d -= m[j * n + k] * m[j * n + k];
        }
        if !(d > 0.0 && d.is_finite()) {
            return false;
        }
        let d = d.sqrt();
        m[j * n + j] = d;
        for i in j + 1..n {
            let mut s = m[i * n + j];
            for k in 0..j {
                s -= m[i * n + k] * m[j * n + k];
            }
            m[i * n + j] = s / d;
        }
    }
    true
}

fn small_solve(l: &[Real], n: usize, x: &mut [Real]) {
    for i in 0..n {
        let mut s = x[i];
        for k in 0..i {
            s -= l[i * n + k] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for k in i + 1..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
}

/// Minimize `1/2 x'Ax + x'b` over `sum (x_j / mu_j)^2 <= radius^2` (`n <= 5`).
pub(crate) fn qcqp(a: &[Real], b: &[Real], mu: &[Real], radius: Real, x: &mut [Real]) {
    let n = b.len();
    if radius <= 0.0 {
        x[..n].fill(0.0);
        return;
    }
    let mut q = [0.0; 25];
    let mut c = [0.0; 5];
    for r in 0..n {
        c[r] = mu[r] * b[r];
        for k in 0..n {
            q[r * n + k] = mu[r] * a[r * n + k] * mu[k];
        }
    }
    let mut lambda = 0.0;
    let mut y = [0.0; 5];
    let mut l = [0.0; 25];
    for iter in 0..30 {
        l[..n * n].copy_from_slice(&q[..n * n]);
        for r in 0..n {
            l[r * n + r] += lambda;
        }
        if !small_cholesky(&mut l, n) {
            lambda = lambda.max(MINVAL) * 10.0 + 1.0e-12;
            continue;
        }
        for r in 0..n {
            y[r] = -c[r];
        }
        small_solve(&l, n, &mut y[..n]);
        let norm2: Real = y[..n].iter().map(|v| v * v).sum();
        let psi = norm2 - radius * radius;
        if (iter == 0 && psi <= 0.0) || psi.abs() <= 1.0e-10 * radius * radius {
            break;
        }
        let mut z = y;
        small_solve(&l, n, &mut z[..n]);
        let dpsi = -2.0 * y[..n].iter().zip(&z[..n]).map(|(a, b)| a * b).sum::<Real>();
        if dpsi >= 0.0 || dpsi.is_nan() {
            break;
        }
        lambda = (lambda - psi / dpsi).max(0.0);
    }
    let norm = y[..n].iter().map(|v| v * v).sum::<Real>().sqrt();
    let shrink = if norm > radius { radius / norm } else { 1.0 };
    for r in 0..n {
        x[r] = mu[r] * y[r] * shrink;
    }
}

fn dual_cost(p: &Problem<'_>, a: &[Real], f: &[Real]) -> Real {
    let n = p.rows.nefc();
    let mut ja = vec![0.0; n];
    let mut ja0 = vec![0.0; n];
    jac_mul(p.rows, a, &mut ja);
    jac_mul(p.rows, p.qacc_smooth, &mut ja0);
    (0..n)
        .map(|i| f[i] * (0.5 * ja[i] + 0.5 * ja0[i] + 0.5 * p.rows.r[i] * f[i] - p.rows.aref[i]))
        .sum()
}

/// Projected Gauss-Seidel over constraint blocks, starting from `s.force`.
pub(crate) fn pgs(
    p: &Problem<'_>,
    cfg: &ConvexSolverConfig,
    a: &mut [Real],
    s: &mut Scratch,
    stats: &mut ConvexSolveStats,
) {
    let rows = p.rows;
    let dual = Dual::build(p);
    let f = &mut s.force;
    a.copy_from_slice(p.qacc_smooth);
    for (i, &fi) in f.iter().enumerate() {
        dual.apply(i, fi, a);
    }
    let mut res = [0.0; 10];
    let mut old = [0.0; 10];
    let mut ar = [0.0; 100];
    stats.converged = false;
    for iter in 0..cfg.iterations {
        let mut improvement = 0.0;
        for (b, blk) in rows.blocks.iter().enumerate() {
            let n = blk.len;
            let r0 = blk.row;
            let ab = dual.block(b);
            ar[..n * n].copy_from_slice(ab);
            for r in 0..n {
                ar[r * n + r] += rows.r[r0 + r];
                res[r] = row_dot(p, r0 + r, a) - rows.aref[r0 + r] + rows.r[r0 + r] * f[r0 + r];
                old[r] = f[r0 + r];
            }
            match blk.kind {
                ConstraintKind::Equality => {
                    let mut l = ar;
                    if small_cholesky(&mut l[..n * n], n) {
                        let mut delta = [0.0; 10];
                        for r in 0..n {
                            delta[r] = -res[r];
                        }
                        small_solve(&l[..n * n], n, &mut delta[..n]);
                        for r in 0..n {
                            f[r0 + r] += delta[r];
                        }
                    }
                }
                ConstraintKind::FrictionLoss => {
                    let fl = rows.floss[r0];
                    f[r0] = (f[r0] - res[0] / ar[0].max(MINVAL)).clamp(-fl, fl);
                }
                ConstraintKind::Limit
                | ConstraintKind::ContactFrictionless
                | ConstraintKind::ContactPyramidal => {
                    let mut local = res;
                    for r in 0..n {
                        let fr = (f[r0 + r] - local[r] / ar[r * n + r].max(MINVAL)).max(0.0);
                        let delta = fr - f[r0 + r];
                        if delta != 0.0 {
                            f[r0 + r] = fr;
                            for c in 0..n {
                                local[c] += ar[c * n + r] * delta;
                            }
                        }
                    }
                }
                ConstraintKind::ContactElliptic => {
                    let fn_new = (f[r0] - res[0] / ar[0].max(MINVAL)).max(0.0);
                    let dn = fn_new - f[r0];
                    f[r0] = fn_new;
                    let m = n - 1;
                    let mut aff = [0.0; 25];
                    let mut bf = [0.0; 5];
                    for r in 0..m {
                        bf[r] = res[r + 1] + ar[(r + 1) * n] * dn;
                        for c in 0..m {
                            aff[r * m + c] = ar[(r + 1) * n + c + 1];
                        }
                    }
                    for r in 0..m {
                        for c in 0..m {
                            bf[r] -= aff[r * m + c] * f[r0 + 1 + c];
                        }
                    }
                    let mut x = [0.0; 5];
                    qcqp(&aff[..m * m], &bf[..m], &blk.mu[..m], fn_new, &mut x);
                    f[r0 + 1..r0 + n].copy_from_slice(&x[..m]);
                }
            }
            let mut quad = 0.0;
            let mut lin = 0.0;
            for r in 0..n {
                let dr = f[r0 + r] - old[r];
                lin += dr * res[r];
                for c in 0..n {
                    quad += 0.5 * dr * ar[r * n + c] * (f[r0 + c] - old[c]);
                }
                dual.apply(r0 + r, dr, a);
            }
            improvement -= quad + lin;
        }
        stats.iterations = iter + 1;
        stats.improvement = p.scale * improvement;
        if stats.improvement < cfg.tolerance {
            stats.converged = true;
            break;
        }
    }
    stats.cost = dual_cost(p, a, f);
}

/// Minimize `1/2 x'Qx + c'x` over `sum |x_j| / mu_j <= radius` (`n <= 5`) by
/// checking the minimizer on every face of the cross-polytope.
pub(crate) fn cross_polytope_qp(q: &[Real], c: &[Real], mu: &[Real], radius: Real, x: &mut [Real]) {
    let n = c.len();
    let cost = |x: &[Real]| -> Real {
        (0..n)
            .map(|i| x[i] * (c[i] + 0.5 * (0..n).map(|k| q[i * n + k] * x[k]).sum::<Real>()))
            .sum()
    };
    let scale = (0..n)
        .map(|i| q[i * n + i])
        .fold(0.0, Real::max)
        .max(MINVAL);
    let mut best = [0.0; 5];
    let mut best_cost = 0.0;
    let mut l = [0.0; 25];
    let mut cand = [0.0; 5];
    let mut free = [0usize; 5];
    l[..n * n].copy_from_slice(q);
    for i in 0..n {
        l[i * n + i] += 1.0e-12 * scale;
    }
    if small_cholesky(&mut l[..n * n], n) {
        for i in 0..n {
            cand[i] = -c[i];
        }
        small_solve(&l[..n * n], n, &mut cand[..n]);
        let used: Real = (0..n).map(|i| cand[i].abs() / mu[i]).sum();
        if used <= radius {
            x[..n].copy_from_slice(&cand[..n]);
            return;
        }
    }
    for code in 1..3usize.pow(n as u32) {
        let mut sign = [0.0; 5];
        let mut k = 0;
        let mut rest = code;
        for (i, s) in sign.iter_mut().enumerate().take(n) {
            *s = match rest % 3 {
                1 => 1.0,
                2 => -1.0,
                _ => 0.0,
            };
            if *s != 0.0 {
                free[k] = i;
                k += 1;
            }
            rest /= 3;
        }
        for a in 0..k {
            for b in 0..k {
                l[a * k + b] = q[free[a] * n + free[b]];
            }
            l[a * k + a] += 1.0e-12 * scale;
        }
        if !small_cholesky(&mut l[..k * k], k) {
            continue;
        }
        let mut qc = [0.0; 5];
        let mut qw = [0.0; 5];
        for a in 0..k {
            qc[a] = c[free[a]];
            qw[a] = sign[free[a]] / mu[free[a]];
        }
        let w = qw;
        small_solve(&l[..k * k], k, &mut qc[..k]);
        small_solve(&l[..k * k], k, &mut qw[..k]);
        let wqw: Real = (0..k).map(|a| w[a] * qw[a]).sum();
        if wqw <= MINVAL {
            continue;
        }
        let wqc: Real = (0..k).map(|a| w[a] * qc[a]).sum();
        let lambda = -(radius + wqc) / wqw;
        cand[..n].fill(0.0);
        let mut inside = true;
        for a in 0..k {
            let v = -(qc[a] + lambda * qw[a]);
            inside &= sign[free[a]] * v >= -1.0e-12 * radius.max(1.0);
            cand[free[a]] = v;
        }
        if inside {
            let value = cost(&cand[..n]);
            if value < best_cost {
                best_cost = value;
                best[..n].copy_from_slice(&cand[..n]);
            }
        }
    }
    x[..n].copy_from_slice(&best[..n]);
}

/// One noslip update of pyramidal contact block `b`: the frictional force
/// `g_j = mu_j (f_j+ - f_j-)` minimizes the unregularized cost over the whole
/// pyramid `sum |g_j| / mu_j <= N` at the current normal force `N` (sum of all
/// edges), then `N` takes its regularized optimum with that friction held;
/// returns the cost decrease.
fn pyramid_noslip(p: &Problem<'_>, dual: &Dual, b: usize, a: &mut [Real], f: &mut [Real]) -> Real {
    let rows = p.rows;
    let blk = rows.blocks[b];
    let (n, r0, m) = (blk.len, blk.row, blk.dim - 1);
    let ab = dual.block(b);
    let mu = blk.mu;
    let mut q = [0.0; 25];
    let mut res = [0.0; 5];
    let mut g = [0.0; 5];
    let mut total = 0.0;
    for j in 0..m {
        let (jp, jm) = (2 * j, 2 * j + 1);
        total += f[r0 + jp] + f[r0 + jm];
        g[j] = mu[j] * (f[r0 + jp] - f[r0 + jm]);
        let rp = row_dot(p, r0 + jp, a) - rows.aref[r0 + jp];
        let rm = row_dot(p, r0 + jm, a) - rows.aref[r0 + jm];
        res[j] = (rp - rm) / (2.0 * mu[j]);
        for k in 0..m {
            let (kp, km) = (2 * k, 2 * k + 1);
            q[j * m + k] = (ab[jp * n + kp] - ab[jp * n + km] - ab[jm * n + kp] + ab[jm * n + km])
                / (4.0 * mu[j] * mu[k]);
        }
    }
    let old = g;
    let mut c = [0.0; 5];
    for j in 0..m {
        c[j] = res[j] - (0..m).map(|k| q[j * m + k] * old[k]).sum::<Real>();
    }
    cross_polytope_qp(&q[..m * m], &c[..m], &mu[..m], total.max(0.0), &mut g[..m]);
    let mut decrease = 0.0;
    for j in 0..m {
        let dj = g[j] - old[j];
        decrease -= res[j] * dj;
        for k in 0..m {
            decrease -= 0.5 * dj * q[j * m + k] * (g[k] - old[k]);
        }
    }
    let used: Real = (0..m).map(|j| g[j].abs() / mu[j]).sum();
    let slack = (total - used).max(0.0) / (2 * m) as Real;
    for j in 0..m {
        let new = [
            g[j].max(0.0) / mu[j] + slack,
            (-g[j]).max(0.0) / mu[j] + slack,
        ];
        for (s, value) in new.into_iter().enumerate() {
            let row = r0 + 2 * j + s;
            dual.apply(row, value - f[row], a);
            f[row] = value;
        }
    }
    let (mut slope, mut curve, mut floor) = (0.0, 0.0, Real::INFINITY);
    for e in 0..n {
        let row = r0 + e;
        slope += row_dot(p, row, a) - rows.aref[row] + rows.r[row] * f[row];
        curve += rows.r[row] + ab[e * n..(e + 1) * n].iter().sum::<Real>();
        floor = floor.min(f[row]);
    }
    if curve > MINVAL {
        let delta = (-slope / curve).max(-floor);
        decrease -= slope * delta + 0.5 * curve * delta * delta;
        for e in 0..n {
            dual.apply(r0 + e, delta, a);
            f[r0 + e] += delta;
        }
    }
    decrease
}

/// Unregularized Gauss-Seidel over the friction rows with normal forces held,
/// removing the slip that soft friction allows.
pub(crate) fn noslip(
    p: &Problem<'_>,
    cfg: &ConvexSolverConfig,
    a: &mut [Real],
    s: &mut Scratch,
    stats: &mut ConvexSolveStats,
) {
    let rows = p.rows;
    let dual = Dual::build(p);
    let f = &mut s.force;
    a.copy_from_slice(p.qacc_smooth);
    for (i, &fi) in f.iter().enumerate() {
        dual.apply(i, fi, a);
    }
    for iter in 0..cfg.noslip_iterations {
        let mut improvement = 0.0;
        for (b, blk) in rows.blocks.iter().enumerate() {
            let n = blk.len;
            let r0 = blk.row;
            let ab = dual.block(b);
            match blk.kind {
                ConstraintKind::FrictionLoss => {
                    let res = row_dot(p, r0, a) - rows.aref[r0];
                    let fl = rows.floss[r0];
                    let new = (f[r0] - res / ab[0].max(MINVAL)).clamp(-fl, fl);
                    let d = new - f[r0];
                    improvement -= 0.5 * d * d * ab[0] + d * res;
                    f[r0] = new;
                    dual.apply(r0, d, a);
                }
                ConstraintKind::ContactPyramidal => {
                    improvement += pyramid_noslip(p, &dual, b, a, f);
                }
                ConstraintKind::ContactElliptic => {
                    let m = n - 1;
                    let mut aff = [0.0; 25];
                    let mut bf = [0.0; 5];
                    let mut old = [0.0; 5];
                    for r in 0..m {
                        old[r] = f[r0 + 1 + r];
                        bf[r] = row_dot(p, r0 + 1 + r, a) - rows.aref[r0 + 1 + r];
                        for c in 0..m {
                            aff[r * m + c] = ab[(r + 1) * n + c + 1];
                        }
                    }
                    let res = bf;
                    for r in 0..m {
                        for c in 0..m {
                            bf[r] -= aff[r * m + c] * old[c];
                        }
                    }
                    let mut x = [0.0; 5];
                    qcqp(&aff[..m * m], &bf[..m], &blk.mu[..m], f[r0], &mut x);
                    for r in 0..m {
                        let dr = x[r] - old[r];
                        improvement -= dr * res[r];
                        for c in 0..m {
                            improvement -= 0.5 * dr * aff[r * m + c] * (x[c] - old[c]);
                        }
                        f[r0 + 1 + r] = x[r];
                        dual.apply(r0 + 1 + r, dr, a);
                    }
                }
                _ => {}
            }
        }
        stats.noslip_iterations = iter + 1;
        if p.scale * improvement < cfg.noslip_tolerance {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q: [Real; 4] = [2.0, 0.6, 0.6, 1.0];
    const MU: [Real; 2] = [0.8, 0.5];
    const LINEAR: [[Real; 2]; 4] = [[-3.0, 0.5], [-1.0, -1.5], [0.1, -0.05], [2.0, 2.0]];

    fn cost(c: &[Real], x: Real, y: Real) -> Real {
        0.5 * (Q[0] * x * x + 2.0 * Q[1] * x * y + Q[3] * y * y) + c[0] * x + c[1] * y
    }

    fn grid_minimum(c: &[Real], inside: &impl Fn(Real, Real) -> bool) -> Real {
        let mut best = 0.0;
        for i in -400..=400 {
            for j in -400..=400 {
                let (x, y) = (i as Real * 0.005, j as Real * 0.005);
                if inside(x, y) {
                    best = Real::min(best, cost(c, x, y));
                }
            }
        }
        best
    }

    fn check(solve: impl Fn(&[Real], &mut [Real]), inside: impl Fn(Real, Real) -> bool) {
        for c in LINEAR {
            let mut x = [0.0; 2];
            solve(&c, &mut x);
            assert!(
                inside(x[0] * (1.0 - 1e-9), x[1] * (1.0 - 1e-9)),
                "{c:?}: {x:?} infeasible"
            );
            let grid = grid_minimum(&c, &inside);
            let got = cost(&c, x[0], x[1]);
            assert!(
                got <= grid + 1e-9,
                "{c:?}: cost {got} above grid minimum {grid}"
            );
        }
    }

    #[test]
    fn cross_polytope_qp_beats_grid_search() {
        check(
            |c, x| cross_polytope_qp(&Q, c, &MU, 1.0, x),
            |x, y| x.abs() / MU[0] + y.abs() / MU[1] <= 1.0,
        );
    }

    #[test]
    fn qcqp_beats_grid_search() {
        check(
            |c, x| qcqp(&Q, c, &MU, 1.0, x),
            |x, y| (x / MU[0]).powi(2) + (y / MU[1]).powi(2) <= 1.0,
        );
    }
}
