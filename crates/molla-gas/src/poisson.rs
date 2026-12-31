//! Pressure equation on the grid cells.

use crate::grid::{Faces, build, fill, index, largest, total};
use molla_math::Real;

/// Red-black sweeps before and after each coarser level.
const SWEEPS: usize = 2;
/// Sweeps in each direction on the coarsest level.
const COARSEST_SWEEPS: usize = 16;
/// Boxes with no more cells than this along every axis are not coarsened.
const COARSEST: usize = 4;

/// How a solve ended.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Solve {
    pub iterations: usize,
    /// Largest remaining residual of a cell, in the unit of the right side.
    pub residual: Real,
}

/// `sum over faces of k (x - x beyond the face) = b` for every cell, with zero beyond the sides
/// of the box.
#[derive(Clone, Debug)]
pub struct Poisson {
    levels: Vec<Level>,
    /// No side fixes the level of the solution.
    floating: bool,
}

#[derive(Clone, Debug)]
struct Level {
    n: [usize; 3],
    k: Faces,
    /// One over the sum of `k` around each cell, zero for a cell without open faces.
    inverse: Vec<Real>,
    x: Vec<Real>,
    b: Vec<Real>,
    spare: Vec<Real>,
}

impl Level {
    fn new(n: [usize; 3], k: Faces) -> Self {
        let count = n.iter().product();
        let mut level = Self {
            n,
            k,
            inverse: Vec::new(),
            x: vec![0.0; count],
            b: vec![0.0; count],
            spare: vec![0.0; count],
        };
        level.inverse = build(n, |_, p| {
            let sum: Real = (0..3).map(|a| level.pair(a, p).iter().sum::<Real>()).sum();
            if sum > 0.0 { 1.0 / sum } else { 0.0 }
        });
        level
    }

    /// `k` on the lower and upper face of a cell across `axis`.
    fn pair(&self, axis: usize, p: [usize; 3]) -> [Real; 2] {
        let mut n = self.n;
        n[axis] += 1;
        let i = index(n, p);
        let step = [1, n[0], n[0] * n[1]][axis];
        [self.k[axis][i], self.k[axis][i + step]]
    }

    /// Sum of `k x` over the neighbours of cell `i`.
    fn neighbours(&self, x: &[Real], i: usize, p: [usize; 3]) -> Real {
        let step = [1, self.n[0], self.n[0] * self.n[1]];
        let mut sum = 0.0;
        for a in 0..3 {
            let [low, high] = self.pair(a, p);
            if p[a] > 0 {
                sum += low * x[i - step[a]];
            }
            if p[a] + 1 < self.n[a] {
                sum += high * x[i + step[a]];
            }
        }
        sum
    }

    fn apply(&self, x: &[Real], out: &mut [Real]) {
        fill(out, self.n, |i, p| {
            if self.inverse[i] == 0.0 {
                0.0
            } else {
                x[i] / self.inverse[i] - self.neighbours(x, i, p)
            }
        });
    }

    fn relax(&mut self, colour: usize) {
        let mut next = std::mem::take(&mut self.spare);
        fill(&mut next, self.n, |i, p| {
            if (p[0] + p[1] + p[2]) % 2 == colour {
                (self.b[i] + self.neighbours(&self.x, i, p)) * self.inverse[i]
            } else {
                self.x[i]
            }
        });
        self.spare = std::mem::replace(&mut self.x, next);
    }

    /// The box with half as many cells along every axis. Its `k` are those of the same
    /// equation on cells of twice the width.
    fn coarser(&self) -> Self {
        let n = self.n.map(|n| n.div_ceil(2));
        let k = std::array::from_fn(|axis| {
            let mut faces = n;
            faces[axis] += 1;
            let mut fine = self.n;
            fine[axis] += 1;
            build(faces, |_, p| {
                let range = |a: usize| {
                    if a == axis {
                        let at = (2 * p[a]).min(self.n[a]);
                        at..at + 1
                    } else {
                        2 * p[a]..(2 * p[a] + 2).min(self.n[a])
                    }
                };
                let mut sum = 0.0;
                for z in range(2) {
                    for y in range(1) {
                        for x in range(0) {
                            sum += self.k[axis][index(fine, [x, y, z])];
                        }
                    }
                }
                0.5 * sum
            })
        });
        Self::new(n, k)
    }
}

/// Weight of the coarse cells `parent` and its neighbour in the value of fine cell `i`.
fn weights(i: usize, coarse: usize) -> [(usize, Real); 2] {
    let parent = i / 2;
    let other = if i % 2 == 1 {
        (parent + 1).min(coarse - 1)
    } else {
        parent.saturating_sub(1)
    };
    [(parent, 0.75), (other, 0.25)]
}

/// Weight of fine cell `i` in the sum of coarse cell `c`.
fn share(i: usize, c: usize, coarse: usize) -> Real {
    let part = weights(i, coarse);
    part.iter().filter(|w| w.0 == c).map(|w| w.1).sum()
}

fn restrict(fine: &Level, residual: &[Real], coarse: &Level, out: &mut [Real]) {
    fill(out, coarse.n, |c, p| {
        if coarse.inverse[c] == 0.0 {
            return 0.0;
        }
        let range = |a: usize| (2 * p[a]).saturating_sub(1)..(2 * p[a] + 3).min(fine.n[a]);
        let mut sum = 0.0;
        for z in range(2) {
            let wz = share(z, p[2], coarse.n[2]);
            for y in range(1) {
                let wy = wz * share(y, p[1], coarse.n[1]);
                for x in range(0) {
                    let w = wy * share(x, p[0], coarse.n[0]);
                    sum += w * residual[index(fine.n, [x, y, z])];
                }
            }
        }
        sum
    });
}

fn prolong(coarse: &Level, fine: &mut Level) {
    let mut next = std::mem::take(&mut fine.spare);
    fill(&mut next, fine.n, |i, p| {
        if fine.inverse[i] == 0.0 {
            return 0.0;
        }
        let w: [_; 3] = std::array::from_fn(|a| weights(p[a], coarse.n[a]));
        let mut sum = fine.x[i];
        for (z, wz) in w[2] {
            for (y, wy) in w[1] {
                for (x, wx) in w[0] {
                    sum += wz * wy * wx * coarse.x[index(coarse.n, [x, y, z])];
                }
            }
        }
        sum
    });
    fine.spare = std::mem::replace(&mut fine.x, next);
}

impl Poisson {
    /// Equation for a box of `n` cells with the weight `k` of every face.
    pub fn new(n: [usize; 3], k: Faces) -> Self {
        let floating = (0..3).all(|a| {
            let mut faces = n;
            faces[a] += 1;
            let ends = [0, n[a]];
            (0..k[a].len()).all(|i| {
                let p = [
                    i % faces[0],
                    i / faces[0] % faces[1],
                    i / (faces[0] * faces[1]),
                ];
                !ends.contains(&p[a]) || k[a][i] == 0.0
            })
        });
        let mut levels = vec![Level::new(n, k)];
        while levels[levels.len() - 1].n.iter().any(|n| *n > COARSEST) {
            let next = levels[levels.len() - 1].coarser();
            levels.push(next);
        }
        Self { levels, floating }
    }

    /// Take the mean over the cells with open faces out of `b`.
    fn level_out(&self, b: &mut [Real]) {
        if !self.floating {
            return;
        }
        let inverse = &self.levels[0].inverse;
        let live = |i: usize| inverse[i] != 0.0;
        let count = total(b.len(), |i| f64::from(u8::from(live(i))));
        let mean = total(b.len(), |i| if live(i) { b[i] } else { 0.0 }) / count.max(1.0);
        for (i, b) in b.iter_mut().enumerate() {
            *b = if live(i) { *b - mean } else { 0.0 };
        }
    }

    /// One symmetric multigrid cycle for `r`, from zero.
    fn precondition(&mut self, r: &[Real], z: &mut [Real]) {
        self.levels[0].b.copy_from_slice(r);
        self.cycle(0);
        z.copy_from_slice(&self.levels[0].x);
        self.level_out(z);
    }

    fn cycle(&mut self, at: usize) {
        let last = at + 1 == self.levels.len();
        let level = &mut self.levels[at];
        level.x.fill(0.0);
        let sweeps = if last { COARSEST_SWEEPS } else { SWEEPS };
        for _ in 0..sweeps {
            level.relax(0);
            level.relax(1);
        }
        if !last {
            let mut residual = std::mem::take(&mut level.spare);
            level.apply(&level.x, &mut residual);
            for (r, b) in residual.iter_mut().zip(&level.b) {
                *r = b - *r;
            }
            let mut b = std::mem::take(&mut self.levels[at + 1].b);
            restrict(&self.levels[at], &residual, &self.levels[at + 1], &mut b);
            self.levels[at].spare = residual;
            self.levels[at + 1].b = b;
            self.cycle(at + 1);
            let (fine, coarse) = self.levels.split_at_mut(at + 1);
            prolong(&coarse[0], &mut fine[at]);
        }
        let level = &mut self.levels[at];
        for _ in 0..sweeps {
            level.relax(1);
            level.relax(0);
        }
    }

    /// Improve `x` until no cell has a residual above `tolerance`. A part of `b` that no `x`
    /// can match, when all sides are closed, is left out.
    pub fn solve(&mut self, b: &[Real], x: &mut [Real], tolerance: Real, most: usize) -> Solve {
        let len = b.len();
        let mut ax = vec![0.0; len];
        self.levels[0].apply(x, &mut ax);
        let mut r: Vec<Real> = b.iter().zip(&ax).map(|(b, a)| b - a).collect();
        self.level_out(&mut r);
        let mut out = Solve {
            iterations: 0,
            residual: largest(len, |i| r[i]),
        };
        let mut z = vec![0.0; len];
        let mut d = vec![0.0; len];
        let mut rz = 0.0;
        while out.residual > tolerance && out.iterations < most {
            self.precondition(&r, &mut z);
            let next = total(len, |i| r[i] * z[i]);
            let beta = if out.iterations == 0 { 0.0 } else { next / rz };
            rz = next;
            for (d, z) in d.iter_mut().zip(&z) {
                *d = z + beta * *d;
            }
            self.levels[0].apply(&d, &mut ax);
            let alpha = rz / total(len, |i| d[i] * ax[i]);
            if !alpha.is_finite() {
                break;
            }
            for i in 0..len {
                x[i] += alpha * d[i];
                r[i] -= alpha * ax[i];
            }
            out.residual = largest(len, |i| r[i]);
            out.iterations += 1;
        }
        self.level_out(x);
        out
    }
}
