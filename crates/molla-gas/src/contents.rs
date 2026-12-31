//! Air mass and smoke in the cells, carried from cell to cell without loss.
//!
//! Every cell also keeps the volume its contents take. The flow carries volume and contents
//! alike, so concentrations stay within those around them and mass is kept exactly, also in
//! cells that a moving solid uncovers or squeezes. The price is a volume that can differ from
//! the free volume of the cell; [`Contents::strain`] tells by how much.

use crate::grid::{Faces, Grid, build, fill, index, total};
use crate::solids::Cut;
use molla_math::Real;

/// Least volume, in cells, with a concentration of its own.
const LEAST: Real = 1e-9;
/// Largest share of a cell that flows through a face at once.
const COURANT: Real = 0.8;

/// Amounts per cell volume: volume, mass of air and mass of smoke.
pub(crate) const PARTS: usize = 3;
pub(crate) const VOLUME: usize = 0;
pub(crate) const AIR: usize = 1;
pub(crate) const SMOKE: usize = 2;

#[derive(Clone, Debug)]
pub(crate) struct Contents {
    pub parts: [Vec<Real>; PARTS],
    /// Density of the air around the box (kg/m^3).
    pub ambient: Real,
    backwards: bool,
}

fn limited(a: Real, b: Real) -> Real {
    if a * b <= 0.0 {
        0.0
    } else {
        let mean = 0.5 * (a + b);
        mean.signum() * mean.abs().min(2.0 * a.abs()).min(2.0 * b.abs())
    }
}

impl Contents {
    pub fn new(cut: &Cut, ambient: Real) -> Self {
        let free = &cut.free;
        Self {
            parts: [
                free.clone(),
                free.iter().map(|v| v * ambient).collect(),
                vec![0.0; free.len()],
            ],
            ambient,
            backwards: false,
        }
    }

    /// Amount per volume in cell `i`; an empty cell has the air around the box.
    pub fn per_volume(&self, part: usize, i: usize) -> Real {
        let volume = self.parts[VOLUME][i];
        if volume > LEAST {
            self.parts[part][i] / volume
        } else if part == AIR {
            self.ambient
        } else {
            0.0
        }
    }

    pub fn density(&self, i: usize) -> Real {
        self.per_volume(AIR, i) + self.per_volume(SMOKE, i)
    }

    /// Largest difference between the volume of the contents and the free volume of a cell, in
    /// cells.
    pub fn strain(&self, cut: &Cut) -> Real {
        let volume = &self.parts[VOLUME];
        let off = volume.iter().zip(&cut.free).map(|(v, f)| (v - f).abs());
        off.fold(0.0, Real::max)
    }

    /// Amount in cells that no air reaches, over all cells.
    pub fn buried(&self, cut: &Cut, part: usize) -> Real {
        let amount = &self.parts[part];
        total(amount.len(), |i| {
            if cut.free[i] == 0.0 { amount[i] } else { 0.0 }
        })
    }

    pub fn sum(&self, part: usize) -> Real {
        total(self.parts[part].len(), |i| self.parts[part][i])
    }

    /// Hand the contents of cells that a solid has closed to the nearest open cells.
    pub fn squeeze(&mut self, grid: &Grid, cut: &Cut) {
        let n = grid.cells;
        for i in 0..cut.free.len() {
            if cut.free[i] > 0.0 || (0..PARTS).all(|k| self.parts[k][i] == 0.0) {
                continue;
            }
            let p = [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])];
            for reach in 1..=3 {
                let range = |a: usize| p[a].saturating_sub(reach)..(p[a] + reach + 1).min(n[a]);
                let mut open = Vec::new();
                for z in range(2) {
                    for y in range(1) {
                        for x in range(0) {
                            let j = index(n, [x, y, z]);
                            if cut.free[j] > 0.0 {
                                open.push(j);
                            }
                        }
                    }
                }
                let room: Real = open.iter().map(|j| cut.free[*j]).sum();
                if open.is_empty() {
                    continue;
                }
                for part in &mut self.parts {
                    let amount = std::mem::take(&mut part[i]);
                    for j in &open {
                        part[*j] += amount * cut.free[*j] / room;
                    }
                }
                break;
            }
        }
    }

    /// Carry everything along with the `velocity` for `dt`.
    pub fn carry(&mut self, grid: &Grid, cut: &Cut, velocity: &Faces, dt: Real) {
        let cells = dt / grid.spacing;
        let mut fastest: Real = 0.0;
        for a in 0..3 {
            for (v, open) in velocity[a].iter().zip(&cut.open[a]) {
                fastest = fastest.max((v * open).abs());
            }
        }
        let steps = (fastest * cells / COURANT).ceil().max(1.0);
        for _ in 0..steps as usize {
            let order = if self.backwards { [2, 1, 0] } else { [0, 1, 2] };
            self.backwards = !self.backwards;
            for axis in order {
                self.sweep(grid, cut, axis, &velocity[axis], cells / steps);
            }
        }
    }

    fn sweep(&mut self, grid: &Grid, cut: &Cut, axis: usize, velocity: &[Real], cells: Real) {
        let n = grid.cells;
        let step = [1, n[0], n[0] * n[1]][axis];
        let faces = grid.face_cells(axis);
        let face_step = [1, faces[0], faces[0] * faces[1]][axis];
        let open = &cut.open[axis];
        let wish = |f: usize| velocity[f] * open[f] * cells;
        let volume = &self.parts[VOLUME];
        // No cell gives more than it holds.
        let allowed = build(n, |i, p| {
            let f = index(faces, p);
            let out = wish(f + face_step).max(0.0) - wish(f).min(0.0);
            if out > volume[i] {
                volume[i].max(0.0) / out
            } else {
                1.0
            }
        });
        let flow = build(faces, |f, p| {
            let v = wish(f);
            let (upper, lower) = (p[axis] < n[axis], p[axis] > 0);
            let from = |on: bool, q: [usize; 3]| if on { allowed[index(n, q)] } else { 1.0 };
            let mut below = p;
            below[axis] = below[axis].saturating_sub(1);
            v * if v > 0.0 {
                from(lower, below)
            } else {
                from(upper, p)
            }
        });
        let content: [Vec<Real>; 2] = [AIR, SMOKE].map(|part| {
            let ambient = if part == AIR { self.ambient } else { 0.0 };
            let value = build(n, |i, _| self.per_volume(part, i));
            build(faces, |f, p| {
                let v = flow[f];
                if v == 0.0 {
                    return 0.0;
                }
                let up = v > 0.0;
                if (up && p[axis] == 0) || (!up && p[axis] == n[axis]) {
                    return v * ambient;
                }
                let mut q = p;
                q[axis] -= usize::from(up);
                let i = index(n, q);
                let here = value[i];
                // Difference to a neighbour, none through a closed face or a side.
                let first = index(faces, q);
                let below = if q[axis] > 0 && open[first] > 0.0 {
                    here - value[i - step]
                } else {
                    0.0
                };
                let above = if q[axis] + 1 < n[axis] && open[first + face_step] > 0.0 {
                    value[i + step] - here
                } else {
                    0.0
                };
                let left = 1.0 - (v.abs() / volume[i]).min(1.0);
                v * (here + 0.5 * v.signum() * left * limited(below, above))
            })
        });
        let gain = |flow: &[Real], p: [usize; 3]| {
            let f = index(faces, p);
            flow[f] - flow[f + face_step]
        };
        for (part, flow) in [&flow, &content[0], &content[1]].into_iter().enumerate() {
            let before = std::mem::take(&mut self.parts[part]);
            let mut after = vec![0.0; before.len()];
            fill(&mut after, n, |i, p| {
                let sum = before[i] + gain(flow, p);
                // Rounding alone can leave less than nothing.
                if sum < 0.0 && sum > -1e-14 { 0.0 } else { sum }
            });
            self.parts[part] = after;
        }
    }
}
