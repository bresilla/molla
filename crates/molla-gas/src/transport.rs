//! Carrying face values along with the flow.

use crate::grid::{Faces, Grid, Side, corner, middle};
use molla_math::{Real, Vec3};

pub(crate) type Sides = [[Side; 2]; 3];

/// Face values with the sides of the box beyond them.
#[derive(Clone, Copy)]
pub(crate) struct Field<'a> {
    pub grid: &'a Grid,
    pub sides: &'a Sides,
    pub faces: &'a Faces,
}

/// Interpolated value and the range of the values it comes from.
struct Sampled {
    value: Real,
    range: (Real, Real),
}

impl Field<'_> {
    /// Value on a face across `axis`, or half a cell beyond a side of the box.
    pub fn get(&self, axis: usize, mut p: [isize; 3]) -> Real {
        for b in 0..3 {
            let n = self.grid.cells[b] as isize;
            if b == axis {
                p[b] = p[b].clamp(0, n);
            } else if p[b] < 0 || p[b] >= n {
                let side = self.sides[b][usize::from(p[b] >= n)];
                p[b] = p[b].clamp(0, n - 1);
                let inside = self.get(axis, p);
                return side.velocity(axis).map_or(inside, |v| 2.0 * v - inside);
            }
        }
        self.faces[axis][self.grid.face_index(axis, p.map(|v| v as usize))]
    }

    /// Value across `axis` at `x`, in cells from the origin. Outside the box it is that at the
    /// nearest side.
    fn sample(&self, axis: usize, x: Vec3) -> Sampled {
        let n = self.grid.cells;
        let mut base = [0isize; 3];
        let mut part = [0.0; 3];
        let mut inner = true;
        let faces = self.grid.face_cells(axis);
        let mut step = [1, faces[0], faces[0] * faces[1]];
        for a in 0..3 {
            if a != axis && n[a] == 1 && self.sides[a].iter().all(|s| s.velocity(axis).is_none()) {
                step[a] = 0;
                continue;
            }
            let s = x[a].clamp(0.0, n[a] as Real) - middle(axis)[a];
            let low = s.floor().min(n[a] as Real - 1.0);
            base[a] = low as isize;
            part[a] = s - low;
            let last = n[a] as isize - isize::from(a != axis);
            inner &= base[a] >= 0 && base[a] < last;
        }
        let mut values = [0.0; 8];
        if inner {
            let start = self.grid.face_index(axis, base.map(|v| v as usize));
            for (c, v) in values.iter_mut().enumerate() {
                let up = (c & 1) * step[0] + (c >> 1 & 1) * step[1] + (c >> 2) * step[2];
                *v = self.faces[axis][start + up];
            }
        } else {
            for (c, v) in values.iter_mut().enumerate() {
                let up = |a: usize| (c >> a & 1) as isize;
                *v = self.get(axis, [base[0] + up(0), base[1] + up(1), base[2] + up(2)]);
            }
        }
        let mut range = (Real::INFINITY, Real::NEG_INFINITY);
        for v in values {
            range = (range.0.min(v), range.1.max(v));
        }
        let mix = |a: Real, b: Real, t: Real| a + (b - a) * t;
        let edge = |c: usize| mix(values[c], values[c + 1], part[0]);
        let low = mix(edge(0), edge(2), part[1]);
        let high = mix(edge(4), edge(6), part[1]);
        Sampled {
            value: mix(low, high, part[2]),
            range,
        }
    }

    /// Velocity at `x`, in cells from the origin.
    pub fn velocity(&self, x: Vec3) -> Vec3 {
        Vec3::from_array(std::array::from_fn(|a| self.sample(a, x).value))
    }

    /// Place from which the flow reaches `x` over the way of `cells` per unit of velocity;
    /// negative to follow it onwards.
    fn upstream(&self, x: Vec3, cells: Real) -> Vec3 {
        let half = x - self.velocity(x) * (0.5 * cells);
        x - self.velocity(half) * cells
    }

    /// Whether a side of the box sets the value of a face.
    fn held(&self, axis: usize, p: [usize; 3]) -> bool {
        let side = self.grid.side(axis, p);
        side.is_some_and(|s| self.sides[axis][s].through(axis).is_some())
    }

    fn inside(&self, x: Vec3) -> bool {
        (0..3).all(|a| x[a] >= 0.0 && x[a] <= self.grid.cells[a] as Real)
    }

    /// The values after the time `dt` in the `flow`. The error of a way back and forth corrects
    /// the result, held within the values around its source.
    pub fn carried(&self, flow: &Field, dt: Real) -> Faces {
        let cells = dt / self.grid.spacing;
        let first = self.grid.faces(|axis, i, p| {
            if self.held(axis, p) {
                return self.faces[axis][i];
            }
            let x = corner(p) + middle(axis);
            self.sample(axis, flow.upstream(x, cells)).value
        });
        let there = Field {
            faces: &first,
            ..*self
        };
        self.grid.faces(|axis, i, p| {
            if self.held(axis, p) {
                return first[axis][i];
            }
            let x = corner(p) + middle(axis);
            let (from, to) = (flow.upstream(x, cells), flow.upstream(x, -cells));
            if !self.inside(from) || !self.inside(to) {
                return first[axis][i];
            }
            let back = there.sample(axis, to).value;
            let (low, high) = self.sample(axis, from).range;
            (first[axis][i] + 0.5 * (self.faces[axis][i] - back)).clamp(low, high)
        })
    }

    /// Sum of the differences to the six neighbours of a face.
    pub fn spread(&self, axis: usize, p: [usize; 3]) -> Real {
        let p = p.map(|v| v as isize);
        let here = self.get(axis, p);
        let mut sum = 0.0;
        for a in 0..3 {
            for step in [-1, 1] {
                let mut q = p;
                q[a] += step;
                sum += self.get(axis, q) - here;
            }
        }
        sum
    }
}
