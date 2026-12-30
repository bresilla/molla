use crate::invalid;
use molla_core::Result;
use molla_math::{Real, Vec3};
use rayon::prelude::*;

/// Values on the cell faces across X, Y and Z.
pub type Faces = [Vec<Real>; 3];

/// Slabs with fewer values than this in all are filled on one thread.
const SERIAL: usize = 1 << 14;

/// One of the six sides of the box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Side {
    /// Wall along which the air slides freely.
    Slip,
    /// Wall that holds the air; it may move within its own plane at this velocity.
    NoSlip(Vec3),
    /// Air enters or leaves at this velocity.
    Flow(Vec3),
    /// Opening to still pressure.
    Open,
}

impl Side {
    /// Velocity prescribed on the side, if any, along `axis`.
    pub(crate) fn velocity(self, axis: usize) -> Option<Real> {
        match self {
            Self::NoSlip(v) | Self::Flow(v) => Some(v[axis]),
            Self::Slip | Self::Open => None,
        }
    }

    /// Velocity through the side, unless the pressure decides it.
    pub(crate) fn through(self, axis: usize) -> Option<Real> {
        match self {
            Self::Open => None,
            _ => Some(self.velocity(axis).unwrap_or(0.0)),
        }
    }
}

/// Box of cubic cells.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub(crate) cells: [usize; 3],
    pub(crate) spacing: Real,
    pub(crate) origin: Vec3,
}

impl Grid {
    /// `cells` along X, Y and Z of width `spacing`, with the lowest corner at `origin`.
    pub fn new(cells: [usize; 3], spacing: Real, origin: Vec3) -> Result<Self> {
        let count = cells
            .iter()
            .try_fold(1usize, |n, c| n.checked_mul(c.checked_add(1)?));
        if cells.contains(&0) || count.is_none_or(|n| n > u32::MAX as usize) {
            return Err(invalid("the grid needs 1 to 2^32 cells"));
        }
        if !(spacing.is_finite() && spacing > 0.0 && origin.is_finite()) {
            return Err(invalid("cell width and origin must be finite"));
        }
        Ok(Self {
            cells,
            spacing,
            origin,
        })
    }

    pub fn cells(&self) -> [usize; 3] {
        self.cells
    }

    /// Width of a cell (m).
    pub fn spacing(&self) -> Real {
        self.spacing
    }

    pub fn origin(&self) -> Vec3 {
        self.origin
    }

    pub fn cell_count(&self) -> usize {
        self.cells.iter().product()
    }

    pub fn cell_index(&self, p: [usize; 3]) -> usize {
        index(self.cells, p)
    }

    /// Faces across `axis` along X, Y and Z.
    pub fn face_cells(&self, axis: usize) -> [usize; 3] {
        let mut n = self.cells;
        n[axis] += 1;
        n
    }

    pub fn face_index(&self, axis: usize, p: [usize; 3]) -> usize {
        index(self.face_cells(axis), p)
    }

    pub fn cell_position(&self, p: [usize; 3]) -> Vec3 {
        self.origin + (corner(p) + Vec3::splat(0.5)) * self.spacing
    }

    pub fn face_position(&self, axis: usize, p: [usize; 3]) -> Vec3 {
        self.origin + (corner(p) + middle(axis)) * self.spacing
    }

    /// A value for every face, given its axis and its place in the grid.
    pub(crate) fn faces(&self, f: impl Fn(usize, usize, [usize; 3]) -> Real + Sync) -> Faces {
        std::array::from_fn(|axis| build(self.face_cells(axis), |i, p| f(axis, i, p)))
    }

    /// The side of the box on which a face lies.
    pub(crate) fn side(&self, axis: usize, p: [usize; 3]) -> Option<usize> {
        match p[axis] {
            0 => Some(0),
            n if n == self.cells[axis] => Some(1),
            _ => None,
        }
    }
}

pub(crate) fn corner(p: [usize; 3]) -> Vec3 {
    Vec3::new(p[0] as Real, p[1] as Real, p[2] as Real)
}

/// Middle of a face across `axis`, in cells from the corner of its cell.
pub(crate) fn middle(axis: usize) -> Vec3 {
    let mut m = Vec3::splat(0.5);
    m[axis] = 0.0;
    m
}

pub(crate) fn index(n: [usize; 3], p: [usize; 3]) -> usize {
    (p[2] * n[1] + p[1]) * n[0] + p[0]
}

/// Set every value of an `n` array from its index and place.
pub(crate) fn fill(out: &mut [Real], n: [usize; 3], f: impl Fn(usize, [usize; 3]) -> Real + Sync) {
    let slab = n[0] * n[1];
    let run = |(k, values): (usize, &mut [Real])| {
        for (m, value) in values.iter_mut().enumerate() {
            *value = f(k * slab + m, [m % n[0], m / n[0], k]);
        }
    };
    if out.len() < SERIAL {
        out.chunks_mut(slab).enumerate().for_each(run);
    } else if n[2] >= 16 {
        out.par_chunks_mut(slab).enumerate().for_each(run);
    } else {
        // Flat boxes are split into rows.
        out.par_chunks_mut(n[0])
            .enumerate()
            .for_each(|(row, values)| {
                for (x, value) in values.iter_mut().enumerate() {
                    *value = f(row * n[0] + x, [x, row % n[1], row / n[1]]);
                }
            });
    }
}

pub(crate) fn build(n: [usize; 3], f: impl Fn(usize, [usize; 3]) -> Real + Sync) -> Vec<Real> {
    let mut out = vec![0.0; n.iter().product()];
    fill(&mut out, n, f);
    out
}

/// Sum over `f(0..len)` that does not depend on the number of threads.
pub(crate) fn total(len: usize, f: impl Fn(usize) -> Real + Sync) -> Real {
    let part = |c: usize| (c * 4096..((c + 1) * 4096).min(len)).map(&f).sum::<Real>();
    let parts = len.div_ceil(4096);
    if len < SERIAL {
        (0..parts).map(part).sum()
    } else {
        let sums: Vec<Real> = (0..parts).into_par_iter().map(part).collect();
        sums.iter().sum()
    }
}

/// Largest `|f(0..len)|`; not a number if any value is not.
pub(crate) fn largest(len: usize, f: impl Fn(usize) -> Real + Sync) -> Real {
    let more = |a: Real, b: Real| if b > a || b.is_nan() { b } else { a };
    (0..len)
        .into_par_iter()
        .with_min_len(4096)
        .map(|i| f(i).abs())
        .reduce(|| 0.0, |a, b| if a.is_nan() { a } else { more(a, b) })
}
