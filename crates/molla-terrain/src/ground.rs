//! The ground as it is given, before anything touches it.

use molla_core::{Error, Result};
use molla_math::Real;

use crate::tile::STEPS;

use crate::UNIT_MASS;

/// Most given layers of a field.
pub(crate) const MAX_LAYERS: usize = 8;

/// Heights of the untouched surface, m.
///
/// `Flat` and `Coarse` suit large fields; `Every` takes 8 bytes per column.
#[derive(Clone, Debug, PartialEq)]
pub enum Surface {
    Flat(Real),
    /// One height per column, row by row along x.
    Every(Vec<Real>),
    /// Heights on a grid of its own, bilinear in between and constant past its border.
    Coarse {
        origin: [Real; 2],
        spacing: Real,
        size: [usize; 2],
        heights: Vec<Real>,
    },
}

/// One layer of given soil.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    /// m.
    pub thickness: Real,
    /// Density as given, kg/m³.
    pub density: Real,
    /// Density once dug up or pushed aside, kg/m³.
    pub loose_density: Real,
    pub kind: u8,
}

/// Given surface and the layers below it from the top down. Their thicknesses add up to the
/// depth of the soil, which should be at least four times the deepest rut.
#[derive(Clone, Debug, PartialEq)]
pub struct Ground {
    pub surface: Surface,
    pub layers: Vec<Layer>,
}

impl Surface {
    /// Height over the point `(x, z)`, which is column `index`.
    pub(crate) fn at(&self, index: usize, [x, z]: [Real; 2]) -> Real {
        match self {
            Self::Flat(level) => *level,
            Self::Every(heights) => heights[index],
            Self::Coarse {
                origin,
                spacing,
                size,
                heights,
            } => {
                let along = |v: Real, o: Real, n: usize| {
                    let s = ((v - o) / spacing).clamp(0.0, (n - 1) as Real);
                    let low = (s as usize).min(n.saturating_sub(2));
                    (low, (low + 1).min(n - 1), s - low as Real)
                };
                let (i0, i1, u) = along(x, origin[0], size[0]);
                let (k0, k1, v) = along(z, origin[1], size[1]);
                let h = |i: usize, k: usize| heights[k * size[0] + i];
                let low = h(i0, k0) * (1.0 - u) + h(i1, k0) * u;
                let high = h(i0, k1) * (1.0 - u) + h(i1, k1) * u;
                low * (1.0 - v) + high * v
            }
        }
    }

    fn is_valid(&self, columns: usize) -> bool {
        match self {
            Self::Flat(level) => level.is_finite(),
            Self::Every(heights) => {
                heights.len() == columns && heights.iter().all(|h| h.is_finite())
            }
            Self::Coarse {
                origin,
                spacing,
                size,
                heights,
            } => {
                *spacing > 0.0
                    && spacing.is_finite()
                    && size.iter().all(|&n| n > 0)
                    && size[0].checked_mul(size[1]) == Some(heights.len())
                    && heights.iter().chain(origin).all(|h| h.is_finite())
            }
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        let heights = match self {
            Self::Flat(_) => 0,
            Self::Every(heights) | Self::Coarse { heights, .. } => heights.len(),
        };
        (heights * size_of::<Real>()) as u64
    }
}

/// Given layers of one column, counted in units.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stack {
    pub layers: Vec<Layer>,
    pub units: Vec<u32>,
    /// Thickness of one unit as given and once loose, m.
    pub firm: Vec<Real>,
    pub loose: Vec<Real>,
    pub total: u32,
    pub depth: Real,
    /// Units in which crumbled soil is counted: a whole column has no more than fit.
    pub step: u32,
}

impl Stack {
    pub fn new(ground: &Ground, columns: usize, area: Real) -> Result<Self> {
        let bad = |why: &str| Err(Error::Build(format!("invalid ground: {why}")));
        if !ground.surface.is_valid(columns) {
            return bad("the surface needs finite heights of the right number");
        }
        let layers = ground.layers.clone();
        if layers.is_empty() || layers.len() > MAX_LAYERS {
            return bad("one to eight layers");
        }
        let positive = |v: Real| v > 0.0 && v.is_finite();
        for l in &layers {
            if !(positive(l.thickness) && positive(l.loose_density) && l.density.is_finite())
                || l.loose_density > l.density
            {
                return bad("layers need a thickness and a loose density up to the given one");
            }
            if l.loose_density * area * 1e-3 < 10.0 * UNIT_MASS {
                return bad("columns too thin to count their mass");
            }
            if layers
                .iter()
                .any(|o| o.kind == l.kind && o.loose_density != l.loose_density)
            {
                return bad("one kind of soil with two loose densities");
            }
        }
        let units: Vec<Real> = layers
            .iter()
            .map(|l| (l.thickness * l.density * area / UNIT_MASS).round())
            .collect();
        if units.iter().any(|&u| u < 1.0) {
            return bad("a layer without any mass");
        }
        if units.iter().sum::<Real>() > Real::from(1u32 << 31) {
            return bad("too much soil in one column");
        }
        let units: Vec<u32> = units.into_iter().map(|u| u as u32).collect();
        let total: u32 = units.iter().sum();
        Ok(Self {
            total,
            step: total.div_ceil(STEPS),
            depth: layers.iter().map(|l| l.thickness).sum(),
            firm: layers
                .iter()
                .zip(&units)
                .map(|(l, &u)| l.thickness / Real::from(u))
                .collect(),
            loose: layers
                .iter()
                .map(|l| UNIT_MASS / (l.loose_density * area))
                .collect(),
            layers,
            units,
        })
    }

    /// Units of every layer in a column of `units`, filled from the floor up; what is over
    /// belongs to the top layer.
    pub fn fill(&self, units: u32) -> [u32; MAX_LAYERS] {
        let mut out = [0; MAX_LAYERS];
        let mut left = units;
        for l in (0..self.units.len()).rev() {
            out[l] = if l == 0 {
                left
            } else {
                left.min(self.units[l])
            };
            left -= out[l];
        }
        out
    }

    /// Height of `units` as given.
    pub fn height(&self, units: u32) -> Real {
        let fill = self.fill(units);
        (0..self.units.len())
            .rev()
            .map(|l| Real::from(fill[l]) * self.firm[l])
            .sum()
    }

    /// Layer at the top of a column of `units`.
    pub fn top(&self, units: u32) -> usize {
        let fill = self.fill(units);
        let last = self.units.len() - 1;
        (0..last).find(|&l| fill[l] > 0).unwrap_or(last)
    }

    /// Units between the heights of `low` and `high` that are not of `kind`.
    pub fn others(&self, low: u32, high: u32, kind: u8) -> u64 {
        let (a, b) = (self.fill(low), self.fill(high));
        (0..self.units.len())
            .filter(|&l| self.layers[l].kind != kind)
            .map(|l| u64::from(b[l] - a[l]))
            .sum()
    }

    pub fn of_kind(&self, kind: u8) -> Option<usize> {
        self.layers.iter().position(|l| l.kind == kind)
    }
}
