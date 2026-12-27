//! Piecewise-linear curves with their exact integral.

use molla_math::Real;

/// Piecewise-linear curve, held at its end values outside the points.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    points: Vec<[Real; 2]>,
    /// Integral from the first point to each point.
    areas: Vec<Real>,
}

impl Table {
    /// Builds a curve from `[x, y]` points with increasing `x`.
    pub fn new(points: Vec<[Real; 2]>) -> Result<Self, &'static str> {
        if points.is_empty() || points.iter().flatten().any(|v| !v.is_finite()) {
            return Err("a table needs at least one point and finite values");
        }
        if points.windows(2).any(|w| w[1][0] <= w[0][0]) {
            return Err("the points of a table must increase");
        }
        let mut areas = vec![0.0];
        for w in points.windows(2) {
            let last = areas[areas.len() - 1];
            areas.push(last + 0.5 * (w[1][0] - w[0][0]) * (w[0][1] + w[1][1]));
        }
        Ok(Self { points, areas })
    }

    /// The same value everywhere.
    pub fn constant(value: Real) -> Self {
        Self {
            points: vec![[0.0, value]],
            areas: vec![0.0],
        }
    }

    pub fn points(&self) -> &[[Real; 2]] {
        &self.points
    }

    /// Value and slope at `x`.
    pub fn at(&self, x: Real) -> [Real; 2] {
        let p = &self.points;
        let i = p.partition_point(|q| q[0] <= x);
        if i == 0 {
            return [p[0][1], 0.0];
        }
        if i == p.len() {
            return [p[i - 1][1], 0.0];
        }
        let ([x0, y0], [x1, y1]) = (p[i - 1], p[i]);
        let slope = (y1 - y0) / (x1 - x0);
        [y0 + slope * (x - x0), slope]
    }

    pub fn value(&self, x: Real) -> Real {
        self.at(x)[0]
    }

    /// Integral from the first point to `x`.
    pub fn area(&self, x: Real) -> Real {
        let p = &self.points;
        let i = p.partition_point(|q| q[0] <= x).max(1) - 1;
        self.areas[i] + 0.5 * (x - p[i][0]) * (p[i][1] + self.value(x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_area_is_the_integral_of_the_value() {
        let table = Table::new(vec![[0.0, 1.0], [1.0, 3.0], [4.0, 0.0]]).unwrap();
        assert_eq!(table.at(0.5), [2.0, 2.0]);
        assert_eq!((table.value(-1.0), table.value(9.0)), (1.0, 0.0));
        assert_eq!((table.area(1.0), table.area(4.0)), (2.0, 6.5));
        for x in [-0.7, 0.3, 1.8, 3.9, 5.0] {
            let h = 1e-5;
            let slope = (table.area(x + h) - table.area(x - h)) / (2.0 * h);
            assert!((slope - table.value(x)).abs() < 1e-8, "{x}");
        }
        assert!(Table::new(vec![[1.0, 0.0], [1.0, 2.0]]).is_err());
    }
}
