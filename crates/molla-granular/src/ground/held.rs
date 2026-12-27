//! Grid nodes that ground at rest holds still.

use glam::Vec3;

/// Columns of resting ground seen from the grid: nodes on and inside them
/// have no velocity, and all resting tiles count as one solid.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldGround {
    /// World x and z of the first column's corner, on a grid node.
    pub origin: [f32; 2],
    pub cell: f32,
    /// Columns along x and z.
    pub size: [usize; 2],
    /// Surface height of each resting column, row-major `[z][x]`; negative
    /// infinity where the ground is grains.
    pub tops: Vec<f32>,
}

impl HeldGround {
    pub fn new(origin: [f32; 2], cell: f32, size: [usize; 2]) -> Self {
        Self {
            origin,
            cell,
            size,
            tops: vec![f32::NEG_INFINITY; size[0] * size[1]],
        }
    }

    /// Surface of the resting column holding `(x, z)`.
    pub fn top(&self, x: f32, z: f32) -> Option<f32> {
        let i = ((x - self.origin[0]) / self.cell).floor() as i64;
        let k = ((z - self.origin[1]) / self.cell).floor() as i64;
        self.column(i, k)
    }

    fn column(&self, i: i64, k: i64) -> Option<f32> {
        let inside = i >= 0 && k >= 0 && i < self.size[0] as i64 && k < self.size[1] as i64;
        if !inside {
            return None;
        }
        let t = self.tops[k as usize * self.size[0] + i as usize];
        t.is_finite().then_some(t)
    }

    /// Whether the node at `x` lies on or in a resting column.
    pub fn holds(&self, x: Vec3) -> bool {
        let i = ((x.x - self.origin[0]) / self.cell).round() as i64;
        let k = ((x.z - self.origin[1]) / self.cell).round() as i64;
        let slack = 1e-4 * self.cell;
        [(i - 1, k - 1), (i, k - 1), (i - 1, k), (i, k)]
            .iter()
            .any(|&(a, b)| self.column(a, b).is_some_and(|t| x.y <= t + slack))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodes_on_the_edge_and_below_the_top_are_held() {
        let mut g = HeldGround::new([0.0, 0.0], 0.1, [4, 2]);
        g.tops[1] = 0.25;
        assert!(g.holds(Vec3::new(0.1, 0.2, 0.0)));
        assert!(g.holds(Vec3::new(0.2, 0.0, 0.1)));
        assert!(!g.holds(Vec3::new(0.1, 0.3, 0.0)));
        assert!(!g.holds(Vec3::new(0.3, 0.2, 0.0)));
        assert!(!g.holds(Vec3::new(0.0, 0.2, 0.0)));
        assert_eq!(g.top(0.15, 0.05), Some(0.25));
        assert_eq!(g.top(0.05, 0.05), None);
        assert_eq!(g.top(-0.05, 0.05), None);
    }
}
