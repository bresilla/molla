//! Sampled signed-distance grids for colliders of any shape: built from a
//! closure or from a closed triangle mesh, read back with trilinear
//! interpolation and its analytic gradient.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

/// Handle to a grid registered with [`GranularWorld::add_sdf`](crate::GranularWorld::add_sdf).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SdfId(pub u32);

/// Signed distance sampled on a regular grid in a collider's local frame,
/// negative inside.
#[derive(Clone, Debug, PartialEq)]
pub struct SdfGrid {
    /// Local position of sample `(0, 0, 0)`, m.
    pub origin: [f32; 3],
    /// Sample spacing, m.
    pub cell: f32,
    /// Samples along each axis, at least two.
    pub dims: [u32; 3],
    /// Samples with x fastest, then y, then z.
    pub values: Vec<f32>,
}

impl SdfGrid {
    /// Sample `f` over the box `min..max` at spacing `cell`.
    pub fn from_fn(min: [f32; 3], max: [f32; 3], cell: f32, f: impl Fn(Vec3) -> f32) -> Self {
        let dims: [u32; 3] =
            std::array::from_fn(|a| (((max[a] - min[a]) / cell - 1e-3).ceil() as u32 + 1).max(2));
        let mut values = Vec::with_capacity((dims[0] * dims[1] * dims[2]) as usize);
        for k in 0..dims[2] {
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    let p = Vec3::from(min) + Vec3::new(i as f32, j as f32, k as f32) * cell;
                    values.push(f(p));
                }
            }
        }
        Self {
            origin: min,
            cell,
            dims,
            values,
        }
    }

    /// Signed distance to a closed triangle mesh, padded by `margin` around its
    /// bounds. The sign comes from the generalised winding number, so small
    /// gaps in the surface do not flip whole regions.
    pub fn from_mesh(
        vertices: &[[f32; 3]],
        triangles: &[[u32; 3]],
        cell: f32,
        margin: f32,
    ) -> Self {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for v in vertices {
            lo = lo.min(Vec3::from(*v));
            hi = hi.max(Vec3::from(*v));
        }
        let pad = Vec3::splat(margin);
        let tris: Vec<[Vec3; 3]> = triangles
            .iter()
            .map(|t| t.map(|i| Vec3::from(vertices[i as usize])))
            .collect();
        Self::from_fn((lo - pad).to_array(), (hi + pad).to_array(), cell, |p| {
            let near = tris
                .iter()
                .map(|t| (closest_on_triangle(p, t) - p).length_squared())
                .fold(f32::MAX, f32::min)
                .sqrt();
            let winding: f32 =
                tris.iter().map(|t| solid_angle(p, t)).sum::<f32>() / (4.0 * std::f32::consts::PI);
            if winding.abs() > 0.5 { -near } else { near }
        })
    }

    /// Smallest sample, m.
    pub(crate) fn deepest(&self) -> f32 {
        self.values.iter().copied().fold(f32::INFINITY, f32::min)
    }

    fn at(&self, c: [i32; 3]) -> f32 {
        let i: [u32; 3] = std::array::from_fn(|a| c[a].clamp(0, self.dims[a] as i32 - 1) as u32);
        self.values[(i[0] + self.dims[0] * (i[1] + self.dims[1] * i[2])) as usize]
    }

    fn size(&self) -> Vec3 {
        (Vec3::new(
            self.dims[0] as f32,
            self.dims[1] as f32,
            self.dims[2] as f32,
        ) - Vec3::ONE)
            * self.cell
    }

    /// Trilinear sample at local point `p` clamped into the grid box.
    fn sample(&self, p: Vec3) -> f32 {
        let u = (p - Vec3::from(self.origin)).clamp(Vec3::ZERO, self.size()) / self.cell;
        let base: [i32; 3] =
            std::array::from_fn(|a| (u[a].floor() as i32).min(self.dims[a] as i32 - 2).max(0));
        let f = u - Vec3::new(base[0] as f32, base[1] as f32, base[2] as f32);
        let c = |i: i32, j: i32, k: i32| self.at([base[0] + i, base[1] + j, base[2] + k]);
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let x0 = lerp(
            lerp(c(0, 0, 0), c(1, 0, 0), f.x),
            lerp(c(0, 1, 0), c(1, 1, 0), f.x),
            f.y,
        );
        let x1 = lerp(
            lerp(c(0, 0, 1), c(1, 0, 1), f.x),
            lerp(c(0, 1, 1), c(1, 1, 1), f.x),
            f.y,
        );
        lerp(x0, x1, f.z)
    }

    /// Distance and outward unit normal at local point `p`: the trilinear sample
    /// and its central differences one cell apart. Outside the grid the distance
    /// to the grid box is added to the nearest boundary sample.
    pub fn distance(&self, p: Vec3) -> (f32, Vec3) {
        let origin = Vec3::from(self.origin);
        let q = p - origin;
        let away = (q - self.size()).max(Vec3::ZERO) - (-q).max(Vec3::ZERO);
        let out = away.length();
        if out > 0.0 {
            return (self.sample(p).max(0.0) + out, away / out);
        }
        let h = self.cell;
        let gradient = Vec3::new(
            self.sample(p + Vec3::X * h) - self.sample(p - Vec3::X * h),
            self.sample(p + Vec3::Y * h) - self.sample(p - Vec3::Y * h),
            self.sample(p + Vec3::Z * h) - self.sample(p - Vec3::Z * h),
        );
        let l = gradient.length();
        (
            self.sample(p),
            if l > 1e-12 { gradient / l } else { Vec3::Y },
        )
    }

    pub(crate) fn head(&self, offset: u32) -> GpuSdfHead {
        GpuSdfHead {
            origin_cell: [self.origin[0], self.origin[1], self.origin[2], self.cell],
            dims_offset: [self.dims[0], self.dims[1], self.dims[2], offset],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuSdfHead {
    pub origin_cell: [f32; 4],
    pub dims_offset: [u32; 4],
}

fn closest_on_triangle(p: Vec3, t: &[Vec3; 3]) -> Vec3 {
    let (a, b, c) = (t[0], t[1], t[2]);
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// Signed solid angle of triangle `t` seen from `p` (Van Oosterom and Strackee).
fn solid_angle(p: Vec3, t: &[Vec3; 3]) -> f32 {
    let (a, b, c) = (t[0] - p, t[1] - p, t[2] - p);
    let (la, lb, lc) = (a.length(), b.length(), c.length());
    let num = a.dot(b.cross(c));
    let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    2.0 * num.atan2(den)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let v: Vec<[f32; 3]> = (0..8)
            .map(|i| {
                [
                    if i & 1 == 0 { -0.1 } else { 0.1 },
                    if i & 2 == 0 { -0.05 } else { 0.05 },
                    if i & 4 == 0 { -0.08 } else { 0.08 },
                ]
            })
            .collect();
        let t = vec![
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ];
        (v, t)
    }

    fn box_distance(p: Vec3, h: Vec3) -> f32 {
        let q = p.abs() - h;
        q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
    }

    #[test]
    fn sampled_sphere_matches_its_distance() {
        let r = 0.1;
        let g = SdfGrid::from_fn([-0.15; 3], [0.15; 3], 0.01, |p| p.length() - r);
        assert_eq!(g.dims, [31, 31, 31]);
        let mut worst = (0.0f32, 0.0f32);
        for i in 0..200 {
            let t = i as f32 * 0.731;
            let dir = Vec3::new(t.sin() * t.cos(), (1.7 * t).cos(), (0.9 * t).sin()).normalize();
            let p = dir * (0.07 + 0.06 * (0.37 * t).sin().abs());
            let (d, n) = g.distance(p);
            worst.0 = worst.0.max((d - (p.length() - r)).abs());
            worst.1 = worst.1.max((n - p.normalize()).length());
        }
        assert!(worst.0 < 0.001 && worst.1 < 0.02, "{worst:?}");
        let (d, n) = g.distance(Vec3::new(0.0, 0.25, 0.0));
        assert!(
            (d - 0.15).abs() < 1e-3 && (n - Vec3::Y).length() < 1e-3,
            "{d} {n}"
        );
    }

    #[test]
    fn mesh_grid_matches_the_box_it_encloses() {
        let (v, t) = cube();
        let h = Vec3::new(0.1, 0.05, 0.08);
        let g = SdfGrid::from_mesh(&v, &t, 0.005, 0.02);
        let mut worst = 0.0f32;
        for i in 0..300 {
            let s = i as f32 * 0.377;
            let p = Vec3::new(
                0.11 * s.sin(),
                0.06 * (1.3 * s).cos(),
                0.09 * (0.7 * s).sin(),
            );
            worst = worst.max((g.distance(p).0 - box_distance(p, h)).abs());
        }
        assert!(worst < 0.003, "worst error {worst}");
        assert!(g.distance(Vec3::ZERO).0 < -0.045);
        let (d, n) = g.distance(Vec3::new(0.0, 0.07, 0.0));
        assert!((d - 0.02).abs() < 1e-3 && n.y > 0.99, "{d} {n}");
    }

    #[test]
    fn winding_number_counts_inside_once() {
        let (v, t) = cube();
        let tris: Vec<[Vec3; 3]> = t
            .iter()
            .map(|t| t.map(|i| Vec3::from(v[i as usize])))
            .collect();
        let w = |p: Vec3| {
            tris.iter().map(|t| solid_angle(p, t)).sum::<f32>() / (4.0 * std::f32::consts::PI)
        };
        assert!((w(Vec3::new(0.01, 0.02, -0.03)).abs() - 1.0).abs() < 1e-4);
        assert!(w(Vec3::new(0.3, 0.0, 0.0)).abs() < 1e-4);
    }
}
