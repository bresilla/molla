//! Discrete-shell dihedral bending on a hinge of two triangles.

use super::{VertexBlock, invalid};
use crate::{Mat3, Real, Vec3};
use molla_core::Result;

/// Hinge `[o0, o1, e0, e1]`: opposite corners then the shared edge, energy `k/2 (theta - rest)^2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hinge {
    pub stiffness: Real,
    pub rest_angle: Real,
}

fn skew(v: Vec3) -> Mat3 {
    Mat3::from_cols(
        Vec3::new(0.0, v.z, -v.y),
        Vec3::new(-v.z, 0.0, v.x),
        Vec3::new(v.y, -v.x, 0.0),
    )
}

fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// Signed dihedral angle of the hinge, zero when flat.
pub fn dihedral_angle(x: [Vec3; 4]) -> Option<Real> {
    let geometry = HingeGeometry::new(x)?;
    Some(geometry.theta)
}

struct HingeGeometry {
    theta: Real,
    n: [Vec3; 2],
    lengths: [Real; 2],
    e: Vec3,
    x: [Vec3; 4],
}

impl HingeGeometry {
    fn new(x: [Vec3; 4]) -> Option<Self> {
        let e = x[3] - x[2];
        let n1 = (x[2] - x[0]).cross(x[3] - x[0]);
        let n2 = (x[3] - x[1]).cross(x[2] - x[1]);
        let (l1, l2, le) = (n1.length(), n2.length(), e.length());
        let eps = 1.0e-2 * le * le;
        if le < 1.0e-9 || l1 < eps || l2 < eps {
            return None;
        }
        let (n1, n2) = (n1 / l1, n2 / l2);
        let theta = n1.cross(n2).dot(e / le).atan2(n1.dot(n2));
        Some(Self {
            theta,
            n: [n1, n2],
            lengths: [l1, l2],
            e,
            x,
        })
    }

    fn angle_gradient(&self) -> [Vec3; 4] {
        let [x0, x1, x2, x3] = self.x;
        let raw = [
            [skew(self.e), Mat3::ZERO],
            [Mat3::ZERO, -skew(self.e)],
            [-skew(x3 - x0), skew(x3 - x1)],
            [skew(x2 - x0), -skew(x2 - x1)],
        ];
        let e_hat = self.e.normalize();
        let (sin, cos) = self.theta.sin_cos();
        let [n1, n2] = self.n;
        std::array::from_fn(|v| {
            let d1 = (Mat3::IDENTITY - outer(n1, n1)) * raw[v][0] / self.lengths[0];
            let d2 = (Mat3::IDENTITY - outer(n2, n2)) * raw[v][1] / self.lengths[1];
            let dsin = (skew(n1) * d2 - skew(n2) * d1).transpose() * e_hat;
            let dcos = d1.transpose() * n2 + d2.transpose() * n1;
            dsin * cos - dcos * sin
        })
    }
}

impl Hinge {
    /// Stiffness `d edge^2 / area` of a plate with bending rigidity `d` (N m) over an edge
    /// of length `edge` between two faces of total area `area`.
    pub fn plate(d: Real, edge: Real, area: Real, rest_angle: Real) -> Result<Self> {
        if !(d.is_finite() && edge.is_finite() && area.is_finite() && rest_angle.is_finite())
            || d < 0.0
            || edge <= 0.0
            || area <= 0.0
        {
            return Err(invalid("hinge"));
        }
        Ok(Self {
            stiffness: d * edge * edge / area,
            rest_angle,
        })
    }

    pub fn energy(&self, x: [Vec3; 4]) -> Real {
        HingeGeometry::new(x).map_or(0.0, |g| 0.5 * self.stiffness * (g.theta - self.rest_angle).powi(2))
    }

    /// `dE/dx` of every hinge vertex.
    pub fn gradient(&self, x: [Vec3; 4]) -> [Vec3; 4] {
        let Some(g) = HingeGeometry::new(x) else {
            return [Vec3::ZERO; 4];
        };
        let scale = self.stiffness * (g.theta - self.rest_angle);
        g.angle_gradient().map(|d| d * scale)
    }

    /// Force and Gauss-Newton tangent `k grad(theta) grad(theta)^T` at hinge vertex `order`.
    pub fn vertex_block(&self, x: [Vec3; 4], order: usize) -> VertexBlock {
        let Some(g) = HingeGeometry::new(x) else {
            return VertexBlock::ZERO;
        };
        let d = g.angle_gradient()[order];
        VertexBlock {
            force: -d * (self.stiffness * (g.theta - self.rest_angle)),
            hessian: outer(d, d) * self.stiffness,
        }
    }
}
