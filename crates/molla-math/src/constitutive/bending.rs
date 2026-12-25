//! Kirchhoff plate bending over dihedral hinges with a per-triangle curvature fit.

use super::{VertexBlock, invalid};
use crate::{Mat3, Real, Vec3};
use molla_core::Result;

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

    fn corner_gradient(&self, v: usize) -> Vec3 {
        let [x0, x1, x2, x3] = self.x;
        let raw = match v {
            0 => [skew(self.e), Mat3::ZERO],
            1 => [Mat3::ZERO, -skew(self.e)],
            2 => [-skew(x3 - x0), skew(x3 - x1)],
            _ => [skew(x2 - x0), -skew(x2 - x1)],
        };
        let e_hat = self.e.normalize();
        let (sin, cos) = self.theta.sin_cos();
        let [n1, n2] = self.n;
        let d1 = (Mat3::IDENTITY - outer(n1, n1)) * raw[0] / self.lengths[0];
        let d2 = (Mat3::IDENTITY - outer(n2, n2)) * raw[1] / self.lengths[1];
        let dsin = (skew(n1) * d2 - skew(n2) * d1).transpose() * e_hat;
        let dcos = d1.transpose() * n2 + d2.transpose() * n1;
        dsin * cos - dcos * sin
    }

    fn angle_gradient(&self) -> [Vec3; 4] {
        std::array::from_fn(|v| self.corner_gradient(v))
    }
}

/// Signed dihedral angle of hinge `[o0, o1, e0, e1]` (opposite corners, then the shared
/// edge), zero when flat; `None` for a degenerate hinge.
pub fn dihedral_angle(x: [Vec3; 4]) -> Option<Real> {
    HingeGeometry::new(x).map(|g| g.theta)
}

/// Dihedral angle and its gradient with respect to every hinge vertex.
pub fn dihedral_angle_gradient(x: [Vec3; 4]) -> Option<(Real, [Vec3; 4])> {
    HingeGeometry::new(x).map(|g| (g.theta, g.angle_gradient()))
}

/// Dihedral angle and its gradient with respect to hinge vertex `corner`.
pub fn dihedral_corner_gradient(x: [Vec3; 4], corner: usize) -> Option<(Real, Vec3)> {
    HingeGeometry::new(x).map(|g| (g.theta, g.corner_gradient(corner)))
}

/// One vertex of a set of coupled hinges with energy `1/2 sum_ij K_ij d_i d_j`,
/// `d = theta - rest`: the hinge's angle offset `d`, its gradient at the vertex and
/// the moment `sum_j K_ij d_j`.
#[derive(Clone, Copy, Debug)]
pub struct HingeTerm {
    pub hinge: u32,
    pub gradient: Vec3,
    pub moment: Real,
}

/// Force and Gauss-Newton tangent `sum_ij K_ij g_i g_j^T` at a vertex from the hinge
/// terms that contain it; `coupling(i, j)` returns `K_ij`.
pub fn hinge_vertex_block(terms: &[HingeTerm], coupling: impl Fn(u32, u32) -> Real) -> VertexBlock {
    let mut block = VertexBlock::ZERO;
    for a in terms {
        block.force -= a.gradient * a.moment;
        for b in terms {
            let k = coupling(a.hinge, b.hinge);
            if k != 0.0 {
                block.hessian += outer(a.gradient, b.gradient) * k;
            }
        }
    }
    block
}

/// Isotropic Kirchhoff plate of bending rigidity `rigidity` (N m) and Poisson ratio `poisson`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlateBending {
    pub rigidity: Real,
    pub poisson: Real,
}

impl PlateBending {
    pub fn validate(&self) -> Result<()> {
        if !self.rigidity.is_finite()
            || self.rigidity < 0.0
            || !self.poisson.is_finite()
            || self.poisson <= -1.0
            || self.poisson >= 1.0
        {
            return Err(invalid("plate bending"));
        }
        Ok(())
    }

    /// Energy per area `D/2 ((1 - nu)(k_uu^2 + k_vv^2 + 2 k_uv^2) + nu (k_uu + k_vv)^2)`
    /// of curvature `[k_uu, k_vv, k_uv]`.
    pub fn energy_density(&self, curvature: [Real; 3]) -> Real {
        let [uu, vv, uv] = curvature;
        let nu = self.poisson;
        0.5 * self.rigidity
            * ((1.0 - nu) * (uu * uu + vv * vv + 2.0 * uv * uv) + nu * (uu + vv).powi(2))
    }

    /// Hinge-space stiffness `area (T Q^-1 T^T)^-1` of one triangle, where row `i` of `T`
    /// is the flat-state angle of hinge `i` under the unit curvature fields of the
    /// triangle plane and `Q` the plate modulus. Exact for quadratic deflections on any
    /// mesh. With fewer than three hinges the unseen curvature is left free, which is the
    /// zero-moment condition of a free edge. Rows and columns past `hinges.len()` are zero.
    pub fn triangle_stiffness(
        &self,
        triangle: [Vec3; 3],
        hinges: &[[Vec3; 4]],
    ) -> Result<[[Real; 3]; 3]> {
        self.validate()?;
        let r = hinges.len();
        let mut stiffness = [[0.0; 3]; 3];
        if r == 0 || self.rigidity == 0.0 {
            return Ok(stiffness);
        }
        if r > 3 {
            return Err(invalid("triangle with more than three hinges"));
        }
        let [a, b, c] = triangle;
        let normal = (b - a).cross(c - a);
        let area = 0.5 * normal.length();
        if !(area > 0.0 && area.is_finite()) {
            return Err(invalid("degenerate bending triangle"));
        }
        let n = normal / (2.0 * area);
        let e1 = (b - a).normalize();
        let e2 = n.cross(e1);
        let mut t = [[0.0; 3]; 3];
        for (row, hinge) in hinges.iter().enumerate() {
            let (_, gradient) =
                dihedral_angle_gradient(*hinge).ok_or_else(|| invalid("degenerate hinge"))?;
            for (p, g) in hinge.iter().zip(gradient) {
                let (u, v) = ((*p - a).dot(e1), (*p - a).dot(e2));
                let lift = g.dot(n);
                t[row][0] += lift * 0.5 * u * u;
                t[row][1] += lift * 0.5 * v * v;
                t[row][2] += lift * u * v;
            }
        }
        let nu = self.poisson;
        let d = self.rigidity;
        let compliance = [
            [
                1.0 / (d * (1.0 - nu * nu)),
                -nu / (d * (1.0 - nu * nu)),
                0.0,
            ],
            [
                -nu / (d * (1.0 - nu * nu)),
                1.0 / (d * (1.0 - nu * nu)),
                0.0,
            ],
            [0.0, 0.0, 1.0 / (2.0 * d * (1.0 - nu))],
        ];
        let mut s = Mat3::IDENTITY;
        for i in 0..r {
            for j in 0..r {
                let value: Real = (0..3)
                    .flat_map(|k| (0..3).map(move |l| (k, l)))
                    .map(|(k, l)| t[i][k] * compliance[k][l] * t[j][l])
                    .sum();
                s.col_mut(j)[i] = value;
            }
        }
        let scale = (0..r).map(|i| s.col(i)[i]).fold(0.0, Real::max);
        let det = s.determinant();
        if !(scale > 0.0 && det.is_finite() && det > 1.0e-12 * scale.powi(r as i32)) {
            return Err(invalid("bending stencil with dependent hinges"));
        }
        let inverse = s.inverse();
        for (i, row) in stiffness.iter_mut().enumerate().take(r) {
            for (j, value) in row.iter_mut().enumerate().take(r) {
                *value = area * inverse.col(j)[i];
            }
        }
        Ok(stiffness)
    }
}
