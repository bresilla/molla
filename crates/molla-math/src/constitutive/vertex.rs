//! Per-vertex force and 3x3 tangent blocks of element energies.

use super::{ElasticMaterial, ElasticModel, MaterialHessian, invalid};
use crate::{Mat3, Real, Vec3};
use molla_core::Result;

/// Force and diagonal tangent block of one element energy at one vertex.
#[derive(Clone, Copy, Debug)]
pub struct VertexBlock {
    /// `-dE/dx` at the vertex.
    pub force: Vec3,
    /// Positive semi-definite `d2E/dx2` block at the vertex.
    pub hessian: Mat3,
}

impl VertexBlock {
    pub const ZERO: Self = Self {
        force: Vec3::ZERO,
        hessian: Mat3::ZERO,
    };
}

/// Gradient weights `dF/dx_v` of every element vertex for an inverse rest basis.
pub fn shape_gradient(inverse_rest: Mat3, dimensions: usize, order: usize) -> Vec3 {
    let row = |r: usize| {
        Vec3::new(
            inverse_rest.x_axis[r],
            inverse_rest.y_axis[r],
            inverse_rest.z_axis[r],
        )
    };
    if order == 0 {
        -(0..dimensions).map(row).sum::<Vec3>()
    } else {
        row(order - 1)
    }
}

/// Contract a deformation-gradient gradient and tangent onto one vertex.
pub fn contract(
    gradient: Mat3,
    hessian: &MaterialHessian,
    m: Vec3,
    dimensions: usize,
) -> VertexBlock {
    let force = -(gradient * m);
    let mut h = [[0.0; 3]; 3];
    for i in 0..dimensions {
        for j in 0..dimensions {
            let w = m[i] * m[j];
            if w == 0.0 {
                continue;
            }
            for (a, row) in h.iter_mut().enumerate() {
                for (b, value) in row.iter_mut().enumerate() {
                    *value += w * hessian[3 * i + a][3 * j + b];
                }
            }
        }
    }
    VertexBlock {
        force,
        hessian: Mat3::from_cols(
            Vec3::new(h[0][0], h[1][0], h[2][0]),
            Vec3::new(h[0][1], h[1][1], h[2][1]),
            Vec3::new(h[0][2], h[1][2], h[2][2]),
        ),
    }
}

fn cofactor(f: Mat3) -> Mat3 {
    Mat3::from_cols(
        f.y_axis.cross(f.z_axis),
        f.z_axis.cross(f.x_axis),
        f.x_axis.cross(f.y_axis),
    )
}

impl ElasticMaterial {
    /// Force and projected tangent of `measure * psi(F)` at the vertex with gradient weights `m`.
    pub fn vertex_block(
        &self,
        f: Mat3,
        m: Vec3,
        measure: Real,
        dimensions: usize,
    ) -> Result<VertexBlock> {
        self.validate(dimensions)?;
        if !f.is_finite() || !m.is_finite() || !measure.is_finite() || measure <= 0.0 {
            return Err(invalid("vertex block input"));
        }
        let block = match (self.model, dimensions) {
            (ElasticModel::StableNeoHookean, 3) => self.neo_hookean_solid(f, m),
            (ElasticModel::StableNeoHookean, 2) => self.neo_hookean_membrane(f, m)?,
            _ => {
                let r = self.evaluate(f, dimensions, true)?;
                contract(r.gradient, &r.hessian, m, dimensions)
            }
        };
        let block = VertexBlock {
            force: block.force * measure,
            hessian: block.hessian * measure,
        };
        if !block.force.is_finite() || !block.hessian.is_finite() {
            return Err(invalid("nonfinite vertex block"));
        }
        Ok(block)
    }

    fn neo_hookean_solid(&self, f: Mat3, m: Vec3) -> VertexBlock {
        let cof = cofactor(f);
        let j = f.x_axis.dot(cof.x_axis);
        let p = (f - cof) * self.mu + cof * (self.lambda * (j - 1.0));
        let cm = cof * m;
        VertexBlock {
            force: -(p * m),
            hessian: Mat3::from_diagonal(Vec3::splat(self.mu * m.length_squared()))
                + Mat3::from_cols(cm * cm.x, cm * cm.y, cm * cm.z) * self.lambda,
        }
    }

    fn neo_hookean_membrane(&self, f: Mat3, m: Vec3) -> Result<VertexBlock> {
        let (a, b) = (f.x_axis, f.y_axis);
        let area = a.cross(b);
        let j = area.length();
        if j <= 0.0 {
            return Err(invalid("collapsed membrane"));
        }
        let normal = area / j;
        let ga = b.cross(normal);
        let gb = normal.cross(a);
        let s = self.lambda * (j - 1.0) - self.mu;
        let force = -((a * self.mu + ga * s) * m.x + (b * self.mu + gb * s) * m.y);
        let dj = ga * m.x + gb * m.y;
        let w = b * m.x - a * m.y;
        let r = s.max(0.0) / j;
        let outer = |u: Vec3| Mat3::from_cols(u * u.x, u * u.y, u * u.z);
        let diagonal = self.mu * (m.x * m.x + m.y * m.y) + r * w.length_squared();
        Ok(VertexBlock {
            force,
            hessian: Mat3::from_diagonal(Vec3::splat(diagonal)) + outer(dj) * (self.lambda - r)
                - outer(w) * r,
        })
    }
}

/// Force and Gauss-Newton tangent at the vertex with gradient weights `m` of the membrane
/// viscous stress `2 eta dE/dt`, `E` the Green strain of the in-plane deformation `f` and
/// `f_prev` its value a step `dt` earlier, per unit measure.
pub fn membrane_viscous_block(
    f: Mat3,
    f_prev: Mat3,
    m: Vec3,
    viscosity: Real,
    dt: Real,
) -> VertexBlock {
    let (a, b) = (f.x_axis, f.y_axis);
    let (pa, pb) = (f_prev.x_axis, f_prev.y_axis);
    let rate = [
        (a.dot(a) - pa.dot(pa)) / dt,
        (a.dot(b) - pa.dot(pb)) / dt,
        (b.dot(b) - pb.dot(pb)) / dt,
    ];
    let grad = [a * (2.0 * m.x), b * m.x + a * m.y, b * (2.0 * m.y)];
    let outer = |u: Vec3| Mat3::from_cols(u * u.x, u * u.y, u * u.z);
    VertexBlock {
        force: -(grad[0] * rate[0] + grad[1] * (2.0 * rate[1]) + grad[2] * rate[2])
            * (0.5 * viscosity),
        hessian: (outer(grad[0]) + outer(grad[1]) * 2.0 + outer(grad[2])) * (0.5 * viscosity / dt),
    }
}

#[cfg(test)]
mod viscous_tests {
    use super::*;
    use crate::Quat;

    fn deformation(x: [Vec3; 3], inverse_rest: Mat3) -> Mat3 {
        Mat3::from_cols(x[1] - x[0], x[2] - x[0], Vec3::ZERO) * inverse_rest
    }

    fn dissipation(x: [Vec3; 3], prev: [Vec3; 3], inverse_rest: Mat3, eta: Real, dt: Real) -> Real {
        let (f, p) = (
            deformation(x, inverse_rest),
            deformation(prev, inverse_rest),
        );
        let c = |g: Mat3| {
            [
                g.x_axis.dot(g.x_axis),
                g.x_axis.dot(g.y_axis),
                g.y_axis.dot(g.y_axis),
            ]
        };
        let (c, cp) = (c(f), c(p));
        eta / (4.0 * dt)
            * ((c[0] - cp[0]).powi(2) + 2.0 * (c[1] - cp[1]).powi(2) + (c[2] - cp[2]).powi(2))
    }

    #[test]
    fn viscous_force_is_minus_the_dissipation_gradient_and_ignores_rotation() {
        let inverse_rest = Mat3::from_cols(
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(-5.0, 8.0, 0.0),
            Vec3::Z,
        );
        let prev = [
            Vec3::ZERO,
            Vec3::new(0.1, 0.0, 0.0),
            Vec3::new(0.05, 0.12, 0.0),
        ];
        let x = [
            Vec3::new(0.001, 0.0, 0.002),
            Vec3::new(0.104, 0.003, 0.0),
            Vec3::new(0.049, 0.126, -0.004),
        ];
        let (eta, dt) = (3.0, 0.01);
        for v in 0..3 {
            let m = shape_gradient(inverse_rest, 2, v);
            let block = membrane_viscous_block(
                deformation(x, inverse_rest),
                deformation(prev, inverse_rest),
                m,
                eta,
                dt,
            );
            for axis in 0..3 {
                let h = 1.0e-7;
                let (mut up, mut down) = (x, x);
                up[v][axis] += h;
                down[v][axis] -= h;
                let numeric = -(dissipation(up, prev, inverse_rest, eta, dt)
                    - dissipation(down, prev, inverse_rest, eta, dt))
                    / (2.0 * h);
                assert!(
                    (block.force[axis] - numeric).abs() < 1.0e-5 * (1.0 + numeric.abs()),
                    "{v} {axis}: {} vs {numeric}",
                    block.force[axis]
                );
            }
        }
        let spin = Quat::from_rotation_y(0.7);
        let rotated = prev.map(|p| spin * p + Vec3::new(0.3, -0.2, 0.1));
        let m = shape_gradient(inverse_rest, 2, 1);
        let block = membrane_viscous_block(
            deformation(rotated, inverse_rest),
            deformation(prev, inverse_rest),
            m,
            eta,
            dt,
        );
        assert!(
            block.force.length() < 1.0e-9,
            "rigid motion is not damped: {}",
            block.force
        );
    }
}
