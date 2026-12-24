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
    let row = |r: usize| Vec3::new(inverse_rest.x_axis[r], inverse_rest.y_axis[r], inverse_rest.z_axis[r]);
    if order == 0 {
        -(0..dimensions).map(row).sum::<Vec3>()
    } else {
        row(order - 1)
    }
}

/// Contract a deformation-gradient gradient and tangent onto one vertex.
pub fn contract(gradient: Mat3, hessian: &MaterialHessian, m: Vec3, dimensions: usize) -> VertexBlock {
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
    pub fn vertex_block(&self, f: Mat3, m: Vec3, measure: Real, dimensions: usize) -> Result<VertexBlock> {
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
